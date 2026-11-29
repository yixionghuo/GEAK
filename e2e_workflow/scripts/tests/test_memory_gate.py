"""The memory gate of a region UT (fusion UT contract rule 10): budget, per-case extra, gate, hand-back (no GPU)."""
import io
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fusion_handback as fh  # noqa: E402
import harness_lib as h  # noqa: E402
import mem_budget  # noqa: E402
import mp_harness  # noqa: E402

SGLANG_LOG = """\
[2026-11-26 06:05:04 TP0 EP0 PID1] Load weight begin. avail mem=278.12 GB
[2026-11-26 06:05:34 TP0 EP0 PID1] Memory pool end. avail mem=45.13 GB
[2026-11-26 06:05:34 TP1 EP1 PID2] Memory pool end. avail mem=45.07 GB
[2026-11-26 06:06:44 TP1 EP1 PID2] Capture draft decode CUDA graph end. elapsed=3.51 s, mem usage=1.15 GB, avail mem=31.15 GB.
[2026-11-26 06:06:46 TP0 EP0 PID1] Capture draft extend CUDA graph end. elapsed=2.14 s, mem usage=2.52 GB, avail mem=27.54 GB.
"""


def test_budget_is_a_share_of_the_smallest_headroom_left_after_start_up():
    res = mem_budget.budget(SGLANG_LOG, frac=0.05)
    assert res["per_rank_avail_gb"] == {"0": 27.54, "1": 31.15}
    assert res["min_avail_gb"] == 27.54
    assert res["max_extra_mem_mb"] == round(0.05 * 27.54 * 1024, 1)


def test_budget_cli_writes_the_record_and_fails_without_memory_lines(tmp_path):
    log = tmp_path / "server.log"
    log.write_text(SGLANG_LOG)
    out = tmp_path / "mem_budget.json"
    assert mem_budget.main(["--log", str(log), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["max_extra_mem_mb"] > 0
    empty = tmp_path / "empty.log"
    empty.write_text("nothing here\n")
    assert mem_budget.main(["--log", str(empty)]) == 1


def test_extra_mem_is_the_larger_of_the_allocator_and_the_device_deltas():
    assert h.extra_mem_mb({"peak_mb": 100, "device_mb": 120}, {"peak_mb": 400, "device_mb": 150}) == 300
    # IPC / hipMalloc buffers bypass torch: only the device's free memory sees them
    assert h.extra_mem_mb({"peak_mb": 100, "device_mb": 100}, {"peak_mb": 100, "device_mb": 2148}) == 2048
    assert h.extra_mem_mb({"peak_mb": 500, "device_mb": 500}, {"peak_mb": 100, "device_mb": 100}) == 0
    assert h.extra_mem_mb({}, {"peak_mb": 1}) is None


def _gate(per_case, budget):
    meta = {"acceptance": {"max_extra_mem_mb": budget}} if budget is not None else {}
    buf = io.StringIO()
    res = h.memory_gate(per_case, meta, out=buf)
    return res, buf.getvalue()


def test_memory_gate_fails_the_worst_case_over_the_budget_and_prints_the_protocol():
    rows = [{"sig": "decode_bs16", "extra_mem_mb": 12.0}, {"sig": "prefill_32768", "extra_mem_mb": 6144.0}]
    res, text = _gate(rows, 1410.0)
    assert res["status"] == "FAIL" and res["worst"] == "prefill_32768"
    assert "GEAK_EXTRA_MEM_MB=6144.0 budget_mb=1410.0 worst=prefill_32768" in text and "MEMORY: FAIL" in text
    res, text = _gate(rows[:1], 1410.0)
    assert res["status"] == "PASS" and "MEMORY: PASS" in text


def test_memory_gate_without_budget_or_measurement_does_not_fail():
    assert _gate([{"sig": "a", "extra_mem_mb": 9999.0}], None)[0]["status"] == "PASS"
    res, text = _gate([{"sig": "a"}], 100.0)
    assert res["status"] == "UNMEASURED" and "MEMORY: UNMEASURED" in text


def test_mp_harness_reports_the_memory_lines_and_the_cpu_run_is_unmeasured():
    res = {"world_size": 1, "cases": [], "correctness": "pass", "error": "", "geomean_speedup": 1.0,
           "memory": "fail", "extra_mem_mb": 6144.0, "budget_mb": 1410.0, "memory_worst": "prefill_32768"}
    lines = mp_harness.report(res)
    assert "GEAK_EXTRA_MEM_MB=6144.0 budget_mb=1410.0 worst=prefill_32768" in lines
    assert "MEMORY: FAIL" in lines
    assert mp_harness._extra({"peak_mb": 10, "device_mb": 10}, {"peak_mb": 10, "device_mb": 3000}) == 2990
    assert mp_harness._extra({}, {"peak_mb": 1, "device_mb": 1}) is None


def _handback(root, ut):
    t = os.path.join(root, "task")
    os.makedirs(os.path.join(t, "kernel_src"))
    with open(os.path.join(t, "kernel_src", "fused.py"), "w") as f:
        f.write("def run(x):\n    return x\n")
    with open(os.path.join(t, "meta.json"), "w") as f:
        json.dump({"fusion_contract": True, "candidate_bind": {"file": "kernel_src/fused.py"},
                   "acceptance": {"min_speedup": 1.0, "max_extra_mem_mb": 1410.0}}, f)
    hb = os.path.join(root, "hb")
    os.makedirs(os.path.join(hb, "kernel_src"))
    with open(os.path.join(hb, "kernel_src", "fused.py"), "w") as f:
        f.write("def run(x):\n    return x\n")
    with open(os.path.join(hb, "support.json"), "w") as f:
        json.dump({"phases": ["prefill_chunk"], "m_range": "1-32768", "refusals": []}, f)
    with open(os.path.join(hb, "notes.md"), "w") as f:
        f.write("design\n")
    with open(os.path.join(hb, "ut_result.json"), "w") as f:
        json.dump(ut, f)
    return t, hb


def test_handback_over_the_memory_budget_is_rejected():
    with tempfile.TemporaryDirectory() as d:
        t, hb = _handback(d, {"correctness": "pass", "final_weighted": 1.77, "extra_mem_mb": 6144.0})
        res = fh.check(t, hb)
        assert not res["ok"] and any("max_extra_mem_mb" in p for p in res["problems"])


def test_handback_within_budget_passes_and_an_unmeasured_one_is_warned():
    with tempfile.TemporaryDirectory() as d:
        t, hb = _handback(d, {"correctness": "pass", "final_weighted": 1.77, "extra_mem_mb": 64.0})
        assert fh.check(t, hb)["ok"]
    with tempfile.TemporaryDirectory() as d:
        t, hb = _handback(d, {"correctness": "pass", "final_weighted": 1.77})
        res = fh.check(t, hb)
        assert res["ok"] and any("extra_mem_mb" in w for w in res["warnings"])
