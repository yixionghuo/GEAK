"""kf_trace_digest.py on a synthetic trace with known answers (+ the muse traces when present)."""
import gzip
import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import kf_trace_digest as D

MUSE_POINTS = Path("/home/yixiongh/geak/muse/kf_reuse/eval/fusion_capture/sampling/points")


def synthetic(path: Path):
    """Two DECODE steps of 3 layers x [norm, gemm, add] + one EXTEND step launched eagerly."""
    ev, ts, corr = [], 1000.0, 1
    for step in range(2):
        start = ts
        for layer in range(3):
            for name, dur in (("rms_norm_kernel", 2.0), ("Cijk_gemm", 10.0), ("add_kernel", 1.0)):
                ev.append({"ph": "X", "cat": "kernel", "name": name, "ts": ts, "dur": dur, "pid": 1, "tid": 7,
                           "args": {"correlation": corr, "stream": 7}})
                ev.append({"ph": "X", "cat": "cuda_runtime", "name": "hipGraphLaunch", "ts": 10, "dur": 1,
                           "pid": 9, "tid": 9, "args": {"correlation": corr}})
                corr += 1
                ts += dur + 1.0
        ev.append({"ph": "X", "cat": "gpu_user_annotation", "name": "step[DECODE bs=4]", "ts": start,
                   "dur": ts - start, "pid": 1, "tid": 7})
        ts += 50
    start = ts
    ev += [{"ph": "X", "cat": "python_function", "name": "sglang/srt/layers/norm.py(10): forward",
            "ts": 5000, "dur": 100, "pid": 9, "tid": 9},
           {"ph": "X", "cat": "cpu_op", "name": "aten::mul", "ts": 5010, "dur": 20, "pid": 9, "tid": 9},
           {"ph": "X", "cat": "cuda_runtime", "name": "hipLaunchKernel", "ts": 5015, "dur": 2, "pid": 9, "tid": 9,
            "args": {"correlation": 999}},
           {"ph": "X", "cat": "kernel", "name": "mul_kernel", "ts": start, "dur": 4.0, "pid": 1, "tid": 7,
            "args": {"correlation": 999, "stream": 7}},
           {"ph": "X", "cat": "gpu_user_annotation", "name": "step[EXTEND bs=1]", "ts": start, "dur": 8.0,
            "pid": 1, "tid": 7}]
    with gzip.open(path, "wt") as f:
        json.dump({"traceEvents": ev}, f)


def test_synthetic_digest(tmp_path):
    pt = tmp_path / "traces" / "de_4"
    pt.mkdir(parents=True)
    synthetic(pt / "123-TP-0.trace.json.gz")
    synthetic(pt / "123-TP-1.trace.json.gz")
    assert D.main(["--trace-dir", str(tmp_path / "traces"), "--out", str(tmp_path / "out")]) == 0
    d = json.loads((tmp_path / "out" / "digest.json").read_text())["groups"]["de_4"]
    assert d["trace"].endswith("TP-0.trace.json.gz")           # rank 0 picked
    dec, ext = d["step_kinds"]["DECODE"], d["step_kinds"]["EXTEND"]
    assert dec["steps"] == 2 and dec["kernels_per_step"] == 9 and dec["busy_us_per_step"] == 39.0
    assert dec["layer_period"]["period"] == 3 and dec["layer_period"]["repeats"] == 3.0
    assert dec["graph_replayed"] is True
    assert dec["short_kernel_share"]["count_frac"] == pytest.approx(2 / 3, abs=1e-3)
    assert dec["idle_frac"] == pytest.approx(1 - 39 / 48, abs=1e-3)   # 9 one-us gaps inside the 48 us span
    top = {r["kernel"]: r for r in dec["top_kernels"]}
    assert top["Cijk_gemm"]["calls_per_step"] == 3 and top["Cijk_gemm"]["us_per_step"] == 30
    seq = (tmp_path / "out" / "seq_de_4_EXTEND.tsv").read_text().splitlines()
    assert seq[1].split("\t")[6:] == ["aten::mul", "sglang/srt/layers/norm.py(10): forward"]
    assert ext["steps"] == 1


def test_skips_truncated_and_kernel_less_traces(tmp_path):
    """A failed capture leaves a truncated .gz (and maybe a salvaged CPU-only JSON) next to the
    good re-capture; the digest must use the good one, whatever the names sort to."""
    pt = tmp_path / "traces" / "round_0"
    pt.mkdir(parents=True)
    good = pt / "200-TP-0.trace.json.gz"
    synthetic(good)
    os.utime(good, (1, 1))                                   # oldest
    whole = (pt / "200-TP-0.trace.json.gz").read_bytes()
    (pt / "100-TP-0.trace.json.gz").write_bytes(whole[: len(whole) // 2])   # truncated, newer
    (pt / "salvaged-TP-0.trace.json").write_text(json.dumps(
        {"traceEvents": [{"ph": "X", "cat": "cpu_op", "name": "aten::mm", "ts": 1, "dur": 1}]}))
    assert D.main(["--trace-dir", str(tmp_path / "traces"), "--out", str(tmp_path / "out")]) == 0
    d = json.loads((tmp_path / "out" / "digest.json").read_text())["groups"]["round_0"]
    assert d["trace"] == str(good) and d["step_kinds"]["DECODE"]["steps"] == 2
    (good).unlink()
    assert D.main(["--trace-dir", str(tmp_path / "traces"), "--out", str(tmp_path / "out2")]) == 3


def _step_trace(path: Path, kinds: list[str], extra_outside: float = 0.0):
    """One step per entry of `kinds` (each 2 kernels of 5 us), plus an optional kernel outside every step."""
    ev, ts = [], 1000.0
    for kind in kinds:
        start = ts
        for name in ("attn_kernel", "moe_kernel"):
            ev.append({"ph": "X", "cat": "kernel", "name": name, "ts": ts, "dur": 5.0, "pid": 1, "tid": 7,
                       "args": {"stream": 7}})
            ts += 6.0
        ev.append({"ph": "X", "cat": "gpu_user_annotation", "name": f"step[{kind} bs=1]", "ts": start,
                   "dur": ts - start, "pid": 1, "tid": 7})
        ts += 20.0
        if extra_outside:
            ev.append({"ph": "X", "cat": "kernel", "name": "_draft_topk1_partial_argmax_kernel", "ts": ts,
                       "dur": extra_outside, "pid": 1, "tid": 7, "args": {"stream": 7}})
            ts += extra_outside + 20.0
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        json.dump({"traceEvents": ev}, f)


def test_unannotated_kernels_are_reported_not_dropped(tmp_path):
    _step_trace(tmp_path / "pt" / "x-TP-0.trace.json.gz", ["VERIFY"] * 4, extra_outside=10.0)
    out = tmp_path / "out"
    assert D.main(["--trace-dir", str(tmp_path / "pt"), "--out", str(out)]) == 0
    d = json.loads((out / "digest.json").read_text())["groups"]["."]
    un = d["unannotated"]
    # 3 draft kernels sit between steps; the 4th follows the last step (window edge) and is kept apart
    assert un["kernels"] == 3 and un["busy_us"] == 30.0
    assert un["edge_kernels"] == 1 and un["edge_us"] == 10.0
    assert un["share_of_span"] == pytest.approx(30 / 70, abs=1e-4)             # 4 steps x 10 us + 30 us in between
    assert un["top_kernels"][0]["kernel"] == "_draft_topk1_partial_argmax_kernel"
    assert d["step_kinds"]["VERIFY"]["busy_us_per_step"] == 10.0     # step stats unchanged
    md = (out / "digest.md").read_text()
    assert "### UNANNOTATED: 3 kernels" in md and "Not negligible" in md and "window's edges" in md


def test_kernels_of_steps_cut_by_the_profiler_window_are_edge_not_unannotated(tmp_path):
    """A capture that starts and ends mid-step: the cut steps' kernels carry no span but are not a
    code path that skips annotation, so they must not trip the UNANNOTATED warning."""
    p = tmp_path / "pt" / "x-TP-0.trace.json.gz"
    _step_trace(p, ["VERIFY"] * 4)
    with gzip.open(p, "rt") as f:
        ev = json.load(f)["traceEvents"]
    ev += [{"ph": "X", "cat": "kernel", "name": "cut_step_tail", "ts": 10.0, "dur": 50.0, "pid": 1, "tid": 7},
           {"ph": "X", "cat": "kernel", "name": "cut_step_head", "ts": 99999.0, "dur": 50.0, "pid": 1, "tid": 7}]
    with gzip.open(p, "wt") as f:
        json.dump({"traceEvents": ev}, f)
    out = tmp_path / "out"
    assert D.main(["--trace-dir", str(tmp_path / "pt"), "--out", str(out)]) == 0
    un = json.loads((out / "digest.json").read_text())["groups"]["."]["unannotated"]
    assert un["kernels"] == 0 and un["share_of_span"] == 0 and un["edge_kernels"] == 2 and un["edge_us"] == 100.0
    assert "### UNANNOTATED" not in (out / "digest.md").read_text()


def test_trace_without_step_annotations_has_no_unannotated_section(tmp_path):
    p = tmp_path / "pt" / "x-TP-0.trace.json.gz"
    p.parent.mkdir(parents=True)
    with gzip.open(p, "wt") as f:
        json.dump({"traceEvents": [{"ph": "X", "cat": "kernel", "name": "k", "ts": 1, "dur": 3, "pid": 1, "tid": 7}]}, f)
    assert D.main(["--trace-dir", str(tmp_path / "pt"), "--out", str(tmp_path / "out")]) == 0
    d = json.loads((tmp_path / "out" / "digest.json").read_text())["groups"]["."]
    assert d["unannotated"]["kernels"] == 0 and "WINDOW" in d["step_kinds"]


def test_idle_dominated_rank_is_skipped_for_a_serving_rank(tmp_path):
    pt = tmp_path / "pt"
    _step_trace(pt / "x-TP-0-DP-0-EP-0.trace.json.gz", ["IDLE", "DRAFT"] * 3 + ["IDLE"])   # DP rank without requests
    _step_trace(pt / "x-TP-1-DP-1-EP-1.trace.json.gz", ["VERIFY", "DRAFT"] * 3)
    out = tmp_path / "out"
    assert D.main(["--trace-dir", str(pt), "--out", str(out)]) == 0
    d = json.loads((out / "digest.json").read_text())["groups"]["."]
    assert d["trace"].endswith("TP-1-DP-1-EP-1.trace.json.gz")
    assert [os.path.basename(s["trace"]) for s in d["skipped_idle_ranks"]] == ["x-TP-0-DP-0-EP-0.trace.json.gz"]
    assert d["skipped_idle_ranks"][0]["idle_share"] == pytest.approx(4 / 7, abs=1e-3)
    assert "VERIFY" in d["step_kinds"] and not d.get("idle_dominated")
    assert "Rank choice: skipped" in (out / "digest.md").read_text()


def test_all_ranks_idle_dominated_keeps_least_idle_and_flags_it(tmp_path):
    pt = tmp_path / "pt"
    _step_trace(pt / "x-TP-0.trace.json.gz", ["IDLE"] * 4)
    _step_trace(pt / "x-TP-1.trace.json.gz", ["IDLE"] * 3 + ["VERIFY"])
    out = tmp_path / "out"
    assert D.main(["--trace-dir", str(pt), "--out", str(out)]) == 0
    d = json.loads((out / "digest.json").read_text())["groups"]["."]
    assert d["trace"].endswith("TP-1.trace.json.gz") and d["idle_dominated"] is True
    assert d["ranks_checked"] == 2
    assert [os.path.basename(s["trace"]) for s in d["skipped_idle_ranks"]] == ["x-TP-0.trace.json.gz"]
    assert "IDLE-dominated" in (out / "digest.md").read_text()


def test_least_idle_rank_kept_even_when_the_last_candidate_is_idler(tmp_path):
    pt = tmp_path / "pt"
    _step_trace(pt / "x-TP-0.trace.json.gz", ["IDLE"] * 3 + ["VERIFY"])     # 75% IDLE, checked first
    _step_trace(pt / "x-TP-1.trace.json.gz", ["IDLE"] * 4)                  # 100% IDLE, last candidate
    out = tmp_path / "out"
    assert D.main(["--trace-dir", str(pt), "--out", str(out)]) == 0
    d = json.loads((out / "digest.json").read_text())["groups"]["."]
    assert d["trace"].endswith("TP-0.trace.json.gz") and d["idle_dominated"] is True
    assert [os.path.basename(s["trace"]) for s in d["skipped_idle_ranks"]] == ["x-TP-1.trace.json.gz"]


def test_explicit_single_idle_trace_is_kept_and_flagged(tmp_path):
    p = tmp_path / "pt" / "x-TP-0.trace.json.gz"
    _step_trace(p, ["IDLE"] * 3)
    out = tmp_path / "out"
    assert D.main(["--trace", str(p), "--out", str(out)]) == 0
    d = next(iter(json.loads((out / "digest.json").read_text())["groups"].values()))
    assert d["idle_dominated"] is True and d["skipped_idle_ranks"] == [] and d["ranks_checked"] == 1
    assert d["rank_choice"] == "single_trace"
    assert "passed as a single --trace" in (out / "digest.md").read_text()


def test_idle_switch_never_falls_back_to_an_older_capture_of_the_same_rank(tmp_path):
    """Two rank-0 files in one capture dir (the newer one IDLE-dominated, the older one a previous capture
    that may have run another config) and one rank-1 file: the switch must land on rank 1."""
    pt = tmp_path / "pt"
    new0, old0, r1 = pt / "200-TP-0.trace.json.gz", pt / "100-TP-0.trace.json.gz", pt / "200-TP-1.trace.json.gz"
    _step_trace(new0, ["IDLE"] * 4)
    _step_trace(old0, ["VERIFY"] * 4)
    _step_trace(r1, ["VERIFY", "DRAFT"] * 2)
    os.utime(old0, (1, 1))
    out = tmp_path / "out"
    assert D.main(["--trace-dir", str(pt), "--out", str(out)]) == 0
    d = json.loads((out / "digest.json").read_text())["groups"]["."]
    assert d["trace"] == str(r1) and d["rank_choice"] == "auto"
    assert [s["trace"] for s in d["skipped_idle_ranks"]] == [str(new0)]


def test_other_ranks_are_tried_in_ascending_rank_order_not_by_mtime(tmp_path):
    pt = tmp_path / "pt"
    _step_trace(pt / "x-TP-0.trace.json.gz", ["IDLE"] * 4)
    _step_trace(pt / "x-TP-3.trace.json.gz", ["VERIFY"] * 4)                 # newest file
    _step_trace(pt / "x-TP-1.trace.json.gz", ["VERIFY"] * 4)
    os.utime(pt / "x-TP-1.trace.json.gz", (1, 1))                           # oldest file, lowest other rank
    out = tmp_path / "out"
    assert D.main(["--trace-dir", str(pt), "--out", str(out)]) == 0
    d = json.loads((out / "digest.json").read_text())["groups"]["."]
    assert d["trace"].endswith("x-TP-1.trace.json.gz")


def test_explicit_rank_is_kept_even_when_idle_dominated(tmp_path):
    pt = tmp_path / "pt"
    _step_trace(pt / "x-TP-0.trace.json.gz", ["IDLE"] * 4)
    _step_trace(pt / "x-TP-1.trace.json.gz", ["VERIFY"] * 4)
    out = tmp_path / "out"
    assert D.main(["--trace-dir", str(pt), "--rank", "0", "--out", str(out)]) == 0
    d = json.loads((out / "digest.json").read_text())["groups"]["."]
    assert d["trace"].endswith("x-TP-0.trace.json.gz")
    assert d["rank_choice"] == "explicit_rank" and d["idle_dominated"] is True and d["skipped_idle_ranks"] == []
    assert "--rank was given" in (out / "digest.md").read_text()


def test_short_name():
    assert D.short_name("_ZN5aiter26cross_device_reduce_1stageIDF16bLi8ELb0EEEvPNS_8R") == "aiter::cross_device_reduce_1stage"
    assert D.short_name("void at::native::reduce_kernel<512, 1>(at::native::ReduceOp<float>)").startswith("at::native::reduce_kernel<512")
    assert D.short_name("_fused_norm_kernel(int, int)") == "_fused_norm_kernel"


def test_short_name_is_linear_on_hostile_mangled_names():
    # CodeQL: the old _ZN regex backtracked exponentially on '_ZN0' + '00' * n; this one never finished.
    import time
    t = time.time()
    for s in ("_ZN0" + "00" * 5000 + "!", "_ZN" + "9" * 10000, "_ZN1a" * 20000, "_ZN99x"):
        assert D.short_name(s).startswith(("_ZN", "a"))
    assert time.time() - t < 1.0
    assert D.short_name("_ZN3foo3barEv") == "foo::bar"


@pytest.mark.skipif(not MUSE_POINTS.is_dir(), reason="muse traces not on this box")
def test_muse_traces_match_parse_profile(tmp_path):
    """Cross-check: digest per-step device time x steps == the trace's kernel time inside step windows,
    and the decode layer period matches the model's layer count."""
    assert D.main(["--trace-dir", str(MUSE_POINTS), "--out", str(tmp_path)]) == 0
    g = json.loads((tmp_path / "digest.json").read_text())["groups"]
    assert set(g) == {"de_1", "de_2", "pr_16384", "pr_2571"}
    ev = D.load_events(g["de_1"]["trace"])
    steps = [e for e in ev if e.get("cat") == "gpu_user_annotation" and D.STEP_RE.match(e["name"])]
    inside = sum(k["dur"] for k in ev if k.get("ph") == "X" and k.get("cat") in D.KERNEL_CATS
                 and any(s["ts"] <= k["ts"] <= s["ts"] + s["dur"] for s in steps))
    got = sum(s["busy_us_per_step"] * s["steps"] for s in g["de_1"]["step_kinds"].values())
    assert got == pytest.approx(inside, rel=1e-3)
    verify = g["de_1"]["step_kinds"]["VERIFY"]
    assert verify["graph_replayed"] and 55 <= verify["layer_period"]["repeats"] <= 70


def test_live_model_code_names_the_classes_and_files_the_server_runs(tmp_path):
    ev = [
        # an eager step: nn.Module call -> its forward frame (platform module), plus a frame from a non-module helper
        {"ph": "X", "cat": "python_function", "name": "nn.Module: MuseSpark1xMoE_0", "ts": 100, "dur": 50, "pid": 1, "tid": 2},
        {"ph": "X", "cat": "python_function", "name": "sglang/srt/rocm_muse_spark/model.py(1070): forward",
         "ts": 100, "dur": 49, "pid": 1, "tid": 2},
        {"ph": "X", "cat": "python_function", "name": "nn.Module: MuseSpark1xMoE_1", "ts": 200, "dur": 50, "pid": 1, "tid": 2},
        {"ph": "X", "cat": "python_function", "name": "sglang/srt/rocm_muse_spark/model.py(1070): forward",
         "ts": 201, "dur": 40, "pid": 1, "tid": 2},
        {"ph": "X", "cat": "python_function", "name": "sglang/srt/models/muse_spark.py(700): _forward_experts",
         "ts": 400, "dur": 5, "pid": 1, "tid": 2},
        {"ph": "X", "cat": "kernel", "name": "k", "ts": 500, "dur": 3, "pid": 3, "tid": 3, "args": {"stream": 7}},
    ]
    p = tmp_path / "pt" / "x-TP-0-EP-0.trace.json.gz"
    p.parent.mkdir()
    with gzip.open(p, "wt") as f:
        json.dump({"traceEvents": ev}, f)
    out = tmp_path / "out"
    assert D.main(["--trace-dir", str(tmp_path / "pt"), "--out", str(out)]) == 0
    live = json.loads((out / "digest.json").read_text())["live_model_modules"]
    assert live == {"MuseSpark1xMoE": {"sglang/srt/rocm_muse_spark/model.py": 2}}
    md = (out / "digest.md").read_text()
    assert "## Live model code" in md and "`MuseSpark1xMoE` | `sglang/srt/rocm_muse_spark/model.py`" in md
    assert "models/muse_spark.py" not in md
