"""CPU tests of kf_mono.py (KernelFusion L4 MonoKernel hand-off: choose, pack, analyze, apply, engagement).

The pack is read by the MonoKernel side's own ``freeze_plan.py from-kf``; the hand-back is produced by its own
``handback.py pack`` (kernel_workflow/layer/tests/test_handback.py's synthesized layer task); the engagement
parser is compared with its ``mk_runtime.guard.parse_engagement``. So these tests break when either side's
format moves."""

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
GEAK = os.path.dirname(os.path.dirname(SCRIPTS))
LAYER = os.path.join(GEAK, "kernel_workflow", "layer")
sys.path.insert(0, SCRIPTS)

import kf_mono as KM  # noqa: E402

HAVE_LAYER = os.path.isfile(os.path.join(LAYER, "scripts", "freeze_plan.py"))
TARGET_MOD = "vllm.model_executor.models.toy"
TARGET = f"{TARGET_MOD}:ToyLayer"


def _w(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(obj if isinstance(obj, str) else json.dumps(obj, indent=1))


def _r(path):
    with open(path) as fh:
        return json.load(fh)


def l4(**kw):
    c = {"id": "l4_layer", "level": "L4", "route": "fusion", "est_gain_pct_expected": 9.0,
         "single_kernel_gain_pct_expected": 3.0, "est_gain_pct_upper": 14.0, "kernels": ["k_attn", "k_moe", "k_ar"],
         "seam": {"target_callable": f"{TARGET}.forward"}, "gain_basis": "23 launches -> 1 per layer",
         "mono": {"layer_class": TARGET, "layer_kind": "toy_kind", "layer_indices": [3, 7], "representative_index": 3,
                  "tp": 2, "cases": [
                      {"step_type": "decode", "width": 4, "context": 2048, "weight": 0.6},
                      {"step_type": "decode", "width": 8, "context": 4096, "weight": 0.3},
                      {"step_type": "prefill_chunk", "width": 512, "context": 4096, "weight": 0.1}],
                  "live_call_path": "trace frame vllm/model_executor/models/toy.py:ToyLayer.forward"}}
    for k, v in kw.items():
        if k.startswith("mono_"):
            c["mono"][k[5:]] = v
        else:
            c[k] = v
    return c


class HandoffTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="kf_mono_")
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)
        self.model = os.path.join(self.d, "model")
        os.makedirs(self.model)

    def run_handoff(self, cands, *extra, conc=8, gpus=8):
        argv = ["handoff", "--candidates", json.dumps(cands), "--conc", str(conc), "--tp", "2", "--gpus", str(gpus),
                "--model", self.model, "--framework", "vllm", "--framework-version", "0.11.2",
                "--serve-flags", "--tensor-parallel-size 2 --max-num-seqs 16", "--env", "VLLM_ROCM_USE_AITER=1 X=2",
                "--gfx", "gfx950", "--isl", "1024", "--osl", "1024", "--out", os.path.join(self.d, "mono")] + list(extra)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = KM.main(argv)
        res = json.loads(buf.getvalue())
        self.assertEqual(rc, 0 if res["ok"] else 1)
        return res

    def test_low_concurrency_l4_is_packed(self):
        r = self.run_handoff([l4(), {"id": "l2", "level": "L2", "est_gain_pct_expected": 20}])
        self.assertEqual((r["status"], r["pick"]), ("packed", "l4_layer"), r)
        pack = r["pack_dir"]
        meta = _r(os.path.join(pack, "meta.json"))
        req = _r(os.path.join(pack, "kernels", "requested_kernel.json"))
        self.assertEqual(meta["level"], "L4")
        self.assertEqual((meta["tp"], meta["required_gpu_count"], req["required_gpu_count"]), (2, 2, 2))
        self.assertEqual(meta["layer_class"], TARGET)
        self.assertEqual(meta["widths"], [4, 8, 512])
        self.assertEqual(meta["context_buckets"], [2048, 4096])
        self.assertEqual(meta["regime"]["env"], {"VLLM_ROCM_USE_AITER": "1", "X": "2"})
        self.assertEqual(meta["regime"]["engine"]["tp_size"], 2)
        self.assertEqual(meta["framework"], {"name": "vllm", "version": "0.11.2"})
        self.assertEqual(meta["workload"]["concurrency"], 8)
        self.assertAlmostEqual(r["decode_share"], 0.9)
        self.assertAlmostEqual(r["est_gain_pct_decode_only"], 8.1)
        a = _r(os.path.join(pack, "analysis.json"))
        self.assertEqual(a["candidate"]["id"], "l4_layer")
        self.assertTrue(os.path.isfile(os.path.join(pack, "HANDOFF.md")))
        self.assertTrue(os.path.isfile(os.path.join(self.d, "mono", "decision.json")))

    def test_tp_flag_is_added_to_the_serve_flags(self):
        self.assertEqual(KM.with_tp_flag("--max-num-seqs 16", "vllm", 2), "--max-num-seqs 16 --tensor-parallel-size 2")
        self.assertEqual(KM.with_tp_flag("--tp 4 --mem-fraction-static 0.8", "sglang", 4), "--tp 4 --mem-fraction-static 0.8")
        self.assertEqual(KM.with_tp_flag("--tp-size=2", "sglang", 2), "--tp-size=2")
        self.assertEqual(KM.with_tp_flag("", "sglang", 8), "--tp-size 8")

    def test_high_concurrency_is_skipped(self):
        r = self.run_handoff([l4()], conc=32)
        self.assertEqual(r["status"], "skipped")
        self.assertIn("concurrency 32 > kf_mono_max_conc 16", r["reason"])
        self.assertFalse(os.path.exists(os.path.join(self.d, "mono", "pack")))

    def test_boundary_concurrency_16_is_packed(self):
        self.assertEqual(self.run_handoff([l4()], conc=16)["status"], "packed")

    def test_not_worth_it(self):
        for cand, why in ((l4(est_gain_pct_expected=2.0), "< kf_mono_min_gain_pct 5"),
                          (l4(route="single_kernel"), "route single_kernel"),
                          (l4(single_kernel_gain_pct_expected=12.0), "<= its single-kernel route"),
                          (l4(mono_layer_class=""), "no mono.layer_class"),
                          (l4(mono_tp=4), "mono_needs_4_gpus")):
            r = self.run_handoff([cand], gpus=2)
            self.assertEqual(r["status"], "skipped", cand)
            self.assertIn(why, r["reason"])
        self.assertIn("no L4 candidate", self.run_handoff([{"id": "x", "level": "L3"}])["reason"])

    def test_min_gain_knob(self):
        self.assertEqual(self.run_handoff([l4(est_gain_pct_expected=2.0, single_kernel_gain_pct_expected=1.0)], "--min-gain", "1.5")["status"], "packed")

    def test_best_l4_wins(self):
        b = l4(id="l4_moe", est_gain_pct_expected=12.0)
        r = self.run_handoff([l4(), b])
        self.assertEqual(r["pick"], "l4_moe")
        self.assertEqual([d["worth"] for d in r["decisions"]], [True, True])

    def test_no_decode_case_is_refused(self):
        c = l4(mono_cases=[{"step_type": "target_verify", "width": 6, "context": 8192, "weight": 1.0}])
        r = self.run_handoff([c])
        self.assertEqual(r["status"], "refused")
        self.assertIn("no decode case", r["reason"])

    def test_fallback_cases_from_the_workload(self):
        r = self.run_handoff([l4(mono_cases=[])])
        meta = _r(os.path.join(r["pack_dir"], "meta.json"))
        self.assertEqual(meta["cases"], [{"sig": "decode_w8_ctx2048", "step_type": "decode", "width": 8,
                                          "context": 2048, "weight": 1.0}])
        self.assertIn("fallback", meta["workload"]["cases_source"])

    def test_topk_json_file(self):
        p = os.path.join(self.d, "topk.json")
        _w(p, {"candidates": [l4()], "recommended": []})
        argv = ["handoff", "--candidates", p, "--conc", "4", "--tp", "2", "--gpus", "2", "--model", self.model,
                "--framework", "sglang", "--out", os.path.join(self.d, "m2")]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(KM.main(argv), 0)
        meta = _r(os.path.join(self.d, "m2", "pack", "meta.json"))
        self.assertEqual(meta["regime"]["serve_flags"], "--tp-size 2")

    @unittest.skipUnless(HAVE_LAYER, "kernel_workflow/layer not in this checkout")
    def test_downstream_reader_accepts_the_pack(self):
        r = self.run_handoff([l4()], "--downstream-check")
        self.assertTrue(r["downstream"]["ok"], r["downstream"])
        self.assertEqual(r["downstream"]["excluded_step_types"], ["prefill_chunk"])
        self.assertEqual(r["downstream"]["decode_cases"], 2)

    @unittest.skipUnless(HAVE_LAYER, "kernel_workflow/layer not in this checkout")
    def test_freeze_plan_from_kf_writes_the_spec(self):
        """The real MonoKernel entry: freeze_plan.py from-kf <our pack> -> freeze_spec.json (as its own tests run it)."""
        r = self.run_handoff([l4()])
        out = os.path.join(self.d, "eval", "layers", "toy", "freeze_spec.json")
        env = dict(os.environ, MK_FW_DETECT="off")
        p = subprocess.run([sys.executable, os.path.join(LAYER, "scripts", "freeze_plan.py"), "from-kf", r["pack_dir"],
                            "--out", out, "--gpu-lock", "/dev/null", "--gpu-pool", "0", "--tp-groups", "0+1"],
                           env=env, capture_output=True, text=True, timeout=300)
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        spec = _r(out)
        self.assertEqual(spec["tp"], 2)
        self.assertEqual(spec["widths"], [4, 8])          # decode cases only (K3)
        self.assertEqual(spec["kf"]["excluded_step_types"], ["prefill_chunk"])
        self.assertEqual(spec["kf"]["required_gpu_count"], 2)
        self.assertEqual(spec["target"], TARGET)
        self.assertEqual(spec["layer_indices"], [3, 7])
        wl = _r(os.path.join(os.path.dirname(out), "kf_workload.json"))
        self.assertAlmostEqual(sum(wl["weights"].values()), 1.0)

    @unittest.skipUnless(HAVE_LAYER, "kernel_workflow/layer not in this checkout")
    def test_downstream_reader_refuses_target_verify_only(self):
        c = l4(mono_cases=[{"step_type": "target_verify", "width": 6, "context": 8192, "weight": 1.0}])
        r = self.run_handoff([c], "--downstream-check")
        self.assertFalse(r["downstream"]["ok"])
        self.assertIn("no decode case", r["downstream"]["problem"])


# ---------------------------------------------------------------------------
# hand-back: the MonoKernel side's own pack of a synthesized task
# ---------------------------------------------------------------------------

if HAVE_LAYER:
    sys.path.insert(0, os.path.join(LAYER, "scripts"))
    sys.path.insert(0, os.path.join(LAYER, "tests"))
    import test_handback as THB  # noqa: E402
    import handback as HB  # noqa: E402

    ADAPTER = THB.ADAPTER.replace("from toyfw.layer import ToyLayer as _Base", f"from {TARGET_MOD} import ToyLayer as _Base")

    class _Synth(THB.HandbackBase):
        """test_handback's task, its layer class moved into a (stubbed) vllm module."""
        def runTest(self):  # noqa: N802 -- instantiated by hand, never collected
            pass

    def mono_handback(case):
        """(handback dir, task dir) packed by handback.py from test_handback's synthesized task (removed when the
        test case ``case`` ends)."""
        t = _Synth()
        t.setUp()
        meta = _r(os.path.join(t.task, "meta.json"))
        meta["candidate_bind"]["target"] = TARGET
        meta["target_callable"] = f"{TARGET}.forward"
        meta["framework"] = {"name": "vllm", "version": "0.11.2"}
        _w(os.path.join(t.task, "meta.json"), meta)
        _w(os.path.join(t.task, "kernel_src", "mk_adapter.py"), ADAPTER)
        t.install_winner()
        case.addCleanup(t.doCleanups)
        r = t.pack()
        assert r["ok"], r["problems"]
        return t.out, t.task


def pack_for(d, cases=None, fw_version="0.11.2", tp=2):
    pack = os.path.join(d, "pack")
    meta = {"level": "L4", "tp": tp, "layer_class": TARGET, "framework": {"name": "vllm", "version": fw_version},
            "regime": {"framework": "vllm"},
            "cases": cases if cases is not None else [
                {"sig": "decode_w1_ctx1024", "step_type": "decode", "width": 1, "context": 1024, "weight": 0.5},
                {"sig": "decode_w2_ctx2048", "step_type": "decode", "width": 2, "context": 2048, "weight": 0.2},
                {"sig": "decode_w4_ctx2048", "step_type": "decode", "width": 4, "context": 2048, "weight": 0.2},
                {"sig": "prefill_w512_ctx2048", "step_type": "prefill_chunk", "width": 512, "context": 2048,
                 "weight": 0.1}]}
    _w(os.path.join(pack, "meta.json"), meta)
    _w(os.path.join(pack, "analysis.json"), {"est_gain_pct_expected": 10.0})
    return pack


@unittest.skipUnless(HAVE_LAYER, "kernel_workflow/layer not in this checkout")
class AnalyzeTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="kf_mono_an_")
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)
        self.hb, self.task = mono_handback(self)
        self.pack = pack_for(self.d)

    def an(self, **kw):
        return KM.analyze(self.hb, kw.pop("pack", self.pack), out=os.path.join(self.d, "an"), **kw)

    def test_mono_packed_handback_is_applicable(self):
        r = self.an()
        self.assertTrue(r["ok"], r["problems"])
        self.assertEqual(r["verdict"], "apply")
        self.assertEqual(r["bind"]["target"], TARGET)
        self.assertEqual(r["bind"]["impl_attr"], "MkToyLayer")
        self.assertEqual(r["speedup_vs_native"], 1.8)
        self.assertEqual((r["launches_per_layer"], r["native_launches_per_layer"]), (1, 23))
        self.assertEqual(r["kernel_src_sha256"], _r(os.path.join(self.hb, "ut_result.json"))["kernel_src_sha256"])
        # support.json: widths [1, 2], max_context 2048, decode only
        cov = {c["sig"]: c for c in r["coverage"]}
        self.assertTrue(cov["decode_w1_ctx1024"]["supported"])
        self.assertTrue(cov["decode_w2_ctx2048"]["supported"])
        self.assertIn("width 4", cov["decode_w4_ctx2048"]["reason"])
        self.assertEqual(cov["prefill_w512_ctx2048"]["reason"], "prefill / extend")
        self.assertAlmostEqual(r["covered_weight_share"], 0.7)
        self.assertAlmostEqual(r["est_e2e_gain_pct"], 7.0)
        self.assertIn("LoRA adapters", [x["what"] for x in r["refusals"]])
        self.assertTrue(any("key-design" in w for w in r["warnings"]))   # the packer's notes stub
        md = open(os.path.join(self.d, "an", "ANALYSIS.md")).read()
        self.assertIn("apply", md.splitlines()[0])
        self.assertIn("| decode_w4_ctx2048 | decode | 4 | 2048 | 0.2 | no: width 4 not in support.widths |", md)

    def test_mono_check_runs_the_monokernel_sides_check(self):
        r = self.an(task=self.task, run_mono_check=True)
        self.assertIsNotNone(r["mono_check"])
        self.assertTrue(r["mono_check"]["ok"], r["mono_check"])
        self.assertTrue(r["ok"], r["problems"])

    def test_without_handback_json_the_bind_comes_from_the_adapter(self):
        os.remove(os.path.join(self.hb, "handback.json"))
        r = self.an()
        self.assertTrue(r["ok"], r["problems"])
        self.assertEqual(r["bind"]["source"], "adapter AST")
        self.assertEqual((r["bind"]["target"], r["bind"]["impl_attr"]), (TARGET, "MkToyLayer"))
        self.assertTrue(any("no handback.json" in w for w in r["warnings"]))

    def test_edited_kernel_is_rejected(self):
        with open(os.path.join(self.hb, "kernel_src", f"mk_{THB.KIND}.py"), "a") as fh:
            fh.write("# edited after the gate\n")
        r = self.an()
        self.assertFalse(r["apply"])
        self.assertTrue(any("changed since pack" in p for p in r["problems"]))
        self.assertTrue(any("ut_result.json gated" in p for p in r["problems"]))

    def test_template_placeholder_is_rejected(self):
        _w(os.path.join(self.hb, "ut_result.json"), {"note": "replace with run/ut_result.json"})
        os.remove(os.path.join(self.hb, "handback.json"))
        r = self.an()
        self.assertIn("ut_result.json is the template placeholder, not a gate result", r["problems"])

    def test_framework_version_mismatch_is_rejected(self):
        r = self.an(pack=pack_for(os.path.join(self.d, "p2"), fw_version="0.12.0"))
        self.assertTrue(any("runtime guard refuses" in p for p in r["problems"]), r["problems"])
        self.assertTrue(self.an(fw_version="0.11.2")["ok"])

    def test_tp_mismatch_and_no_coverage(self):
        r = self.an(pack=pack_for(os.path.join(self.d, "p3"), tp=4, cases=[
            {"sig": "tv", "step_type": "target_verify", "width": 6, "context": 1024, "weight": 1.0}]))
        self.assertTrue(any("does not cover the deployment's TP 4" in p for p in r["problems"]))
        self.assertIn("support.json covers none of the pack's workload cases", r["problems"])

    def test_slower_kernel_is_rejected(self):
        ut = _r(os.path.join(self.hb, "ut_result.json"))
        ut["speedup"] = 0.93
        _w(os.path.join(self.hb, "ut_result.json"), ut)
        os.remove(os.path.join(self.hb, "handback.json"))
        r = self.an()
        self.assertIn("layer speedup 0.93x vs native <= 1", r["problems"])

    def test_wrong_adapter_parent(self):
        p = os.path.join(self.hb, "kernel_src", "mk_adapter.py")
        _w(p, open(p).read().replace("(_Base)", "(object)"))
        os.remove(os.path.join(self.hb, "handback.json"))
        r = self.an()
        self.assertFalse(r["ok"])
        self.assertTrue(any("cannot tell the adapter class" in x for x in r["problems"]), r["problems"])


# ---------------------------------------------------------------------------
# apply: the overlay, imported for real against a stub framework
# ---------------------------------------------------------------------------

FAKE_LAYER = '''
class ToyLayer:
    def forward(self, x):
        return x + 1


class ToyModel:
    def __init__(self):
        self.layers = [ToyLayer() for _ in range(2)]   # module-global lookup at build time
'''
SIMPLE_ADAPTER = f'''import os
import sys

from {TARGET_MOD} import ToyLayer as _Base

_HERE = os.path.dirname(os.path.abspath(__file__))
_KS = (_HERE if os.path.isfile(os.path.join(_HERE, "mk_runtime", "__init__.py"))
       else os.path.join(os.environ.get("MK_TASK_DIR") or os.path.dirname(_HERE), "kernel_src"))
if _KS not in sys.path:
    sys.path.insert(0, _KS)
import mk_toy  # noqa: E402


class MkToyLayer(_Base):
    def forward(self, x):
        return mk_toy.run(x)
'''
INIT = '''import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_KS = os.path.join(_HERE, "kernel_src")


def prepare(ctx):
    if _KS not in sys.path:
        sys.path.insert(0, _KS)
    import mk_toy
    mk_toy.PREPARED.append(dict(ctx))
    return None
'''


def simple_handback(root, adapter=SIMPLE_ADAPTER):
    hb = os.path.join(root, "hb")
    _w(os.path.join(hb, "kernel_src", "mk_adapter.py"), adapter)
    _w(os.path.join(hb, "kernel_src", "mk_toy.py"), "PREPARED = []\n\n\ndef run(x):\n    return x + 100\n")
    _w(os.path.join(hb, "kernel_src", "mk_runtime", "__init__.py"), "")
    _w(os.path.join(hb, "init.py"), INIT)
    _w(os.path.join(hb, "support.json"), {"phases": ["decode"], "widths": [1, 2], "max_context": 4096, "tp": [2],
                                          "ep": [1], "required_gpu_count": 2, "dtypes": {}, "layers": [3],
                                          "refusals": ["prefill / extend"]})
    _w(os.path.join(hb, "notes.md"), "# notes\n")
    ks = KM.tree_sha(os.path.join(hb, "kernel_src"))
    _w(os.path.join(hb, "ut_result.json"), {"status": "PASS", "kernel_src_sha256": ks, "speedup": 1.5,
                                            "required_gpu_count": 2})
    return hb


def fake_framework(root):
    fw = os.path.join(root, "fw")
    _w(os.path.join(fw, "vllm", "__init__.py"), "")
    _w(os.path.join(fw, "vllm", "model_executor", "__init__.py"), "")
    _w(os.path.join(fw, "vllm", "model_executor", "models", "__init__.py"), "")
    _w(os.path.join(fw, "vllm", "model_executor", "models", "toy.py"), FAKE_LAYER)
    return fw


def run_with(overlay, fw, code):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([overlay, fw]), RANK="0")
    env.pop("PYTHONSAFEPATH", None)
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)


class ApplyTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="kf_mono_ap_")
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)
        self.fw = fake_framework(self.d)
        self.hb = simple_handback(self.d)
        self.env = mock.patch.dict(os.environ, {"PYTHONPATH": self.fw})
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_overlay_rebinds_the_layer_class_and_runs_prepare(self):
        an = KM.analyze(self.hb, pack_for(self.d), out=os.path.join(self.d, "an"))
        self.assertTrue(an["apply"], an["problems"])
        cand = os.path.join(self.d, "overlay", "cand_mono")
        r = KM.apply(self.hb, cand, analysis=os.path.join(self.d, "an", "analysis.json"), check_import=True)
        self.assertTrue(r["ok"], r)
        self.assertTrue(r["import_check"]["ok"], r["import_check"])
        self.assertEqual(r["engagement"], "loader")      # no mk_runtime/guard.py in this kernel_src
        man = _r(os.path.join(cand, "_overlay_manifest.json"))
        self.assertEqual(man["rebinds"], [{"target": TARGET, "impl_module": r["rebind"]["impl_module"],
                                           "impl_attr": "MkToyLayer"}])
        # the live effect: the model built after the import holds the adapter, which runs the kernel
        p = run_with(cand, self.fw, "from vllm.model_executor.models import toy\n"
                                    "m = toy.ToyModel()\n"
                                    "import mk_toy\n"
                                    "print(type(m.layers[0]).__name__, m.layers[0].forward(1), len(mk_toy.PREPARED),"
                                    " mk_toy.PREPARED[0]['tp'])\n")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout.split(), ["MkToyLayer", "101", "1", "2"])
        self.assertIn('[geak_mono] {"event": "bound"', p.stderr)
        eng = KM.engagement([p.stderr], 1)
        self.assertTrue(eng["ok"], eng)
        self.assertEqual(eng["verdict"], "loader_only")
        # without the overlay: native
        p = run_with("", self.fw, "from vllm.model_executor.models import toy\nprint(toy.ToyModel().layers[0].forward(1))")
        self.assertEqual(p.stdout.strip(), "2")

    def test_compounds_on_the_base_overlay(self):
        base = os.path.join(self.d, "overlay", "accepted")
        _w(os.path.join(base, "fast_norm.py"), "def rms(x):\n    return x\n")
        subprocess.run([sys.executable, KM.OVERLAY_SETUP, "add-rebind", "--overlay", base, "--target",
                        "vllm.model_executor.models.toy:helper", "--impl-module", "fast_norm", "--impl-attr", "rms"],
                       check=True, capture_output=True)
        cand = os.path.join(self.d, "overlay", "cand_mono")
        r = KM.apply(self.hb, cand, base=base)
        self.assertTrue(r["ok"], r)
        man = _r(os.path.join(cand, "_overlay_manifest.json"))
        self.assertEqual([e["target"] for e in man["rebinds"]], ["vllm.model_executor.models.toy:helper", TARGET])
        self.assertTrue(os.path.isfile(os.path.join(cand, "fast_norm.py")))
        self.assertTrue(os.path.isfile(os.path.join(cand, "geak_mono", os.path.basename(r["handback_copy"]),
                                                    "kernel_src", "mk_adapter.py")))
        # the overlay check the workflow runs before banking a fusion candidate
        sys.path.insert(0, SCRIPTS)
        import fusion_overlay_check as FOC
        _w(os.path.join(cand, "integrate_result.json"), {"gate": "accepted", "ab_complete": True,
                                                         "accepted_overlay": cand})
        v = FOC.validate_overlay(cand, base, self.d)
        self.assertTrue(v["ok"], v["problems"])
        # a second, different MonoKernel on top is refused
        other = simple_handback(os.path.join(self.d, "x"), SIMPLE_ADAPTER.replace("ToyLayer as _Base", "ToyModel as _Base"))
        r2 = KM.apply(other, os.path.join(self.d, "overlay", "cand2"), base=cand)
        self.assertFalse(r2["ok"])
        self.assertIn("already binds another MonoKernel", r2["problems"][0])

    def test_rejected_analysis_is_not_applied(self):
        _w(os.path.join(self.d, "an.json"), {"apply": False, "problems": ["layer speedup 0.9x vs native <= 1"]})
        r = KM.apply(self.hb, os.path.join(self.d, "c"), analysis=os.path.join(self.d, "an.json"))
        self.assertFalse(r["ok"])
        self.assertIn("0.9x", r["problems"][0])
        self.assertFalse(os.path.exists(os.path.join(self.d, "c")))

    def test_a_broken_kernel_falls_back_to_native(self):
        with open(os.path.join(self.hb, "kernel_src", "mk_toy.py"), "w") as fh:
            fh.write("raise ImportError('no flydsl here')\n")
        cand = os.path.join(self.d, "c")
        r = KM.apply(self.hb, cand, check_import=True)
        self.assertFalse(r["ok"])                       # the import check sees the native class
        p = run_with(cand, self.fw, "from vllm.model_executor.models import toy\nprint(toy.ToyModel().layers[0].forward(1))")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout.strip(), "2")        # native, server alive
        self.assertIn('"event": "refused"', p.stderr)
        eng = KM.engagement([p.stderr], 1)
        self.assertFalse(eng["ok"])
        self.assertIn("loader refused", eng["reason"])

    @unittest.skipUnless(HAVE_LAYER, "kernel_workflow/layer not in this checkout")
    def test_mono_packed_handback_applies(self):
        hb, _ = mono_handback(self)
        cand = os.path.join(self.d, "cm")
        r = KM.apply(hb, cand)
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["rebind"]["impl_attr"], "MkToyLayer")
        self.assertEqual(r["tp"], 2)
        # its kernel needs flydsl: on this CPU box the loader refuses to native (never crashes the import)
        p = run_with(cand, self.fw, "from vllm.model_executor.models import toy\nprint(toy.ToyModel().layers[0].forward(1))")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout.strip(), "2")


# ---------------------------------------------------------------------------
# kf_mono_lane.js: the nested workflow's fixed commands, executed for real
# ---------------------------------------------------------------------------

NODE = os.environ.get("KF_NODE") or shutil.which("node")


@unittest.skipUnless(NODE, "node not found (set KF_NODE)")
class LaneScriptTest(unittest.TestCase):
    """kf_mono_lane.js on GEAK's runtime (kf_mono_lane_run.mjs): every "Run EXACTLY" command it writes runs here,
    so a flag the script passes and kf_mono.py does not take, or a result field the script reads and kf_mono.py
    does not print, fails this test."""

    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="kf_mono_lane_")
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)
        self.model = os.path.join(self.d, "model")
        os.makedirs(self.model)
        self.fw = fake_framework(self.d)

    def lane(self, answers=None, **a):
        a = dict({"workflow_dir": os.path.dirname(SCRIPTS), "kernel_workflow_dir": os.path.join(GEAK, "kernel_workflow"),
                  "out": os.path.join(self.d, "mono"), "framework": "vllm", "tp": 2}, **a)
        env = dict(os.environ, PATH=os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", ""),
                   KF_LANE_ANSWERS=json.dumps(answers or {}), MK_FW_DETECT="off")
        p = subprocess.run([NODE, os.path.join(SCRIPTS, "kf_mono_lane_run.mjs"), json.dumps(a)], env=env,
                           capture_output=True, text=True, timeout=900)
        self.assertEqual(p.returncode, 0, p.stderr)
        r = json.loads(p.stdout.strip().splitlines()[-1])
        self.assertTrue(r["ok"], r["error"])
        return r

    def prep(self, **kw):
        cand = l4(mono_cases=[{"step_type": "decode", "width": 1, "context": 1024, "weight": 0.7},
                              {"step_type": "decode", "width": 2, "context": 2048, "weight": 0.3}],
                  mono_layer_indices=[3], mono_representative_index=3)
        return self.lane(step="prep", candidates=[cand], conc=kw.pop("conc", 2), max_conc=16, min_gain_pct=5, gpus=8,
                         model_path=self.model, framework_version="0.11.2", serve_flags="--max-num-seqs 16",
                         env="VLLM_ROCM_USE_AITER=1", gfx="gfx950", isl=1024, osl=512, workload_kind="synthetic", **kw)

    def test_prep_packs_and_land_applies(self):
        r = self.prep(freeze=False)
        res = r["result"]
        self.assertEqual(res["status"], "packed", r)
        self.assertEqual([c["label"] for c in r["calls"]], ["Handoff kf_mono:handoff"])
        self.assertEqual(r["calls"][0]["rc"], 0, r["calls"][0])
        meta = _r(os.path.join(res["pack_dir"], "meta.json"))
        self.assertEqual(meta["layer_class"], TARGET)
        self.assertIn("--tensor-parallel-size 2", " ".join(meta["regime"]["serve_flags"])
                      if isinstance(meta["regime"]["serve_flags"], list) else meta["regime"]["serve_flags"])
        self.assertTrue(res["handoff"]["downstream"]["ok"], res["handoff"]["downstream"])
        hb = simple_handback(self.d)
        base = os.path.join(self.d, "base_overlay")
        os.makedirs(base)
        land = self.lane(step="land", handback=hb, pack_dir=res["pack_dir"], base_overlay=base, framework_version="0.11.2")
        lr = land["result"]
        self.assertEqual([c["label"] for c in land["calls"]], ["Analyze kf_mono:analyze", "Apply kf_mono:apply"])
        self.assertEqual(lr["status"], "applied", land)
        self.assertEqual(lr["target"], TARGET)
        self.assertEqual(lr["analysis"]["verdict"], "apply")
        self.assertIn("--import-check", land["calls"][1]["cmd"])   # on by default; skipped where vllm is absent
        self.assertTrue(os.path.isfile(os.path.join(self.d, "mono", "analysis", "ANALYSIS.md")))
        p = run_with(lr["cand_overlay"], self.fw, "from vllm.model_executor.models import toy\n"
                     "print(type(toy.ToyModel().layers[0]).__name__)")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout.strip().splitlines()[-1], "MkToyLayer")

    def test_prep_above_the_concurrency_cap_is_skipped(self):
        r = self.prep(conc=32, freeze=True)
        self.assertEqual(r["result"]["status"], "skipped", r)
        self.assertEqual([c["label"] for c in r["calls"]], ["Handoff kf_mono:handoff"])

    def test_freeze_and_verify_briefs(self):
        task = os.path.join(self.d, "mono", "layers", "toy_kind_tp2")
        r = self.lane(answers={"Freeze kf_mono:freeze": {"ok": True, "task_dir": task, "status": "frozen"},
                               "Verify kf_mono:verify": {"ok": False, "reason": "stub timing 1.3 outside 0.90-1.10"}},
                      step="prep", candidates=[l4(mono_cases=[{"step_type": "decode", "width": 1, "context": 1024,
                                                               "weight": 1}])], conc=2, gpus=8, model_path=self.model,
                      framework_version="0.11.2", freeze=True, tp_group="6+7")
        res = r["result"]
        self.assertEqual(res["status"], "verify_failed", r)
        self.assertIn("stub timing", res["reason"])
        self.assertEqual([c["label"] for c in r["calls"]],
                         ["Handoff kf_mono:handoff", "Freeze kf_mono:freeze", "Verify kf_mono:verify"])

    def test_rejected_handback_is_not_applied(self):
        res = self.prep(freeze=False)["result"]
        hb = simple_handback(self.d)
        _w(os.path.join(hb, "kernel_src", "mk_toy.py"), "def run(x):\n    return x\n")   # edited after the gate
        land = self.lane(step="land", handback=hb, pack_dir=res["pack_dir"])
        self.assertEqual(land["result"]["status"], "rejected", land)
        self.assertEqual([c["label"] for c in land["calls"]], ["Analyze kf_mono:analyze"])
        self.assertIn("ut_result.json gated", land["result"]["reason"])


# ---------------------------------------------------------------------------
# engagement
# ---------------------------------------------------------------------------

def gline(event, rank, **kw):
    d = {"event": event, "rank": rank, "pid": 100 + rank, "framework": "sglang", "category": kw.get("category"),
         "reason": kw.get("reason"), "fallback": "none" if event == "engaged" else "native"}
    return "[2026-12-03 10:00:00 TP%d] [mk_guard] %s" % (rank, json.dumps(d))


class EngagementTest(unittest.TestCase):
    def test_verdicts(self):
        ok = "\n".join(gline("engaged", r) for r in (0, 1))
        self.assertEqual(KM.engagement([ok], 2)["verdict"], "engaged")
        self.assertTrue(KM.engagement([ok], 2)["ok"])
        part = KM.engagement([gline("engaged", 0)], 2)
        self.assertEqual((part["verdict"], part["ok"], part["missing_ranks"]), ("partial", False, [1]))
        ref = KM.engagement([gline("engaged", 0), gline("refused", 1, category="layout", reason="layout: strides")], 2)
        self.assertEqual((ref["verdict"], ref["ok"]), ("refused", False))
        self.assertIn("refused_layout", ref["reason"])
        none = KM.engagement(["INFO server up"], 2)
        self.assertEqual((none["verdict"], none["ok"]), ("no_line", False))
        # the logs of several workers are read together
        self.assertTrue(KM.engagement([gline("engaged", 0), gline("engaged", 1)], 2)["ok"])

    @unittest.skipUnless(HAVE_LAYER, "kernel_workflow/layer not in this checkout")
    def test_same_verdicts_as_the_runtime_guard(self):
        sys.path.insert(0, os.path.join(LAYER, "runtime"))
        from mk_runtime import guard
        for text in ("\n".join(gline("engaged", r) for r in (0, 1)), gline("engaged", 0),
                     gline("engaged", 0) + "\n" + gline("refused", 1, category="weights", reason="w"), "nothing"):
            mine, theirs = KM.engagement([text], 2), guard.parse_engagement(text, world=2)
            self.assertEqual(mine["verdict"], theirs["verdict"])
            self.assertEqual(mine["ranks"], theirs["ranks"])
            self.assertEqual(mine["missing_ranks"], theirs["missing_ranks"])


if __name__ == "__main__":
    unittest.main()
