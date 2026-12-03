#!/usr/bin/env python3
"""KernelFusion L4 MonoKernel hand-off: choose, pack, analyze the hand-back, apply it back. Stdlib only.

KF (the fusion profile) ranks L4 = one whole decoder layer in one persistent kernel. With ``kf_mono_mode`` the
workflow hands the chosen layer to the MonoKernel side (``kernel_workflow/layer``) as a KF L4 info pack, takes back
the hand-back directory (``kernel_workflow/layer/docs/handback.md``), analyzes it and overlays it into the serving
stack (vLLM or SGLang) for the e2e A/B. What happens on the MonoKernel side is not this script's business.

    kf_mono.py handoff  --candidates JSON --conc C --tp N --gpus G --model M --framework sglang|vllm \\
                        --serve-flags STR [--env JSON] [--gfx gfx950] [--isl I --osl O] --out DIR \\
                        [--max-conc 16] [--min-gain 5] [--framework-version V] [--downstream-check]
    kf_mono.py analyze  --handback D [--pack P] [--task T] [--out DIR] [--framework-version V] [--mono-check]
    kf_mono.py apply    --handback D --out CAND [--base-overlay CUR] [--analysis DIR/analysis.json] [--import-check]
    kf_mono.py engagement --tp N LOG [LOG ...]

Every command prints ONE JSON object and exits 0 when its ``ok`` is true, else 1.

handoff  -- selection ("is L4 worth it here"): concurrency <= --max-conc, an L4 candidate whose route is fusion,
            est_gain_pct_expected >= --min-gain and above its single-kernel route, a decoder-layer seam
            (``mono.layer_class``), TP <= the GPUs this run has, and at least one decode case (the layer UT freezes
            decode only, handback.md §4 K3). The best one is packed into ``<out>/pack``: ``meta.json`` +
            ``kernels/requested_kernel.json`` (the fields ``freeze_plan.py from-kf`` reads), ``analysis.json`` (why
            this layer, the gain estimate) and ``HANDOFF.md`` (what to hand back). ``--downstream-check`` also runs
            the in-tree ``freeze_plan.kf_init_args`` on the pack (the MonoKernel side's own reader).
analyze  -- the hand-back against its template (kernel_src/, support.json, init.py, ut_result.json, notes.md;
            handback.json optional): file set and hashes, support.json schema, the gate result and the kernel_src
            sha it gated, the adapter (a subclass of the native layer class), framework / TP match with the pack,
            per-case coverage of the pack's workload (support.json ranges and refusals), the notes, and an
            expected e2e gain. Writes ``<out>/analysis.json`` + ``<out>/ANALYSIS.md``. ``--mono-check --task T``
            adds the MonoKernel side's own ``handback.py check`` (CPU).
apply    -- a candidate overlay = the base overlay + the hand-back under ``geak_mono/<slug>/`` + a loader module
            ``_geak_mono_<slug>.py`` + one ``add-rebind`` of the native layer class to the adapter class
            (``overlay_setup.py``: applied right after the layer's module is imported, before the model is
            built and before the KV cache exists; the loader runs ``init.py prepare(ctx)`` first).
engagement -- the serving log's ``[mk_guard] {...}`` lines (the hand-back's runtime guard, one per TP worker)
            and the loader's ``[geak_mono] {...}`` lines: engaged on every rank, refused, or never ran.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
GEAK = os.path.dirname(os.path.dirname(HERE))
LAYER_SCRIPTS = os.path.join(GEAK, "kernel_workflow", "layer", "scripts")
OVERLAY_SETUP = os.path.join(HERE, "overlay_setup.py")

PACK_SCHEMA = "geak.kf_mono_pack/1"
ANALYSIS_SCHEMA = "geak.kf_mono_analysis/1"
HB_FILES = ("support.json", "init.py", "ut_result.json", "notes.md")
HB_MANIFEST = "handback.json"
# support.json: the template's keys (knowledge/handback_template/support.json) and their JSON types;
# framework / kv_layout are the MonoKernel side's extension keys (handback.md §4.1)
SUPPORT_TYPES = {"phases": list, "widths": list, "max_context": int, "tp": list, "ep": list,
                 "required_gpu_count": int, "dtypes": dict, "layers": (list, str), "refusals": list}
SUPPORT_EXT = {"framework": (dict, list), "kv_layout": (dict, type(None))}
NOTES_HEADINGS = ("fused", "design", "accuracy", "unsupported")
DECODE = {"", "decode"}
FRAMEWORKS = ("sglang", "vllm")
ENGAGE_TAG = "[mk_guard] "
LOADER_TAG = "[geak_mono] "


def _load(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def _dump(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w") as fh:
        json.dump(obj, fh, indent=1, default=str)
        fh.write("\n")
    os.replace(path + ".tmp", path)


def _write(path, text):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(text)


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_sha(root):
    """``fuse_gate.tree_sha``: sha256 over (relative path, file sha256) of a tree, __pycache__ / *.pyc excluded."""
    entries = []
    for d, dirs, fs in os.walk(root):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        entries += [os.path.join(d, f) for f in fs if not f.endswith(".pyc")]
    h = hashlib.sha256()
    for p in sorted(entries):
        h.update(os.path.relpath(p, root).encode() + b"\0")
        h.update(_sha(p).encode() if os.path.isfile(p) else b"-")
    return h.hexdigest()


def _files(root):
    out = []
    for d, dirs, fs in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x != "__pycache__")
        out += [os.path.relpath(os.path.join(d, f), root) for f in fs if not f.endswith(".pyc")]
    return sorted(out)


def _slug(s):
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(s or "")).strip("_") or "layer"


def _num(v, d=None):
    try:
        return float(v) if v is not None and v != "" and not isinstance(v, bool) else d
    except (TypeError, ValueError):
        return d


def _jarg(s, what, default=None):
    if s is None or s == "":
        return default
    if os.path.isfile(s):
        return _load(s, default)
    try:
        return json.loads(s)
    except ValueError as e:
        raise SystemExit(f"--{what}: not JSON and not a file ({e})")


def _env_dict(s):
    """``--env``: a JSON object, or the workflow's ``K=V K=V`` string."""
    if not s:
        return {}
    if s.strip().startswith("{"):
        return {str(k): str(v) for k, v in json.loads(s).items()}
    out = {}
    for tok in shlex.split(s):
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def framework_version(name):
    try:
        from importlib import metadata
        return metadata.version(name)
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# handoff: selection + pack
# ---------------------------------------------------------------------------

def _ctx_bucket(n, q=1024):
    n = int(max(1, n))
    return ((n + q - 1) // q) * q


def default_cases(conc, isl, osl):
    """No ``mono.cases`` from the analysis: one decode case at the run's concurrency and its mid-decode context."""
    ctx = _ctx_bucket((isl or 1024) + max(1, (osl or 0)) // 2)
    return [{"sig": f"decode_w{conc}_ctx{ctx}", "step_type": "decode", "width": int(conc), "context": ctx,
             "weight": 1.0}]


def _cases(mono, conc, isl, osl):
    raw = mono.get("cases") or []
    src = "fusion analysis (mono.cases)"
    if not raw:
        raw, src = default_cases(conc, isl, osl), f"fallback: one decode case at conc={conc}, isl={isl}, osl={osl}"
    cases = []
    for c in raw:
        st = str(c.get("step_type") or "decode")
        w, ctx = int(c["width"]), int(c["context"])
        cases.append({"sig": c.get("sig") or f"{st}_w{w}_ctx{ctx}", "step_type": st, "width": w, "context": ctx,
                      "weight": float(c.get("weight", 0.0))})
    tot = sum(c["weight"] for c in cases)
    if tot <= 0:
        for c in cases:
            c["weight"] = 1.0 / len(cases)
    return cases, src


def judge(c, conc, max_conc, min_gain, tp, gpus):
    """``(ok, reason)``: is this L4 candidate worth a MonoKernel hand-off in this run."""
    if conc > max_conc:
        return False, f"concurrency {conc} > kf_mono_max_conc {max_conc}: L4 pays off at low concurrency only"
    if str(c.get("route") or "fusion") == "single_kernel":
        return False, "route single_kernel: the analysis found no gain over optimizing the kernels one by one"
    est = _num(c.get("est_gain_pct_expected"), 0.0)
    single = _num(c.get("single_kernel_gain_pct_expected"))
    if est < min_gain:
        return False, f"est_gain_pct_expected {est:g}% < kf_mono_min_gain_pct {min_gain:g}%"
    if single is not None and est <= single:
        return False, f"est_gain_pct_expected {est:g}% <= its single-kernel route {single:g}%"
    mono = c.get("mono") if isinstance(c.get("mono"), dict) else {}
    if not mono.get("layer_class") or ":" not in str(mono.get("layer_class")):
        return False, "no mono.layer_class (<module>:<DecoderLayerClass>): no decoder-layer seam to hand off"
    if not mono.get("layer_indices"):
        return False, "no mono.layer_indices: which layers the kind covers is unknown"
    need = int(mono.get("tp") or tp or 1)
    if need > gpus:
        return False, f"mono_needs_{need}_gpus (the run has {gpus})"
    return True, ""


def build_pack(c, a, cases, case_src):
    mono = c["mono"]
    fw = a.framework
    ver = a.framework_version or framework_version(fw)
    tp = int(mono.get("tp") or a.tp)
    widths = [int(x) for x in mono.get("widths") or sorted({x["width"] for x in cases})]
    ctxs = [int(x) for x in mono.get("context_buckets") or sorted({x["context"] for x in cases})]
    idxs = [int(i) for i in mono["layer_indices"]]
    rep = mono.get("representative_index")
    if rep is None:
        rep = next((i for i in idxs if i != 0), idxs[0])
    env = _env_dict(a.env)
    target = str(mono.get("target_callable") or mono["layer_class"])
    flags = a.serve_flags
    eng = {"tp_size": tp, **(mono.get("engine") or {})}
    meta = {
        "schema": PACK_SCHEMA, "level": "L4", "model_path": a.model, "tp": tp, "required_gpu_count": tp,
        "layer_kind": str(mono.get("layer_kind") or mono["layer_class"].split(":")[-1]),
        "layer_class": mono["layer_class"], "layer_indices": idxs, "representative_index": int(rep),
        "target_callable": target, "framework": {"name": fw, "version": ver, **(mono.get("framework") or {})},
        "gfx": a.gfx or "", "widths": widths, "context_buckets": ctxs, "cases": cases,
        "regime": {"framework": fw, "serve_flags": flags, "env": env, "engine": eng,
                   **({"speculative": mono["speculative"]} if mono.get("speculative") else {})},
        "workload": {"kind": a.workload_kind or "fixed_concurrency", "concurrency": a.conc, "isl": a.isl,
                     "osl": a.osl, "cases_source": case_src},
        "analysis": "analysis.json",
        "live_call_path": mono.get("live_call_path") or (c.get("seam") or {}).get("target_callable") or "",
    }
    if mono.get("layer_variants"):
        meta["layer_variants"] = mono["layer_variants"]
    req = {"level": "L4", "target_callable": target, "layer_class": mono["layer_class"],
           "phase": sorted({x["step_type"] for x in cases}), "widths": widths, "context_buckets": ctxs,
           "required_gpu_count": tp, "member_kernels": list(c.get("kernels") or []),
           "live_call_path": "meta.json live_call_path"}
    return meta, req


def validate_pack(meta, req):
    """The checks ``freeze_plan.kf_init_args`` makes, without a model dir or a GPU lock (those are the other
    side's machine): problems = it would refuse the pack. Plus the decode share (K3)."""
    p = []
    if meta.get("level") != "L4":
        p.append(f"level {meta.get('level')!r} is not L4")
    for k in ("regime", "target_callable", "widths", "context_buckets", "tp", "layer_kind"):
        if meta.get(k) in (None, "", [], {}):
            p.append(f"meta.{k} missing")
    if not (meta.get("regime") or {}).get("serve_flags"):
        p.append("meta.regime.serve_flags missing")
    if not ((meta.get("regime") or {}).get("framework") or (meta.get("framework") or {}).get("name")):
        p.append("no framework")
    idxs = meta.get("layer_indices") or []
    if not idxs:
        p.append("meta.layer_indices missing")
    elif meta.get("representative_index") not in idxs:
        p.append(f"representative layer {meta.get('representative_index')} is not one of {idxs}")
    ws, cs = set(meta.get("widths") or []), set(meta.get("context_buckets") or [])
    for c in meta.get("cases") or []:
        if c.get("weight") is None:
            p.append(f"case {c.get('sig')} has no weight")
        if c.get("width") not in ws or c.get("context") not in cs:
            p.append(f"case {c.get('sig')} is outside widths x context_buckets")
    if req.get("target_callable") != meta.get("target_callable"):
        p.append("requested_kernel.target_callable != meta.target_callable")
    for k in ("widths", "context_buckets"):
        if req.get(k) != meta.get(k):
            p.append(f"requested_kernel.{k} != meta.{k}")
    if int(req.get("required_gpu_count") or 0) != int(meta.get("tp") or 0):
        p.append("required_gpu_count != tp (the layer task runs one TP group)")
    eng = ((meta.get("regime") or {}).get("engine") or {}).get("tp_size")
    if eng is not None and int(eng) != int(meta.get("tp") or 0):
        p.append(f"regime.engine.tp_size {eng} != tp {meta.get('tp')}")
    cases = meta.get("cases") or []
    tot = sum(float(c.get("weight") or 0) for c in cases)
    dec = sum(float(c.get("weight") or 0) for c in cases if str(c.get("step_type") or "") in DECODE)
    share = (dec / tot) if tot > 0 else (1.0 if not cases else 0.0)
    if cases and dec <= 0:
        p.append("no decode case: the MonoKernel layer UT freezes decode only (handback.md §4 K3); "
                 f"step types {sorted({str(c.get('step_type')) for c in cases})}")
    return p, round(share, 4)


def downstream_check(pack):
    """The MonoKernel side's reader on this pack: ``freeze_plan.kf_init_args`` with placeholder machine flags (a
    temporary model dir when the pack's is not here). None when the layer tree is not in this checkout."""
    if not os.path.isfile(os.path.join(LAYER_SCRIPTS, "freeze_plan.py")):
        return None
    meta = _load(os.path.join(pack, "meta.json"), {}) or {}
    tmp = None
    model = meta.get("model_path") or ""
    if not os.path.isdir(model):
        tmp = tempfile.mkdtemp(prefix="kf_mono_model_")
        model = tmp
    if LAYER_SCRIPTS not in sys.path:
        sys.path.insert(0, LAYER_SCRIPTS)
    try:
        import freeze_plan
        ns = types.SimpleNamespace(variant="", kind="", index=None, model=model, gpu_lock="/dev/null",
                                   tp_groups="+".join(str(i) for i in range(int(meta.get("tp") or 1))), gpu_pool="0",
                                   prefix="", workload="", compress_ratios="", random_draws=None, steps=8, tol=0.02)
        argv, kf = freeze_plan.kf_init_args(pack, ns)
        return {"ok": True, "init_argv_head": argv[:12], "excluded_step_types": kf.get("excluded_step_types") or [],
                "decode_cases": len(kf.get("cases") or [])}
    except SystemExit as e:
        return {"ok": False, "problem": str(e)}
    except Exception as e:  # a reader crash is a finding, not a pack failure of ours
        return {"ok": False, "problem": f"{type(e).__name__}: {e}"}
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


HANDOFF_MD = """# KF L4 MonoKernel hand-off: {kind}

GEAK's KernelFusion picked this decoder layer for a whole-layer MonoKernel (L4) at concurrency {conc}.

- Pack: `meta.json` + `kernels/requested_kernel.json` (a KF L4 info pack: `freeze_plan.py from-kf <this dir>`),
  `analysis.json` (why this layer and the expected gain).
- Layer: `{layer_class}`, layers {layers}, TP {tp}, framework {fw} {ver}.
- Workload: {ncases} case(s), decode share {share:.0%} (the layer UT freezes decode only).
- Expected gain: {est:g}% of the target metric ({basis}).

## Hand back

One directory in the format of `kernel_workflow/layer/knowledge/handback_template` (`docs/handback.md`):

| File | Contents |
|---|---|
| `kernel_src/` | `mk_adapter.py` (the subclass of the native layer class, `candidate_bind`) + the kernel and its runtime |
| `support.json` | phases, widths, max_context, tp, ep, required_gpu_count, dtypes, layers, refusals (+ framework, kv_layout) |
| `init.py` | `prepare(ctx)`: once per TP worker, before the KV cache is allocated |
| `ut_result.json` | the gate result that accepted this `kernel_src/` (status PASS, kernel_src_sha256, speedup) |
| `notes.md` | which kernels were fused, key design, accuracy, unsupported cases |
| `handback.json` | optional: file hashes, candidate_bind, full refusal records |

GEAK then runs `kf_mono.py analyze` on it and, when it passes, overlays it into the serving stack and A/Bs it end to end.
"""


def cmd_handoff(a):
    cands = _jarg(a.candidates, "candidates", []) or []
    if isinstance(cands, dict):
        cands = cands.get("candidates") or []
    l4 = [c for c in cands if isinstance(c, dict) and str(c.get("level")) == "L4"]
    res = {"ok": False, "status": "skipped", "conc": a.conc, "max_conc": a.max_conc, "min_gain_pct": a.min_gain,
           "decisions": [], "out": os.path.abspath(a.out)}
    if not l4:
        res["reason"] = "no L4 candidate in the fusion analysis"
    for c in l4:
        ok, why = judge(c, a.conc, a.max_conc, a.min_gain, a.tp, a.gpus)
        res["decisions"].append({"id": c.get("id"), "est_gain_pct_expected": _num(c.get("est_gain_pct_expected")),
                                 "single_kernel_gain_pct_expected": _num(c.get("single_kernel_gain_pct_expected")),
                                 "worth": ok, "reason": why or "worth a MonoKernel hand-off"})
    worth = sorted([c for c in l4 if judge(c, a.conc, a.max_conc, a.min_gain, a.tp, a.gpus)[0]],
                   key=lambda c: -(_num(c.get("est_gain_pct_expected"), 0.0)))
    if l4 and not worth:
        res["reason"] = "; ".join(f"{d['id']}: {d['reason']}" for d in res["decisions"])
    os.makedirs(a.out, exist_ok=True)
    if not worth:
        _dump(os.path.join(a.out, "decision.json"), res)
        return res
    c = worth[0]
    cases, src = _cases(c["mono"], a.conc, a.isl, a.osl)
    meta, req = build_pack(c, a, cases, src)
    problems, share = validate_pack(meta, req)
    pack = os.path.join(a.out, "pack")
    shutil.rmtree(pack, ignore_errors=True)
    est = _num(c.get("est_gain_pct_expected"), 0.0)
    analysis = {"schema": PACK_SCHEMA, "candidate": c, "concurrency": a.conc, "max_conc": a.max_conc,
                "min_gain_pct": a.min_gain, "decisions": res["decisions"], "decode_share": share,
                "est_gain_pct_expected": est, "est_gain_pct_decode_only": round(est * share, 4),
                "cases_source": src, "created_at": time.time()}
    _dump(os.path.join(pack, "meta.json"), meta)
    _dump(os.path.join(pack, "kernels", "requested_kernel.json"), req)
    _dump(os.path.join(pack, "analysis.json"), analysis)
    _write(os.path.join(pack, "HANDOFF.md"), HANDOFF_MD.format(
        kind=meta["layer_kind"], conc=a.conc, layer_class=meta["layer_class"], layers=meta["layer_indices"],
        tp=meta["tp"], fw=meta["framework"]["name"], ver=meta["framework"]["version"] or "(version unknown)",
        ncases=len(cases), share=share, est=est, basis=c.get("gain_basis") or "fusion analysis"))
    res.update(pick=c.get("id"), pack_dir=pack, layer_kind=meta["layer_kind"], layer_class=meta["layer_class"],
               tp=meta["tp"], decode_share=share, est_gain_pct=est, est_gain_pct_decode_only=round(est * share, 4),
               problems=problems, cases=len(cases), cases_source=src)
    if a.downstream_check:
        res["downstream"] = downstream_check(pack)
        if res["downstream"] and not res["downstream"]["ok"]:
            problems.append(f"freeze_plan from-kf refuses the pack: {res['downstream']['problem']}")
    if problems:
        res.update(status="refused", reason="; ".join(problems))
    else:
        res.update(ok=True, status="packed", reason="")
    _dump(os.path.join(a.out, "decision.json"), res)
    return res


# ---------------------------------------------------------------------------
# analyze
# ---------------------------------------------------------------------------

def _imports(tree):
    out = {}
    for n in tree.body:
        if isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            for al in n.names:
                out[al.asname or al.name] = f"{n.module}.{al.name}"
        elif isinstance(n, ast.Import):
            for al in n.names:
                out[al.asname or al.name.split(".")[0]] = al.name if al.asname else al.name.split(".")[0]
    return out


def _dotted(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        d = _dotted(node.value)
        return f"{d}.{node.attr}" if d else None
    return None


def adapter_classes(path):
    """Top-level classes of the adapter file with the dotted parents they import: [(name, [parent, ...])]."""
    with open(path) as fh:
        tree = ast.parse(fh.read())
    imps, out = _imports(tree), []
    for n in tree.body:
        if isinstance(n, ast.ClassDef):
            parents = []
            for b in n.bases:
                d = _dotted(b)
                if d:
                    head, _, rest = d.partition(".")
                    parents.append(imps.get(head, head) + (f".{rest}" if rest else ""))
            out.append((n.name, parents))
    return out


def resolve_bind(handback, pack_meta=None):
    """``candidate_bind`` {target, file, impl_attr}: handback.json's, else the adapter's class whose parent is the
    pack's layer class (or the only class with a framework parent). ``(bind, problems)``."""
    man = _load(os.path.join(handback, HB_MANIFEST), {}) or {}
    bind = dict(man.get("candidate_bind") or {})
    if bind.get("target") and bind.get("impl_attr") and bind.get("file"):
        return bind, []
    path = os.path.join(handback, "kernel_src", "mk_adapter.py")
    if not os.path.isfile(path):
        return {}, ["no handback.json candidate_bind and no kernel_src/mk_adapter.py"]
    try:
        classes = adapter_classes(path)
    except SyntaxError as e:
        return {}, [f"kernel_src/mk_adapter.py does not parse ({e})"]
    want = str((pack_meta or {}).get("layer_class") or "").replace(":", ".")
    hits = [(n, p) for n, ps in classes for p in ps if (p == want if want else p.split(".")[0] in FRAMEWORKS)]
    if len(hits) != 1:
        return {}, [f"cannot tell the adapter class in kernel_src/mk_adapter.py: {classes} (want a subclass of "
                    f"{want or 'a sglang / vllm class'})"]
    name, parent = hits[0]
    mod, _, cls = parent.rpartition(".")
    return {"kind": "rebind", "target": f"{mod}:{cls}", "impl_module": "mk_adapter", "impl_attr": name,
            "file": "kernel_src/mk_adapter.py", "source": "adapter AST"}, []


def adapter_problems(handback, bind):
    path = os.path.join(handback, bind["file"])
    if not os.path.isfile(path):
        return [f"adapter {bind['file']} missing"]
    try:
        classes = dict(adapter_classes(path))
    except SyntaxError as e:
        return [f"adapter {bind['file']} does not parse ({e})"]
    want = str(bind["target"]).replace(":", ".")
    if bind["impl_attr"] not in classes:
        return [f"adapter {bind['file']} defines no top-level class {bind['impl_attr']}"]
    if want not in classes[bind["impl_attr"]]:
        return [f"adapter class {bind['impl_attr']} has parents {classes[bind['impl_attr']]}, not {bind['target']}"]
    return []


def _phase_of(step_type):
    st = str(step_type or "decode")
    return "decode" if st in DECODE else st


def _refused(case, refusals):
    """The refusal (a support.json string) that names this case's step type, or ''."""
    st = _phase_of(case.get("step_type"))
    keys = {"decode": ("decode",), "prefill_chunk": ("prefill", "extend"), "prefill": ("prefill", "extend"),
            "extend": ("extend", "prefill"), "target_verify": ("target_verify", "verify"), "draft": ("draft",)}
    for r in refusals or []:
        low = str(r).lower()
        if st != "decode" and any(k in low for k in keys.get(st, (st,))):
            return str(r)
    return ""


def coverage(cases, support):
    """Per pack case: supported by support.json or not (and why); the covered weight share."""
    phases = {_phase_of(p) for p in support.get("phases") or []}
    widths = {int(w) for w in support.get("widths") or []}
    maxc = int(support.get("max_context") or 0)
    rows, tot, cov = [], 0.0, 0.0
    for c in cases or []:
        w = float(c.get("weight") or 0)
        tot += w
        why = ""
        ph = _phase_of(c.get("step_type"))
        if ph not in phases:
            why = _refused(c, support.get("refusals")) or f"phase {ph} not in support.phases {sorted(phases)}"
        elif widths and int(c["width"]) not in widths:
            why = f"width {c['width']} not in support.widths"
        elif maxc and int(c["context"]) > maxc:
            why = f"context {c['context']} > support.max_context {maxc}"
        rows.append({"sig": c.get("sig"), "step_type": ph, "width": c.get("width"), "context": c.get("context"),
                     "weight": w, "supported": not why, **({"reason": why} if why else {})})
        if not why:
            cov += w
    return rows, (round(cov / tot, 4) if tot > 0 else 0.0)


def notes_summary(text):
    """The template's four sections (as headings or as its ``- `` items), whether the key-design section is still
    the packer's ``(agent: ...)`` stub, and whether the file is the bare template."""
    heads = [x.strip().lower() for t in re.findall(r"^#+\s*(.+)$|^-\s*(.+)$", text, re.M) for x in t if x]
    missing = [k for k in NOTES_HEADINGS if not any(k in h for h in heads)]
    body = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    return {"bytes": len(text), "sections_missing": missing, "lines": len(body),
            "design_stub": "(agent:" in text,
            "placeholder": len(body) <= 4 and "Which kernels were fused" in text}


def kernel_inventory(ks):
    files = _files(ks)
    ext = {}
    for f in files:
        e = os.path.splitext(f)[1] or "(none)"
        ext[e] = ext.get(e, 0) + 1
    return {"files": len(files), "by_ext": ext, "guard": os.path.isfile(os.path.join(ks, "mk_runtime", "guard.py")),
            "mk_guard_json": os.path.isfile(os.path.join(ks, "mk_guard.json")),
            "kernels": [f for f in files if re.match(r"mk_[^/]+\.py$", f) and f != "mk_adapter.py"][:20]}


def _support_problems(s):
    p, w = [], []
    if not isinstance(s, dict):
        return ["support.json is not a JSON object"], w
    for k, t in SUPPORT_TYPES.items():
        if k not in s:
            p.append(f"support.json has no {k!r}")
        elif not isinstance(s[k], t) or (t is int and isinstance(s[k], bool)):
            p.append(f"support.json {k!r} is {type(s[k]).__name__}")
    extra = sorted(set(s) - set(SUPPORT_TYPES) - set(SUPPORT_EXT))
    if extra:
        w.append(f"support.json has keys outside the template: {extra}")
    if isinstance(s.get("required_gpu_count"), int) and isinstance(s.get("tp"), list) and \
            s["tp"] != [s["required_gpu_count"]]:
        p.append(f"support.json tp {s['tp']} != [required_gpu_count {s['required_gpu_count']}]")
    return p, w


def _framework_of(support):
    fw = support.get("framework")
    if isinstance(fw, list):
        return {"name": (fw[0] or {}).get("name"), "versions": sorted({v for e in fw for v in e.get("versions") or []})}
    return fw if isinstance(fw, dict) else {}


def mono_check(handback, task):
    """The MonoKernel side's own CPU ``handback.py check`` (None when the layer tree or the task is not here)."""
    if not task or not os.path.isfile(os.path.join(LAYER_SCRIPTS, "handback.py")) or not os.path.isdir(task):
        return None
    try:
        out = subprocess.run([sys.executable, os.path.join(LAYER_SCRIPTS, "handback.py"), "check",
                              "--handback", handback, "--task", task], capture_output=True, text=True, timeout=900)
        line = (out.stdout.strip().splitlines() or ["{}"])[-1]
        return json.loads(line)
    except (OSError, ValueError, subprocess.TimeoutExpired) as e:
        return {"ok": False, "problems": [f"handback.py check did not run: {e}"]}


def analyze(handback, pack=None, task=None, out=None, fw_version="", run_mono_check=False):
    handback = os.path.abspath(handback)
    P, W = [], []
    res = {"schema": ANALYSIS_SCHEMA, "ok": False, "apply": False, "handback": handback, "problems": P,
           "warnings": W}
    meta = _load(os.path.join(pack, "meta.json"), {}) if pack else {}
    pa = _load(os.path.join(pack, "analysis.json"), {}) if pack else {}
    missing = [f for f in ("kernel_src",) + HB_FILES if not os.path.exists(os.path.join(handback, f))]
    if missing:
        P.append(f"missing {missing}")
    if not os.path.isdir(os.path.join(handback, "kernel_src")):
        res["verdict"] = "rejected"
        return _finish(res, out)
    # file hashes as packed (handback.json is ours to read, the template does not require it)
    man = _load(os.path.join(handback, HB_MANIFEST))
    if man is None:
        W.append("no handback.json: file hashes and the full refusal records are not available")
    else:
        rec = man.get("files") or {}
        have = set(_files(handback)) - {HB_MANIFEST}
        changed = sorted(r for r in rec if r in have and _sha(os.path.join(handback, r)) != rec[r])
        gone, added = sorted(set(rec) - have), sorted(have - set(rec))
        for what, xs in (("changed since pack", changed), ("missing since pack", gone), ("added after pack", added)):
            if xs:
                P.append(f"files {what} (handback.json): {xs[:8]}")
    support = _load(os.path.join(handback, "support.json"))
    sp, sw = _support_problems(support)
    P += sp
    W += sw
    support = support if isinstance(support, dict) else {}
    # gate result
    ut = _load(os.path.join(handback, "ut_result.json"), {}) or {}
    ks = os.path.join(handback, "kernel_src")
    sha = tree_sha(ks)
    speed = _num(ut.get("speedup"))
    if set(ut) <= {"note"}:
        P.append("ut_result.json is the template placeholder, not a gate result")
    else:
        if str(ut.get("status")).upper() != "PASS":
            P.append(f"ut_result.json status {ut.get('status')!r} (want PASS)")
        if ut.get("kernel_src_sha256") != sha:
            gated = ut.get("gated_kernel_src_sha256")
            if gated and ut.get("delivery_rewrite"):
                W.append("kernel_src differs from the gated tree by the canonical locator rewrite (handback.md §3.1); "
                         "the MonoKernel side's check verifies the revert")
            else:
                P.append(f"kernel_src hashes {sha[:12]}, ut_result.json gated {str(ut.get('kernel_src_sha256'))[:12]}")
        if speed is None:
            W.append("ut_result.json has no speedup")
        elif speed <= 1.0:
            P.append(f"layer speedup {speed:g}x vs native <= 1")
        if isinstance(ut.get("required_gpu_count"), int) and isinstance(support.get("required_gpu_count"), int) \
                and ut["required_gpu_count"] != support["required_gpu_count"]:
            P.append("ut_result.json required_gpu_count != support.json's")
    # adapter
    bind, bp = resolve_bind(handback, meta)
    P += bp
    if bind:
        P += adapter_problems(handback, bind)
        root = bind["target"].split(".")[0]
        fw_name = (meta.get("framework") or {}).get("name") or (meta.get("regime") or {}).get("framework")
        if fw_name and root != fw_name:
            P.append(f"adapter target {bind['target']} is not a {fw_name} class (the served framework)")
        if meta.get("layer_class") and bind["target"] != meta["layer_class"]:
            W.append(f"adapter target {bind['target']} != the pack's layer_class {meta['layer_class']}")
    # pack match
    if meta:
        tp = int(meta.get("tp") or 0)
        if support.get("tp") and tp not in support["tp"]:
            P.append(f"support.json tp {support['tp']} does not cover the deployment's TP {tp}")
        sfw = _framework_of(support)
        dep = fw_version or (meta.get("framework") or {}).get("version") or ""
        built = sfw.get("version") or ""
        if sfw.get("name") and meta.get("framework", {}).get("name") and sfw["name"] != meta["framework"]["name"]:
            P.append(f"support.json framework {sfw['name']} != served {meta['framework']['name']}")
        if dep and built and dep != built:
            P.append(f"built on {sfw.get('name')} {built}, served {dep}: the runtime guard refuses (falls back to "
                     "native) on a version mismatch")
        elif dep and sfw.get("versions") and dep not in sfw["versions"]:
            P.append(f"served {dep} is outside the kernel's framework range {sfw['versions']}")
        elif not (dep and (built or sfw.get("versions"))):
            W.append("framework version not compared (unknown on one side)")
    rows, share = coverage(meta.get("cases") or [], support) if meta else ([], None)
    if meta and meta.get("cases") and not share:
        P.append("support.json covers none of the pack's workload cases")
    est = _num(pa.get("est_gain_pct_expected"))
    notes = ""
    try:
        with open(os.path.join(handback, "notes.md")) as fh:
            notes = fh.read()
    except OSError:
        pass
    ns = notes_summary(notes)
    if ns["sections_missing"]:
        W.append(f"notes.md lacks sections: {ns['sections_missing']}")
    if ns["placeholder"]:
        W.append("notes.md is the template placeholder")
    elif ns["design_stub"]:
        W.append("notes.md: the key-design section is still the packer's stub")
    inv = kernel_inventory(ks)
    if not inv["guard"]:
        W.append("no kernel_src/mk_runtime/guard.py: no runtime guard, no [mk_guard] engagement lines; the A/B "
                 "relies on the loader's line only")
    mc = mono_check(handback, task) if run_mono_check else None
    if mc is not None:
        if not mc.get("ok"):
            P += [f"handback.py check: {x}" for x in (mc.get("problems") or ["not ok"])]
        W += [f"handback.py check: {x}" for x in mc.get("warnings") or []]
    refusals = support.get("refusals") or []
    full = [r for r in (man or {}).get("refusals") or [] if isinstance(r, dict)]
    res.update(
        bind=bind, kernel_src_sha256=sha, speedup_vs_native=speed, phase=ut.get("phase"),
        correctness=ut.get("correctness"), launches_per_layer=ut.get("launches_per_layer"),
        native_launches_per_layer=ut.get("native_launches_per_layer"),
        support={k: support.get(k) for k in SUPPORT_TYPES}, framework=_framework_of(support),
        refusals=[{"what": r.get("what"), "reason": r.get("reason"), "fallback": r.get("fallback"),
                   "source": r.get("source")} for r in full] or [{"what": r} for r in refusals],
        coverage=rows, covered_weight_share=share, kernel_src=inv, notes=ns, mono_check=mc,
        tp=int(meta.get("tp") or support.get("required_gpu_count") or 1) if (meta or support) else 1,
        est_gain_pct_pack=est,
        est_e2e_gain_pct=(round(est * share, 4) if est is not None and share is not None else None))
    res["ok"] = not P
    res["apply"] = res["ok"] and (speed is None or speed > 1.0) and (share is None or share > 0)
    res["verdict"] = "apply" if res["apply"] else "rejected"
    return _finish(res, out)


ANALYSIS_MD = """# MonoKernel hand-back analysis: {verdict}

- Hand-back: `{handback}`
- Adapter: `{target}` -> `{file}:{impl}` ({bsrc})
- Gate: status {status}, layer speedup vs native {speed}, launches per layer {launches} (native {nlaunches})
- Kernel src: {nfiles} files {byext}, runtime guard {guard}, sha256 {sha}
- Support: phases {phases}, widths {widths}, max_context {maxc}, tp {tp}, framework {fw}
- Workload covered: {share} of the pack's weight; expected e2e gain {e2e} (pack estimate {est})
- Notes: {nlines} lines{nmiss}

## Refusals
{refusals}

## Coverage
| case | step | width | context | weight | supported |
|---|---|---|---|---|---|
{rows}

## Problems
{problems}

## Warnings
{warnings}
"""


def _finish(res, out):
    if not out:
        return res
    os.makedirs(out, exist_ok=True)
    _dump(os.path.join(out, "analysis.json"), res)
    b, ut, s, inv = res.get("bind") or {}, res, res.get("support") or {}, res.get("kernel_src") or {}
    _write(os.path.join(out, "ANALYSIS.md"), ANALYSIS_MD.format(
        verdict=res.get("verdict"), handback=res["handback"], target=b.get("target"), file=b.get("file"),
        impl=b.get("impl_attr"), bsrc=b.get("source") or "handback.json", status="PASS" if res.get("ok") else "-",
        speed=ut.get("speedup_vs_native"), launches=ut.get("launches_per_layer"),
        nlaunches=ut.get("native_launches_per_layer"), nfiles=inv.get("files"), byext=inv.get("by_ext"),
        guard=inv.get("guard"), sha=str(res.get("kernel_src_sha256"))[:16], phases=s.get("phases"),
        widths=s.get("widths"), maxc=s.get("max_context"), tp=s.get("tp"), fw=res.get("framework"),
        share=res.get("covered_weight_share"), e2e=res.get("est_e2e_gain_pct"), est=res.get("est_gain_pct_pack"),
        nlines=(res.get("notes") or {}).get("lines"),
        nmiss=f", missing {res['notes']['sections_missing']}" if (res.get("notes") or {}).get("sections_missing") else "",
        refusals="\n".join(f"- {r.get('what')}" + (f": {r['reason']}" if r.get("reason") else "")
                           for r in res.get("refusals") or []) or "- (none)",
        rows="\n".join(f"| {r['sig']} | {r['step_type']} | {r['width']} | {r['context']} | {r['weight']:g} | "
                       f"{'yes' if r['supported'] else 'no: ' + r.get('reason', '')} |" for r in res.get("coverage") or []),
        problems="\n".join(f"- {x}" for x in res["problems"]) or "- (none)",
        warnings="\n".join(f"- {x}" for x in res["warnings"]) or "- (none)"))
    res["report_md"] = os.path.join(out, "ANALYSIS.md")
    return res


# ---------------------------------------------------------------------------
# apply
# ---------------------------------------------------------------------------

LOADER = '''"""GEAK KF L4 MonoKernel loader (kf_mono.py apply): {target} -> {file}:{impl}.

Imported by the overlay's rebind right after {module} executes (before the model is built and before the KV
cache exists): puts the hand-back's kernel_src/ on sys.path, runs its init.py prepare(ctx) once per process and
exports the adapter class. Any failure here is logged and exports the NATIVE class (the server stays correct;
the A/B sees no [geak_mono] engaged line and rejects the candidate)."""
import importlib.util
import json
import os
import sys

_D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "geak_mono", {slug!r})
_KS = os.path.join(_D, "kernel_src")
_TARGET = {target!r}


def _line(event, **kw):
    rec = dict(event=event, pid=os.getpid(), target=_TARGET, rank=os.environ.get("RANK") or os.environ.get("LOCAL_RANK"))
    rec.update(kw)
    sys.stderr.write({tag!r} + json.dumps(rec, default=str) + "\\n")
    sys.stderr.flush()


def _native():
    mod, _, cls = _TARGET.partition(":")
    return getattr(sys.modules[mod], cls)


def _load():
    if _KS not in sys.path:
        sys.path.insert(0, _KS)
    init = os.path.join(_D, "init.py")
    prep = None
    if os.path.isfile(init):
        spec = importlib.util.spec_from_file_location("_geak_mono_init_{slug}", init)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        fn = getattr(m, "prepare", None)
        if callable(fn):
            prep = fn({{"framework": {framework!r}, "tp": {tp}, "source": "geak_kf_mono", "target": _TARGET}})
    if isinstance(prep, dict) and prep.get("refused"):
        raise RuntimeError("init.py prepare refused: %s" % (prep.get("refused"),))
    spec = importlib.util.spec_from_file_location("mk_adapter", os.path.join(_D, {file!r}))
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("mk_adapter", mod)
    spec.loader.exec_module(mod)
    return getattr(mod, {impl!r})


try:
    {impl} = _load()
    _line("bound", impl={impl!r}, ks=_KS)
except Exception as _e:  # noqa: BLE001 -- refuse to native, never take the server down
    {impl} = _native()
    _line("refused", reason="%s: %s" % (type(_e).__name__, _e), fallback="native")
'''


def _overlay_setup(*args):
    out = subprocess.run([sys.executable, OVERLAY_SETUP] + list(args), capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(f"overlay_setup.py {args[0]} failed: {(out.stderr or out.stdout)[-800:]}")
    return out.stdout


def import_check(cand, bind, timeout=600):
    """With the candidate overlay on PYTHONPATH: import the layer's module and confirm the class is the adapter.
    Skipped (None) when the framework is not importable here."""
    mod, _, cls = bind["target"].partition(":")
    code = ("import importlib, json, sys\n"
            f"m = importlib.import_module({mod!r})\n"
            f"c = getattr(m, {cls!r})\n"
            "print(json.dumps({'class': c.__module__ + '.' + c.__qualname__, "
            "'bases': [b.__module__ + '.' + b.__qualname__ for b in c.__mro__[1:3]]}))\n")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([cand] + [p for p in os.environ.get("PYTHONPATH", "").split(
        os.pathsep) if p]))
    probe = subprocess.run([sys.executable, "-c", f"import importlib.util as u, sys; sys.exit(0 if u.find_spec({mod.split('.')[0]!r}) else 3)"],
                           env=env, capture_output=True, text=True)
    if probe.returncode == 3:
        return None
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=timeout)
    rec = {"rc": out.returncode, "stderr_tail": out.stderr[-1500:]}
    try:
        rec.update(json.loads(out.stdout.strip().splitlines()[-1]))
    except (ValueError, IndexError):
        pass
    rec["ok"] = out.returncode == 0 and rec.get("class", "").endswith("." + bind["impl_attr"]) and \
        f"{mod}.{cls}" in rec.get("bases", []) and f"{LOADER_TAG}" in out.stderr and '"bound"' in out.stderr
    return rec


def apply(handback, out, base="", analysis=None, check_import=False, framework=None, tp=None):
    handback, out = os.path.abspath(handback), os.path.abspath(out)
    res = {"ok": False, "overlay": out, "problems": []}
    an = _load(analysis, {}) if analysis else {}
    if analysis and not an.get("apply"):
        res["problems"].append(f"the analysis ({analysis}) did not clear this hand-back: "
                               f"{'; '.join(an.get('problems') or [an.get('verdict') or 'no verdict'])}"[:1200])
        return res
    bind = an.get("bind") or resolve_bind(handback)[0]
    if not bind:
        res["problems"] += resolve_bind(handback)[1]
        return res
    mod, _, cls = bind["target"].partition(":")
    if not cls or "." in cls:
        res["problems"].append(f"candidate_bind.target {bind['target']} is not <module>:<Class>")
        return res
    fw = framework or mod.split(".")[0]
    tp = int(tp or an.get("tp") or (_load(os.path.join(handback, "support.json"), {}) or {}).get("required_gpu_count") or 1)
    slug = _slug(f"{cls}_{tree_sha(os.path.join(handback, 'kernel_src'))[:8]}")
    shutil.rmtree(out, ignore_errors=True)
    stage = out + ".building"
    shutil.rmtree(stage, ignore_errors=True)
    try:
        if base and os.path.isdir(base):
            shutil.copytree(base, stage, symlinks=True)
        else:
            os.makedirs(stage)
        man = _load(os.path.join(stage, "_overlay_manifest.json"), {}) or {}
        other = [e for e in man.get("rebinds") or [] if str(e.get("impl_module", "")).startswith("_geak_mono_")
                 and e.get("target") != bind["target"]]
        if other:
            raise RuntimeError(f"the base overlay already binds another MonoKernel ({other[0]['target']}); one "
                               "hand-back per run (the adapters share the module names mk_adapter / mk_runtime)")
        dst = os.path.join(stage, "geak_mono", slug)
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(handback, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        loader = f"_geak_mono_{slug}.py"
        _write(os.path.join(stage, loader), LOADER.format(
            slug=slug, target=bind["target"], module=mod, file=bind["file"], impl=bind["impl_attr"],
            framework=fw, tp=tp, tag=LOADER_TAG))
        _overlay_setup("add-rebind", "--overlay", stage, "--target", bind["target"],
                       "--impl-module", loader[:-3], "--impl-attr", bind["impl_attr"])
        os.rename(stage, out)
    except (OSError, RuntimeError) as e:
        shutil.rmtree(stage, ignore_errors=True)
        res["problems"].append(str(e)[:1200])
        return res
    res.update(rebind={"target": bind["target"], "impl_module": f"_geak_mono_{slug}", "impl_attr": bind["impl_attr"]},
               handback_copy=os.path.join(out, "geak_mono", slug), base_overlay=base or "", tp=tp, framework=fw,
               engagement=("mk_guard" if os.path.isfile(os.path.join(handback, "kernel_src", "mk_runtime", "guard.py"))
                           else "loader"),
               launch=f"PYTHONPATH={out}:$PYTHONPATH (no other change to the serve command)")
    if check_import:
        res["import_check"] = import_check(out, bind)
        if res["import_check"] is not None and not res["import_check"]["ok"]:
            res["problems"].append(f"import check failed: {res['import_check']}"[:1500])
    res["ok"] = not res["problems"]
    return res


# ---------------------------------------------------------------------------
# engagement
# ---------------------------------------------------------------------------

def _lines(text, tag):
    dec, out = json.JSONDecoder(), []
    for raw in str(text or "").splitlines():
        i = raw.find(tag + "{")
        if i < 0:
            continue
        try:
            d, _ = dec.raw_decode(raw[i + len(tag):])
        except ValueError:
            continue
        if isinstance(d, dict):
            out.append(d)
    return out


def engagement(texts, tp):
    """The guard's lines (``mk_runtime.guard.parse_engagement`` semantics) + the loader's. ``ok`` = every TP rank
    engaged and none refused, or (no runtime guard in the hand-back) the loader bound in every worker."""
    text = "\n".join(texts)
    g = [d for d in _lines(text, ENGAGE_TAG) if d.get("event") in ("engaged", "refused")]
    ld = [d for d in _lines(text, LOADER_TAG) if d.get("event") in ("bound", "refused")]
    ranks = {}
    for d in g:
        key = d.get("rank") if d.get("rank") is not None else f"pid{d.get('pid')}"
        ranks[key] = "refused" if d["event"] == "refused" or ranks.get(key) == "refused" else "engaged"
    refused = [d for d in g if d["event"] == "refused"]
    missing = [r for r in range(int(tp)) if r not in ranks]
    if refused:
        verdict, why = "refused", f"refused_{refused[0].get('category') or 'unknown'}: {refused[0].get('reason')}"
    elif g:
        verdict, why = ("partial", f"no engaged line for ranks {missing}") if missing else ("engaged", "")
    else:
        verdict, why = "no_line", "no [mk_guard] line: the adapter never ran its guard (overlay not installed?)"
    lref = [d for d in ld if d["event"] == "refused"]
    lbound = {d.get("pid") for d in ld if d["event"] == "bound"}
    loader = "refused" if lref else ("bound" if lbound else "no_line")
    ok = verdict == "engaged" and not lref
    if verdict == "no_line" and loader == "bound" and len(lbound) >= int(tp):
        ok, verdict, why = True, "loader_only", "no runtime guard lines; the loader bound in every worker"
    if lref:
        why = f"loader refused: {lref[0].get('reason')}"
    return {"ok": ok, "verdict": verdict, "reason": why, "ranks": ranks, "missing_ranks": missing,
            "guard_lines": len(g), "loader": loader, "loader_pids": sorted(p for p in lbound if p is not None)}


# ---------------------------------------------------------------------------

TP_FLAGS = {"sglang": ("--tp-size", "--tp", "--tensor-parallel-size"), "vllm": ("--tensor-parallel-size", "-tp")}


def with_tp_flag(flags, framework, tp):
    """The serve flags with the TP flag appended when absent: the freezer builds the engine from them."""
    names = TP_FLAGS.get(framework, ())
    toks = shlex.split(flags or "")
    if any(t in names or t.split("=")[0] in names for t in toks):
        return flags or ""
    return " ".join(toks + [names[0], str(tp)]) if names else (flags or "")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("handoff")
    h.add_argument("--candidates", required=True, help="the fusion analysis' candidates: JSON, or a topk.json path")
    h.add_argument("--conc", type=int, required=True)
    h.add_argument("--max-conc", type=int, default=16)
    h.add_argument("--min-gain", type=float, default=5.0)
    h.add_argument("--tp", type=int, required=True)
    h.add_argument("--gpus", type=int, required=True)
    h.add_argument("--model", required=True)
    h.add_argument("--framework", choices=FRAMEWORKS, required=True)
    h.add_argument("--framework-version", default="")
    h.add_argument("--serve-flags", default="")
    h.add_argument("--env", default="")
    h.add_argument("--gfx", default="")
    h.add_argument("--isl", type=int, default=0)
    h.add_argument("--osl", type=int, default=0)
    h.add_argument("--workload-kind", default="")
    h.add_argument("--out", required=True)
    h.add_argument("--downstream-check", action="store_true")
    n = sub.add_parser("analyze")
    n.add_argument("--handback", required=True)
    n.add_argument("--pack", default="")
    n.add_argument("--task", default="")
    n.add_argument("--out", default="")
    n.add_argument("--framework-version", default="")
    n.add_argument("--mono-check", action="store_true")
    p = sub.add_parser("apply")
    p.add_argument("--handback", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--base-overlay", default="")
    p.add_argument("--analysis", default="")
    p.add_argument("--framework", default="")
    p.add_argument("--tp", type=int, default=0)
    p.add_argument("--import-check", action="store_true")
    e = sub.add_parser("engagement")
    e.add_argument("--tp", type=int, required=True)
    e.add_argument("logs", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "handoff":
        a.serve_flags = with_tp_flag(a.serve_flags, a.framework, a.tp)
        res = cmd_handoff(a)
    elif a.cmd == "analyze":
        res = analyze(a.handback, a.pack or None, a.task or None, a.out or None, a.framework_version, a.mono_check)
    elif a.cmd == "apply":
        res = apply(a.handback, a.out, a.base_overlay, a.analysis or None, a.import_check, a.framework or None,
                    a.tp or None)
    else:
        texts = []
        for f in a.logs:
            try:
                with open(f, errors="replace") as fh:
                    texts.append(fh.read())
            except OSError as ex:
                texts.append("")
                print(f"cannot read {f}: {ex}", file=sys.stderr)
        res = engagement(texts, a.tp)
    print(json.dumps(res, default=str))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
