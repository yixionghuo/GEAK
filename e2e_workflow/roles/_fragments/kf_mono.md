# KF L4 MonoKernel hand-off (`kf_mono_mode=true`)

KernelFusion hands ONE decoder layer kind to the MonoKernel side (`kernel_workflow/layer`) when the run's
concurrency is at most `kf_mono_max_conc` (default 16) and the fusion analysis says a whole-layer kernel (L4) is
worth it. GEAK owns four things: choosing the layer, packing it (`scripts/kf_mono.py handoff`), analyzing what
comes back (`kf_mono.py analyze`) and applying it to the serving stack for the e2e A/B (`kf_mono.py apply`).
How the MonoKernel side builds the kernel is its business (`kernel_workflow/layer/README.md`); the default
in-run route below only drives its documented entry points.

Each section below is for one caller; read only yours.

## Fusion analyst (`MONO_HANDOFF` in your inputs)

L4 stays out of `recommended` (it is not a region for `kernel_lane.js`), but rank it like every other level, and
for every L4 candidate add a `mono` object so it can be handed off:

```
mono: {
  layer_class:  "<module>:<DecoderLayerClass>"  -- the class the LIVE server instantiates for these layers
                (from the trace's launch frames / the digest's "Live model code" table / the model source the
                server config selects, never a name match), e.g. "sglang.srt.models.qwen3_moe:Qwen3MoeDecoderLayer",
  layer_kind:   short name of the kind (one code path + one shape set),
  layer_indices:[int, ...]  -- every layer of the kind (layer 0 usually differs: residual=None),
  representative_index: int -- the kind's smallest index other than 0,
  tp:           int -- the serving TP (the layer task runs one TP group),
  cases:        [{step_type: "decode"|"target_verify"|"prefill_chunk"|"draft", width: <tokens per step>,
                  context: <KV length bucket>, weight: <share of the layer's device time>}, ...]
                from the workload and the trace's step kinds (decode width = running requests per step;
                speculative verify width = requests x draft tokens). Only decode cases are frozen downstream;
                list the others anyway, they become refusals,
  live_call_path: one line: how you know layer_class is the live one,
  speculative:  {algorithm, num_draft_tokens} when the server speculates (optional),
  engine:       {page_size, kv_cache_dtype, attention_backend, cuda_graph_decode, ...} (optional)
}
```

`est_gain_pct_expected` for L4 follows the co-optimization method like every other level (launches and syncs
removed per layer x layers x steps, intermediate HBM traffic removed, the stages' own floors kept; low
concurrency makes the launch share large, but check that GEMM / attention do not already take nearly all the
time). Set `route: "single_kernel"` when optimizing the layer's kernels one by one is expected to give as much.

## Freezer (PHASE=freeze)

Inputs: `PACK` (a KF L4 info pack: `meta.json`, `kernels/requested_kernel.json`), `TASK_DIR`, `MONO_EVAL_DIR`,
`MODEL_PATH`, `TP_GROUP` (e.g. `6+7`), `GPU_POOL` (its first id), `GPU_LOCK`, `MK_PRUNE_CACHE`, `MK_SCRIPTS`.

Build the frozen layer task with the kernel-ut skill's layer path:
`<WORKFLOW_DIR>/knowledge/kernel_extraction_skills/kernel-ut/references/layer-ut.md` (GPU discipline, §2 "KF L4
info pack", §3 Judge, §4 Deliver). In short:

```bash
export MK_TP_GROUPS=$TP_GROUP MK_PRUNE_CACHE=$MK_PRUNE_CACHE
python3 $MK_SCRIPTS/freeze_plan.py from-kf $PACK --tp-groups $TP_GROUP --gpu-pool $GPU_POOL \
  --gpu-lock $GPU_LOCK --model $MODEL_PATH --out $TASK_DIR/freeze_spec.json
cd $TASK_DIR && setsid nohup python3 $MK_SCRIPTS/freeze_layer.py run --task $TASK_DIR \
  > $MONO_EVAL_DIR/freeze.out 2>&1 < /dev/null &
# poll $TASK_DIR/freeze_status.json in bounded loops until FREEZE_LAYER: DONE or a failed step
```

Fix a failed step's cause and rerun as layer-ut.md says (never relax a check, never hand-edit
`freeze_spec.json`, never edit `kernel_workflow/layer` or the vendored harness). Do not author or optimize
anything. Return `{"ok": <run/RETURN.json status == "frozen">, "task_dir": TASK_DIR, "status": ...,
"required_gpu_count": ..., "excluded_step_types": [...], "reason": "<blocker when not ok>"}`.

## Verifier (PHASE=verify)

You did not build `TASK_DIR` and do not trust its report. Run, exactly as layer-ut.md §3 "Independent
verification" says, `verify_freeze.py --static-only` and then the full `verify_freeze.py` under
`bash $GPU_LOCK $GPU_POOL`, and return `{"ok": <true only for FREEZE_VERIFY: PASS>, "report": "<report path>",
"reason": "<the failing checks>"}`. Never edit the task, never rerun with relaxed flags.

## Integrator (`MONO_CAND_OVERLAY` in your inputs)

The candidate is a **prebuilt** overlay: `MONO_CAND_OVERLAY` = `CURRENT_OVERLAY` + the MonoKernel hand-back under
`geak_mono/` + one rebind of the decoder layer class (`KERNEL_RESULT.target_callable`) to the hand-back's adapter.
Do not build, copy over or edit it: bench THAT directory as the candidate (`PYTHONPATH=$MONO_CAND_OVERLAY`,
nothing else changes in the serve command), against `CURRENT_OVERLAY` as the reference, with your normal fresh-
server legs, parity / accuracy probe and noise rules.

The adapter takes the MonoKernel path only inside the range its `support.json` declares and calls the native
forward elsewhere, so a server that silently runs native looks like "no gain". Before you believe any number:

1. Keep every TP worker's stderr in the candidate leg's server log (do not filter it).
2. Run `MONO_ENGAGEMENT_CMD` with that log (and any per-worker logs) appended, e.g.
   `python3 <WORKFLOW_DIR>/scripts/kf_mono.py engagement --tp <MONO_TP> $CB/cand/server.log`.
   It prints one JSON object: `ok` is true only when every TP rank printed `[mk_guard] {"event": "engaged"...}`
   (or, for a hand-back without a runtime guard, the loader printed `[geak_mono] {"event": "bound"...}` in every
   worker) and nothing refused.
3. Return that object verbatim as `mono_engagement` in your result. When `ok` is false, the verdict is
   `gate: "rejected"` with `reason: "mono_not_engaged: <its reason>"`, whatever the throughput says.

CUDA/HIP graphs stay on as deployed: the hand-back was gated graph-capturable. A crash at capture or a
`[geak_mono] {"event": "refused"...}` line is a rejection with that line as the reason, not a retry.
