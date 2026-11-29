# Fusion UT contract

Read by the UT agent of a fusion region, a kernel candidate of `e2e_workflow.js` that names a region of
the run's fusion profile (KernelFusion switched on): the kernel-extract skill on an AgentX trace replay
(`kernel_extractor`, PHASE=prepare), `kernel_extractor` PHASE=extract otherwise (in the Milestone loop, or in
HeadKernel for a region on a head's own kernel).
Your task exists so that the next step can REPLACE the whole region with fewer (usually one) kernel
launches: the GEAK kernel layer (`kernel_lane.js`) optimizes the task you build, and the e2e integrator
rebinds the region's seam (`candidate_bind`) to the result on the live server.

## FUSION UT CONTRACT

The UT must not pin the current kernel structure:

1. `kernel_src/` holds an editable copy of the seam callable (the host-side function whose body launches
   the region) together with the kernels it launches; the case runner and the timer call that seam
   callable from kernel_src with the recorded inputs -- never the member kernels directly -- so a
   candidate may change how many kernels the region launches, their grid/split and their intermediates.
2. Correctness compares only the region's outputs at the seam boundary (and any declared in-place
   mutation) with the frozen live baseline; intermediates between member kernels are not checked.
3. Execution/binding proof that every member kernel fires is required for the BASELINE leg only; for the
   candidate leg require only that the kernel_src seam implementation ran, never that the original member
   kernels still launch or keep their count/split.
4. The negative control mutates the OUTPUT of the kernel_src seam implementation (e.g. perturb what the
   host function returns or writes), so it still triggers after the members are fused away.
5. Time one call of the whole seam per case (launch overhead included) -- the win of a fusion is fewer
   launches and fewer HBM round-trips.
6. The cases cover EVERY phase in which the live server calls the seam (prefill / extend chunks of every
   served width, decode, target verify, draft), each with its served shapes and weight -- not only the
   phase the region was found in: a fused kernel that wins at verify rows can lose badly at prefill
   widths. Find them from the trace digest's step kinds and the source, not only from the region's listed
   phases, and check the cases against the served distribution (`WORKLOAD_SUMMARY` /
   `PROFILE_WORKLOAD_JSON` when given, else the baseline server log, and the region's phases / m_range):
   add every served shape with real weight that the cases lack, and weight each case by its served share.
7. `candidate_bind` is what the e2e integrator replays on the live server, verbatim, so it binds the LIVE
   seam: `meta.target_callable` and the rebind target are the callable the server actually calls, usually
   a method such as `sglang.srt.models.<model>:<Layer>.forward` (the overlay rebinds a class attribute in
   place: `"kind": "rebind", "target": "<module>:<Class>.<attr>"`). Never bind a stand-in or dispatch
   module you wrote into the task (`kernel_src/`, `baseline_overlay/`), or any module the server never
   imports: the region then runs only in the UT, the integrator finds no engagement and rejects it. The
   packer refuses such a task. If the live call site has no Python seam at all, return editable:false with
   notes "no_rebind_seam" instead of inventing one.
8. The cases call the seam with the objects the live server passes it -- the real layer instance and the
   real attention/forward-batch/backend-metadata objects, built by the live code or captured from it --
   never with stand-ins that carry attributes the live objects lack. A fast path in a candidate reads its
   state the way the live objects expose it; one that engages only on the UT's stand-ins never runs on the
   server, however fast it is.
9. A negative control restores `kernel_src/` to the bytes it held just before the control was applied
   (snapshot them first), never the pristine copy under `baseline_ref/`: in a kernel lane `kernel_src/`
   holds the CANDIDATE, and a restore to pristine makes the timing gate that follows time the baseline
   against itself. Run the timing gate on the restored candidate (or before the controls), and record
   the sha256 of `kernel_src/` that was timed in `run/ut_result.json`.
10. Hold the candidate to the served process's MEMORY HEADROOM. The live server sizes its KV pool first and
    captures its CUDA graphs; the little left is what every step's activations and workspaces must fit in, and
    the largest served step already uses most of it. A fused kernel that allocates more (pipelined send/recv
    buffers, split-K workspaces, symmetric / IPC buffers) passes a timing-only UT and then starves the KV pool or
    aborts on its first large prefill. So: compute the budget with `python3 <MEM_BUDGET_SCRIPT> --log
    <BASELINE_LOG> --out run/mem_budget.json` (default 5% of the smallest per-rank headroom after start-up;
    `OPERATOR_CONSTRAINTS` may set another share) and record its `max_extra_mem_mb` as
    `meta.acceptance.max_extra_mem_mb`. The UT measures, per case, each leg's FIRST call in a fresh process
    (torch-allocator peak and the device's free-memory drop, which also sees allocations outside torch) and
    fails when the candidate's extra over the baseline exceeds the budget: a single-GPU `unittest.py` passes
    `harness_lib.measure_legs(...)`' `per_case` (it carries `extra_mem_mb`) to `harness_lib.memory_gate(per_case,
    meta)` and exits 1 when its status is `FAIL`; a multi-rank UT runs `mp_harness.py --max-extra-mem-mb
    <budget>`, which measures and gates every rank itself. Both print `GEAK_EXTRA_MEM_MB=...` and
    `MEMORY: PASS|FAIL`. The largest-width prefill case must be among the timed cases (rule 6), since that is where
    the headroom runs out.

Record `"fusion_contract": true` in meta.json.

## The unified task dir (L1–L4 share it)

Every fusion region's UT, whatever its level and whoever implements it, is one GEAK task dir with these
additions. L1–L3 use what is below; an L3 MegaKernel region adds the multi-rank part ("L3 MegaKernel" below);
L4 adds its layer-level fields later.

- **`meta.json`**, beside the fields GEAK already writes:
  - `fusion_contract: true`, `level` (`L1` / `L2` / `L3`), `mega` (`true` only for an L3 MegaKernel);
  - `analysis`: `"analysis.json"`;
  - `cases`: one entry per served case, `{"sig", "step_type", "width", "context", "weight"}` (step_type:
    prefill_chunk / decode / target_verify / draft; weight = its served share), the same signatures the
    timing cases use;
  - `regime.speculative`: `{"algorithm", "num_draft_tokens"}` from the server flags, `null` without
    speculative decoding;
  - `acceptance`: `{"min_speedup", "exact_outputs", "noise_bound", "max_extra_mem_mb"}`: the lowest weighted speedup a
    hand-back must reach at this UT (1.0 unless `OPERATOR_CONSTRAINTS` says otherwise: the e2e A/B
    decides the rest), the outputs that must match bit for bit (in-place writes such as a KV-cache slot;
    `[]` when none), the measured noise of the baseline against itself (`run/self_noise.json`), and the
    per-rank device-memory budget of rule 10 (`run/mem_budget.json`).
- **`analysis.json`**: the region's entry of the fusion analysis, as given in `FUSION_ANALYSIS` (or the
  `analysis` of the `FUSION_SCOPE` entry): why it is fused, at what level, the expected gains of both
  routes. Copy it; do not re-derive it.
- **`controls/`**: the negative controls as files another implementer can re-run. Each control is a
  directory `controls/<name>/` holding the files that replace their namesakes in `kernel_src/` (the seam
  implementation with one thing broken); `controls/controls.json` lists them,
  `{"<name>": {"what": "...", "must_fail": ["eager", ...]}}`. At least `perturb_output`: the seam's output
  scaled by `1 + 4·tol`. Run every control with the task's own `unittest.py` (a copy of the task dir whose
  `kernel_src/` files are replaced by the control's): each must exit 1 (correctness FAIL; a build or
  import error does not count). Record the runs in `run/controls_result.json`, and point the source-delivery
  record's `negative_control_ref` at it.
- **`selfcheck.json`** (every level): the UT's self-check before it is handed to an implementer, summarized
  from the evidence under `run/` (`run/ut_result.json`, `run/self_noise.json`, `run/controls_result.json`):
  `{"stock_passes": true, "max_err_over_tol": <max err of the unchanged kernel_src/ ÷ tol, must be ≤ 0.1>,
  "stock_speedup": <weighted speedup of the unchanged kernel_src/, must be in 0.90–1.10>,
  "controls": {"<name>": "fail" | "pass", ...} (every `must_fail` control "fail"), "memory": "PASS" (the unchanged
  kernel_src/ is within `max_extra_mem_mb`, its extra about 0), "ok": true, "evidence": [<run/ files>]}`.
  The unchanged `kernel_src/` passes every check, its error is at most 0.1·tol and its speedup is 0.90–1.10;
  every negative control is judged as `controls.json` says. A task whose self-check is not `ok` is not delivered.

## L3 MegaKernel (`mega: true`)

A MegaKernel region absorbs a heavy expert/GEMM or attention stage together with its dispatch, combine or
communication, so its seam spans ranks. The task dir is the same; these parts are added or change:

- **`meta.json`**: `level: "L3"`, `mega: true`, `tp`, `ep` (the deployment's), `required_gpu_count` (the ranks one
  run takes: the TP or EP size of the seam's group, from the region's `required_gpu_count`), `comm` (the
  collectives inside the seam: all-reduce, dispatch, combine, ...), and the fields above (`cases[]` per step type ×
  width × context with served weights, `regime.speculative`, `acceptance`, `analysis`).
- **Multi-rank harness**: `unittest.py` runs every case on `required_gpu_count` ranks through GEAK's
  `scripts/mp_harness.py` (copy it into the task beside `harness_lib.py`, unchanged): one process per rank,
  bounded process-group initialization, the same cases module on both legs, only the seam's outputs compared
  (the max error of each rank, reduced to the max over ranks), each case timed per rank and reduced to the
  slowest rank. The protocol lines are the same: `CORRECTNESS: PASS|FAIL` (per rank), `case <sig>: ...`,
  `GEAK_GEOMEAN_SPEEDUP` / `GEAK_WEIGHTED_SPEEDUP`. Work only on the GPUs in `GPU_GROUP` (the group of
  `REQUIRED_GPU_COUNT` cards KernelFusion leased for this task), never on the rest of the pool.
- **`weights/`**: per rank (`weights/rank<r>/`), the tensors the framework actually uses after loading, including
  those outside the module tree (re-ordered expert weights, scales, routing tables). Load them, never re-derive
  them from the checkpoint at test time.
- **`reference_io/`**: per rank (`reference_io/rank<r>/`), the seam's inputs and outputs of every case captured
  from the ONLINE server (a capture hook on the live seam, every rank of one step). This is the Mega-only
  exception to the kernel-extract default (frozen-baseline outputs from generated inputs): a cross-rank seam's
  inputs (routing, peer buffers, metadata) cannot be generated faithfully. Note the capture in `run/`.
- **`controls/`**: beside `perturb_output` (scaled by `1 + 4·tol`), at least `single_rank_deviation` (one rank's
  output is off by 4·tol, the others exact), `missing_communication` (the candidate skips a collective and
  returns its local result), and `stale_output` (returns the previous step's output, or a buffer it did not
  write this call). Each must FAIL on the rank(s) it breaks.
- **Hand-back**: `support.json` adds `required_gpu_count` (the same as the UT's); `init.py` prepares every rank
  (symmetric-memory / IPC registration, JIT of every width) before the KV cache is sized.
- **Delivery**: a MegaKernel UT that passes goes in the manifest's `tasks`, with `gpu_group` (the
  `GPU_GROUP` it ran on) in `run/requested_kernel.json`: KernelFusion gives its lane that group. Do NOT put
  it in `deferred_tasks` because it needs several GPUs -- only a UT that did not pass belongs in
  `failed_tasks` / `deferred_tasks`, with its concrete blocker.

## The hand-back the UT is accepted against

Whoever implements the region hands back one directory (`scripts/fusion_handback.py`): `kernel_src/` (the
only change), `support.json` (`phases`, `m_range` or `widths`, `dtypes`, `refusals`: where it engages and
where it falls back to the stock path; `required_gpu_count` for an L3 MegaKernel), `init.py` (optional),
`ut_result.json` (this UT's result on it, with `extra_mem_mb` from its memory gate) and `notes.md`. A GEAK kernel lane produces it through the fusion-kernel skill. KernelFusion checks it against
this task dir (`acceptance.min_speedup`, `acceptance.max_extra_mem_mb`, the candidate_bind file) before the e2e A/B.

## AgentX: the kernel-extract skill (PHASE=prepare)

Explicit user scope (overrides the default selection): build exactly ONE task for the single entry of
FUSION_SCOPE, named by its `task`. The entry is a FUSION REGION: declare its device_kernels as one joint
boundary (joint_ut.phases) owned by that task, reached through the entry's seam (or the narrowest
enclosing live callable; record why). The candidate leg will rebind that callable to one fused
implementation, so the oracle is taken at the region boundary. Reuse this run's evidence
(PREVIOUS_WORKLOAD_JSON / PREVIOUS_RANKING_JSON / PREVIOUS_UT_DELIVERY and the traces under TRACE_DIR);
do not launch a new full replay. This region is your ONLY job and the time in REMAINING_MIN is all
yours: do not defer or stop early for budget. When an input is hard to reconstruct (quantized checkpoint
operands, split/partial buffers, library-op wrappers), build it the way the live path does -- load the
real tensors from MODEL_PATH, call the live producer, or bind below the wrapper -- and verify by running
it. Other regions are prepared in parallel on the other GPUs: use only GPU_ID (an L3 MegaKernel region: the
whole group in GPU_GROUP, REQUIRED_GPU_COUNT ranks) for UT work and write only under EVIDENCE_DIR and your task dir. Complete source extraction, UT authoring and GPU validation, keep a
failure in the delivery with its concrete blocker, pack with `agentx_kernel_preparation.mjs
--emit-prepared` and return ONLY {delivery_path, prepared} (prepared = that command's stdout VERBATIM).
Do not optimize or integrate.

## Other workloads: kernel_extractor (PHASE=extract)

Build the immutable unittest task dir for a FUSION REGION, not a single kernel. The baseline leg is the
live, unfused region reached through ONE Python seam (KERNEL.target_callable, a function whose body
launches every kernel in KERNEL.device_kernels); candidate_bind rebinds that seam, so the candidate leg
runs the fused implementation from kernel_src/. Record I/O at the seam boundary (KERNEL.inputs_outputs)
for the oracle. If the given seam does not cover the region, use the narrowest enclosing callable that
does and say so in notes; if none exists return editable:false with notes "no_rebind_seam".
