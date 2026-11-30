# e2e_workflow.js — full text of compressed comments

Long rationale comments of `e2e_workflow.js` were shortened to one line ending in `(notes Nxxx)` so the script
stays under the Workflow tool size limit (524288 bytes; the script cannot be split: no import/require in the sandbox).
Each entry keeps the original comment verbatim, the line it was at when moved, and the code line it precedes.

## N001

near: `if (typeof _rawArgs === 'string') {` (was line 36)

```text
The driver agent may pass `args` as a complete JSON string with stray trailing characters
(e.g. an extra '}'). Parse tolerantly: retry while trimming the tail, bounded so a truly
malformed payload still fails loudly.
```

## N002

near: `function tlAgent(prompt, o, attempt) {` (was line 52)

```text
Called at dispatch (before the await): events stay in dispatch order, which the ledger's
positional join relies on, and hung or throwing attempts are still recorded. Returns the event
(null when off); the caller sets `ok` once the attempt resolves.
```

## N003

near: `const m = TL_ROLE_RE.exec(String(prompt || ''));` (was line 57)

```text
Identity comes from the prompt's `You are the <role>. PHASE=<sub_phase>.` line (also in the
transcript), not from opts.label, which is free-form display text.
```

## N004

near: `if (A.optimizer != null && typeof A.optimizer !== 'string') {` (was line 91)

```text
Call the single-language worker lane directly: going through the kernel_workflow.js dispatcher
would nest e2e -> dispatcher -> worker (3 levels), which the runtime forbids.
```

## N005

near: `const GPU_FAMILY = gpuFamily(EXPECTED_GFX);` (was line 137)

```text
ISA isolation and product policy are separate: any isolating family (GPU_FAMILIES) avoids CDNA
priors, but only an exact product identity selects calibrated peaks, serving backend and image policy.
```

## N006

near: `const E2E_FAMILY = {` (was line 142)

```text
E2E-only facts per GPU family (GPU_FAMILIES name). A family with no entry gets none of them, so its
prompts are unchanged.
  vllmOnly         vLLM is the only serving backend validated on the family: it is the default,
                   and model mode refuses any other (the R9700 / R9600D rule below is product policy)
  noFp8Matrix      no fp8 matrix instruction: the fused-fp8 prompts name an in-register upcast
  archConstraints  what the MI-series role files and e2e knowledge get wrong on the family, given
                   to every E2E role (ARCH_CONSTRAINTS) and the three hand-built DEEP prompts
```

## N007

near: `const laneArgs = (wfArgs) => {` (was line 173)

```text
Every nested lane call builds its args here, so none silently takes the lane's own defaults;
test_e2e_lane_defaults.py fails on a `scriptPath: KERNEL_WF_SCRIPT` call that doesn't.
ablLaneArgs() forwards the ablation arm; llm_stats is forwarded only when the parent got one
explicitly. wfArgs spreads last so a per-call value wins (family isolation still forces KB off).
```

## N008

near: `...(A.routing != null ? { routing: String(A.routing) } : {}),` (was line 184)

```text
routing is opt-in and forwarded ONLY when the parent set it explicitly, so a routing run reaches
the child lane's helper scopes instead of the experiment silently covering the parent alone.
```

## N009

near: `if (MODEL_PATH && GPU_FAMILY.isolate && !RDNA4_ISA && !E2E_FAMILY.vllmOnly) {` (was line 289)

```text
Any other isolated family needs its E2E serving policy (E2E_FAMILY vllmOnly) before model mode runs;
without one it would start with the global backend and MI-series advice. A pass-through is fine.
```

## N010

near: `const SERVING_TP = parseInt(A.tp != null ? A.tp : (A.serving_tp != null ? A.serving_tp : 1), 10);` (was line 312)

```text
Serving TP + GPU set, used for EVERY e2e serving launch (baseline, sweep, integrate, validate,
profile) and kept fixed so deltas stay comparable. Distinct from GPU_LIST, the pool for isolated
benchmarks and kernel lanes. Default TP=1; SERVING_GPU defaults to the first TP ids of GPU_LIST.
```

## N011

near: `function resolveServingEp() {` (was line 318)

```text
Expert-parallel degree of the BASELINE launch; run_e2e.py always sends it (_resolve_ep). It is a
KB addressing dimension beside TP; the Config Tuner may change it mid-run, and the accepted value
lives in accepted_config. With launch details but no args.ep, fail rather than guess: a wrong ep
files the results under another deployment.
```

## N012

near: `const RESERVE_WORKLOAD_SPEC = A.workload_spec && typeof A.workload_spec === 'object'` (was line 367)

```text
A trace replay's final phase (Finalize's search leg, Validate's canonical legs, 40min for the rest)
outranks a smaller reserve and the cap. Read from raw args: it must resolve AgentX as IS_AGENTX does.
```

## N013

near: `const TIME_TAIL_CAP_MS = parseInt(A.time_tail_cap_s != null ? A.time_tail_cap_s : 10800, 10) * 1000;` (was line 407)

```text
Cap on the dispatch-deadline tail (budget − deadline). Deadlines are max(60% of budget,
budget − cap): small budgets keep the 60% rule, large ones don't idle ~40%. Default 3h.
```

## N014

near: `const TIME_HEAD_DEADLINE_MS = TIME_BUDGET_EFFECTIVE_MS != null` (was line 410)

```text
Point after which no mode starts new head/milestone/wave work. Defined here (not at the deadline timer)
because deep mode references it far earlier; TIME_DEADLINE_HIT is armed on it below.
```

## N015

near: `const FAST_HEAD_DEADLINE_MS = parseInt(A.fast_head_deadline_ms != null ? A.fast_head_deadline_ms` (was line 432)

```text
No new head ops after this point, so in-flight heads and the final phase fit in FAST_BUDGET_MS.
Default max(60% of the budget, budget − TIME_TAIL_CAP_MS).
```

## N016

near: `const FAST_HEAD_WF_MS = parseInt(A.fast_head_workflow_ms != null ? A.fast_head_workflow_ms : 5400000` (was line 436)

```text
Per-head nested workflow time cap (fast mode only; per parallel GPU lane) so one recursive kernel
run can't eat the budget. Default 90min: a non-trivial DSL author can need ~80min.
```

## N017

near: `const MILESTONE_MIN_PCT = parseFloat(A.milestone_min_pct != null ? A.milestone_min_pct : 5);` (was line 443)

```text
Milestone skips editable kernels below this pct_gpu_time (Amdahl: a few % can't beat the e2e noise
band). Overrides MIN_KERNEL_TASKS: if no candidate clears it, Milestone stops.
```

## N018

near: `const TUNING_KB_ENABLED = !GPU_FAMILY.isolate && String(A.tuning_kb != null ? A.tuning_kb : 'true') ` (was line 457)

```text
tuning-kb/ is the skillset's per-model answer key (verified wins + artifacts): fine in production,
contaminating in a blind eval. tuning_kb="false" tells the role not to read it.
```

## N019

near: `const HEAD_THRESHOLD_PCT = parseFloat(A.head_threshold_pct != null ? A.head_threshold_pct : 5);` (was line 460)

```text
No tuning op budget on purpose: tuning ops are cheap and cumulative; the role decides when to stop.
Head-kernel track (GEMM/attention) — the highest-pct_gpu_time ops, optimized regardless of edit flag.
```

## N020

near: `const HEAD_AUTHOR_MAX = parseInt(A.head_author_max != null ? A.head_author_max : 2, 10);` (was line 465)

```text
Languages to author per head op, in the Op Benchmarker's ROI order (GEMM: flydsl, then triton).
Default 2 in every mode; raise it to try hip/ck when the headroom justifies the cost.
```

## N021

near: `const HEAD_PROTECT_PCT = parseFloat(A.head_protect_pct != null ? A.head_protect_pct : 30);` (was line 468)

```text
An op at or above this pct_gpu_time is never silently skipped: a bake-off fault, no-win or failed
extraction is flagged loudly, and the author route still runs when a plan exists.
```

## N022

near: `const HEAD_CORRECTIVE_MAX = parseInt(A.head_corrective_max != null ? A.head_corrective_max : 2, 10);` (was line 471)

```text
Corrective re-author: a head winner rejected at the e2e gate for a fixable integration posture
(e.g. lazy JIT compile in TP>1 warmup, a host sync that breaks graph capture) gets a targeted fix of
the existing kernel and one more A/B. Not charged to HEAD_BUDGET; skipped after the kernel deadline.
Per-head cap; 0 disables.
```

## N023

near: `const SURGICAL_FIX = String(A.surgical_fix != null ? A.surgical_fix : 'true') === 'true';` (was line 476)

```text
SURGICAL-FIX tier (default ON): before the hours-long kernel_workflow re-author, one kernel_surgeon
agent makes the smallest fix for the reject diagnosis, self-verifies on the immutable unittest and
re-gates (most rejects are tiny seam bugs). Escalates only if that fails; surgical_fix=false skips it.
```

## N024

near: `const IMPLAUSIBLE_SPEEDUP_MARGIN = parseFloat(A.implausible_speedup_margin != null ? A.implausible_s` (was line 487)

```text
Amdahl is only an estimate (GPU time is not wall time; an overlay can touch several profile rows),
so exceeding it by this margin requests a measurement review, not a reject.
```

## N025

near: `const seen = new Map();` (was line 512)

```text
IDs identify disjoint rows in ONE profile/denominator (kernel + shape + phase). Do not count a
module total together with its children, or duplicate a split-K reduction already in a group.
```

## N026

near: `function speedupNeedsReview(pct_gpu_time, isolated, integ, upperPct) {` (was line 538)

```text
upperPct: the analysis' own upper bound for this candidate in target-metric % (fusion-analysis serving layer),
when it has one. A serving-layer estimate already includes effects device time misses (tail metrics, queueing),
so the larger of it and the device-time estimate is what a measurement is held against.
```

## N027

near: `function integAccepted(integ, pct_gpu_time, isolated, upperPct) {` (was line 583)

```text
runIntegrateBothLegs resolves the review before any caller can bank the candidate. A confirmed
measurement can exceed the estimate by any amount; actual parity failures still reject.
```

## N028

near: `if (TIME_HEAD_DEADLINE_MS != null) DEEP_HEAD_BUDGET_MS = TIME_HEAD_DEADLINE_MS;` (was line 604)

```text
An orchestrator budget replaces the 24h default. Deep uses the shared dispatch deadline so its burst
drain, final e2e gate and the final phase still fit before the kill.
```

## N029

near: `const DEEP_WAVE_BUDGET = parseInt(A.deep_wave_budget != null ? A.deep_wave_budget : 3, 10); // kerne` (was line 622)

```text
When all lanes plateau they are re-seeded with fresh authoring directions (weighted to the
dominant-Amdahl head) instead of exiting, so the run uses its whole budget.
```

## N030

near: `const DEEP_CONVERGE_STREAK = parseInt(A.deep_converge_streak != null ? A.deep_converge_streak : 3, 1` (was line 626)

```text
Convergence stop + agent-budget backstop: after K waves with no new isolated or e2e gain the loop
finalizes, and DEEP_AGENT_BUDGET keeps nested-agent spend under the runtime's hard agent cap (which
throws and skips finalize).
```

## N031

near: `const CORRECTNESS_SPEC_CONFIG = (() => {` (was line 653)

```text
vLLM simulates inside the seed's --speculative-config instead (a "synthetic" rejection sampler);
run_e2e forwards the same config with real verification, which is what those probes serve with.
```

## N032

near: `const E2E_WARM_START = KB_ARGS.warm_start.trim().toLowerCase() || 'on';` (was line 703)

```text
E2E-LEVEL WARM START — the DEPLOYMENT knowledge base: was this deployment (model, gfx, framework
+ version, precision, tp, isl/osl/conc) tuned before? Module A reads the store and validates on
this box before believing it; Module B records this run at the end. A.warm_start governs both
this and the kernel layer:
  on (default)      | read the ladder, validate the top candidate on this box, ADOPT if it wins.
  reference         | read only; never bench, never adopt — the offer is prose for later agents.
  return_after_read | resolve + validate, then return before the optimization flow runs.
  off/false/none    | nothing: no phase, no agent, no log.
```

## N033

near: `const E2E_KB_PLANE = ['local', 'remote', 'both'].includes(String(A.e2e_kb_plane || '').trim())` (was line 717)

```text
Deployment-store plane, derived from kb_mode once here so reader and writer agree:
  local   on-disk store only (offline rehearsal; no network, nothing permanent).
  remote  the KB Store service only.
  both    local first, remote as well — a network failure is reported, not fatal.
Default `both`: the local copy is free and survives an unreachable service.
```

## N034

near: `const KB_IDENTITY_BASENAME = 'kb_identity.json';` (was line 728)

```text
Where the warm-start read writes this run's KB address; run_e2e.py reads it to write the record
if this process never does. Must match interface/run_e2e.py KB_IDENTITY_FILE.
```

## N035

near: `const E2E_WARM_START_MIN_SPEEDUP = Number.isFinite(parseFloat(A.e2e_warm_start_min_speedup))` (was line 731)

```text
Two floors: this read floor ("worth knowing about"; drops only records that lost) and the bench
floor below ("worth a 20-40min launch"). `e2e_`-prefixed because the kernel lane's
warm_start_min_speedup means its own thing; the bare name is still honoured.
```

## N036

near: `const E2E_WARM_START_BENCH_MIN_SPEEDUP =` (was line 738)

```text
Bench floor: below it the offer stays a reference (a ~1.01x claim is within session drift). Not
applied to kernel replay, whose stored speedup is isolated; E2E_WARM_START_KERNELS_N budgets that.
```

## N037

near: `const E2E_WARM_START_KERNELS_N = parseInt(` (was line 766)

```text
How many stored KERNELS get replayed through a fresh integrate A/B. Each one is another two server
launches, so this is a budget, not a completeness target — the rest stay references.
```

## N038

near: `const E2E_REPLAYABLE_KINDS = new Set(['patch', 'env', 'flag']);` (was line 770)

```text
Win-kinds rebuildable from a record alone: `patch` re-applies a diff through the overlay;
`env`/`flag` re-route to an implementation already installed. Other kinds (e.g. `authored`, whose
build workspace dies with its run) replay via the record's prebuilt overlay.tar.gz when present,
else are demoted to a reference (never reported as a failure).
```

## N039

near: `const WARM_START_ROLES = new Set(['system_architect', 'config_tuner', 'tuning_specialist']);` (was line 775)

```text
Roles told about the warm start. Excludes e2e_integrator and director:validate, which produce the
authoritative numbers. tuning_specialist is included: a stored tuned artifact saves hours of search.
```

## N040

near: `const KB_ENV_PRELUDE = '. "${WORKFLOW_DIR}/scripts/kb_env.sh"; ';` (was line 778)

```text
Credentials and trust for every emitted KB command come from scripts/kb_env.sh, which run_e2e.py
sources too, so both programs share one definition. (shq is declared later, so quoting is inline.)
```

## N041

near: `const USE_EXPERT_SKILLS = !GPU_FAMILY.isolate && String(A.use_expert_skills != null ? A.use_expert_s` (was line 781)

```text
Expert skills: human-authored, validated recipes (perf_knowledge/expert_skills/) used as advisory
high priors that roles reproduce and gate by the usual on-box A/B; never override measurement.
Default off (use_expert_skills="true" enables); flag and dir are passed to the kernel layer.
```

## N042

near: `const ISL_DECLARED = A.isl != null ? parseInt(A.isl, 10) : null;` (was line 792)

```text
The caller's declared ISL/OSL, kept apart from the resolved target shape (they differ on a trace
replay); the resolved ISL/OSL/CONC are defined after the workload kind is parsed.
```

## N043

near: `const WORKLOAD_SPEC = A.workload_spec && typeof A.workload_spec === 'object'` (was line 797)

```text
Workload IDENTITY — the synthetic sweep, or a trace replay that owns its load. Under Hyperloom,
run_e2e.py exports BENCH_CLIENT / E2E_METRIC / AGENTX_* from the handoff. Standalone, declare it
as args.workload_spec (the handoff's object) or args.workload_kind="agentx_trace_replay" (the
canonical setup below; workload_spec overrides any part). AgentX extraction resumes its saved
declaration when no new workload is supplied.
```

## N044

near: `const AGENTX_DEFAULTS = {` (was line 809)

```text
The canonical AgentX submission setup: leaderboard values, not tuning knobs. A deviating run is
stamped non-canonical and never KEPT; the inner search legs run the scenario's 900s floor, so
they are always non-canonical.
```

## N045

near: `failed_request_threshold: null,` (was line 822)

```text
Not defaulted: the client picks the tolerance per leg (MEASUREMENT_PURPOSE: exploring vs
compared). A declared value overrides it for the whole run.
```

## N046

near: `metric_basis: 'e2e_norm_intvty_p50',` (was line 825)

```text
TTFT-inclusive P50 interactivity, 1 / P50(E2EL/OSL) tok/s/user: the axis Hyperloom keeps
AgentX candidates on, with its guards beside it (see agentxAxisNote). Hyperloom declares its
own basis; this is the default.
```

## N047

near: `const CONC = parseInt(AGENTX && AGENTX.concurrency != null ? AGENTX.concurrency` (was line 831)

```text
ONE concurrency for the run: roles pass CONC=<WORKLOAD.conc> on every bench line, which outranks
bench_env.sh, so workload_spec.concurrency must win here.
```

## N048

near: `function resolveTargetShape() {` (was line 836)

```text
Kernel-targeting shape — the shape roles synthesize kernel inputs against. On a trace replay
isl/osl aren't measured (aiperf owns lengths), but roles size tiles and GEMM shapes from them, so a
1024/1024 placeholder would aim the search far below the real load. Mirrors
interface/run_e2e.py::_targeting_shape so both entries resolve the same shape and provenance.
```

## N049

near: `const obsIsl = parseInt(AGENTX.observed_isl, 10);` (was line 853)

```text
Use an explicit observed shape if given; never guess or hard-code a corpus average (it moves
with corpus, tokenizer and window). Otherwise the baseline bench measures it and
adoptMeasuredShape() installs it, which is why no kernel work starts before the baseline.
```

## N050

near: `function adoptMeasuredShape(isl, osl, where) {` (was line 870)

```text
Install the shape the baseline served (bench_e2e.sh observed_isl/observed_osl: per-request mean,
median across replicas). Called right after Setup, before any kernel work.
```

## N051

near: `function ensureMeasuredShape() {` (was line 885)

```text
The baseline summary can land after Setup returns (a leg relaunched after a hardware fault), so
the prompt builder also retries adoption lazily: the first prompt built after the summary
appears installs the real shape. A no-op once measured.
```

## N052

near: `const METRIC_BASIS_OF_AXIS = {` (was line 919)

```text
The axis bench_e2e.sh medians must be selected here: its default (output tok/s) barely moves on a
prefill-heavy trace. This is bench_summarize.py's _BASES flattened (E2E_METRIC -> metric_basis);
test_bench_env_channel.py keeps the two in sync.
```

## N053

near: `function resolveAgentxMetric() {` (was line 948)

```text
Precedence: the declared basis; else an exported E2E_METRIC (it outranks bench_env.sh); else
the standalone default. An axis bench_summarize.py can't measure fails here, before the baseline.
```

## N054

near: `const AGENTX_GUARD_DROP_PCT = 5.0;` (was line 975)

```text
How far each guard may fall before a gain on the graded AgentX axis stops counting, when the
caller states no KEEP rule: the noise band Hyperloom holds its AgentX guards to.
run_e2e.py DEFAULT_AGENTX_GUARD_DROP_PCT is the same number.
```

## N055

near: `function agentxAxisNote() {` (was line 979)

```text
The prompt's note on the graded axis: its unit and the guards bench_summary.json carries beside
it. A caller's KEEP rule names its own guards, so the total guard and the Validate verdict on
the guards are only added without one.
```

## N056

near: `['AGENTX_CANONICAL_DATASET', AGENTX.canonical_corpus || AGENTX_DEFAULTS.corpus],` (was line 1037)

```text
The reference the run is compared against; overriding the corpus, entry count or window
doesn't move it (so such a replay is non-canonical). Declare canonical_corpus /
canonical_num_entries / canonical_duration_s to move it.
```

## N057

near: `const INIT_BASE_OVERLAY = String(A.initial_overlay_pythonpath || '');` (was line 1084)

```text
Schema-v2 handoffs may carry the overlay stack behind Hyperloom's current best. It is part of the
baseline configuration, so it stays underneath every later candidate overlay.
```

## N058

near: `const NOISE_BAND_DEFAULT = parseFloat(A.noise_band_pct != null ? A.noise_band_pct : 0.5);` (was line 1120)

```text
Acceptance noise band (%): 0.5 unless the Director or an explicit noise_band_pct widens it. A trace
replay's replicas spread a few percent, but that is not its default: one kernel's A/B rarely moves
e2e that far, and run_e2e.py holds the final pair to the KEEP rule. A TTFT-inclusive axis needs an
explicit noise_band_pct.
```

## N059

near: `function gateNoiseBand(reported) {` (was line 1125)

```text
The gate band from the Director's value. On a trace replay an explicit noise_band_pct is a floor
the Director can only widen; a fixed-shape run uses the Director's value.
```

## N060

near: `const BASELINE_EXTRACT_RETRIES = parseInt(A.baseline_extract_retries != null ? A.baseline_extract_re` (was line 1138)

```text
A resolvable FROZEN baseline (seeded baseline_overlay/ + meta.candidate_bind, or an importable
meta.baseline_callable on the op track) is the mandatory speedup denominator; without it the
unittest would time the candidate against its own naive scaffold. Re-extract up to this many
times, then treat the extraction as failed (flag if dominant, else skip).
```

## N061

near: `function evalDirDivergence(override, returned) {` (was line 1152)

```text
The caller reads workflow_return.json and recovers results only from a pinned eval_dir, so a Director
that builds a sibling directory leaves the whole run where the caller never looks.
```

## N062

near: `const PHASES = String(A.phases || 'all').split(',').map(s => s.trim()).filter(Boolean);` (was line 1161)

```text
Phase-scoped driving (so a long run survives host-session compaction): args.phases = subset of
{setup,config,tune,head,kernel,final}, default 'all'. State crosses phases via the return value (no
fs): pass the prior return back as args.state. Unrequested phases load carried state.
```

## N063

near: `let tuning = ST.tuning || null;` (was line 1177)

```text
Hoisted: WarmStart's integrate legs reach tuningIntegrateInputs() before the TuningSkillset phase
runs, so `tuning` must already be declared; that phase reassigns it.
```

## N064

near: `gfx: { type: 'string' }, device_target: { type: 'string' },` (was line 1194)

```text
Deployment dimensions the KB addresses a page by, from the Director's preflight. gfx, product
target and physical CU count are required (device_name is optional telemetry). Never guess: the
service has no DELETE, so a wrong page is permanent.
```

## N065

near: `const PROFILE_ROW_SCHEMA = obj({` (was line 1203)

```text
admitHeads adopts entity_kind from these rows, so a row without it silently refuses every head.
device_kernel is required on gpu_kernel rows too; admitHeads checks that (no conditional schema here).
```

## N066

near: `const AGENTX_PREPARATION_SCHEMA = obj({` (was line 1227)

```text
Returned after source extraction and GPU UT validation. Ranking metadata stays in files, but the
finished envelope travels in the reply (this script can't read files; see RUNTIME SANDBOX
CONTRACT): `prepared` is the verbatim, gated stdout of `agentx_kernel_preparation.mjs
--emit-prepared`, shaped like STRATEGY_SCHEMA's queues.
```

## N067

near: `const KB_RESOLVE_SCHEMA = obj({` (was line 1263)

```text
`e2e_store.py resolve` output, passed through verbatim. Nothing is required or typed as a number:
an unwritten page answers with empty candidates + `read_reason`, and `speedup` can be null.
```

## N068

near: `sorted_by: { type: 'string' }, champion_metric: { type: 'string' },` (was line 1270)

```text
How the offer is ordered (throughput, high to low) vs the metric the rung crowns its champion
on; a coarse rung is ordered by throughput but still promotes on speedup.
```

## N069

near: `curation: { type: 'object', additionalProperties: true },` (was line 1273)

```text
Why a rung came back empty, in counts ("never recorded" vs "filtered by the floor"). Its
`read_plane` is the first rung that saw anything, not necessarily the one that answered.
```

## N070

near: `const TUNING_SCHEMA = obj({` (was line 1277)

```text
Result of the tuning-skillset phase. pre/post are its own isolated-server A/B legs (not the run
baseline), so tuning_delta_pct is an attributable share. No accept is banked without
engagement_verified.
```

## N071

near: `live_tree_files: arrStr,` (was line 1289)

```text
DATA paths the deploy writes inside an installed package tree (e.g. aiter/configs/*.csv): the
carve-out from the Integrator's clean-live-tree check. Data only; code goes in apply_overlay.
```

## N072

near: `apply_overlay: { type: 'string' },` (was line 1292)

```text
Code a tuned artifact needs in order to bind (e.g. a routing switch), shipped as a reversible
overlay like a head env-winner's routing patch, never as a live-tree .py edit.
```

## N073

near: `const SMOKE_STATUS = { type: 'string', enum: ['pass', 'fail'] };` (was line 1311)

```text
Extraction smoke gate: exactly lowercase "pass" or "fail" (every gate tests `=== 'pass'`); the
enum makes StructuredOutput reject free text, which belongs in smoke_detail / notes.
```

## N074

near: `candidate_bind: { type: 'object', additionalProperties: true },` (was line 1365)

```text
the baseline leg is an ENVIRONMENT (baseline_overlay/ = a frozen CURRENT_OVERLAY snapshot), and
candidate_bind is the ONE entry layered on top of it to make the candidate leg.
```

## N075

near: `ref_med: { type: 'number' }, cand_med: { type: 'number' },` (was line 1407)

```text
ab_complete=true only when both serving legs were measured; a timed-out or hung gate returns
gate:'incomplete' (ab_complete=false) with any partial ref_med / cand_med — not a rejection.
```

## N076

near: `parity_kind: { type: 'string' },` (was line 1412)

```text
How an accept's correctness was established: 'byte_exact' (greedy byte parity vs the true
baseline), 'accuracy' (sampled task-accuracy probe) or 'none'.
```

## N077

near: `tuning_in_bundle: { type: 'boolean' }, tuning_engagement_recheck: { type: 'string' },` (was line 1423)

```text
Whether the tuning deploy bundle reached final/ and still engages there (reported, not assumed:
a silently failed data install reproduces none of the tuning gain).
```

## N078

near: `let lastCommittedCheckpoint = null;` (was line 1456)

```text
No filesystem here, so a writer agent snapshots mutable replay assets atomically while the
measured stack still exists, from a structured schema-v2 intent shared by every phase.
```

## N079

near: `let KB_DIMS = null;        // the deployment dimensions the Director established during preflight` (was line 1519)

```text
e2e warm start: identity formatting + the prompt hook. These `let`s stay at their off-value
(null / '') unless Module A runs, and every consumer keys off them.
```

## N080

near: `let KB_RECALL = { e2e: null, kernel: [] };` (was line 1526)

```text
Everything this run recalled, report-ready: the address asked, what came back, what re-measuring
it here produced, and whether it was accepted (fed to the Report role). `asked` is filled even
with zero candidates: a miss and a never-recorded page are the same 404, so the ladder asked is
the finding.
```

## N081

near: `function noteKernelKB(r, label) {` (was line 1532)

```text
One collection point for the KERNEL plane's recall: every lane return (its `warm_start` block,
kernel_lane.js) passes through here, so the report shows stored patches a lane adopted.
```

## N082

near: `function kbIdentityFlags() {` (was line 1560)

```text
The ONE place e2e KB identity argv is formatted, for both reader (Module A) and writer (Module B):
a one-segment disagreement silently addresses a different page (see kb/identity.py).
```

## N083

near: `function kbPlaneFlags(plane) {` (was line 1589)

```text
--store is what the local plane writes into and is meaningless to a remote-only run; open_plane()
hard-errors without it on plane local|both, so it is not optional there.
```

## N084

near: `function kbMetricBasisFlag() {` (was line 1596)

```text
A READ takes one plane: `cmd_resolve` picks it (kb.plane:read_planes; service first, local mirror
as fallback) and reports it as `read_plane`. The graded axis is not part of the address (one page
holds several bases), so the reader states it, or mixed units would be ranked together. An
explicit recall policy requires an exact basis; otherwise the measured basis filters (unlabelled
records still match).
```

## N085

near: `function warmStartBlock(role) {` (was line 1612)

```text
Warm-start prompt injection, like expertSkillsBlock: '' when the feature is off, the role is not a
consumer, or Module A found nothing (KB_REF_DIR is set only by Module A).
```

## N086

near: `function workloadIdentityBlock() {` (was line 1638)

```text
Run-wide workload-identity invariant for EVERY role prompt (a trace replay changes what a
benchmark means); '' unless the caller declared a trace replay.
```

## N087

near: `function agentxFinalizeNote() {` (was line 1680)

```text
The reserve holds ONE search leg for Finalize, and a search-leg claim is no yardstick for Validate's
legs (a claim equal to the baseline is canonical). Both are '' off a trace replay.
```

## N088

near: `function beatsCurTput(integ, curTput) {` (was line 1711)

```text
A trace replay benches its A/Bs on the search window but curTput starts at Setup's canonical number,
and the two are not comparable: an accepted same-window win is kept for Validate's canonical A/B to
judge. A sub-threshold `stack` result still has to beat curTput.
```

## N089

near: `const standaloneExtraction = KERNEL_EXTRACT_ON && role === 'kernel_extractor';` (was line 1756)

```text
BACKEND is injected for every role: any role that calls bench_e2e.sh must forward it
(BACKEND=<backend>) so the right serving adapter (scripts/adapters/<backend>.sh) is used.
```

## N090

near: `const AGENT_TIMEOUT_MS = parseInt(A.agent_timeout_ms != null ? A.agent_timeout_ms : (FAST_MODE ? 270` (was line 1810)

```text
Resilient agent wrapper: retry a failed agent a few times, then degrade to null for the callers'
null-guards (setup re-throws). Each attempt races a timeout that resolves null (the harness turns
errors into null, not hangs): 120min (45min fast), since agents launch servers and run ~30min
benches. args.agent_timeout_ms=0 disables it; without setTimeout it is a raw agent().
```

## N091

near: `const AGENT_TIMEOUT_RETRY = String(A.agent_timeout_retry != null ? A.agent_timeout_retry : 'true') !` (was line 1815)

```text
The guard abandons the PROMISE, not the agent: a timed-out attempt keeps running its servers and legs,
so a retry runs beside it on the same GPUs and files. agent_timeout_retry=false degrades to null instead.
```

## N092

near: `const PROCESS_SAFETY = '## PROCESS SAFETY (a violation can kill the caller's orchestrator, failing t` (was line 1818)

```text
Process-safety rules prepended to EVERY agent prompt at the one `agent()` funnel: no
pattern-matched kills (they can TERM the caller's orchestrator), detach long legs from the tool's
shell manager (it group-reaps them), and never start a command with `sleep` (Claude Code 2.1.310+
refuses one of 25s+ with background tasks on; run_e2e.py turns those off too).
```

## N093

near: `let FINAL_PHASE_STARTED = false;` (was line 1864)

```text
Near the deadline, cap each OPTIMIZATION agent's hung-guard at (remaining − reserve), so a chain
of agents in one loop iteration can't overrun the reserve. Final-phase agents are exempt by
position (FINAL_PHASE_STARTED, set at the phase('Finalize') call site), not label: the
Finalize-gate tags its agents 'Finalize'. 2min floor; inert without time_budget_s.
```

## N094

near: `function atReserveFloor() {` (was line 1875)

```text
True when a new agent would only get the floor (reserve begun or under one floor away, final phase
not started): nothing measured fits, and the abandoned agent would keep using the GPUs.
```

## N095

near: `const CHECKPOINT_COMMIT_TIMEOUT_MS = 30 * 60000;` (was line 1881)

```text
A required checkpoint write (copy + hash, no GPU, 4-8min) is not bounded by the reserve cap: up to
30min, passed only at requireE2EValidationCheckpoint. A hung writer is not retried beside itself
(two writers would leave digests disagreeing with assets).
```

## N096

near: `const ABL_IMPL_MS = parseInt(A.ablation_head_trial_ms != null ? A.ablation_head_trial_ms : 1200000, ` (was line 1907)

```text
Pilot wall-clock limits, not calibrated thresholds (see study.json): preparation, the
implementation trial and an audited continuation each have their own cap. Validation is never
cut; it is the run's FINAL_RESERVE.
```

## N097

near: `compile_ok: !!(c && (c.final_patch || c.code_patch || c.tuning_artifact || c.apply_env || c.apply_fl` (was line 1947)

```text
final_patch exists only after the kernel layer's oracle passed, and a bake-off winner only
after it ran: the only compile/correctness records available here.
```

## N098

near: `const ABL_CHEAP_LABELS = /^(storage:reclaim|bakeoff |extract_op |roofline )/;` (was line 1962)

```text
B5 router: low effort only for bounded tasks with an objective validator (never authoring,
oracles or adjudication) and never on a retry, which escalates with the failure attached.
```

## N099

near: `function agentBounded(rawPrompt, opts, ablAttempt, onHung, timeoutFor = agentTimeoutFor) {` (was line 2157)

```text
Two seams meet here. With routing OFF the dispatch takes feat/geak-jev's path unchanged: the B5
static effort route (routeOptsFor; the opt-in Eikos router hook was removed in PR #574). With routing ON, Expt-3 routing
supersedes both, as on expt/3-routing: mapped scopes go through __routeDecide/__routeEscalate and every
other scope runs on the caller's options. Either way the call is hung-agent guarded by __agentGuarded.
```

## N100

near: `const ABANDONED_RUNS = new Map();` (was line 2173)

```text
Attempts the hung-agent guard abandoned inside the reserve, by label. Each is still running; an
integrator's eventual return is its A/B verdict (adoptAbandonedVerdict).
```

## N101

near: `const p2 = (!ROUTING_ON && ABL('B5') && i > 0 && typeof prompt === 'string')` (was line 2181)

```text
B5-EFFORT is a CASCADE, not a coin flip: the escalated attempt must see what the
cheap attempt actually produced, or it is just an independent retry at a higher
tier. Both attempts are charged to the task. Inert for every other arm, so A1's
retry prompt stays byte-identical. With routing ON, routing supersedes B5 (agentBounded
never applies its effort route), so the B5 retry prompt would describe a cheaper-effort
attempt that never happened; it is added only when routing is OFF.
```

## N102

near: `const CALLABLE_SPEC_RX = /^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*$/;` (was line 2250)

```text
A profile identity is a device symbol; the replacement target is a live Python callable. Keep the
two machine fields separate and require runtime evidence before bake-off or authoring.
```

## N103

near: `const stripBalanced = (symbol, opener, closer) => {` (was line 2257)

```text
Removes balanced groups innermost-first until the symbol stops changing (a single greedy pass
would span `k<a>(t<b>)` from the first opener to the last closer).
```

## N104

near: `const cut = stripped.split(/[<([]/)[0].trim().replace(/\s*::\s*/g, '::');` (was line 2277)

```text
A leftover opener never closes (the name was elided mid-template), so the name is what precedes
it. Gaps left by removed groups are closed around `::` (`at::native:: ::CatArray...`).
```

## N105

near: `const match = /^[\w:.]+/.exec(cut.replace(/^void\s+/, ''));` (was line 2280)

```text
`.` qualifies too: device_kernel is often a Python path (`aiter.fused_moe.fused_moe`), and stopping
at the first dot collapsed every aiter op to `aiter`, so unrelated ops matched each other. A trailing
ellipsis (an elided name) and an AMDGPU `.kd` descriptor suffix are not qualification.
```

## N106

near: `const truncatedPrefix = (needle, haystack) =>` (was line 2288)

```text
A name at the display limit ends mid-token (no word boundary follows). Called both ways: either
side may be the shortened one (heads carry short_name, traces the full symbol).
```

## N107

near: `function templateArguments(value) {` (was line 2292)

```text
[arguments, closed] for the symbol's first `<...>`, independent of return type and namespace.
`closed` is false when the name was elided inside the template. Separators fold to `_`, so
`<128, 4, ...>` is not a prefix of `<128, 48, ...>`.
```

## N108

near: `const [xa, xc] = templateArguments(a), [ya, yc] = templateArguments(b);` (was line 2310)

```text
The base token drops template arguments so a bare name matches its decorated spelling; when
BOTH sides carry them they must agree (many kernels differ only by their template functor).
```

## N109

near: `const candidateDepth = (c) => {` (was line 2328)

```text
A declared depth orders candidates before any runtime evidence; a missing or non-finite one
returns null so the candidate is refused (NaN would silently break every comparison).
```

## N110

near: `const observedDeeper = (verdict.deeper_live_candidates || [])` (was line 2499)

```text
"Deepest" is settled by the profiler's OBSERVED nesting (kernel_selection.py's
deeper_live_candidates), not the agent-declared `depth`, which can only add a failure.
```

## N111

near: `function adoptProfiledEntityKind(head, rows) {` (was line 2519)

```text
The profiled row, not the Architect's restated entity_kind, is the authority: a head adopts
gpu_kernel only if every row its device_kernel matches is a named gpu_kernel row (exact names
first; a canonical match folds `aten::mul` with `mul`). Rows are identified by their most
specific name, since one short_name is shared across instantiations.
```

## N112

near: `if (!requiredDeviceKernel(head)) {` (was line 2575)

```text
A gpu_kernel head with no device identity would pass kernelSelectionVerified vacuously
("not a profiled GPU-head extraction"), so refuse it at admission.
```

## N113

near: `const extractFailWhy = (e) => !e ? 'none'` (was line 2598)

```text
Why an extraction failed, for logs / ledger / flagged heads. The status field is an enum
("pass"/"fail"), so the prose lives in smoke_detail; notes may be unrelated, so read both.
```

## N114

near: `const canonical = (v) => v === 'attention' ? 'attn' : v;` (was line 2621)

```text
`attention` and `attn` are one kind (agentx_kernel_preparation.mjs::opKind); a declaration that
disagrees with its own result is a defect, not a routing choice.
```

## N115

near: `function reusePreparedUT(kernel) {` (was line 2630)

```text
Hand an optimization lane the UT preparation validated, after re-asserting the invariants above;
no prepared_ut.result fails closed. Known limit: a task dir mutated after packing is not detected.
```

## N116

near: `if (smokeOk(ext) && head.source_delivery_required === true) {` (was line 2798)

```text
source_delivery_required is set only by the AgentX preparation reader, whose mode returned at
reusePreparedUT (verifySourceDelivery ran at packing). Reaching here means source evidence is
required on a path that cannot hash kernel_src (no filesystem), so fail closed.
```

## N117

near: `const abDone = (integ) => !!(integ && integ.gate !== 'incomplete' && integ.ab_complete !== false);` (was line 2809)

```text
abDone == the integrator measured BOTH legs (ref + cand) and emitted a real
verdict. gate:'incomplete' or ab_complete:false means a leg is still missing.
```

## N118

near: `const e2eFrom = (integ) => ({` (was line 2813)

```text
Publish an e2e delta with its two medians from the same A/B (ref_med before the win, cand_med
after), so consumers can restate wins against one fixed baseline; bare percentages don't compose.
```

## N119

near: `const krOf = (inputs) => (inputs && inputs.KERNEL_RESULT) || {};` (was line 2820)

```text
The KERNEL_RESULT a given integrate A/B gated. Call sites read both patch spellings
(head=code_patch, milestone=final_patch; tryCorrectiveReauthor sets both).
```

## N120

near: `const bankAccepted = (list, e, kr) => {` (was line 2824)

```text
Bank an accepted win with the fields a KB reader needs to replay it elsewhere. e2e_store.py's
_accepted_kernels keeps every field but looks up `name`, `language`, `isolated_speedup` and
`patch`, so those aliases sit beside short_name/backend/isolated (read by the report, resume state
and run_e2e.py). `e.patch` wins: a corrective re-author supplies the fixed patch.
```

## N121

near: `const LATE_VERDICT_RESERVE_FRAC = 0.25;` (was line 2847)

```text
An integrator abandoned at the reserve boundary is still measuring; with no FINISH retry allowed
inside the reserve, its late return is this A/B's only verdict. Wait for it through at most the
first LATE_VERDICT_RESERVE_FRAC of the reserve, never into AGENTX_FINAL_PHASE_MS.
```

## N122

near: `const REVIEW_TIMEOUT_HEADROOM = 1.25;` (was line 2879)

```text
The confirmation runs fresh servers for both legs with at least two timed replicas each: on a trace
replay that is ~4 replay windows plus their warmups (~2.5h at a 900s window), longer than the default
per-agent cap (AGENT_TIMEOUT_MS, 2h). A review abandoned at that cap still finishes and returns a valid
confirmation that nobody reads, so the candidate stays 'inconclusive' and loses its slot. Give the
review agent the A/B's own estimate plus headroom, never beyond the search window before the reserve.
```

## N123

near: `if (integ && integ.speedup_review && integ.speedup_review.status === 'pending') {` (was line 2899)

```text
The workflow never writes 'pending': it is the integrator's own flag, and it must neither block a
gain the estimate allows nor stand in for the confirmation the estimate requires.
```

## N124

near: `const key = JSON.stringify([original, kr, inputs.CURRENT_OVERLAY, inputs.CURRENT_FLAGS,` (was line 2914)

```text
Cache by measurement AND candidate/reference inputs. Returning the same cached A/B cannot
restart a review, including when Finalize revisits a pending integration.
```

## N125

near: `const measurementId = (/^[A-Za-z0-9_.-]{1,128}$/.test(reportedId) ? reportedId : '') || withTuning.C` (was line 3002)

```text
Only an identifier names the directory: an integrator once returned the schema's description
("computed as sha256(...) see integrate_result.json") as the id, which became the directory name.
```

## N126

near: `async function tryCorrectiveReauthor(spec) {` (was line 3066)

```text
CORRECTIVE RE-AUTHOR, used by every head-integration site. A candidate that passed the isolated
oracle and engaged live but was rejected at the e2e gate for a fixable class (rejectClass) gets up
to HEAD_CORRECTIVE_MAX fix-and-retries of the EXISTING kernel, each re-gated by a both-legs A/B.
Not charged to HEAD_BUDGET; skipped once the deadline fired. spec.base_inputs is the integrate
inputs template; spec.cur = {overlay,flags,env,tput}. Returns { banked, integ, isolated, ... }.
```

## N127

near: `const INTEGRATION_FIX_TASK =` (was line 3079)

```text
Class-specific, generic instructions: `integration` = wrong posture (JIT/capture/host-sync);
`correctness` = wrong live output. Both keep the algorithm and isolated win.
```

## N128

near: `const base = spec.base_inputs || {};` (was line 3136)

```text
Re-gate the fixed kernel in the caller's KERNEL_RESULT shape, swapping in the corrected patch,
eval_dir and speedup. Both patch fields get the new patch; a stale one would re-apply the bug.
```

## N129

near: `if (ab2 && integ2.output_parity !== 'fail') {` (was line 3162)

```text
Structured stop, not a re-classification of the prose reason: once parity no longer fails, a
throughput or review issue cannot justify another correctness rewrite.
```

## N130

near: `let ABL_NESTED_CAP_MS = null;` (was line 3187)

```text
A nested kernel workflow raced against the tightest of the fast-mode cap, B4's remaining
implementation cap (ABL_NESTED_CAP_MS, set by the head loop; null = none) and the trace-replay
reserve bound. On expiry it resolves null, which callers treat as "no kernel".
```

## N131

near: `function searchClosed(what) {` (was line 3267)

```text
The same rule for everything ahead of the Finalize-gate: the search phases, their re-profiles, the
KB replays and FINISH retries. Each checks before it dispatches; see atReserveFloor() for why.
```

## N132

near: `const _tuningMinWindowS = parseInt(A.tuning_min_window_s, 10);` (was line 3274)

```text
The tuning loop is hours of GPU work under ONE agent, which the reserve can abandon but not stop,
so it starts only with this much left before the reserve. tuning_min_window_s=0 disables.
```

## N133

near: `const CLOCK_SCHEMA = obj({ epoch: { type: 'number' } }, ['epoch']);` (was line 3336)

```text
kernel_lane.js starts no round after deadline_epoch, so the stop is a lane tail ahead of the boundary;
no_stop_s past the window leaves the TechLead free to end it early. No clock (Date.now() breaks
resume): ONE `date +%s` read, anchored to ELAPSED_MS; unreadable, only the backstop bounds the lane.
```

## N134

near: `let passthru;` (was line 3407)

```text
Recurse into the kernel layer via workflow() (one allowed level of nesting); it returns
{eval_dir, final_geomean, final_patch, validation_status, ...}.
```

## N135

near: `...(A.target_language ? { target_language: String(A.target_language) } : {}),` (was line 3413)

```text
The lane defaults to triton; a pass-through caller naming another backend must reach that
backend's own warm-start page (the slug is per-language), not triton's.
```

## N136

near: `const _isFusedOp = (c) => (c && c.is_fused_kernel === true) ||` (was line 3434)

```text
OP-IDENTITY GUARD: a fused-MoE / grouped-expert GEMM is optimized AS the fused op at its live
dispatcher seam (a dense GEMM candidate has no live call site), so tag it op_kind='moe' (keeps
gemmSynthFor's dense synth off); it is never skipped. Detected from is_fused_kernel or the
profile class/name. Shared by every strategize call site, and it also admits the queue.
```

## N137

near: `const vals = [];` (was line 3473)

```text
Everything up to the next flag is this flag's value; `--foo a b` stays one item so a
multi-valued flag is overridden as a unit rather than half-overridden.
```

## N138

near: `const KF_UNSUPPORTED = String(A.kf_unsupported_patterns || 'L4 (whole-layer MonoKernel)');` (was line 3684)

```text
Patterns inside those levels not implemented yet: ranked, but not recommended or routed. An L3 MegaKernel
(mega: true) is the analyst's call; its UT and lane run on a whole group of required_gpu_count GPUs.
```

## N139

near: `const KF_COOPT_DIR = '${WORKFLOW_DIR}/knowledge/kernel_fusion_skills/co-optimization';` (was line 3692)

```text
The fused kernel a kernel lane writes for a region: the co-optimization method (its prompt steps 0-7, then
its SKILL.md), mapped onto the region UT and its hand-back by the fusion-kernel skill.
```

## N140

near: `let KF_PRE_DEADLINE_MS = null;` (was line 3740)

```text
What runs ahead of the search gets a bounded share of it: under time_budget_s the fusion profile and the
region UTs together have a quarter of the search window left when the fusion profile starts, each agent
attempt within GEAK's own cap. The analysis reads a trace and source on no GPU: an hour per attempt.
```

## N141

near: `const singleRoute = new Set(candidates.filter((c) => c.route === 'single_kernel').map((c) => String(` (was line 3813)

```text
A region the analysis judged worth less than optimizing its kernels one by one (route single_kernel)
stays with the single-kernel track: it is never prepared or routed as a region.
```

## N142

near: `const byId = new Map(candidates.map((c) => [String(c.id), c]));` (was line 3816)

```text
The code holds the analysis to its scope: a recommended region outside KF_LEVELS is dropped, and an L3
MegaKernel needing more GPUs than the run has is recorded unprepared (mega_needs_<N>_gpus).
```

## N143

near: `async function kfPrepare(c, gpu, previous, throughput, group) {` (was line 3840)

```text
AgentX: one kernel-extract invocation per recommended region builds its region UT under the fusion UT
contract from this run's evidence; a passing one joins the prepared inventory by its GPU-time share.
```

## N144

near: `async function kfResumeRegions(strategy, heads, kernels, throughput) {` (was line 3929)

```text
A resume that carries the fusion profile but no region in its queue (a finished run resumed at HeadKernel,
so its regions were consumed, or its region UTs need rebuilding) prepares the recommended regions' UTs again
from the saved evidence, as the AgentX setup path does after the fusion profile. Returns the kernel queue.
```

## N145

near: `const kfHotspotOf = (ids) => (kfRecord.hotspots || []).find((x) => x.single_kernel_gain_pct_expected` (was line 3937)

```text
AgentX: a single-kernel target KernelExtract deferred (for budget) whose analysis estimate reaches
HEAD_MULTI_MIN_PCT gets its UT now, scoped to that one task, so HeadKernel can rank it with the others. A target
that needs several GPUs stays deferred: head lanes lease one GPU (only L3 MegaKernel regions run on a group).
```

## N146

near: `let KF_GPUS = null;   // made on first use` (was line 4016)

```text
An L3 MegaKernel region's UT runs on a whole group: its preparation leases required_gpu_count cards (makeSem,
so two groups never overlap), every other region keeps its one card. Its lanes get the group as gpu_ids with
gpus_per_job = required_gpu_count: kernel_lane.js leases the N cards per command (gpu_lock pool:N:<ids>).
```

## N147

near: `function kfExpand(c) {` (was line 4034)

```text
A routed region as a Milestone kernel candidate: the region's facts from the fusion profile; the router's
(or the kernel-extract skill's) short_name, share, backends, op_kind and prepared_ut stay.
```

## N148

near: `function kfResultFields(c) {` (was line 4076)

```text
The integrate A/B of a region: its facts in KERNEL_RESULT and the accuracy gate, both in the inputs, so
the Finalize-gate's replay of a pending A/B and a corrective re-author keep them. {} for any other kernel.
```

## N149

near: `const KF_SINGLE_SPEEDUP_PRIOR = parseFloat(A.kf_single_speedup_prior) || 1.2;` (was line 4091)

```text
One unit for every candidate, the expected weighted e2e %: a region's own estimate; a single kernel's from the
analysis' hotspots, else the Amdahl ceiling of its GPU-time share at KF_SINGLE_SPEEDUP_PRIOR.
```

## N150

near: `const HEAD_MULTI_MIN_PCT = (() => { const v = parseFloat(A.head_multi_min_pct); return Number.isFini` (was line 4119)

```text
Inside a slot, every option (the head's own single-kernel route and each region on its kernels) estimated at
or above HEAD_MULTI_MIN_PCT runs; when none reaches it, only the best-estimated option runs. An option left out
stays queued (a region goes on to the Milestone loop). Estimates are target-metric % (fusion-analysis Step 6).
```

## N151

near: `const kfExclusiveWithHead = (k, h) => {` (was line 4133)

```text
A region on a head's own kernel is built ON TOP of the head's single-kernel winner (fusion-analysis rule 3):
it runs after the head's A/B, against the overlay that banked the winner, unless the analysis marks it
exclusive with the head (exclusive_with names the head) or the head's route is not run.
```

## N152

near: `function kfOnWinnerTask(h, w) {` (was line 4224)

```text
A region built on top of its head's banked single-kernel winner: the lane carries the winner's implementation of
the shared member inside the fused kernel and adds only the fusion-only gain; its A/B reference is the overlay
that banked the winner.
```

## N153

near: `async function kfOverlayGate(integ, inputs, phaseName) {` (was line 4249)

```text
A region's accepted overlay is checked on disk before any caller banks it (scripts/fusion_overlay_check.py):
it compiles, every fused kernel it names exists, every file of the overlay it was built on is kept (existing
optimizations preserved), and it is the overlay the A/B measured. A failed or unrun check makes the accept a
completed rejection. Every other A/B passes through unchanged.
```

## N154

near: `...(AGENTX_ENV ? { BENCH_ENV_CONTENT: AGENTX_ENV } : {}),` (was line 4304)

```text
Only on a declared trace replay: the Director writes it to $EVAL_DIR/bench_env.sh before
the baseline bench, so the baseline uses the real client and metric axis.
```

## N155

near: `'  --identity-out ${shq(KB_IDENTITY_FILE)} \\\n' +` (was line 4475)

```text
The read also leaves this run's KB address on disk, so run_e2e.py can salvage results
onto the right pages if this process dies before Module B. --store/--identity-plane are
only recorded (so a `both` run's salvage keeps its local mirror).
```

## N156

near: `KB_READ_PLANE = String(resolved.read_plane || resolved.plane || '');` (was line 4483)

```text
Log the ladder VERBATIM: it is the only record of which address was asked, so identity drift
isn't mistaken for an empty store. `read_plane` is the plane that ANSWERED (`plane` if absent).
```

## N157

near: `const curation = (resolved.curation && typeof resolved.curation === 'object') ? resolved.curation : ` (was line 4494)

```text
The counts BEHIND a zero: nobody wrote this page, everything was retracted, everything was
under the floor — all `candidates=0` above. Logged separately so that line stays greppable.
```

## N158

near: `const benchOrder = exactTier ? cands : [...cands].sort(` (was line 4535)

```text
WHICH offers: on a coarse rung the stored throughput was measured elsewhere, so re-order by
speedup (the rung's own metric). The top-N itself was still fetched by throughput.
```

## N159

near: `const aboveBenchFloor = (c) =>` (was line 4539)

```text
The bench floor: a record under it stays an offered reference and loses only the launch.
A record with no stored speedup stays benchable.
```

## N160

near: `if (mf.merged === renderFlagItems(parseFlagString(curFlags)) &&` (was line 4594)

```text
Nothing to test: the baseline already IS the recorded configuration (a bench would file a
~0% self-comparison as a loss). Left un-attested.
```

## N161

near: `flags: mf.merged, env: me.merged,` (was line 4612)

```text
ALREADY MERGED with this run's baseline. Use verbatim; do not re-combine with
CURRENT_FLAGS/CURRENT_ENV, or the collisions the merge just resolved come back.
```

## N162

near: `let repair = null;` (was line 4656)

```text
ONE repair attempt, only when the server produced no number: the tuner classifies the
launch failure (a stale record vs a conflict with this baseline), adapts the minimum, and
benches once more through the same accept gate.
```

## N163

near: `const notes = String(trial.notes || trial.note || (sweep && sweep.summary) || '');` (was line 4734)

```text
FOUR outcomes (see KB_ATTEST_OUTCOME), counted apart by kb/attest.py; only a loss and a
no-effect count against the record, as evidence toward a threshold. The role file spells
the per-trial text `note`.
```

## N164

near: `const bundleFiles = Array.isArray(c.bundle && c.bundle.files) ? c.bundle.files : [];` (was line 4769)

```text
The record's prebuilt overlay (`overlay.tar.gz` from e2e_store._pack_overlay), found via
the bundle manifest (no filesystem here); without it the entry stays a reference.
```

## N165

near: `const hasRouting = !!(String(k.apply_env || '').trim() || String(k.apply_flags || '').trim());` (was line 4793)

```text
An env/flag win is replayable only if the record names the env or flag that routed the op;
otherwise the A/B would compare two identical configurations.
```

## N166

near: `const viaOverlay = !E2E_REPLAYABLE_KINDS.has(kind) && !!k.overlay_tar;` (was line 4796)

```text
A kind this lane cannot rebuild from a record (e.g. `authored`, whose workspace is gone) can
still be replayed from the record's built overlay; its manifest names the rebind seams, so
the A/B shows whether they bind here.
```

## N167

near: `if (KB_RECALL.e2e) {` (was line 4961)

```text
The measured_on_this_box.md rows in machine form, for the Report role. Set outside the
`if (allVerdicts.length)` guard: "offered but not benched" is itself reportable.
```

## N168

near: `stored_baseline_tok_s: v.baseline_throughput_tok_s != null ? v.baseline_throughput_tok_s : null,` (was line 4968)

```text
Without the stored baseline a lower `delta_pct` reads as decay when the two baselines
were never comparable; without the half-flag it reads as a failed kernel.
```

## N169

near: `...(verdicts.some(v => v.baseline_throughput_tok_s != null && BASELINE_TPUT &&` (was line 5006)

```text
`exact` covers the identity only (no flags, env or kv-cache dtype), so a record measured
against another baseline can reproduce smaller here for that reason alone.
```

## N170

near: `curOverlay = ST.overlay || kbSeedOverlay || curOverlay || '';` (was line 5154)

```text
A resumed overlay wins; otherwise a freshly replayed KB overlay stacks on the Hyperloom underlay.
Fold before Profile and ConfigSweep so every downstream measurement sees the active source stack.
```

## N171

near: `const unusable = (k) => !k || !k.prepared_ut || !k.prepared_ut.result;` (was line 5218)

```text
Dispatch replays prepared_ut.result (it cannot read disk), so a candidate without it re-runs
preparation, which re-packs the saved evidence rather than redoing GPU work.
```

## N172

near: `strategy = await prepareAgentXKernels('resume', ST.throughput || BASELINE_TPUT);` (was line 5225)

```text
Finish the skill through GPU UT validation. Existing selection-only queues
are evidence to reuse, not completed tasks ready for optimization.
```

## N173

near: `let dispatched = 0;                        // counts ONLY kernel-optimization tasks (the budget)` (was line 5317)

```text
Shared state for the head + kernel tracks (carried across phase invocations via args.state);
declared before the HeadKernel block that uses it (temporal dead zone).
```

## N174

near: `const pendingIntegrations = (ST.pending_integrations || []).slice();` (was line 5325)

```text
Verified-isolated wins whose e2e A/B did not complete. Not rejections: Finalize finishes them
(Fix C) and the return surfaces them as pending_integrations.
```

## N175

near: `function gemmSynthFor(h) { return (h && h.op_kind === 'moe') ? 'false' : GEMM_SYNTH; }` (was line 5332)

```text
A fused op (op_kind='moe', set by the op-identity guard OR the Architect) is extracted AS the fused op,
never decomposed into a standalone dense GEMM — so dense-GEMM synth is off for it.
```

## N176

near: `...(TUNING_KB_ENABLED && KB_DIMS && KB_DIMS.gfx ? {` (was line 5362)

```text
The read side of the tuned-table write below (kernel store, keyed per op/backend/gfx); the
role queries per op itself. Read and write must name the same PLANE; a read takes exactly
one (kbResolveScript), so `both` reads `remote` with the local mirror as fallback.
```

## N177

near: `const tuned = tuning && tuning.gate === 'accepted';` (was line 5378)

```text
An accept must clear every bar the skillset sets: proven engagement (an artifact never proven
live proves nothing) and a completed both-leg A/B (a post-only number is not a measurement).
```

## N178

near: `const tuningAttestable = KB_DIMS && KB_DIMS.gfx ? tunedOps.filter((o) =>` (was line 5390)

```text
Attest recalled tuned ops (the write below files only wins). Outside `tuneOk`: a per-op verdict
stands even when the phase banks nothing. Before the write, which carries the ledger across its
rewrite (experience_store.py `_carry_remote`). Only recalled ops that reached the GPU (artifact,
engagement or a measurement) count: `recalls` counts attempts on hardware (kb/attest.py).
```

## N179

near: `const askedRemote = E2E_KB_PLANE !== 'local';` (was line 5406)

```text
One plane per verdict (`both` would count one attempt twice): the plane that answered, as the
op reports it (the role retries a remote miss locally), else the requested one.
```

## N180

near: `'--note ${shq('e2e tuning recall: engaged=${o.engaged === true}; banked=${!!tuneOk}' +` (was line 5424)

```text
`claimed_gate`: the skillset's own claim (an unproven accept is downgraded below this);
`banked` is recorded beside the outcome, not as a gate on it.
```

## N181

near: `if (tuning.apply_overlay) curOverlay = tuning.apply_overlay;` (was line 5457)

```text
Carry the routing/enabling overlay forward as an accepted head patch does; otherwise the code
half of a tuning win is dropped and its tuned data binds to nothing.
```

## N182

near: `for (const o of tunedOps) {` (was line 5478)

```text
Bank each tuned op as an accepted kernel, deterministically here rather than via Finalize's
accepted_kernels, so the KB record carries the lever itself and not just the launch script.
```

## N183

near: `e2e_delta_pct: tunedOps.length === 1 ? (tuning.tuning_delta_pct || 0) : 0,` (was line 5487)

```text
One A/B covers all ops: the delta is per-op only when there is one op; otherwise 0 (the
phase figure is tuning_skillset.tuning_delta_pct) so consumers that sum do not double-count.
```

## N184

near: `let lanesSpec = [];` (was line 5745)

```text
Lane roster: always tune the live kernel, author EVERY backend the bake-off proposes, then add
distinct authoring directions (generic steers, no magic numbers).
```

## N185

near: `if (l.noStateStreak >= 2) { l.dead = true; log('  [deep] DEAD ${l.uid} \u2014 infeasible (no result ` (was line 5841)

```text
2 consecutive bursts with no persisted result while peers produced => infeasible
backend×op (no primitive for it); dead lanes are never reseeded or revived.
```

## N186

near: `const cands = opts.final` (was line 5875)

```text
At FINALIZE, sweep ALL patched lanes (incl. isolated ~1.0) onto the cumulative overlay: the e2e
gate is the arbiter, so an oracle-invisible e2e win still banks. Per-wave gates take the top 2.
```

## N187

near: `const dreason = gateRejectReason(integ, c.head.pct_gpu_time, c.best);` (was line 5916)

```text
Only actual correctness/integration failures enter the corrective helper.
An inconclusive speedup review stops without re-authoring the candidate.
```

## N188

near: `const alIso = KERNEL_EXTRACT_ON ? (al.final_weighted ?? al.final_speedup ?? 0)` (was line 6180)

```text
Rank on the WORKLOAD-WEIGHTED speedup (the kernel layer's primary metric, comparable with
bake.isolated_speedup), not the geomean, which low-weight prefill buckets dominate.
```

## N189

near: `if ((FAST_MODE && FAST_DEADLINE_HIT) || TIME_DEADLINE_HIT) {` (was line 6274)

```text
Budget guard: start no new head op after a dispatch deadline (FAST_DEADLINE_HIT in fast mode;
TIME_DEADLINE_HIT in all modes when time_budget_s is set).
```

## N190

near: `if (KF_ON && slot.kf) headCands.push(...(await kfSlotCands(slot, true)));` (was line 6286)

```text
A slot's fused candidates estimated above its head run first; the head's own route ending (a failed
extract, a no-win bake-off) ends only that route, never the slot.
```

## N191

near: `REQUIRE_DECODE_BUCKET: true,` (was line 6303)

```text
The unittest MUST span BOTH regimes (kernel_extractor.md "Shapes must span BOTH regimes"):
decode M (running batch ≈ conc) and M=1 are passed explicitly so they are never dropped.
```

## N192

near: `if (isDominant || harness) {` (was line 6335)

```text
A DOMINANT head or a HARNESS fault is flagged, never silently skipped; with an author_plan it
still falls through to the author route (judged by the immutable unittest).
```

## N193

near: `if (ABL('B4')) {` (was line 6397)

```text
GATE 2 -- implementation: the cap is checked before every language AND handed to the
nested workflow, the only boundary that can contain work already in flight.
```

## N194

near: `const AUTHOR_TRIES = parseInt(A.head_author_tries != null ? A.head_author_tries : (FAST_MODE ? 1 : 2` (was line 6419)

```text
Retry a TRANSIENT failure (threw, or no final_geomean) so a language is not silently dropped;
never retry a completed no-speedup (final_geomean <= 1.0), which is a real result.
```

## N195

near: `const mkIntegrateInputs = (cand, ci, sharedRefMed) => ({` (was line 6489)

```text
(h3) e2e gate on EVERY candidate (isolated speedup is a weak predictor of e2e). All A/B against
the same config, so the reference leg is measured once and reused (REUSE_REF/SHARED_REF_MED);
CAND_TAG keeps each candidate's bench/overlay apart. The best MEASURED e2e that clears the gate
wins; if none clears, the top candidate goes to corrective/pending/reject. Inputs are built per
candidate so Fix C can re-issue the same A/B at Finalize.
```

## N196

near: `const reason = integ ? (integ.reason || integ.gate || '') : '';` (was line 6554)

```text
A FIXABLE warmup crash (zero A/B samples: graph-capture-unsafe, host sync, NO_BINARY_FOR_GPU)
tries the corrective re-author first; PENDING only if not fixable or the fix did not land.
```

## N197

near: `const reason = gateRejectReason(integ, (KF_ON && kfHeadPct(cand)) || h.pct_gpu_time, cand.isolated);` (was line 6581)

```text
Route actual parity/accuracy failures to correctness fixes and JIT/capture failures
to integration fixes; an inconclusive speedup review is not a kernel defect.
```

## N198

near: `if (KF_ON) {` (was line 6604)

```text
Regions on this head's kernel, built ON TOP of the banked single-kernel winner (fusion-analysis rule 3):
each is A/B'd against the overlay that already holds the winner, so a pass is the fusion-only gain.
```

## N199

near: `const planCands = KERNEL_EXTRACT_ON ? planCandsRaw : planCandsRaw.filter(c => c.pct_gpu_time == null` (was line 6709)

```text
AgentX keeps the skill-selected inventory; only execution budgets apply here.
Fixed-load pct_gpu_time gate (overrides the floor): only kernels at or above MILESTONE_MIN_PCT;
a missing pct is kept.
```

## N200

near: `if (KERNEL_EXTRACT_ON) kernelQueue = planCands.filter((c) => !batch.includes(c));` (was line 6728)

```text
AgentX selection inventories more work than this execution budget can run.
Preserve undispatched eligible candidates in carried state for resume.
```

## N201

near: `const reason = gateRejectReason(integ, c.pct_gpu_time, kl.isolated_speedup);` (was line 6823)

```text
As in the head track: a fixable reject or warmup crash earns a corrective re-author (not
charged to HEAD_BUDGET); a non-fixable incomplete A/B stays PENDING.
```

## N202

near: `try {` (was line 6903)

```text
Reclaim leftover process-local capture dirs before Finalize uses more disk; runs even past
TIME_FINAL_DEADLINE_HIT (cheap local FS work, not a bench).
```

## N203

near: `const RUN_REAPER = '${WORKFLOW_DIR}/scripts/run_reaper.py';` (was line 7054)

```text
The reserve boundary abandons a search agent's promise, not the agent, so detached search work may
still hold GPUs. Finalize and Validate each start with run_reaper.py (selects by this run's marker,
not by name), bounded on its own clock; a failed fence is non-fatal.
```

## N204

near: `ARCHITECT_REPORT: (report && report.report_path) || '${EVAL_DIR}/architect_report.md',` (was line 7172)

```text
Report wrote these before Validate ran: the Director rewrites their headline numbers (and
status/parity) to its own, so they never disagree. Defaults are the standard EVAL_DIR names.
```

## N205

near: `validatedOk = !!(validation && validation.director_verified_throughput_tok_s > 0 && validation.throu` (was line 7179)

```text
Trust the Director's number only when it is a real positive measurement; a Validate with no
usable number never erases the accepted A/B win carried in finalTput.
```

## N206

near: `headQueue, kernelQueue, accepted_heads: acceptedHeads, flagged_heads: flaggedHeads, accepted_kernels` (was line 7250)

```text
AgentX candidates carry prepared_ut.result (dispatch cannot re-read it from disk), so an
undispatched task survives a resume (references/workflow-handoff.md).
```

## N207

near: `const kbWarmStart = (E2E_WARM_START_ON && KB_DIMS) ? {` (was line 7261)

```text
What this run got from the KB, and separately what it added (a warm start's headline speedup is
partly inherited). BASELINE_TPUT stays the true cold baseline throughout.
```

## N208

near: `function tuningReturn() {` (was line 7273)

```text
Attribution for the standalone tuning phase (its own pre/post legs): delta% and its SHARE of the
run's total gain (null, not 0, when there is no net gain to apportion).
```

## N209

near: `final_throughput_tok_s: validatedOk ? validation.director_verified_throughput_tok_s : (finalFromAb ?` (was line 7346)

```text
The Director's number only when validatedOk; else the carried accepted A/B win, never 0 (except
finalFromAb's empty pair, which run_e2e.py fills from disk).
```

## N210

near: `'--require-win --direction ${shq(kbDirection)} ' +` (was line 7436)

```text
--require-win repeats the `if` above inside the writer: run_e2e.py's salvage path is a second
writer, and both must refuse the same results via one gate (e2e_store.win_gate).
```

## N211

near: `const tlJson = JSON.stringify({ ...LLM_TL, instance: EVAL_DIR,` (was line 7477)

```text
`instance` (the eval dir) lets the parser dedupe a nested timeline reached twice without merging two lanes;
`route_attempts`: the routing seam's per-attempt record ([] when routing is off).
```
