---
key: fp8 a8w8 blockscale E8M0 GROUP32 (32x32) dense GEMM · gfx950 · sglang + aiter · prefill+decode
type: lever
confidence: ★★
effect: live dense fp8 GEMM is the E8M0 **group32** TRITON kernel (not 128-block, not CK). CK is STRUCTURALLY unavailable for group32 (aiter: "Group32 currently supports libtype=triton"), so the mandated CK Triton->CK switch does NOT apply. Isolated backend swap (plain-CK vs Triton at 128-block) = 1.0098x served-wtd = NOISE (Amdahl ~0.08% at an 8.26% head). Only env lever is the group32 Triton tile/split-K table via AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_GROUP32; only uncovered live family is q_a_proj N=1280/K=5120 at decode M-buckets.
last_seen: 2026-11-27
keywords: [e8m0, ue8m0, group32, 32x32 block, gemm_a8w8_blockscale_group32, AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_GROUP32, deepseek-v4.1-flash, dsv41, triton-only, no-ck]
kernels: [gemm_a8w8_blockscale_group32, _gemm_a8w8_blockscale_kernel]
platforms: [gfx950, MI355X, sglang, aiter, ROCm10.0]
kernel_class: dense_gemm
regime: fp8_e8m0_group32_blockscale_prefill+decode
---
# gfx950 sglang fp8 a8w8 blockscale E8M0 GROUP32 — CK is N/A, the live kernel is Triton-only

Context: DeepSeek-V4.1-Flash (model_dtype `fp8_blockscale_ue8m0_fp4_experts`, weight_block_size [32,32],
scale_fmt `ue8m0`), sglang+aiter, gfx950 MI355X, TP=2, AgentX trace replay, graded on P90 decode ITL.

- **The live dense fp8 GEMM is the E8M0 group32 path, a TRITON kernel.** `aiter/ops/gemm_op_a8w8.py`
  `gemm_a8w8_blockscale()` dispatches native E8M0 (typed/uint8 byte scales) to the group32 table
  `AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_GROUP32` and comments: *"Group32 currently supports libtype=triton,
  also its default on a config miss. Triton tile and split-K parameters come from its own tuning tables."*
  There is NO CK group32 kernel. The CK tuner `csrc/ck_gemm_a8w8_blockscale/gemm_a8w8_blockscale_tune.py`
  has no group32 support. 128-block FP32-scale `gemm_a8w8_blockscale` (CK) is a DIFFERENT kernel.
- **Consequence for the role's CK mandate:** the `fp8_gemm_tuning_sglang_aiter.md` CK Triton->CK switch
  + CK tuner + `AITER_CONFIG_GEMM_A8W8_BLOCKSCALE` is for the 128-block CK kernel and does NOT bind this
  op. The "forbidden Triton-config-JSON overlay" rule is premised on a faster CK seam existing; for
  group32 there is none, so Triton IS the only seam. Do not report `no_win reason=non-CK-forbidden` here —
  CK is structurally impossible, not a defection.
- **Backend swap is noise.** Isolated bake-off (immutable 128-block UT, served shapes) plain-CK vs Triton:
  per-shape 1.008x/1.04x/1.00x (prefill M16384) and 1.24x (decode M32, tiny absolute 0.025 vs 0.031 ms);
  served-weighted 1.0098x. Amdahl ceiling at the 8.26% head ~ +0.08% e2e => below the noise band. bpreshuffle
  needs a real weight-preshuffle + transposed scale (a plain call fails correctness — expected).
- **Only env lever = group32 tile/split-K table.** Baseline `server.log` shows the live q_a_proj
  (N=1280, K=5120) logs `not found tuned config in a8w8_blockscale_group32_tuned_gemm.csv, will use default`
  for every decode M-bucket (M=5..320); the shipped `dsv41_a8w8_blockscale_group32_tuned_gemm.csv` (1224
  rows) covers many families but ZERO rows at N=1280/K=5120. Deploy via
  `AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_GROUP32=<csv>`. It is a Triton tile/split-K table (the role
  de-prioritizes this lever); low ceiling, but decode-axis-aligned (runs every decode step) for the
  P90-ITL metric. No fp8_utils overlay/swap needed — aiter group32 is already the live dispatch.
- **Extraction mismatch to flag:** the extracted editable leaf is the 128-block Triton
  `_gemm_a8w8_blockscale_kernel` (`aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale`), NOT the live
  `gemm_a8w8_blockscale_group32.py` kernel. An authored rewrite of the UT leaf binds the 128-block path,
  so its e2e transfer to the live group32 GEMM is NOT guaranteed — the Integrator's A/B is the judge.
- caution: always read the live dispatch + `server.log` `use default` lines first; E8M0 group32 vs
  128-block CK vs bpreshuffle is coupled to model dtype (ue8m0 vs fp32 scales), aiter version and the
  byte-scale layout. Verify the group32 env var name per the running aiter (`aiter/jit/core.py`).
