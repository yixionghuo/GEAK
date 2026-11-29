# Rebase a prepared UT onto the banked stack (AgentX, kernel_extractor PHASE=prepare)

Explicit user scope (overrides the default selection): REBASE exactly ONE existing task, `REBASE.task`
(`PRIOR_TASK_DIR`), onto the current serving stack.

Why: the task's UT froze its baseline on the stock code before anything was banked. The banked win(s) in
`REBASE.banked_on_same_seam` already change the module its seam lives in, and `CURRENT_OVERLAY` (which carries
them) is what the server runs now. Timed against the stock code, the UT reports a speedup the server never sees,
and a lane optimizes the wrong baseline (an isolated 2.9x measured -8% e2e on top of a banked kernel on the same
seam).

Do:

1. Build a NEW task dir from `PRIOR_TASK_DIR` (never edit the old one).
2. Re-seed `baseline_overlay/` from `CURRENT_OVERLAY`. Resolve the seam again THROUGH that overlay: the banked
   implementation is the baseline leg. If the banked code replaced the seam callable, bind the narrowest live
   callable that still covers the target kernels, and say so in the delivery notes.
3. Start `kernel_src/` from the banked implementation of the seam, so a candidate improves on what runs now.
4. Re-record the baseline outputs, timing and self-noise with the overlay active: the speedup denominator is the
   current stack. Keep the cases and weights; keep or re-derive the controls; re-run the self-check (for a fusion
   region also the memory budget of the fusion UT contract, rule 10, when `MEM_BUDGET_SCRIPT` is given).
5. Write only under `EVIDENCE_DIR` and the new task dir; use only `GPU_ID` (or the whole `GPU_GROUP`).

Pack with `agentx_kernel_preparation.mjs --emit-prepared` and return ONLY `{delivery_path, prepared}` (prepared =
that command's stdout VERBATIM). Do not optimize or integrate. If the rebase is impossible, keep the task failed in
the delivery with its concrete blocker.
