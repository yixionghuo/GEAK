// CPU-only checks of the three UT/A-B gates added after the GLM-5.2 AgentX run (2026-11-29):
//  1. a region UT is held to the served process's memory headroom (fusion UT contract rule 10);
//  2. a prepared UT whose seam a banked win already changed is re-frozen on the current overlay before its lane;
//  3. a marginal sampled accuracy miss is decided again on the full gsm8k set.
// Run: node --test e2e_workflow/scripts/test_ut_gates.js
const assert = require('node:assert/strict');
const { test } = require('node:test');
const fs = require('node:fs');
const path = require('node:path');
const ROOT = path.join(__dirname, '..');
const src = fs.readFileSync(path.join(ROOT, 'e2e_workflow.js'), 'utf8');
const read = (rel) => fs.readFileSync(path.join(ROOT, rel), 'utf8');

const block = src.slice(src.indexOf('const REBASE_OVERLAPPING_UT ='),
  src.indexOf('// AgentX reuses its prepared UT. Otherwise run kernel_extractor'));

function harness({ banked = [], overlay = '/ov/rowsplit', reply = null, throws = false } = {}) {
  const calls = [], logs = [];
  const env = {
    A: {}, curOverlay: overlay, acceptedHeads: [], acceptedKernels: banked, EVAL_DIR: '/eval', MODEL_PATH: '/m',
    GPU_LIST: ['0'], WORKLOAD: {}, TASK: '', curFlags: '', curEnv: '', WORKFLOW_DIR: '/wf',
    profile: { kernel_extraction_delivery_json: '/eval/ut_delivery.json' },
    remainingMin: () => 600, AGENTX_PREPARATION_SCHEMA: {}, log: (m) => logs.push(m),
    roleAgent: (role, phase, intro, inputs) => ({ role, phase, intro, inputs }),
    safeAgent: async (req, opts) => { calls.push({ ...req, opts }); if (throws) throw new Error('agent died'); return reply; },
    readAgentXPreparation: (r) => r.prepared,
  };
  const names = Object.keys(env);
  // eslint-disable-next-line no-new-func
  const fn = new Function(...names, `${block}\nreturn { seamModuleOf, modulesOverlap, bankedOnSameSeam, rebasedPreparedUT };`);
  return { ...fn(...names.map((n) => env[n])), calls, logs };
}

const ROWSPLIT = { short_name: 'kf_idx_dcp_rowsplit',
  target_callable: 'sglang.srt.layers.attention.dsa.dsa_indexer:Indexer._get_topk_paged' };
const LOGITS = { short_name: 'kf_idx_logits_topk', target_callable: 'sglang.srt.layers.attention.dsa.dsa_indexer:Indexer._get_topk_paged',
  prepared_ut: { result: { task_dir: '/eval/tasks/kf_idx_logits_topk', target_callable: 'sglang.srt.layers.attention.dsa.dsa_indexer:Indexer._get_topk_paged' } } };
const SPARSE = { short_name: 'sparse_mla_fused', target_callable: 'sglang.kernels.ops.attention.dsa.triton_sparse_mla_decode:sparse_mla_decode',
  prepared_ut: { result: { task_dir: '/eval/tasks/sparse_mla_fused' } } };

test('seam modules overlap on the same module or one inside the other, never on siblings', () => {
  const h = harness();
  assert.equal(h.seamModuleOf('a.b.c:Cls.fn'), 'a.b.c');
  assert.ok(h.modulesOverlap('a.b.c', 'a.b.c'));
  assert.ok(h.modulesOverlap('a.b', 'a.b.c'));
  assert.ok(!h.modulesOverlap('a.b.c', 'a.b.cd'));
  assert.ok(!h.modulesOverlap('', 'a'));
});

test('the GLM case: logits_topk overlaps the banked rowsplit, sparse_mla does not', () => {
  const h = harness({ banked: [ROWSPLIT] });
  assert.deepEqual(h.bankedOnSameSeam(LOGITS).map((b) => b.short_name), ['kf_idx_dcp_rowsplit']);
  assert.deepEqual(h.bankedOnSameSeam(SPARSE), []);
  assert.deepEqual(h.bankedOnSameSeam(ROWSPLIT), [], 'a banked candidate never overlaps itself');
});

test('a candidate whose seam a banked win changed gets one rebase and its new UT', async () => {
  const fresh = { short_name: 'kf_idx_logits_topk', prepared_ut: { result: { task_dir: '/eval/tasks/kf_idx_logits_topk_rebased' } } };
  const h = harness({ banked: [ROWSPLIT], reply: { delivery_path: '/d.json', prepared: { head_candidates: [], kernel_candidates: [fresh] } } });
  const k = await h.rebasedPreparedUT(LOGITS, { GPU_ID: '2' }, { phase: 'HeadKernel' });
  assert.equal(k.prepared_ut.result.task_dir, '/eval/tasks/kf_idx_logits_topk_rebased');
  assert.equal(h.calls.length, 1);
  const call = h.calls[0];
  assert.equal(call.role, 'kernel_extractor');
  assert.equal(call.inputs.CURRENT_OVERLAY, '/ov/rowsplit');
  assert.equal(call.inputs.PRIOR_TASK_DIR, '/eval/tasks/kf_idx_logits_topk');
  assert.equal(call.inputs.GPU_ID, '2');
  assert.deepEqual(call.inputs.REBASE.banked_on_same_seam.map((b) => b.short_name), ['kf_idx_dcp_rowsplit']);
  assert.match(call.intro, /rebase_ut\.md/);
  assert.equal(call.opts.label, 'kernel_extractor:rebase kf_idx_logits_topk');
  await h.rebasedPreparedUT(LOGITS, { GPU_ID: '2' }, {});
  assert.equal(h.calls.length, 1, 'the same overlay is not rebased twice');
});

test('no overlap, no overlay, or the switch off: the prepared UT is used as is', async () => {
  assert.equal(await harness({ banked: [ROWSPLIT] }).rebasedPreparedUT(SPARSE, {}, {}), SPARSE);
  assert.equal(await harness({ banked: [ROWSPLIT], overlay: '' }).rebasedPreparedUT(LOGITS, {}, {}), LOGITS);
  assert.equal(await harness({ banked: [] }).rebasedPreparedUT(LOGITS, {}, {}), LOGITS);
});

test('a failed rebase skips the candidate instead of timing it on the stale UT', async () => {
  const h = harness({ banked: [ROWSPLIT], throws: true });
  assert.equal(await h.rebasedPreparedUT(LOGITS, {}, {}), null);
  assert.ok(h.logs.some((l) => /skipped/.test(l)));
});

test('extractWithBaseline routes every AgentX prepared UT through the rebase check', () => {
  const body = src.slice(src.indexOf('async function extractWithBaseline('), src.indexOf('const captureIntro ='));
  assert.match(body, /await rebasedPreparedUT\(head, inputs \|\| \{\}, opts \|\| \{\}\)/);
  assert.match(body, /re-freezing the UT on the current overlay failed/);
  assert.ok(fs.existsSync(path.join(ROOT, 'roles/_fragments/rebase_ut.md')));
});

test('a marginal accuracy miss carries the full-set escalation to the integrator, the review and Validate', () => {
  assert.match(src, /const ACCURACY_FULL_LIMIT = parseInt\(A\.accuracy_full_limit != null \? A\.accuracy_full_limit : 1319, 10\);/);
  assert.match(src, /ACCURACY_GATE, ACCURACY_LIMIT, ACCURACY_TOL, \.\.\.ACCURACY_ESCALATION,/);
  assert.match(src, /ACCURACY_GATE: KF_ACCURACY_GATE, ACCURACY_LIMIT, ACCURACY_TOL, \.\.\.ACCURACY_ESCALATION,/);
  assert.match(src, /reviewInputs\.ACCURACY_FULL_LIMIT \? ACCURACY_ESCALATION_MS : 0/);
  assert.match(read('roles/e2e_integrator.md'), /MARGINAL MISS -> FULL SET/);
  assert.match(read('roles/e2e_integrator.md'), /--limit \$ACCURACY_FULL_LIMIT/);
  assert.match(read('roles/director.md'), /--limit \$ACCURACY_FULL_LIMIT/);
});

test('a region UT and its lane are held to the memory budget', () => {
  assert.match(src, /MEM_BUDGET_SCRIPT: KF_MEM_BUDGET_SCRIPT/);
  assert.match(src, /meta\.acceptance\.max_extra_mem_mb/);
  const contract = read('roles/_fragments/fusion_ut_contract.md');
  assert.match(contract, /7\. Hold the candidate to the served process's MEMORY HEADROOM/);
  assert.match(contract, /harness_lib\.memory_gate\(per_case,\s+meta\)/);
  assert.match(contract, /mp_harness\.py --max-extra-mem-mb/);
});
