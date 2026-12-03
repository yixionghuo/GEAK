export const meta = {
  name: 'kf-mono-lane',
  description: 'KernelFusion L4 (whole-layer MonoKernel) hand-off, nested ONE level under e2e_workflow.js (kf_mono_mode=true). ' +
    'step=prep: pick the L4 layer worth a MonoKernel at low concurrency and pack it (scripts/kf_mono.py handoff), then ' +
    'freeze + independently verify the layer task from that pack (kernel-ut layer-ut.md). step=land: analyze the ' +
    'MonoKernel hand-back (kf_mono.py analyze) and build the candidate overlay (kf_mono.py apply). The MonoKernel itself ' +
    'is built by kernel_workflow/layer/layer_author.js, which e2e_workflow.js nests between the two steps; the e2e A/B ' +
    'and banking stay in e2e_workflow.js.',
  whenToUse: 'Internal: called by e2e_workflow.js with args.step=prep|land. Never calls workflow() (it is already nested).',
  phases: [
    { title: 'Handoff', detail: 'kf_mono.py handoff: L4 candidates x concurrency x expected gain -> KF L4 info pack (+ freeze_plan from-kf dry check)' },
    { title: 'Freeze', detail: 'freezer agent: freeze_plan.py from-kf + freeze_layer.py run on the TP group' },
    { title: 'Verify', detail: 'an independent verifier: verify_freeze.py --static-only, then the GPU run' },
    { title: 'Analyze', detail: 'kf_mono.py analyze: file set, gate result, adapter bind, framework / TP / workload coverage, notes' },
    { title: 'Apply', detail: 'kf_mono.py apply: the current overlay + geak_mono/<kind>/ + one rebind of the layer class' },
  ],
};

const A = args || {};
const STEP = String(A.step || '');
if (!['prep', 'land'].includes(STEP)) throw new Error(`args.step must be prep or land, got '${A.step}'`);
const WF = String(A.workflow_dir || '').replace(/\/+$/, '');
const KWF = String(A.kernel_workflow_dir || '').replace(/\/+$/, '');
const OUT = String(A.out || '').replace(/\/+$/, '');
if (!WF || !OUT) throw new Error('args.workflow_dir and args.out are required');
const shq = (s) => `'${String(s).replace(/'/g, `'\\''`)}'`;
const PY = `python3 ${shq(`${WF}/scripts/kf_mono.py`)}`;
const MD = `${WF}/roles/_fragments/kf_mono.md`;
const arrStr = { type: 'array', items: { type: 'string' } };
const obj = (properties, required = []) => ({ type: 'object', properties, required });
const TRIES = Math.max(1, parseInt(A.agent_retries, 10) || 2);

async function tryAgent(prompt, opts, tries = TRIES) {
  let last = '';
  for (let i = 0; i < tries; i++) {
    try {
      const r = await agent(prompt, opts);
      if (r) return r;
      last = 'empty result';
    } catch (e) {
      last = String((e && e.message) || e);
    }
    log(`[kf-mono] ${opts.label}: attempt ${i + 1}/${tries} failed: ${last.slice(0, 300)}`);
  }
  return null;
}
// One fixed command whose stdout is one JSON object: the agent only runs it.
const runCmd = (cmd, label, schema) => tryAgent('Run EXACTLY this command and nothing else:\n```bash\n' + cmd +
  '\n```\nIt prints one JSON object (and exits 1 when its check fails). Return that object EXACTLY as printed. ' +
  'Do NOT modify any file and do NOT run anything else.', { phase: label.split(' ')[0], label, schema }, 1);
const brief = (who, what, inputs, schema, label, ph) => tryAgent(
  `You are the KF L4 MonoKernel ${who}. Read the "${who}" section of ${MD} and follow it. ${what}\n\nINPUTS:\n` +
  Object.entries(inputs).map(([k, v]) => `${k}=${v}`).join('\n'), { phase: ph, label, schema });

const HANDOFF_SCHEMA = obj({ ok: { type: 'boolean' }, status: { type: 'string' }, reason: { type: 'string' },
  pick: { type: ['string', 'null'] }, pack_dir: { type: 'string' }, layer_kind: { type: 'string' },
  layer_class: { type: 'string' }, tp: { type: 'number' }, decode_share: { type: 'number' },
  est_gain_pct: { type: 'number' }, est_gain_pct_decode_only: { type: 'number' }, problems: arrStr }, ['ok', 'status']);
const FREEZE_SCHEMA = obj({ ok: { type: 'boolean' }, task_dir: { type: 'string' }, status: { type: 'string' },
  required_gpu_count: { type: 'number' }, excluded_step_types: arrStr, reason: { type: 'string' } }, ['ok']);
const VERIFY_SCHEMA = obj({ ok: { type: 'boolean' }, report: { type: 'string' }, reason: { type: 'string' } }, ['ok']);
const ANALYSIS_SCHEMA = obj({ ok: { type: 'boolean' }, apply: { type: 'boolean' }, verdict: { type: 'string' },
  problems: arrStr, warnings: arrStr, speedup_vs_native: { type: ['number', 'null'] },
  covered_weight_share: { type: ['number', 'null'] }, est_e2e_gain_pct: { type: ['number', 'null'] },
  bind: { type: 'object' }, tp: { type: 'number' } }, ['ok', 'verdict']);
const APPLY_SCHEMA = obj({ ok: { type: 'boolean' }, overlay: { type: 'string' }, rebind: { type: 'object' },
  engagement: { type: 'string' }, problems: arrStr, import_check: { type: ['object', 'null'] } }, ['ok']);

if (STEP === 'prep') {
  phase('Handoff');
  const opt = (flag, v) => (v != null && v !== '' ? ` ${flag} ${shq(v)}` : '');
  const d = await runCmd(`${PY} handoff --candidates ${shq(JSON.stringify(A.candidates || []))} --conc ${parseInt(A.conc, 10)}` +
    ` --max-conc ${parseInt(A.max_conc, 10) || 16} --min-gain ${Number(A.min_gain_pct) || 5} --tp ${parseInt(A.tp, 10) || 1}` +
    ` --gpus ${parseInt(A.gpus, 10) || 1} --model ${shq(A.model_path || '')} --framework ${shq(A.framework || 'sglang')}` +
    opt('--framework-version', A.framework_version) + opt('--serve-flags', A.serve_flags) + opt('--env', A.env) +
    opt('--gfx', A.gfx) + opt('--isl', A.isl) + opt('--osl', A.osl) + opt('--workload-kind', A.workload_kind) +
    ` --out ${shq(`${OUT}/handoff`)} --downstream-check`, 'Handoff kf_mono:handoff', HANDOFF_SCHEMA);
  if (!d) return { status: 'error', reason: 'kf_mono.py handoff did not run' };
  if (!d.ok) return { status: d.status === 'skipped' ? 'skipped' : 'refused', reason: d.reason || 'not packed', handoff: d };
  const base = { handoff: d, pack_dir: d.pack_dir, layer_kind: d.layer_kind, tp: d.tp };
  if (!A.freeze) return { status: 'packed', ...base };
  const group = String(A.tp_group || '');
  const task = `${OUT}/layers/${String(d.layer_kind || 'layer').replace(/[^A-Za-z0-9_.-]+/g, '_')}_tp${d.tp}`;
  const io = { PACK: d.pack_dir, TASK_DIR: task, MONO_EVAL_DIR: OUT, MODEL_PATH: A.model_path, TP_GROUP: group,
    GPU_POOL: group.split(/[+,]/)[0], GPU_LOCK: `${KWF}/scripts/gpu_lock.sh`, MK_SCRIPTS: `${KWF}/layer/scripts`,
    MK_PRUNE_CACHE: A.prune_cache || `${OUT}/prune_cache`, WORKFLOW_DIR: WF };
  phase('Freeze');
  const fr = await brief('Freezer', 'Freeze the layer task from the pack (PHASE=freeze).', { PHASE: 'freeze', ...io },
    FREEZE_SCHEMA, 'Freeze kf_mono:freeze', 'Freeze');
  if (!fr || !fr.ok) return { status: 'freeze_failed', reason: (fr && fr.reason) || 'the freezer returned nothing', freeze: fr, ...base };
  phase('Verify');
  const vf = await brief('Verifier', 'Independently verify the frozen task (PHASE=verify).', { PHASE: 'verify', ...io },
    VERIFY_SCHEMA, 'Verify kf_mono:verify', 'Verify');
  if (!vf || !vf.ok) return { status: 'verify_failed', reason: (vf && vf.reason) || 'the verifier returned nothing', freeze: fr, verify: vf, ...base };
  return { status: 'frozen', task_dir: fr.task_dir || task, freeze: fr, verify: vf, ...base };
}

// step=land
phase('Analyze');
const hb = String(A.handback || '');
if (!hb) throw new Error('step=land needs args.handback (the MonoKernel hand-back dir)');
const an = await runCmd(`${PY} analyze --handback ${shq(hb)} --pack ${shq(A.pack_dir || '')} --out ${shq(`${OUT}/analysis`)}` +
  (A.task_dir ? ` --task ${shq(A.task_dir)} --mono-check` : '') +
  (A.framework_version ? ` --framework-version ${shq(A.framework_version)}` : ''), 'Analyze kf_mono:analyze', ANALYSIS_SCHEMA);
if (!an) return { status: 'error', reason: 'kf_mono.py analyze did not run' };
if (!an.apply) return { status: 'rejected', reason: (an.problems || []).join('; ') || an.verdict, analysis: an };
phase('Apply');
const ap = await runCmd(`${PY} apply --handback ${shq(hb)} --out ${shq(A.cand_overlay || `${OUT}/cand_overlay`)}` +
  ` --base-overlay ${shq(A.base_overlay || '')} --analysis ${shq(`${OUT}/analysis/analysis.json`)}` +
  ` --framework ${shq(A.framework || '')} --tp ${parseInt(A.tp, 10) || an.tp || 1}` +
  (A.import_check === false ? '' : ' --import-check'), 'Apply kf_mono:apply', APPLY_SCHEMA);
if (!ap || !ap.ok) return { status: 'apply_failed', reason: ap ? (ap.problems || []).join('; ') : 'kf_mono.py apply did not run',
  analysis: an, apply: ap };
return { status: 'applied', cand_overlay: ap.overlay, target: (ap.rebind || {}).target || '', analysis: an, apply: ap };
