// A prepared UT's candidate_bind must name code the live server imports (checkLiveBind).
// Muse-Spark c4: kf_router_dispatch_prep bound a module only kernel_src/ held and kf_attn_stage_fold bound
// a dispatch module in baseline_overlay/; both passed every UT gate and the integrator rejected both as
// no_rebind_seam. Run: node test_live_bind.mjs
import assert from 'node:assert/strict';
import * as fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { checkLiveBind, checkPreparedUT } from './kernel_extraction_delivery.mjs';

const root = await fs.mkdtemp(path.join(os.tmpdir(), 'live_bind_'));
async function task(name, meta, files = {}) {
  const dir = path.join(root, name);
  await fs.mkdir(dir, { recursive: true });
  if (meta) await fs.writeFile(path.join(dir, 'meta.json'), JSON.stringify(meta));
  for (const [rel, text] of Object.entries(files)) {
    await fs.mkdir(path.dirname(path.join(dir, rel)), { recursive: true });
    await fs.writeFile(path.join(dir, rel), text);
  }
  return { task_dir: dir };
}

try {
  // A module of the serving environment (stdlib stands in for sglang/aiter): accepted.
  let r = await checkLiveBind(await task('live_module', { candidate_bind: { kind: 'module', module: 'json.decoder', file: 'kernel_src/decoder.py' } }));
  assert.equal(r.ok, true, JSON.stringify(r));

  // A live class method, the usual region seam: accepted.
  r = await checkLiveBind(await task('live_method', { candidate_bind: { kind: 'rebind', target: 'json.decoder:JSONDecoder.decode', impl_module: 'seam', impl_attr: 'decode', file: 'kernel_src/seam.py' } }));
  assert.equal(r.ok, true, JSON.stringify(r));

  // A fresh module only kernel_src/ holds (the router case): refused.
  r = await checkLiveBind(await task('kernel_src_module',
    { candidate_bind: { kind: 'module', module: 'router_dispatch_prep_seam', file: 'kernel_src/router_dispatch_prep_seam.py' } },
    { 'kernel_src/router_dispatch_prep_seam.py': 'def region_forward(): pass\n' }));
  assert.equal(r.ok, false);
  assert.match(r.why, /does not import/);

  // A dispatch module the UT routes through (the attention case), even when the task dir is on PYTHONPATH: refused.
  const t = await task('dispatch_module',
    { candidate_bind: { kind: 'rebind', target: 'kf_region_dispatch:region_forward', impl_module: 'seam', impl_attr: 'forward', file: 'kernel_src/seam.py' } },
    { 'baseline_overlay/kf_region_dispatch.py': 'region_forward = None\n', 'kf_region_dispatch.py': 'region_forward = None\n' });
  const saved = process.env.PYTHONPATH;
  process.env.PYTHONPATH = [t.task_dir, path.join(t.task_dir, 'baseline_overlay'), saved].filter(Boolean).join(path.delimiter);
  try { r = await checkLiveBind(t); } finally { if (saved === undefined) delete process.env.PYTHONPATH; else process.env.PYTHONPATH = saved; }
  assert.equal(r.ok, false, JSON.stringify(r));

  // The live bind recorded beside a different candidate_bind: refused (the integrator replays candidate_bind).
  r = await checkLiveBind(await task('live_aside', {
    candidate_bind: { kind: 'rebind', target: 'json:loads', impl_module: 'seam', impl_attr: 'f', file: 'kernel_src/seam.py' },
    candidate_bind_live: { kind: 'rebind', target: 'json.decoder:JSONDecoder.decode' } }));
  assert.equal(r.ok, false);
  assert.match(r.why, /candidate_bind_live/);

  // No candidate_bind / no meta: left to the gates that need one.
  assert.equal((await checkLiveBind(await task('no_bind', { target_callable: 'pkg:op' }))).ok, true);
  assert.equal((await checkLiveBind(await task('no_meta', null))).ok, true);

  // checkPreparedUT reports it as its own check.
  const bad = await task('prepared', { candidate_bind: { kind: 'module', module: 'only_here', file: 'kernel_src/only_here.py' } },
    { 'kernel_src/only_here.py': '' });
  const report = await checkPreparedUT({ device_kernel: 'k', selected_device_kernels: ['k'] }, { ...bad, smoke: 'pass' }, 'extract_op');
  assert.equal(report.ok, false);
  assert.equal(report.checks.live_bind.ok, false);
  console.log('PASS test_live_bind');
} finally {
  await fs.rm(root, { recursive: true, force: true });
}
