// Runs e2e_workflow/kf_mono_lane.js on GEAK's runtime with a backend that EXECUTES the lane's fixed commands.
//   node kf_mono_lane_run.mjs '<args JSON>'   (KF_LANE_ANSWERS='{"<label>": <object>}': scripted brief answers)
// A "Run EXACTLY this command" prompt runs its ```bash block and answers with the command's last stdout line;
// any other prompt (the freezer / verifier briefs) answers from KF_LANE_ANSWERS by label, else null.
// Prints one JSON line: {ok, error, result, calls: [{label, cmd, rc}]}.
import { readFile } from 'node:fs/promises';
import { spawnSync } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRuntime } from '../../interface/runtime/engine/run_workflow.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SCRIPT = path.resolve(HERE, '..', 'kf_mono_lane.js');
const args = JSON.parse(process.argv[2] || '{}');
const answers = JSON.parse(process.env.KF_LANE_ANSWERS || '{}');
const calls = [];
const backend = {
  name: 'claude',
  async runAgent({ prompt, label }) {
    const m = /Run EXACTLY this command and nothing else:\n```bash\n([\s\S]*?)\n```/.exec(prompt);
    if (!m) {
      calls.push({ label, cmd: '', rc: null });
      return { text: JSON.stringify(answers[label] ?? null) };
    }
    const p = spawnSync('bash', ['-c', m[1]], { encoding: 'utf8', timeout: 600000, maxBuffer: 64 * 1024 * 1024 });
    calls.push({ label, cmd: m[1], rc: p.status, stderr: String(p.stderr || '').slice(-2000) });
    const out = String(p.stdout || '').trim().split('\n').pop() || 'null';
    return { text: out };
  },
};
const rt = createRuntime({ backend, concurrency: 4, schemaRetries: 0, log: () => {} });
const body = (await readFile(SCRIPT, 'utf8')).replace(/^﻿/, '')
  .replace(/^[ \t]*export\s+(?=(const|let|var|function|class|async|default)\b)/gm, '');
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
const nested = async () => { throw new Error('kf_mono_lane.js is nested: it must not call workflow()'); };
let result = null, error = '';
try {
  result = await new AsyncFunction('agent', 'parallel', 'pipeline', 'phase', 'log', 'workflow', 'args', 'budget', body)(
    rt.agent, rt.parallel, rt.pipeline, rt.phase, rt.log, nested, args, rt.budget);
} catch (e) {
  error = String((e && e.stack) || e);
}
process.stdout.write(JSON.stringify({ ok: !error, error, result, calls }) + '\n', () => process.exit(0));
