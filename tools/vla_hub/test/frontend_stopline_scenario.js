// Scenario for test_frontend_stopline.py (run through frontend_smoke.js with fixture key "scenario"): the Software stop state line.
module.exports = async (H) => {
  try { return await run(H); } catch (e) { process.stderr.write('SCENARIO ERROR: ' + (e && e.stack || e) + '\n'); throw e; }
};
async function run(H) {
  const { text, go, settle, dyn, window, posts, elements } = H;
  const VH = window.VH;
  const R = {};
  let tid = 100000; const live = new Map();
  global.setTimeout = (fn) => { live.set(++tid, fn); return tid; };
  global.clearTimeout = (i) => { live.delete(i); };
  H.timers.splice(0);
  let now = Date.now(); Date.now = () => now;
  VH.pollJobsSoon();
  const pollAgain = async () => { const fns = [...live.values()]; live.clear(); for (const fn of fns) await fn(); await settle(); };
  const jobs = (robot) => ({ jobs: [], rerun: { running: false }, robot });
  const J = (state, extra) => ({ job_state: state, stacks: {}, job: Object.assign({ state, target: 'mock' }, extra) });
  const SCRIPT = (id, real) => ({ job_state: 'idle', stacks: {}, script_run: { target: real ? 'real' : 'mock', moves: true, mode: 'test', model: 'm', real, run_id: id }, job: { state: 'idle' } });
  const IDLE = { job_state: 'idle', stacks: {}, job: { state: 'idle' } };
  const line = () => ({ text: text(elements['stop-state']), cls: elements['stop-state'].className, hidden: elements['stop-state'].hidden, strip: elements['stop-strip'].hidden, x: elements['stop-dismiss'].hidden });
  const click = async () => { elements['global-stop'].fire('click'); await settle(); };
  const poll = async (rb) => { dyn.jobs = jobs(rb); await pollAgain(); return line(); };
  const reset = async () => { elements['stop-dismiss'].fire('click'); await settle(); };
  await go('#/datasets');
  await poll(IDLE);

  // 1. a stale finished job with a different run id never gives "verified"
  dyn.stopHook = () => ({ body: { ok: true, job_signalled: true, stopped_run_id: 'RUN1', stopped_real: false, agent_targets: ['mock'] } });
  await poll(J('replaying', { run_id: 'RUN1' })); await click();
  R.stale = { manager: await poll(J('finished', { run_id: 'OLD', standstill_verified: true })) };
  R.stale.manager2 = await poll(J('finished', { run_id: 'OLD', standstill_verified: true }));
  await reset();
  dyn.stopHook = () => ({ body: { ok: true, job_signalled: true, script_run_id: 'S1', script_real: true, agent_targets: [] } });
  await poll(SCRIPT('S1', true)); await click();
  R.stale.script = await poll(J('finished', { run_id: 'OLD', standstill_verified: true }));
  await reset();

  // 2. / 3. / 4. the stopped job ends
  dyn.stopHook = () => ({ body: { ok: true, job_signalled: true, stopped_run_id: 'RUN1', stopped_real: false, agent_targets: ['mock'] } });
  const ending = async (fields) => { await poll(J('replaying', { run_id: 'RUN1' })); await click(); const first = await poll(J('replaying', { run_id: 'RUN1' })); const end = await poll(J('finished', Object.assign({ run_id: 'RUN1' }, fields))); return { first, end }; };
  R.ok = await ending({ standstill_verified: true });
  R.ok.later = await poll(J('finished', { run_id: 'RUN1', standstill_verified: true })); await reset();
  R.notVerified = await ending({ standstill_verified: false });
  now += 61000; R.notVerified.after61 = await poll(J('finished', { run_id: 'RUN1', standstill_verified: false })); await reset();
  R.cancel = await ending({ standstill_verified: true, cancel_confirmed: false });
  R.cancelNull = null; await reset();
  R.cancelTrue = await ending({ standstill_verified: true, cancel_confirmed: true }); await reset();

  // 5. a real script run
  dyn.stopHook = () => ({ body: { ok: true, job_signalled: true, script_run_id: 'S1', script_real: true, agent_targets: [] } });
  await poll(SCRIPT('S1', true)); await click();
  R.realScript = { still: await poll(SCRIPT('S1', true)), end: await poll(IDLE) };
  now += 61000; R.realScript.after61 = await poll(IDLE);
  elements['stop-dismiss'].fire('click'); await settle(); R.realScript.dismissed = line();
  // 6. a mock script run
  dyn.stopHook = () => ({ body: { ok: true, job_signalled: true, script_run_id: 'S2', script_real: false, agent_targets: [] } });
  await poll(SCRIPT('S2', false)); await click();
  R.mockScript = { end: await poll(IDLE) };
  now += 30000; R.mockScript.after30 = await poll(IDLE);
  now += 31000; R.mockScript.after61 = await poll(IDLE);

  // 7. signalled / agents
  dyn.stopHook = () => ({ body: { ok: true, job_signalled: false, agent_targets: [] } });
  await poll(IDLE); await click(); R.nothing = line(); await reset();
  dyn.stopHook = () => ({ body: { ok: true, job_signalled: false, agent_targets: ['mock'] } });
  await click(); R.agents = line(); await reset();

  // 8. a new action with a different run id
  dyn.stopHook = () => ({ body: { ok: true, job_signalled: true, stopped_run_id: 'RUN1', stopped_real: false, agent_targets: ['mock'] } });
  await poll(J('replaying', { run_id: 'RUN1' })); await click();
  await poll(J('finished', { run_id: 'RUN1', standstill_verified: true }));
  R.newOk = { before: line(), after: await poll(J('replaying', { run_id: 'RUN2' })) };
  await poll(J('replaying', { run_id: 'RUN1' })); await click();
  await poll(J('finished', { run_id: 'RUN1', standstill_verified: false }));
  R.newBad = { before: line(), after: await poll(J('replaying', { run_id: 'RUN2' })) };
  R.newBad.frozen = await poll(J('finished', { run_id: 'RUN1', standstill_verified: true }));
  // the next stop click replaces it
  dyn.stopHook = () => ({ body: { ok: true, job_signalled: false, agent_targets: [] } });
  await poll(IDLE); await click(); R.newBad.replaced = line(); await reset();

  // 9. the failure text
  dyn.stopHook = () => ({ body: { ok: false, message: 'no answer' }, status: 502 });
  await poll(J('replaying', { run_id: 'RUN3' })); await click();
  R.failed = { line: line(), flash: text(elements['banner-msg-text']) };
  now += 61000; R.failed.after61 = await poll(J('replaying', { run_id: 'RUN3' }));
  dyn.stopHook = null; dyn.jobs = null;
  return R;
}
