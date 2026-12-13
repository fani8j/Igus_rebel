// Scenario for test_frontend_busy.py (run through frontend_smoke.js with fixture key "scenario"): the common busy mechanism of common.js.
module.exports = async (H) => {
  try { return await run(H); } catch (e) { process.stderr.write('SCENARIO ERROR: ' + (e && e.stack || e) + '\n'); throw e; }
};
async function run(H) {
  const { byId, find, text, go, settle, dyn, IDLE_SRV, window, posts, fetched, elements } = H;
  const VH = window.VH;
  const R = {};
  let tid = 200000; const live = new Map();
  global.setTimeout = (fn) => { live.set(++tid, fn); return tid; };
  global.clearTimeout = (i) => { live.delete(i); };
  H.timers.splice(0);
  let now = Date.now(); Date.now = () => now;
  const fireTimers = () => { const fns = [...live.values()]; live.clear(); for (const fn of fns) fn(); };
  // gated fetch: a request to a gated path waits until its gate is opened
  const origFetch = global.fetch;
  const gates = [], sent = {};
  const gateOn = new Set();
  global.fetch = (p, o) => {
    const key = ((o && o.method) || 'GET') + ' ' + String(p).split('?')[0];
    sent[key] = (sent[key] || 0) + 1;
    if (!gateOn.has(key)) return origFetch(p, o);
    let open; const g = new Promise((r) => { open = r; });
    gates.push({ key, open });
    return g.then(() => origFetch(p, o));
  };
  const release = async (n) => { for (let i = 0; i < (n || 1); i++) { const g = gates.shift(); if (g) g.open(); await settle(); } };
  const mk = (label, extra) => { const b = VH.h('button', Object.assign({ type: 'button' }, extra || {}), label); elements.view.appendChild(b); return b; };
  const post = () => VH.post('/api/action', { action: 'noop' });
  const nPosts = (path) => sent['POST ' + (path || '/api/action')] || 0;
  const state = (b) => ({ cls: b.className, busy: b.attrs['aria-busy'] || null, disabled: !!b.disabled });
  await go('#/datasets');
  const bar = () => elements['activity-bar'].hidden;

  // 1. a pressed button that starts a POST is busy until the POST settles (ok and error)
  gateOn.add('POST /api/action');
  const b1 = mk('Add'); b1.addEventListener('click', () => { post(); });
  b1.fire('click'); await settle();
  R.during = state(b1); R.postsDuring = nPosts();
  await release(); R.afterOk = state(b1);
  dyn.actionHook = () => ({ body: { ok: false, message: 'nope' }, status: 409 });
  b1.fire('click'); await settle(); R.duringErr = state(b1);
  await release(); R.afterErr = state(b1);
  dyn.actionHook = null;
  // a control that was disabled before the press goes back to disabled
  const bd = mk('Dis'); bd.addEventListener('click', () => { post(); }); bd.disabled = true;
  bd.fire('click'); await settle(); await release(); R.stayedDisabled = bd.disabled;

  // 2. a second click while busy sends no second POST
  const n0 = nPosts();
  b1.fire('click'); await settle();
  b1.fire('click'); b1.fire('click'); await settle();
  R.secondClicks = nPosts() - n0;
  await release();

  // 3. a data-no-busy cancel stays enabled and sends again; the Software stop too
  const c1 = mk('Cancel it', { 'data-no-busy': '' }); c1.addEventListener('click', () => { post(); });
  const n1 = nPosts();
  c1.fire('click'); await settle(); c1.fire('click'); await settle();
  R.cancel = { posts: nPosts() - n1, state: state(c1) };
  await release(2);
  R.cancelAfter = state(c1);
  gateOn.add('POST /api/robot/stop');
  VH.applyStop({ visible: true, moving: true, real: false, target: 'mock', kind: 'replay' }); await settle();
  const g = elements['global-stop'];
  const n2 = nPosts('/api/robot/stop');
  g.fire('click'); await settle(); const gs1 = state(g); g.fire('click'); await settle();
  R.stop = { posts: nPosts('/api/robot/stop') - n2, first: gs1, second: state(g) };
  await release(2);
  R.stopAfter = state(g);
  gateOn.delete('POST /api/robot/stop');

  // 4. VH.busy over a chain of two requests
  const ch = mk('Switch');
  ch.fire('click');                                                    // a press without a request of its own
  now += 1000;
  const chain = VH.busy(ch, (async () => { await post(); await post(); })());
  await settle(); R.chain1 = state(ch);
  await release(); R.chain2 = state(ch);                                 // the first request settled: still busy
  await release(); await chain; R.chain3 = state(ch);

  // 5. the activity bar: not for a background poll, shown for a press-started request still running after 400 ms
  gateOn.add('GET /api/jobs');
  dyn.jobs = { jobs: [], rerun: { running: false }, robot: { job_state: 'idle', stacks: {}, job: { state: 'idle' } } };
  VH.pollJobsSoon(); fireTimers(); await settle();
  R.barPoll = bar();
  await release(); gateOn.delete('GET /api/jobs');
  const b5 = mk('Save'); b5.addEventListener('click', () => { post(); });
  b5.fire('click'); await settle(); R.barBefore = bar();
  fireTimers(); await settle(); R.barLong = bar();
  await release(); R.barAfter = bar();
  b5.fire('click'); await settle(); await release(); fireTimers(); R.barShort = bar();         // a fast request: its timer never shows the bar
  gateOn.delete('POST /api/action');

  // 6. Cancel copy on a running copy: the page asks the server at once and says "Cancelling..." until the copy state changes
  const GB = 1e9;
  const step = (o) => Object.assign({ state: 'none', size_bytes: 12.6 * GB, location: null, label: null, reason: null, created_iso: null, path: null, folder: null, source: '/drive/modelX/checkpoint-100' }, o || {});
  const copiesDoc = (steps, job) => ({ enabled: true, min_free_after_bytes: 10 * GB, locations: [{ key: 'system', label: 'System SSD', path: '/p', available: true, reason: null, free_bytes: 83 * GB }], steps, job: job || null });
  const STEPS = (s100) => ({ '100': s100, '200': step({ source: '/drive/modelX/checkpoint-200' }) });
  const serve = (copies) => { dyn.modelServer = Object.assign({}, IDLE_SRV, { copies }); VH.modelServerForget(); };
  serve(copiesDoc(STEPS(step({ state: 'copying' })), { state: 'running', model_id: 'modelX', step: 100, location: 'system', progress: { phase: 'copy', done_bytes: 4.2 * GB, total_bytes: 12.6 * GB, bytes_per_s: 74e6, percent: 33.3 }, eta_s: 113 }));
  const root = await go('#/robot?model=modelX');
  const card = byId(root, 'model-run-card');
  byId(card, 'model-step').value = '100'; byId(card, 'model-step').fire('change'); await settle();
  dyn.actionHook = (b) => (b.action === 'cancel_model_copy' ? { body: { ok: true, message: 'copy cancelling' } } : null);
  const gets0 = fetched.filter((x) => x.startsWith('GET /api/model_server')).length;
  byId(card, 'copy-cancel').fire('click'); await settle();
  R.cancelCopy = { pollsAtOnce: fetched.filter((x) => x.startsWith('GET /api/model_server')).length - gets0, said: !!byId(card, 'copy-cancelling') && text(byId(card, 'copy-cancelling')), enabled: !byId(card, 'copy-cancel').disabled };
  fireTimers(); await settle();                                          // the timer poll: the copy state is still "copying"
  R.cancelCopy.stillSaid = !!byId(card, 'copy-cancelling');
  serve(copiesDoc(STEPS(step()), null));
  fireTimers(); await settle();
  R.cancelCopy.goneWhenChanged = !byId(card, 'copy-cancelling');
  dyn.actionHook = null;
  return R;
}
