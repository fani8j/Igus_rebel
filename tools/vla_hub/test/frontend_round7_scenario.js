// Scenario for test_frontend_round7.py (run through frontend_smoke.js with fixture key "scenario"): UI round 7.
module.exports = async (H) => {
  try { return await run(H); } catch (e) { process.stderr.write('SCENARIO ERROR: ' + (e && e.stack || e) + '\n'); throw e; }
};
async function run(H) {
  const { byId, find, text, go, settle, dyn, window, posts, IDLE_SRV, location, timers, elements, fx, store } = H;
  const VH = window.VH;
  const R = {};
  // a real timer table (the smoke stub fires stale, cleared timers too): one chain of jobs polls, each pollAgain() = exactly one round
  let tid = 100000; const live = new Map();
  global.setTimeout = (fn) => { live.set(++tid, fn); return tid; };
  global.clearTimeout = (i) => { live.delete(i); };
  timers.splice(0);
  VH.pollJobsSoon();
  const pollAgain = async () => { const fns = [...live.values()]; live.clear(); for (const fn of fns) await fn(); await settle(); };
  const active = () => elements['stop-group'].dataset.active === '1';
  const stopBtn = () => ({ disabled: elements['global-stop'].disabled, cls: elements['global-stop'].className, aria: elements['global-stop'].attrs['aria-disabled'], title: elements['global-stop'].attrs.title || '',
    text: text(elements['global-stop']), cap: text(elements['global-stop-cap']), capHidden: elements['global-stop-cap'].hidden, groupHidden: elements['stop-group'].hidden, active: active(), line: text(elements['stop-state']), lineHidden: elements['stop-state'].hidden, lineCls: elements['stop-state'].className });
  const IDLE = { job_state: 'idle', stacks: { mock: 'none' }, job: { state: 'idle' } };
  const jobs = (robot) => ({ jobs: [], rerun: { running: false }, robot });

  // ---- 1. Software stop
  dyn.jobs = jobs(IDLE); await go('#/datasets'); await pollAgain();
  R.stop = { idle: stopBtn(), active: {}, lines: [] };
  const activeStates = {
    stack_only: { job_state: 'idle', stacks: { mock: 'running' }, job: { state: 'idle' } },
    planning: { job_state: 'planning', stacks: {}, job: { state: 'planning', target: 'mock' } },
    awaiting_confirm: { job_state: 'awaiting_confirm', stacks: {}, job: { state: 'awaiting_confirm', target: 'mock' } },
    approach_wait: { job_state: 'approach_wait', stacks: {}, job: { state: 'approach_wait', target: 'mock' } },
    approaching: { job_state: 'approaching', stacks: {}, job: { state: 'approaching', target: 'mock' } },
    replay_wait: { job_state: 'replay_wait', stacks: {}, job: { state: 'replay_wait', target: 'mock' } },
    replaying: { job_state: 'replaying', stacks: {}, job: { state: 'replaying', target: 'mock', t: 1, total: 5, run_id: 'RUN1' } },
    real_replaying: { job_state: 'replaying', stacks: {}, job: { state: 'replaying', target: 'real', real: true } },
    script: { job_state: 'idle', stacks: {}, script_run: { target: 'mock', moves: true, mode: 'test', model: 'm', real: false }, job: { state: 'idle' } },
    policy: { job_state: 'replaying', stacks: {}, job: { state: 'replaying', kind: 'policy', target: 'mock' } },
  };
  for (const [k, rb] of Object.entries(activeStates)) { dyn.jobs = jobs(rb); await pollAgain(); R.stop.active[k] = stopBtn(); }
  dyn.jobs = jobs(IDLE); await pollAgain(); R.stop.backIdle = stopBtn();

  // the Robot page reports a job at once (no jobs poll in between)
  VH.reportRobotJob({ active: true, real: false, target: 'mock', kind: 'replay' });
  R.stop.reported = stopBtn();
  VH.reportRobotJob(null); await pollAgain();

  // state line: sent -> ended -> verified
  const clickStop = async () => { elements['global-stop'].fire('click'); await settle(); };
  dyn.stopHook = () => ({ body: { ok: true, job_signalled: true, stopped_run_id: 'RUN1', stopped_real: false, agent_targets: ['mock'] } });
  const sequence = async (finalJob, finalRb) => {
    dyn.jobs = jobs(activeStates.replaying); await pollAgain();
    await clickStop(); const sent = text(elements['stop-state']);
    dyn.jobs = jobs(activeStates.replaying); await pollAgain(); const still = text(elements['stop-state']);
    dyn.jobs = jobs(finalRb || { job_state: 'finished', stacks: {}, job: Object.assign({ state: 'finished', target: 'mock', run_id: 'RUN1' }, finalJob) }); await pollAgain();
    const ended = stopBtn();
    return { sent, still, ended };
  };
  R.stop.verified = await sequence({ standstill_verified: true });
  R.stop.notVerified = await sequence({ standstill_verified: false });
  R.stop.unknown = await sequence({});
  // no job info at all after the end: "Process ended" first, "unknown" on the next poll
  const q = await sequence({});
  R.stop.noData = { first: q.ended.line, second: null };
  await pollAgain(); R.stop.noData.second = text(elements['stop-state']);
  // nothing was running at the click: no "ended" claim
  dyn.jobs = jobs(IDLE); await pollAgain();
  dyn.stopHook = () => ({ body: { ok: true, job_signalled: false } });
  await clickStop(); await pollAgain(); await pollAgain();
  R.stop.nothing = text(elements['stop-state']);
  dyn.stopHook = () => ({ body: { ok: true, job_signalled: true, stopped_run_id: 'RUN1', stopped_real: false, agent_targets: ['mock'] } });
  // the line goes away when a new action starts
  dyn.jobs = jobs(activeStates.replaying); await pollAgain(); await clickStop();
  dyn.jobs = jobs({ job_state: 'finished', stacks: {}, job: { state: 'finished', target: 'mock', run_id: 'RUN1', standstill_verified: true } }); await pollAgain(); const had = text(elements['stop-state']);
  dyn.jobs = jobs(activeStates.approaching); await pollAgain();
  R.stop.leaves = { had, after: text(elements['stop-state']), hidden: elements['stop-state'].hidden };
  // a failed request keeps today's text, red
  dyn.stopHook = () => ({ body: { ok: false, message: 'no answer' }, status: 502 });
  dyn.jobs = jobs(activeStates.replaying); await pollAgain();
  const nf = posts.length; await clickStop();
  R.stop.failed = { line: text(elements['stop-state']), cls: elements['stop-state'].className, flash: text(elements['banner-msg-text']), posts: posts.slice(nf).map((p) => p.path) };
  dyn.stopHook = null; dyn.jobs = null;

  // ---- 2. Reports: an index
  const cards = (root) => find(root, (x) => x.tagName === 'DETAILS' && x.dataset.report);
  const visibleIds = (root) => cards(root).filter((c) => !c.hidden).map((c) => c.dataset.report);
  const openIt = (c, v) => { c.open = v; c.fire('toggle'); };
  let root = await go('#/reports'); await settle();
  R.rep = { count0: text(byId(root, 'reports-count')), n: cards(root).length, open0: cards(root).filter((c) => c.open).length, contents: {}, names: {}, tables0: find(root, (x) => x.tagName === 'TABLE').length };
  for (const c of cards(root)) { R.rep.contents[c.dataset.report] = text(find(c, (x) => x.dataset && x.dataset.contents)[0]); R.rep.names[c.dataset.report] = text(find(c, (x) => x.tagName === 'STRONG')[0]); }
  const f = byId(root, 'reports-filter');
  f.value = 'carton'; f.fire('input'); R.rep.filtered = { count: text(byId(root, 'reports-count')), ids: visibleIds(root) };
  f.value = 'rep_a.md'; f.fire('input'); R.rep.filteredByFolder = visibleIds(root);
  f.value = 'nothing-like-this'; f.fire('input'); R.rep.none = { count: text(byId(root, 'reports-count')), ids: visibleIds(root) };
  f.value = ''; f.fire('input'); R.rep.reset = text(byId(root, 'reports-count'));
  const big = cards(root).find((c) => c.dataset.report === '20261105_carton_tables');
  openIt(big, true); await settle();
  const rowsOf = (c) => (find(c, (x) => x.tagName === 'TBODY')[0] || { children: [] }).children.length;
  R.rep.preview = { rows: rowsOf(big), showAll: find(big, (x) => x.tagName === 'BUTTON' && x.dataset && x.dataset.showAll).map(text) };
  find(big, (x) => x.tagName === 'BUTTON' && x.dataset && x.dataset.showAll)[0].fire('click'); await settle();
  R.rep.all = { rows: rowsOf(big), showAll: find(big, (x) => x.tagName === 'BUTTON' && x.dataset && x.dataset.showAll).length };
  R.rep.openLabel = text(find(big, (x) => x.dataset && x.dataset.openLabel)[0]);
  // the open state is remembered: render the page again
  root = await go('#/reports'); await settle();
  R.rep.remembered = cards(root).filter((c) => c.open).map((c) => c.dataset.report);
  openIt(cards(root).find((c) => c.dataset.report === '20261105_carton_tables'), false);
  root = await go('#/reports'); await settle();
  R.rep.afterClose = cards(root).filter((c) => c.open).length;
  const vo = cards(root).find((c) => c.dataset.report === '20261101_videos_only');
  openIt(vo, true); await settle();
  R.rep.videoOnly = { row: text(find(vo, (x) => x.dataset && x.dataset.contents)[0]), body: text(vo) };

  // ---- 3. Mock replay: auto-Plan and the merged Confirm and start
  const St = fx.robot.states;
  const clean = JSON.parse(JSON.stringify(St.awaiting_confirm)); clean.job.awaiting.other_publishers = [];          // the fixture's confirm step has another publisher on the controller topic
  const acts = (n0) => posts.slice(n0).filter((p) => p.path === '/api/robot/action').map((p) => p.body);
  const planPosts = (n0) => acts(n0).filter((b) => b.action === 'plan');
  store.vla_hub_robot_form = '{}'; dyn.robot = St.idle; dyn.jobs = null;
  let n0 = posts.length;
  root = await go('#/robot?dataset=ds_clean&episode=1'); await settle();
  R.replay = { auto: planPosts(n0).map((b) => ({ ep: b.spec.episode, ds: b.spec.dataset_id, target: b.spec.target })), summary: !!byId(root, 'plan-summary'), startLabel: text(byId(root, 'btn-start')), startDisabled: byId(root, 'btn-start').disabled };
  await pollAgain(); await pollAgain();
  R.replay.autoAfterPolls = planPosts(n0).length;
  // merged flow: one click starts the job and sends the first confirmation; the approach step stays a hold
  n0 = posts.length;
  byId(root, 'btn-start').fire('click'); await settle();
  dyn.robot = clean; await pollAgain(); await pollAgain();
  const mergedConfirm = acts(n0).filter((b) => b.action === 'confirm');
  dyn.robot = St.approach_wait; await pollAgain();
  R.replay.merged = { seq: acts(n0).map((b) => b.action), confirm: mergedConfirm, nonce: clean.job.awaiting.nonce, approachHold: !!byId(root, 'btn-approach'), approachNoAuto: acts(n0).filter((b) => b.action === 'confirm').length,
    holdDisabled: byId(root, 'btn-approach') ? byId(root, 'btn-approach').disabled : null };
  dyn.robot = St.replay_wait; await pollAgain();
  R.replay.merged.replayHold = !!byId(root, 'btn-replay'); R.replay.merged.total = acts(n0).map((b) => b.action);
  // the same flow by hand from the plain page (no entry query): plan, start, confirm
  dyn.robot = St.idle; await pollAgain(); store.vla_hub_robot_form = '{}';
  n0 = posts.length;
  root = await go('#/robot'); await settle();
  R.replay.plainAuto = planPosts(n0).length;
  byId(root, 'btn-plan').fire('click'); await settle();
  byId(root, 'btn-start').fire('click'); await settle();
  dyn.robot = St.awaiting_confirm; await pollAgain();          // another publisher is on the controller topic: nothing is confirmed for the operator
  R.replay.blocked = { posts: acts(n0).map((b) => b.action), btn: !!byId(root, 'btn-confirm') };
  byId(root, 'btn-confirm').fire('click'); await settle();                 // by hand: plan, start, confirm
  R.replay.manualSeq = acts(n0).map((b) => b.action); R.replay.manualConfirm = acts(n0).filter((b) => b.action === 'confirm');
  // no stack: no plan, a hint
  dyn.robot = St.stack_stopped; store.vla_hub_robot_form = '{}'; n0 = posts.length;
  root = await go('#/robot?dataset=ds_clean&episode=1'); await settle();
  R.replay.noStack = { plans: planPosts(n0).length, hint: byId(root, 'auto-plan-hint') ? text(byId(root, 'auto-plan-hint')) : null };
  dyn.robot = St.idle; await pollAgain();
  R.replay.stackUp = planPosts(n0).length;
  // real target: nothing automatic
  dyn.robot = St.idle; store.vla_hub_robot_form = JSON.stringify({ target: 'real' }); n0 = posts.length;
  root = await go('#/robot?dataset=ds_clean&episode=1'); await settle(); await pollAgain();
  R.replay.real = { plans: planPosts(n0).length, startLabel: text(byId(root, 'btn-start')) };
  store.vla_hub_robot_form = '{}'; dyn.robot = St.idle;

  // ---- 4. Dataset linking and statistics where they are needed
  const idx = (parent, pred) => parent.children.findIndex(pred);
  const sumOf = (r) => { const f = byId(r, 'model-fold-datasets'); return f ? { tag: f.tagName, open: !!f.open, summary: text(byId(r, 'model-link-summary')), boxes: find(f, (x) => x.tagName === 'INPUT' && x.attrs.type === 'checkbox').length,
    underSummary: idx(r, (c) => c.attrs.id === 'model-summary') + 1 === idx(r, (c) => c.attrs.id === 'model-fold-datasets') } : null; };
  root = await go('#/model/modelY'); await settle();
  R.link = { unlinked: sumOf(root), editBtn: !!byId(root, 'model-edit-links') };
  const fold = byId(root, 'model-fold-datasets'); fold.open = true; fold.fire('toggle');
  R.link.opened = sumOf(root);
  root = await go('#/model/modelZ'); await settle();
  R.link.closedAgain = sumOf(root);                         // another model: its own fold, closed
  root = await go('#/model/modelX?link=1'); await settle();
  R.link.queryOpens = sumOf(root);
  root = await go('#/model/runA-10k'); await settle();
  R.link.linked = { fold: sumOf(root), edit: byId(root, 'model-edit-links') ? text(byId(root, 'model-edit-links')) : null, summaryText: text(byId(root, 'model-summary')) };
  byId(root, 'model-edit-links').fire('click');
  R.link.linked.afterEdit = sumOf(root).open;
  // the save path is unchanged: the editor's Save sends the sidecar fields as before
  const n4 = posts.length;
  const cb = find(byId(root, 'model-fold-datasets'), (x) => x.tagName === 'INPUT' && x.attrs.type === 'checkbox');
  const target = cb.find((c) => !c.checked) || cb[0]; target.checked = !target.checked;
  byId(root, 'm-link-save').fire('click'); await settle();
  R.link.save = posts.slice(n4).filter((p) => p.path === '/api/sidecar').map((p) => ({ section: p.body.section, id: p.body.id, fields: Object.keys(p.body.fields || {}).sort() }));
  // dataset page regions (E4): cards and notes in the right rail, the statistics box above the two columns and closed, the episodes in the main column
  root = await go('#/dataset/ds_clean'); await settle();
  const within = (n, id) => { for (let p = n && n.parentNode; p; p = p.parentNode) if (p.attrs && p.attrs.id === id) return true; return false; };
  const posTop = (id) => { const body = byId(root, id); const page = body && body.parentNode; return page ? page.children.indexOf(body) : -1; };
  const statsEl = byId(root, 'ds-model-stats');
  R.dsOrder = { cardsInRail: within(byId(root, 'ds-model-cards'), 'ds-rail'), notesInRail: within(byId(root, 'ds-save'), 'ds-rail'), statsOutsideBody: !!statsEl && !within(statsEl, 'ds-body'),
    statsHidden: !!statsEl && statsEl.hidden === true, episodesInMain: within(byId(root, 'ds-episodes'), 'ds-episodes-col') && !within(byId(root, 'ds-episodes'), 'ds-rail'),
    qualityOutsideBody: !within(byId(root, 'ds-quality-card'), 'ds-body'), pageOrder: [posTop('ds-quality-card'), posTop('ds-model-stats'), posTop('ds-body')] };
  root = await go('#/dataset/ds6'); await settle();
  const cand = byId(root, 'ds-link-candidates');
  const inDetails = (n) => { for (let p = n && n.parentNode; p; p = p.parentNode) if (p.tagName === 'DETAILS') return p; return null; };
  R.dsNone = { links: find(cand || root, (x) => x.tagName === 'A').map((a) => a.attrs.href), candidatesInDisclosure: !!inDetails(cand) && inDetails(cand).open === false, candidatesInRail: within(cand, 'ds-rail'), notesInRail: within(byId(root, 'ds-save'), 'ds-rail') };

  // ---- 5. Small: Models name filter, episode label, run page reason
  root = await go('#/models'); await settle();
  const rowsM = () => (find(root, (x) => x.tagName === 'TBODY')[0] || { children: [] }).children.length;
  R.mf = { all: rowsM(), has: !!byId(root, 'f-q') };
  byId(root, 'f-q').value = 'runa'; byId(root, 'f-q').fire('input'); R.mf.filtered = rowsM();
  byId(root, 'f-q').value = 'zzz-none'; byId(root, 'f-q').fire('input'); R.mf.none = rowsM(); R.mf.noneText = text(root).includes('No model matches the filter');
  byId(root, 'f-q').value = ''; byId(root, 'f-q').fire('input'); R.mf.back = rowsM();
  root = await go('#/episode/ds_clean/1'); await settle();
  R.ep = { label: byId(root, 'replay-on-robot') ? text(byId(root, 'replay-on-robot')) : null };
  const allRuns = await (await fetch('/api/runs')).json();
  const bad = allRuns.find((x) => x.kind === 'rollout' && !x.replayable) || allRuns.find((x) => x.kind === 'rosbag');
  const good = allRuns.find((x) => x.kind === 'rollout' && x.replayable);
  root = await go('#/run/' + encodeURIComponent(bad.id)); await settle();
  R.runWhy = { kind: bad.kind, why: byId(root, 'replay-why') ? text(byId(root, 'replay-why')) : null, button: !!byId(root, 'replay-on-robot') };
  if (good) { root = await go('#/run/' + encodeURIComponent(good.id)); await settle(); R.runOk = { why: !!byId(root, 'replay-why'), label: byId(root, 'replay-on-robot') ? text(byId(root, 'replay-on-robot')) : null }; }
  return R;
}
