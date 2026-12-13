// Scenario for test_frontend_round6.py (run through frontend_smoke.js with fixture key "scenario"): UI round 6 daily-task fixes: Models server tag as a dot,
// Runs default columns / "not rated" chip / filter, the run page's instant outcome save, the Robot page model picker, another model's failed server.
module.exports = async (H) => {
  const { byId, find, text, go, settle, dyn, window, posts, IDLE_SRV, location } = H;
  const VH = window.VH;
  const R = {};
  const heads = (root) => find(root, (x) => x.tagName === 'TH' && !x.hidden).map(text);
  const bodyRows = (root) => (find(root, (x) => x.tagName === 'TBODY')[0] || { children: [] }).children;
  const pagerCount = (root) => { const c = find(root, (x) => x.dataset && x.dataset.pagerCount !== undefined)[0]; return c ? text(c) : null; };

  // ---- Models: a failed server tag is a dot with a title; no text is added to the Run column
  dyn.modelServer = Object.assign({}, IDLE_SRV, { state: 'failed', backend: 'turbovla', model: 'runA-10k', reason: 'out of memory', can_unload: true }); VH.modelServerForget();
  let root = await go('#/models'); await settle();
  const tags = find(root, (x) => x.dataset && x.dataset.loadedTag === 'runA-10k');
  R.models = { tagText: tags.map(text).join(''), dots: find(root, (x) => /\btagdot\b/.test(x.className)).map((d) => d.attrs.title),
    keepHeads: find(root, (x) => x.tagName === 'TH' && /\bkeep\b/.test(x.className)).map(text), metricTexts: find(root, (x) => /\bmetric\b/.test(x.className)).map(text), metricTitles: find(root, (x) => /\bmetric\b/.test(x.className)).map((x) => x.attrs.title) };
  dyn.modelServer = IDLE_SRV; VH.modelServerForget();

  // ---- Runs: default columns, the "not rated" chip and its filter
  root = await go('#/runs'); await settle();
  const chip = () => byId(root, 'runs-unrated');
  R.runs = { heads: heads(root), chipText: chip() ? text(chip()) : null, chipHidden: chip() ? !!chip().hidden : null, count: pagerCount(root) };
  const unratedRows = (await (await fetch('/api/runs')).json()).filter((x) => x.kind !== 'rosbag' && (!x.outcome || x.outcome === 'unknown')).length;
  R.runs.unrated = unratedRows;
  chip().fire('click'); await settle();
  R.runs.afterClick = { filter: byId(root, 'f-outcome').value, count: pagerCount(root) };
  byId(root, 'f-outcome').value = ''; byId(root, 'f-outcome').fire('change'); await settle();
  R.runs.afterReset = pagerCount(root);
  // rating one run from the list lowers the count
  const sel = find(root, (x) => x.tagName === 'SELECT' && /run-outcome-sel/.test(x.className) && x.value === 'unknown')[0];
  sel.value = 'success'; sel.fire('change'); await settle();
  R.runs.afterRate = text(chip());

  // ---- the run page: the outcome saves at once; the notes keep Save
  const id = (await (await fetch('/api/runs')).json()).find((x) => x.kind !== 'rosbag' && x.kind !== 'replay' && x.kind !== 'policy').id;
  root = await go('#/run/' + encodeURIComponent(id)); await settle();
  posts.length = 0;
  byId(root, 'run-outcome').value = 'partial'; byId(root, 'run-outcome').fire('change'); await settle();
  R.runPage = { posts: posts.filter((p) => p.path === '/api/sidecar').map((p) => p.body), status: text(byId(root, 'run-save-status')), saveBtn: text(byId(root, 'run-save')) };

  // ---- Robot: the plain page has a model picker; choosing one opens the model's page
  dyn.modelServer = IDLE_SRV; VH.modelServerForget();
  root = await go('#/robot'); await settle();
  const pick = byId(root, 'robot-model-pick');
  R.pick = { has: !!pick, first: pick ? text(find(pick, (x) => x.tagName === 'OPTION')[0]) : null, n: pick ? find(pick, (x) => x.tagName === 'OPTION').length : 0, value: pick ? pick.value : null };
  pick.value = 'runB-10k'; pick.fire('change'); await settle();
  R.pick.hash = location.hash;
  // a loaded server preselects its model
  dyn.modelServer = Object.assign({}, IDLE_SRV, { state: 'ready', backend: 'turbovla', model: 'runA-10k', profile: 'pA', pid: 1, port: 5556, can_unload: true }); VH.modelServerForget();
  root = await go('#/robot'); await settle();
  R.pick.preselected = byId(root, 'robot-model-pick').value;

  // ---- Robot: another model's failed server is neutral on this model's page, and Load model stays available
  dyn.modelServer = Object.assign({}, IDLE_SRV, { state: 'failed', backend: 'turbovla', model: 'runA-10k', profile: 'pA', reason: 'server died during startup', can_unload: true }); VH.modelServerForget();
  root = await go('#/robot?model=runB-10k'); await settle();
  const st = byId(root, 'model-state');
  R.other = { text: text(st), chips: find(st, (x) => /\bchip\b/.test(x.className)).length, notices: find(byId(root, 'model-status'), (x) => /\bnotice\b/.test(x.className)).length,
    strip: text(byId(root, 'strip-server')), stripCls: byId(root, 'strip-server').className };
  // the page of the model whose server failed keeps the red chip
  root = await go('#/robot?model=runA-10k'); await settle();
  R.same = { chips: find(byId(root, 'model-state'), (x) => /\bchip\b/.test(x.className)).map(text) };
  dyn.modelServer = IDLE_SRV; VH.modelServerForget();
  return R;
};
