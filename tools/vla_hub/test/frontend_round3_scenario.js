// Scenario for test_frontend_round3.py (run through frontend_smoke.js with fixture key "scenario"): UI round 3 (2026-11-19): the plan-only warning scoped to the
// Replay tab, the shared mock stack row, the one-line foreign server, VH.help as a disclosure, the live job identity, "Set up run", Runs / Models table columns.
module.exports = async (H) => {
  const { byId, find, text, go, settle, dyn, window, posts, elements, timers } = H;
  const VH = window.VH;
  const R = {};
  const base = JSON.parse(JSON.stringify(dyn.robot));
  const clone = () => JSON.parse(JSON.stringify(base));
  const inside = (n, id) => { for (let p = n && n.parentNode; p; p = p.parentNode) if (p.attrs && p.attrs.id === id) return true; return false; };
  const insideClass = (n, re) => { for (let p = n && n.parentNode; p; p = p.parentNode) if (p.className && re.test(p.className)) return true; return false; };
  const tick = async () => { for (const fn of timers.splice(0)) await fn(); await settle(); };
  window.VH.modelServerForget();

  // ------------------------------------------------------------------------------------------------ 1. the plan-only warning belongs to the Replay tab
  dyn.modelServer = Object.assign({}, H.IDLE_SRV, { state: 'idle' });
  let root = await go('#/robot?model=runA-10k'); await settle(); await tick();
  find(root, (x) => x.tagName === 'INPUT' && x.value === 'real')[0].fire('change'); await settle();
  byId(root, 'robot-tab-script').fire('click'); await settle();          // the Terminal script tab is the active one: the replay panel is hidden
  const aboveTabs = ['robot-strip', 'real-banner', 'real-box', 'robot-ros'].map((id) => text(byId(root, id))).join(' | ');
  R.scoped = { line: text(byId(root, 'real-plan-only')), inReplayPanel: inside(byId(root, 'real-plan-only'), 'robot-panel-replay'), inTabsCard: inside(byId(root, 'real-plan-only'), 'robot-tabs'),
    replayPanelHidden: byId(root, 'robot-panel-replay').hidden, scriptPanelHidden: byId(root, 'robot-panel-script').hidden, aboveTabs, bannerHidden: byId(root, 'real-banner').hidden,
    badgeHidden: elements['real-badge'].hidden, replayTabTitle: byId(root, 'robot-tab-replay').attrs.title, replayTabLabel: text(byId(root, 'robot-tab-label-replay')),
    planOnlyCount: text(byId(root, 'robot-panel-replay')).split('plan only').length - 1 };
  find(root, (x) => x.tagName === 'INPUT' && x.value === 'mock')[0].fire('change'); await settle();
  R.scopedMock = { hidden: byId(root, 'real-plan-only').hidden, text: text(byId(root, 'real-plan-only')) };
  // a page-wide alert names its workflow
  const noRos = clone(); noRos.ros = { available: false, reason: 'ROS is not available in the server: x' }; noRos.warnings = ['The server process itself has ROS_DOMAIN_ID=11.'];
  dyn.robot = noRos; root = await go('#/robot?model=runA-10k'); await settle(); await tick();
  R.alerts = { ros: text(byId(root, 'robot-ros-msg')), above: text(byId(root, 'robot-strip')) };
  dyn.robot = base;

  // ------------------------------------------------------------------------------------------------ 2. the mock stack row is shared: reachable with the Terminal tab active
  root = await go('#/robot?model=runA-10k'); await settle(); await tick();
  byId(root, 'robot-tab-script').fire('click'); await settle();
  const row = byId(root, 'mock-stack-row');
  const stripBtn = byId(root, 'strip-mock');
  const nPosts = posts.length;
  stripBtn.fire('click'); await settle();
  R.mockRow = { exists: !!row, hidden: row.hidden, inPanel: insideClass(row, /robot-tabpanel/) || inside(row, 'robot-status'), inTabsCard: inside(row, 'robot-tabs'), text: text(row),
    ids: ['btn-stack-start', 'btn-stack-stop', 'stack-log-fold', 'stack-log'].map((id) => !!byId(row, id)), activeTabAfterChip: find(root, (x) => x.attrs.role === 'tab' && x.attrs['aria-selected'] === 'true').map((x) => x.attrs.id),
    order: root.children.findIndex((c) => c.attrs.id === 'robot-strip') < root.children.findIndex((c) => c.attrs.id === 'mock-stack-row') };
  base.targets[0].status.stack = { state: 'none', returncode: null };
  dyn.robot = base; window.VH.modelServerForget(); root = await go('#/robot?model=runA-10k'); await settle(); await tick();
  byId(root, 'robot-tab-script').fire('click'); await settle();
  const startBtn = byId(root, 'btn-stack-start');
  R.mockStart = { disabled: startBtn.disabled, tab: find(root, (x) => x.attrs.role === 'tab' && x.attrs['aria-selected'] === 'true').map((x) => x.attrs.id) };
  const n1 = posts.length;
  startBtn.fire('click'); await settle();
  R.mockStart.posts = posts.slice(n1).filter((q) => q.path === '/api/robot/action').map((q) => q.body);
  dyn.robot = JSON.parse(JSON.stringify(base)); dyn.robot.targets[0].status.stack = { state: 'running', returncode: null };

  // ------------------------------------------------------------------------------------------------ 3. a foreign inference server: said once, the full path in the fold
  const CK = '/home/u/gr00t_models/wp_fast_3cams_v21_eef_pkg/wp_fast_3cams_v21_eef/checkpoint-4000';
  dyn.robot = JSON.parse(JSON.stringify(base));
  dyn.modelServer = Object.assign({}, H.IDLE_SRV, { state: 'foreign', foreign: [{ backend: 'groot', label: 'GR00T', unit: 'groot-server', pid: 99, port: 5555, stop_command: 'systemctl --user stop groot-server',
    identity: { checkpoint: CK }, model: null, step: null, answers: true }] });
  window.VH.modelServerForget(); root = await go('#/robot?model=runA-10k'); await settle(); await tick();
  const card = byId(root, 'model-run-card'), fold = byId(root, 'model-foreign-details-groot');
  const outside = text(card).replace(text(fold), '');
  R.foreign = { line: text(find(card, (x) => /\bforeign-model\b/.test(x.className))[0]), cardCount: text(card).split('nother server is running').length - 1, outsideHasPath: outside.includes('/home/u/'), outsideHasSystemctl: outside.includes('systemctl'),
    foldHasPath: text(fold).includes(CK), foldHasSystemctl: text(fold).includes('systemctl --user stop groot-server'), chipGone: !find(card, (x) => /\bchip\b/.test(x.className) && /another server is running/.test(text(x))).length,
    hintGone: !text(card).includes('(see above)'), loadDisabled: byId(card, 'model-load').disabled, switchShown: !byId(card, 'model-switch').hidden, strip: text(byId(root, 'strip-server')), foldOpen: fold.open };

  // ------------------------------------------------------------------------------------------------ 4. VH.help is a disclosure
  const help = VH.help('The long explanation.');
  const popOf = () => help.children.filter((c) => /help-pop/.test(c.className || ''));
  const key = (k) => help.fire('keydown', { key: k });
  const st = () => ({ open: popOf().length, expanded: help.attrs['aria-expanded'], text: popOf().map(text).join('') });
  R.help = { start: st(), title: help.attrs.title, aria: help.attrs['aria-label'], tab: help.attrs.tabindex, listenerKinds: Object.keys(help.listeners).sort() };
  key('Enter'); R.help.enter = st(); key('Enter'); R.help.enterAgain = st();
  key(' '); R.help.space = st(); key('Escape'); R.help.escape = st();
  help.fire('click'); R.help.tap = st(); help.fire('blur'); R.help.blur = st();
  help.fire('click'); help.fire('click'); R.help.twoTaps = st();
  help.setHelp('A new text.'); R.help.after = { title: help.attrs.title, aria: help.attrs['aria-label'] };

  // ------------------------------------------------------------------------------------------------ 5. the live job shows its own identity; a different form selection is said
  const jobDoc = clone();
  jobDoc.job = { state: 'replaying', kind: 'replay', target: 'mock', arm: 'arm_right', run_dir: '/store/runs/x_replay_mock', awaiting: null, result: null,
    spec: { target: 'mock', arm: 'arm_right', dataset_id: 'ds_clean', episode: 1, signal: 'state', speed: 1 }, last_progress: { phase: 'replay', t: 3, total: 10, track_err_deg: 0.2, q: [0, 0, 0, 0, 0, 0] } };
  dyn.robot = jobDoc; dyn.modelServer = H.IDLE_SRV; window.VH.modelServerForget();
  root = await go('#/robot'); await settle(); await tick();
  const setSel = (id, v, ev) => { const el = byId(root, id); el.value = v; el.fire(ev || 'change'); };
  setSel('src-dataset', 'ds_clean'); setSel('src-episode', '1', 'input'); setSel('src-arm', 'arm_right'); await settle();
  const differs = () => byId(root, 'job-form-differs');
  R.job = { identity: text(byId(root, 'job-identity')), sameHidden: differs().hidden };
  setSel('src-arm', 'arm_left'); await settle();
  R.job.armDiffers = { hidden: differs().hidden, text: text(differs()), identity: text(byId(root, 'job-identity')) };
  setSel('src-arm', 'arm_right'); setSel('src-episode', '4', 'input'); await settle();
  R.job.epDiffers = { hidden: differs().hidden };
  setSel('src-episode', '1', 'input'); await settle();
  R.job.back = { hidden: differs().hidden };
  R.job.aboveForm = root.children.length > 0 && (() => { const panel = byId(root, 'robot-panel-replay'); const kids = panel.children.map((c) => c.attrs.id); return kids.indexOf('robot-job') < kids.indexOf('robot-source'); })();
  dyn.robot = base;

  // ------------------------------------------------------------------------------------------------ 6. headings, breadcrumb, run page, set up run
  dyn.robot = JSON.parse(JSON.stringify(base)); window.VH.modelServerForget();
  root = await go('#/robot?model=runA-10k'); await settle();
  R.heading = { h1: text(byId(root, 'robot-heading')), crumb: text(elements.crumb), hasRunAModel: text(root).includes('Run a model') };
  root = await go('#/robot'); await settle();
  R.noModelHeading = text(find(root, (x) => x.tagName === 'H1')[0]);
  root = await go('#/run/' + encodeURIComponent('20261110_100000')); await settle();
  R.runPage = { h1: text(find(root, (x) => x.tagName === 'H1')[0]) };

  // ------------------------------------------------------------------------------------------------ 7. tables: key columns never wrap, the pager is at the bottom too
  root = await go('#/runs'); await settle();
  const keepHeads = (r) => find(r, (x) => x.tagName === 'TH' && /\bkeep\b/.test(x.className)).map(text);
  const table = () => find(root, (x) => x.tagName === 'TABLE' && /\bdata\b/.test(x.className))[0];
  R.runs = { keep: keepHeads(root), bottomPager: !!byId(root, 'runs-pager-bottom'), bottomText: text(byId(root, 'runs-pager-bottom')), topText: text(byId(root, 'runs-pager')), cls: table().className };
  byId(root, 'runs-more').fire('click'); await settle();
  R.runsMore = { cls: table().className, keepCells: find(root, (x) => x.tagName === 'TD' && /\bkeep\b/.test(x.className)).length > 0 };
  byId(root, 'runs-more').fire('click'); await settle();
  root = await go('#/models'); await settle();
  R.models = { keep: keepHeads(root) };

  // ------------------------------------------------------------------------------------------------ 8. Add a model: name hints
  R.looks = ['ros_BT.tar.gz', 'hm3d.tar.gz', 'scripts.tar.gz', 'OrbbecSDK_v2.tar.gz', 'wp_fast_3cams_v21_eef_pkg.tar', 'new_mocap_flaps_norm.tgz', 'groot_ckpt.tar.gz', 'my_model.tar', 'checkpoint-4000.tar', 'robot_sim.tar.gz', 'random_data.tar.gz', 'notes.zip'].map((n) => [n, VH.importLooksLikeModel(n)]);

  // ------------------------------------------------------------------------------------------------ 9. the dataset page: no jump buttons, no "none linked" row
  root = await go('#/dataset/ds6'); await settle();
  R.dsPage = { gotoEpisodes: !!byId(root, 'ds-goto-episodes'), gotoQuality: !!byId(root, 'ds-goto-quality'), dts: find(root, (x) => x.tagName === 'DT').map(text), noModels: text(byId(root, 'ds-no-models') || { textContent: '' }) };
  root = await go('#/dataset/ds_clean'); await settle();
  R.dsPageLinked = { dts: find(root, (x) => x.tagName === 'DT').map(text), gotoEpisodes: !!byId(root, 'ds-goto-episodes') };
  return R;
};
