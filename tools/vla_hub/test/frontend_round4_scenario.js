// Scenario for test_frontend_round4.py (run through frontend_smoke.js with fixture key "scenario"): UI round 4 (2026-11-19): the page-level cue for the Terminal
// script's real target (strip item, REAL ROBOT badge, cleared on leaving), the replay tab label while the real target can only plan, models rows, offline tile.
module.exports = async (H) => {
  const { byId, find, text, go, settle, dyn, window, elements, timers, location } = H;
  const VH = window.VH;
  const R = {};
  const reply = (obj, status) => ({ status: status || 200, ok: !status || status < 400, json: async () => obj });
  const base = JSON.parse(JSON.stringify(dyn.robot));
  const tick = async () => { for (const fn of timers.splice(0)) await fn(); await settle(); };
  const MODES = [{ id: 'test', label: 'Test', moves: false, speed: false }, { id: 'step', label: 'Step', moves: true, speed: false }];
  dyn.scriptApi = (b) => {
    if (b.action === 'script_run_preview') {
      const real = b.spec.target === 'real'; const dom = real ? 15 : 143;
      const names = { joint_states_topic: '/joint_states', arm_prefix: 'arm_right_', head_topic: '/h', wrist_topic: '/w', controller: '/c' };
      return reply({ ok: true, argv: ['py'], command_line: 'cmd', env: { ROS_DOMAIN_ID: String(dom), ROS_LOCALHOST_ONLY: '1' }, checks: [], problems: [], moves: b.spec.mode !== 'test', mode: b.spec.mode, target: b.spec.target, real,
        model_id: b.spec.model_id, arm: 'arm_right', names, defaults: names, flaps: null, speed: null, guide: { available: false, refs: [] }, needs_confirmation: b.spec.mode !== 'test', server: { state: 'ready' },
        profile: { modes: MODES, flaps: false, flap_names: [], speeds: [1], has_guide: false }, targets: [{ name: 'mock', kind: 'mock', allow_script_runs: true, ros_domain_id: 143, ros_localhost_only: 1 }, { name: 'real', kind: 'real', allow_script_runs: true, ros_domain_id: 15, ros_localhost_only: 1 }],
        ros_editable: real, names_editable: real, stacks: [], target_ros: { ros_domain_id: dom, ros_localhost_only: 1 } });
    }
    if (b.action === 'script_names_detect') return reply({ ok: true, domain_id: 15, localhost_only: 1, checked_iso: '2026-11-19T10:00:01', error: null, fields: {} });
    if (b.action === 'script_run_history') return reply({ ok: true, runs: [], last_settings: null });
    return reply({ ok: true, message: 'ok' });
  };
  const d0 = JSON.parse(JSON.stringify(base)); d0.script_run = { available: true, problem: null, state: 'idle' }; dyn.robot = d0;
  dyn.modelServer = Object.assign({}, H.IDLE_SRV, { state: 'idle' });
  window.VH.modelServerForget();

  // ------------------------------------------------------------------------------------------------ 1. the Terminal script target: strip item, badge, cue
  let root = await go('#/robot?model=runA-10k'); await settle(); await tick();
  byId(root, 'robot-tab-script').fire('click'); await settle(); await tick();
  const card = byId(root, 'script-run-card');
  const strip = () => ({ item: !!byId(root, 'strip-script-real'), text: byId(root, 'strip-script-real') ? text(byId(root, 'strip-script-real')) : null, cls: byId(root, 'strip-script-real') ? byId(root, 'strip-script-real').className : null });
  const badge = () => ({ hidden: elements['real-badge'].hidden, text: text(elements['real-badge']), strong: /\bstrong\b/.test(elements['real-badge'].className), flag: VH.realFlags.script });
  R.mock = { strip: strip(), badge: badge(), cue: !!byId(card, 'sr-real-cue') };
  const radio = (v) => { const e = byId(card, 'sr-target-' + v); e.checked = true; e.fire('change'); };
  radio('real'); await settle(); await tick();
  R.real = { strip: strip(), badge: badge(), cue: text(byId(card, 'sr-real-cue')), cueFirst: byId(card, 'sr-form').children[0].attrs.id };
  const link = byId(root, 'strip-script-real');
  const tabBefore = find(root, (x) => x.attrs.role === 'tab' && x.attrs['aria-selected'] === 'true').map((x) => x.attrs.id);
  byId(root, 'robot-tab-policy').fire('click'); await settle();
  link.fire('click'); await settle();
  R.link = { tabBefore, tabAfter: find(root, (x) => x.attrs.role === 'tab' && x.attrs['aria-selected'] === 'true').map((x) => x.attrs.id), isButton: link.tagName === 'BUTTON' };
  await tick(); await tick();
  R.stillReal = { strip: strip().item, badge: badge().hidden };                   // survives the status polls (the strip is re-rendered)
  radio('mock'); await settle(); await tick();
  R.backToMock = { strip: strip(), badge: badge(), cue: !!byId(card, 'sr-real-cue') };
  radio('real'); await settle(); await tick();
  R.realAgain = { strip: strip().item, badge: badge().hidden };
  root = await go('#/models'); await settle();                                      // leaving the Robot page clears the flag
  R.left = { badge: badge() };

  // ------------------------------------------------------------------------------------------------ 2. the replay tab label while the real target can plan only
  dyn.robot = d0; window.VH.modelServerForget();
  root = await go('#/robot?model=runA-10k'); await settle(); await tick();
  R.label = { planOnly: text(byId(root, 'robot-tab-label-replay')) };
  const enabled = JSON.parse(JSON.stringify(d0));
  enabled.targets.forEach((t) => { if (t.kind === 'real' || t.name === 'real') t.allow_motion = true; });
  dyn.robot = enabled; window.VH.modelServerForget(); root = await go('#/robot?model=runA-10k'); await settle(); await tick();
  R.label.motionEnabled = text(byId(root, 'robot-tab-label-replay'));
  const mockOnly = JSON.parse(JSON.stringify(d0)); mockOnly.targets = mockOnly.targets.filter((t) => !(t.kind === 'real' || t.name === 'real'));
  dyn.robot = mockOnly; window.VH.modelServerForget(); root = await go('#/robot?model=runA-10k'); await settle(); await tick();
  R.label.noRealTarget = text(byId(root, 'robot-tab-label-replay'));

  // ------------------------------------------------------------------------------------------------ 3. Models list: one-line cells; the long cells are clipped with a tooltip
  root = await go('#/models'); await settle();
  const cellsOf = (key) => find(root, (x) => x.tagName === 'TD' && new RegExp('\\b' + key + '\\b').test(x.className));
  const rows = find(root, (x) => x.tagName === 'TR').length;
  const tds = find(root, (x) => x.tagName === 'TD');
  R.models = { rows, nowrapCells: cellsOf('nowrap').length, ellipCells: cellsOf('ellip').length, metricInline: find(root, (x) => /\bratiocell\b/.test(x.className)).length,
    metricDiv: find(root, (x) => x.tagName === 'DIV' && /small-text/.test(x.className) && /held-out|offline check/.test(text(x))).length,
    ellipTitles: cellsOf('ellip').every((td) => !text(td) || find(td, (x) => !!x.attrs.title).length > 0 || !!td.attrs.title), tds: tds.length };

  // ------------------------------------------------------------------------------------------------ 4. a model page without offline evaluation says it once
  const noOff = ['runB-10k', 'runC-smoke', 'modelX', 'modelY', 'modelZ', 'runA-10k'];
  R.offline = {};
  for (const id of noOff) {
    root = await go('#/model/' + encodeURIComponent(id)); await settle();
    R.offline[id] = { tile: !!byId(root, 'st-offline'), section: text(root).includes('No offline evaluation for this model'), tiles: !!byId(root, 'ds-stat-tiles'), headline: !!find(root, (x) => /\bratio/.test(x.className || '')).length };
  }
  return R;
};
