/* VLA hub: "Run with the terminal script" card of the Robot page (#/robot?model=<id>).
   The hub is a launcher and a terminal window for the colleague's tested script (gr00t_real_infer.py): it shows the exact command a person
   would type, starts it, shows its output live and offers buttons for the keys the script reads (Enter, n, q) and for Ctrl+C.
   None of the hub's replay guards are in this path: the script's own checks are all there is.

   Data: POST /api/robot/action script_run_preview | script_run_start | script_run_key | script_run_stop | script_run_history; the run state
   and the incremental output come with the Robot page's own status poll (GET /api/robot?script_since=<offset>, key script_run), so there is ONE
   poll and ONE heartbeat.  When the server does not know the new API (404) the card does not appear.  Text from the script is only ever put
   into text nodes. */
(function () {
  'use strict';
  const VH = window.VH;
  const h = VH.h;
  const FORM_KEY = 'vla_hub_script_run_form';
  const NAME_FIELDS = [
    ['joint_states_topic', 'Joint states topic', '--joint-states-topic'],
    ['arm_prefix', 'Arm prefix of the joint names', '--arm-prefix'],
    ['head_topic', 'Head camera topic', '--head-topic'],
    ['wrist_topic', 'Wrist camera topic', '--wrist-topic'],
    ['controller', 'Trajectory controller (action)', '--controller'],
  ];
  // the arm the script will drive is the preview's resolved one (the arm in the spec digest); unknown: "the REAL arm", never a guess
  const pvArmWord = (pv) => (pv && (pv.arm === 'arm_left' || pv.arm === 'arm_right')) ? pv.arm.slice(4) : '';
  const realSentence = (pv) => 'This moves the REAL ' + (pvArmWord(pv) ? pvArmWord(pv) + ' ' : '') + 'arm. Keep the E-stop within reach.';
  // the one line of the confirmation card that says which inference server is behind the run
  function serverLine(pv) {
    const s = (pv && pv.server) || {};
    const unk = (v) => (v === null || v === undefined || v === '') ? 'unknown' : String(v);
    const where = s.outside === true ? 'started outside the hub' : s.outside === false ? 'hub' : 'unknown';
    return 'Inference server: ' + unk(s.model) + ' \u00b7 ' + ((s.step === null || s.step === undefined) ? 'checkpoint unknown' : 'checkpoint-' + s.step) + ' \u00b7 ' + where + ' \u00b7 port ' + unk(s.port) + (s.stub ? ' \u00b7 STUB policy' : '');
  }
  const ACK_TEXT = 'I am at the robot with the E-stop within reach';
  const END_WORDS = { finished: 'ok', stopped: 'info', failed: 'bad', killed: 'bad', terminated: 'bad', signal: 'bad', failed_to_start: 'bad' };

  const POSE_LABELS = ['j1', 'j2', 'j3', 'j4', 'j5', 'j6'];
  // plain words for the options of a run (the form's summary, the history table and the run view)
  function optionsText(x) {
    const o = x.options || {};
    const parts = [];
    if (Array.isArray(x.flaps) && x.flaps.length) parts.push('flaps ' + x.flaps.join(', '));
    if (o.speed_scale != null) parts.push('speed ' + o.speed_scale);
    if (o.go_start === true) parts.push(Array.isArray(o.start_pose) ? 'go to start pose [' + o.start_pose.join(', ') + ']' : 'go to the training start pose');
    else if (o.go_start === false) parts.push('no start pose move');
    if (o.max_steps != null) parts.push('step limit ' + o.max_steps);
    if (x.script && (x.script.label || x.script.name)) parts.push('script ' + (x.script.label || x.script.name) + (x.script.sha256 ? ' (' + String(x.script.sha256).slice(0, 12) + ')' : ''));
    return parts.join('; ');
  }
  VH.scriptRunOptionsText = optionsText;

  const state = { active: false, since: 0, runId: null, last: null };           // read by robot.js to build the status query
  VH.scriptRun = {
    params() { return state.active ? { script_since: state.since } : null; },
    state,
  };

  function actionOf(a, extra) { return VH.post('/api/robot/action', Object.assign({ action: a }, extra || {})); }
  const armWord = (arm) => String(arm || 'arm_right').replace(/^arm_/, '');
  const stateWord = (st) => ({ idle: 'no run', running: 'running', stopping: 'stopping (Ctrl+C was sent)', finished: 'finished' }[st] || st);

  const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  const pad2 = (n) => String(n).padStart(2, '0');
  // "16 Nov 16:52" from an ISO time (local, no zone); the text itself when it is not one
  function shortWhen(iso) {
    const m = /^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2})/.exec(String(iso || ''));
    return m ? parseInt(m[3], 10) + ' ' + MONTHS[parseInt(m[2], 10) - 1] + ' ' + m[4] + ':' + m[5] : String(iso || '');
  }
  VH.shortWhen = shortWhen;
  const OUTCOME_BTNS = [['success', 'Success'], ['partial', 'Partial'], ['fail', 'Fail']];

  // "Results so far" of a model (script_tally of the catalog): flap, worked, partly, failed, not rated.  Used by the script card and the Runs page.
  VH.scriptTally = function (t, modelId) {
    const box = h('div', { class: 'sr-tally', id: 'sr-tally' });
    if (!t) return box;
    box.appendChild(h('h4', null, 'Results so far'));
    if (!t.moved) {
      box.appendChild(h('p', { class: 'muted small-text', id: 'sr-tally-none' }, 'No script run of this model that moved the arm is on the Runs page yet.' + (t.observe_only ? ' Runs that only observed: ' + t.observe_only + '.' : '')));
    } else {
      const cell = (v, cls) => h('td', { class: 'num ' + (cls || '') }, String(v));
      const rows = (t.flaps || []).map((f) => h('tr', { dataset: { flap: f.flap === null ? '' : f.flap } }, h('th', { scope: 'row' }, f.flap === null ? 'no flap' : String(f.flap).split(',').join(', ')),
        cell(f.success, 'outcome-success'), cell(f.partial, 'outcome-partial'), cell(f.fail, 'outcome-fail'), cell(f.not_rated, 'outcome-unknown')));
      const tt = t.totals || {};
      if (rows.length > 1) rows.push(h('tr', { class: 'sr-tally-total', dataset: { flap: '*' } }, h('th', { scope: 'row' }, 'all'), cell(tt.success, 'outcome-success'), cell(tt.partial, 'outcome-partial'), cell(tt.fail, 'outcome-fail'), cell(tt.not_rated, 'outcome-unknown')));
      box.appendChild(h('table', { class: 'data', id: 'sr-tally-table' }, h('thead', null, h('tr', null, ['Flap', 'Success', 'Partial', 'Fail', 'Not rated'].map((x) => h('th', { scope: 'col' }, x)))), h('tbody', null, rows)));
      box.appendChild(h('p', { class: 'muted small-text', id: 'sr-tally-note' }, 'Runs that moved the arm (--execute)' + (t.observe_only ? '; ' + t.observe_only + ' run(s) that only observed are not counted' : '') + '.'
        + (t.guessed_link ? ' ' + t.guessed_link + ' of them are linked to this model only by a guess from --model-type.' : '')));
    }
    if (modelId) box.appendChild(h('p', { class: 'small-text' }, VH.link('All runs of this model', '#/runs?model=' + VH.enc(modelId), { id: 'sr-tally-link' })));
    return box;
  };

  // The card.  hooks: { data: () => last GET /api/robot document }.  Returns null when the new API is not there (old server).
  VH.scriptRun.card = async function (ctx, modelId, hooks) {
    let saved = {};
    try { saved = JSON.parse(sessionStorage.getItem(FORM_KEY + ':' + modelId) || '{}') || {}; } catch (e) { saved = {}; }
    const sessionHas = Object.keys(saved).length > 0;                  // this tab has unsent edits of this form: they win over everything else
    const ui = { target: saved.target || 'mock', mode: saved.mode || 'test', flaps: Array.isArray(saved.flaps) ? saved.flaps : ['LidFront'], speed: saved.speed || '',
      names: saved.names && typeof saved.names === 'object' ? saved.names : {}, ros: saved.ros && typeof saved.ros === 'object' ? saved.ros : {}, pv: null, pvErr: null,
      bag: typeof saved.bag === 'boolean' ? saved.bag : null, rosAutoTried: false,
      typed: Array.isArray(saved.typed) ? Object.fromEntries(saved.typed.filter((k) => typeof k === 'string').map((k) => [k, true])) : {},       // names the operator typed in THIS tab: detection never overwrites them
      det: { key: null, loading: false, data: null, notes: [], shown: {}, seq: 0, timer: null },
      goStart: saved.goStart !== false, maxSteps: saved.maxSteps ? String(saved.maxSteps) : '', pose: Array.isArray(saved.pose) && saved.pose.length === 6 ? saved.pose.map(String) : ['', '', '', '', '', ''],
      confirming: false, ack: false, busy: false, msg: null, history: [], last: null, remembered: null, fresh: 0, previewKey: '', pvSpec: null, pvSeq: 0, pvLoud: false, confirmKey: '', confirmDigest: '', confirmSpec: null, stopped: false, timer: null, debounce: null };
    const save = () => { try { sessionStorage.setItem(FORM_KEY + ':' + modelId, JSON.stringify({ target: ui.target, mode: ui.mode, flaps: ui.flaps, speed: ui.speed, names: ui.names, ros: ui.ros, goStart: ui.goStart, maxSteps: ui.maxSteps, pose: ui.pose, bag: ui.bag, typed: Object.keys(ui.typed) })); } catch (e) { /* storage blocked */ } };

    // the six start-pose inputs: all empty (training start pose), all six numbers, or a mistake (the Start button waits)
    function poseValues() {
      const raw = ui.pose.map((v) => String(v).trim());
      if (raw.every((v) => v === '')) return { ok: true, values: null };
      const nums = raw.map((v) => (v === '' ? NaN : Number(v)));
      if (nums.some((n) => !Number.isFinite(n))) return { ok: false, values: null, why: 'The start pose needs all six joint angles as numbers (rad), or none of them.' };
      return { ok: true, values: nums };
    }
    function maxStepsProblem() {
      const t = String(ui.maxSteps).trim();
      if (t === '') return null;
      const r = (ui.pv && ui.pv.profile && ui.pv.profile.max_steps_range) || [1, 20000];
      if (!/^\d+$/.test(t) || parseInt(t, 10) < r[0] || parseInt(t, 10) > r[1]) return 'The step limit must be a whole number from ' + r[0] + ' to ' + r[1] + '.';
      return null;
    }

    // the bag box: the operator's own choice (kept per model) or, when they have not touched it, ticked for a mode that moves the arm on a real target
    function bagOn() {
      if (typeof ui.bag === 'boolean') return ui.bag;
      const m = ui.pv && ui.pv.profile ? ui.pv.profile.modes.find((x) => x.id === ui.mode) : null;
      return !!(m && m.moves && ui.target !== 'mock');
    }
    const rosSet = () => (ui.ros.domain_id !== undefined && ui.ros.domain_id !== '' && ui.ros.domain_id !== null) || (ui.ros.localhost_only !== undefined && ui.ros.localhost_only !== '' && ui.ros.localhost_only !== null);
    // A real target whose two ROS fields the operator has not set in this session: when exactly one detected stack is not on a mock target's domain, its values are used
    function rosAuto() {
      const pv = ui.pv;
      if (ui.target === 'mock' || rosSet() || !pv) return null;
      const mockDoms = ((pv.targets || []).filter((t) => t.kind === 'mock')).map((t) => Number(t.ros_domain_id));
      const stacks = (pv.stacks || []).map((x) => ({ pid: x.pid, domain: x.ros_domain_id === null || x.ros_domain_id === '' ? 0 : parseInt(x.ros_domain_id, 10), loc: x.ros_localhost_only === '1' ? 1 : 0 }))
        .filter((x) => Number.isInteger(x.domain) && !mockDoms.includes(x.domain));
      return stacks.length === 1 ? stacks[0] : null;
    }

    // the ROS values last used on this (real) target, when valid
    function lastRos() {
      const t = ui.last && ui.last.targets && ui.last.targets[ui.target];
      const r = t && t.ros;
      if (!r || !Number.isInteger(r.domain_id) || r.domain_id < 0 || r.domain_id > 232 || (r.localhost_only !== 0 && r.localhost_only !== 1)) return null;
      return { domain: r.domain_id, loc: r.localhost_only, saved_iso: t.saved_iso };
    }
    // where the ROS values of a real target come from: what the operator set here > exactly one running stack > the last run on this target > the config default
    function rosSource() {
      if (rosSet()) return { kind: 'set' };
      const a = rosAuto();
      if (a) return { kind: 'stack', domain: a.domain, loc: a.loc, pid: a.pid };
      const l = lastRos();
      if (l) return { kind: 'last', domain: l.domain, loc: l.loc, saved_iso: l.saved_iso };
      return { kind: 'default' };
    }

    function specNow() {
      const sp = { model_id: modelId, target: ui.target, mode: ui.mode, record_bag: bagOn() };
      const pv = ui.pv;
      if (pv && pv.profile && pv.profile.flaps) sp.flaps = ui.flaps.length ? ui.flaps : ['LidFront'];
      const mode = pv && pv.profile ? pv.profile.modes.find((m) => m.id === ui.mode) : null;
      if (ui.speed && mode && mode.speed) sp.speed = parseFloat(ui.speed);
      if (mode && mode.go_start) sp.go_start = !!ui.goStart;
      if (!maxStepsProblem() && String(ui.maxSteps).trim() !== '') sp.max_steps = parseInt(ui.maxSteps, 10);
      const pose = poseValues();
      if (pose.ok && pose.values && pv && pv.profile && pv.profile.start_pose && mode && mode.go_start && ui.goStart) sp.start_pose = pose.values;
      if (ui.target !== 'mock') {
        const names = {};
        for (const [k] of NAME_FIELDS) if (nameSet(k)) names[k] = ui.names[k];
        if (Object.keys(names).length) sp.names = names;
        const ros = {};
        const auto = rosAuto();
        const lastR = auto ? null : (rosSet() ? null : lastRos());
        if (auto) { ros.domain_id = auto.domain; ros.localhost_only = auto.loc; }
        else if (lastR) { ros.domain_id = lastR.domain; ros.localhost_only = lastR.loc; }
        if (ui.ros.domain_id !== undefined && ui.ros.domain_id !== '' && ui.ros.domain_id !== null) ros.domain_id = parseInt(ui.ros.domain_id, 10);
        if (ui.ros.localhost_only !== undefined && ui.ros.localhost_only !== '' && ui.ros.localhost_only !== null) ros.localhost_only = parseInt(ui.ros.localhost_only, 10);
        if (Object.keys(ros).length) sp.ros = ros;
      }
      return sp;
    }

    const tallyBox = h('div', { id: 'sr-tally-box' });
    const rememberedBox = h('div', { id: 'sr-remembered-box' });
    const endBox = h('div', { id: 'sr-end' });
    const card = h('div', { class: 'card', id: 'script-run-card' }, rememberedBox);
    const intro = h('p', { class: 'muted', id: 'sr-intro' }, 'No hub replay checks here, only the script\'s own. Keep the E-stop within reach. ',
      VH.help('Starts the colleague\'s tested script (gr00t_real_infer.py) exactly as you would type it in a terminal; the page only saves the typing. None of the replay checks of this hub are in this path: the script\'s own checks are all there is.'));
    const formBox = h('div', { id: 'sr-form' });
    const runBox = h('div', { id: 'sr-run', hidden: true });
    const histBox = h('div', { id: 'sr-history' });
    const msgBox = h('div', { id: 'sr-msg' });
    card.appendChild(intro);
    card.appendChild(formBox);
    card.appendChild(msgBox);
    card.appendChild(runBox);
    card.appendChild(tallyBox);
    card.appendChild(histBox);

    // ------------------------------------------------------------------------------------------------ first preview decides whether the card exists
    const spec0 = specNow();
    const r0 = await actionOf('script_run_preview', { spec: spec0 });
    if (!r0.ok && (r0.status === 404 || r0.status === 0 || r0.status === 400)) return null;           // an old server, or this model has no profile: no card
    if (r0.ok && !(r0.data && r0.data.profile)) return null;                                       // not the answer of this API: no card
    if (r0.ok) { ui.pv = r0.data; ui.pvSpec = spec0; ui.previewKey = JSON.stringify(spec0); }
    else ui.pvErr = r0.message;
    if (r0.ok && JSON.stringify(specNow()) !== ui.previewKey) setTimeout(() => { if (!ui.stopped && !ctx.gone) refreshPreview(); }, 0);       // the profile changed the spec (mode options): preview that one

    const dataOf = () => (hooks && hooks.data ? hooks.data() : null) || {};
    const isController = () => !!(dataOf().control && dataOf().control.is_controller);
    const srOf = () => dataOf().script_run || state.last || {};
    const running = () => ['running', 'stopping'].includes((srOf() || {}).state);

    // ------------------------------------------------------------------------------------------------ form
    let consoleNode = null, consoleText = null, stateLine = null, keyBtns = {}, stopBtn = null, runInfo = null, resultBox = null, lastRunShown = null;
    function mockTarget() { return ui.target === 'mock'; }
    function selectedMode() { return ui.pv && ui.pv.profile ? ui.pv.profile.modes.find((m) => m.id === ui.mode) : null; }

    // A preview is FRESH only when it was made for exactly what the form says now and no newer request is out.  Start (and the confirmation's Start)
    // wait for it; the server then checks the digest of this preview against what it is about to run.
    function previewFresh() { return !ui.pvLoud && !!ui.pv && !ui.pvErr && !!ui.pvSpec && ui.previewKey === JSON.stringify(specNow()); }
    async function refreshPreview() {
      const sent = specNow();
      const key = JSON.stringify(sent);
      const seq = ++ui.pvSeq;
      // a repeat of the preview the form already holds (the 8 s idle refresh) does not make the form wait; any other request does until its answer is in
      ui.pvLoud = !(ui.pv && !ui.pvErr && ui.pvSpec && ui.previewKey === key);
      if (ui.pvLoud) renderForm();
      const r = await actionOf('script_run_preview', { spec: sent });
      if (ui.stopped || ctx.gone) return;
      if (seq !== ui.pvSeq) return;                                      // an older answer that came late: the newest request decides
      ui.pvLoud = false;
      if (r.ok) { ui.pv = r.data; ui.pvErr = null; ui.pvSpec = sent; }
      else { ui.pvErr = r.message; ui.pvSpec = null; if (!ui.pv) ui.pv = null; }
      ui.previewKey = key;
      renderForm();
      if (!ui.rosAutoTried && JSON.stringify(specNow()) !== key) { ui.rosAutoTried = true; refreshPreview(); } else if (JSON.stringify(specNow()) === key) ui.rosAutoTried = false;
      scheduleDetect();
    }
    function changed() { ui.confirming = false; ui.ack = false; save(); clearTimeout(ui.debounce); ui.debounce = setTimeout(refreshPreview, 150); scheduleDetect(); renderForm(); }

    // ---- names on the robot: a read-only look at the ROS graph (script_names_detect).  Only when the card is shown for a real target, when the ROS values
    // change (debounced 1 s) and by the button; never from the status poll.  It is advice: a found value goes into a field only when this tab has not typed in it.
    const NAME_LABEL = { joint_states_topic: 'joint states topic', arm_prefix: 'arm prefix', head_topic: 'head topic', wrist_topic: 'wrist topic', controller: 'controller' };
    const TAG_TEXT = { found: 'found on the robot', choose: 'choose one', missing: 'not on the robot' };
    function rosEff() {
      const sp = specNow();
      const tr = (ui.pv && ui.pv.target_ros) || {};
      const r = sp.ros || {};
      const dom = r.domain_id !== undefined ? r.domain_id : tr.ros_domain_id;
      const loc = r.localhost_only !== undefined ? r.localhost_only : tr.ros_localhost_only;
      if (!Number.isInteger(dom) || dom < 0 || dom > 232 || (loc !== 0 && loc !== 1)) return null;
      return { dom, loc };
    }
    // the arm prefix may be empty on purpose (joints named joint1..joint6): a cleared field is a typed value, never the default
    function nameSet(k) { return typeof ui.names[k] === 'string' && (ui.names[k] !== '' || k === 'arm_prefix'); }
    function nameNow(k) { const d = (ui.pv && ui.pv.defaults) || {}; return nameSet(k) ? ui.names[k] : (d[k] || ''); }
    function scheduleDetect() {
      clearTimeout(ui.det.timer);
      if (ui.target === 'mock' || ui.stopped || ctx.gone) return;
      ui.det.timer = setTimeout(() => detect(false), 1000);
    }
    function applyDetection() {
      const dt = ui.det;
      dt.notes = [];
      const f = dt.data && !dt.data.error ? dt.data.fields : null;
      if (!f) return;
      for (const [k] of NAME_FIELDS) {
        const x = f[k];
        if (!x) continue;
        dt.shown[k] = nameNow(k);
        if (x.state === 'found' && x.changed && !ui.typed[k] && nameNow(k) === x.asked) {
          ui.names[k] = x.value; dt.shown[k] = x.value;
          dt.notes.push(NAME_LABEL[k] + ' changed to ' + (x.value === '' ? '(empty: no prefix)' : x.value) + ': ' + (ui.remembered ? 'the remembered one' : 'the one in the field') + ' is not on the robot');
        }
      }
      save();
    }
    async function detect(force) {
      const dt = ui.det;
      if (ui.target === 'mock' || !ui.pv || ui.stopped || ctx.gone || running()) return;
      const e = rosEff();
      if (!e) return;
      const key = ui.target + '|' + e.dom + '|' + e.loc;
      if (!force && dt.key === key && (dt.data || dt.loading)) return;
      if (dt.key !== key) { dt.data = null; dt.notes = []; dt.shown = {}; }
      dt.key = key; dt.loading = true; dt.domain = e.dom;
      const seq = ++dt.seq;
      renderForm();
      const names = {};
      for (const [k] of NAME_FIELDS) { const v = nameNow(k); if (v || k === 'arm_prefix') names[k] = v; }
      const r = await actionOf('script_names_detect', { target: ui.target, domain_id: e.dom, localhost_only: e.loc, model_id: modelId, names, force: !!force });
      if (seq !== dt.seq || ui.stopped || ctx.gone) return;
      dt.loading = false;
      dt.data = r.ok ? r.data : { error: r.message || 'refused', domain_id: e.dom, localhost_only: e.loc, fields: {} };
      applyDetection();
      renderForm();
      refreshPreview();                                        // the preview now carries the "names on the robot" check (and the digest of it)
    }
    // what a tag says for a field now: null when the field no longer holds the value that was judged
    function tagOf(k) {
      const dt = ui.det;
      const x = dt.data && !dt.data.error && dt.data.fields ? dt.data.fields[k] : null;
      if (!x) return null;
      const cur = nameNow(k);
      if (x.chose !== undefined && cur === x.chose) return { state: 'found', reason: 'you chose it from the candidates' };
      if (cur !== dt.shown[k]) return null;
      if (x.state === 'found' && x.changed && cur !== x.value) return { state: 'missing', reason: x.reason };      // typed value: kept, shown as not on the robot
      return { state: x.state, reason: x.reason };
    }
    function detectLine() {
      const dt = ui.det;
      const kids = [];
      if (dt.loading) kids.push(h('span', { id: 'sr-detect-state', class: 'muted small-text', dataset: { state: 'loading' } }, 'Looking at the ROS graph of domain ' + dt.domain + ' ...'));
      else if (dt.data && dt.data.error) kids.push(h('span', { id: 'sr-detect-state', class: 'sr-warn', dataset: { state: 'error' } }, 'Could not look: ' + dt.data.error));
      else if (dt.data) {
        const when = dt.data.checked_iso && !isNaN(Date.parse(dt.data.checked_iso)) ? String(dt.data.checked_iso).slice(11, 19) : '';
        if (Number.isInteger(dt.data.domain_id) && when) kids.push(h('span', { id: 'sr-detect-state', class: 'muted small-text', dataset: { state: 'ok' } }, 'Names checked on domain ' + dt.data.domain_id + ' at ' + when + '.'));
        else kids.push(h('span', { id: 'sr-detect-state', class: 'muted small-text', dataset: { state: 'unknown' } }, 'Names checked (no time reported).'));
      }
      for (const n of dt.notes) kids.push(h('div', { class: 'small-text sr-detect-note' }, n + '.'));
      const again = h('button', { type: 'button', id: 'sr-detect-again', disabled: running() || dt.loading }, 'Look again');
      again.addEventListener('click', () => detect(true));
      return h('div', { class: 'row', id: 'sr-detect' }, again, kids);
    }

    function modeButtons() {
      const pv = ui.pv;
      if (!pv || !pv.profile) return h('div', { class: 'muted' }, 'modes not available');
      const wrap = h('div', { class: 'sr-modes', id: 'sr-modes', role: 'group', 'aria-label': 'Mode' });
      for (const m of pv.profile.modes) {
        const b = h('button', { type: 'button', id: 'sr-mode-' + m.id, class: (m.id === ui.mode ? 'sel ' : '') + (m.moves ? 'moves' : ''), dataset: { mode: m.id }, 'aria-pressed': m.id === ui.mode ? 'true' : 'false', disabled: running() },
          m.label, m.moves ? h('span', { class: 'chip warn' }, 'moves the arm') : h('span', { class: 'chip ok' }, 'no movement'));
        b.addEventListener('click', () => { ui.mode = m.id; ui.confirming = false; ui.ack = false; changed(); });
        wrap.appendChild(b);
      }
      return wrap;
    }

    function targetPick() {
      const pv = ui.pv;
      const targets = (pv && pv.targets) || [{ name: 'mock', kind: 'mock' }, { name: 'real', kind: 'real' }];
      const box = h('div', { class: 'targetpick', id: 'sr-targets' });
      for (const t of targets) {
        const inp = h('input', { type: 'radio', name: 'sr-target', value: t.name, id: 'sr-target-' + t.name, checked: t.name === ui.target, disabled: running() });
        inp.addEventListener('change', () => { ui.target = t.name; ui.confirming = false; ui.ack = false; changed(); });
        box.appendChild(h('label', { class: t.name === ui.target ? 'sel' : '' }, inp, t.name + (t.kind === 'real' ? ' (the real robot)' : ' (mock stack)')));
      }
      return box;
    }

    function namesBlock() {
      const pv = ui.pv;
      const d = (pv && pv.defaults) || {};
      const names = (pv && pv.names) || {};
      const box = h('div', { id: 'sr-names', class: 'sr-names' });
      const editable = !mockTarget();
      if (editable) box.appendChild(h('div', { class: 'row' }, h('h4', null, 'Names on this robot'), VH.help('The names the real robot uses (this is what editing the top of run_infer.sh is). Change them only when your robot uses other names.')));
      const fixedRows = [];
      for (const [k, label, flag] of NAME_FIELDS) {
        if (editable) {
          const inp = h('input', { type: 'text', id: 'sr-name-' + k, value: nameNow(k), 'aria-label': label, disabled: running(), spellcheck: 'false' });
          inp.addEventListener('input', () => { ui.names[k] = inp.value; ui.typed[k] = true; changed(); });
          const tg = tagOf(k);
          const tag = tg ? h('span', { class: 'chip ' + (tg.state === 'found' ? 'ok' : 'warn'), id: 'sr-name-tag-' + k, title: tg.reason || '', dataset: { state: tg.state } }, TAG_TEXT[tg.state]) : null;
          const fx = ui.det.data && ui.det.data.fields ? ui.det.data.fields[k] : null;
          let pick = null;
          if (fx && fx.state === 'choose' && (fx.candidates || []).length > 1 && nameNow(k) === ui.det.shown[k] || (fx && fx.chose !== undefined && nameNow(k) === fx.chose)) {
            pick = h('select', { id: 'sr-name-pick-' + k, 'aria-label': 'Choose the ' + label, disabled: running() }, h('option', { value: '' }, 'choose one...'), (fx.candidates || []).map((c) => h('option', { value: c }, c)));
            pick.value = fx.chose !== undefined ? fx.chose : '';
            pick.addEventListener('change', () => {
              if (!pick.value) return;
              fx.chose = pick.value; ui.names[k] = pick.value; ui.typed[k] = true; ui.det.shown[k] = pick.value; changed();
            });
          }
          box.appendChild(h('div', { class: 'row' }, h('label', { title: flag }, label + ' ', inp), tag, pick));
          if (k === 'arm_prefix') box.appendChild(h('p', { class: 'muted small-text', id: 'sr-name-hint-arm_prefix' }, 'Empty = no prefix (joint1 .. joint6)'));
        } else {
          fixedRows.push(h('div', { class: 'row' }, h('span', null, label + ': '), h('code', { id: 'sr-name-' + k }, names[k] || d[k] || '-'), h('code', { class: 'muted' }, flag)));
        }
      }
      if (editable) box.appendChild(detectLine());
      else {
        // the mock target: ONE line; the five fixed names are one click away
        const tr = (pv && pv.target_ros) || {};
        box.appendChild(h('p', { id: 'sr-ros' }, 'Mock stack: fixed names, ROS domain ', h('code', { id: 'sr-ros-domain' }, String(tr.ros_domain_id === undefined ? '-' : tr.ros_domain_id)), ', ',
          h('span', { id: 'sr-ros-local', dataset: { value: String(tr.ros_localhost_only === undefined ? '-' : tr.ros_localhost_only) } }, tr.ros_localhost_only === 0 ? 'not localhost only' : 'localhost only')));
        box.appendChild(VH.fold('sr:names', 'Names', fixedRows, { id: 'sr-names-fold' }));
      }
      return box;
    }

    function rosBlock() {
      const pv = ui.pv;
      const tr = (pv && pv.target_ros) || {};
      if (mockTarget()) return null;                               // the mock target's domain is the one line of the names block
      const box = h('div', { id: 'sr-ros', class: 'sr-names' }, h('div', { class: 'row' }, h('h4', null, 'ROS domain of the run'),
        VH.help('The values must be those of the running stack (a mismatch shows up as no joint states). The real driver can be started and stopped from the Robot page (button "Start the real robot driver").')));
      {
        const auto = rosAuto();
        const src = rosSource();
        const lastR = src.kind === 'last' ? src : null;
        const dom = h('input', { type: 'number', id: 'sr-ros-domain', min: '0', max: '232', step: '1', value: ui.ros.domain_id !== undefined && ui.ros.domain_id !== '' ? ui.ros.domain_id : (auto ? auto.domain : (lastR ? lastR.domain : (tr.ros_domain_id === undefined ? '' : tr.ros_domain_id))), 'aria-label': 'ROS_DOMAIN_ID', disabled: running() });
        const loc = h('select', { id: 'sr-ros-local', 'aria-label': 'ROS_LOCALHOST_ONLY', disabled: running() }, h('option', { value: '0' }, '0 (not localhost only)'), h('option', { value: '1' }, '1 (localhost only)'));
        loc.value = String(ui.ros.localhost_only !== undefined && ui.ros.localhost_only !== '' ? ui.ros.localhost_only : (auto ? auto.loc : (lastR ? lastR.loc : (tr.ros_localhost_only === undefined ? 1 : tr.ros_localhost_only))));
        dom.addEventListener('input', () => { ui.ros.domain_id = dom.value; changed(); });
        loc.addEventListener('change', () => { ui.ros.localhost_only = loc.value; changed(); });
        box.appendChild(h('div', { class: 'row' }, h('label', null, 'ROS_DOMAIN_ID ', dom), h('label', null, 'ROS_LOCALHOST_ONLY ', loc),
          h('span', { class: 'muted small-text', id: 'sr-ros-source', dataset: { source: src.kind } },
            auto && src.kind === 'stack' ? h('span', { id: 'sr-ros-auto' }, 'filled in from the running stack (pid ' + auto.pid + ')')
              : ({ stack: 'from the running stack', last: 'as in the last run on this target (' + shortWhen(src.saved_iso) + ')', default: 'from config/targets.yaml', set: 'as you set them here' }[src.kind]))));
        const stacks = (pv && pv.stacks) || [];
        box.appendChild(VH.fold('sr:stacks', 'Stacks found on this computer (' + stacks.length + ')', h('p', { class: 'small-text', id: 'sr-stacks' }, 'Own user, read-only hint: ',
          stacks.length ? stacks.map((s, i) => {
            const use = h('button', { type: 'button', class: 'sr-stack-use', id: 'sr-stack-use-' + s.pid, disabled: running(), title: 'Only fills the two fields above' }, 'Use');
            use.addEventListener('click', () => { ui.ros.domain_id = s.ros_domain_id === null ? '0' : String(s.ros_domain_id); ui.ros.localhost_only = s.ros_localhost_only === '1' ? '1' : '0'; changed(); });
            return h('span', null, i ? '; ' : '', 'ros2_control_node pid ' + s.pid + ' uses ROS_DOMAIN_ID=' + (s.ros_domain_id === null ? 'not set' : s.ros_domain_id) + ', ROS_LOCALHOST_ONLY=' + (s.ros_localhost_only === null ? 'not set' : s.ros_localhost_only) + ' ', use);
          }) : 'none'), { id: 'sr-stacks-fold' }));
      }
      return box;
    }

    function optionsRow() {
      const pv = ui.pv;
      const kids = [];
      if (pv && pv.profile && pv.profile.flaps) {
        const wrap = h('span', { id: 'sr-flaps', role: 'group', 'aria-label': 'Flaps' }, 'Flaps (in this order): ');
        for (const f of pv.profile.flap_names || ['LidFront', 'LidBack', 'LidRight', 'LidLeft']) {
          const cb = h('input', { type: 'checkbox', id: 'sr-flap-' + f, checked: ui.flaps.includes(f), disabled: running() });
          cb.addEventListener('change', () => { ui.flaps = (pv.profile.flap_names || []).filter((x) => (x === f ? cb.checked : ui.flaps.includes(x))); changed(); });
          wrap.appendChild(h('label', null, cb, ' ' + f + ' '));
        }
        kids.push(wrap);
      }
      const mode = selectedMode();
      if (mode && mode.speed) {
        const sel = h('select', { id: 'sr-speed', 'aria-label': 'Speed', disabled: running() }, h('option', { value: '' }, 'the mode\'s speed'), (pv.profile.speeds || [0.25, 0.5, 1.0]).map((v) => h('option', { value: String(v) }, v === 1 ? '1.0 (full speed)' : String(v))));
        sel.value = ui.speed;
        sel.addEventListener('change', () => { ui.speed = sel.value; changed(); });
        kids.push(h('label', null, 'Speed (--speed-scale) ', sel));
      }
      return kids.length ? h('div', { class: 'row', id: 'sr-options' }, kids) : null;
    }

    // go-start / step limit / start pose / script version
    function runOptionsBlock() {
      const pv = ui.pv;
      const mode = selectedMode();
      if (!pv || !pv.profile || !mode) return null;
      const box = h('div', { id: 'sr-runopts', class: 'sr-names' });
      const o = pv.options || {};
      if (mode.go_start) {
        const cb = h('input', { type: 'checkbox', id: 'sr-gostart', checked: !!ui.goStart, disabled: running() });
        cb.addEventListener('change', () => { ui.goStart = cb.checked; changed(); });
        box.appendChild(h('div', { class: 'row' }, h('label', { title: '--go-start' }, cb, ' Go to the start pose first')));
        if (!ui.goStart) box.appendChild(h('p', { class: 'muted small-text', id: 'sr-gostart-off' }, 'The model starts from where the arm is now. ',
          VH.help('The right and left flaps were trained starting where the previous flap ended, so for those flaps this is often what you want.')));
      }
      const inp = h('input', { type: 'number', id: 'sr-maxsteps', min: String((pv.profile.max_steps_range || [1])[0]), max: String((pv.profile.max_steps_range || [1, 20000])[1]), step: '1', value: ui.maxSteps,
        placeholder: String(o.max_steps != null ? o.max_steps : ''), 'aria-label': 'Step limit', disabled: running() });
      inp.addEventListener('input', () => { ui.maxSteps = inp.value; changed(); });
      const speed = o.speed_scale || 1;
      const steps = o.max_steps != null ? o.max_steps : 0;
      const secs = steps / (pv.profile.steps_per_s || 15) / speed;
      const from = { page: 'set here', 'model profile': 'the model\'s own setting', 'script default': 'the script\'s default' }[o.max_steps_from] || '';
      box.appendChild(h('div', { class: 'row' }, h('label', { title: '--max-steps' }, 'Step limit ', inp),
        h('span', { class: 'muted small-text', id: 'sr-maxsteps-hint', title: steps + ' steps (' + from + ') is about ' + Math.round(secs) + ' s at this speed' + (pv.profile.flaps ? '; the limit is per flap' : '') + '.' },
          steps + ' steps, about ' + Math.round(secs) + ' s' + (pv.profile.flaps ? ' per flap' : ''))));
      const mp = maxStepsProblem();
      if (mp) box.appendChild(h('p', { class: 'sr-warn', id: 'sr-maxsteps-bad' }, mp));
      if (pv.profile.start_pose && mode.go_start && ui.goStart) {
        const row = h('div', { class: 'row', id: 'sr-startpose' }, h('span', null, 'Start pose (rad, empty = the training start pose): '));
        const lim = pv.profile.joint_limits || [];
        for (let i = 0; i < 6; i++) {
          const f = h('input', { type: 'number', id: 'sr-pose-' + (i + 1), step: '0.001', value: ui.pose[i], placeholder: POSE_LABELS[i], 'aria-label': 'Start pose ' + POSE_LABELS[i],
            title: lim[i] ? 'limits ' + lim[i][0] + ' to ' + lim[i][1] : '', disabled: running(), class: 'sr-pose' });
          f.addEventListener('input', () => { ui.pose[i] = f.value; changed(); });
          row.appendChild(f);
        }
        const clr = h('button', { type: 'button', id: 'sr-pose-clear', disabled: running() }, 'Clear');
        clr.addEventListener('click', () => { ui.pose = ['', '', '', '', '', '']; changed(); });
        row.appendChild(clr);
        const le = pv.last_end_pose;
        if (le && Array.isArray(le.q) && le.q.length === 6) {
          const use = h('button', { type: 'button', id: 'sr-pose-last', disabled: running() }, 'Use the end of the last run');
          use.addEventListener('click', () => { ui.pose = le.q.map((v) => String(Math.round(v * 1e5) / 1e5)); changed(); });
          row.appendChild(use);
          row.appendChild(h('span', { class: 'muted small-text', id: 'sr-pose-last-info' }, 'last run ' + (le.run_id || '') + (le.ended_iso ? ', ended ' + VH.when(le.ended_iso) : '')));
        }
        box.appendChild(row);
        const pr = poseValues();
        if (!pr.ok) box.appendChild(h('p', { class: 'sr-warn', id: 'sr-pose-bad' }, pr.why));
      }
      const sc = pv.script;
      if (sc) {
        box.appendChild(h('p', { class: 'small-text', id: 'sr-script', title: (sc.label || sc.name) + ' (sha256 ' + String(sc.sha256 || '').slice(0, 12) + ')' }, 'Script version: ', h('strong', null, sc.name || sc.label)));
      }
      return box;
    }

    function bagBlock() {
      const pv = ui.pv;
      const bg = (pv && pv.bag) || {};
      const box = h('div', { id: 'sr-bag', class: 'sr-names' });
      const cb = h('input', { type: 'checkbox', id: 'sr-bag-on', checked: bagOn(), disabled: running() });
      cb.addEventListener('change', () => { ui.bag = cb.checked; changed(); });
      box.appendChild(h('div', { class: 'row' }, h('label', null, cb, ' Record a bag of the run (joint states, drive status, both cameras)')));
      if (bagOn() && (bg.topics || []).length) {
        box.appendChild(VH.fold('sr:bag', 'Bag details', h('p', { class: 'small-text', id: 'sr-bag-topics' }, 'Topics: ', h('code', null, bg.topics.join(', ')), '. Folder: ', h('code', null, bg.dir || ''),
          '. It starts just before the script and stops when the script has ended; if it cannot record, the run goes on and says so.'), { id: 'sr-bag-fold' }));
      } else if (!bagOn()) box.appendChild(h('p', { class: 'muted small-text', id: 'sr-bag-off' }, 'No bag is recorded. ', VH.help('A bag of a few minutes with two cameras is several GB.')));
      return box;
    }
    const fmtBytes = (n) => (VH.isNum(n) ? (n >= 1e9 ? (n / 1e9).toFixed(2) + ' GB' : (n / 1e6).toFixed(1) + ' MB') : null);
    function bagLine(b) {
      if (!b) return null;
      const cls = { recording: 'run', saved: 'ok', failed: 'bad', 'not started': 'bad' }[b.state] || 'unk';
      const topics = (b.topic_counts || b.topics || []).filter((t) => t && t.name).map((t) => t.name + (t.count != null ? ' (' + t.count + ')' : '')).join(', ');
      return h('div', { id: 'sr-bag-state', class: 'sr-bagline' }, h('span', { class: 'chip ' + cls }, 'bag: ' + b.state), ' ',
        [fmtBytes(b.size_bytes), VH.isNum(b.duration_s) ? VH.dur(b.duration_s) : null, topics ? 'topics: ' + topics : null].filter(Boolean).join(', '),
        b.problem ? h('div', { class: 'sr-warn', id: 'sr-bag-problem' }, b.problem) : null, b.dir ? h('div', { class: 'muted small-text' }, 'Folder: ', h('code', null, b.dir)) : null);
    }

    function firstMotionText() {
      const o = (ui.pv && ui.pv.options) || {};
      const secs = (ui.pv && ui.pv.profile && ui.pv.profile.start_pose_move_s) || 8;
      if (o.first_motion === 'start_pose') return 'The first motion: moves to this start pose: [' + (o.start_pose || []).join(', ') + '] in ' + secs + ' s.';
      if (o.first_motion === 'training_start') return 'The first motion: moves to the training start pose in ' + secs + ' s.';
      return 'The first motion: does not move to a start pose: the model starts from the current pose.';
    }

    // the command is behind "Show command"; the real-motion confirmation shows it in full
    function commandBlock() {
      const pv = ui.pv;
      const line = pv ? pv.command_line : '';
      const pre = h('pre', { class: 'log sr-cmd', id: 'sr-command', tabindex: '0', 'aria-label': 'The command line of the run' }, line || '(no command yet)');
      const copy = h('button', { type: 'button', id: 'sr-copy' }, 'Copy command');
      copy.addEventListener('click', async () => {
        try { await navigator.clipboard.writeText(line); ui.msg = { cls: 'ok', text: 'The command is copied.' }; } catch (e) { ui.msg = { cls: 'warn', text: 'Copy is blocked by the browser: select the command text and copy it.' }; }
        renderMsg();
      });
      return VH.fold('sr:command', 'Show command', [pre, h('div', { class: 'row' }, copy, h('span', { class: 'muted small-text' }, 'The run folder in it is named after the start time.'))], { id: 'sr-command-fold' });
    }

    // checks: every one that is NOT ok is shown in full (blocked, note); the passing ones sit under a fold "N checks ok".
    // Notes (the script version's limitation, the mock camera prerequisite) are listed here as amber lines; they are never counted as ok.
    function checksBlock() {
      const pv = ui.pv;
      const box = h('div', { id: 'sr-checks' });
      const all = (pv && pv.checks) || [];
      const li = (c) => h('li', { class: c.ok ? 'ok' : (c.blocking ? 'bad' : 'warn'), dataset: { check: c.id, ok: c.ok ? '1' : '0' }, title: c.detail || null }, h('span', { class: 'chip ' + (c.ok ? 'ok' : (c.blocking ? 'bad' : 'warn')) }, c.ok ? 'ok' : (c.blocking ? 'blocked' : 'note')), ' ' + c.text);
      const bad = all.filter((c) => !c.ok), good = all.filter((c) => c.ok);
      const ul = h('ul', { class: 'checks', id: 'sr-checks-open' });
      for (const c of bad) ul.appendChild(li(c));
      if (ul.children.length) box.appendChild(ul);
      const stale = !previewFresh();                                                // an old count is never shown as current
      if (good.length) box.appendChild(VH.fold('sr:checks-ok', stale ? 'checks: updating\u2026' : good.length + ' check' + (good.length === 1 ? '' : 's') + ' ok', h('ul', { class: 'checks' + (stale ? ' stale' : ''), id: 'sr-checks-ok' }, good.map(li)), { id: 'sr-checks-ok-fold' }));
      return box;
    }

    async function doStart(confirmed) {
      if (ui.busy) return;
      if (!previewFresh()) { ui.msg = { cls: 'warn', text: 'The preview is being updated: wait a moment, then start.' }; renderMsg(); renderForm(); return; }
      // what the operator saw, taken BEFORE any await: the settings and digest captured when the confirmation opened, else the current fresh preview's.
      // The server refuses the start when what it would run differs from this digest.
      const fromCard = !!ui.confirming;
      const spec = fromCard ? ui.confirmSpec : ui.pvSpec;
      const digest = fromCard ? ui.confirmDigest : (ui.pv && ui.pv.spec_digest);
      if (fromCard && (!spec || !digest || (ui.pv && ui.pv.spec_digest) !== digest)) { closeConfirm(); return; }
      ui.busy = true; ui.msg = { cls: 'info', text: 'Starting...' }; renderForm(); renderMsg();
      await VH.ensurePage();
      const r = await actionOf('script_run_start', { spec, confirmed: !!confirmed, expect_digest: digest });
      ui.busy = false; ui.confirming = false; ui.ack = false; ui.confirmDigest = ''; ui.confirmSpec = null;
      if (r.ok) { ui.msg = { cls: 'ok', text: 'Started: ' + (r.data.run_id || '') }; state.active = true; state.since = 0; state.runId = null; if (hooks && hooks.pollSoon) hooks.pollSoon(); }
      else ui.msg = { cls: 'bad', text: 'Not started: ' + r.message };
      renderForm(); renderMsg();
      if (!r.ok && r.status === 409) { clearTimeout(ui.debounce); refreshPreview(); }        // the settings changed under the confirmation: show the current ones
    }
    // the confirmation shows ONE preview; it opens with that preview's digest and settings captured, and closes when either changes
    function openConfirm(kind) {
      ui.confirming = kind; ui.confirmKey = ui.previewKey; ui.ack = false; ui.scrollCard = true;
      ui.confirmDigest = (ui.pv && ui.pv.spec_digest) || ''; ui.confirmSpec = ui.pvSpec;
    }
    function closeConfirm() {
      ui.confirming = false; ui.ack = false; ui.confirmDigest = ''; ui.confirmSpec = null;
      ui.msg = { cls: 'warn', text: 'The settings changed: the confirmation was closed. Review them and start again.' };
      renderMsg(); renderForm();
    }

    // every check that is not ok (a note, or a blocked one that reached the card) in the amber style of the start area
    function cardNotes(pv) {
      const bad = ((pv && pv.checks) || []).filter((c) => !c.ok);
      if (!bad.length) return null;
      return h('ul', { class: 'checks', id: 'sr-confirm-notes' }, bad.map((c) => h('li', { class: c.blocking ? 'bad' : 'warn', dataset: { check: c.id }, title: c.detail || null },
        h('span', { class: 'chip ' + (c.blocking ? 'bad' : 'warn') }, c.blocking ? 'blocked' : 'note'), ' ' + c.text)));
    }

    function confirmCard() {
      const pv = ui.pv;
      const real = !mockTarget();
      const ack = h('input', { type: 'checkbox', id: 'sr-confirm-ack', checked: ui.ack });
      const okNow = !!(pv && pv.ok) && !((pv && pv.checks) || []).some((c) => c.blocking && !c.ok);                                  // a run again whose checks failed can not be started
      const fresh = previewFresh();
      const go = h('button', { type: 'button', class: 'primary', id: 'sr-confirm-start', disabled: !okNow || !fresh || (real ? !ui.ack : false) }, !real ? 'Start' : (((selectedMode() || {}).moves) ? 'Start real arm motion' : 'Start (real robot, no movement)'));
      ack.addEventListener('change', () => { ui.ack = ack.checked; go.disabled = !okNow || !previewFresh() || (real ? !ui.ack : false); });
      go.addEventListener('click', () => doStart(true));
      const cancel = h('button', { type: 'button', id: 'sr-confirm-cancel' }, 'Cancel');
      cancel.addEventListener('click', () => { ui.confirming = false; ui.ack = false; renderForm(); });
      return h('div', { class: 'card sr-confirm' + (real ? ' real' : ''), id: 'sr-confirm', role: 'alertdialog', 'aria-label': 'Confirm the start' },
        h('h4', null, 'Confirm: ' + ((selectedMode() || {}).label || ui.mode)),
        ui.confirming === 'again' ? h('p', { id: 'sr-confirm-again' }, 'The same settings as run ' + (ui.againOf || '') + '. All checks ran again (see the checks above): ' + (okNow ? 'they pass.' : 'at least one is blocking, the run cannot start.')) : null,
        real ? h('p', { class: 'sr-warn', id: 'sr-confirm-real' }, realSentence(pv)) : h('p', { class: 'muted' }, 'The mock target: no real robot is involved.'),
        h('p', null, 'Target: ', h('strong', null, ui.target), ' (' + (pv && pv.env ? 'ROS_DOMAIN_ID=' + pv.env.ROS_DOMAIN_ID + ' ROS_LOCALHOST_ONLY=' + pv.env.ROS_LOCALHOST_ONLY : '') + ')'),
        h('p', { id: 'sr-confirm-motion' }, firstMotionText()),
        h('p', { id: 'sr-confirm-server' }, serverLine(pv)),
        cardNotes(pv),
        bagOn() && pv && pv.bag ? h('p', { id: 'sr-confirm-bag' }, 'A bag is recorded of: ' + (pv.bag.topics || []).join(', ') + '. Folder: ' + pv.bag.dir) : h('p', { class: 'muted', id: 'sr-confirm-bag' }, 'No bag is recorded.'),
        h('pre', { class: 'log sr-cmd', id: 'sr-confirm-command' }, pv ? pv.command_line : ''),
        real ? h('label', { class: 'row' }, ack, ' ' + ACK_TEXT) : null,
        h('div', { class: 'row' }, go, cancel, fresh ? null : h('span', { class: 'muted small-text', id: 'sr-confirm-updating' }, 'Updating the preview\u2026')));
    }

    function renderForm() {
      if (ui.stopped || ctx.gone) return;
      const ae = document.activeElement;
      const aid = ae && formBox.contains && formBox.contains(ae) ? (ae.id || (ae.getAttribute && ae.getAttribute('id'))) : null;       // typing in a field must not lose the focus when the form is rebuilt
      try { renderFormInner(); } finally {
        if (aid) {
          const el = document.getElementById(aid);
          if (el && el.focus) {
            el.focus();
            try { if (el.setSelectionRange && el.type === 'text') el.setSelectionRange(el.value.length, el.value.length); } catch (e) { /* number inputs have no selection */ }
          }
        }
      }
    }
    let rememberedShown = null;
    function renderFormInner() {
      const pv = ui.pv;
      const kids = [];
      if (rememberedShown !== ui.remembered) { rememberedShown = ui.remembered; VH.setChildren(rememberedBox, rememberedLine()); }
      const realNow = !mockTarget();
      // any change of what would be started while the confirmation is open (a field, a detection that filled a name, a new preview) closes it and drops the acknowledgement
      // (a preview that came in after the card opened and changed the digest: the command on the card would no longer be the one confirmed)
      if (ui.confirming && ((ui.confirmKey && ui.confirmKey !== JSON.stringify(specNow())) || (ui.pv && ui.pv.spec_digest || '') !== ui.confirmDigest)) {
        ui.confirming = false; ui.ack = false; ui.confirmDigest = ''; ui.confirmSpec = null;
        ui.msg = { cls: 'warn', text: 'The settings changed: the confirmation was closed. Review them and start again.' }; renderMsg();
      }
      const fresh = previewFresh();
      if (hooks && hooks.onTarget) { try { hooks.onTarget(realNow); } catch (e) { /* the page's cue is a convenience */ } }
      if (realNow) kids.push(h('div', { class: 'sr-real-cue', id: 'sr-real-cue', role: 'status' }, !fresh ? 'Real robot: updating the preview\u2026' : 'Real ' + (pvArmWord(pv) ? pvArmWord(pv) + ' arm' : 'robot') + ': ROS domain ' + (pv && pv.env && pv.env.ROS_DOMAIN_ID !== undefined ? pv.env.ROS_DOMAIN_ID : '?') + ', localhost ' + (pv && pv.env && pv.env.ROS_LOCALHOST_ONLY !== undefined ? pv.env.ROS_LOCALHOST_ONLY : '?')));
      if (ui.pvErr) kids.push(VH.notice('The command cannot be built: ' + ui.pvErr, 'warn'));
      kids.push(h('div', { class: 'row', id: 'sr-target-row' }, h('span', { class: 'big' }, 'Target '), targetPick()));
      kids.push(modeButtons());
      const opts = optionsRow();
      if (opts) kids.push(opts);
      const ro = runOptionsBlock();
      if (ro) kids.push(ro);
      kids.push(bagBlock());
      kids.push(namesBlock());
      const rb = rosBlock();
      if (rb) kids.push(rb);
      const mode = selectedMode();
      const moves = !!(mode && mode.moves);
      const optProblem = (mode && mode.go_start && ui.goStart && pv && pv.profile && pv.profile.start_pose && !poseValues().ok ? poseValues().why : null) || maxStepsProblem();
      const blocked = !pv || !pv.ok || !!optProblem || !!ui.pvErr;
      const canControl = isController();
      // the start area: the effective target and mode, the checks that need a look, then Start and why it waits
      const real = !mockTarget();
      kids.push(h('div', { class: 'sr-start-area', id: 'sr-start-area' },
        h('div', { class: 'row', id: 'sr-start-target' }, h('strong', null, real ? 'Real robot' : 'Mock stack'), h('span', null, '\u00b7'), h('span', null, (mode && mode.label) || ui.mode), h('span', null, '\u00b7'),
          mode ? h('span', { class: 'chip ' + (moves ? 'warn' : 'ok') }, moves ? 'moves the ' + (pvArmWord(pv) ? pvArmWord(pv) + ' ' : '') + 'arm' : 'no movement') : null),
        checksBlock()));
      const start = h('button', { type: 'button', class: 'primary', id: 'sr-start', disabled: blocked || !fresh || running() || ui.busy || !canControl }, real && moves ? 'Review real arm motion' : real ? 'Start (real robot, no movement)' : 'Start');
      start.addEventListener('click', () => {
        if (!previewFresh()) return;
        if (moves && !mockTarget()) { openConfirm(true); renderForm(); }
        else doStart(moves);                                      // a plain Start is enough on the mock target (and for a run that does not move)
      });
      // the reason is not said twice: a blocked check or a warning shown above is pointed to
      const firstProblem = blocked && pv && !optProblem && !ui.pvErr ? (pv.problems || [])[0] : null;
      const shownAbove = !!firstProblem && ((pv.checks || []).some((c) => c.blocking && !c.ok && c.text === firstProblem));
      const why = optProblem ? 'Blocked: see the warning above.' : ui.pvErr ? 'Blocked: see the message above.' : firstProblem ? (shownAbove ? 'Blocked: see above.' : firstProblem) : (!canControl ? 'This page does not control the robot page: use Take control (above) first.' : '');
      const updating = !fresh && !ui.pvErr;
      kids.push(h('div', { class: 'row' }, start, h('span', { class: 'muted small-text', id: 'sr-start-hint', title: optProblem || ui.pvErr || firstProblem || '' }, running() ? 'A script run is active.' : (updating ? 'Updating the preview\u2026' : (why || '')))));
      let cardNew = null;
      if (ui.confirming && ((moves && !mockTarget()) || ui.confirming === 'again')) { cardNew = confirmCard(); kids.push(cardNew); }
      kids.push(commandBlock());
      VH.setChildren(formBox, kids);
      formBox.hidden = false;
      if (cardNew && ui.scrollCard) {                           // the card just opened: bring it below the sticky cue (scroll-margin-top in the css)
        ui.scrollCard = false;
        try { cardNew.scrollIntoView({ block: 'start' }); } catch (e) { /* a convenience */ }
      }
    }

    function renderMsg() { VH.setChildren(msgBox, ui.msg ? VH.notice(ui.msg.text, ui.msg.cls) : null); }

    // ------------------------------------------------------------------------------------------------ the run view (console + keys)
    function buildRunView() {
      consoleText = document.createTextNode('');
      consoleNode = h('pre', { class: 'log sr-console', id: 'sr-console', tabindex: '0', role: 'log', 'aria-label': 'Output of the script' });
      consoleNode.appendChild(consoleText);
      stateLine = h('div', { class: 'row', id: 'sr-state' });
      runInfo = h('div', { id: 'sr-runinfo' });
      resultBox = h('div', { id: 'sr-result' });
      keyBtns = {};
      const mk = (key, label, id, cls) => {
        const b = h('button', { type: 'button', id, class: cls || '', 'data-no-busy': '', dataset: { key } }, label);
        b.addEventListener('click', async () => {
          ui.msg = { cls: 'info', text: 'Sending the key...' }; renderMsg();
          await VH.ensurePage();
          const r = await actionOf('script_run_key', { key });
          ui.msg = r.ok ? null : { cls: 'bad', text: 'Key not sent: ' + r.message };
          renderMsg();
          if (hooks && hooks.pollSoon) hooks.pollSoon();
        });
        keyBtns[key] = b;
        return b;
      };
      const row = h('div', { class: 'row', id: 'sr-keys' }, mk('enter', 'Enter (continue)', 'sr-key-enter'), mk('n', 'n (next flap)', 'sr-key-n'), mk('q', 'q (stop after this step)', 'sr-key-q'));
      stopBtn = h('button', { type: 'button', class: 'stopbtn', id: 'sr-stop', 'data-no-busy': '' }, 'Stop now (Ctrl+C)');
      stopBtn.addEventListener('click', async () => {
        ui.msg = { cls: 'info', text: 'Stopping...' }; renderMsg();
        const r = await actionOf('script_run_stop');
        ui.msg = r.ok ? { cls: 'info', text: r.data.message } : { cls: 'bad', text: 'Stop failed: ' + r.message + ' - use the physical E-stop.' };
        renderMsg();
        if (hooks && hooks.pollSoon) hooks.pollSoon();
      });
      row.appendChild(stopBtn);
      endRun = null; rate = null; againBtn = null;
      VH.setChildren(runBox, h('h4', null, 'Terminal'), stateLine, runInfo, consoleNode, row, resultBox, endBox);
      VH.setChildren(endBox, null);
    }

    function appendOut(text) {
      if (!consoleNode || !text) return;
      const stick = !(consoleNode.scrollHeight > 0) || consoleNode.scrollTop + consoleNode.clientHeight >= consoleNode.scrollHeight - 12;
      consoleText.data += text;
      if (stick && consoleNode.scrollHeight > 0) consoleNode.scrollTop = consoleNode.scrollHeight;
    }

    function resultView(sr) {
      const kids = [];
      if (sr.state === 'finished') {
        kids.push(h('div', { class: 'row' }, h('span', { class: 'chip ' + (END_WORDS[sr.end_kind] || 'unk'), id: 'sr-end-chip' }, sr.end_kind || 'finished'), h('span', { id: 'sr-ended-by' }, sr.ended_by || ''),
          sr.exit_code != null ? h('span', { class: 'muted' }, 'exit code ' + sr.exit_code) : null));
        kids.push(h('p', { class: 'muted small-text' }, 'Run folder: ', h('code', null, sr.run_dir || ''), ' (command.json, console.log, real_infer_logs/' + (sr.mode === 'test' ? ', snap/' : '') + ')'));
        if (sr.run_id) kids.push(h('p', null, h('a', { href: VH.mediaUrl('script_run', { what: 'console', run: sr.run_id }), target: '_blank', rel: 'noopener', id: 'sr-console-link' }, 'Open console.log')));
      }
      const pv = ui.pv;
      if (sr.state === 'finished' && sr.snap && sr.snap.length) {
        const refs = (pv && pv.guide && pv.guide.refs) || [];
        const pair = (label, snapName, refName) => h('div', { class: 'sr-snap' }, h('h5', null, label),
          h('div', { class: 'sr-snaps' },
            h('figure', null, h('img', { id: 'sr-snap-' + snapName.replace('.png', ''), src: VH.mediaUrl('script_run', { what: 'snap', run: sr.run_id, name: snapName }), alt: 'what the camera sees now: ' + label }), h('figcaption', null, 'now (this run)')),
            refs.includes(refName) ? h('figure', null, h('img', { id: 'sr-ref-' + refName.replace('.jpg', ''), src: VH.mediaUrl('script_run', { what: 'ref', model: modelId, name: refName }), alt: 'training view: ' + label }), h('figcaption', null, 'training start view (the guide)')) : null));
        kids.push(h('div', { id: 'sr-snapshots' }, h('h4', null, 'Camera check: compare with the training view'),
          sr.snap.includes('head.png') ? pair('Head camera', 'head.png', 'train_head_start.jpg') : null,
          sr.snap.includes('wrist_right.png') ? pair('Wrist camera', 'wrist_right.png', 'train_wrist_right_start.jpg') : null));
      }
      if (pv && pv.guide && pv.guide.available) kids.push(h('p', null, h('a', { id: 'sr-guide', href: VH.mediaUrl('script_run', { what: 'guide', model: modelId }), target: '_blank', rel: 'noopener' }, 'Open the guide')));
      return kids;
    }

    function renderRun(sr) {
      if (!sr || !sr.state || sr.state === 'idle') { runBox.hidden = true; lastRunShown = null; return; }
      runBox.hidden = false;
      if (lastRunShown !== sr.run_id || !consoleNode) { buildRunView(); lastRunShown = sr.run_id; }
      const live = ['running', 'stopping'].includes(sr.state);
      const cls = sr.state === 'running' ? 'run' : (sr.state === 'stopping' ? 'warn' : (END_WORDS[sr.end_kind] || 'unk'));
      VH.setChildren(stateLine, h('span', { class: 'chip ' + cls, id: 'sr-state-chip' }, stateWord(sr.state)),
        h('span', { id: 'sr-state-text' }, (sr.mode_label || sr.mode || '') + ' on ' + (sr.target || '') + (sr.moves ? ' (moves the arm)' : '')),
        sr.note && live ? h('span', { class: 'sr-note', id: 'sr-note' }, sr.note) : null);
      VH.setChildren(runInfo, h('p', { class: 'small-text', id: 'sr-run-options' }, 'Options: ' + (optionsText(sr) || '-')), bagLine(sr.bag), h('pre', { class: 'log sr-cmd', id: 'sr-run-command' }, sr.command_line || ''));
      const can = isController();
      const waiting = live && sr.state === 'running' && !!sr.prompt;
      keyBtns.enter.disabled = !(live && sr.state === 'running' && can);
      keyBtns.n.disabled = !(live && sr.state === 'running' && can);
      keyBtns.q.disabled = !(live && sr.state === 'running' && can);
      keyBtns.n.hidden = !sr.flaps_model;
      keyBtns.enter.className = waiting ? 'primary waiting' : '';
      keyBtns.enter.setAttribute('aria-label', waiting ? 'Enter (continue): the script is waiting for it' : 'Enter (continue)');
      stopBtn.disabled = !live;
      VH.setChildren(resultBox, resultView(sr));
      renderEnd(sr);
    }

    // ------------------------------------------------------------------------------------------------ remembered settings, "Use these settings", "Run again"
    const blankPose = () => ['', '', '', '', '', ''];
    // A spec (the last run's, a past run's) against the CURRENT profile: { vals: form values (a field that does not fit gets its default), problems: [why] }.
    function fitSpec(spec, pv) {
      const out = { vals: { target: 'mock', mode: 'test', flaps: ['LidFront'], speed: '', goStart: true, maxSteps: '', pose: blankPose(), bag: null, names: {}, ros: null }, problems: [] };
      if (!spec || typeof spec !== 'object') { out.problems.push('no settings were recorded for it'); return out; }
      if (spec.model_id !== modelId) { out.problems.push('it is a run of another model (' + spec.model_id + ')'); return out; }
      const prof = pv && pv.profile;
      if (!prof) { out.problems.push('the profile of this model is not loaded'); return out; }
      const v = out.vals;
      const bad = (t) => out.problems.push(t);
      const targets = (pv.targets || []).map((t) => t.name);
      if (targets.includes(spec.target)) v.target = spec.target; else bad('the target "' + spec.target + '" does not exist any more');
      const mode = (prof.modes || []).find((m) => m.id === spec.mode);
      if (mode) v.mode = spec.mode; else bad('the mode "' + spec.mode + '" does not exist any more');
      const m = (prof.modes || []).find((x) => x.id === v.mode) || {};
      if (spec.flaps !== undefined) {
        const names = prof.flap_names || [];
        if (!prof.flaps) bad('this model has no flap choice any more');
        else if (Array.isArray(spec.flaps) && spec.flaps.length && new Set(spec.flaps).size === spec.flaps.length && spec.flaps.every((f) => names.includes(f))) v.flaps = spec.flaps.slice();
        else bad('the flaps (' + (Array.isArray(spec.flaps) ? spec.flaps.join(', ') : '?') + ') are not all flaps of this model');
      }
      if (spec.speed !== undefined && spec.speed !== null) {
        if (m.speed && (prof.speeds || []).includes(Number(spec.speed))) v.speed = String(spec.speed); else bad('the speed ' + spec.speed + ' is not offered for this mode');
      }
      if (spec.go_start !== undefined) {
        if (typeof spec.go_start === 'boolean' && m.go_start) v.goStart = spec.go_start; else bad('the start pose option does not apply to this mode');
      }
      if (spec.max_steps !== undefined) {
        const r = prof.max_steps_range || [1, 20000];
        if (Number.isInteger(spec.max_steps) && spec.max_steps >= r[0] && spec.max_steps <= r[1]) v.maxSteps = String(spec.max_steps); else bad('the step limit ' + spec.max_steps + ' is outside ' + r[0] + '..' + r[1]);
      }
      if (spec.start_pose !== undefined) {
        const lim = prof.joint_limits || [];
        const sp = spec.start_pose;
        if (!(prof.start_pose && m.go_start && v.goStart)) bad('a start pose cannot be used with this script version or mode');
        else if (!(Array.isArray(sp) && sp.length === 6 && sp.every((x, i) => typeof x === 'number' && isFinite(x) && (!lim[i] || (x >= lim[i][0] && x <= lim[i][1]))))) bad('the start pose is not inside the joint limits');
        else v.pose = sp.map(String);
      }
      if (typeof spec.record_bag === 'boolean') v.bag = spec.record_bag === !!(m.moves && v.target !== 'mock') ? null : spec.record_bag;       // the automatic choice stays automatic
      if (v.target !== 'mock') {
        if (spec.names && typeof spec.names === 'object') for (const [k] of NAME_FIELDS) if (typeof spec.names[k] === 'string' && (spec.names[k] !== '' || k === 'arm_prefix')) v.names[k] = spec.names[k];
        const r = spec.ros;
        if (r && Number.isInteger(r.domain_id) && r.domain_id >= 0 && r.domain_id <= 232 && (r.localhost_only === 0 || r.localhost_only === 1)) v.ros = { domain_id: String(r.domain_id), localhost_only: String(r.localhost_only) };
      }
      return out;
    }
    // withRos: the run's own ROS values go into the fields (use / run again); the remembered settings leave the ROS values to rosSource()
    function applyVals(v, withRos) {
      ui.target = v.target; ui.mode = v.mode; ui.flaps = v.flaps; ui.speed = v.speed; ui.goStart = v.goStart; ui.maxSteps = v.maxSteps; ui.pose = v.pose; ui.bag = v.bag; ui.names = v.names; ui.typed = {};
      ui.det.key = null; ui.det.data = null; ui.det.notes = []; ui.det.shown = {};
      ui.ros = withRos && v.ros ? v.ros : {};
      ui.confirming = false; ui.ack = false; ui.rosAutoTried = false;
    }
    function applyRemembered() {
      const m = ui.last && ui.last.model;
      if (!m || !m.spec) return false;
      const fit = fitSpec(m.spec, ui.pv);
      if (fit.problems.length && !(ui.pv && ui.pv.profile)) return false;
      applyVals(fit.vals, false);
      ui.remembered = { saved_iso: m.saved_iso, run_id: m.run_id, dropped: fit.problems };
      return true;
    }
    function storeForgetForm() {
      try { if (sessionStorage.removeItem) sessionStorage.removeItem(FORM_KEY + ':' + modelId); else sessionStorage.setItem(FORM_KEY + ':' + modelId, '{}'); } catch (e) { /* storage blocked */ }
    }
    function backToDefaults() {
      storeForgetForm();
      applyVals(fitSpec({ model_id: modelId, target: 'mock', mode: 'test' }, ui.pv).vals, false);
      ui.remembered = null; ui.msg = null;
      renderMsg(); renderForm(); refreshPreview();
    }
    function rememberedLine() {
      const r = ui.remembered;
      if (!r) return null;
      const back = h('button', { type: 'button', id: 'sr-back-defaults' }, 'Back to the defaults');
      back.addEventListener('click', backToDefaults);
      return h('div', { class: 'sr-remembered', id: 'sr-remembered' }, h('span', { id: 'sr-remembered-text' }, 'Filled in from the last run of this model (' + shortWhen(r.saved_iso) + ').'
        + (r.dropped && r.dropped.length ? ' Not used any more, the default is shown: ' + r.dropped.join('; ') + '.' : '')), ' ', back);
    }
    function useSettings(spec, label) {
      const fit = fitSpec(spec, ui.pv);
      if (fit.problems.length) { ui.msg = { cls: 'bad', text: 'These settings cannot be used: ' + fit.problems.join('; ') + '.' }; renderMsg(); return false; }
      applyVals(fit.vals, true);
      ui.remembered = null;
      ui.msg = { cls: 'ok', text: 'The settings of ' + label + ' are in the form. Nothing was started.' };
      renderMsg(); changed();
      return true;
    }
    // "Run again with the same settings": the form takes the run's spec, ALL checks run again, the card goes to the confirmation step; Start is the click
    async function runAgain(sr) {
      if (running() || ui.busy) return;
      const fit = fitSpec(sr.spec, ui.pv);
      if (fit.problems.length) { ui.msg = { cls: 'bad', text: 'This run cannot be run again as it was: ' + fit.problems.join('; ') + '.' }; renderMsg(); return; }
      applyVals(fit.vals, true);
      ui.remembered = null; ui.msg = null;
      save(); renderMsg();
      clearTimeout(ui.debounce);
      await refreshPreview();
      if (ui.stopped || ctx.gone) return;
      openConfirm('again'); ui.againOf = sr.run_id;
      renderForm();
      const box = document.getElementById('sr-form');
      if (box && box.scrollIntoView) box.scrollIntoView({ block: 'start' });
    }

    function historyRow(x) {
      const cell = (n) => h('td', null, n);
      let useCell;
      if (!x.spec) useCell = h('span', { class: 'muted small-text sr-use-why' }, 'no settings recorded');
      else if (x.spec.model_id !== modelId) useCell = h('span', { class: 'muted small-text sr-use-why' }, 'run of another model');
      else {
        const fit = fitSpec(x.spec, ui.pv);
        if (fit.problems.length) useCell = h('span', { class: 'muted small-text sr-use-why', title: fit.problems.join('; ') }, 'cannot be used: ' + fit.problems.join('; '));
        else {
          const b = h('button', { type: 'button', class: 'sr-use', dataset: { run: x.run_id }, disabled: running() || ui.busy, 'aria-label': 'Use the settings of the run of ' + VH.when(x.started_iso) }, 'Use these settings');
          b.addEventListener('click', () => { useSettings(x.spec, 'run ' + x.run_id); });
          useCell = b;
        }
      }
      const oc = x.outcome && x.outcome !== 'unknown' ? x.outcome : null;
      return h('tr', { dataset: { run: x.run_id } }, h('td', null, VH.when(x.started_iso)), h('td', null, x.model || '-'), h('td', null, x.mode_label || x.mode || '-'), h('td', null, x.target || '-'),
        h('td', { class: 'sr-hist-opts' }, optionsText(x) || '-'),
        h('td', null, x.state === 'finished' ? (x.ended_by || x.end_kind || '-') : (x.state || '-')),
        h('td', { class: 'sr-hist-outcome' }, oc ? h('span', { class: 'outcome-' + oc }, oc) : '-'),
        h('td', { class: 'sr-hist-bag' }, x.bag ? (x.bag.state + (fmtBytes(x.bag.size_bytes) ? ', ' + fmtBytes(x.bag.size_bytes) : '')) : '-'),
        h('td', null, h('a', { href: VH.mediaUrl('script_run', { what: 'console', run: x.run_id }), target: '_blank', rel: 'noopener' }, 'console.log')),
        h('td', null, x.catalog_id ? VH.runLink(x.catalog_id, 'open') : '-'),
        cell(useCell));
    }
    function renderHistory() {
      if (ui.stopped || ctx.gone) return;
      if (!ui.history.length) { VH.setChildren(histBox, h('p', { class: 'muted small-text', id: 'sr-history-empty' }, 'No run was started from the hub for this model yet.')); return; }
      const tbl = h('table', { class: 'data', id: 'sr-history-table' }, h('thead', null, h('tr', null, ['Started', 'Model', 'Mode', 'Target', 'Options', 'How it ended', 'Rated', 'Bag', 'Console', 'Runs page', 'Settings'].map((t) => h('th', null, t)))),
        h('tbody', null, ui.history.map(historyRow)));
      VH.setChildren(histBox, VH.fold('sr:history', 'All script runs of this model (' + ui.history.length + ')', h('div', { class: 'tablewrap' }, tbl), { id: 'sr-history-fold' }));
    }
    // the history call also hands over the remembered settings of this model (one call when the card opens and after a run)
    async function refreshHistory() {
      const r = await actionOf('script_run_history', { model_id: modelId });
      if (!r.ok || ui.stopped || ctx.gone) return false;
      ui.history = r.data.runs || [];
      if (r.data.last_settings && typeof r.data.last_settings === 'object') ui.last = r.data.last_settings;
      renderHistory();
      syncRating();
      return true;
    }

    // ------------------------------------------------------------------------------------------------ results per model (catalog: script_tally)
    async function refreshTally() {
      const r = await VH.loadModels();
      if (!r.ok || ui.stopped || ctx.gone) return;
      const m = (r.data || []).find((x) => x.id === modelId);
      VH.setChildren(tallyBox, m && m.script_tally ? VH.scriptTally(m.script_tally, modelId) : null);
    }

    // ------------------------------------------------------------------------------------------------ rating a run where it ends (same sidecar as the Runs page)
    let endRun = null, againBtn = null, rate = null;
    function syncRating() {
      if (!rate || rate.touched) return;
      const row = ui.history.find((x) => x.run_id === rate.runId);
      if (!row) return;
      rate.outcome = row.outcome || 'unknown';
      if (!rate.noteDirty) { rate.note.value = row.notes || ''; rate.saved = row.notes || ''; }
      paintRating();
    }
    function paintRating() {
      for (const [o, b] of Object.entries(rate.btns)) { const on = rate.outcome === o; b.setAttribute('aria-pressed', on ? 'true' : 'false'); b.className = (on ? 'sel ' : '') + 'sr-rate-btn'; }
    }
    function buildEnd(sr) {
      const cid = sr.catalog_id;
      rate = { runId: sr.run_id, cid, outcome: 'unknown', touched: false, noteDirty: false, saved: '', btns: {} };
      const status = h('span', { class: 'muted small-text', id: 'sr-rate-status', role: 'status', 'aria-live': 'polite' });
      rate.status = status;
      const row = h('div', { class: 'row', id: 'sr-rate-row', role: 'group', 'aria-label': 'How did it go?' });
      for (const [o, label] of OUTCOME_BTNS) {
        const b = h('button', { type: 'button', id: 'sr-rate-' + o, class: 'sr-rate-btn', 'aria-pressed': 'false', dataset: { outcome: o } }, label);
        b.addEventListener('click', async () => {
          const next = rate.outcome === o ? 'unknown' : o;             // a second click on the chosen one clears it
          rate.touched = true;
          const r = await VH.saveSidecar('runs', cid, { outcome: next }, status);
          if (r.ok) {
            rate.outcome = next; paintRating();
            const hr = ui.history.find((x) => x.run_id === sr.run_id); if (hr) hr.outcome = next;
            renderHistory(); refreshTally();
          } else status.setAttribute('role', 'alert');
        });
        rate.btns[o] = b; row.appendChild(b);
      }
      const note = h('input', { type: 'text', id: 'sr-rate-note', maxlength: '4000', placeholder: 'one line: what happened', 'aria-label': 'Note on this run', class: 'sr-rate-note' });
      rate.note = note;
      note.addEventListener('input', () => { rate.noteDirty = true; });
      const saveNote = async () => {
        if (note.value === rate.saved) { rate.noteDirty = false; return; }
        const r = await VH.saveSidecar('runs', cid, { notes: note.value }, status);
        if (r.ok) { rate.saved = note.value; rate.noteDirty = false; const hr = ui.history.find((x) => x.run_id === sr.run_id); if (hr) hr.notes = note.value; } else status.setAttribute('role', 'alert');
      };
      note.addEventListener('keydown', (ev) => { if (ev.key === 'Enter') { ev.preventDefault(); saveNote(); } });
      note.addEventListener('blur', saveNote);
      againBtn = h('button', { type: 'button', id: 'sr-again', class: 'primary' }, 'Run again with the same settings');
      againBtn.addEventListener('click', () => runAgain(state.last || sr));
      VH.setChildren(endBox, h('div', { id: 'sr-rate', class: 'sr-rate' }, h('h4', null, 'How did it go?'), row, h('div', { class: 'row' }, h('label', null, 'Note ', note), status)),
        h('div', { class: 'row' }, againBtn, h('span', { class: 'muted small-text' }, 'Fills the form with this run\'s settings and shows the checks and the confirmation. Nothing starts until you confirm.')));
      paintRating(); syncRating();
    }
    function renderEnd(sr) {
      if (sr.state !== 'finished') { if (endRun) { VH.setChildren(endBox, null); endRun = null; rate = null; againBtn = null; } return; }
      if (endRun !== sr.run_id) {
        if (!sr.catalog_id) { VH.setChildren(endBox, null); return; }
        endRun = sr.run_id; buildEnd(sr);
      }
      if (againBtn) {
        const can = isController() && !running() && !!sr.spec;
        againBtn.disabled = !can;
        againBtn.title = !sr.spec ? 'this run has no recorded settings' : (!isController() ? 'Use Take control first' : '');
      }
    }

    // ------------------------------------------------------------------------------------------------ status from the page's poll
    let prevState = null;
    card.refresh = (d) => {
      if (ui.stopped || ctx.gone || !d) return;
      const sr = d.script_run;
      if (!sr || sr.available === false) { state.active = false; if (sr && sr.problem) ui.pvErr = sr.problem; return; }
      state.active = true;
      state.last = sr;
      if (sr.run_id && sr.run_id !== state.runId) { state.runId = sr.run_id; state.since = 0; if (consoleText) consoleText.data = ''; if (sr.out && sr.out.from !== 0) { renderRun(sr); return; } }
      renderRun(sr);
      if (sr.out && sr.run_id === state.runId) {
        if (sr.out.from !== state.since && !sr.out.reset) { state.since = 0; if (consoleText) consoleText.data = ''; }         // not the continuation of what is shown: ask for the whole output again
        else {
          if (sr.out.reset && sr.out.from > 0) appendOut('\n[older output was dropped from memory; the whole output is in console.log]\n');
          appendOut(sr.out.text);
          state.since = sr.out.to;
        }
      }
      if (prevState !== sr.state) {
        const was = prevState;
        prevState = sr.state;
        if (['running', 'stopping', 'finished'].includes(sr.state) || was) { renderForm(); renderHistory(); }
        if (sr.state === 'finished') { refreshHistory(); refreshPreview(); VH.invalidate(); refreshTally(); }
      }
    };

    ctx.onLeave(() => { ui.stopped = true; clearTimeout(ui.timer); clearTimeout(ui.debounce); clearTimeout(ui.det.timer); state.active = false; });
    function idleRefresh() {
      if (ui.stopped || ctx.gone) return;
      if (!running() && !ui.confirming && !ui.busy) refreshPreview();
      ui.timer = setTimeout(idleRefresh, 8000);
    }
    // the order of the form's values: this tab's unsent edits > the remembered settings of this model > the profile's defaults
    await refreshHistory();
    if (!sessionHas && ui.pv && ui.pv.profile && applyRemembered()) {
      const sp = specNow();
      const r = await actionOf('script_run_preview', { spec: sp });
      if (r.ok && r.data && r.data.profile) { ui.pv = r.data; ui.pvErr = null; ui.pvSpec = sp; ui.previewKey = JSON.stringify(sp); }
      else { applyVals(fitSpec({ model_id: modelId, target: 'mock', mode: 'test' }, ui.pv).vals, false); ui.remembered = null; ui.msg = { cls: 'warn', text: 'The settings of the last run no longer fit (' + (r.message || 'refused') + '): the defaults are shown.' }; }
    }
    renderForm(); renderHistory(); renderMsg();
    refreshTally();
    if (rosAuto() || lastRos()) refreshPreview(); else scheduleDetect();                 // a real target: the preview is asked again with its ROS values (the running stack's, else the last run's)
    ui.timer = setTimeout(idleRefresh, 8000);
    return card;
  };
})();
