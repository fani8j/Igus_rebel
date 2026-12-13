/* VLA hub: Robot replay page (#/robot).  The mock target moves freely; the REAL target moves only after "Enable real motion"
   (hold 1.5 s, every live check OK, this page controls) and every start / confirm then carries the enable epoch.
   Everything shown comes from GET /api/robot (polled at ~2 Hz while this page is open); actions go to POST /api/robot/action,
   the software stop to POST /api/robot/stop.  There is ONE Software stop, in the top bar (app.js); this page only tells the top bar about its job
   (VH.reportRobotJob, below) so that the stop is visible in the same update.  It cancels motion through software; it is not an emergency stop.

   Watchdog contract: while this page controls a REAL job the server stops the job when this page has not polled GET /api/robot
   for more than 5 s (status.page.silence_limit_s).  Hence POLL_MS (500 ms) is well inside the limit, the poll keeps running
   after the operator leaves the Robot page for another page (keepAlive below), and a hidden tab is still inside the limit:
   browsers throttle background timers to about 1 s.  If the page stays hidden long enough for the browser to throttle harder
   (Chrome: once a minute after 5 minutes in the background) the server stops the job: that is the intended behaviour. */
(function () {
  'use strict';
  const VH = window.VH;
  const h = VH.h;
  const POLL_MS = 500;
  const HOLD_MS = 1000;
  const ENABLE_HOLD_MS = 1500;
  const REAL_PLAN_ONLY_LINE = 'Replay on the real robot is plan only (motion is off in config/targets.yaml)';          // said ONCE, inside the Replay tab
  const DEG = 180 / Math.PI;
  // The collision-check sentence depends on the job: a target WITH a collision_check block (every real target) checks the whole approach and
  // replay path before the first confirmation; only a target without that block has no collision check at all.
  const NO_CHECK_TEXT = 'There is NO collision check on the approach or on the replay.';
  const CHECK_COVERAGE_TEXT = 'The collision check covers the planned approach and replay path against the planning scene only; it does not cover the tool tip (no collision geometry), anything missing from the scene, tracking lag, cables, people or the other arm moving after the check.';
  const WARNINGS = [
    'Open loop: the replay follows the recorded joint path; nothing looks at the scene while it moves.',
    null,                                                        // the collision-check sentence (warnTexts)
    'The box (and everything else in the cell) must be where it was during the recording.',
  ];
  const warnTexts = (hasCheck) => WARNINGS.map((w) => (w === null ? (hasCheck ? CHECK_COVERAGE_TEXT : NO_CHECK_TEXT) : w));
  const REPLAY_TITLE_MOCK = 'Replays a recorded episode or run on the target chosen in this tab. Only the mock robot can move in this configuration; the other targets can be planned.';
  const REPLAY_TITLE_REAL = 'Replays a recorded episode or run on the target chosen in this tab. The real target moves only after Enable real motion.';
  const STEP_LABELS = { confirm: '1 Confirm', approach: '2 Start approach', replay: '3 Start replay' };
  const ACTIVE = ['planning', 'awaiting_confirm', 'approach_wait', 'approaching', 'replay_wait', 'replaying'];
  const SIGNAL_HELP = {
    state: 'state = where the arm actually was in the recording.',
    action: 'action = what the operator or policy commanded in the recording.',
    measured: 'measured = where the arm actually was.',
    commanded: 'commanded = what the model asked for.',
  };

  VH.navItems.push({ name: 'robot', label: 'Robot' });
  // entry points on the episode page and the run page (extension slots of those pages)
  // The real target is plan-only in this version (allow_motion false), so a replay started from here can only move the mock arm: the label says so.
  (VH.slotProviders['episode-actions'] = VH.slotProviders['episode-actions'] || []).push((c) =>
    VH.link('Replay on mock robot', '#/robot?dataset=' + VH.enc(c.datasetId) + '&episode=' + c.episode, { class: 'btnlink', id: 'replay-on-robot', title: 'The real robot is plan-only in this version: this replay moves the mock arm.' }));
  (VH.slotProviders['run-actions'] = VH.slotProviders['run-actions'] || []).push((c) => {
    const r = c.run || {};
    const ok = (r.kind === 'rollout' && r.replayable) || (r.kind === 'replay' && r.joint_log);
    if (ok) return VH.link('Replay on mock robot', '#/robot?run=' + VH.enc(c.runId), { class: 'btnlink', id: 'replay-on-robot', title: 'The real robot is plan-only in this version: this replay moves the mock arm.' });
    // no button: one muted line says why
    const why = { rollout: 'This run has fewer than two recorded joint states, so it cannot be replayed.', replay: 'This replay record has no joint log, so it cannot be replayed again.',
      policy: 'A model run has no joint log to replay.', gr00t_real_infer: 'A script run cannot be replayed from the hub.', rosbag: 'A rosbag is only listed here and cannot be replayed.' }[r.kind];
    return why ? h('p', { class: 'muted small-text', id: 'replay-why' }, why) : null;
  });

  const fdeg = (a) => (Array.isArray(a) ? a.map((x) => (VH.isNum(x) ? x.toFixed(1) : '-')).join(', ') : VH.DASH);
  // ---- real-target helpers that do not need the page state
  const isRealT = (t) => !!t && (t.kind === 'real' || (!t.kind && t.name === 'real'));         // an older manager sends no kind: the name tells
  const realOf = (t) => (t && t.status && t.status.real) || null;
  const realOn = (t) => { const r = realOf(t); return !!(r && r.enabled && r.epoch != null); };
  const targetOf = (d, name) => ((d || {}).targets || []).find((t) => t.name === name) || null;
  const jobIsRealIn = (d, job) => !!(job && (job.real === true || isRealT(targetOf(d, job.target))));
  const fmtLim = (x) => (Number.isInteger(x) ? x.toFixed(1) : String(Math.round(x * 100) / 100));
  const speedMaxOf = (t) => (t && VH.isNum(t.speed_max) ? t.speed_max : 1.0);
  const speedDefaultOf = (t) => (t && VH.isNum(t.speed_default) ? t.speed_default : 1.0);
  const mmss = (sec) => { sec = Math.max(0, Math.ceil(sec)); return Math.floor(sec / 60) + ':' + String(sec % 60).padStart(2, '0'); };
  // keep polling GET /api/robot after the operator left the Robot page while this page controls a real job (the server's watchdog)
  let keepTimer = null;
  function stopKeepAlive() { if (keepTimer != null) clearTimeout(keepTimer); keepTimer = null; }
  async function keepLoop() {
    keepTimer = null;
    const r = await VH.get('/api/robot');
    if (r.ok) {
      const d = r.data, j = d.job || {};
      if (!(d.control && d.control.is_controller && ACTIVE.includes(j.state) && jobIsRealIn(d, j))) return;
    }
    keepTimer = setTimeout(keepLoop, 1000);
  }
  const radDeg = (a) => (Array.isArray(a) ? a.map((x) => (VH.isNum(x) ? (x * DEG).toFixed(1) : '-')).join(', ') : VH.DASH);

  // ---------------------------------------------------------------------------------------------- "Run a model" card
  // Loads / unloads the ONE inference server (GET /api/model_server, actions load_model / unload_model).  Nothing here moves the robot.
  const SRV_LABEL = { turbovla: 'TurboVLA', groot: 'GR00T', stub: 'stub policy' };
  function serverProfiles(m) {                                  // the names load_model accepts for a TurboVLA model: its server profiles
    const out = [];
    for (const p of (m && m.inference_profiles) || []) if (p.kind === 'profile' && !out.includes(p.name)) out.push(p.name);
    return out;
  }
  const LOAD_MIN_TEXT = 'Loading a model again takes about 11 minutes.';
  // what a server started outside the hub runs, short: "wp_fast/checkpoint-4000" (the model, or the last two parts of its checkpoint path)
  function foreignShort(f) {
    const ck = (f.identity || {}).checkpoint;
    if (f.model) return f.model + (VH.isNum(f.step) ? '/checkpoint-' + f.step : '');
    if (ck) return String(ck).replace(/\/+$/, '').split('/').slice(-2).join('/');
    return (f.label || f.backend) + ' server';
  }
  // what a server runs, in words: "model X (checkpoint-6000)" or "an unknown checkpoint <path>"
  function runsText(f) {
    const idn = f.identity || {};
    if (f.model) return 'model ' + f.model + (VH.isNum(f.step) ? ' (checkpoint-' + f.step + ')' : '');
    if (idn.checkpoint) return 'an unknown checkpoint ' + idn.checkpoint;
    return 'a model that could not be determined';
  }
  // ---- "On this computer": a copy of a GR00T model step on an internal SSD (the drive stays the reference)
  const gbText = (n) => (VH.isNum(n) ? (n >= 1e8 ? (n / 1e9).toFixed(1) + ' GB' : (n / 1e6).toFixed(1) + ' MB') : '-');
  const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  function madeText(iso) {                                      // "17 Nov 10:12" from 2026-11-17T10:12:00
    const m = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})/.exec(iso || '');
    return m ? parseInt(m[3], 10) + ' ' + MONTHS[parseInt(m[2], 10) - 1] + ' ' + m[4] + ':' + m[5] : (iso || 'unknown time');
  }
  const minLeft = (sec) => (!VH.isNum(sec) ? null : (sec < 90 ? 'less than a minute' : 'about ' + Math.round(sec / 60) + ' min'));
  // where the server's model was read from, in words
  function readFromText(srv) {
    if (srv.from_copy) return 'Read from the copy on ' + srv.from_copy + '.';
    return 'Read from the external drive.';
  }
  const LOAD_FROM_DRIVE = 'No copy on this computer. Loading from the external drive takes about 11 minutes.';
  // what a location offers for this step: { ok: bool, text } (text = the reason when it can not be used)
  function locationOffer(cp, loc, size) {
    if (!loc.available) return { ok: false, text: loc.label + ': ' + (loc.reason || 'not available') };
    const need = size, minFree = cp.min_free_after_bytes || 0, free = loc.free_bytes;
    if (VH.isNum(need) && VH.isNum(free) && free - need < minFree) return { ok: false, text: loc.label + ': needs ' + gbText(need) + ' and must leave ' + gbText(minFree) + ' free; ' + gbText(free) + ' free' };
    return { ok: true, text: 'Keep a copy on ' + loc.label + ' (' + gbText(need) + '; ' + gbText(free) + ' free)' };
  }
  // opts.splitPolicy: the "run on the mock robot" form is returned as card.policySection (the page puts it in a card of its own) instead of inside this card
  function modelRunCard(ctx, modelId, modelsR, srv0, hooks, opts) {
    opts = opts || {};
    const m = modelId && modelsR && modelsR.ok ? modelsR.data.find((x) => x.id === modelId) : null;
    const card = h('div', { class: 'card', id: 'model-run-card' }, h('h3', null, 'Inference server'));
    if (!modelId) card.appendChild(h('p', { class: 'muted' }, 'To load a model, open it from a dataset page (Run) or from the Models page.'));
    else if (!m) card.appendChild(VH.notice(modelsR && !modelsR.ok ? 'The model list could not be loaded: ' + modelsR.message : 'No model "' + modelId + '" was found.', 'warn'));
    else {
      const profs = m.inference_profiles || [];
      const ds = m.dataset_ids || [];
      const steps = m.steps || [];
      card.appendChild(h('div', { class: 'row' }, h('span', { class: 'big', id: 'model-run-name' }, VH.modelLink(m.id)), m.backend ? VH.backendChip(m.backend) : null, m.variant ? VH.variantChip(m.variant) : null, m.arm ? VH.chip(VH.shortArm(m.arm) + ' arm', 'unk') : null));
      card.appendChild(VH.fold('robot:model-details', 'Model details', VH.facts([
        m.variant ? ['Kind', h('span', { id: 'model-run-variant' }, VH.variantText(m.variant))] : null,
        ['Trained on', ds.length ? h('span', { id: 'model-run-datasets' }, ds.map((id, i) => h('span', null, i ? ', ' : '', VH.datasetLink(id)))) : 'no dataset linked'],
        ['Inference profiles / rollout configs', profs.length ? h('span', { id: 'model-run-profiles' }, profs.map((p) => p.name).filter((v, i, a) => a.indexOf(v) === i).join(', ')) : 'none linked'],
        m.backend === 'groot' ? ['Loads', steps.length ? (steps.length === 1 ? 'checkpoint step ' + VH.any(steps[0].step) : 'the checkpoint step chosen below (default: the newest)') : 'no checkpoint found'] : null,
      ].filter(Boolean)), { id: 'model-details' }));
    }
    const isTv = !!m && m.backend === 'turbovla';
    const profNames = isTv ? serverProfiles(m) : [];
    const sel = h('select', { id: 'model-profile', 'aria-label': 'Server profile' }, (profNames.length === 1 ? [] : [h('option', { value: '' }, '(choose a profile)')]).concat(profNames.map((n) => h('option', { value: n }, n))));
    sel.value = profNames.length === 1 ? profNames[0] : '';
    const isGr = !!m && m.backend === 'groot';
    const stepNums = isGr ? Array.from(new Set(((m && m.steps) || []).map((s) => s.step).filter((v) => VH.isNum(v)))).sort((a, b) => a - b) : [];
    const stepSel = h('select', { id: 'model-step', 'aria-label': 'Checkpoint step' }, stepNums.map((n) => h('option', { value: String(n) }, 'step ' + n)));
    if (stepNums.length) stepSel.value = String(stepNums[stepNums.length - 1]);
    const stubCb = h('input', { type: 'checkbox', id: 'model-stub' });
    const loadBtn = h('button', { type: 'button', class: 'primary', id: 'model-load', disabled: true }, 'Load model');
    const switchBtn = h('button', { type: 'button', class: 'primary', id: 'model-switch', hidden: true }, 'Switch to this model');
    const confirmBox = h('div', { id: 'model-confirm' });
    const unloadBtn = h('button', { type: 'button', id: 'model-unload', 'data-no-busy': '', hidden: true }, 'Unload');
    const note = h('span', { class: 'muted', id: 'model-load-note' });
    const statusBox = h('div', { id: 'model-status' });
    const msgBox = h('div', { id: 'model-action-msg' });
    const logPre = h('pre', { class: 'log', id: 'model-log-text' });
    const logBox = h('details', { class: 'logbox', id: 'model-log' }, h('summary', null, 'Server log (last lines)'), logPre);
    card.appendChild(statusBox);
    card.appendChild(h('div', { class: 'row', id: 'model-controls' }, profNames.length ? h('label', null, 'Profile ', sel) : null, stepNums.length > 1 ? h('label', null, 'Checkpoint ', stepSel) : null,
      h('label', null, stubCb, ' Stub policy (no GPU, for mock tests)'), loadBtn, switchBtn, unloadBtn, note));
    const copyBox = h('div', { id: 'model-copies' });                  // "On this computer": keep a copy of the chosen step on an internal SSD
    card.appendChild(copyBox);
    card.appendChild(confirmBox);
    card.appendChild(msgBox);
    // phase 5 stage 2: the loaded model can be run on the MOCK robot (observe / execute); the form lives in policy.js
    const section = m && hooks && VH.policy ? VH.policy.runSection({ model: m, datasets: hooks.datasets || [], hooks }) : null;
    if (section && !opts.splitPolicy) card.appendChild(section.el);

    let srv = srv0 || null, srvError = null, busy = false, stopped = false, timer = null, lastState = srv0 ? srv0.state : null;
    let pending = null;                                         // an open inline confirmation: { kind: 'stop' | 'switch', backend, pid, ... }
    let copies = srv0 && srv0.copies ? srv0.copies : null;       // GET /api/model_server?model=<id> -> copies (kept when an action answer carries none)
    const copyKey = () => (copies ? (copies.job ? copies.job.state : '') + '|' + Object.keys(copies.steps || {}).map((k) => k + copies.steps[k].state).join(',') : '');
    let lastCopyKey = copyKey();
    let cancelling = false;                                     // "Cancelling..." next to Cancel copy until the copy state changes
    let busyText = null;                                        // what the running action is doing, in words
    const BUSY_WORDS = { load_model: 'Starting the load...', unload_model: 'Stopping the server...', stop_outside_server: 'Stopping the server...', cancel_model_copy: 'Cancelling the copy...', remove_model_copy: 'Removing the copy...', copy_model_local: 'Starting the copy...' };
    let copyPending = null;                                     // an open inline confirmation of "Remove the copy": { kind: 'remove' | 'again', step, location, label, size }
    function renderState() {
      const st = srv ? srv.state : 'unknown';
      statusBox.dataset.state = st;
      const kids = [];
      if (!srv) kids.push(VH.notice('The model server state could not be read' + (srvError ? ': ' + srvError : '') + '.', 'warn'));
      else if (st === 'idle') kids.push(h('div', { class: 'muted', id: 'model-state' }, 'No model server is loaded.'));
      else if (st === 'loading') {
        kids.push(h('div', { class: 'row', id: 'model-state' }, VH.chip('loading', 'run'), h('span', null, SRV_LABEL[srv.backend] || srv.backend, ' server for ', srv.model ? VH.modelLink(srv.model) : '-', srv.profile ? ' (' + srv.profile + ')' : '', ': ', mmss(srv.elapsed_s || 0), ' elapsed')));
        const prog = [['Phase', srv.phase], ['Limit before it counts as failed', VH.isNum(srv.timeout_s) ? mmss(srv.timeout_s) : null], ['Checkpoint', srv.checkpoint ? srv.checkpoint + (VH.isNum(srv.step) ? ' (step ' + srv.step + ')' : '') : null]].filter((f) => f[1] != null && f[1] !== '');
        kids.push(VH.fold('robot:srv-loading', 'Loading details', [
          h('div', { class: 'muted small-text', id: 'model-load-hint' }, srv.load_note || (srv.backend === 'groot' ? 'A GR00T server takes about 6 minutes to load from a copy on this computer and about 11 minutes from the USB drive.' : (srv.backend === 'stub' ? 'The stub starts in a few seconds.' : 'A TurboVLA server takes 1 to 3 minutes to load.'))),
          prog.length ? h('div', { id: 'model-load-progress' }, VH.facts(prog)) : null,
          srv.backend === 'groot' ? h('p', { class: 'muted small-text', id: 'model-load-from' }, readFromText(srv)) : null], { id: 'model-load-details' }));
      } else if (st === 'ready') {
        const id = srv.identity || {};
        const facts = [['Model', srv.model ? VH.modelLink(srv.model) : null], ['Profile', srv.profile], ['Read from', srv.backend === 'groot' && !srv.stub ? readFromText(srv) : null], ['Server', (SRV_LABEL[srv.backend] || srv.backend) + (srv.port ? ', port ' + srv.port : '') + (srv.pid ? ', pid ' + srv.pid : '')],
          ['GPU memory', VH.isNum(srv.gpu_mib) ? srv.gpu_mib + ' MiB' : null], ['Checkpoint sha256', id.checkpoint_sha256 ? String(id.checkpoint_sha256).slice(0, 16) + '...' : null],
          ['Checkpoint the server runs', id.checkpoint ? id.checkpoint + (VH.isNum(id.step) ? ' (step ' + id.step + ')' : '') : null],
          ['Checkpoint fingerprint (sha256)', id.sha256 ? String(id.sha256).slice(0, 16) + '...' : null], ['Fingerprint of', id.sha256 ? 'the small files of the checkpoint (index, config, processor, statistics); the weights are not hashed' : null],
          ['Arm channels', Array.isArray(id.arm_channels) ? id.arm_channels.join('-') : null], ['Language', id.language || null]].filter((f) => f[1] != null && f[1] !== '');
        kids.push(h('div', { class: 'row', id: 'model-state' }, srv.stopping ? VH.chip('stopping the server...', 'run') : VH.chip(srv.stub ? 'loaded (stub)' : 'loaded', 'ok'),
          srv.model ? h('span', { class: 'muted small-text' }, SRV_LABEL[srv.backend] || srv.backend, ' server') : null));
        kids.push(VH.fold('robot:srv-details', 'Server details', VH.facts(facts), { id: 'model-server-details' }));
      } else if (st === 'failed' && srv.model && m && srv.model !== m.id) {        // another model's failed load: neutral, not a red failure of this model
        kids.push(h('div', { class: 'muted', id: 'model-state', dataset: { otherModel: srv.model } }, 'The server of ' + srv.model + ' failed (not this model).'));
      } else if (st === 'failed') {
        kids.push(h('div', { class: 'row', id: 'model-state' }, VH.chip('failed', 'bad')));
        kids.push(VH.notice((srv.model ? 'Loading ' + srv.model + ' failed: ' : 'Failed: ') + (srv.reason || 'no reason given'), 'bad'));
      } else if (st === 'foreign') {
        if (srv.reason) kids.push(VH.notice(srv.reason, 'warn'));
        for (const f of srv.foreign || []) {
          const idn = f.identity || {};
          let runs = null;
          if (f.model) runs = 'model ' + f.model + (VH.isNum(f.step) ? ' (checkpoint-' + f.step + ')' : '') + (f.checkpoint_local ? ' from a copy on this computer (' + f.checkpoint_local + ')' : '');
          else if (idn.checkpoint) runs = 'an unknown checkpoint ' + idn.checkpoint;
          // the line says it once, short: model/checkpoint-N, or the last two parts of the checkpoint path; the full path is in the fold
          const short = foreignShort(f);
          kids.push(h('div', { class: 'foreign', id: 'model-state', dataset: { unit: f.unit } },
            h('div', { class: 'row' }, h('span', { class: 'foreign-model' }, 'Another server is running: ' + short),
              h('button', { type: 'button', class: 'stop-outside', id: 'model-stop-outside-' + f.backend, 'data-no-busy': '', dataset: { backend: f.backend, pid: String(f.pid || '') }, disabled: busy || !f.pid,
                onclick: () => { pending = { kind: 'stop', backend: f.backend, pid: f.pid }; renderState(); } }, 'Stop this server')),
            VH.fold('robot:srv-foreign-' + f.backend, 'Details and the terminal command', [
              runs ? h('p', { class: 'muted small-text' }, 'A ' + (f.label || f.backend) + ' server started outside the hub is running ' + runs + (f.answers === false ? ' (it does not answer yet)' : f.answers ? ' (it answers)' : '') + '.') : null,
              idn.checkpoint ? h('p', { class: 'muted small-text', id: 'model-foreign-path' }, 'Checkpoint path: ', h('code', null, idn.checkpoint)) : null,
              h('p', { class: 'muted small-text' }, (f.label || f.backend) + ' server (' + f.unit + (f.pid ? ', pid ' + f.pid : '') + ') was not started by this page. Stop it here after a confirmation, or in a terminal: ', h('code', null, f.stop_command))], { id: 'model-foreign-details-' + f.backend })));
        }
      }
      if (srv && (st === 'loading' || st === 'failed') && (srv.log_tail || []).length) { logPre.textContent = srv.log_tail.join('\n'); kids.push(logBox); }
      VH.setChildren(statusBox, kids);
      const canUnload = !!(srv && srv.can_unload);
      unloadBtn.hidden = !canUnload;
      unloadBtn.textContent = st === 'loading' ? 'Cancel loading' : (st === 'failed' ? 'Dismiss' : 'Unload');
      unloadBtn.disabled = busy || !!(srv && srv.busy);
      unloadBtn.title = srv && srv.busy ? 'The model is in use by a run' : '';
      refreshControls();
      renderSwitch();
      renderConfirm();
      renderCopies();
      if (section) section.update(srv, hooks.data());
    }
    function copyStep() {                                       // the step the load control has selected
      if (!isGr || !stepNums.length) return null;
      return stepNums.length > 1 ? (parseInt(stepSel.value, 10) || null) : stepNums[0];
    }
    function renderCopies() {
      const cp = copies;
      if (!isGr || !cp || !cp.enabled) { VH.clear(copyBox); return; }
      const step = copyStep();
      const s = step != null && cp.steps ? cp.steps[String(step)] : null;
      if (!s) { VH.clear(copyBox); return; }
      const job = cp.job, running = !!(job && job.state === 'running');
      const kids = [];
      const inFold = [];                                          // explanations and buttons: one click away; a running copy shows its progress and Cancel inline
      const doCopy = (loc) => act('copy_model_local', { model_id: m.id, step, location: loc });
      const line = (chip) => h('div', { class: 'row', id: 'copy-line' }, h('span', null, 'Copy on this computer:'), chip);
      if (s.state === 'copying' && job) {
        const p = job.progress || {};
        const pct = VH.isNum(p.percent) ? p.percent : 0;
        const verify = p.phase === 'verify';
        kids.push(line(VH.chip('copying ' + pct.toFixed(0) + ' %', 'run')));
        kids.push(h('p', { id: 'copy-phase', class: 'small-text' }, verify ? 'Checking the copy against the drive...' : 'Copying to ' + ((cp.locations.find((l) => l.key === job.location) || {}).label || 'this computer') + '...'));
        kids.push(h('div', { class: 'bartrack', id: 'copy-bar', role: 'progressbar', 'aria-valuemin': '0', 'aria-valuemax': '100', 'aria-valuenow': String(Math.round(pct)) }, h('div', { class: 'bar good', style: 'width: ' + Math.max(0, Math.min(100, pct)) + '%' })));
        const left = !verify ? minLeft(job.eta_s) : null;
        kids.push(h('p', { id: 'copy-progress-text', class: 'small-text' }, gbText(p.done_bytes) + ' of ' + gbText(p.total_bytes || s.size_bytes) + ' (' + pct.toFixed(0) + ' %)' + (VH.isNum(p.bytes_per_s) && p.bytes_per_s > 0 ? ', ' + (p.bytes_per_s / 1e6).toFixed(0) + ' MB/s' : '') + (left ? ', ' + left + ' left' : '')));
        kids.push(h('div', { class: 'row' }, h('button', { type: 'button', id: 'copy-cancel', 'data-no-busy': '', onclick: () => { cancelling = true; act('cancel_model_copy'); } }, 'Cancel copy'),
          cancelling ? h('span', { class: 'muted small-text', id: 'copy-cancelling', role: 'status' }, 'Cancelling...') : null,
          h('span', { class: 'muted small-text', id: 'copy-lowprio' }, 'Low priority; loading waits until the copy is done.'), VH.help('It runs at low priority. Loading this step waits until the copy is finished; cancel removes the half-made files.')));
      } else if (s.state === 'valid') {
        kids.push(line(VH.chip('valid', 'ok', 'This model loads from the copy')));
        inFold.push(h('p', { id: 'copy-valid' }, 'Copy on ' + (s.label || s.location) + ' (made ' + madeText(s.created_iso) + '). This model loads from it.'));
        const pathEl = h('code', { id: 'copy-path' }, s.path || '');
        const cpy = h('button', { type: 'button', class: 'small', id: 'copy-path-copy', onclick: async () => {
          try { await navigator.clipboard.writeText(s.path || ''); cpy.textContent = 'Copied'; } catch (e) { cpy.textContent = 'Select the path and copy it'; } } }, 'Copy path');
        inFold.push(h('p', { class: 'row' }, 'Path for a terminal start_server.sh: ', pathEl, ' ', cpy));
        if (!copyPending) inFold.push(h('div', { class: 'row' }, h('button', { type: 'button', id: 'copy-remove', disabled: busy, onclick: () => { copyPending = { kind: 'remove', step, location: s.location, label: s.label || s.location, size: s.size_bytes }; renderCopies(); } }, 'Remove the copy')));
      } else if (s.state === 'invalid') {
        kids.push(line(VH.chip('not used', 'warn', 'The copy does not match the model on the drive')));
        kids.push(VH.notice('The copy on ' + (s.label || s.location) + ' is not used: ' + (s.reason || 'it does not match the model on the drive') + '. The model loads from the external drive (about 11 minutes).', 'warn'));
        if (!copyPending) inFold.push(h('div', { class: 'row' }, h('button', { type: 'button', id: 'copy-remove', disabled: busy || running, onclick: () => { copyPending = { kind: 'remove', step, location: s.location, label: s.label || s.location, size: s.size_bytes }; renderCopies(); } }, 'Remove the copy'),
          h('button', { type: 'button', id: 'copy-again', disabled: busy || running, onclick: () => { copyPending = { kind: 'again', step, location: s.location, label: s.label || s.location, size: s.size_bytes }; renderCopies(); } }, 'Copy again')));
      } else {
        kids.push(line(VH.chip('none', 'unk', LOAD_FROM_DRIVE)));
        inFold.push(h('p', { id: 'copy-none' }, LOAD_FROM_DRIVE));
        if (running) kids.push(h('p', { class: 'muted small-text', id: 'copy-other-running' }, 'A copy of ' + (job.model_id || 'another model') + (job.step != null ? ' step ' + job.step : '') + ' is running; only one copy is made at a time.'));
        if (job && job.state === 'failed' && job.model_id === m.id && job.step === step) kids.push(VH.notice('The last copy did not finish: ' + (job.error || job.message || 'unknown reason') + '.', 'bad'));
        const locs = cp.locations || [];
        for (const loc of locs) {
          const o = locationOffer(cp, loc, s.size_bytes);
          if (!loc.available) inFold.push(h('p', { class: 'muted', id: 'copy-loc-' + loc.key, dataset: { loc: loc.key, state: 'unavailable' } }, o.text));
          else inFold.push(h('div', { class: 'row', id: 'copy-loc-' + loc.key, dataset: { loc: loc.key, state: o.ok ? 'ok' : 'nospace' } },
            h('button', { type: 'button', class: 'copy-keep', disabled: busy || running || !o.ok, title: o.ok ? 'Copies the files; nothing on the drive changes' : o.text, onclick: () => doCopy(loc.key) }, o.ok ? o.text : 'Keep a copy on ' + loc.label),
            o.ok ? null : h('span', { class: 'muted small-text' }, o.text)));
        }
      }
      if (inFold.length) kids.push(VH.fold('robot:copy-options', 'Copy options', inFold, { id: 'copy-options' }));
      if (copyPending && copyPending.step === step) {
        const cpn = copyPending;
        const go = h('button', { type: 'button', class: 'primary', id: 'copy-remove-confirm', disabled: busy }, cpn.kind === 'again' ? 'Remove it and copy again' : 'Remove the copy');
        const no = h('button', { type: 'button', id: 'copy-remove-cancel' }, 'Cancel');
        go.addEventListener('click', async () => {
          const c = copyPending; copyPending = null;
          if (c.kind === 'remove') { await act('remove_model_copy', { model_id: m.id, step: c.step, location: c.location }); return; }
          busy = true; renderState();
          const r1 = await VH.action('remove_model_copy', { model_id: m.id, step: c.step, location: c.location });
          if (stopped) return;
          if (!r1.ok) { busy = false; VH.setChildren(msgBox, VH.notice('The old copy was not removed: ' + r1.message, 'bad')); VH.modelServerForget(); renderState(); tick(1000); return; }
          busy = false;
          await act('copy_model_local', { model_id: m.id, step: c.step, location: c.location });
        });
        no.addEventListener('click', () => { copyPending = null; renderCopies(); });
        kids.push(h('div', { class: 'card confirm', id: 'copy-confirm', role: 'alertdialog', 'aria-label': 'Remove the copy' }, h('h4', null, cpn.kind === 'again' ? 'Remove the old copy and copy again?' : 'Remove the copy?'),
          h('p', { id: 'copy-confirm-what' }, 'This removes the copy of step ' + cpn.step + ' (' + gbText(cpn.size) + ') from ' + cpn.label + '.' + (cpn.kind === 'again' ? ' A new copy is made right after.' : '')),
          h('p', null, 'The model on the external drive stays as it is. Without a copy the model loads from the drive again, which takes about 11 minutes.'),
          h('div', { class: 'row' }, go, no)));
      }
      VH.setChildren(copyBox, kids);
    }
    stepSel.addEventListener('change', () => { copyPending = null; renderCopies(); renderConfirm(); });
    function refreshControls() {
      const st = srv ? srv.state : 'unknown';
      const free = st === 'idle' || st === 'failed';
      let why = null, silent = false;                           // silent: disabled, and the card already says why (a server of another model runs)
      if (!m) why = 'No model selected.';
      else if (busy) why = busyText || 'Working...';
      else if (!srv) why = 'The server state is unknown.';
      else if (!free) why = st === 'foreign' ? (silent = true, 'x') : 'A model is already ' + (st === 'loading' ? 'loading' : 'loaded') + ': unload it first.';
      else if (isTv && !stubCb.checked && !sel.value) why = profNames.length ? 'Choose a profile.' : 'This model has no server profile.';
      loadBtn.disabled = !!why;
      loadBtn.title = silent ? 'Another server is running: use Switch to this model.' : '';
      note.textContent = silent ? '' : why || (stubCb.checked ? 'The stub answers like a server but runs no model.' : 'Loading takes minutes and uses the GPU.');
    }
    // ---- another model's server is loaded: one button that stops it and loads this model; and the inline confirmations (never a browser dialog)
    function loadArgs() {                                       // the arguments of load_model for this page's choices, or a reason why not
      if (!m) return { why: 'No model selected.' };
      if (isTv && !stubCb.checked && !sel.value) return { why: profNames.length ? 'Choose a profile.' : 'This model has no server profile.' };
      const args = { model: m.id, stub: !!stubCb.checked };
      if (sel.value) args.profile = sel.value;
      if (isGr && stepNums.length > 1 && !stubCb.checked && stepSel.value) args.step = parseInt(stepSel.value, 10);
      return { args };
    }
    function otherServer() {                                    // the loaded server of ANOTHER model: { kind: 'own' | 'outside', desc, ... } or null
      if (!m || !srv) return null;
      if (srv.state === 'ready' && srv.model !== m.id) return { kind: 'own', desc: 'the ' + (SRV_LABEL[srv.backend] || srv.backend) + ' server this page loaded (' + runsText({ model: srv.model, step: srv.step }) + (srv.unit ? ', unit ' + srv.unit : '') + (srv.pid ? ', pid ' + srv.pid : '') + ')' };
      if (srv.state === 'foreign') {
        const f = (srv.foreign || []).find((x) => x.model !== m.id);
        const same = (srv.foreign || []).some((x) => x.model === m.id);
        if (f && !same && f.pid) return { kind: 'outside', backend: f.backend, pid: f.pid, desc: 'the ' + (f.label || f.backend) + ' server started from a terminal (' + runsText(f) + ', unit ' + f.unit + ', pid ' + f.pid + ')' };
      }
      return null;
    }
    function renderSwitch() {
      const o = otherServer();
      const la = loadArgs();
      switchBtn.hidden = !o;
      switchBtn.disabled = !o || busy || !!la.why || !!(o && o.kind === 'own' && srv.busy) || !!(o && o.kind === 'own' && srv.stopping);
      switchBtn.title = o && o.kind === 'own' && srv.busy ? 'The model is in use by a run' : (la.why || '');
      if (pending && pending.kind === 'switch' && !o) pending = null;
      if (pending && pending.kind === 'stop' && !(srv && (srv.foreign || []).some((f) => f.backend === pending.backend && f.pid === pending.pid))) pending = null;      // the server it was about is gone or another one
    }
    switchBtn.addEventListener('click', () => { const o = otherServer(); if (o && !loadArgs().why) { pending = { kind: 'switch', o }; renderState(); } });
    function renderConfirm() {
      if (!pending) { VH.clear(confirmBox); return; }
      let node;
      if (pending.kind === 'stop') {
        const f = ((srv && srv.foreign) || []).find((x) => x.backend === pending.backend && x.pid === pending.pid);
        const go = h('button', { type: 'button', class: 'primary', id: 'model-stop-confirm', 'data-no-busy': '', disabled: busy }, 'Stop it');
        const cancel = h('button', { type: 'button', id: 'model-stop-cancel' }, 'Cancel');
        go.addEventListener('click', async () => { const p = pending; pending = null; await act('stop_outside_server', { backend: p.backend, pid: p.pid }); });
        cancel.addEventListener('click', () => { pending = null; renderState(); });
        node = h('div', { class: 'card confirm', id: 'model-confirm-stop', role: 'alertdialog', 'aria-label': 'Stop this server' }, h('h4', null, 'Stop this server?'),
          h('p', { id: 'model-confirm-what' }, 'This stops the ' + ((f && f.label) || pending.backend) + ' server that runs ' + runsText(f || {}) + ' (unit ' + ((f && f.unit) || '?') + ', pid ' + pending.pid + ').'),
          h('p', null, 'It was started from a terminal, not by this page. ' + LOAD_MIN_TEXT),
          h('p', { class: 'muted small-text' }, 'In a terminal the same is: ', h('code', null, (f && f.stop_command) || ''), '. A terminal inference script that is still running blocks this (stop it first with Ctrl+C in its terminal).'),
          h('div', { class: 'row' }, go, cancel));
      } else {
        const o = pending.o, la = loadArgs();
        const go = h('button', { type: 'button', class: 'primary', id: 'model-switch-confirm', disabled: busy || !!la.why }, 'Switch');
        const cancel = h('button', { type: 'button', id: 'model-switch-cancel' }, 'Cancel');
        go.addEventListener('click', async () => {
          const p = pending; pending = null; busy = true; busyText = 'Stopping the old server...'; renderState();
          const r1 = p.o.kind === 'own' ? await VH.action('unload_model') : await VH.action('stop_outside_server', { backend: p.o.backend, pid: p.o.pid });
          if (stopped) return;
          if (!r1.ok) { busy = false; busyText = null; VH.setChildren(msgBox, VH.notice('Not switched, nothing was loaded: ' + r1.message, 'bad')); VH.modelServerForget(); renderState(); tick(1000); return; }
          const la2 = loadArgs();
          if (la2.why) { busy = false; busyText = null; VH.setChildren(msgBox, VH.notice('The old server was stopped, but nothing was loaded: ' + la2.why, 'bad')); VH.modelServerForget(); renderState(); tick(1000); return; }
          busyText = 'Starting the load...'; renderState();
          const r2 = await VH.action('load_model', la2.args);
          busy = false; busyText = null;
          if (stopped) return;
          say(r2, 'Switched: the old server was stopped and loading ' + m.id + ' started.');
          if (r2.ok && r2.data.server) { srv = r2.data.server; if (srv.copies) copies = srv.copies; }
          VH.modelServerForget(); renderState(); tick(1000);
        });
        cancel.addEventListener('click', () => { pending = null; renderState(); });
        const stepTxt = la.args && la.args.step != null ? ' (checkpoint-' + la.args.step + ')' : (isGr && stepNums.length ? ' (checkpoint-' + stepNums[stepNums.length - 1] + ')' : '');
        node = h('div', { class: 'card confirm', id: 'model-confirm-switch', role: 'alertdialog', 'aria-label': 'Switch to this model' }, h('h4', null, 'Switch to ' + (m ? m.id : 'this model') + '?'),
          h('p', { id: 'model-confirm-what' }, 'This stops ' + o.desc + ' and then loads ' + (m ? m.id : '') + stepTxt + '.'),
          h('p', null, (o.kind === 'outside' ? 'The server to stop was started from a terminal, not by this page. ' : '') + 'Loading takes about 11 minutes.'),
          o.kind === 'outside' ? h('p', { class: 'muted small-text' }, 'A terminal inference script that is still running blocks this (stop it first with Ctrl+C in its terminal).') : null,
          la.why ? h('p', { class: 'sr-warn' }, la.why) : null,
          h('div', { class: 'row' }, go, cancel));
      }
      VH.setChildren(confirmBox, node);
    }
    sel.addEventListener('change', refreshControls);
    stubCb.addEventListener('change', refreshControls);
    function say(r, okText) {
      VH.setChildren(msgBox, r.ok ? h('div', { class: 'muted', id: 'model-action-text' }, okText || r.data.message, (r.data.warnings || []).length ? ' ' + r.data.warnings.join(' ') : '') : VH.notice(r.message, 'bad'));
    }
    async function act(name, args) {
      busy = true; busyText = BUSY_WORDS[name] || null; renderState();
      const r = await VH.action(name, args);
      busy = false; busyText = null;
      if (stopped) return;
      if (name === 'cancel_model_copy' && !r.ok) cancelling = false;
      say(r);
      if (r.ok && r.data.server) { srv = r.data.server; if (srv.copies) copies = srv.copies; lastState = srv.state; if (VH.titleFeed) VH.titleFeed(srv); }          // the answer to this click stays until the state changes again
      VH.modelServerForget();
      renderState();
      tick(name === 'cancel_model_copy' ? 0 : 1000);          // a cancel has no state in its answer: ask the server at once, not after the timer
    }
    loadBtn.addEventListener('click', () => {
      const args = { model: m.id, stub: !!stubCb.checked };
      if (sel.value) args.profile = sel.value;
      if (isGr && stepNums.length > 1 && !stubCb.checked && stepSel.value) args.step = parseInt(stepSel.value, 10);
      act('load_model', args);
    });
    unloadBtn.addEventListener('click', () => act('unload_model'));
    async function tick(delay) {
      clearTimeout(timer);
      if (delay) { timer = setTimeout(() => tick(0), delay); return; }
      if (stopped || ctx.gone) return;
      const r = await VH.get('/api/model_server', isGr ? { model: m.id } : undefined);
      if (stopped || ctx.gone) return;
      if (r.ok) { srv = r.data; if (srv.copies) copies = srv.copies; srvError = null; if (VH.titleFeed) VH.titleFeed(srv); } else srvError = r.message;
      if (srv && srv.state !== lastState) { lastState = srv.state; if (!busy) VH.clear(msgBox); }
      if (copyKey() !== lastCopyKey) { lastCopyKey = copyKey(); cancelling = false; if (!busy) VH.clear(msgBox); }          // the answer to a copy click is not shown once the block shows the new state          // the answer to an old click is not shown for a new state
      if (!busy) renderState();
      timer = setTimeout(() => tick(0), (srv && srv.state === 'loading') || (copies && copies.job && copies.job.state === 'running') ? 2000 : 5000);
    }
    ctx.onLeave(() => { stopped = true; clearTimeout(timer); });
    renderState();
    timer = setTimeout(() => tick(0), srv && srv.state === 'loading' ? 2000 : 5000);
    card.refresh = (d) => { if (section) section.update(srv, d); };
    card.getServer = () => srv;                                // the status strip of the page shows its state
    if (section && opts.splitPolicy) card.policySection = section;
    return card;
  }

  VH.pages.robot = {
    async render(ctx) {
      const view = ctx.view;
      view.appendChild(VH.loadingBox('Loading robot page...'));
      const [dsR, runsR, srvR] = await Promise.all([VH.loadDatasets(), VH.loadRuns(), VH.get('/api/model_server', (ctx.query || {}).model ? { model: ctx.query.model } : undefined)]);
      const srv0 = srvR.ok ? srvR.data : null;
      const cardModel = (ctx.query || {}).model || (srv0 && (srv0.state === 'loading' || srv0.state === 'ready') ? srv0.model : null);
      const showCard = !!(ctx.query || {}).model || !!(srv0 && ['loading', 'ready', 'foreign'].includes(srv0.state));
      const modelsR = await VH.loadModels();
      VH.clear(view);
      const datasets = dsR.ok ? dsR.data.filter((d) => (d.episodes || 0) > 0 && (d.arms || []).length) : [];
      const runs = (runsR.ok ? runsR.data : []).filter((r) => (r.kind === 'rollout' && r.replayable) || (r.kind === 'replay' && r.joint_log))
        .sort((a, b) => String(b.started_iso || '').localeCompare(String(a.started_iso || '')));
      const q = ctx.query || {};
      const FORM_KEY = 'vla_hub_robot_form';
      let saved = {};
      try { saved = JSON.parse(sessionStorage.getItem(FORM_KEY) || '{}') || {}; } catch (e) { saved = {}; }
      const pick = (k, dflt) => (saved[k] != null && saved[k] !== '' ? saved[k] : dflt);
      const ui = { target: pick('target', 'mock'), srcType: pick('srcType', 'dataset'), dataset: pick('dataset', ''), episode: parseInt(pick('episode', 0), 10) || 0,
        dsSignal: pick('dsSignal', 'state'), run: pick('run', ''), runSignal: pick('runSignal', 'measured'), arm: pick('arm', ''), start: pick('start', ''), end: pick('end', ''),
        speed: pick('speed', '1.0'),
        plan: null, planKey: null, planBusy: false, startBusy: false, enableBusy: false, hadControl: false, speedFor: null, enableMsg: null, data: null, logOpen: false, startPlan: null, stackBusy: false, stackMsg: null, rsDomain: null, rsLocal: null, rsPending: null, rsBusy: false, rsMsg: null, scrolledNonce: null, askTake: false, connected: false, planSpec: null,
        entry: !!(q.dataset || q.run), autoPlanned: false, autoHint: false, autoConfirm: null };
      if (q.dataset || q.run) {                                   // an entry point ("Replay on robot") starts from that source
        ui.srcType = q.run ? 'run' : 'dataset';
        if (q.dataset) { ui.dataset = q.dataset; ui.episode = parseInt(q.episode || '0', 10) || 0; }
        if (q.run) ui.run = q.run;
        ui.arm = '';
      }
      if (!datasets.some((d) => d.id === ui.dataset)) { ui.dataset = (datasets[0] && datasets[0].id) || ''; if (!q.dataset) ui.episode = 0; }
      if (!runs.some((r) => r.id === ui.run)) ui.run = (runs[0] && runs[0].id) || '';
      if (!(parseFloat(ui.speed) >= 0.05 && parseFloat(ui.speed) <= 1.0)) ui.speed = '1.0';
      if (!(ui.srcType === 'dataset' ? datasets.length : runs.length)) ui.srcType = datasets.length ? 'dataset' : 'run';
      const saveForm = () => { try { sessionStorage.setItem(FORM_KEY, JSON.stringify({ target: ui.target, srcType: ui.srcType, dataset: ui.dataset, episode: ui.episode, dsSignal: ui.dsSignal,
        run: ui.run, runSignal: ui.runSignal, arm: ui.arm, start: ui.start, end: ui.end, speed: ui.speed })); } catch (e) { /* storage blocked: nothing is kept */ } };
      let timer = null, polling = false;
      stopKeepAlive();

      const modeChip = h('span', { id: 'robot-mode-chip' });     // the real-robot state pill only; "mock only" is said once, on the tab label
      // #/robot?model=<id> is about running that model
      const modelPage = !!q.model;
      view.appendChild(modelPage ? h('h1', { id: 'robot-heading' }, q.model) : h('h1', null, 'Robot replay ', modeChip));          // a model page: the model name ("Robot" is in the breadcrumb)
      if (!modelPage) {                                           // the plain Robot page: choosing a model opens its page (server, terminal script, hub client)
        const pickSel = h('select', { id: 'robot-model-pick', 'aria-label': 'Model to set up a run for' },
          [h('option', { value: '' }, 'Choose a model\u2026')].concat(((modelsR && modelsR.ok ? modelsR.data : []) || []).filter((m) => m.runnable !== false).map((m) => h('option', { value: m.id }, m.id))));
        pickSel.value = cardModel || '';
        pickSel.addEventListener('change', () => { if (pickSel.value) location.hash = '#/robot?model=' + VH.enc(pickSel.value); });
        view.appendChild(h('div', { class: 'row', id: 'robot-model-picker' }, h('label', null, 'Model ', pickSel)));
      }
      const realBanner = h('div', { id: 'real-banner', role: 'alert', hidden: true });
      view.appendChild(realBanner);
      const rosBox = h('div', { id: 'robot-ros' });
      const warnBox = h('div');
      const controlBox = h('div', { id: 'robot-control', class: 'row' }, h('span', { class: 'muted', id: 'robot-connecting' }, 'connecting...'));
      const chipsBox = h('div', { id: 'robot-strip-chips', class: 'row robot-strip-chips' });
      view.appendChild(rosBox); view.appendChild(warnBox);
      // 1. status strip: who controls this page and the state of the three things below (each chip goes to its section)
      view.appendChild(h('div', { class: 'robot-strip', id: 'robot-strip' }, controlBox, chipsBox));
      const mockRow = h('div', { class: 'mock-stack-row', id: 'mock-stack-row', hidden: true });          // the shared mock stack controls: reachable from every tab
      view.appendChild(mockRow);
      const realBox = h('div', { id: 'real-box' });               // "Enable real motion" stays near the top
      view.appendChild(realBox);
      // 2. "Inference server": load / unload the inference server (#/robot?model=<id>); also shown while a server is loading, loaded or foreign
      let policyCard = null;
      if (showCard) {
        policyCard = modelRunCard(ctx, cardModel, modelsR, srv0, { datasets, data: () => ui.data, act: (a, e) => VH.post('/api/robot/action', Object.assign({ action: a }, e || {})), pollSoon: () => pollSoon() }, { splitPolicy: true });
        view.appendChild(policyCard);
      }

      // 3. the three ways to run: tabs (plain ARIA tablist; the panels not shown stay in the DOM, hidden)
      const TAB_KEY = 'vla_hub_robot_tab';
      const tabDefs = [
        { id: 'script', label: 'Terminal script \u00b7 mock or real', title: 'gr00t_real_infer.py: the colleague\'s tested script, started as in a terminal. None of the hub\'s replay checks apply.' },
        { id: 'policy', label: 'Hub client \u00b7 mock only', title: 'The hub\'s own client runs the loaded model on the mock robot; it never uses the real robot.' },
        { id: 'replay', label: 'Replay a recording \u00b7 mock only', title: REPLAY_TITLE_MOCK },
      ];
      const hasTabs = !!(cardModel && policyCard);
      const tabEls = {}, panelEls = {}, tabRunChips = {}, tabLabels = {};
      const replayLabel = h('span', null, tabDefs[2].label);          // the label of the replay part (the tab, or the heading when no model is chosen)
      let activeTab = null;
      const readTab = () => { try { const v = sessionStorage.getItem(TAB_KEY); return tabDefs.some((t) => t.id === v) ? v : null; } catch (e) { return null; } };
      const writeTab = (id) => { try { sessionStorage.setItem(TAB_KEY, id); } catch (e) { /* storage blocked: the choice is not kept */ } };
      function selectTab(id, focus) {
        if (!hasTabs || !panelEls[id]) return;
        activeTab = id;
        for (const t of tabDefs) {
          const on = t.id === id;
          panelEls[t.id].hidden = !on;
          tabEls[t.id].setAttribute('aria-selected', on ? 'true' : 'false');
          tabEls[t.id].setAttribute('tabindex', on ? '0' : '-1');
          tabEls[t.id].className = 'robot-tab' + (on ? ' sel' : '');
        }
        if (focus && tabEls[id].focus) tabEls[id].focus();
        paintTabChips();
      }
      function onTabKey(ev, i) {
        const n = tabDefs.length;
        const to = { ArrowRight: (i + 1) % n, ArrowLeft: (i + n - 1) % n, Home: 0, End: n - 1 }[ev.key];
        if (to == null) return;
        if (ev.preventDefault) ev.preventDefault();
        writeTab(tabDefs[to].id); selectTab(tabDefs[to].id, true);
      }
      const tabBar = h('div', { class: 'robot-tabs', id: 'robot-tablist', role: 'tablist', 'aria-label': 'Ways to run the robot' });
      tabDefs.forEach((t, i) => {
        tabRunChips[t.id] = h('span', { class: 'robot-tab-running', hidden: true }, VH.chip('running', 'run'));
        tabLabels[t.id] = t.id === 'replay' ? h('span', { class: 'robot-tab-label', id: 'robot-tab-label-replay' }, replayLabel) : h('span', { class: 'robot-tab-label', id: 'robot-tab-label-' + t.id }, t.label);
        const b = h('button', { type: 'button', role: 'tab', id: 'robot-tab-' + t.id, class: 'robot-tab', 'aria-selected': 'false', 'aria-controls': 'robot-panel-' + t.id, tabindex: '-1', title: t.title }, tabLabels[t.id], tabRunChips[t.id]);
        b.addEventListener('click', () => { writeTab(t.id); selectTab(t.id, false); });
        b.addEventListener('keydown', (ev) => onTabKey(ev, i));
        tabEls[t.id] = b; tabBar.appendChild(b);
        panelEls[t.id] = h('div', { class: 'robot-tabpanel', id: 'robot-panel-' + t.id, role: 'tabpanel', 'aria-labelledby': 'robot-tab-' + t.id, hidden: true });
      });
      // which kinds of run are active now (a hub job of kind policy or replay, or a script run)
      function activeKinds(d) {
        const out = {};
        const j = (d && d.job) || {}, sr = (d && d.script_run) || {};
        if (ACTIVE.includes(j.state)) out[j.kind === 'policy' ? 'policy' : 'replay'] = true;
        if (['running', 'stopping'].includes(sr.state)) out.script = true;
        return out;
      }
      function paintTabChips() {
        const act = activeKinds(ui.data);
        const j = (ui.data && ui.data.job) || {};
        const waiting = ['awaiting_confirm', 'approach_wait', 'replay_wait'].includes(j.state);
        for (const t of tabDefs) {
          tabRunChips[t.id].hidden = !(act[t.id] && activeTab !== t.id);
          const needs = waiting && t.id === (j.kind === 'policy' ? 'policy' : 'replay');
          VH.setChildren(tabRunChips[t.id], needs ? VH.chip('waiting for you', 'warn') : VH.chip('running', 'run'));
        }
      }

      // "Terminal script": the colleague's tested script, launched from here (script_run.js); the card exists only when the server knows the API
      let scriptCard = null;
      // the Terminal script form tells this page whether its target is the real robot (the page never reads the form's DOM): strip item and REAL ROBOT badge
      function setScriptReal(real) {
        real = !!real;
        if (ui.scriptReal === real) return;
        ui.scriptReal = real;
        VH.realFlags.script = real; VH.updateRealBadge();
        if (ui.data) renderStrip(ui.data);
      }
      const scriptSlot = h('div', { id: 'script-run-slot' });
      if (cardModel && VH.scriptRun) {
        VH.scriptRun.card(ctx, cardModel, { data: () => ui.data, pollSoon: () => pollSoon(), onTarget: (real) => setScriptReal(real) }).then((c) => {
          if (ctx.gone) return;
          if (c) { scriptCard = c; scriptSlot.appendChild(c); if (ui.data) c.refresh(ui.data); }
          else scriptSlot.appendChild(h('p', { class: 'muted', id: 'script-run-none' }, 'No terminal script is set up for this model.'));
        }, () => { /* no card */ });
      }
      // the hub's own client on the MOCK robot
      const policyHolder = h('div', { class: 'card', id: 'policy-run-card' });
      if (policyCard && policyCard.policySection) policyHolder.appendChild(policyCard.policySection.el);
      else policyHolder.appendChild(h('p', { class: 'muted' }, 'The hub\'s own client is not available for this model.'));
      // "Replay a recording": the replay target with its status, the arms and the source form, in one panel
      const targetBox = h('div', { class: 'targetpick', id: 'robot-targets' });
      const statusBox = h('div', { id: 'robot-status' });
      const replayPanel = hasTabs ? panelEls.replay : h('div', { class: 'robot-tabpanel', id: 'robot-panel-replay' });
      replayPanel.appendChild(h('div', { class: 'row' }, h('span', { class: 'big' }, 'Replay target '), targetBox));
      const replayWarn = h('div', { class: 'notice warn', id: 'real-plan-only', hidden: true });          // the ONE plan-only line of the Replay tab
      replayPanel.appendChild(replayWarn);
      replayPanel.appendChild(statusBox);
      if (hasTabs) {
        panelEls.script.appendChild(scriptSlot);
        panelEls.policy.appendChild(policyHolder);
        view.appendChild(h('div', { class: 'card robot-tabs-card', id: 'robot-tabs' }, tabBar, panelEls.script, panelEls.policy, panelEls.replay));
      } else {
        view.appendChild(h('h2', { id: 'replay-heading' }, replayLabel));
        view.appendChild(h('div', { class: 'card' }, replayPanel));
      }
      const rsBox = h('div', { id: 'real-stack-box' });                // 4. the "Real robot driver" card (operator decision 2026-11-18; robot/real_stack.py)
      view.appendChild(rsBox);

      // ---------------------------------------------------------------------------- source form
      const srcTypeSel = h('select', { id: 'src-type' }, [h('option', { value: 'dataset' }, 'Dataset episode'), h('option', { value: 'run' }, 'Past run (rollout or replay record)')]);
      const dsSel = h('select', { id: 'src-dataset' }, datasets.map((d) => h('option', { value: d.id }, d.id + ' (' + d.episodes + ' ep)')));
      const epInp = h('input', { id: 'src-episode', type: 'number', min: '0', step: '1' });
      const dsSig = h('select', { id: 'src-ds-signal' }, [h('option', { value: 'state' }, 'state'), h('option', { value: 'action' }, 'action')]);
      const runSel = h('select', { id: 'src-run' }, runs.map((r) => h('option', { value: r.id }, VH.when(r.started_iso) + ' ' + r.kind + ' ' + r.id + (r.model_id ? ' (' + r.model_id + ')' : ''))));
      const runSig = h('select', { id: 'src-run-signal' }, [h('option', { value: 'measured' }, 'measured'), h('option', { value: 'commanded' }, 'commanded')]);
      const armSel = h('select', { id: 'src-arm' }, [h('option', { value: 'arm_left' }, 'left arm'), h('option', { value: 'arm_right' }, 'right arm')]);
      const startInp = h('input', { id: 'src-start', type: 'number', min: '0', step: '0.5', placeholder: 'from start' });
      const endInp = h('input', { id: 'src-end', type: 'number', min: '0', step: '0.5', placeholder: 'to end' });
      const speedInp = h('input', { id: 'src-speed', type: 'number', min: '0.05', max: '1', step: '0.05' });
      const speedLbl = h('span', null, 'Speed (0.05-1.0, 1 = as recorded) ');
      const speedMsg = h('span', { class: 'outcome-fail small-text', id: 'speed-msg' });
      const formHint = h('span', { class: 'muted small-text', id: 'form-hint' });
      const sigHelp = VH.help(''); sigHelp.setAttribute('id', 'src-help');         // the meaning of the signals, in its tooltip (keyboard focus works)
      const formMsg = h('div', { id: 'robot-formmsg' });
      const planBtn = h('button', { type: 'button', class: 'primary', id: 'btn-plan' }, 'Plan');
      const startBtn = h('button', { type: 'button', id: 'btn-start' }, 'Start replay');
      const startHint = h('span', { class: 'muted small-text', id: 'start-hint' });
      const startTargetEl = h('span', { class: 'small-text', id: 'start-target' });
      const planBox = h('div', { id: 'robot-plan' });
      const dsLabels = [h('label', null, 'Dataset ', dsSel), h('label', null, 'Episode ', epInp), h('label', null, 'Signal ', dsSig)];
      const runLabels = [h('label', null, 'Run ', runSel), h('label', null, 'Signal ', runSig)];
      const jobBox = h('div', { id: 'robot-job' });
      const sourceBox = h('div', { class: 'robot-source', id: 'robot-source' }, h('h3', null, 'Source and plan'),
        h('div', { class: 'row' }, h('label', null, 'Source ', srcTypeSel), dsLabels, runLabels, sigHelp),
        h('div', { class: 'row' }, h('label', null, 'Arm ', armSel), h('label', null, 'Start (s) ', startInp), h('label', null, 'End (s) ', endInp),
          h('label', null, speedLbl, speedInp), speedMsg),
        formMsg, h('div', { class: 'row' }, startTargetEl, planBtn, startBtn, formHint, startHint), planBox);
      replayPanel.appendChild(jobBox);                              // the live job sits ABOVE the form (a model run moves it to the hub-client tab: placeJob)
      replayPanel.appendChild(sourceBox);

      // ---------------------------------------------------------------------------- helpers
      const dataOf = () => ui.data;
      const tgt = () => ((dataOf() || {}).targets || []).find((t) => t.name === ui.target) || null;
      const isController = () => !!(dataOf() && dataOf().control && dataOf().control.is_controller);
      const jobState = () => ((dataOf() || {}).job || {}).state || 'idle';
      const jobActive = () => ACTIVE.includes(jobState());
      const curSpeedMax = () => speedMaxOf(tgt());
      const curReal = () => isRealT(tgt());
      const jobIsReal = (job) => jobIsRealIn(dataOf(), job);
      const jobTarget = (job) => targetOf(dataOf(), job && job.target);
      // the page default speed of a target; `force` replaces what the form has, otherwise only a speed above the target's limit is replaced
      function fitSpeed(force) {
        const t = tgt();
        if (!t) return;
        const sp = parseFloat(ui.speed);
        if (force || (sp > speedMaxOf(t))) ui.speed = String(force || VH.isNum(t.speed_default) ? speedDefaultOf(t) : speedMaxOf(t));
        ui.speedFor = ui.target;
      }
      const act = (action, extra) => VH.post('/api/robot/action', Object.assign({ action }, extra || {}));
      function hwReported(t) {
        const ag = t && t.status && t.status.agent;
        return ag && ag.hardware ? ag.hardware : null;
      }
      function hwSummary(t) {
        const hw = hwReported(t);
        if (!hw) return { text: 'not reported (no live answer from the controller manager)', types: [], ok: false };
        if (!hw.length) return { text: 'no hardware components reported', types: [], ok: false };
        const types = Array.from(new Set(hw.map((c) => c.class_type)));
        return { text: types.join(', ') + ' (' + hw.length + ' component' + (hw.length > 1 ? 's' : '') + ')', types, ok: true };
      }
      function hwMatches(t) { const s = hwSummary(t); return s.ok && s.types.length === 1 && s.types[0] === t.expected_hardware; }
      const sideBySide = (t, title) => {
        const hs = hwSummary(t);
        const mism = hs.ok && !hwMatches(t);
        return h('div', { class: 'sidebyside' + (mism ? ' mismatch' : ''), dataset: { kind: 'sidebyside' } },
          h('div', null, h('div', { class: 'muted small-text' }, title || 'Selected target'), h('div', { class: 'big' }, t.name), h('div', { class: 'small-text' }, 'ROS domain ' + t.ros_domain_id + ', localhost only ' + t.ros_localhost_only + (t.allow_motion ? ', motion allowed' : ''))),
          h('div', null, h('div', { class: 'muted small-text' }, 'Hardware the stack reports (class_type)'), h('div', { class: 'big' }, hs.text), h('div', { class: 'small-text' }, 'expected for this target: ' + t.expected_hardware + (mism ? '  -  MISMATCH' : ''))));
      };

      function specFromForm() {
        const spec = { target: ui.target, arm: ui.arm, speed: parseFloat(ui.speed) };
        if (ui.srcType === 'dataset') { spec.dataset_id = ui.dataset; spec.episode = ui.episode; spec.signal = ui.dsSignal; } else { spec.run_id = ui.run; spec.signal = ui.runSignal; }
        if (ui.start !== '') spec.start_s = parseFloat(ui.start);
        if (ui.end !== '') spec.end_s = parseFloat(ui.end);
        return spec;
      }
      function formProblem() {
        const sp = specFromForm();
        if (!sp.dataset_id && !sp.run_id) return 'choose a source';
        if (!ui.arm) return 'choose an arm';
        if (!(sp.speed >= 0.05 && sp.speed <= curSpeedMax())) return 'speed must be a number between 0.05 and ' + fmtLim(curSpeedMax());
        if (sp.start_s != null && !(sp.start_s >= 0)) return 'start must be 0 or more';
        if (sp.end_s != null && !(sp.end_s >= 0)) return 'end must be 0 or more';
        if (sp.start_s != null && sp.end_s != null && sp.end_s <= sp.start_s) return 'end must be after start';
        if (sp.dataset_id != null && !(Number.isInteger(sp.episode) && sp.episode >= 0)) return 'episode must be a whole number';
        return null;
      }
      function isReplayRecord(id) { const r = runs.find((x) => x.id === id); return !!(r && r.kind === 'replay'); }
      // the source of a plan in words: a dataset episode, an inference run, or a replay record (with what that record replayed)
      function sourceText(sp) {
        if (sp.dataset_id) { const t = ((ui.plan || {}).source || {}).task; return 'dataset ' + sp.dataset_id + ' episode ' + sp.episode + (t ? ' (' + t + ')' : '') + ', signal ' + sp.signal; }
        const r = runs.find((x) => x.id === sp.run_id) || {};
        if (r.kind === 'replay') return 'replay record ' + sp.run_id + (r.source_text ? ' (original source: ' + r.source_text.replace(/ \([a-z]+\)$/, '') + ')' : '') + ', signal ' + sp.signal;
        return 'run ' + sp.run_id + (r.backend || r.mode ? ' (' + [r.backend, r.mode].filter(Boolean).join(', ') + ')' : '') + ', signal ' + sp.signal;
      }
      const planKeyNow = () => JSON.stringify(specFromForm());

      // ---------------------------------------------------------------------------- form wiring
      function syncForm() {
        srcTypeSel.value = ui.srcType; dsSel.value = ui.dataset; epInp.value = String(ui.episode); dsSig.value = ui.dsSignal; runSel.value = ui.run; runSig.value = ui.runSignal;
        armSel.value = ui.arm || 'arm_right'; startInp.value = ui.start; endInp.value = ui.end; speedInp.value = ui.speed;
        speedInp.setAttribute('max', String(curSpeedMax()));
        VH.setChildren(speedLbl, 'Speed (0.05-' + fmtLim(curSpeedMax()) + (curSpeedMax() === 1 ? ', 1 = as recorded' : ', 1 = as recorded; this target is limited') + ') ');
        const ds = ui.srcType === 'dataset';
        for (const l of dsLabels) l.hidden = !ds;
        for (const l of runLabels) l.hidden = ds;
        const sigText = ds ? 'Signal: ' + SIGNAL_HELP.state + ' ' + SIGNAL_HELP.action : 'Signal: ' + SIGNAL_HELP.measured + ' ' + SIGNAL_HELP.commanded;
        sigHelp.setHelp(sigText);
      }
      function defaultArm() {
        if (ui.arm) return;
        if (ui.srcType === 'dataset') { const d = datasets.find((x) => x.id === ui.dataset); ui.arm = (d && (d.active_arm || (d.arms || [])[0])) || 'arm_right'; } else {
          const r = runs.find((x) => x.id === ui.run); ui.arm = r && r.arm ? 'arm_' + r.arm.replace(/^arm_/, '') : 'arm_right';
        }
      }
      function onForm(resetArm) {
        ui.plan = null; ui.planKey = null; VH.clear(planBox); VH.clear(formMsg);
        if (resetArm) { ui.arm = ''; defaultArm(); }
        saveForm(); syncForm(); refreshButtons(); updateJobDiff();
      }
      srcTypeSel.addEventListener('change', () => { ui.srcType = srcTypeSel.value; onForm(true); });
      dsSel.addEventListener('change', () => { ui.dataset = dsSel.value; ui.episode = 0; onForm(true); });
      epInp.addEventListener('input', () => { ui.episode = parseInt(epInp.value, 10); onForm(false); });
      dsSig.addEventListener('change', () => { ui.dsSignal = dsSig.value; onForm(false); });
      runSel.addEventListener('change', () => { ui.run = runSel.value; onForm(true); });
      runSig.addEventListener('change', () => { ui.runSignal = runSig.value; onForm(false); });
      armSel.addEventListener('change', () => { ui.arm = armSel.value; onForm(false); });
      startInp.addEventListener('input', () => { ui.start = startInp.value; onForm(false); });
      endInp.addEventListener('input', () => { ui.end = endInp.value; onForm(false); });
      speedInp.addEventListener('input', () => { ui.speed = speedInp.value; onForm(false); });
      defaultArm();

      // ---------------------------------------------------------------------------- plan
      async function doPlan() {
        const prob = formProblem();
        if (prob) { VH.setChildren(formMsg, VH.notice(prob, 'bad')); return; }
        ui.planBusy = true; refreshButtons();
        VH.setChildren(formMsg, VH.loadingBox('Planning (offline: nothing is sent to any robot)...'));
        VH.clear(planBox);
        const key = planKeyNow();
        const r = await act('plan', { spec: specFromForm() });
        ui.planBusy = false;
        if (ctx.gone) return;
        if (r.ok) { ui.plan = r.data.plan; ui.planKey = key; ui.planSpec = specFromForm(); VH.clear(formMsg); renderPlan(); } else { ui.plan = null; ui.planKey = null; renderRefusal(r); }
        refreshButtons();
      }
      planBtn.addEventListener('click', doPlan);
      // arriving from "Replay on robot": Plan runs by itself once, on the mock target with its stack up (planning sends nothing to any robot)
      function maybeAutoPlan(d) {
        if (!ui.entry || ui.autoPlanned || ui.plan || ui.planBusy || jobActive() || !isController()) return;
        const t = tgt();
        if (!t || isRealT(t)) return;
        const hwOk = !!(t.status && t.status.agent && t.status.agent.hardware_ok), rosOk = !!(d && d.ros && d.ros.available);
        if (!t.allow_motion || !rosOk || formProblem()) return;
        if (!hwOk) {
          if (!ui.autoHint) { ui.autoHint = true; VH.setChildren(formMsg, h('p', { class: 'muted', id: 'auto-plan-hint' }, 'Start the mock stack (above), then Plan.')); }
          return;
        }
        ui.autoPlanned = true; ui.autoHint = false;
        doPlan();
      }
      function renderRefusal(r) {
        const box = h('div', { class: 'step' }, h('h3', null, 'Plan refused'), h('p', { id: 'plan-reason', class: 'outcome-fail' }, r.message));
        const d = r.data || {};
        if (VH.isNum(d.suggested_speed)) {
          box.appendChild(h('p', null, 'Suggested speed: ' + d.suggested_speed + '. ', h('button', { type: 'button', class: 'small', id: 'use-suggested', onclick: () => {
            ui.speed = String(d.suggested_speed); syncForm(); ui.plan = null; VH.clear(planBox); VH.clear(formMsg); refreshButtons(); } }, 'Use speed ' + d.suggested_speed)));
        }
        if (Array.isArray(d.checks) && d.checks.length) box.appendChild(checksList(d.checks));
        VH.clear(formMsg);
        VH.setChildren(planBox, box);
      }
      // failed checks are shown in full; the passing ones sit under a fold "N checks ok"
      function checksList(checks) {
        const li = (c) => { const pc = VH.plainCheck(c); return h('li', { class: c.ok ? 'ok' : 'fail', title: pc.raw }, (c.ok ? 'OK    ' : 'FAIL  ') + pc.label + (pc.detail ? ': ' + pc.detail : '')); };
        const bad = checks.filter((c) => !c.ok), good = checks.filter((c) => c.ok);
        const box = h('div', { class: 'checks-wrap' });
        if (bad.length) box.appendChild(h('ul', { class: 'checks' }, bad.map(li)));
        if (good.length) box.appendChild(VH.fold('robot:plan-checks-ok', good.length + ' check' + (good.length === 1 ? '' : 's') + ' ok', h('ul', { class: 'checks' }, good.map(li))));
        return box;
      }
      // the path check of a plan or of a job's await event: result (ok / refused / not run yet), number of states, detail, stages, what it does not cover
      function pathCheckNode(pc) {
        if (!pc || typeof pc !== 'object') return null;
        const lim = pc.approach_max_deg, arr = Array.isArray(pc.approach_deg) ? pc.approach_deg : [];
        const over = (v) => VH.isNum(v) && VH.isNum(lim) && Math.abs(v) > lim;
        const word = pc.ok === false ? 'NOT OK (refused)' : (pc.ok === true ? 'OK' : 'not run yet (it runs against the live robot when the job starts)');
        const box = h('div', { class: 'pathcheck' + (pc.ok === false ? ' fail' : ''), id: 'path-check' },
          h('strong', null, 'Path check: ' + word + (pc.required === false ? ' (not required)' : '')));
        if (VH.isNum(pc.checked_states)) box.appendChild(h('p', null, 'States checked: ' + pc.checked_states + (VH.isNum(pc.joints_sent) ? ' (' + pc.joints_sent + ' joints of the cell sent to the collision service)' : '') + '.'));
        if (arr.length) box.appendChild(h('p', null, 'Approach distance per joint (deg' + (VH.isNum(lim) ? ', limit ' + VH.num(lim, 1) + ' deg' : '') + '): ',
          arr.map((v, i) => h('span', { class: over(v) ? 'over' : '' }, 'joint' + (i + 1) + ' ' + VH.num(Math.abs(v), 1) + (over(v) ? ' (over the limit)' : '') + (i < arr.length - 1 ? ', ' : '')))));
        if (pc.detail) box.appendChild(h('p', null, 'Collision check: ' + pc.detail));
        const stages = pc.stages && typeof pc.stages === 'object' ? pc.stages : null;
        if (stages) for (const k of Object.keys(stages)) {
          const sg = stages[k] || {};
          box.appendChild(h('p', { class: 'small-text', dataset: { stage: k } }, 'Stage ' + k + ': ' + (sg.ok === false ? 'REFUSED' : (sg.ok ? 'OK' : '?')) + (VH.isNum(sg.checked_states) ? ', ' + sg.checked_states + ' states' : '') + (sg.detail ? ' - ' + sg.detail : '')));
        }
        box.appendChild(h('p', { class: 'muted small-text', id: 'path-check-coverage' }, CHECK_COVERAGE_TEXT));
        return box;
      }
      function renderPlan() {
        const p = ui.plan;
        if (!p) { VH.clear(planBox); return; }
        const src = p.source || {};
        const box = h('div', { class: 'step', id: 'plan-summary' });
        box.appendChild(h('h3', null, 'Plan ' + ((p.checks || []).every((c) => c.ok) ? '- all checks passed' : '- a check failed')));
        box.appendChild(VH.facts([
          ['Target / arm', p.target + ' / ' + p.arm],
          ['Source', ui.planSpec ? sourceText(ui.planSpec) : null],
          ['Replaying', ui.planSpec ? describeSource({ label: ui.planSpec.dataset_id ? 'dataset ' + ui.planSpec.dataset_id + ' episode ' + ui.planSpec.episode : (isReplayRecord(ui.planSpec.run_id) ? 'replay record ' + ui.planSpec.run_id : 'run ' + ui.planSpec.run_id), signal: ui.planSpec.signal, arm: ui.planSpec.arm,
            start_s: ui.planSpec.start_s, end_s: ui.planSpec.end_s, speed: ui.planSpec.speed }) : null],
          ['Duration', VH.dur(p.duration_s) + ' at speed ' + p.speed + ' (recorded data: ' + VH.dur(p.data_duration_s) + ', ease in ' + VH.num(p.ease_in_s, 1, ' s') + ', ease out ' + VH.num(p.ease_out_s, 1, ' s') + ')'],
          ['Peak velocity', VH.num(p.peak_vel, 3, ' rad/s') + ' of the limit ' + VH.num(p.max_vel, 3, ' rad/s') + ' (' + VH.pct(p.peak_vel / p.max_vel) + ')'],
          ['Peak acceleration', VH.num(p.peak_acc, 3, ' rad/s^2') + ' of the limit ' + VH.num(p.max_acc, 3, ' rad/s^2') + ' (' + VH.pct(p.peak_acc / p.max_acc) + ')'],
          ['Deviation from the recording', 'time-aligned ' + VH.num(p.dev_time_deg, 2, ' deg') + ', path ' + VH.num(p.dev_path_deg, 2, ' deg')],
          ['Start pose (deg)', fdeg(p.start_pose_deg)], ['End pose (deg)', fdeg(p.end_pose_deg)],
        ]));
        box.appendChild(h('h3', null, 'Checks'));
        box.appendChild(checksList(p.checks || []));
        const pcn = pathCheckNode(p.path_check);
        if (pcn) { box.appendChild(pcn); if (p.path_check.ok === false) box.appendChild(h('p', { class: 'outcome-fail', id: 'path-check-block' }, 'The path check failed: this plan cannot be started.')); }
        const pv = p.preview;
        if (pv && pv.t && pv.q) {
          const series = [];
          for (let j = 0; j < 6; j++) series.push({ name: 'joint' + (j + 1) + ' planned', color: VH.JOINT_COLORS[j], x: pv.t, y: pv.q.map((r) => r[j] * DEG) });
          if (p.recorded && p.recorded.t) for (let j = 0; j < 6; j++) series.push({ name: 'joint' + (j + 1) + ' recorded', color: VH.JOINT_COLORS[j], dash: true, width: 1, x: p.recorded.t, y: p.recorded.q.map((r) => r[j] * DEG) });
          box.appendChild(h('h3', null, 'Planned joint path'));
          box.appendChild(h('p', { class: 'muted small-text' }, 'Solid = the smoothed trajectory that would be sent, dashed = the recording.'));
          box.appendChild(VH.linePlot({ height: 260, xLabel: 'time (s)', yLabel: 'joint angle (deg)', series, yFmt: (v) => v.toFixed(1), xFmt: (v) => v.toFixed(1) }).el);
        }
        VH.setChildren(planBox, box);
      }

      // ---------------------------------------------------------------------------- start
      startBtn.addEventListener('click', async () => {
        if (!ui.plan || ui.planKey !== planKeyNow()) return;
        ui.startBusy = true; refreshButtons();
        ui.startPlan = ui.plan;
        const body = { spec: specFromForm() };
        if (curReal()) body.epoch = (realOf(tgt()) || {}).epoch;                 // the enable epoch (required by the server for the real target)
        ui.autoConfirm = !isRealT(tgt()) ? { t: Date.now(), nonce: null } : null;          // mock: the first Confirm of the job is sent for the operator (the same request, right after the start)
        const r = await act('start', body);
        ui.startBusy = false;
        if (ctx.gone) return;
        if (!r.ok) { ui.autoConfirm = null; VH.setChildren(formMsg, VH.notice('Not started: ' + r.message, 'bad')); }
        else VH.clear(formMsg);
        pollSoon();
      });
      function refreshButtons() {
        const d = dataOf(), t = tgt();
        const ctl = isController(), busy = jobActive() || ui.planBusy || ui.startBusy;
        const prob = formProblem();
        const sp = parseFloat(ui.speed);
        VH.setChildren(speedMsg, sp >= 0.05 && sp <= curSpeedMax() ? '' : 'Speed must be a number between 0.05 and ' + fmtLim(curSpeedMax()) + '.');
        VH.setChildren(startTargetEl, 'Replay target: ' + (t ? (t.name === 'mock' ? 'Mock' : (t.name === 'real' ? 'Real robot' : t.name)) : '-'));
        planBtn.disabled = !ctl || busy || !!prob;
        VH.setChildren(formHint, prob && ctl && !busy && !(sp < 0.05 || sp > curSpeedMax() || isNaN(sp)) ? '(' + prob + ')' : '');
        let why = '';
        const canMove = !!(t && t.allow_motion);
        const rosOk = !!(d && d.ros && d.ros.available);
        const hwOk = !!(t && t.status && t.status.agent && t.status.agent.hardware_ok);
        if (!d) why = 'connecting...';
        else if (!ctl) why = 'read-only page';
        else if (!canMove) why = 'plan only, nothing can be started';
        else if (!rosOk) why = 'ROS is not available in the server';
        else if (isRealT(t) && !realOn(t)) why = 'real motion is not enabled: use "Enable real motion" above';
        else if (isRealT(t) && (realOf(t).arm || ui.arm) !== ui.arm) why = 'real motion is enabled for ' + realOf(t).arm + ', not ' + ui.arm;
        else if (!isRealT(t) && !hwOk) why = 'the stack is not up (hardware not reported ok)';
        else if (!ui.plan || ui.planKey !== planKeyNow()) why = 'plan first';
        else if (ui.plan.path_check && ui.plan.path_check.ok === false) why = 'the path check of the plan failed';
        else if (busy) why = 'a job is running';
        startBtn.disabled = !!why;
        VH.setChildren(startBtn, t && !isRealT(t) ? 'Confirm and start replay (mock)' : 'Start replay');
        VH.setChildren(startHint, why ? '(' + why + ')' : '');
      }

      // ---------------------------------------------------------------------------- control + ros + warnings
      let topKey = null;
      function renderTop(d) {
        const c = d.control || {};
        if (c.is_controller) ui.hadControl = true;
        const key = JSON.stringify([d.error, d.ros && d.ros.available, d.ros && d.ros.reason, d.warnings, c.is_controller, c.other_active, ui.askTake, VH.reloaded && !ui.hadControl]);
        if (key === topKey) return;                                       // rebuilt only when something changed, so a click is never lost
        topKey = key;
        VH.clear(rosBox);
        if (d.error) rosBox.appendChild(VH.notice(d.error, 'bad'));
        else if (d.ros && !d.ros.available) rosBox.appendChild(h('div', { class: 'notice bad', id: 'robot-ros-msg', role: 'alert' }, 'Replay and mock stack: ' + d.ros.reason));
        VH.clear(warnBox);
        for (const w of d.warnings || []) warnBox.appendChild(VH.notice('Replay and mock stack: ' + w));
        VH.clear(controlBox);
        if (c.is_controller) { controlBox.appendChild(VH.chip('You control this page', 'ok', 'Only the controlling page can start, confirm or plan. Stop and abort work from every page.')); return; }
        controlBox.appendChild(VH.chip('Read-only', 'warn'));
        if (VH.reloaded && !ui.hadControl) controlBox.appendChild(h('span', { class: 'outcome-fail', id: 'reload-hint' }, 'This page was reloaded: take control again.'));
        controlBox.appendChild(h('span', { class: 'muted' }, c.other_active ? 'Another screen controls the robot page.' : 'Nobody controls the robot page yet.'));
        const doTake = async (force) => {
          const r = await act('take_control', force ? { force: true } : {});
          if (r.ok) { ui.askTake = false; topKey = null; pollSoon(); return; }
          if (r.status === 409 && r.data && r.data.needs_force) { ui.askTake = true; topKey = null; update(dataOf()); return; }
          VH.setChildren(formMsg, VH.notice(r.message, 'bad'));
        };
        if (ui.askTake) {
          controlBox.appendChild(h('div', { class: 'step active', id: 'take-dialog', role: 'dialog', 'aria-label': 'Take control' },
            h('p', null, 'Another screen controls the robot page. Take control here?'),
            h('div', { class: 'row' }, h('button', { type: 'button', class: 'primary', id: 'btn-take-confirm', onclick: () => doTake(true) }, 'Take control'),
              h('button', { type: 'button', id: 'btn-take-cancel', onclick: () => { ui.askTake = false; topKey = null; update(dataOf()); } }, 'Cancel'))));
        } else {
          controlBox.appendChild(h('button', { type: 'button', class: 'small', id: 'btn-take', onclick: () => (c.other_active ? (ui.askTake = true, topKey = null, update(dataOf())) : doTake(false)) }, 'Take control'));
        }
      }

      // ---------------------------------------------------------------------------- target + status block (built on structure change, values updated in place)
      let statusKey = null, refs = {};
      function renderTargets(d) {
        const key = JSON.stringify([ui.target, (d.targets || []).map((t) => [t.name, t.allow_motion])]);
        if (renderTargets.key === key) return;
        renderTargets.key = key;
        VH.clear(targetBox);
        for (const t of d.targets || []) {
          const rb = h('input', { type: 'radio', name: 'robot-target', value: t.name, checked: t.name === ui.target });
          rb.addEventListener('change', () => { ui.target = t.name; ui.stackMsg = null; ui.plan = null; VH.clear(planBox); statusKey = null; renderTargets.key = null; ui.arm = ''; defaultArm(); ui.enableMsg = null; realKey = null; fitSpeed(true); saveForm(); syncForm(); update(dataOf()); });
          targetBox.appendChild(h('label', { class: (t.name === ui.target ? 'sel ' : '') + (t.allow_motion ? '' : 'dis'), dataset: { target: t.name } }, rb, ' ' + (t.name === 'mock' ? 'Mock' : (t.name === 'real' ? 'Real robot' : t.name))));
        }
      }
      // the status chip of a target without a stack of its own: what the target can really do right now
      function motionChip(t, tname) {
        if (!t.allow_motion) return null;                        // plan only is said once, by the line of the Replay tab
        if (isRealT(t)) {
          const rb = realOf(t);
          if (realOn(t)) return VH.chip(tname + ': real motion ENABLED for ' + (rb.arm || '?'), 'bad');
          return VH.chip(tname + ': motion possible after enabling', 'warn');
        }
        return VH.chip(tname + ': no stack to start from here', 'unk');
      }
      // ---------------------------------------------------------------------------- the real robot driver (its own systemd unit; a hub restart does not stop it)
      let rsKey = null, rsLogEl = null;
      const RS_WORD = { not_running: 'not running', starting: 'starting', running: 'running', stopping: 'stopping', failed: 'failed', outside: 'running outside the hub', unknown: 'unknown' };
      const RS_CLS = { not_running: 'unk', starting: 'warn', running: 'ok', stopping: 'warn', failed: 'bad', outside: 'warn', unknown: 'unk' };
      function rsInput() {
        const rs = (dataOf() || {}).real_stack || {}, df = rs.defaults || {};
        const dom = ui.rsDomain != null ? ui.rsDomain : String(df.domain_id), loc = ui.rsLocal != null ? ui.rsLocal : String(df.localhost_only);
        const domN = /^[0-9]{1,3}$/.test(String(dom).trim()) ? parseInt(dom, 10) : NaN;
        const locN = String(loc).trim() === '0' ? 0 : (String(loc).trim() === '1' ? 1 : NaN);
        return { dom, loc, domN, locN, ok: domN >= 0 && domN <= 232 && (locN === 0 || locN === 1) };
      }
      async function rsAct(name, args) {
        ui.rsBusy = true; ui.rsMsg = null; ui.rsPending = null; rsKey = null; renderRealStack(dataOf());
        const r = await act(name, args);
        ui.rsBusy = false;
        if (r.ok) { ui.rsMsg = { ok: true, text: name === 'start_real_stack' ? 'The driver unit was started; waiting for its ros2_control_node...' : 'The driver was stopped.' }; if (name === 'start_real_stack') { ui.rsDomain = null; ui.rsLocal = null; } }
        else ui.rsMsg = { ok: false, text: (name === 'start_real_stack' ? 'Not started: ' : 'Not stopped: ') + r.message };
        rsKey = null; pollSoon(); renderRealStack(dataOf());
      }
      function renderRealStack(d) {
        const rs = (d || {}).real_stack;
        if (!rs || !rs.available) { VH.clear(rsBox); rsKey = null; rsLogEl = null; return; }
        const ctl = isController(), inp = rsInput(), st = rs.state;
        const key = JSON.stringify([st, rs.pid, rs.domain_id, rs.since, rs.text, rs.outside, rs.defaults, ui.rsPending, ui.rsBusy, ui.rsMsg, ctl]);          // the two fields are not in the key: a poll must not rebuild them while the operator types
        if (key !== rsKey) {
          rsKey = key;
          const box = h('div', { class: 'card', id: 'real-stack-card' });
          const headRow = h('div', { class: 'row rs-row' }, h('h3', null, 'Real robot driver'), VH.chip(RS_WORD[st] || st, RS_CLS[st] || 'unk'));
          box.appendChild(headRow);
          box.appendChild(VH.fold('robot:rs-cmd', 'Launch command', h('p', { class: 'muted small-text', id: 'real-stack-cmd' }, 'Runs the terminal command ', h('code', null, rs.command), ' as its own systemd user unit ', h('code', null, rs.unit), '; a restart of this hub does not stop it. Stop it here or in a terminal: ', h('code', null, 'systemctl --user stop ' + rs.unit), '.'), { id: 'real-stack-cmd-fold' }));
          let line = null;
          if (st === 'running') line = 'Running: ros2_control_node pid ' + rs.pid + ', ROS domain ' + rs.domain_id + ', since ' + (rs.since || '?') + '.';
          else if (st === 'starting') line = 'Starting (unit active, no ros2_control_node yet)' + (rs.domain_id != null ? ', ROS domain ' + rs.domain_id : '') + (rs.since ? ', since ' + rs.since : '') + '.';
          else if (st === 'stopping') line = 'Stopping...';
          else if (st === 'failed') line = 'The driver unit ended without a stop request. See its journal below.';
          else if (st === 'outside' || st === 'unknown') line = rs.text;
          if (st === 'outside' && rs.domain_id != null) {               // the outside driver's domain and the launch form's domain are labelled apart: they are not the same thing
            // one line (the launch form below carries its own "Launch settings:" label); the server's sentence would repeat pid and domain
            box.appendChild(h('p', { id: 'real-stack-outside-domain', title: line || null }, h('strong', null, 'Running outside the hub: domain ' + rs.domain_id), (rs.pid ? ' (pid ' + rs.pid + ')' : '') + '. Stop it in its terminal.'));
          } else if (line) box.appendChild(h('p', { id: 'real-stack-state', class: st === 'failed' ? 'outcome-fail' : null, role: st === 'failed' ? 'alert' : null }, line));
          const canStart = ctl && (st === 'not_running' || st === 'failed') && !ui.rsBusy;
          const canStop = ctl && (st === 'running' || st === 'starting') && !ui.rsBusy;
          const domEl = h('input', { id: 'real-stack-domain', type: 'number', min: '0', max: '232', step: '1' });
          const locEl = h('select', { id: 'real-stack-local' }, [h('option', { value: '1' }, '1 (this computer only)'), h('option', { value: '0' }, '0 (LAN visible)')]);
          domEl.value = String(inp.dom); locEl.value = String(inp.loc);
          domEl.disabled = locEl.disabled = !(st === 'not_running' || st === 'failed') || ui.rsBusy;
          domEl.addEventListener('input', () => { ui.rsDomain = domEl.value; refreshRsButtons(); });
          locEl.addEventListener('change', () => { ui.rsLocal = locEl.value; refreshRsButtons(); });
          const invalidEl = h('div', { class: 'outcome-fail small-text', id: 'real-stack-invalid', role: 'alert' }, 'The domain must be a whole number from 0 to 232 and localhost only 0 or 1.');
          invalidEl.hidden = inp.ok;
          const startB = h('button', { type: 'button', id: 'btn-real-stack-start', class: 'primary small' }, 'Start the real robot driver');
          const stopB = h('button', { type: 'button', id: 'btn-real-stack-stop', 'data-no-busy': '', class: 'small' }, 'Stop the real robot driver');
          const refreshRsButtons = () => { const i = rsInput(); startB.disabled = !(canStart && i.ok); invalidEl.hidden = i.ok; };
          startB.disabled = !(canStart && inp.ok); stopB.disabled = !canStop;
          startB.addEventListener('click', () => { const i = rsInput(); if (!i.ok) return; ui.rsPending = { kind: 'start', domain: i.domN, local: i.locN }; ui.rsMsg = null; rsKey = null; renderRealStack(dataOf()); });
          stopB.addEventListener('click', () => { ui.rsPending = { kind: 'stop' }; ui.rsMsg = null; rsKey = null; renderRealStack(dataOf()); });
          box.appendChild(h('div', { class: 'row' }, h('span', { class: 'muted', id: 'real-stack-launch-label' }, 'Launch settings:'), h('label', null, 'ROS domain id ', domEl), h('label', null, 'ROS_LOCALHOST_ONLY ', locEl),
            ui.rsBusy ? VH.chip('working...', 'warn') : null, startB, stopB,
            h('span', { class: 'muted small-text', id: 'real-stack-source', title: (rs.defaults || {}).source === 'last' ? 'The two fields hold the values of the last start.' : 'The two fields hold the defaults from config/targets.yaml.' }, (rs.defaults || {}).source === 'last' ? 'values of the last start' : 'from config/targets.yaml'),
            !ctl ? h('span', { class: 'muted small-text', id: 'real-stack-hint' }, 'read-only: take control of this page first') : null));
          box.appendChild(invalidEl);
          if (ui.rsMsg && (!ui.rsMsg.ok || st === 'starting' || st === 'not_running')) box.appendChild(h('div', { id: 'real-stack-msg', class: 'small-text ' + (ui.rsMsg.ok ? 'muted' : 'outcome-fail'), role: ui.rsMsg.ok ? null : 'alert' }, ui.rsMsg.text));
          const pend = ui.rsPending;
          if (pend && pend.kind === 'start') {
            const go = h('button', { type: 'button', class: 'primary', id: 'real-stack-start-confirm' }, 'Start the driver');
            const cancel = h('button', { type: 'button', id: 'real-stack-start-cancel' }, 'Cancel');
            go.addEventListener('click', () => rsAct('start_real_stack', { domain_id: pend.domain, localhost_only: pend.local }));
            cancel.addEventListener('click', () => { ui.rsPending = null; rsKey = null; renderRealStack(dataOf()); });
            box.appendChild(h('div', { class: 'card confirm', id: 'real-stack-confirm-start', role: 'alertdialog', 'aria-label': 'Start the real robot driver' }, h('h4', null, 'Start the real robot driver?'),
              h('p', { id: 'real-stack-confirm-what' }, String(rs.start_confirm || '').replace('{domain}', String(pend.domain))), h('div', { class: 'row' }, go, cancel)));
          } else if (pend && pend.kind === 'stop') {
            const go = h('button', { type: 'button', class: 'primary', id: 'real-stack-stop-confirm', 'data-no-busy': '' }, 'Stop the driver');
            const cancel = h('button', { type: 'button', id: 'real-stack-stop-cancel' }, 'Cancel');
            go.addEventListener('click', () => rsAct('stop_real_stack', {}));
            cancel.addEventListener('click', () => { ui.rsPending = null; rsKey = null; renderRealStack(dataOf()); });
            box.appendChild(h('div', { class: 'card confirm', id: 'real-stack-confirm-stop', role: 'alertdialog', 'aria-label': 'Stop the real robot driver' }, h('h4', null, 'Stop the real robot driver?'),
              h('p', { id: 'real-stack-confirm-what' }, rs.stop_confirm || ''), h('div', { class: 'row' }, go, cancel)));
          }
          if (st === 'starting' || st === 'running' || st === 'stopping' || st === 'failed') {
            rsLogEl = h('pre', { class: 'log', id: 'real-stack-log' });
            const det = h('details', { class: 'logbox' }, h('summary', null, 'Driver log (journal)'), rsLogEl);
            det.open = st === 'failed' || ui.rsLogOpen === true;
            det.addEventListener('toggle', () => { ui.rsLogOpen = det.open; });
            box.appendChild(det);
          } else rsLogEl = null;
          VH.setChildren(rsBox, box);
        }
        if (rsLogEl) { const txt = (rs.journal || []).join('\n'); if (rsLogEl._txt !== txt) { rsLogEl.textContent = txt; rsLogEl._txt = txt; } }
      }
      // ---------------------------------------------------------------------------- the mock stack: ONE compact row under the status strip (all three tabs reach it)
      let mockKey = null, mockLog = null;
      function renderMockRow(d) {
        const t = (d.targets || []).find((x) => x.kind === 'mock' || (!x.kind && x.name === 'mock'));
        if (!t || !t.can_start_stack) { mockRow.hidden = true; VH.clear(mockRow); mockKey = null; mockLog = null; return; }
        mockRow.hidden = false;
        const st = t.status || {}, ag = st.agent || null, stack = st.stack || { state: 'none' };
        const ctl = isController(), rosOk = !!(d.ros && d.ros.available);
        const key = JSON.stringify([t.name, stack.state, stack.returncode, !!(ag && ag.hardware_ok), ui.stackBusy, ctl, rosOk, jobActive(), ui.stackMsg]);
        if (key !== mockKey) {
          mockKey = key;
          const word = stack.state === 'running' ? (ag && ag.hardware_ok ? 'running' : 'starting') : (stack.state === 'exited' ? 'exited (code ' + VH.any(stack.returncode) + ')' : 'not running');
          const startS = h('button', { type: 'button', id: 'btn-stack-start', class: 'small' }, 'Start ' + t.name + ' stack');
          const stopS = h('button', { type: 'button', id: 'btn-stack-stop', 'data-no-busy': '', class: 'small' }, 'Stop ' + t.name + ' stack');
          startS.disabled = !ctl || ui.stackBusy || stack.state === 'running' || !rosOk;
          stopS.disabled = !ctl || ui.stackBusy || stack.state !== 'running' || jobActive();
          // the answer of a stack start / stop is kept in ui.stackMsg (this row is rebuilt on a change: a message held only in it would vanish)
          const stackAnswer = (what, r) => { ui.stackMsg = r.ok ? (what === 'start' ? { ok: true, target: t.name, text: 'Stack started; waiting for the hardware to report...' } : null)
            : { ok: false, target: t.name, text: (what === 'start' ? 'Stack not started: ' : 'Stack not stopped: ') + r.message }; };
          startS.addEventListener('click', async () => { ui.stackBusy = true; ui.stackMsg = null; mockKey = null; update(dataOf()); const r = await act('start_stack', { target: t.name }); ui.stackBusy = false; stackAnswer('start', r); mockKey = null; pollSoon(); update(dataOf()); });
          stopS.addEventListener('click', async () => { ui.stackBusy = true; ui.stackMsg = null; mockKey = null; update(dataOf()); const r = await act('stop_stack', { target: t.name }); ui.stackBusy = false; stackAnswer('stop', r); mockKey = null; pollSoon(); update(dataOf()); });
          const sm = ui.stackMsg && ui.stackMsg.target === t.name && !(ui.stackMsg.ok && ag && ag.hardware_ok) ? ui.stackMsg : null;
          const msg = h('span', { class: 'small-text ' + (sm && !sm.ok ? 'outcome-fail' : 'muted'), id: 'stack-msg', role: sm && !sm.ok ? 'alert' : null }, sm ? sm.text : '');
          mockLog = h('pre', { class: 'log', id: 'stack-log' });
          const det = h('details', { class: 'logbox fold', id: 'stack-log-fold' }, h('summary', null, 'Stack log'), mockLog);
          det.open = ui.logOpen;
          det.addEventListener('toggle', () => { ui.logOpen = det.open; });
          VH.setChildren(mockRow, h('div', { class: 'row', id: 'mock-stack-line' }, h('strong', null, 'Mock stack'),
            VH.chip(word, word === 'running' ? 'ok' : (word === 'starting' ? 'warn' : (word.startsWith('exited') && stack.returncode !== 0 ? 'bad' : 'unk'))),
            ui.stackBusy ? VH.chip('working...', 'warn') : null, startS, stopS, jobActive() ? h('span', { class: 'muted small-text', id: 'stop-stack-hint' }, 'stop the replay first') : null, msg), det);
        }
        const lines = (d.stack_log || {})[t.name];
        if (mockLog && lines) { const txt = lines.join('\n'); if (mockLog._txt !== txt) { mockLog.textContent = txt; mockLog._txt = txt; } }
      }
      function renderStatus(d) {
        const t = tgt();
        if (!t) { VH.setChildren(statusBox, VH.empty('No such target.')); return; }
        const st = t.status || {}, ag = st.agent || null;
        const key = JSON.stringify([t.name, st.available, st.reason, (st.stack || {}).state, (ag || {}).hardware, ag && Object.keys(ag.arms || {}).map((a) => [a, ag.arms[a].trajectory_publishers]), ui.stackBusy, st.agent_running, isController(), (dataOf().ros || {}).available, jobActive(), (st.stack || {}).returncode, !!(ag && ag.hardware_ok), t.allow_motion, isRealT(t) && [realOn(t), (realOf(t) || {}).arm], ui.stackMsg]);
        if (key !== statusKey) {
          statusKey = key;
          refs = { joints: {}, age: {}, act: {} };
          const box = h('div');
          const rosInfo = dataOf().ros || {};
          const tname = t.name === 'mock' ? 'Mock' : (t.name === 'real' ? 'Real robot' : t.name);
          box.appendChild(h('div', { class: 'row', id: 'status-line' }, rosInfo.available ? VH.chip('ROS available', 'ok') : h('span', { class: 'outcome-fail', id: 'status-ros' }, rosInfo.reason || 'ROS is not available'),
            t.can_start_stack ? null : motionChip(t, tname)));          // the state of the mock stack is in the shared mock stack row
          box.appendChild(sideBySide(t));
          if (st.available === false && st.reason && t.allow_motion) box.appendChild(VH.notice(st.reason, 'bad'));          // a plan-only target: the Replay tab line says it
          // the mock stack (state, Start / Stop, log) is the shared row under the status strip: renderMockRow
          if (t.can_start_stack) { /* nothing here */
          } else if (t.allow_motion && !isRealT(t)) box.appendChild(VH.notice('No stack can be started for this target from here.', 'info'));
          // hardware
          if (ag && ag.hardware && ag.hardware.length) {
            box.appendChild(VH.fold('robot:hardware', 'Hardware components (' + ag.hardware.length + ')', VH.dataTable({ rows: ag.hardware, columns: [{ key: 'name', label: 'Component', value: (c) => c.name }, { key: 'class_type', label: 'Plugin (class_type)', value: (c) => c.class_type }, { key: 'state', label: 'State', value: (c) => c.state }] }).el, { id: 'robot-hardware' }));
          }
          // arms
          if (ag) {
            const tb = h('table', { class: 'data' }, h('thead', null, h('tr', null, h('th', null, 'Arm'), h('th', null, 'Action server'), h('th', { class: 'num' }, 'Joint angles (deg)'), h('th', { class: 'num' }, 'Age'), h('th', null, 'Other publishers'))));
            const body = h('tbody');
            for (const arm of Object.keys(ag.arms || {})) {
              const a = ag.arms[arm];
              const jc = h('td', { class: 'num' }), ac = h('td', { class: 'num' }), actc = h('td');
              refs.joints[arm] = jc; refs.age[arm] = ac; refs.act[arm] = actc;
              const pubs = a.trajectory_publishers;
              body.appendChild(h('tr', null, h('td', null, arm), actc, jc, ac,
                h('td', null, Array.isArray(pubs) && pubs.length ? h('span', { class: 'outcome-fail', title: a.trajectory_topic }, 'WARNING: ' + pubs.length + ' publisher(s) on ' + a.trajectory_topic + ': ' + pubs.join(', ')) : (pubs == null ? 'unknown' : 'none'))));
            }
            tb.appendChild(body);
            box.appendChild(h('h3', null, 'Arms'));
            box.appendChild(h('div', { class: 'tablewrap' }, tb));
          } else if (t.allow_motion && !isRealT(t)) box.appendChild(VH.notice(st.agent_running ? 'Waiting for the first status of the target agent...' : 'The target agent is not running yet.', 'info'));
          VH.setChildren(statusBox, box);
        }
        // live values: a stopped stack or a joint state older than 2 s is shown greyed as stale, and the action server as unknown
        if (ag) for (const arm of Object.keys(ag.arms || {})) {
          const a = ag.arms[arm];
          const age = a.joint_age_s;
          const stackDown = t.can_start_stack && (st.stack || {}).state !== 'running';
          const stale = stackDown || !VH.isNum(age) || age > 2.0;
          if (refs.joints[arm]) { refs.joints[arm].textContent = radDeg(a.joints); refs.joints[arm].className = 'num' + (stale ? ' stale' : ''); }
          if (refs.age[arm]) refs.age[arm].textContent = stale ? 'stale (' + (VH.isNum(age) ? (age >= 10 ? age.toFixed(0) : age.toFixed(1)) + ' s' : 'no data') + ')' : (age * 1000).toFixed(0) + ' ms';
          if (refs.age[arm]) refs.age[arm].className = 'num' + (stale ? ' stale' : '');
          if (refs.act[arm]) VH.setChildren(refs.act[arm], stale ? VH.chip('unknown', 'unk', 'The stack is not running or the joint state is stale') : (a.action_available ? VH.chip('available', 'ok') : VH.chip('not available', 'bad')));
        }
      }

      // ---------------------------------------------------------------------------- job panel
      let jobKey = null, live = null, policyLive = null, policyJob = false;
      const liveRefs = {};
      function stepsBar(state, aw, jobOf) {
        const order = ['confirm', 'approach', 'replay'];
        const doneUpTo = { planning: -1, awaiting_confirm: 0, approach_wait: 1, approaching: 1, replay_wait: 2, replaying: 2, finished: 3 }[state];
        const row = h('div', { class: 'row', id: 'steps-bar' });
        const observePolicy = policyJob && ((jobOf && jobOf.spec) || {}).mode === 'observe';          // observe has no approach step: it never moves the arm
        const labels = policyJob ? (observePolicy ? VH.policy.STEP_LABELS_OBSERVE : VH.policy.STEP_LABELS) : STEP_LABELS;
        order.forEach((s, i) => { if (observePolicy && s === 'approach') return; row.appendChild(VH.chip(labels[s], i < (doneUpTo != null ? doneUpTo : -1) ? 'ok' : (aw && aw.step === s ? 'warn' : ((state === 'approaching' && s === 'approach') || (state === 'replaying' && s === 'replay') ? 'run' : 'unk')))); });
        return row;
      }
      function warningsNode(hasCheck) { const ul = h('ul', { class: 'warnlist', id: 'standing-warnings' }); for (const w of warnTexts(hasCheck)) ul.appendChild(h('li', null, w)); return ul; }
      // what is replayed: source, signal, arm, slice, speed (the same words in the plan summary, every step and the run record)
      function describeSource(si) {
        if (!si) return null;
        const slice = (VH.isNum(si.start_s) && si.start_s > 0) || VH.isNum(si.end_s) ? (VH.isNum(si.start_s) ? si.start_s : 0) + ' s to ' + (VH.isNum(si.end_s) ? si.end_s + ' s' : 'the end') : 'whole recording';
        return si.label + ', signal ' + si.signal + ', ' + String(si.arm).replace('arm_', '') + ' arm, ' + slice + ', speed ' + si.speed;
      }
      // each step shows exactly the values its await event carries, with their own names
      function awaitFacts(aw, t) {
        const items = [['Replaying', describeSource(aw.source_info)], ['Arm', aw.arm], ['Live pose (deg)', fdeg(aw.live_deg)], ['Start pose (deg)', fdeg(aw.start_deg)],
          ['Difference per joint (deg)', fdeg(aw.diff_deg)], ['Max difference', VH.isNum(aw.max_diff_deg) ? VH.num(aw.max_diff_deg, 2, ' deg') : null]];
        if (aw.step === 'confirm') {
          items.push(['Approach needed', aw.approach_needed == null ? null : (aw.approach_needed ? 'yes: the arm first moves to the start pose' : 'No approach needed: the arm is at the start pose (only two confirmations: Confirm, then Start replay)')]);
          if (aw.approach_needed) items.push(['Approach first', VH.isNum(aw.approach_estimate_s) ? 'about ' + Math.round(aw.approach_estimate_s) + ' s, before the replay starts' : 'The approach duration is shown in the next step.']);
          items.push(['Replay duration (after the approach)', VH.isNum(aw.replay_duration_s) ? VH.dur(aw.replay_duration_s) : null]);
        } else if (aw.step === 'approach') {
          items.push(['Approach duration', VH.isNum(aw.approach_duration_s) ? VH.dur(aw.approach_duration_s) : null], ['Peak velocity', VH.isNum(aw.peak_vel) ? VH.num(aw.peak_vel, 3, ' rad/s') : null],
            ['Max joint travel', VH.isNum(aw.max_joint_travel_deg) ? VH.num(aw.max_joint_travel_deg, 1, ' deg') : null]);
        } else if (aw.step === 'replay') {
          items.push(['Replay duration', VH.isNum(aw.replay_duration_s) ? VH.dur(aw.replay_duration_s) : null], ['Remaining distance to the start pose', VH.isNum(aw.remaining_distance_deg) ? VH.num(aw.remaining_distance_deg, 2, ' deg') : null]);
        }
        const pubs = aw.other_publishers || aw.pubs;
        if (Array.isArray(pubs) && pubs.length) items.push(['Other publishers on the controller topic', h('span', { class: 'outcome-fail' }, pubs.join(', '))]);
        return VH.facts(items.filter((x) => x[1] !== null && x[1] !== undefined));
      }
      const estopBlock = (id, sub) => h('div', { class: 'estop-block', id, role: 'alert' }, 'STOP NOT CONFIRMED. If the arm moves, press the E-STOP.', sub ? h('span', { class: 'sub' }, sub) : null);
      // a previous goal of the real robot whose fate is not settled: nobody can enable motion; same E-STOP level warning as a stop that was not confirmed
      function unresolvedBlock(rb, id) {
        const u = rb && rb.guard && rb.guard.unresolved;
        if (!u) return null;
        const why = typeof u === 'object' ? (u.detail || u.reason || u.text) : u;
        const box = h('div', { id }, estopBlock(id + '-block', 'A previous motion of the real arm is not settled' + (typeof why === 'string' && why ? ': ' + why : '.')));
        if (typeof u === 'object') box.appendChild(h('details', { class: 'logbox' }, h('summary', null, 'Details'), VH.kvTable(u)));
        return box;
      }
      function confirmStep(step, aw, job) {
        const t = tgt() || { name: aw.target || '?', ros_domain_id: '?', ros_localhost_only: '?', allow_motion: false, expected_hardware: '?' };
        const card = h('div', { class: 'step active', id: 'step-' + step, dataset: { step, nonce: aw.nonce } });
        const pol = job.kind === 'policy' && VH.policy;
        card.appendChild(h('h3', null, 'Step ' + (pol ? VH.policy.STEP_LABELS : STEP_LABELS)[step]));
        card.appendChild(sideBySide(t, 'Target of this job'));
        card.appendChild(pol ? VH.policy.awaitFacts(aw, job) : awaitFacts(aw, t));
        const real = jobIsReal(job), jt = jobTarget(job);
        // the await event carries the LIVE result of the job's path check; the plan event only the placeholder from before the job started
        const pc = (aw.path_check && typeof aw.path_check === 'object') ? aw.path_check : ((job.plan && job.plan.path_check) || null);
        card.appendChild(pol ? VH.policy.warningsNode() : warningsNode(!!pc || real));
        liveRefs.countdown = h('div', { class: 'muted small-text', id: 'await-countdown' });
        card.appendChild(liveRefs.countdown);
        if (pc) { const pcn = pathCheckNode(pc); if (pcn) card.appendChild(pcn); }
        else if (real) card.appendChild(h('div', { class: 'notice bad', id: 'path-check-missing' }, 'The job did not report a path check result to this page. Do not continue unless you can see the result in the run log.'));
        const send = async () => {
          const body = { step, nonce: aw.nonce };
          if (real) body.epoch = (realOf(targetOf(dataOf(), job.target)) || {}).epoch;      // the epoch of the CURRENT enable, read at click time
          const r = await act('confirm', body);
          if (!r.ok) VH.setChildren(msg, VH.notice('Not confirmed: ' + r.message, 'bad')); else VH.clear(msg);
          pollSoon();
        };
        const msg = h('div', { id: 'confirm-msg' });
        const ctl = isController();
        let btn = null;
        const rbk = realOf(jt);
        if (real && !realOn(jt)) {
          // the enable dropped while this question is open: no button that could send anything, the reason instead
          card.appendChild(h('div', { class: 'notice bad', id: 'enable-dropped' }, 'Real motion is no longer enabled' + (rbk && rbk.disabled_reason ? ': ' + rbk.disabled_reason : '.') + ' Nothing will be sent. Abort this job and enable real motion again.'));
        } else if (real && pc && pc.ok === false) {
          card.appendChild(h('div', { class: 'notice bad', id: 'path-check-block' }, 'The path check failed: this cannot be started. Abort this job.'));
        } else if (step === 'confirm') { btn = h('button', { type: 'button', class: 'primary', id: 'btn-confirm', onclick: send }, 'Confirm'); btn.disabled = !ctl; }
        else { btn = VH.holdButton((pol ? VH.policy.STEP_LABELS : STEP_LABELS)[step].slice(2), send, { ms: HOLD_MS, cls: 'hold go', id: 'btn-' + step }); btn.disabled = !ctl; }
        const abort = h('button', { type: 'button', id: 'btn-abort', 'data-no-busy': '', onclick: async () => { VH.setChildren(msg, h('span', { class: 'muted', id: 'abort-wait' }, 'Aborting...')); const r = await VH.post('/api/robot/action', { action: 'abort' }); VH.clear(msg); if (!r.ok) VH.setChildren(msg, VH.notice(r.message, 'bad')); pollSoon(); } }, 'Abort (nothing moves)');
        card.appendChild(h('div', { class: 'row' }, btn, abort, step === 'confirm' || !btn ? null : h('span', { class: 'muted small-text' }, 'Hold the button for about ' + (HOLD_MS / 1000) + ' s. Letting go cancels.')));
        card.appendChild(msg);
        // mock replay started with "Confirm and start replay (mock)": this first confirmation is sent now (same request as the Confirm button); a refused
        // path check, other publishers, a real job or a later step leave the card to the operator
        const auto = ui.autoConfirm, pubsNow = aw.other_publishers || aw.pubs;
        if (step !== 'confirm') ui.autoConfirm = null;
        else if (auto && btn && !real && !pol && ctl && auto.nonce !== aw.nonce && !(pc && pc.ok === false) && !(Array.isArray(pubsNow) && pubsNow.length)) {
          ui.autoConfirm = null;
          card.appendChild(h('p', { class: 'muted small-text', id: 'auto-confirm-note' }, 'Confirmed by "Confirm and start replay (mock)".'));
          send();
        }
        return card;
      }
      const JOB_DIFFERS_TEXT = 'The form below shows a different selection than the running job.';
      // what the job runs, from its own spec
      function jobIdentity(job, jreal) {
        const sp = job.spec || {};
        const arm = job.arm || sp.arm;
        const src = sp.dataset_id ? 'dataset ' + sp.dataset_id + ' episode ' + sp.episode : (sp.run_id ? 'run ' + sp.run_id : (sp.model_id ? 'model ' + sp.model_id : null));
        const sig = sp.signal ? ', signal ' + sp.signal : (sp.mode ? ', ' + sp.mode : '');
        if (!job.target && !arm && !src) return null;
        return h('div', { class: 'row job-identity', id: 'job-identity' }, job.target ? VH.chip('target ' + job.target, jreal ? 'bad' : 'unk') : null, arm ? VH.chip(String(arm).replace('arm_', '') + ' arm', 'unk') : null,
          src ? h('span', { class: 'big' }, 'Source: ' + src + sig) : null);
      }
      // true when the form (target, arm, source) is not what the running replay job was started with
      function formDiffersFromJob(job) {
        if (!job || job.kind === 'policy' || !ACTIVE.includes(job.state)) return false;
        const sp = job.spec || {};
        if (!sp.target && !sp.arm) return false;
        const f = specFromForm();
        if (sp.target && f.target !== sp.target) return true;
        if (sp.arm && f.arm !== sp.arm) return true;
        if (sp.dataset_id != null) return f.dataset_id !== sp.dataset_id || f.episode !== sp.episode;
        if (sp.run_id != null) return f.run_id !== sp.run_id;
        return false;
      }
      function updateJobDiff() { if (liveRefs.differs) liveRefs.differs.hidden = !formDiffersFromJob((dataOf() || {}).job); }
      function renderJob(d) {
        const job = d.job || { state: 'idle' };
        const aw = job.awaiting;
        const jreal = jobIsReal(job), jrb = realOf(jobTarget(job));
        const key = [job.kind || 'replay', job.state, aw ? aw.nonce : '', job.run_dir || '', isController(), job.state === 'finished' && d.record ? 'rec' : '', jreal ? (realOn(jobTarget(job)) ? 'on' : 'off') : '',
          jreal && jrb && jrb.guard && jrb.guard.unresolved ? 'unres' : '', job.plan && job.plan.path_check ? String(job.plan.path_check.ok) : '', job.result ? JSON.stringify([job.result.status, job.result.reason, job.result.exit_code, job.result.standstill_verified, job.result.cancel_confirmed, job.result.suggested_speed, job.result.stopped_by]) : '', job.record && job.record.saved === false ? 'recbad:' + String(job.record.error) : ''].join('|');
        if (key !== jobKey) {
          jobKey = key; live = null;
          if (policyLive) { policyLive.destroy(); policyLive = null; }
          policyJob = job.kind === 'policy' && !!VH.policy;
          VH.clear(jobBox);
          if (job.state === 'idle') return;
          const card = h('div', { class: 'card', id: 'job-card', dataset: { state: job.state } });
          if (jreal) card.appendChild(h('div', { class: 'row' }, VH.chip('REAL ROBOT', 'bad')));
          if (jreal) { const ub = unresolvedBlock(jrb, 'job-unresolved'); if (ub) card.appendChild(ub); }
          card.appendChild(h('div', { class: 'row' }, h('h3', null, policyJob ? 'Model run (mock)' : 'Replay job'), VH.chip(job.state.replace('_', ' '), ACTIVE.includes(job.state) ? 'run' : 'unk')));
          // who this job is: its own arm, source and target (not the form's); one line when the form below shows something else
          const idRow = jobIdentity(job, jreal);
          if (idRow) card.appendChild(idRow);
          liveRefs.differs = h('p', { class: 'muted small-text', id: 'job-form-differs', hidden: true }, JOB_DIFFERS_TEXT);
          card.appendChild(liveRefs.differs);
          if (job.record && job.record.saved === false) {
            const fl = Array.isArray(job.record.fields) && job.record.fields.length ? ' (not saved: ' + job.record.fields.join(', ') + ')' : '';
            card.appendChild(h('div', { class: 'notice bad', id: 'job-record-unsaved', role: 'alert' }, 'The saved run record may be out of date: the hub could not write run.json' + fl + '. Reason: ' + String(job.record.error || 'unknown') + '. What this page shows is the live result; do not rely on the Runs page for this run.'));
          }
          if (job.state === 'planning') {
            card.appendChild(VH.notice('The job is starting: checking the hardware, the action server and the live joint states. Nothing moves yet.', 'info'));
          } else if (aw) {
            card.appendChild(stepsBar(job.state, aw, job));
            card.appendChild(confirmStep(aw.step, aw, job));
          } else if (policyJob && (job.state === 'approaching' || job.state === 'replaying')) {
            card.appendChild(stepsBar(job.state, null, job));
            policyLive = VH.policy.liveNode();
            card.appendChild(policyLive.el);
          } else if (job.state === 'approaching' || job.state === 'replaying') {
            card.appendChild(stepsBar(job.state, null, job));
            liveRefs.title = h('div', { id: 'live-title', class: 'big' });
            liveRefs.bar = h('div'); liveRefs.pbar = h('div', { class: 'pbar', id: 'live-bar' }, liveRefs.bar);
            liveRefs.err = h('div', { id: 'live-err' });
            card.appendChild(liveRefs.title); card.appendChild(liveRefs.pbar); card.appendChild(liveRefs.err);
            liveRefs.plotHost = h('div'); card.appendChild(liveRefs.plotHost);
            live = { phase: null, t: [], q: [], plot: null, lastT: -1 };
          } else if (job.state === 'finished' && policyJob) {
            card.appendChild(VH.policy.finishedNode(job, d.record));
          } else if (job.state === 'finished') {
            const res = job.result || {};
            card.appendChild(h('div', { class: 'row' }, h('span', { class: 'statusword ' + res.status, id: 'job-status' }, res.status || 'finished'), h('span', { id: 'job-reason' }, res.reason || '')));
            if (typeof res.suggested_speed === 'number') card.appendChild(h('p', null, 'Suggested speed: ' + res.suggested_speed));
            const rec = d.record;
            if (res.status === 'stopped' || res.status === 'failed') card.appendChild(standstillNode(Object.assign({}, rec || {}, res), jreal));
            if (rec) {
              const ap = rec.approach || {}, rp = rec.replay || {};
              const items = [];
              if (VH.goalText(ap)) items.push(['Approach', VH.goalText(ap)]);
              if (VH.goalText(rp)) items.push(['Replay', VH.goalText(rp)]);
              if (items.length) card.appendChild(VH.facts(items));
              if (rec.checks && rec.checks.length) card.appendChild(checksList(rec.checks));
              if (rec.hardware && rec.hardware.components && rec.hardware.components.length) card.appendChild(h('p', { class: 'muted small-text' }, 'Hardware at the start of the job: ' + rec.hardware.components.map((c) => c.name + ' = ' + c.class_type + ' (' + c.state + ')').join('; ')));
            }
            if (job.run_dir) {
              const id = String(job.run_dir).replace(/\/+$/, '').split('/').pop();
              card.appendChild(h('p', null, 'Run record: ', VH.runLink(id, id), ' (planned vs measured plot, checks, notes).'));
            }
          }
          jobBox.appendChild(card);
          // the page is tall for a real target (enable panel, source form, plan) and the awaited confirmation is at the bottom: bring it into view ONCE per question
          if (aw && aw.nonce && ui.scrolledNonce !== aw.nonce) {
            ui.scrolledNonce = aw.nonce;
            try { if (typeof card.scrollIntoView === 'function') card.scrollIntoView({ behavior: 'smooth', block: 'center' }); } catch (e) { /* scrolling is a convenience */ }
          }
        }
        updateJobDiff();
        if (policyLive) policyLive.update(job); else updateLive(job);
        if (liveRefs.countdown && aw && VH.isNum(job.await_remaining_s)) {
          const sec = Math.ceil(job.await_remaining_s);
          liveRefs.countdown.textContent = 'This confirmation expires in ' + Math.floor(sec / 60) + ':' + String(sec % 60).padStart(2, '0') + '. If nobody answers, the job is ended and nothing further is sent.';
        }
      }
      // what happened after a stop: verified standstill in words, or the red block when it was not confirmed
      function standstillNode(r, real) {
        const box = h('div', { id: 'standstill' });
        if (r.standstill_verified === false || r.cancel_confirmed === false) box.appendChild(estopBlock('estop-block-job'));
        else if (r.standstill_verified === true) box.appendChild(h('p', { class: 'outcome-success', id: 'standstill-ok' }, 'Standstill verified after ' + VH.num(r.time_to_standstill_s, 1) + ' s, travel after stop ' + VH.num(r.travel_after_stop_deg, 1) + ' deg.'));
        else if (real) box.appendChild(VH.notice('Standstill was not checked for this stop. Look at the arm and keep a hand on the E-STOP.', 'bad'));
        const items = [];
        if (VH.isNum(r.max_excursion_deg)) items.push(['Largest distance from the planned path', VH.num(r.max_excursion_deg, 2, ' deg')]);
        if (VH.isNum(r.worst_plan_dev_deg)) items.push(['Worst deviation from the plan', VH.num(r.worst_plan_dev_deg, 2, ' deg')]);
        if (items.length) box.appendChild(VH.facts(items));
        return box;
      }
      function updateLive(job) {
        if (!live || !(job.state === 'approaching' || job.state === 'replaying')) return;
        const p = job.last_progress;
        if (!p) return;
        const pct = p.total ? Math.min(100, (p.t / p.total) * 100) : 0;
        liveRefs.bar.style.width = pct.toFixed(0) + '%';
        liveRefs.title.textContent = (p.phase === 'approach' ? 'Approach to the start pose' : 'Replay') + ': ' + VH.num(p.t, 1) + ' s of ' + VH.num(p.total, 1) + ' s';
        liveRefs.err.textContent = 'Tracking error: ' + (VH.isNum(p.track_err_deg) ? p.track_err_deg.toFixed(2) + ' deg' : '-');
        if (live.phase !== p.phase) { live.phase = p.phase; live.t = []; live.q = []; live.lastT = -1; if (live.plot) { live.plot.destroy(); } live.plot = null; VH.clear(liveRefs.plotHost); }
        if (p.t !== live.lastT && Array.isArray(p.q)) { live.lastT = p.t; live.t.push(p.t); live.q.push(p.q); }
        const series = [];
        for (let j = 0; j < 6; j++) series.push({ name: 'joint' + (j + 1) + ' measured', color: VH.JOINT_COLORS[j], x: live.t, y: live.q.map((r) => r[j] * DEG), points: true });
        const plan = ui.startPlan;
        if (live.phase === 'replay' && plan && plan.preview) for (let j = 0; j < 6; j++) series.push({ name: 'joint' + (j + 1) + ' planned', color: VH.JOINT_COLORS[j], dash: true, width: 1, x: plan.preview.t, y: plan.preview.q.map((r) => r[j] * DEG) });
        if (!live.plot) { live.plot = VH.linePlot({ height: 260, xLabel: 'time in this phase (s)', yLabel: 'joint angle (deg)', series, yFmt: (v) => v.toFixed(1), xFmt: (v) => v.toFixed(1) }); liveRefs.plotHost.appendChild(live.plot.el); } else live.plot.setSeries(series);
      }

      // ---------------------------------------------------------------------------- poll
      // ---------------------------------------------------------------------------- real target: banner and "Enable real motion" panel
      let realKey = null;
      const realRefs = {};
      // the real-robot state the heading pill and the banner both show: 'moving' (a real job is active), 'on' (enabled), 'off', or 'planonly' (config forbids motion)
      function realStateOf(d) {
        const job = d.job || {}, rts = (d.targets || []).filter((x) => isRealT(x));
        if (!rts.length) return { kind: 'none' };
        if (ACTIVE.includes(job.state) && jobIsRealIn(d, job)) return { kind: 'moving', arm: job.arm };
        const onT = rts.find((x) => x.allow_motion && realOn(x));
        if (onT) return { kind: 'on', arm: realOf(onT).arm };
        return rts.some((x) => x.allow_motion) ? { kind: 'off' } : { kind: 'planonly' };
      }
      function renderReal(d) {
        const t = tgt(), real = isRealT(t), job = d.job || {};
        const rb = real ? realOf(t) : null, on = real && realOn(t);
        const moving = real && ACTIVE.includes(job.state) && jobIsReal(job);
        const planOnly = real && !t.allow_motion;                  // plan only: the Replay tab line says it once; no page-wide banner, no REAL ROBOT badge
        VH.realFlags.page = real && !planOnly; VH.realFlags.strong = real && !planOnly && (on || moving);
        VH.updateRealBadge();
        realBanner.hidden = !real || planOnly;
        realBanner.className = 'realbanner' + (on || moving ? ' strong' : '');
        if (!real || planOnly) { VH.clear(realBanner); VH.clear(realBox); realKey = null; return; }
        const word = moving ? 'REAL ROBOT - THE ARM IS MOVING OR ABOUT TO MOVE' : (on ? 'REAL ROBOT - MOTION IS ENABLED' : 'REAL ROBOT');
        const sub = on ? 'Replay: Keep a hand on the E-STOP.' : 'Replay: Real motion is off. Nothing can move until you enable it below.';
        VH.setChildren(realBanner, word, h('span', { class: 'sub' }, sub));
        const checks = (rb && Array.isArray(rb.checks)) ? rb.checks : [];
        const allOk = checks.length > 0 && checks.every((c) => c.ok);
        const guard = (rb && rb.guard) || null;
        const unres = !!(guard && guard.unresolved);
        const ctl = isController();
        const key = JSON.stringify([t.name, ctl, rb && rb.enabled, rb && rb.epoch, rb && rb.arm, rb && rb.disabled_reason, checks, guard && [guard.running, guard.healthy, guard.detail], unres, ui.arm, ui.enableBusy, ui.enableMsg, jobActive(), t.requirements, t.physical_arms]);
        if (key !== realKey) {
          realKey = key;
          const phys = t.physical_arms || {};
          const armName = (a) => a + (phys[a] ? ' (the ' + phys[a] + ' arm of the cell)' : '');
          const box = h('div', { class: 'card realpanel', id: 'real-panel' }, h('h3', null, 'Enable real motion'));
          const ub = unresolvedBlock(rb, 'real-unresolved');
          if (ub) box.appendChild(ub);
          if (Array.isArray(t.requirements) && t.requirements.length) {
            const ul = h('ul', { class: 'checklist', id: 'real-requirements' });
            for (const r of t.requirements) ul.appendChild(h('li', null, String(r)));
            const reqBox = h('details', { class: 'logbox', id: 'real-requirements-box' }, h('summary', null, 'Before you enable, these must be running and ready' + (jobActive() ? ' (collapsed while a job is active)' : ':')), ul);
            reqBox.open = !jobActive();                                  // the list is kept, only folded, while a job is active (the confirmation stays near the top)
            box.appendChild(reqBox);
          }
          box.appendChild(h('p', { class: 'muted small-text' }, 'Live checks:'));
          const cl = h('ul', { class: 'checklist', id: 'real-checks' });
          if (!checks.length) cl.appendChild(h('li', { class: 'fail' }, 'NOT OK  no checks reported yet'));
          for (const c of checks) cl.appendChild(h('li', { class: c.ok ? 'ok' : 'fail', dataset: { check: c.name } }, (c.ok ? 'OK      ' : 'NOT OK  ') + String(c.name).replace(/_/g, ' ') + (c.detail ? ': ' + c.detail : '')));
          box.appendChild(cl);
          if (guard) box.appendChild(h('p', { id: 'real-guard' }, 'Guard: ' + (guard.running ? (guard.healthy ? 'running and healthy' : 'running, NOT healthy') : 'NOT running') + (guard.detail ? ' (' + guard.detail + ')' : '')));
          if (on) {
            box.appendChild(h('p', { class: 'outcome-success', id: 'real-enabled' }, 'Real motion is ENABLED for ' + armName(rb.arm || '?') + '.'));
            realRefs.countdown = h('p', { id: 'real-countdown', class: 'muted' });
            box.appendChild(realRefs.countdown);
            const dis = h('button', { type: 'button', class: 'primary', id: 'btn-disable-real', onclick: async () => { const r = await act('disable_real'); if (!r.ok) { ui.enableMsg = 'Not switched off: ' + r.message; realKey = null; } pollSoon(); } }, 'Disable');
            box.appendChild(h('div', { class: 'row' }, dis));
          } else {
            realRefs.countdown = null;
            if (rb && rb.disabled_reason) box.appendChild(h('p', { id: 'real-disabled-reason' }, 'Real motion is off. Last switch-off: ' + rb.disabled_reason));
            const armSelR = h('select', { id: 'real-arm' }, (t.arms || ['arm_left', 'arm_right']).map((a) => h('option', { value: a }, armName(a))));
            armSelR.value = ui.arm || (t.arms || [])[0] || '';
            armSelR.addEventListener('change', () => { ui.arm = armSelR.value; onForm(false); });
            const can = ctl && allOk && !unres && !ui.enableBusy && !!ui.arm && (t.arms || []).includes(ui.arm);
            const hb = VH.holdButton('Enable real motion', async () => {
              ui.enableBusy = true; ui.enableMsg = null; realKey = null; update(dataOf());
              const r = await act('enable_real', { target: t.name, arm: ui.arm });
              ui.enableBusy = false; ui.enableMsg = r.ok ? null : 'Not enabled: ' + r.message; realKey = null;
              pollSoon();
            }, { ms: ENABLE_HOLD_MS, cls: 'hold go', id: 'btn-enable-real' });
            hb.disabled = !can;
            box.appendChild(h('div', { class: 'row' }, h('label', null, 'Arm to move ', armSelR), hb,
              h('span', { class: 'muted small-text', id: 'enable-hint' }, can ? 'Hold the button for ' + (ENABLE_HOLD_MS / 1000) + ' s.' : (!ctl ? '(read-only page: take control first)' : (unres ? '(a previous motion is not settled)' : (!allOk ? '(every check must be OK)' : (ui.enableBusy ? '(working...)' : '(choose an arm)')))))));
          }
          if (ui.enableMsg) box.appendChild(h('div', { class: 'notice bad', id: 'enable-msg' }, ui.enableMsg));
          VH.setChildren(realBox, box);
        }
        if (realRefs.countdown && on) realRefs.countdown.textContent = VH.isNum(rb.expires_in_s) ? 'Switches off by itself in ' + mmss(rb.expires_in_s) + '.' : 'Switches off by itself after a time limit.';
      }
      // the ONE plan-only line of the Replay tab (the real target, or any target the config forbids to move)
      function renderReplayWarn(d) {
        const t = tgt();
        const po = !!t && !t.allow_motion;
        replayWarn.hidden = !po;
        VH.setChildren(replayWarn, po ? (isRealT(t) ? REAL_PLAN_ONLY_LINE : 'Replay on ' + t.name + ' is plan only (' + (t.motion_text || 'this target cannot move') + ')') : null);
      }
      let tabsInit = false;
      // the live job of the active kind sits directly under the form of its tab: a model run under the hub-client form, a replay under the replay form
      function placeJob(d) {
        if (!hasTabs) return;
        const j = d.job || {};
        const isPol = j.kind === 'policy' && j.state && j.state !== 'idle';
        const host = isPol ? policyHolder : replayPanel;
        const before = isPol ? policyHolder.firstChild : sourceBox;          // the job sits above the form it was NOT necessarily started from
        if (jobBox.parentNode !== host) host.insertBefore(jobBox, before && before.parentNode === host ? before : null);
      }
      // 1. the status strip: chips for the inference server, the mock stack and the real robot driver; each one scrolls to its section
      const SRV_WORD = { idle: ['not loaded', 'unk'], loading: ['loading', 'run'], ready: ['loaded', 'ok'], failed: ['failed', 'bad'], foreign: ['another server running', 'warn'], unknown: ['unknown', 'unk'] };
      function gotoSection(id, tab) {
        if (tab && hasTabs) { writeTab(tab); selectTab(tab, false); }
        const el = document.getElementById(id);
        try { if (el && typeof el.scrollIntoView === 'function') el.scrollIntoView({ behavior: 'smooth', block: 'start' }); } catch (e) { /* scrolling is a convenience */ }
      }
      let stripKey = null;
      function renderStrip(d) {
        const items = [];
        const srv = policyCard && policyCard.getServer ? policyCard.getServer() : null;
        if (policyCard) { const w = SRV_WORD[srv ? srv.state : 'unknown'] || SRV_WORD.unknown;
          const otherFail = srv && srv.state === 'failed' && srv.model && cardModel && srv.model !== cardModel;       // another model's failure: said briefly, in the neutral colour
          items.push({ id: 'strip-server', text: otherFail ? 'Inference server: not loaded (the server of ' + srv.model + ' failed)' : 'Inference server: ' + w[0], cls: otherFail ? 'unk' : w[1], to: 'model-run-card', tab: null }); }
        const mt = (d.targets || []).find((t) => t.kind === 'mock' || (!t.kind && t.name === 'mock'));
        if (mt && mt.can_start_stack) {
          const stk = (mt.status || {}).stack || {};
          const ag = (mt.status || {}).agent;
          const word = stk.state === 'running' ? (ag && ag.hardware_ok ? 'running' : 'starting') : 'not running';
          items.push({ id: 'strip-mock', text: 'Mock stack: ' + word, cls: word === 'running' ? 'ok' : (word === 'starting' ? 'warn' : 'unk'), to: 'mock-stack-row', tab: null });
        }
        if (ui.scriptReal) items.push({ id: 'strip-script-real', text: 'Terminal script: REAL robot', cls: 'bad', to: 'sr-target-row', tab: 'script' });
        const rs = d.real_stack;
        if (rs && rs.available) items.push({ id: 'strip-real', text: 'Real robot driver: ' + (RS_WORD[rs.state] || rs.state), cls: RS_CLS[rs.state] || 'unk', to: 'real-stack-box', tab: null });
        const key = JSON.stringify(items);
        if (key === stripKey) return;
        stripKey = key;
        VH.setChildren(chipsBox, items.map((it) => {
          const b = h('button', { type: 'button', class: 'chip chiplink ' + it.cls, id: it.id, title: 'Go to this section' }, it.text);
          b.addEventListener('click', () => gotoSection(it.to, it.tab));
          return b;
        }));
      }
      function update(d) {
        if (!d) return;
        ui.data = d;
        if (ui.speedFor !== ui.target && tgt()) { fitSpeed(false); syncForm(); }
        const rs = realStateOf(d);
        let pill;
        if (rs.kind === 'moving') pill = VH.chip('REAL ROBOT MOVING or about to move', 'bad', 'A job on the real target is active.');
        else if (rs.kind === 'on') pill = VH.chip('real motion ENABLED' + (rs.arm ? ' for ' + rs.arm : ''), 'bad', 'Real motion is switched on; every start still needs its own confirmations.');
        else if (rs.kind === 'off') pill = VH.chip('real motion needs enabling', 'bad', 'The real target moves only after Enable real motion.');
        else pill = null;                                           // "mock only" is said once, on the tab labels
        VH.setChildren(modeChip, pill);
        if (hasTabs) tabEls.replay.setAttribute('title', rs.kind === 'off' || rs.kind === 'on' || rs.kind === 'moving' ? REPLAY_TITLE_REAL : REPLAY_TITLE_MOCK);
        VH.setChildren(replayLabel, rs.kind === 'off' || rs.kind === 'on' || rs.kind === 'moving' ? 'Replay a recording \u00b7 mock or real' : (rs.kind === 'planonly' ? tabDefs[2].label + ' (real: plan)' : tabDefs[2].label));          // the real target can move only after Enable real motion
        renderTop(d);
        if (hasTabs && !tabsInit) { tabsInit = true; const a = activeKinds(d); const first = ['script', 'policy', 'replay'].find((k) => a[k]); if (first) selectTab(first, false); }          // a running job or script run: its tab is open on page load
        placeJob(d);
        renderStrip(d);
        paintTabChips();
        renderTargets(d);
        renderReal(d);
        renderRealStack(d);
        renderMockRow(d);
        renderStatus(d);
        renderReplayWarn(d);
        renderJob(d);
        if (policyCard && policyCard.refresh) policyCard.refresh(d);
        if (scriptCard && scriptCard.refresh) scriptCard.refresh(d);
        reportStop(d);
        if (ui.autoConfirm && !jobActive() && !ui.startBusy && Date.now() - ui.autoConfirm.t > 20000) ui.autoConfirm = null;
        maybeAutoPlan(d);
        refreshButtons();
      }
      // tell the top bar (the only Software stop) about the job this page sees, in the same update
      function reportStop(d) {
        const job = d.job || {};
        const sr = d.script_run || {};
        const scriptLive = ['running', 'stopping'].includes(sr.state);              // a script run is stopped by the same top-bar Software stop
        VH.reportRobotJob({ active: ACTIVE.includes(job.state) || scriptLive, real: scriptLive ? !!sr.real && !!sr.moves : jobIsReal(job), target: scriptLive ? sr.target : job.target, kind: scriptLive ? 'script' : job.kind });
      }
      async function poll() {
        if (polling || ctx.gone) return;
        polling = true;
        await VH.ensurePage();                                      // the server issues the page id (kept in a JS variable only)
        const r = await VH.get('/api/robot', VH.scriptRun ? VH.scriptRun.params() : null);
        polling = false;
        if (ctx.gone) return;
        if (r.ok) { ui.connected = true; update(r.data); }
        else if (!ui.data) VH.setChildren(rosBox, h('span', { class: 'muted', id: 'robot-connecting-msg' }, 'connecting... (no answer yet)'));      // no read-only / error state before the first answer
        else VH.setChildren(rosBox, VH.errorBox(r, 'Robot status'));
        timer = setTimeout(poll, POLL_MS);
      }
      function pollSoon() { clearTimeout(timer); timer = setTimeout(poll, 100); }
      ctx.onLeave(() => {
        clearTimeout(timer); if (live && live.plot) live.plot.destroy(); if (policyLive) policyLive.destroy();
        VH.reportRobotJob(null);                                   // the jobs poll of the top bar takes over
        VH.realFlags.page = false; VH.realFlags.script = false; VH.realFlags.strong = false; VH.updateRealBadge();
        const d = ui.data;                                          // leaving while this page controls a real job: keep the watchdog satisfied
        if (d && d.control && d.control.is_controller && ACTIVE.includes((d.job || {}).state) && jobIsRealIn(d, d.job)) { stopKeepAlive(); keepTimer = setTimeout(keepLoop, 500); }
      });
      if (hasTabs) selectTab(q.dataset || q.run ? 'replay' : (readTab() || 'script'), false);         // an entry point of "Replay on robot" opens the replay tab; otherwise the remembered one, else the script
      syncForm();
      refreshButtons();
      await poll();
    },
  };
})();
