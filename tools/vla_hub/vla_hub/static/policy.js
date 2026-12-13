/* VLA hub: running the LOADED model on the MOCK robot (observe / execute).  Used by the Robot page (robot.js): the "Run a model" card
   shows the run form (runSection) and the job panel shows the live numbers and the result of a model run (liveNode / finishedNode).
   Everything the robot does is decided by the server: this file only asks (actions start_policy / policy_limits through the same
   POST /api/robot/action as the replay, with the same control rule, the same three confirmations and the one Software stop of the top bar).
   Texts say "mock" plainly: this version never moves the real robot. */
(function () {
  'use strict';
  const VH = window.VH;
  const h = VH.h;
  const DEG = 180 / Math.PI;
  const CAMERA_TEXT = 'The cameras are a played-back episode of a dataset, not live cameras: the mock stack has none. The frame shown follows the arm\'s position (the episode frame whose recorded pose is nearest to where the arm is), it is not a camera looking at the arm.';
  const MOCK_TEXT = 'Mock robot only in this version: the real robot is never used for a model run.';
  const STEP_LABELS = { confirm: '1 Confirm', approach: '2 Start approach', replay: '3 Start model run' };
  // observe never moves the arm, so it has no approach step
  const STEP_LABELS_OBSERVE = { confirm: '1 Confirm', replay: '2 Start model run' };
  const ENV_LABEL = (mode) => (mode === 'observe' ? 'Largest distance of a proposed segment point from the live pose at the start of the run (nothing is sent in observe mode: the arm does not move)' : 'Largest distance of a commanded or measured pose from the pose at the start of the run (the live pose when the run started)');
  const WARNINGS = [
    MOCK_TEXT,
    'The model decides every move: the arm is sent one short segment at a time, each one gated and checked first.',
    CAMERA_TEXT,
    'The Software stop in the top bar ends the run and cancels the running segment; nothing is sent after it.',
  ];
  const END_TEXT = {
    time_limit: 'ended by the time limit', segment_cap: 'ended by the segment cap', hold_limit: 'ended: too long in a hold',
    envelope: 'ended: the arm left the allowed envelope', gate_refused: 'ended: a gate refused the model output',
    path_check_refused: 'ended: the collision check refused a segment', stopped: 'stopped', goal_ended: 'a segment ended abnormally', error: 'failed',
  };
  const ms = (v) => (VH.isNum(v) ? VH.num(v, 0, ' ms') : 'not recorded');
  const specOf = (job) => (job && job.spec) || {};

  // --------------------------------------------------------------------------------------------- the run form (Run a model card)
  // opts: { model, datasets: [{id, episodes}], hooks: { act(action, extra), data(), pollSoon() } }
  function runSection(opts) {
    const m = opts.model, hooks = opts.hooks;
    const root = h('div', { class: 'policy-run', id: 'policy-run' });
    const configs = ((m && m.inference_profiles) || []).filter((p) => p.kind === 'rollout_config');
    const dsIds = ((m && m.dataset_ids) || []).filter((id) => (opts.datasets || []).some((d) => d.id === id));
    const allIds = (opts.datasets || []).map((d) => d.id);
    const state = { srv: null, data: null, limits: null, limitsKey: null, busy: false, msg: null };
    const modeSel = h('select', { id: 'pol-mode', 'aria-label': 'Mode' }, [h('option', { value: 'observe' }, 'Observe (nothing is sent to the robot)'), h('option', { value: 'execute' }, 'Execute on the mock robot')]);
    const cfgSel = h('select', { id: 'pol-config', 'aria-label': 'Rollout config' }, configs.map((c) => h('option', { value: c.name }, c.name + (c.variant ? ' (' + (c.variant === 'eef' ? 'EEF' : 'joint') + ')' : '') + (c.imported ? ' - made by Add a model' : ''))));
    if (configs.length) cfgSel.value = configs[0].name;
    modeSel.value = 'observe';
    const dsSel = h('select', { id: 'pol-dataset', 'aria-label': 'Dataset of the mock cameras' }, (dsIds.length ? dsIds : allIds).map((id) => h('option', { value: id }, id)));
    const epInp = h('input', { id: 'pol-episode', type: 'number', min: '0', step: '1' });
    const timeInp = h('input', { id: 'pol-time', type: 'number', min: '1', max: '180', step: '5' });
    epInp.value = '0'; timeInp.value = '60';
    dsSel.value = (dsIds.length ? dsIds : allIds)[0] || '';
    const instr = h('div', { id: 'pol-instruction', class: 'muted' });
    const kindBox = h('div', { id: 'pol-kind', class: 'muted' });
    const noDs = !dsIds.length ? h('p', { class: 'muted small-text', id: 'pol-no-dataset' }, 'No dataset is linked to this model: choose one. ', VH.help('Choose any dataset that has the cameras of the rollout config and the model\'s arm (a dataset without them is refused with a plain reason).')) : null;
    const limitsBox = h('div', { id: 'pol-limits' });
    const startBtn = h('button', { type: 'button', class: 'primary', id: 'pol-start' }, 'Start model run (mock)');
    const hint = h('span', { class: 'muted small-text', id: 'pol-hint' });
    const msgBox = h('div', { id: 'pol-msg' });
    const mockT = () => ((state.data || {}).targets || []).find((t) => t.kind === 'mock' || (!t.kind && t.name === 'mock')) || null;
    const arm = () => (m && m.arm ? 'arm_' + m.arm : '');
    const spec = () => ({ model_id: m.id, rollout_config: cfgSel.value || undefined, mode: modeSel.value, target: (mockT() || {}).name || 'mock', arm: arm(),
      dataset_id: dsSel.value || undefined, episode: parseInt(epInp.value, 10) || 0, time_limit_s: parseFloat(timeInp.value) });
    const problem = () => {
      const srv = state.srv, d = state.data, t = mockT();
      if (!m) return 'No model selected.';
      if (!srv || srv.state !== 'ready') return 'Load the model first (above).';
      if (srv.model !== m.id) return 'The loaded server is for another model.';
      if (!configs.length) return 'This model has no linked rollout config: a model run needs one (its gates, limits and cameras).';
      if (!cfgSel.value) return 'Choose a rollout config.';
      if (!arm()) return 'The arm of this model is not known.';
      if (!dsSel.value) return 'Choose the dataset episode that supplies the mock cameras and the start pose.';
      if (!(parseInt(epInp.value, 10) >= 0)) return 'The episode must be a whole number.';
      const tl = parseFloat(timeInp.value);
      if (!(tl >= 1 && tl <= 180)) return 'The time limit must be between 1 and 180 s.';
      if (!d) return 'Connecting...';
      if (!(d.control && d.control.is_controller)) return 'Read-only page: take control first.';
      if (!t) return 'No mock target is configured.';
      if (!(d.ros && d.ros.available)) return 'ROS is not available in the server.';
      if (!(t.status && t.status.agent && t.status.agent.hardware_ok)) return 'The mock stack is not up: start it above.';
      if (['planning', 'awaiting_confirm', 'approach_wait', 'approaching', 'replay_wait', 'replaying'].includes((d.job || {}).state)) return 'A job is running (one robot job at a time).';
      if (srv.busy) return 'The model is in use by a run.';
      return null;
    };
    function refreshButtons() {
      const why = problem();
      startBtn.disabled = !!why || state.busy;
      VH.setChildren(hint, why ? '(' + why + ')' : (modeSel.value === 'execute' ? 'Execute moves the MOCK arm.' : 'Observe sends nothing to the robot.'));
    }
    async function loadLimits() {
      if (!m || !configs.length || !cfgSel.value) { VH.clear(limitsBox); VH.setChildren(instr, ''); VH.setChildren(kindBox, ''); return; }
      const key = JSON.stringify([cfgSel.value, modeSel.value, timeInp.value]);
      if (key === state.limitsKey) return;
      state.limitsKey = key;
      const r = await hooks.act('policy_limits', { spec: { model_id: m.id, rollout_config: cfgSel.value, mode: modeSel.value, time_limit_s: parseFloat(timeInp.value) || undefined } });
      if (state.limitsKey !== key) return;
      if (!r.ok) { VH.setChildren(limitsBox, VH.notice('The limits could not be read: ' + r.message, 'warn')); VH.setChildren(instr, ''); return; }
      const d = r.data;
      VH.setChildren(instr, 'Instruction: "' + (d.instruction || '') + '"', ' ', VH.help('The instruction is fixed by the rollout config; it is not editable.'));
      const kind = [];
      if (d.variant) kind.push((d.variant === 'eef' ? 'EEF model: the state also carries eef_9d (forward kinematics of the measured joints); only the joint output is executed, the EEF output is a cross-check.' : 'Joint model.'));
      if (Array.isArray(d.camera_keys) && d.camera_keys.length) kind.push('Needs a dataset with the cameras ' + d.camera_keys.join(' + ') + ' and the model\'s arm.');
      if (d.fit) kind.push('Camera fit: ' + d.fit + (d.fit === 'refuse' ? ' (a dataset whose frames do not have the model\'s aspect ratio is refused before anything moves).' : (d.fit === 'stretch' ? ' (a dataset with another aspect ratio, for example 16:9, is squashed to the model\'s size, as in the training recordings).' : (d.fit === 'crop' ? ' (a dataset with another aspect ratio is centre-cropped first).' : '.'))));
      VH.setChildren(kindBox, kind.length ? VH.fold('pol:kind', 'About this rollout config', kind.join(' '), { id: 'pol-kind-fold' }) : null);
      const ul = h('ul', { class: 'checks', id: 'pol-limits-list' });
      for (const row of d.rows || []) ul.appendChild(h('li', null, row.name + ': ' + row.value));
      VH.setChildren(limitsBox, VH.fold('pol:limits', 'Limits that apply (' + (d.rows || []).length + ')', [h('p', { class: 'muted small-text' }, 'Read-only: the stricter of the rollout config and the hub.'), ul], { id: 'pol-limits-fold' }));
    }
    for (const el of [modeSel, cfgSel, dsSel, epInp, timeInp]) el.addEventListener('change', () => { loadLimits(); refreshButtons(); });
    for (const el of [epInp, timeInp]) el.addEventListener('input', () => { loadLimits(); refreshButtons(); });
    startBtn.addEventListener('click', async () => {
      if (problem()) return;
      state.busy = true; refreshButtons();
      VH.clear(msgBox);
      const r = await hooks.act('start_policy', { spec: spec() });
      state.busy = false;
      if (!r.ok) VH.setChildren(msgBox, VH.notice('Not started: ' + r.message, 'bad'));
      refreshButtons();
      hooks.pollSoon();
    });
    root.appendChild(h('p', { class: 'muted', id: 'pol-mock-text' }, 'Mock robot only; the cameras replay a recorded episode. ', VH.help(MOCK_TEXT + ' ' + CAMERA_TEXT)));
    const waitMsg = h('p', { class: 'muted', id: 'pol-wait' }, 'Load the model first, in the Inference server card.');
    root.appendChild(waitMsg);
    const body = h('div', { id: 'pol-form' });
    body.appendChild(h('div', { class: 'row' }, h('label', null, 'Mode ', modeSel), h('label', null, 'Rollout config ', cfgSel)));
    body.appendChild(instr);
    body.appendChild(kindBox);
    if (noDs) body.appendChild(noDs);
    body.appendChild(h('div', { class: 'row' }, h('label', null, 'Mock cameras: dataset ', dsSel), h('label', null, 'Episode ', epInp), h('label', null, 'Time limit (s) ', timeInp),
      h('span', { class: 'muted small-text' }, m && m.arm ? 'Arm: ' + m.arm + ' (the model\'s arm)' : '')));
    body.appendChild(limitsBox);
    body.appendChild(h('div', { class: 'row' }, startBtn, hint));
    body.appendChild(msgBox);
    root.appendChild(body);
    if (!configs.length) root.appendChild(VH.notice('This model has no linked rollout config, so it cannot be run from here.', 'warn'));
    return {
      el: root,
      update(srv, data) {
        state.srv = srv; state.data = data;
        const ready = !!(srv && srv.state === 'ready' && m && srv.model === m.id);
        body.hidden = !ready;
        waitMsg.hidden = ready;
        if (ready) loadLimits();
        refreshButtons();
      },
    };
  }

  // --------------------------------------------------------------------------------------------- confirmations
  const warningsNode = () => { const ul = h('ul', { class: 'warnlist', id: 'standing-warnings' }); for (const w of WARNINGS) ul.appendChild(h('li', null, w)); return ul; };
  function playbackText(se) {
    if (se.playback === 'state_synced') return 'state-synced: the frame followed the arm\'s position' + (VH.isNum(se.last_frame) ? '; last frame reached ' + se.last_frame + (VH.isNum(se.frames) ? ' of ' + se.frames : '') : '');
    return se.playback === 'wall_clock' ? 'wall-clock (the frames ran on the clock, not with the arm)' : 'not recorded';
  }
  function awaitFacts(aw, job) {
    const sp = specOf(job), mdl = sp.model || {}, src = sp.source || {};
    const fdeg = (a) => (Array.isArray(a) ? a.map((x) => (VH.isNum(x) ? x.toFixed(1) : '-')).join(', ') : null);
    const items = [['Model run', (mdl.id || '?') + ' on ' + (sp.arm || aw.arm || '?') + ', ' + (sp.mode === 'execute' ? 'EXECUTE (the mock arm moves)' : 'OBSERVE (nothing is sent)') + (mdl.stub ? ', STUB server (no model runs)' : '')],
      ['Mock cameras', (src.dataset_id || '?') + ' episode ' + VH.any(src.episode) + ' (played back; the frame follows the arm\'s position)'],
      ['Time limit', VH.isNum((sp.limits || {}).time_limit_s) ? sp.limits.time_limit_s + ' s' : 'the default (see the limits)'],
      ['Live pose (deg)', fdeg(aw.live_deg)], ['Start pose of the episode (deg)', sp.mode === 'execute' ? fdeg(aw.start_deg) : null],
      ['Max difference', sp.mode === 'execute' && VH.isNum(aw.max_diff_deg) ? VH.num(aw.max_diff_deg, 2, ' deg') : null]];
    if (aw.step === 'confirm') {
      if (sp.mode === 'execute') items.push(['Approach needed', aw.approach_needed == null ? null : (aw.approach_needed ? 'yes: the arm first moves to the start pose of the episode' : 'no: the arm is at the start pose (two confirmations: Confirm, then Start model run)')]);
      else items.push(['Approach', 'none: observe mode never moves the arm (it must already be where the episode starts, else the gates will refuse)']);
    } else if (aw.step === 'approach') {
      items.push(['Approach duration', VH.isNum(aw.approach_duration_s) ? VH.dur(aw.approach_duration_s) : null], ['Max joint travel', VH.isNum(aw.max_joint_travel_deg) ? VH.num(aw.max_joint_travel_deg, 1, ' deg') : null]);
    } else if (aw.step === 'replay') {
      items.push(['What happens', sp.mode === 'execute' ? 'the model starts driving the MOCK arm, one gated segment at a time' : 'the model is queried and everything is evaluated and recorded; nothing is sent']);
    }
    return VH.facts(items.filter((x) => x[1] !== null && x[1] !== undefined));
  }

  // --------------------------------------------------------------------------------------------- live panel
  function liveNode() {
    const el = h('div', { id: 'policy-live' });
    const title = h('div', { class: 'big', id: 'pol-live-title' });
    const bar = h('div'), pbar = h('div', { class: 'pbar', id: 'pol-live-bar' }, bar);
    const nums = h('div', { id: 'pol-live-numbers' });
    const holds = h('div', { id: 'pol-live-holds' });
    const plotHost = h('div', { id: 'pol-live-plot' });
    el.appendChild(title); el.appendChild(pbar); el.appendChild(nums); el.appendChild(holds); el.appendChild(plotHost);
    const live = { t: [], q: [], c: [], last: -1, plot: null, seg: null };
    return {
      el,
      destroy() { if (live.plot) live.plot.destroy(); },
      update(job) {
        const p = job.policy, pr = job.last_progress, sp = specOf(job);
        if (!p && !pr) { title.textContent = 'Starting the model run...'; return; }
        const exec = (sp.mode || (p && p.mode)) === 'execute';
        if (p) {
          const pct = p.time_limit_s ? Math.min(100, (p.elapsed_s / p.time_limit_s) * 100) : 0;
          bar.style.width = pct.toFixed(0) + '%';
          title.textContent = 'Model run (mock, ' + (exec ? 'execute' : 'observe') + '): ' + VH.num(p.elapsed_s, 1) + ' s of ' + VH.num(p.time_limit_s, 0) + ' s limit' + (job.state === 'approaching' ? ' (approach)' : '');
          VH.setChildren(nums, VH.facts([['Queries', String(p.queries)], [exec ? 'Segments sent / dropped' : 'Segments that would be sent', exec ? p.segments_sent + ' / ' + p.segments_dropped : String(p.segments_dropped === 0 ? p.queries : p.queries - p.segments_dropped)],
            ['Inference (last)', ms(p.inference_ms)], ['Holds', p.holds + (p.hold_s > 0 ? ' (' + VH.num(p.hold_s, 1, ' s') + ' in a row)' : '')], ['Last hold reason', p.hold_reason || 'none'],
            exec ? ['Tracking error now', pr && VH.isNum(pr.track_err_deg) ? VH.num(pr.track_err_deg, 2, ' deg') : 'not recorded'] : null].filter(Boolean)));
          VH.setChildren(holds, p.hold_s > 0 ? h('div', { class: 'notice warn', id: 'pol-hold-now' }, 'Holding: ' + (p.hold_reason || 'waiting') + '. Nothing is sent while the inputs are not good.') : '');
        } else {
          title.textContent = 'Approach to the start pose';
          bar.style.width = (pr && pr.total ? Math.min(100, (pr.t / pr.total) * 100) : 0).toFixed(0) + '%';
        }
        if (exec && pr && Array.isArray(pr.q) && Array.isArray(pr.cmd) && pr.t !== live.last) {
          live.last = pr.t;
          const tt = p ? p.elapsed_s : (live.t.length ? live.t[live.t.length - 1] + 0.25 : 0);
          live.t.push(tt); live.q.push(pr.q); live.c.push(pr.cmd);
          if (live.t.length > 240) { live.t.shift(); live.q.shift(); live.c.shift(); }
          const series = [];
          for (let j = 0; j < 6; j++) series.push({ name: 'joint' + (j + 1) + ' measured', color: VH.JOINT_COLORS[j], x: live.t, y: live.q.map((r) => r[j] * DEG), points: true });
          for (let j = 0; j < 6; j++) series.push({ name: 'joint' + (j + 1) + ' commanded', color: VH.JOINT_COLORS[j], dash: true, width: 1, x: live.t, y: live.c.map((r) => r[j] * DEG) });
          if (!live.plot) { live.plot = VH.linePlot({ height: 240, xLabel: 'run time (s)', yLabel: 'joint angle (deg)', series, yFmt: (v) => v.toFixed(1), xFmt: (v) => v.toFixed(0) }); plotHost.appendChild(live.plot.el); } else live.plot.setSeries(series);
        } else if (!exec && !plotHost.children.length) plotHost.appendChild(h('p', { class: 'muted small-text' }, 'Observe mode: nothing is commanded, so there is no trajectory to plot.'));
      },
    };
  }

  // --------------------------------------------------------------------------------------------- the result
  function endWord(rec) {
    const o = (rec && rec.outcome) || {};
    return END_TEXT[o.end_code] || o.end_code || 'not recorded';
  }
  // After a stop: the verified standstill in words (same text as the replay result), or the red block when the stop was not confirmed.
  function standstillNode(r) {
    const box = h('div', { id: 'standstill' });
    if (r.standstill_verified === false || r.cancel_confirmed === false) box.appendChild(h('div', { class: 'estop-block', id: 'estop-block-job', role: 'alert' }, 'STOP NOT CONFIRMED. If the arm moves, press the E-STOP.'));
    else if (r.standstill_verified === true) box.appendChild(h('p', { class: 'outcome-success', id: 'standstill-ok' }, 'Standstill verified after ' + VH.num(r.time_to_standstill_s, 1) + ' s, travel after stop ' + VH.num(r.travel_after_stop_deg, 1) + ' deg.'));
    else box.appendChild(h('p', { class: 'muted', id: 'standstill-unknown' }, r.mode === 'observe' ? 'Observe mode: nothing was sent, so there was nothing to stop.' : 'No standstill check is recorded for this run.'));
    const items = [];
    if (VH.isNum(r.max_excursion_deg)) items.push(['Largest distance from the planned path', VH.num(r.max_excursion_deg, 2, ' deg')]);
    if (VH.isNum(r.worst_plan_dev_deg)) items.push(['Worst deviation from the plan', VH.num(r.worst_plan_dev_deg, 2, ' deg')]);
    if (items.length) box.appendChild(VH.facts(items));
    return box;
  }

  function finishedNode(job, rec) {
    const el = h('div', { id: 'policy-finished' });
    const res = job.result || {};
    el.appendChild(h('div', { class: 'row' }, h('span', { class: 'statusword ' + res.status, id: 'job-status' }, res.status || 'finished'), h('span', { id: 'job-reason' }, res.reason || '')));
    if (!rec) { el.appendChild(h('p', { class: 'muted' }, 'The run record could not be read yet.')); return el; }
    const o = rec.outcome || {}, c = o.counts || {}, inf = rec.inference || {}, lat = inf.latency_ms || {}, trk = rec.tracking, env = rec.envelope || {};
    el.appendChild(h('div', { class: 'row' }, VH.chip('mock', 'warn'), VH.chip(rec.mode || '?', 'info'), rec.stub ? VH.chip('stub server: not counted in the model statistics', 'unk') : null));
    const items = [['How it ended', endWord(rec) + (o.end_reason ? ' (' + o.end_reason + ')' : '')],
      ['Queries / segments sent / dropped / holds', [c.queries, c.segments_sent, c.segments_dropped, c.holds].map((v) => VH.any(v)).join(' / ')],
      ['First refusing gate', o.first_refusal_gate || 'none'],
      ['Inference (client round trip)', lat.median == null ? 'not recorded' : 'median ' + ms(lat.median) + ', p95 ' + ms(lat.p95) + ', max ' + ms(lat.max) + (inf.server_ms ? '; server median ' + ms(inf.server_ms.median) : '')],
      ['Tracking error', rec.mode === 'observe' ? 'not applicable (observe: nothing was sent)' : (trk && VH.isNum(trk.rms_err_deg) ? 'RMS ' + VH.num(trk.rms_err_deg, 2, ' deg') + ', worst ' + VH.num(trk.max_err_deg, 2, ' deg') + ', worst residual ' + VH.num(trk.max_residual_deg, 2, ' deg') + ', peak speed ' + VH.num(trk.peak_vel, 3, ' rad/s') : 'not recorded')],
      [ENV_LABEL(rec.mode), VH.isNum(env.max_dev_from_start_deg) ? VH.num(env.max_dev_from_start_deg, 1, ' deg') + ' (limit ' + VH.num(env.limit_deg, 0, ' deg') + ')' : 'not recorded'],
      ['Holds', (rec.holds || []).length ? rec.holds.map((x) => x.reason + ' ' + VH.num(x.seconds, 1, ' s')).join('; ') : 'none'],
      ['Segment time', Array.isArray(rec.segment_times_s) && rec.segment_times_s.length ? 'median ' + VH.num(rec.segment_times_s.slice().sort((a, b) => a - b)[Math.floor(rec.segment_times_s.length / 2)], 2, ' s') + ' per segment' : (rec.mode === 'observe' ? 'not applicable' : 'not recorded')],
      ['Cameras', (rec.cameras && rec.cameras.source) ? 'played-back episode ' + VH.any((rec.source_episode || {}).episode) + ' of ' + VH.any((rec.source_episode || {}).dataset) : 'not recorded'],
      ['Camera playback', playbackText(rec.source_episode || {})]];
    const mdl = rec.model || {}, gap = inf.eef_gap_cm;
    if (mdl.variant || VH.isNum(mdl.step)) items.splice(1, 0, ['Model', [VH.variantText(mdl.variant), VH.isNum(mdl.step) ? 'checkpoint step ' + mdl.step : null].filter(Boolean).join(', ')]);
    if (gap && VH.isNum(gap.median)) items.push(['EEF gap (EEF output vs forward kinematics of the joints)', 'median ' + VH.num(gap.median, 2, ' cm') + ', worst ' + VH.num(gap.max, 2, ' cm') + ' over ' + gap.n + ' queries']);
    if (rec.cameras && rec.cameras.frame_sizes) items.push(['Mock camera frames', Object.keys(rec.cameras.frame_sizes).map((k) => k + ' ' + rec.cameras.frame_sizes[k].join('x')).join(', ') + (rec.cameras.fit ? ', camera fit ' + rec.cameras.fit : '')]);
    el.appendChild(VH.facts(items));
    const after = Object.assign({}, rec, res);
    if (res.status === 'stopped' || after.standstill_verified != null || after.cancel_confirmed != null) el.appendChild(standstillNode(after));
    const id = String(job.run_dir || '').replace(/\/+$/, '').split('/').pop();
    // the task result stays a manual label (the existing sidecar outcome of the run)
    const st = h('span', { class: 'small-text muted', id: 'pol-mark-status' });
    const mk = (label, value) => h('button', { type: 'button', class: 'small', id: 'pol-mark-' + value, onclick: async () => { await VH.saveSidecar('runs', id, { outcome: value }, st); } }, label);
    el.appendChild(h('div', { class: 'row', id: 'pol-mark' }, h('span', null, 'Did the task work? Mark the result: '), mk('Success', 'success'), mk('Partial', 'partial'), mk('Fail', 'fail'), st));
    const dsId = (rec.source_episode || {}).dataset;
    el.appendChild(h('p', null, 'Run record: ', VH.runLink(id, id), ' (trajectory, checks, notes).', dsId ? [' Back to the dataset: ', VH.datasetLink(dsId), '.'] : null,
      rec.model && rec.model.id ? [' Model: ', VH.modelLink(rec.model.id), '.'] : null));
    return el;
  }

  VH.policy = { standstillNode, runSection, awaitFacts, warningsNode, liveNode, finishedNode, STEP_LABELS, STEP_LABELS_OBSERVE, ENV_LABEL, WARNINGS, CAMERA_TEXT, MOCK_TEXT, endWord };
})();
