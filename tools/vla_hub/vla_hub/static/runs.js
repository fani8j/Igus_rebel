/* VLA hub: runs list, run page, reports page. */
(function () {
  'use strict';
  const VH = window.VH;
  const h = VH.h;
  const OUTCOMES = ['success', 'partial', 'fail', 'unknown'];
  const LINK_TITLES = { sidecar: 'set by you', sha: 'matched by the checkpoint hash in the run', seed: 'guessed from the rollout config name (seed notes)', source_run: 'inherited from the source run',
    hub: 'started from this hub (the run record of the hub names the model)', folder: 'from the folder name on the path of the log' };
  const SESSION_NAMES = (rows) => Array.from(new Set(rows.map((x) => x.trial_session).filter(Boolean))).sort();
  const GUESSED = new Set(['seed', 'folder']);                  // links inferred from a config name, a model type or the folder name; every other link is recorded or matched

  function linkWhy(r) {
    if (r.model_link === 'seed' && r.kind === 'gr00t_real_infer') return 'guessed from the --model-type option of gr00t_real_infer.py (clean = model B, segmented = model A); the log does not name the checkpoint';
    if (r.model_link === 'seed') return 'guessed from the rollout config name (seed notes); the run does not record which checkpoint served it';
    return LINK_TITLES[r.model_link] || r.model_link;
  }
  // where the outcome of a run comes from: your rating in the hub (always wins) or the operator's trial label
  function outcomeWhere(x) { return x.outcome_source === 'trial' ? 'From the trial label. Choose a value to rate it yourself.' : (x.outcome_source === 'hub' ? 'Rated in the hub' : 'Not rated'); }
  const FLAP_LABEL_CLASS = { opened: 'ok', partial: 'warn', failed: 'bad', unsafe: 'warn' };
  function flapShort(f) { return String(f).replace(/^Lid/, ''); }
  // the labels of a trial, one chip per attempted flap ("unsafe" is a warn chip); the full trial is on the run page
  function trialLabels(t) {
    const out = [];
    for (const f of Object.keys(t.labels || {})) {
      const l = t.labels[f];
      if (l === 'not attempted') continue;
      out.push(VH.chip(flapShort(f) + ' ' + l, FLAP_LABEL_CLASS[l] || 'unk', f + ': ' + l));
      out.push(' ');
    }
    return out;
  }
  function trialCell(x) {
    const t = x.trial;
    if (!t) return h('span', { class: 'na' }, VH.DASH);
    return h('span', { class: 'run-trial-cell' }, h('span', { class: 'run-trial-session', title: t.session + (t.note ? ': ' + t.note : '') }, t.session), h('span', { class: 'run-trial-no' }, t.trial != null ? '#' + t.trial : ''), trialLabels(t));
  }
  function outcomeNode(o, label) { return h('span', { class: 'outcome-' + (o || 'unknown') }, (label || '') + (o || 'unknown')); }
  // The outcome cell of the list: a real <select> (keyboard: arrow keys / typing; click) that saves at once into the same sidecar as the run page's form.
  // Nothing is rebuilt after a save, so the focus stays; an error is shown next to the control and the old value comes back.
  function outcomeControl(x, onSaved) {
    const sel = h('select', { class: 'run-outcome-sel outcome-' + (x.outcome || 'unknown'), 'aria-label': 'Outcome of run ' + x.id, dataset: { run: x.id } },
      OUTCOMES.map((o) => h('option', { value: o }, o)));
    sel.value = x.outcome || 'unknown';
    sel.title = outcomeWhere(x);
    const src = h('span', { class: 'muted small-text run-outcome-src', title: 'From the trial label of this run' }, x.outcome_source === 'trial' ? 'trial' : '');
    const msg = h('span', { class: 'outcome-fail small-text run-outcome-msg', role: 'alert' });
    sel.addEventListener('click', (ev) => { if (ev.stopPropagation) ev.stopPropagation(); });          // a click on the control does not open the run
    sel.addEventListener('keydown', (ev) => { if (ev.stopPropagation) ev.stopPropagation(); });
    sel.addEventListener('change', async () => {
      const want = sel.value, prev = x.outcome || 'unknown';
      msg.textContent = '';
      const r = await VH.saveSidecar('runs', x.id, { outcome: want });
      if (r.ok) { x.outcome = want; x.outcome_source = want === 'unknown' ? (x.trial_outcome ? 'trial' : null) : 'hub'; if (want === 'unknown' && x.trial_outcome) x.outcome = x.trial_outcome; sel.value = x.outcome; sel.title = outcomeWhere(x); src.textContent = x.outcome_source === 'trial' ? 'trial' : '';
        sel.className = 'run-outcome-sel outcome-' + x.outcome; if (onSaved) onSaved(x); }
      else { sel.value = prev; msg.textContent = 'Not saved: ' + r.message; }
    });
    return h('span', { class: 'run-outcome-ctl' }, sel, src, msg);
  }
  function counts(r) {
    if (r.kind === 'replay') return VH.DASH;
    if (r.kind !== 'rollout') return r.queries != null ? String(r.queries) : VH.DASH;
    return [r.queries, r.passed, r.refused, r.sent].map((v) => (v == null ? '-' : v)).join(' / ');
  }
  function endText(r) {
    if (r.kind === 'rosbag') return VH.DASH;
    if (r.kind === 'replay') return VH.any(r.status) + (r.end_reason && r.status !== 'completed' ? ': ' + r.end_reason : '');
    if (r.kind === 'policy') return VH.any(r.status) + (r.end_reason ? ': ' + r.end_reason : '');      // completed | stopped | refused | failed
    if (!r.has_end && r.kind === 'rollout') return 'no end record';
    return VH.any(r.end_reason) + (r.abnormal ? ' (abnormal)' : '');
  }
  function modelCell(r) {
    if (r.kind === 'replay') {          // a replay on the robot has no model; its source run (if any) is shown, its model only as plain text
      if (!r.source_run_id) return h('span', { class: 'muted' }, 'none (replay)');
      return h('span', { title: r.source_model_id ? "The source run's model: " + r.source_model_id : null }, 'replay of run ', VH.runLink(r.source_run_id));
    }
    if (!r.model_id && r.rec_folder) return h('span', { class: 'muted', title: 'No model of the hub has the name of this folder' }, r.rec_folder);
    if (!r.model_id) return h('span', { class: 'muted' }, r.kind === 'gr00t_real_infer' ? 'model not recorded in the log' : 'unknown');
    const why = linkWhy(r);
    return h('span', { title: why || null }, VH.modelLink(r.model_id), r.model_link && GUESSED.has(r.model_link) ? [' ', h('span', { class: 'marker guessmark', tabindex: '0', title: 'guess: ' + why, 'aria-label': 'guess: ' + why }, '?')] : null,
      r.stub ? [' ', VH.chip('stub', 'unk', 'A stub server answered: no model ran. Not counted in the model statistics.')] : null);
  }
  // where the run happened: replays and model runs record their target, hub script runs the target of the script card; the rest did not record one
  function targetOf(x) { return x.kind === 'replay' ? x.target : (x.script_run ? x.script_run.target : (x.kind === 'policy' ? x.target : null)); }
  function targetModeCell(x) {
    const t = targetOf(x), mode = x.mode && x.mode !== t ? x.mode : null;
    return h('span', null, t ? t : h('span', { class: 'na' }, 'not recorded'), mode ? ' · ' + mode : null);
  }
  // the instruction of a run; a replay shows its source; a run without an instruction shows its flap(s)
  function instrOf(x) {
    if (x.kind === 'replay') return x.source_text || '';
    if (x.instruction) return x.instruction;
    const f = x.script_run && Array.isArray(x.script_run.flaps) ? x.script_run.flaps.join(', ') : '';
    return f || x.goal_sequence || '';
  }
  function endCell(x) { const t = endText(x); return h('span', { title: t }, t); }
  // one <video> tile with its failure message (the run page and the inline run detail of the dataset page use it)
  function videoTile(url, cap, failText, onReady) {
    const v = h('video', { controls: true, preload: 'metadata', playsinline: '' });
    const box = h('div', { class: 'vtile' }, cap ? h('span', { class: 'cap' }, cap) : null, v);
    if (onReady) { v.addEventListener('loadedmetadata', onReady); v.addEventListener('error', onReady); }
    v.addEventListener('error', () => { VH.clear(box); box.appendChild(h('div', { class: 'vmsg' }, failText)); });
    v.src = url;
    return box;
  }
  const isRated = (x) => !!x.outcome && x.outcome !== 'unknown';
  const dateOf = (r) => (r.started_iso ? String(r.started_iso).slice(0, 10) : '');

  // ---------------------------------------------------------------------------------------------- runs list
  VH.pages.runs = {
    async render(ctx) {
      const view = ctx.view;
      view.appendChild(VH.loadingBox('Loading runs...'));
      const r = await VH.loadRuns();
      VH.clear(view);
      view.appendChild(h('h1', null, 'Inference runs'));
      if (!r.ok) { view.appendChild(VH.errorBox(r, 'Runs')); return; }
      const rows = r.data;
      if (!rows.length) { view.appendChild(VH.empty('No runs found. Is the drive mounted?')); return; }
      const uniq = (f) => Array.from(new Set(rows.map(f).filter((v) => v != null && v !== ''))).sort();
      const opt = (label, list) => [{ value: '', label }].concat(list.map((v) => ({ value: v, label: v })));
      const q = ctx.query || {};
      const sessions = SESSION_NAMES(rows);                      // only runs that have a trial label bring this filter and the Trial column
      const filters = VH.filterBar([
        { id: 'text', label: 'Filter', placeholder: 'config, instruction...' },
        { id: 'kind', label: 'Kind', type: 'select', options: opt('all', uniq((x) => x.kind)), value: q.kind },
        { id: 'model', label: 'Model', type: 'select', options: [{ value: '', label: 'all' }, { value: '__none__', label: '(unknown)' }].concat(uniq((x) => x.model_id).map((v) => ({ value: v, label: v }))), value: q.model },
        { id: 'arm', label: 'Arm', type: 'select', options: opt('any', uniq((x) => x.arm)), value: q.arm },
        { id: 'mode', label: 'Mode', type: 'select', options: opt('any', uniq((x) => x.mode)), value: q.mode },
        { id: 'outcome', label: 'Outcome', type: 'select', options: [{ value: '', label: 'any' }, { value: 'not rated', label: 'not rated' }].concat(OUTCOMES.map((v) => ({ value: v, label: v }))), value: q.outcome },
        { id: 'from', label: 'From', type: 'date' }, { id: 'to', label: 'To', type: 'date' },
      ].concat(sessions.length ? [{ id: 'session', label: 'Trial session', type: 'select', options: opt('all', sessions), value: q.session }] : []), apply);
      const mc = VH.moreColumns('runs-more-columns', null, 'runs-more');
      const unratedChip = h('button', { type: 'button', class: 'chip warn unrated-chip', id: 'runs-unrated', hidden: true });
      const countUnrated = () => rows.filter((x) => x.kind !== 'rosbag' && !isRated(x)).length;
      function refreshChip() {
        const n = countUnrated();
        unratedChip.hidden = n === 0;
        unratedChip.textContent = n + ' run' + (n === 1 ? '' : 's') + ' not rated';
      }
      unratedChip.addEventListener('click', () => { filters.set ? filters.set('outcome', 'not rated') : null; apply(); });
      const table = VH.dataTable({
        rows, showMore: mc.on, pageSize: 25, noun: 'runs', pagerId: 'runs-pager', sort: { key: 'started_iso', dir: -1 }, emptyText: 'No run matches the filter.',
        onRow: (x) => { location.hash = '#/run/' + VH.enc(x.id); },
        columns: [
          { key: 'started_iso', label: 'Time', cls: 'nowrap', keep: true, value: (x) => x.started_iso, cell: (x) => h('span', { title: VH.when(x.started_iso) }, VH.whenShort(x.started_iso)) },
          { key: 'model', label: 'Model / source', title: 'The model of the run, or the run a replay came from. "guess" means the link was inferred (from the rollout config name or a log), not recorded; you can override it on the run page.', value: (x) => x.model_id, cell: modelCell },
          { key: 'instruction', label: 'Instruction / flap', cls: 'ellip', value: instrOf, cell: (x) => { const t = instrOf(x); return h('span', { title: t || '' }, t || h('span', { class: 'na' }, 'not recorded')); } },
          { key: 'duration_s', label: 'Duration', num: true, keep: true, value: (x) => x.duration_s, cell: (x) => VH.dur(x.duration_s) },
          { key: 'end', label: 'End status', title: 'How the run ended (the log or the job record), not your rating', value: endText, cell: endCell, cls: 'ellip' },
        ].concat(sessions.length ? [{ key: 'trial', label: 'Trial', keep: true, title: 'Session, trial number and the operator label of each flap', value: (x) => (x.trial ? x.trial.session + ' ' + String(1000 + (x.trial.trial || 0)) : ''), cell: trialCell }] : []).concat([
          { key: 'outcome', label: 'Outcome', keep: true, title: 'Your rating of the run, else the trial label', value: (x) => x.outcome, cell: (x) => (x.kind === 'rosbag' ? outcomeNode(x.outcome) : outcomeControl(x, () => { refreshTop(); refreshChip(); })) },
          { key: 'open', label: '', keep: true, sortable: false, cell: (x) => VH.runLink(x.id, 'Open ›') },
          { key: 'kind', label: 'Kind', more: true, value: (x) => x.kind, cell: (x) => h('span', null, x.kind, x.stub ? [' ', VH.chip('stub', 'unk', 'A stub server answered: no model ran. Not counted in the model statistics.')] : null) },
          { key: 'config_name', label: 'Config / target', more: true, cls: 'ellip', value: (x) => (x.kind === 'replay' ? 'replay on ' + x.target : x.script_run ? 'hub script run on ' + x.script_run.target : x.config_name),
            cell: (x) => { const t = x.kind === 'replay' ? 'replay on ' + VH.any(x.target) : x.script_run ? 'hub script run on ' + VH.any(x.script_run.target) : x.config_name; return h('span', { title: t || '' }, t); } },
          { key: 'target', label: 'Target / mode', more: true, value: (x) => (targetOf(x) || '') + ' ' + (x.mode || ''), cell: targetModeCell },
          { key: 'arm', label: 'Arm', more: true, value: (x) => x.arm, cell: (x) => VH.shortArm(x.arm) },
          { key: 'counts', label: 'Queries / passed / refused / sent', more: true, num: true, value: (x) => x.queries, cell: counts },
          { key: 'latency', label: 'Latency', more: true, num: true, value: (x) => x.latency_ms_median, cell: (x) => VH.num(x.latency_ms_median, 0, ' ms') },
        ]),
      });
      mc.bind(table);
      // results of the model the list is filtered to (script_tally of the catalog, built once per catalog build)
      const topBox = h('div', { id: 'runs-tally' });
      let topModel = null;
      async function refreshTop() {
        if (!topModel) { VH.setChildren(topBox, null); return; }
        const id = topModel;
        const mr = await VH.loadModels();
        if (topModel !== id || ctx.gone) return;
        const m = mr.ok ? (mr.data || []).find((y) => y.id === id) : null;
        VH.setChildren(topBox, m && m.script_tally && VH.scriptTally ? h('div', { class: 'card' }, h('h3', null, 'Script runs of ' + id), VH.scriptTally(m.script_tally, null)) : null);
      }
      function apply() {
        refreshChip();
        const f = filters.values();
        const one = f.model && f.model !== '__none__' ? f.model : null;
        if (one !== topModel) { topModel = one; refreshTop(); }
        const t = (f.text || '').trim().toLowerCase();
        table.setRows(rows.filter((x) => {
          if (f.kind && x.kind !== f.kind) return false;
          if (f.model === '__none__' ? !!x.model_id : (f.model && x.model_id !== f.model)) return false;
          if (f.arm && x.arm !== f.arm) return false;
          if (f.mode && x.mode !== f.mode) return false;
          if (f.outcome === 'not rated' ? (x.kind === 'rosbag' || isRated(x)) : (f.outcome && x.outcome !== f.outcome)) return false;
          if (f.session && x.trial_session !== f.session) return false;
          if (f.from && dateOf(x) < f.from) return false;
          if (f.to && dateOf(x) > f.to) return false;
          if (t && !([x.id, x.config_name, x.instruction, x.notes].join(' ').toLowerCase().includes(t))) return false;
          return true;
        }));
      }
      view.appendChild(topBox);
      view.appendChild(h('div', { class: 'row' }, unratedChip));
      filters.el.className += ' toolbar flexbar';                      // many filters: they wrap, the listing look is the same as Datasets and Models
      view.appendChild(filters.el);
      view.appendChild(h('div', { class: 'row', id: 'runs-tools' }, table.pager, mc.btn));
      view.appendChild(h('div', { class: 'catalog-table' }, table.el));
      view.appendChild(h('div', { class: 'row', id: 'runs-tools-bottom' }, table.pager2));          // the pager again, below the table
      apply();
    },
  };

  // ---------------------------------------------------------------------------------------------- replay record tables
  const GOAL_STATUS = { 4: 'succeeded', 5: 'canceled', 6: 'aborted' };
  function goalTable(g) {
    if (!g || !Object.keys(g).length) return null;
    const planned = VH.isNum(g.planned_duration_s) ? g.planned_duration_s : null;
    const executed = VH.isNum(g.executed_s) ? g.executed_s : (planned == null && VH.isNum(g.duration_s) ? g.duration_s : null);
    const partial = executed != null && planned != null && executed < planned - 0.5;
    return VH.kvTable(compact({ 'Performed': g.performed === undefined ? undefined : (g.performed ? 'yes' : 'no'),
      'Planned duration': planned != null ? VH.dur(planned) : undefined,
      'Executed': executed != null ? VH.dur(executed) + (partial ? ' (stopped before the end)' : '') : undefined,
      'Goal result': g.status == null ? undefined : (GOAL_STATUS[g.status] || String(g.status)) + (g.error_string ? ' (' + g.error_string + ')' : ''),
      'Worst tracking error': VH.isNum(g.worst_track_err_deg) ? VH.num(g.worst_track_err_deg, 2, ' deg') + (partial ? ' (over the executed part)' : '') : undefined,
      'Arrival error': VH.isNum(g.arrival_err_deg) ? VH.num(g.arrival_err_deg, 2, ' deg') : undefined,
      'Final error': VH.isNum(g.final_err_deg) ? VH.num(g.final_err_deg, 2, ' deg') : undefined, 'Cancelled because': g.cancel_reason || undefined }));
  }
  function compact(o) { const out = {}; for (const k of Object.keys(o)) if (o[k] !== undefined && o[k] !== null) out[k] = o[k]; return out; }
  function policyTables(view, run, rec) {
    const o = rec.outcome || {}, c = o.counts || {}, inf = rec.inference || {}, lat = inf.latency_ms || {}, trk = rec.tracking, env = rec.envelope || {}, mdl = rec.model || {}, srcE = rec.source_episode || {};
    const ms = (v) => (VH.isNum(v) ? VH.num(v, 0, ' ms') : undefined);
    view.appendChild(h('div', { class: 'card', id: 'policy-card' }, h('h3', null, 'Model run'), VH.kvTable(compact({ Model: mdl.id, Mode: rec.mode, 'Stub server': rec.stub ? 'yes: no model ran, not counted in the statistics' : 'no',
      'Rollout config': mdl.rollout_config, Instruction: mdl.instruction, Profile: mdl.profile, Kind: VH.variantText(mdl.variant) || undefined, 'Checkpoint step': VH.isNum(mdl.step) ? String(mdl.step) : undefined, 'Checkpoint sha256': mdl.sha256 ? String(mdl.sha256).slice(0, 16) + '...' : undefined,
      'Camera fit': mdl.fit || (rec.cameras && rec.cameras.fit) || undefined, 'Camera frame sizes': rec.cameras && rec.cameras.frame_sizes ? Object.keys(rec.cameras.frame_sizes).map((k) => k + ' ' + rec.cameras.frame_sizes[k].join('x')).join(', ') : undefined,
      'Mock cameras': (rec.cameras && rec.cameras.source) ? 'dataset ' + VH.any(srcE.dataset) + ' episode ' + VH.any(srcE.episode) + ', ' + VH.any(rec.cameras.end) + (rec.cameras.mode ? ' (' + rec.cameras.mode + ')' : '') : undefined,
      Target: rec.target, Arm: rec.arm, Status: rec.status, Reason: (rec.stopped_by && rec.stopped_by.text) || rec.reason, Started: VH.when(rec.started_iso), Ended: VH.when(rec.ended_iso) }))));
    view.appendChild(h('div', { class: 'card', id: 'policy-outcome' }, h('h3', null, 'How it ended'), VH.kvTable(compact({ 'End': o.end_code, 'Reason': o.end_reason,
      Queries: c.queries, 'Segments sent': c.segments_sent, 'Segments dropped': c.segments_dropped, Holds: c.holds, 'First refusing gate': o.first_refusal_gate || 'none' }))));
    view.appendChild(h('div', { class: 'card', id: 'policy-numbers' }, h('h3', null, 'Numbers'), VH.kvTable(compact({
      'Inference (client round trip)': lat.median == null ? 'not recorded' : 'median ' + ms(lat.median) + ', p95 ' + ms(lat.p95) + ', max ' + ms(lat.max) + ' over ' + inf.n + ' queries',
      'EEF gap (model EEF output vs forward kinematics of its joints)': inf.eef_gap_cm && VH.isNum(inf.eef_gap_cm.median) ? 'median ' + VH.num(inf.eef_gap_cm.median, 2, ' cm') + ', worst ' + VH.num(inf.eef_gap_cm.max, 2, ' cm') + ' over ' + inf.eef_gap_cm.n + ' queries' : undefined,
      'Inference (server reported)': inf.server_ms ? 'median ' + ms(inf.server_ms.median) + ', p95 ' + ms(inf.server_ms.p95) : 'not recorded',
      'Tracking error': rec.mode === 'observe' ? 'not applicable (observe: nothing was sent)' : (trk ? 'RMS ' + VH.num(trk.rms_err_deg, 2, ' deg') + ', worst ' + VH.num(trk.max_err_deg, 2, ' deg') + ' over ' + trk.segments + ' segments' : 'not recorded'),
      'Worst residual to a segment end': trk && VH.isNum(trk.max_residual_deg) ? VH.num(trk.max_residual_deg, 2, ' deg') : undefined, 'Peak measured speed': trk && VH.isNum(trk.peak_vel) ? VH.num(trk.peak_vel, 3, ' rad/s') : undefined,
      [VH.policy.ENV_LABEL(rec.mode)]: VH.isNum(env.max_dev_from_start_deg) ? VH.num(env.max_dev_from_start_deg, 1, ' deg') + ' (limit ' + VH.num(env.limit_deg, 0, ' deg') + ')' : 'not recorded',
      'Holds': (rec.holds || []).length ? rec.holds.map((x) => x.reason + ' ' + VH.num(x.seconds, 1, ' s')).join('; ') : 'none',
      'Collision checks': rec.path_check_segments && rec.path_check_segments.n ? rec.path_check_segments.n + ' segments, worst ' + ms(rec.path_check_segments.worst_ms) : 'none (no collision check is configured for this target)' }))));
    if ((rec.status === 'stopped' || rec.standstill_verified != null || rec.cancel_confirmed != null) && VH.policy && VH.policy.standstillNode) view.appendChild(h('div', { class: 'card', id: 'policy-standstill' }, h('h3', null, 'After the stop'), VH.policy.standstillNode(rec)));
    if ((rec.limits_rows || []).length) view.appendChild(h('div', { class: 'card', id: 'policy-limits' }, h('h3', null, 'Limits that applied'), VH.kvTable(Object.fromEntries(rec.limits_rows.map((x) => [x.name, x.value])))));
    const checks = rec.checks || [];
    if (checks.length) view.appendChild(h('div', { class: 'card' }, h('h3', null, 'Checks'), VH.dataTable({ rows: checks, emptyText: 'none', columns: [
      { key: 'ok', label: 'Result', value: (x) => (x.ok ? 'ok' : 'FAILED'), cell: (x) => h('span', { class: x.ok ? 'outcome-success' : 'outcome-fail' }, x.ok ? 'ok' : 'FAILED') },
      { key: 'name', label: 'Check', value: (x) => VH.plainCheck(x).label }, { key: 'detail', label: 'Detail', cls: 'clip', value: (x) => VH.plainCheck(x).detail }] }).el));
  }
  function replayTables(view, run, rec) {
    const src = rec.source || {}, prm = rec.params || {};
    const cards = [];
    cards.push(h('div', { class: 'card' }, h('h3', null, 'What was replayed'), VH.kvTable(compact({
      Source: run.source_text, Signal: src.signal, Episode: src.type === 'dataset' ? src.episode : undefined, Target: rec.target, Arm: rec.arm ? String(rec.arm) : undefined,
      Slice: (VH.isNum(prm.start_s) && prm.start_s > 0) || VH.isNum(prm.end_s) ? (VH.isNum(prm.start_s) ? prm.start_s : 0) + ' s to ' + (VH.isNum(prm.end_s) ? prm.end_s + ' s' : 'the end') : 'whole recording',
      Speed: VH.isNum(prm.speed) ? prm.speed + 'x' : undefined }))));
    cards.push(h('div', { class: 'card' }, h('h3', null, 'Result'), VH.kvTable(compact({ Status: rec.status, Reason: (rec.stopped_by && rec.stopped_by.text) || rec.reason,
      'Raw reason (log)': rec.reason_raw, 'Exit code': rec.exit_code != null ? String(rec.exit_code) : undefined, Started: VH.when(rec.started_iso), Ended: VH.when(rec.ended_iso) }))));
    const lim = {};
    for (const k of ['max_vel', 'max_acc', 'smooth_s', 'rate_hz', 'max_dev_deg', 'limit_margin_deg', 'max_jump_deg', 'approach_vel', 'max_track_err_deg', 'stale_cancel_s']) if (VH.isNum(prm[k])) lim[k.replace(/_/g, ' ')] = prm[k];
    if (Object.keys(lim).length) cards.push(h('div', { class: 'card' }, h('h3', null, 'Limits used'), VH.kvTable(lim)));
    const at = goalTable(rec.approach), rt = goalTable(rec.replay);
    if (at) cards.push(h('div', { class: 'card' }, h('h3', null, 'Approach'), at));
    if (rt) cards.push(h('div', { class: 'card' }, h('h3', null, 'Replay'), rt));
    const comps = (rec.hardware && rec.hardware.components) || [];
    if (comps.length) cards.push(h('div', { class: 'card' }, h('h3', null, 'Hardware at the start (expected ' + VH.any(rec.hardware.expected) + ')'), VH.dataTable({ rows: comps,
      columns: [{ key: 'name', label: 'Component', value: (c) => c.name }, { key: 'class_type', label: 'Plugin (class_type)', value: (c) => c.class_type }, { key: 'state', label: 'State', value: (c) => c.state }] }).el));
    const checks = rec.checks || [];
    if (checks.length) cards.push(h('div', { class: 'card' }, h('h3', null, 'Checks'), VH.dataTable({ rows: checks, emptyText: 'none',
      columns: [{ key: 'name', label: 'Check', value: (c) => VH.plainCheck(c).label, cell: (c) => h('span', { title: VH.plainCheck(c).raw }, VH.plainCheck(c).label) },
        { key: 'ok', label: 'Result', value: (c) => (c.ok ? 'ok' : 'FAILED'), cell: (c) => h('span', { class: c.ok ? 'outcome-success' : 'outcome-fail' }, c.ok ? 'ok' : 'FAILED') },
        { key: 'detail', label: 'Detail', cls: 'clip', value: (c) => VH.plainCheck(c).detail, cell: (c) => h('span', { title: VH.plainCheck(c).raw }, VH.plainCheck(c).detail) }] }).el));
    view.appendChild(h('div', { class: 'cols' }, cards.slice(0, 2)));
    for (const c of cards.slice(2)) view.appendChild(c);
  }

  // ---------------------------------------------------------------------------------------------- replay record charts
  // joints.csv of a replay record: t_s, phase, q1..q6 (measured), c1..c6 (planned reference), track_err_deg
  function replayCharts(view, run, rec, s) {
    if (!(s && s.columns && s.rows && s.rows.length)) { view.appendChild(VH.empty('No joint log rows were recorded (the job ended before any motion).')); return; }
    const cols = s.columns;
    const ix = (n) => cols.indexOf(n);
    if (ix('q1') >= 0 && ix('c1') >= 0) {
      const f = 180 / Math.PI;
      const phases = s.phase || [];
      const markers = [];
      for (let i = 1; i < phases.length; i++) if (phases[i] !== phases[i - 1] && VH.isNum(s.t[i])) markers.push({ x: s.t[i], color: VH.tok('--warn-fg', '#e3b341'), solid: true, label: phases[i] });
      const meas = [], ref = [];
      for (let j = 1; j <= 6; j++) {
        meas.push({ name: 'joint' + j + ' measured', color: VH.JOINT_COLORS[j - 1], x: s.t, y: s.rows.map((r) => (r[ix('q' + j)] == null ? null : r[ix('q' + j)] * f)) });
        ref.push({ name: 'joint' + j + ' planned', color: VH.JOINT_COLORS[j - 1], dash: true, x: s.t, y: s.rows.map((r) => (r[ix('c' + j)] == null ? null : r[ix('c' + j)] * f)) });
      }
      view.appendChild(h('h2', null, 'Planned vs measured'));
      view.appendChild(h('div', { class: 'card' }, h('p', { class: 'muted small-text' }, 'Solid = measured joint angle, dashed = the planned reference of the running goal. Yellow lines mark a new phase (approach, replay).'),
        VH.linePlot({ height: 300, xLabel: 'time since job start (s)', yLabel: 'joint angle (deg)', series: meas.concat(ref), markers, yFmt: (v) => v.toFixed(1), xFmt: (v) => v.toFixed(1) }).el));
      if (ix('track_err_deg') >= 0) {
        view.appendChild(h('div', { class: 'card' }, VH.linePlot({ height: 180, xLabel: 'time since job start (s)', yLabel: 'tracking error (deg)', markers,
          series: [{ name: 'tracking error', color: VH.tok('--bad-fg', '#ff7b72'), x: s.t, y: s.rows.map((r) => r[ix('track_err_deg')]) }], yFmt: (v) => v.toFixed(2), xFmt: (v) => v.toFixed(1) }).el));
      }
      return;
    }
    const series = cols.map((c, j) => ({ name: c, color: VH.JOINT_COLORS[j % 6], x: s.t, y: s.rows.map((row) => row[j]) }));
    view.appendChild(h('h2', null, 'Joint log'));
    view.appendChild(h('div', { class: 'card' }, VH.linePlot({ height: 260, xLabel: 'time (s)', yLabel: 'logged value (as recorded, rad)', series }).el));
  }

  // ---------------------------------------------------------------------------------------------- hub script run (the colleague's script started from the Robot page)
  const fmtBytes = (n) => (VH.isNum(n) ? (n >= 1e9 ? (n / 1e9).toFixed(2) + ' GB' : (n / 1e6).toFixed(1) + ' MB') : null);
  function scriptRunCard(run) {
    const sr = run.script_run || {};
    const box = h('div', { class: 'card', id: 'script-run-card-run' }, h('h3', null, 'Hub script run'));
    box.appendChild(h('p', { class: 'muted small-text', id: 'script-run-source' }, 'Started from this hub; the model comes from the run record.'));
    const sc = sr.script || {};
    box.appendChild(VH.facts([
      ['Run', sr.run_id], ['Target', sr.target], ['Mode', (sr.mode_label || sr.mode || '') + (sr.moves ? ' (moves the arm)' : ' (no movement)')],
      ['Options', VH.scriptRunOptionsText ? VH.scriptRunOptionsText(sr) || null : null], ['Script version', sc.label ? sc.label + (sc.sha256 ? ' (sha256 ' + String(sc.sha256).slice(0, 12) + ')' : '') : null],
      ['How it ended', sr.state === 'finished' || sr.end_kind ? (sr.end_kind || '') + (sr.ended_by ? ': ' + sr.ended_by : '') : (sr.state || null)],
    ].filter((f) => f[1] != null && f[1] !== '')));
    if (sr.command_line) box.appendChild(VH.fold('run-script-command', 'Show command', h('pre', { class: 'log sr-cmd', id: 'script-run-command' }, sr.command_line)));
    if (sr.has_console) box.appendChild(h('p', null, h('a', { id: 'script-run-console', href: VH.mediaUrl('script_run', { what: 'console', run: sr.run_id }), target: '_blank', rel: 'noopener' }, 'Open console.log')));
    if ((sr.snap || []).length) {
      box.appendChild(h('div', { id: 'script-run-snaps', class: 'sr-snaps' }, sr.snap.map((n) => h('figure', null, h('img', { src: VH.mediaUrl('script_run', { what: 'snap', run: sr.run_id, name: n }), alt: 'camera snapshot ' + n }), h('figcaption', null, n)))));
    }
    const b = sr.bag;
    if (b) {
      const tbl = (b.topics || []).length ? VH.dataTable({ rows: b.topics, emptyText: 'none', columns: [{ key: 'name', label: 'Topic', value: (t) => t.name }, { key: 'count', label: 'Messages', num: true, value: (t) => t.count }] }).el : null;
      box.appendChild(h('div', { id: 'script-run-bag' }, h('h4', null, 'Bag'), VH.facts([['State', b.state], ['Folder', b.dir], ['Size', fmtBytes(b.size_bytes)], ['Duration', VH.isNum(b.duration_s) ? VH.dur(b.duration_s) : null],
        ['Messages', VH.isNum(b.message_count) ? String(b.message_count) : null], ['Problem', b.problem]].filter((f) => f[1] != null && f[1] !== '')), tbl));
    }
    return box;
  }

  // ---------------------------------------------------------------------------------------------- trial label and recorder media (terminal runs)
  // The operator's label of the trial this run belongs to (trials.jsonl of the model folder): per flap the label and what the client saw.
  function trialCard(run) {
    const t = run.trial;
    if (!t) return null;
    const flaps = (t.flaps && t.flaps.length) ? t.flaps : Object.keys(t.labels || {});
    const rows = flaps.map((f) => { const a = (t.auto || {})[f] || {}; return { flap: f, label: (t.labels || {})[f] || null, reason: a.reason, steps: a.steps, off: a.off_track_pct }; });
    const box = h('div', { class: 'card', id: 'run-trial' }, h('h3', null, 'Trial label'));
    if (t.unsafe) box.appendChild(h('div', { class: 'notice warn', id: 'run-trial-unsafe', role: 'status' }, 'A flap was labelled unsafe.'));
    box.appendChild(VH.facts([['Session', t.session], ['Trial', t.trial != null ? String(t.trial) : null], ['Time', t.time ? VH.when(t.time) : null], ['Ended', t.end], ['Note', t.note]]));
    box.appendChild(VH.dataTable({ rows, emptyText: 'no flaps', columns: [
      { key: 'flap', label: 'Flap', value: (x) => x.flap },
      { key: 'label', label: 'Label', value: (x) => x.label, cell: (x) => (x.label ? VH.chip(x.label, FLAP_LABEL_CLASS[x.label] || 'unk') : h('span', { class: 'na' }, VH.DASH)) },
      { key: 'reason', label: 'Stopped because', value: (x) => x.reason, cell: (x) => (x.reason ? String(x.reason) : VH.DASH) },
      { key: 'steps', label: 'Steps', num: true, value: (x) => x.steps, cell: (x) => (x.steps != null ? String(x.steps) : VH.DASH) },
      { key: 'off', label: 'Off-track', num: true, value: (x) => x.off, cell: (x) => (x.off != null ? x.off + ' %' : VH.DASH) }] }).el);
    return box;
  }
  // What the recorder wrote next to the log: overview picture, one player with a camera choice, the plots, the end reason and the events.
  function recorderCard(run) {
    const rec = run.recorder;
    if (!rec) return null;
    const media = rec.media || [];
    const url = (name) => VH.mediaUrl('run_rec', { id: run.id, name });
    const box = h('div', { class: 'card', id: 'run-recorder' }, h('h3', null, 'Recording'));
    box.appendChild(VH.facts([['Ended', rec.end_reason], ['Cameras', (rec.cameras || rec.cams || []).join(', ')]]));
    const vids = media.filter((m) => m.endsWith('.mp4')).sort((a, b) => (a.startsWith('attention') ? 1 : 0) - (b.startsWith('attention') ? 1 : 0));          // the attention video last
    if (vids.length) {
      const sel = h('select', { id: 'rec-cam', 'aria-label': 'camera' }, vids.map((v) => h('option', { value: v }, v.replace(/\.mp4$/, ''))));
      const holder = h('div', { id: 'rec-player' });
      sel.value = vids[0];
      const prep = h('span', { id: 'rec-preparing', class: 'muted small-text' }, 'Preparing the video...');          // the first request of an MPEG-4 file waits for its H.264 copy
      const show = () => {
        prep.hidden = false;
        VH.setChildren(holder, videoTile(url(sel.value), null, 'This browser cannot play the video. Download it below.', () => { prep.hidden = true; }), prep, ' ',
          h('a', { id: 'rec-download', class: 'small-text', href: url(sel.value), download: sel.value, title: 'Open the file in a video player' }, 'Download ' + sel.value));
      };
      sel.addEventListener('change', show);
      box.appendChild(h('div', { class: 'row' }, h('label', null, 'Camera ', sel)));
      box.appendChild(holder);
      show();
    }
    if (media.includes('overview.jpg')) {
      const img = h('img', { id: 'rec-overview', class: 'rec-overview', alt: 'overview of the recording' });
      img.src = url('overview.jpg');
      box.appendChild(h('div', { class: 'rec-overview-box' }, h('a', { href: url('overview.jpg'), target: '_blank', rel: 'noopener', title: 'Open the picture' }, img)));
    }
    const plots = media.filter((m) => /\.(png|jpg)$/.test(m) && m !== 'overview.jpg');
    if (plots.length) box.appendChild(h('div', { class: 'imgrow rec-plots', id: 'rec-plots' }, plots.map((m) => { const img = h('img', { alt: m.replace(/\.[a-z]+$/, ''), loading: 'lazy' }); img.src = url(m); return h('figure', null, img, h('figcaption', null, m.replace(/\.[a-z]+$/, ''))); })));
    const ev = Array.isArray(run.events) ? run.events : [];
    if (ev.length) {
      const li = (e) => h('li', null, (VH.isNum(e.t) ? VH.dur(e.t) : '') + '  ' + String(e.kind).replace(/_/g, ' ') + (e.text ? ': ' + e.text : ''));
      const first = ev.slice(0, 12), rest = ev.slice(12);
      box.appendChild(h('h4', null, 'Events'));
      box.appendChild(h('ul', { id: 'rec-events', class: 'rec-events' }, first.map(li)));
      if (rest.length) box.appendChild(VH.fold('rec-events-more', 'Show all ' + ev.length + ' events', h('ul', { id: 'rec-events-rest', class: 'rec-events' }, rest.map(li))));
    }
    return box;
  }

  // ---------------------------------------------------------------------------------------------- run page
  function joint(series, j) { return (series.state || []).map((row) => (row && VH.isNum(row[j]) ? row[j] : null)); }

  VH.pages.run = {
    async render(ctx) {
      const view = ctx.view, id = ctx.parts[0];
      view.appendChild(VH.loadingBox('Loading run...'));
      await VH.session();
      const [r, mr] = await Promise.all([VH.get('/api/run', { id }), VH.loadModels()]);
      VH.clear(view);
      view.appendChild(h('p', null, VH.link('← Runs', '#/runs')));
      if (!r.ok) { view.appendChild(VH.errorBox(r, 'Run')); return; }
      const run = r.data;
      const legacyLog = run.kind === 'gr00t_real_infer';                       // this log has no gates, verdicts or end record: told once, under the title
      for (const w of run.warnings || []) if (!(legacyLog && /different log format/.test(String(w)))) view.appendChild(VH.notice(w));
      const outcomeEl = outcomeNode(run.outcome, 'Outcome: ');          // the run page labels the word next to the title
      const outcomeSrc = h('span', { class: 'muted small-text run-outcome-src', id: 'run-outcome-source' }, run.outcome_source === 'trial' ? '(trial label)' : (run.outcome_source === 'hub' ? '(rated in the hub)' : ''));
      const isReplay = run.kind === 'replay';
      const isPolicy = run.kind === 'policy';
      if (isPolicy) {
        const rc = run.record || {};
        view.appendChild(h('h1', null, run.id, ' ', VH.chip('model run on mock', 'info'), ' ', run.stub ? VH.chip('stub server', 'unk', 'A stub policy server answered: no model ran. Not counted in the model statistics.') : null, ' ',
          h('span', { class: 'statusword ' + (run.status || ''), id: 'policy-status' }, VH.any(run.status)), run.outcome && run.outcome !== 'unknown' ? h('span', null, ' ', outcomeEl) : null));
        const sb = rc.stopped_by;
        if (run.end_reason || sb) view.appendChild(h('p', { id: 'policy-reason', class: run.status === 'completed' ? 'muted' : 'outcome-partial' }, (sb && sb.text) || run.end_reason));
      } else if (isReplay) {
        const rc = run.record || {};
        view.appendChild(h('h1', null, run.id, ' ', VH.chip('replay on ' + VH.any(run.target), 'info'), ' ', h('span', { class: 'statusword ' + (run.status || ''), id: 'replay-status' }, VH.any(run.status)),
          run.outcome && run.outcome !== 'unknown' ? h('span', null, ' ', outcomeEl) : null));
        view.appendChild(h('p', { id: 'replay-source' }, run.source_run_id ? h('span', null, 'Replay of run ', VH.runLink(run.source_run_id), run.source_model_id ? " (source run's model: " + run.source_model_id + ')' : '', ', ') : 'Replay of ',
          run.source_run_id ? '' : VH.any(run.source_text) + ', ', 'signal ' + VH.any(run.signal) + ', ' + VH.shortArm(run.arm) + ' arm, target ' + VH.any(run.target)));
        const sb = rc.stopped_by;
        if (rc.reason || sb) view.appendChild(h('p', { id: 'replay-reason', class: run.status === 'completed' ? 'muted' : 'outcome-partial' }, (sb && sb.text) || rc.reason));
      } else view.appendChild(h('h1', null, run.id, ' ', VH.chip(run.kind === 'recorded' ? 'recorder only' : run.kind, 'info'), ' ', outcomeEl, outcomeSrc));
      if (legacyLog && !run.recorder) view.appendChild(h('p', { class: 'muted', id: 'run-legacy-note' }, 'Older log format: gates, verdicts and end status were not recorded'));

      const facts = [
        ['Started', VH.when(run.started_iso)], [isReplay ? 'Target' : 'Mode', run.mode], ['Arm', VH.shortArm(run.arm)], ['Backend', run.backend],
        ['Model', isReplay ? 'none: a replay on the robot has no model' : run.model_id ? h('span', null, VH.modelLink(run.model_id), run.model_link ? ' (' + linkWhy(run) + ')' : '') : (run.rec_folder ? 'no model of the hub has the folder name ' + run.rec_folder : (run.kind === 'gr00t_real_infer' ? 'model not recorded in the log' : 'unknown'))],
        ['Config', run.config_name], ['Instruction', run.instruction], ['Duration', VH.dur(run.duration_s)], ['fps', run.fps != null ? String(run.fps) : null],
      ].filter((f) => !(isReplay && ['Backend', 'Config', 'Instruction', 'fps'].includes(f[0])));
      if (isPolicy) {
        facts.push(['Queries / segments sent', [run.queries, run.sent].map((v) => VH.any(v)).join(' / ')], ['Median inference time', run.latency_ms_median == null ? 'not recorded' : VH.num(run.latency_ms_median, 0, ' ms')],
          ['Cameras', 'a played-back dataset episode whose frame follows the arm\'s position (the mock stack has no cameras)']);
      } else if (run.kind === 'rollout') {
        facts.push(['Queries', counts(run) + '  (queries / passed / refused / sent)'], ['Stale / server error / input error', [run.stale, run.server_error, run.input_error].map((v) => VH.any(v)).join(' / ')],
          ['End', endText(run) + (run.end_code != null ? ' (code ' + run.end_code + ')' : '')], ['First refusing gate', run.first_refusal_gate], ['Median latency', VH.num(run.latency_ms_median, 0, ' ms')]);
      } else if (run.kind === 'gr00t_real_infer' || run.kind === 'recorded') {
        facts.push(['Queries', run.queries != null ? String(run.queries) : null], ['Median inference time', VH.num(run.latency_ms_median, 0, ' ms')], ['Goal sequence', run.goal_sequence],
          ['Folder', run.rec_folder], ['Ended', run.recorder ? null : run.end_reason]);
      } else if (run.kind === 'rosbag') {
        for (const k of Object.keys(run)) if (['messages', 'message_count', 'topics', 'topic_count', 'bag_duration_s'].includes(k)) facts.push([k, String(run[k])]);
      }
      view.appendChild(h('div', { class: 'card' }, h('h3', null, 'Summary'), VH.facts(facts), run.path ? VH.fold('run-log-path', 'Show log path', h('code', { id: 'run-log-path' }, run.path)) : null));
      // Extension point: "Replay on robot" for a run (registered by robot.js); renders nothing without a provider.
      view.appendChild(VH.slot('run-actions', { runId: run.id, run }));
      if (run.kind === 'gr00t_real_infer' && run.script_run) view.appendChild(scriptRunCard(run));
      const tc = trialCard(run), rcard = recorderCard(run);
      if (tc) view.appendChild(tc);
      if (rcard) view.appendChild(rcard);
      if (run.kind === 'rosbag') view.appendChild(VH.notice('Rosbag folder: listed only, not parsed beyond its metadata.', 'info'));

      // operator fields (sidecar)
      if (run.kind !== 'rosbag') {
        const outSel = h('select', { id: 'run-outcome' }, OUTCOMES.map((o) => h('option', { value: o }, o)));
        outSel.value = run.outcome || 'unknown';
        const notes = h('textarea', { id: 'run-notes', maxlength: '4000', 'aria-label': 'notes' });
        notes.value = run.notes || '';
        const models = isReplay || isPolicy ? [] : (mr.ok ? mr.data : []);
        const modSel = h('select', { id: 'run-model' }, [h('option', { value: '' }, 'automatic' + (run.model_id && run.model_link !== 'sidecar' ? ' (' + run.model_id + ')' : ''))].concat(models.map((m) => h('option', { value: m.id }, m.id))));
        const overridden = run.model_link === 'sidecar';
        modSel.value = overridden ? run.model_id : '';
        const st = h('span', { class: 'muted', id: 'run-save-status', role: 'status' });
        const save = h('button', { type: 'button', class: 'primary', id: 'run-save' }, 'Save');
        // the outcome saves at once (as in the list and on the Robot page); the notes keep their Save button
        let outTouched = false;                  // a trial-derived outcome is never written to the store by the notes Save
        outSel.addEventListener('change', async () => {
          const a = await VH.saveSidecar('runs', run.id, { outcome: outSel.value }, st);
          if (a.ok) { outTouched = true; outcomeEl.className = 'outcome-' + outSel.value; outcomeEl.textContent = 'Outcome: ' + outSel.value; outcomeSrc.textContent = '(rated in the hub)'; run.outcome = outSel.value; run.outcome_source = 'hub'; st.textContent = 'Outcome saved.'; }
        });
        save.addEventListener('click', async () => {
          const fields = { notes: notes.value };
          if (run.outcome_source !== 'trial' || outTouched) fields.outcome = outSel.value;
          if (!isReplay && !isPolicy && modSel.value !== (overridden ? run.model_id : '')) fields.model_id = modSel.value || null;
          const a = await VH.saveSidecar('runs', run.id, fields, st);
          if (a.ok) {
            if (fields.outcome !== undefined) { outcomeEl.className = 'outcome-' + outSel.value; outcomeEl.textContent = 'Outcome: ' + outSel.value; }
            VH.flash('Saved.');
            if (fields.model_id !== undefined) ctx.rerender();
          }
        });
        view.appendChild(h('div', { class: 'card' }, h('h3', null, 'Your assessment (saved in the hub store)'),
          h('div', { class: 'row' }, h('label', null, 'Outcome ', outSel), isReplay || isPolicy ? null : h('label', null, 'Model ', modSel)), notes, h('div', { class: 'row' }, save, st)));
      }

      const s = run.series;
      let plot = null;
      // model runs on the mock robot: the numbers, the trajectory (commanded vs measured) and the video(s) or "not recorded"
      if (isPolicy) {
        const rec = run.record || {};
        policyTables(view, run, rec);
        for (const w of Array.isArray(rec.warnings) ? rec.warnings : []) view.appendChild(h('div', { class: 'notice', role: 'status', dataset: { recordWarning: '1' } }, String(w)));
        const vids = (rec.files && rec.files.videos) || {};
        for (const cam of Object.keys(vids)) view.appendChild(h('div', { class: 'card' }, h('h3', null, 'Video: ' + cam), videoTile(VH.mediaUrl('run_video', { id: run.id, name: vids[cam] }), cam, 'The ' + cam + ' video cannot be played in this browser.')));
        if (!Object.keys(vids).length) view.appendChild(h('p', { class: 'na', id: 'policy-no-video' }, 'Video: not recorded for this run (the mock target records none).'));
        replayCharts(view, run, rec, s);
        return;
      }
      // replay runs: joints.csv columns
      if (run.kind === 'replay') {
        const rec = run.record || {};
        replayTables(view, run, rec);
        const vids = (rec.files && rec.files.videos) || {};
        // the run record's own warnings (e.g. a configured camera that has no video: round 5) are shown, not only the read errors
        for (const w of Array.isArray(rec.warnings) ? rec.warnings : []) view.appendChild(h('div', { class: 'notice', role: 'status', dataset: { recordWarning: '1' } }, String(w)));
        const camSum = rec.recorder && rec.recorder.cameras && typeof rec.recorder.cameras === 'object' ? rec.recorder.cameras : null;
        if (camSum && Object.keys(camSum).length) {
          view.appendChild(h('div', { class: 'card', id: 'recorder-cameras' }, h('h3', null, 'Cameras of this run'), VH.dataTable({ rows: Object.keys(camSum).map((n) => Object.assign({ name: n }, camSum[n] || {})), emptyText: 'none',
            columns: [{ key: 'name', label: 'Camera', value: (c) => c.name }, { key: 'frames', label: 'Frames', value: (c) => (VH.isNum(c.frames) ? c.frames : 0) },
              { key: 'video', label: 'Video', value: (c) => (vids[c.name] ? 'yes' : 'NO VIDEO') }, { key: 'reason', label: 'Note', cls: 'clip', value: (c) => (c.reason ? String(c.reason) : '') }] }).el));
        }
        for (const cam of Object.keys(vids)) {
          const box = videoTile(VH.mediaUrl('run_video', { id: run.id, name: vids[cam] }), cam, 'The ' + cam + ' video cannot be played in this browser.');
          view.appendChild(h('div', { class: 'card' }, h('h3', null, 'Video: ' + cam), box));
        }
        replayCharts(view, run, rec, s);
        return;
      }

      // run video
      if (run.video) {
        const box = videoTile(VH.mediaUrl('run_video', { id: run.id }), null, 'The run video cannot be played in this browser.');
        view.appendChild(h('h2', null, 'Video'));
        view.appendChild(h('div', { class: 'card' }, box));
      }

      if (!s || !(s.state || []).length) {
        if (run.kind !== 'rosbag') view.appendChild(VH.empty('No query series in this run.'));
        return;
      }
      // timeline of the six joints, with refused queries and the first failing gate marked
      const state = { deg: true };
      const t = s.t || [];
      const verdict = s.verdict || [], failed = s.failed_gates || [];
      const markers = [];
      let firstFail = -1;
      for (let i = 0; i < t.length; i++) {
        if (failed[i] && failed[i].length && firstFail < 0) firstFail = i;
        if (VH.isNum(t[i]) && verdict[i] && verdict[i] !== 'pass') markers.push({ x: t[i], color: VH.JOINT_COLORS[0], width: 1 });
      }
      if (firstFail >= 0 && VH.isNum(t[firstFail])) markers.push({ x: t[firstFail], color: VH.tok('--warn-fg', '#e3b341'), solid: true, width: 2, label: 'first failing gate: ' + failed[firstFail].join(', ') + ' (query ' + (s.idx || [])[firstFail] + ')' });
      const names = s.joint_names && s.joint_names.length === 6 ? s.joint_names : [1, 2, 3, 4, 5, 6].map((j) => 'joint' + j);
      const vis = [true, true, true, true, true, true];
      const mk = () => {
        const f = state.deg ? 180 / Math.PI : 1;
        return names.map((nm, j) => ({ name: nm, color: VH.JOINT_COLORS[j], x: t, y: joint(s, j).map((v) => (v == null ? null : v * f)), visible: vis[j] }));
      };
      const holder = h('div', { class: 'card' });
      const build = () => {
        if (plot) plot.destroy();
        VH.clear(holder);
        plot = VH.linePlot({ height: 280, xLabel: 'time since the first query (s)', yLabel: state.deg ? 'joint state (deg)' : 'joint state (rad)', series: mk(), markers, cursor: true, yFmt: (v) => (state.deg ? v.toFixed(1) : v.toFixed(2)), xFmt: (v) => v.toFixed(1) });
        holder.appendChild(plot.el);
      };
      const unitBtn = h('button', { type: 'button', class: 'small toggle', id: 'run-unit', 'aria-pressed': 'true' }, 'degrees');
      unitBtn.addEventListener('click', () => { state.deg = !state.deg; unitBtn.setAttribute('aria-pressed', state.deg ? 'true' : 'false'); unitBtn.textContent = state.deg ? 'degrees' : 'radians'; build(); });
      const legend = VH.legendToggles(names.map((nm, j) => ({ label: nm, color: VH.JOINT_COLORS[j], get: () => vis[j], set: (v) => { vis[j] = v; } })), () => plot && plot.setSeries(mk()));
      view.appendChild(h('h2', null, 'Timeline'));
      view.appendChild(h('div', { class: 'row' }, legend, unitBtn));
      build();
      view.appendChild(holder);
      const nRef = markers.filter((m) => !m.solid).length;
      view.appendChild(h('p', { class: 'muted small-text' }, (nRef ? nRef + ' query/queries with a verdict other than pass (red dashed lines). ' : 'No refused queries. ') + (firstFail >= 0 ? 'The yellow line is the first query that failed a gate.' : '') + (s.decimated_from > s.points ? ' Showing ' + s.points + ' of ' + s.decimated_from + ' queries.' : '')));

      // saved camera images
      const imgs = s.images || [];
      if (imgs.some((a) => a && a.length)) {
        const idxs = imgs.map((a, i) => i).filter((i) => imgs[i] && imgs[i].length);
        const slider = h('input', { type: 'range', class: 'grow', id: 'run-img-slider', min: '0', max: String(idxs.length - 1), step: '1', value: '0', 'aria-label': 'query' });
        const row = h('div', { class: 'imgrow' });
        const cap = h('div', { class: 'muted', id: 'run-img-cap' });
        const show = (k) => {
          const i = idxs[Math.max(0, Math.min(idxs.length - 1, k))];
          VH.clear(row);
          for (const rel of imgs[i]) {
            const m = /_([^_/]+)\.jpg$/.exec(rel);
            const img = h('img', { alt: 'camera ' + (m ? m[1] : '') + ', query ' + (s.idx || [])[i], loading: 'lazy' });
            img.src = VH.mediaUrl('run_image', { id: run.id, name: rel });
            row.appendChild(h('figure', null, img, h('figcaption', null, m ? m[1] : rel)));
          }
          VH.setChildren(cap, 'query ' + (s.idx || [])[i] + ' at ' + VH.num(t[i], 1, ' s') + ', verdict ' + VH.any(verdict[i]) + (failed[i] && failed[i].length ? ', failed: ' + failed[i].join(', ') : ''));
          slider.value = String(k);
          if (plot && VH.isNum(t[i])) plot.setCursor(t[i]);
        };
        slider.addEventListener('input', () => show(parseInt(slider.value, 10)));
        view.appendChild(h('h2', null, 'Saved images'));
        view.appendChild(h('div', { class: 'card' }, h('div', { class: 'row' }, h('button', { type: 'button', class: 'small', id: 'run-img-prev', onclick: () => show(parseInt(slider.value, 10) - 1) }, '‹'), slider,
          h('button', { type: 'button', class: 'small', id: 'run-img-next', onclick: () => show(parseInt(slider.value, 10) + 1) }, '›')), cap, row));
        show(0);
      }

      // per-query table
      const rowsQ = [];
      for (let i = 0; i < t.length; i++) rowsQ.push({ i, idx: (s.idx || [])[i], t: t[i], verdict: verdict[i], failed: failed[i] || [], latency: (s.latency_ms || [])[i], sent: (s.sent || [])[i] });
      let limit = 300;
      const tableBox = h('div');
      const renderTable = () => {
        VH.clear(tableBox);
        const shown = rowsQ.slice(0, limit);
        tableBox.appendChild(VH.dataTable({
          rows: shown, sort: { key: 'idx', dir: 1 },
          columns: [{ key: 'idx', label: 'Query', num: true, value: (x) => x.idx }, { key: 't', label: 'Time (s)', num: true, value: (x) => x.t, cell: (x) => VH.num(x.t, 1) },
            { key: 'verdict', label: 'Verdict', value: (x) => x.verdict, cell: (x) => h('span', { class: x.verdict && x.verdict !== 'pass' ? 'outcome-fail' : '' }, VH.any(x.verdict)) },
            { key: 'failed', label: 'Failed gates', value: (x) => x.failed.join(', '), cell: (x) => x.failed.join(', ') },
            { key: 'latency', label: 'Latency (ms)', num: true, value: (x) => x.latency, cell: (x) => VH.num(x.latency, 0) },
            { key: 'sent', label: 'Sent', value: (x) => (x.sent == null ? null : (x.sent ? 'yes' : 'no')) }],
        }).el);
        if (rowsQ.length > limit) tableBox.appendChild(h('button', { type: 'button', class: 'small', onclick: () => { limit = rowsQ.length; renderTable(); } }, 'Show all ' + rowsQ.length + ' queries'));
      };
      renderTable();
      view.appendChild(h('h2', null, 'Queries'));
      view.appendChild(h('div', { class: 'card' }, tableBox));
    },
  };

  // ---------------------------------------------------------------------------------------------- inline run detail (dataset page)
  // The trajectory and the video(s) of one run, filled into `box` when its row is opened (nothing is fetched before).
  VH.runInline = async function (box, runId, isGone) {
    VH.setChildren(box, VH.loadingBox('Loading run...'));
    await VH.session();
    const r = await VH.get('/api/run', { id: runId });
    if (isGone && isGone()) return;
    if (!r.ok) { VH.setChildren(box, VH.errorBox(r, 'Run')); return; }
    const run = r.data, s = run.series, wrap = h('div');
    wrap.appendChild(h('p', null, VH.link('Open the full run page', '#/run/' + VH.enc(run.id)), run.kind === 'replay' || run.kind === 'policy' ? ' (checks, limits, notes)' : ' (gates, saved images, notes)'));
    if (run.kind === 'replay' || run.kind === 'policy') {
      const rec = run.record || {};
      const vids = (rec.files && rec.files.videos) || {};
      for (const cam of Object.keys(vids)) wrap.appendChild(h('div', null, h('h3', null, 'Video: ' + cam), videoTile(VH.mediaUrl('run_video', { id: run.id, name: vids[cam] }), cam, 'The ' + cam + ' video cannot be played in this browser.')));
      if (!Object.keys(vids).length) wrap.appendChild(h('p', { class: 'na' }, 'Video: not recorded for this run.'));
      replayCharts(wrap, run, rec, s);
    } else {
      if (run.video) wrap.appendChild(h('div', null, h('h3', null, 'Video'), videoTile(VH.mediaUrl('run_video', { id: run.id }), null, 'The run video cannot be played in this browser.')));
      else wrap.appendChild(h('p', { class: 'na' }, 'Video: not recorded for this run.'));
      if (s && (s.state || []).length) {
        const names = s.joint_names && s.joint_names.length === 6 ? s.joint_names : [1, 2, 3, 4, 5, 6].map((j) => 'joint' + j);
        const f = 180 / Math.PI;
        wrap.appendChild(h('h3', null, 'Joint states over the run'));
        wrap.appendChild(VH.linePlot({ height: 220, xLabel: 'time since the first query (s)', yLabel: 'joint state (deg)', cursor: true, yFmt: (v) => v.toFixed(1), xFmt: (v) => v.toFixed(1),
          series: names.map((nm, j) => ({ name: nm, color: VH.JOINT_COLORS[j], x: s.t, y: joint(s, j).map((v) => (v == null ? null : v * f)) })) }).el);
      } else wrap.appendChild(h('p', { class: 'na' }, 'Trajectory: not recorded for this run.'));
    }
    VH.setChildren(box, wrap);
  };

  // ---------------------------------------------------------------------------------------------- reports
  VH.pages.reports = {
    async render(ctx) {
      const view = ctx.view;
      view.appendChild(VH.loadingBox('Loading reports...'));
      const r = await VH.loadReports();
      VH.clear(view);
      view.appendChild(h('h1', null, 'Reports'));
      if (!r.ok) { view.appendChild(VH.errorBox(r, 'Reports')); return; }
      if (!r.data.length) { view.appendChild(VH.empty('No reports found in the GR00T share folder (drive not mounted?).')); return; }
      await VH.session();
      const reps = r.data;
      const PREVIEW_ROWS = 10;
      const plural = (n, w) => n + ' ' + w + (n === 1 ? '' : 's');
      // the readable name: the title, else the folder name without the date and the .md, underscores as spaces
      const prettyName = (rep) => {
        if (rep.title && rep.title !== rep.id) return rep.title;
        const n = String(rep.id).replace(/\.md$/i, '').replace(/(^|[_-])20\d{6}(?=$|[_-])/, '$1').replace(/^[_-]+|[_-]+$/g, '').replace(/[_]+/g, ' ');
        return n ? n.charAt(0).toUpperCase() + n.slice(1) : String(rep.id);
      };
      const parts = (rep) => {
        const t = rep.stats && rep.stats.rows && rep.stats.rows.length ? 1 : 0, n = (rep.md_files || []).length, im = (rep.images || []).length, v = (rep.videos || []).length;
        const out = [];
        if (t) out.push(plural(t, 'table'));
        if (n) out.push(plural(n, 'text'));
        if (im) out.push(plural(im, 'plot'));
        if (v) out.push(plural(v, 'video'));
        return { text: out.join(' \u00b7 '), videoOnly: v > 0 && !t && !n && !im };
      };
      const filterIn = h('input', { type: 'search', id: 'reports-filter', placeholder: 'Filter by name', 'aria-label': 'Filter reports by name' });
      const countEl = h('span', { class: 'muted', id: 'reports-count', role: 'status' });
      view.appendChild(h('div', { class: 'row reports-toolbar' }, filterIn, countEl));
      const list = h('div', { id: 'reports-list' });
      view.appendChild(list);
      const cards = [];
      const buildBody = (rep, body) => {
        const textBox = h('div');
        const mds = rep.md_files || [];
        if (mds.length) {
          const row = h('div', { class: 'row' });
          for (const f of mds) {
            row.appendChild(h('button', { type: 'button', class: 'small', onclick: async () => {
              VH.setChildren(textBox, VH.loadingBox());
              const t = await VH.get('/api/report', { id: rep.id, path: rep.kind === 'folder' ? f : null });
              VH.setChildren(textBox, t.ok ? h('div', null, h('pre', { class: 'text' }, t.data.text), t.data.truncated ? VH.notice('Text truncated.') : null) : VH.errorBox(t, 'Report'));
            } }, 'Show ' + f));
          }
          body.appendChild(row);
        }
        if (rep.stats && rep.stats.rows && rep.stats.rows.length) {
          const cols = rep.stats.columns.map((c) => ({ key: c, label: c, value: (x) => (VH.isNum(+x[c]) && x[c] !== '' && x[c] !== null && typeof x[c] !== 'boolean' ? +x[c] : x[c]), cell: (x) => (x[c] == null ? VH.DASH : String(x[c])) }));
          const all = rep.stats.rows.slice(0, 100);
          let shownAll = all.length <= PREVIEW_ROWS;
          const tbox = h('div', { dataset: { reportTable: rep.id } });
          const renderT = () => {
            VH.clear(tbox);
            tbox.appendChild(VH.dataTable({ rows: shownAll ? all : all.slice(0, PREVIEW_ROWS), columns: cols }).el);
            if (!shownAll) tbox.appendChild(h('button', { type: 'button', class: 'small', dataset: { showAll: rep.id }, onclick: () => { shownAll = true; renderT(); } }, 'Show all (' + rep.stats.n + ')'));
            else if (rep.stats.n > 100) tbox.appendChild(h('p', { class: 'muted small-text' }, 'Showing the first 100 rows.'));
          };
          renderT();
          body.appendChild(h('h3', null, 'Statistics (' + rep.stats.source + ', ' + rep.stats.n + ' rows)'));
          body.appendChild(tbox);
        }
        const imgs = rep.images || [];
        if (imgs.length) {
          const row = h('div', { class: 'imgrow' });
          for (const f of imgs.slice(0, 4)) {
            const img = h('img', { alt: f, loading: 'lazy' });
            img.src = VH.mediaUrl('report', { id: rep.id, path: f });
            row.appendChild(h('figure', null, img, h('figcaption', null, f)));
          }
          body.appendChild(row);
        }
        if ((rep.videos || []).length) body.appendChild(h('p', { class: 'muted small-text' }, (rep.videos || []).length + ' video(s) in this folder (not played here).'));
        if (!body.children.length) body.appendChild(h('p', { class: 'muted small-text' }, 'Nothing to show for this report.'));
        body.appendChild(textBox);
      };
      for (const rep of reps) {
        const info = parts(rep);
        const name = prettyName(rep);
        const openLabel = h('span', { class: 'muted small-text', dataset: { openLabel: '1' } }, 'Open');
        const head = h('span', { class: 'repsum' }, h('strong', null, name), ' ', h('span', { class: 'muted small-text' }, rep.date || ''), ' ',
          h('span', { class: 'muted small-text', dataset: { contents: '1' } }, info.videoOnly ? 'video only' : info.text), ' ', openLabel);
        const body = h('div', { class: 'repbody' });
        const card = VH.fold('report:' + rep.id, head, body, { class: 'card reportrow' });
        card.dataset.report = rep.id;
        card.title = rep.id;
        let built = false;
        const sync = () => { openLabel.textContent = card.open ? 'Close' : 'Open'; if (card.open && !built) { built = true; buildBody(rep, body); } };
        card.addEventListener('toggle', sync);
        sync();
        list.appendChild(card);
        cards.push({ rep, card, hay: (name + ' ' + rep.id).toLowerCase() });
      }
      const applyFilter = () => {
        const q = filterIn.value.trim().toLowerCase();
        let n = 0;
        for (const c of cards) { const ok = !q || c.hay.includes(q); c.card.hidden = !ok; if (ok) n++; }
        countEl.textContent = (q ? n + ' of ' + reps.length : String(n)) + (n === 1 && !q ? ' report' : ' reports');
      };
      filterIn.addEventListener('input', applyFilter);
      applyFilter();
    },
  };
})();
