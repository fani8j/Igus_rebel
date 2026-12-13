/* Dual-arm cutting UI. Plain vanilla JS, no dependencies, works offline. */
(function () {
  'use strict';

  // ---------------------------------------------------------------- helpers
  const $ = (id) => document.getElementById(id);
  const DASH = '-';
  const HOLD_MS = 1500;
  const POLL_MS = 500, POLL_HIDDEN_MS = 2000;
  const PERIOD = { large: 125, small: 500 };      // large tile ~8 Hz, small tiles 2 Hz
  const FAIL_PERIOD_MS = 1000;
  const view = new URLSearchParams(window.location.search).get('view') || '';
  const present = view === 'present';
  if (present) document.body.classList.add('present');

  function esc(v) {
    return String(v == null ? '' : v).replace(/[&<>"']/g, (c) =>
      ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }
  function num(v, digits, unit) {
    return (typeof v === 'number' && isFinite(v)) ? v.toFixed(digits) + (unit || '') : DASH;
  }
  function any(v) { return (v == null || v === '') ? DASH : String(v); }
  function short(s, n) { s = String(s == null ? '' : s).replace(/\s+/g, ' ').trim(); return s.length <= n ? s : s.slice(0, n - 1) + '…'; }
  function setHTML(el, html) { if (el && el._h !== html) { el.innerHTML = html; el._h = html; } }
  function setText(el, t) { if (el && el.textContent !== t) el.textContent = t; }
  function at(o, ...keys) { let c = o; for (const k of keys) { if (c == null || typeof c !== 'object') return undefined; c = c[k]; } return c; }
  function n0(x) { const s = x.toFixed(0); return s === '-0' ? '0' : s; }      // no '-0' for tiny negative values
  function pct(iv) { return iv ? n0(iv[0] * 100) + '-' + n0(iv[1] * 100) : DASH; }
  function mm(iv) { return iv ? n0(iv[0]) + ' to ' + n0(iv[1]) + ' mm' : DASH; }

  // ---------------------------------------------------------- token / page id
  const pageId = (window.crypto && crypto.randomUUID) ? crypto.randomUUID()
    : 'p-' + Math.random().toString(36).slice(2) + Date.now().toString(36);
  let token = '';
  try {
    const url = new URL(window.location.href);
    const t = url.searchParams.get('token');
    if (t) {
      sessionStorage.setItem('dual_cut_token', t);
      url.searchParams.delete('token');
      history.replaceState(null, '', url.pathname + (url.search || '') + url.hash);
    }
    token = sessionStorage.getItem('dual_cut_token') || '';
  } catch (e) { /* storage blocked: the backend will answer 401 */ }

  let S = null, failCount = 0, authBad = false;
  const pending = new Set();
  let tab = 'summary';

  async function api(method, path, body) {
    const headers = { 'X-Token': token, 'X-Page-Id': pageId };
    const opts = { method, headers, cache: 'no-store' };
    if (body !== undefined) { headers['Content-Type'] = 'application/json'; opts.body = JSON.stringify(body); }
    let resp;
    try { resp = await fetch(path, opts); }
    catch (e) { return { ok: false, status: 0, message: 'request failed: ' + (e && e.message ? e.message : e) }; }
    if (resp.status === 401) { authBad = true; banners(); } else if (authBad && resp.status < 400) { authBad = false; banners(); }
    let data = null;
    try { data = await resp.json(); } catch (e) { /* not JSON */ }
    const out = (data && typeof data === 'object' && !Array.isArray(data)) ? data : {};
    out.status = resp.status;
    if (resp.status >= 400) { out.ok = false; if (!out.message) out.message = 'HTTP ' + resp.status; }
    if (typeof out.ok !== 'boolean') out.ok = false;
    return out;
  }
  const action = (name, args) => api('POST', '/api/action', { action: name, args: args || {} });

  // ----------------------------------------------------------------- banners and the "last action" line
  let errTimer = null;
  function banners() {
    $('banner-backend').hidden = failCount < 3;
    $('banner-auth').hidden = !authBad;
  }
  function showError(msg) {
    setText($('banner-error-text'), msg);
    $('banner-error').hidden = false;
    clearTimeout(errTimer);
    errTimer = setTimeout(() => { $('banner-error').hidden = true; }, 20000);
  }
  $('banner-error-close').addEventListener('click', () => { $('banner-error').hidden = true; });
  $('banner-stop-close').addEventListener('click', () => { $('banner-stop').hidden = true; });

  // The reply of the latest action stays here until the next action; rendering never touches it.
  const LABELS = { detect_and_plan: 'Detect & plan', detect: 'Detect', plan: 'Plan', cancel_job: 'Cancel', rearm: 'Rearm',
    set_execution_enabled: 'Execution', set_allow_blocked_detection: 'Blocked detection', set_side_cut_offsets: 'Side-cut offsets', reset_side_cut_offsets: 'Side-cut offsets reset', restore_side_cut_offsets: 'Side-cut offsets restore', execute: 'Cut', take_control: 'Take control', release_control: 'Release control', software_stop: 'Software stop' };
  let lastSeq = 0, jobWatch = null;
  function setLast(cls, text) {
    lastSeq++;
    const el = $('last-action');
    el.className = 'lastaction ' + cls;
    setText(el, text);
  }

  // ------------------------------------------------------------ software stop
  $('stop').addEventListener('click', async () => {
    setLast('info', 'Software stop: sending...');
    const r = await action('software_stop');
    const b = $('banner-stop');
    b.className = 'banner ' + (r.ok ? 'ok' : 'bad');
    const text = r.message || (r.ok ? 'Software stop sent.' : 'Software stop failed.');
    setText($('banner-stop-text'), text);
    b.hidden = false;
    setLast(r.ok ? 'ok' : 'bad', 'Software stop: ' + short(text, 160));
    pollNow();
  });

  // ------------------------------------------------------------------ dialogs
  // SAFETY: dialogs are NON-modal (dialog.show(), never showModal()) with our own backdrop below the top bar (CSS z-index), so the
  // Software stop button stays clickable while any dialog is open.  Esc or a click on the backdrop cancels the open dialog.
  const DIALOGS = ['dlg-confirm', 'dlg-cut', 'dlg-image'];
  function openDlg(id) { $(id).show(); $('backdrop').hidden = false; }
  function cancelDialogs() {
    if ($('dlg-confirm').open && $('dlg-confirm-no').onclick) $('dlg-confirm-no').onclick();
    if ($('dlg-cut').open) { stopHold(); $('dlg-cut').close(); }
    if ($('dlg-image').open) $('dlg-image').close();
  }
  for (const id of DIALOGS) {
    $(id).addEventListener('close', () => { if (!DIALOGS.some((d) => $(d).open)) $('backdrop').hidden = true; });
  }
  $('backdrop').addEventListener('click', cancelDialogs);
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') cancelDialogs(); });
  function confirmDialog(title, text, yesLabel) {
    return new Promise((resolve) => {
      const dlg = $('dlg-confirm');
      setText($('dlg-confirm-title'), title);
      setText($('dlg-confirm-text'), text);
      setText($('dlg-confirm-yes'), yesLabel || 'Yes');
      const clear = () => { $('dlg-confirm-yes').onclick = null; $('dlg-confirm-no').onclick = null; };
      $('dlg-confirm-yes').onclick = () => { dlg.close(); clear(); resolve(true); };
      $('dlg-confirm-no').onclick = () => { dlg.close(); clear(); resolve(false); };
      openDlg('dlg-confirm');
    });
  }

  // -------------------------------------------------------------- state poll
  let pollTimer = null;
  async function poll() {
    const r = await api('GET', '/api/state' + (view ? '?view=' + encodeURIComponent(view) : ''));
    if (r.ok) { S = r; failCount = 0; banners(); render(); }
    else { failCount++; banners(); if (r.status === 0 || r.status >= 500) renderOffline(); }
    pollTimer = setTimeout(poll, document.hidden ? POLL_HIDDEN_MS : POLL_MS);
  }
  function pollNow() { clearTimeout(pollTimer); poll(); }
  function renderOffline() {
    const p = $('state-pill');
    p.className = 'pill offline';
    setText(p, 'UI SERVER NOT ANSWERING');
  }

  // ------------------------------------------------------------------ top bar
  const STATE_CLASS = { IDLE: 'idle', PLANNING: 'planning', PLANNED: 'planned', WAITING_BARRIER: 'waiting', EXECUTING: 'executing', STOPPED: 'stopped' };
  function chip(cls, text, title) { return '<span class="chip ' + cls + '"' + (title ? ' title="' + esc(title) + '"' : '') + '>' + esc(text) + '</span>'; }
  const gatesKnown = () => !!(S && S.coordinator && S.coordinator.online && S.gates && S.gates.fresh);
  // Link to the VLA UI: only a strictly local token URL ever becomes an href (set as a DOM property, never via innerHTML).
  const VLA_URL_RE = /^http:\/\/127\.0\.0\.1:[0-9]{1,5}\/\?token=[A-Za-z0-9_-]{1,200}$/;
  function renderUiSwitch() {
    const sw = $('ui-switch'), a = $('vla-link');
    const u = S && S.vla_ui_url;
    if (typeof u === 'string' && VLA_URL_RE.test(u)) {
      if (a._u !== u) { a.href = u; a._u = u; }
      sw.hidden = false;
    } else {
      sw.hidden = true;
      if (a._u !== null) { a.removeAttribute('href'); a._u = null; }
    }
  }

  function renderTop() {
    renderUiSwitch();
    const c = S.coordinator || {};
    const pill = $('state-pill');
    let text, cls;
    if (!c.online) { text = 'COORDINATOR OFFLINE'; cls = 'offline'; }
    else {
      cls = STATE_CLASS[c.state_name] || 'idle';
      text = c.state_name === 'WAITING_BARRIER' ? 'WAITING (barrier)' : c.state_name;
      if (c.state_name === 'STOPPED') text = 'STOPPED' + (c.stop_reason ? ': ' + c.stop_reason : '');
      if (c.phase && (c.state_name === 'EXECUTING' || c.state_name === 'WAITING_BARRIER')) text += ' - phase ' + c.phase;
    }
    pill.className = 'pill ' + cls;
    setText(pill, text);

    const h = S.health, g = S.gates, sn = S.snapshot || {};
    const hOk = !!(h && h.fresh);
    const chips = [];
    // A value that is stale (or whose source is offline) is shown as "?" in grey, never as good news.
    const act = (kind, arm, label) => {
      if (!hOk) return chip('unk', label + ' ?', 'no fresh controller_manager answer');
      return h[kind] && h[kind][arm] ? chip('ok', label + ' ✓') : chip('bad', label + ' NOT active');
    };
    chips.push(act('controllers', 'left', 'Ctrl L'), act('controllers', 'right', 'Ctrl R'), act('hardware', 'left', 'HW L'), act('hardware', 'right', 'HW R'));
    if (!gatesKnown()) chips.push(chip('unk', 'Execution ?', 'no fresh read-back from the coordinator'));
    else chips.push(g.all_enabled ? chip('warn', 'Execution ON') : chip('ok', 'Execution off'));
    const ja = c.joint_states_age_s;
    chips.push(c.online && typeof ja === 'number' ? chip(ja < 0.5 ? 'ok' : 'bad', 'joints ' + ja.toFixed(2) + ' s') : chip('unk', 'joints ?'));
    const mc = c.min_cross_distance_m;
    chips.push(c.online && typeof mc === 'number' ? chip(mc < 0.05 ? 'bad' : 'unk', 'cross ' + (mc * 1000).toFixed(0) + ' mm') : chip('unk', 'cross ' + DASH));
    if (!sn.available) chips.push(chip('bad', 'snapshot ' + DASH, sn.error || ''));
    else if (sn.age_s == null) chips.push(chip('bad', 'snapshot unusable'));
    else chips.push(chip(sn.fresh ? (sn.remaining_s < 60 ? 'warn' : 'ok') : 'bad',
      'snapshot ' + sn.age_s.toFixed(0) + '/' + sn.max_age_s.toFixed(0) + ' s' + (sn.fresh ? ' (' + sn.remaining_s.toFixed(0) + ' left)' : ' STALE')));
    setHTML($('chips'), chips.join(''));

    const op = S.operator || {};
    const lbl = $('op-label');
    if (present) { lbl.className = 'who ro'; setText(lbl, 'Presenter view'); }
    else if (op.is_operator) { lbl.className = 'who me'; setText(lbl, 'You are the operator'); }
    else { lbl.className = 'who ro'; setText(lbl, 'Read-only'); }
    $('take-control').hidden = present || !!op.is_operator;
  }

  // -------------------------------------------------------- control card
  function stepDetail(job, s) {
    if (s.name === 'Plan' && s.state === 'ok') {
      const p = S.plan;
      const ms = p && p.ok !== false && typeof p.makespan_s === 'number' ? ' - makespan ' + p.makespan_s.toFixed(0) + ' s' + (p.makespan_kind === 'est.' ? ' est.' : '') : '';
      return 'Plan OK' + ms;
    }
    return short(s.detail, 120);
  }
  // When the job this page started has ended, the last-action line shows its result instead of "... started" (unless another
  // action has replaced the line meanwhile).
  function watchJob() {
    const job = S.job;
    if (!jobWatch || !job || job.id !== jobWatch.id || job.state === 'running') return;
    const w = jobWatch;
    jobWatch = null;
    if (w.seq !== lastSeq) return;
    const failed = job.steps.find((x) => x.state === 'failed');
    const parts = job.steps.filter((x) => x.state === 'ok').map((x) => stepDetail(job, x));
    if (job.state === 'done') setLast('ok', w.label + ': done - ' + (job.steps.some((x) => x.name === 'Plan') ? stepDetail(job, job.steps.find((x) => x.name === 'Plan')) : parts.join('; ')));
    else if (job.state === 'cancelled') setLast('bad', w.label + ': cancelled');
    else setLast('bad', w.label + ': failed' + (failed ? ' at ' + failed.name : '') + ' - ' + short((failed && failed.detail) || job.message, 140));
  }
  function renderSteps() {
    const job = S.job;
    const ul = $('steps');
    if (!job) { setHTML(ul, '<li><span class="mark">.</span><span class="muted">Press Detect &amp; plan.</span></li>'); return; }
    const marks = { ok: '✓', failed: '✗', running: '…', pending: '•', skipped: '-' };
    setHTML(ul, job.steps.map((s) => '<li class="' + esc(s.state) + '"><span class="mark">' + (marks[s.state] || '?') + '</span><strong>' +
      esc(s.name) + '</strong><span class="detail">' + esc(stepDetail(job, s)) + '</span></li>').join(''));
  }

  function plannedFor(phase) {
    const p = S.plan;
    if (!p) return null;
    if (p.schedule_mode === 'sequence' && p.sequence && !p.sequence.fallback_to_phases) return p.makespan_s;
    const ph = (p.phases || []).find((x) => x.name === phase);
    return ph ? ph.duration_s : null;
  }
  function execText() {
    const ex = S.execution || {};
    if (!ex.active) return '';
    const planned = plannedFor(ex.phase);
    if (S.coordinator.state_name === 'WAITING_BARRIER') return 'Waiting at the barrier' + (ex.phase ? ' (phase ' + ex.phase + ')' : '') + (S.coordinator.barrier_message ? ': ' + short(S.coordinator.barrier_message, 90) : '');
    return 'Running' + (ex.phase ? ' phase ' + ex.phase : '') + ': ' + num(ex.phase_elapsed_s, 0) + ' s' + (planned != null ? ' of ' + planned.toFixed(0) + ' s planned' : '');
  }

  function renderControls() {
    const op = !!at(S, 'operator', 'is_operator');
    const c = S.coordinator || {};
    const job = S.job, running = !!(job && job.state === 'running');
    const busyState = !c.online || ['PLANNING', 'WAITING_BARRIER', 'EXECUTING'].includes(c.state_name);
    const planOk = op && !running && !busyState;
    $('btn-dp').disabled = !planOk || pending.has('dp');
    $('btn-plan').disabled = !planOk;
    $('btn-detect').disabled = !op || running;
    $('btn-rearm').disabled = !op || running;
    const detecting = running && job.steps.some((s) => s.name === 'Detect' && s.state === 'running');
    $('btn-cancel-job').hidden = !detecting;
    $('btn-cancel-job').disabled = !op;

    const known = gatesKnown();
    const on = known && !!S.gates.all_enabled;
    const rb = $('gates-readback');
    rb.className = 'readback ' + (!known ? 'unk' : (on ? 'on' : 'off'));
    setText(rb, !known ? 'unknown' : (on ? 'ENABLED' : 'off'));
    const sw = $('btn-enable');
    sw.setAttribute('aria-checked', on ? 'true' : 'false');
    setText(sw, !known ? 'Close execution gates (state unknown)' : (on ? 'Execution enabled - click to disable' : 'Enable execution'));
    sw.disabled = !op || (known && !on && !!c.stop_latched) || pending.has('enable');

    renderPermission(op, c);
    const cut = S.cut || { can_cut: false, blockers: [] };
    $('cut-btn').disabled = !cut.can_cut;
    const bl = cut.blockers || [];
    setText($('why'), cut.can_cut || !bl.length ? '' : 'Cut blocked: ' + short(bl[0], 110) + (bl.length > 1 ? ' (+' + (bl.length - 1) + ' more, see Plan tab)' : ''));
    const et = execText();
    $('exec-line').hidden = !et;
    setText($('exec-line'), et);
  }

  // cut permission of the detection (prominent), placement pre-check (information only) and the blocked-detection switch
  function renderPermission(op, c) {
    const sn = S.snapshot || {}, cp = sn.cut_permission, ab = S.allow_blocked || {};
    const pl = $('perm-line');
    pl.hidden = !sn.available;
    if (sn.available) {
      if (!cp) { pl.className = 'permline unk'; setText(pl, 'Detection: cut permission not reported'); }
      else if (cp.status === 'allowed') { pl.className = 'permline ok'; setText(pl, 'Detection: cut permission ALLOWED'); }
      else {
        const codes = (cp.reasons || []).map((r) => r.code).join(', ');
        pl.className = 'permline bad';
        setText(pl, 'Detection: cut permission ' + String(cp.status || '?').toUpperCase() + (codes ? ' - ' + codes : '') +
          (ab.value === true ? ' (cut allowed by the switch below)' : ' - Cut is refused'));
      }
    }
    const notes = $('place-notes'), p = sn.placement, ws = (p && p.warnings) || [];
    notes.hidden = !ws.length;
    setHTML(notes, ws.map((w) => '<div class="pnote ' + esc(w.level) + '"><span class="tag">' + (w.level === 'warn' ? 'placement warning' : 'placement note') + '</span><strong>' + esc(w.title) +
      '.</strong><span class="hint">' + esc(w.hint) + '</span></div>').join('') +
      (ws.length ? '<div class="muted" style="font-size:.75rem">Information only: nothing is blocked. Details: Detection tab.</div>' : ''));
    const show = !!(ab.detection_blocked || ab.value === true);
    $('allow-row').hidden = !show;
    const on = ab.value === true;
    const rb = $('allow-readback');
    rb.className = 'readback ' + (ab.value == null ? 'unk' : (on ? 'on' : 'off'));
    setText(rb, ab.value == null ? 'unknown' : (on ? 'ALLOWED' : 'off'));
    const sw = $('btn-allow');
    sw.setAttribute('aria-checked', on ? 'true' : 'false');
    setText(sw, on ? 'Blocked detection ALLOWED - click to switch off' : 'Allow blocked detection');
    sw.disabled = !op || (!on && !!c.stop_latched) || pending.has('allow');
  }

  // ------------------------------------------------- per-arm side-cut offsets (executor planning parameters)
  const OFF_KEYS = ['toward', 'up', 'end_out', 'top_across', 'back_up', 'down_deg', 'edge_lift'], OFF_ARMS = ['left', 'right'];
  const offDirty = { left: false, right: false }, offShown = { left: null, right: null };
  let offErr = '';      // the executor's / server's refusal of the last write (e.g. the combined-depth cap), shown in full in the card
  const offIn = (arm, key) => $('off-' + arm + '-' + key);
  const offFmt = (v) => (typeof v === 'number' && isFinite(v)) ? String(Math.round(v * 100) / 100) : '';
  // a held/saved value counts as non-default when a number is not 0 or the lid-lift switch is on
  const offNonZero = (h) => !!h && OFF_KEYS.some((k) => k === 'edge_lift' ? h[k] === true : (h[k] != null && h[k] !== 0));
  function offText(h) { return h ? 'toward ' + offFmt(h.toward) + ' mm, up ' + offFmt(h.up) + ' mm, end out ' + offFmt(h.end_out) + ' mm, top across ' + (h.top_across == null ? 'n/a (executor lacks it)' : offFmt(h.top_across) + ' mm') + ', back up ' + (h.back_up == null ? 'n/a (executor lacks it)' : offFmt(h.back_up) + ' mm') + ', blade down-angle ' + (h.down_deg == null ? 'n/a (executor lacks it)' : offFmt(h.down_deg) + ' deg') + ', add measured lid lift to up ' + (h.edge_lift == null ? 'n/a (executor lacks it)' : (h.edge_lift ? 'ON' : 'off')) : 'unknown (executor not answering)'; }
  // achieved blade down-angle of the newest plan (the executor's "angled blade:" log line) and the warning when it should be there but is not
  function renderAngled(arm, ang, h) {
    const el = $('off-' + arm + '-angled');
    const ln = ang.line, p = ln && ln.parsed;
    let txt = '';
    if (ln) {
      txt = p ? 'Blade down-angle of the ' + (ln.current ? 'last plan' : 'EARLIER plan (not this one)') + ': requested ' + offFmt(p.requested) + ' deg, achieved min ' + offFmt(p.min) + ' / median ' + offFmt(p.median) + ' / max ' + offFmt(p.max) + ' deg over ' + p.stations + ' stations'
              : 'Executor says: ' + short(ln.text, 160);
      txt += ' (' + Math.round(ln.age_s) + ' s ago)';
    } else if (h && h.down_deg) {
      txt = 'No achieved blade angle reported yet (Plan first).';
    }
    if (ang.warning) txt = (txt ? txt + ' ' : '') + 'WARNING: ' + ang.warning;
    el.className = 'off-angled ' + (ang.warning ? 'warn' : 'muted');
    setText(el, txt);
  }
  // the executor's "side edge lift:" line of the newest plan (snapshot lift, operator up, effective up) and the warning when it should be there but is not
  function renderEdgeLift(arm, el8, h) {
    const el = $('off-' + arm + '-edgelift');
    const ln = el8.line;
    let txt = '';
    if (ln) {
      txt = 'Lid lift of the ' + (ln.current ? 'last plan' : 'EARLIER plan (not this one)') + ': ' + short(String(ln.text).replace(/^side edge lift:\s*/, ''), 200) + ' (' + Math.round(ln.age_s) + ' s ago)';
    } else if (h && h.edge_lift === true) {
      txt = 'No lid-lift result reported yet (Plan first).';
    }
    if (el8.warning) txt = (txt ? txt + ' ' : '') + 'WARNING: ' + el8.warning;
    el.className = 'off-angled ' + (el8.warning ? 'warn' : 'muted');
    setText(el, txt);
  }
  function renderOffsets() {
    const o = S.offsets;
    if (!o) return;
    const op = !!at(S, 'operator', 'is_operator');
    const active = [];
    for (const arm of OFF_ARMS) {
      const a = (o.arms || {})[arm] || {}, h = a.held_mm || null;
      const sig = h ? JSON.stringify(h) : '';
      if (!offDirty[arm] && offShown[arm] !== sig) {           // never overwrite what the operator is typing
        for (const k of OFF_KEYS) { if (k === 'edge_lift') offIn(arm, k).checked = !!h && h[k] === true; else offIn(arm, k).value = h ? offFmt(h[k]) : ''; }
        offIn(arm, 'edge_lift').disabled = !!h && h.edge_lift == null;      // old executor: unavailable
        offIn(arm, 'top_across').disabled = !!h && h.top_across == null;
        offIn(arm, 'back_up').disabled = !!h && h.back_up == null;
        offIn(arm, 'down_deg').disabled = !!h && h.down_deg == null;      // old executor: unavailable, the other three still work
        offShown[arm] = sig;
      }
      if (offNonZero(h)) active.push(arm);
      const rb = $('off-' + arm + '-readback');
      rb.className = 'readback ' + (!h ? 'unk' : (offNonZero(h) ? 'on' : 'off'));
      setText(rb, offText(h));
      let note = '';
      if (a.saved_mm) {
        const when = a.saved_at ? new Date(a.saved_at * 1000).toLocaleString() : 'time unknown';
        note = 'Saved (' + when + '): ' + offText(a.saved_mm) + (a.differs_from_saved ? ' - differs from what the executor holds now; not applied automatically.' : ' (same as the executor)');
      }
      setText($('off-' + arm + '-note'), note);
      renderAngled(arm, a.angled || {}, h);
      renderEdgeLift(arm, a.edge_lift || {}, h);
      $('off-' + arm + '-restore').hidden = !(a.saved_mm && a.differs_from_saved);
      const dis = !op || !o.can_apply || pending.has('off-' + arm);
      $('off-' + arm + '-restore').disabled = dis;
      $('off-' + arm + '-apply').disabled = dis;
      $('off-' + arm + '-reset').disabled = dis;
    }
    const sl = o.snapshot_lift_mm;
    setText($('off-snapshot-lift'), 'Lid lift in the snapshot: ' + (!sl ? 'not in this snapshot' : OFF_ARMS.map((a) => a + ' ' + (typeof sl[a] === 'number' ? (sl[a] >= 0 ? '+' : '') + offFmt(sl[a]) + ' mm' : 'n/a')).join(', ')));
    const n = $('off-notice');
    const lines = [];
    if (o.plan_invalid) lines.push('Offsets changed: the retained plan is invalid. Press Plan again before Cut.');
    if (offErr) lines.push('NOT applied: ' + offErr);
    if (o.file_problem) lines.push('Saved offsets: ' + o.file_problem);
    if (!o.can_apply && (o.blockers || []).length) lines.push('Locked: ' + short(o.blockers[0], 120));
    n.hidden = !lines.length;
    setText(n, lines.join(' '));
    setText($('off-summary'), active.length ? '(' + active.join(' + ') + ' non-zero)' : '(all 0)');
  }
  function offRead(arm) {
    const out = { arm };
    const names = { toward: 'toward_mm', up: 'up_mm', end_out: 'end_out_mm', top_across: 'top_across_mm', back_up: 'back_up_mm', down_deg: 'down_deg', edge_lift: 'edge_lift' };
    const ranges = (S && S.offsets && S.offsets.ranges_mm) || {};
    for (const k of OFF_KEYS) {
      if (k === 'edge_lift') { out.edge_lift = !offIn(arm, k).disabled && !!offIn(arm, k).checked; continue; }
      if (offIn(arm, k).disabled) { out[names[k]] = 0; continue; }          // unavailable on this executor
      const raw = String(offIn(arm, k).value == null ? '' : offIn(arm, k).value).trim();
      const v = raw === '' ? NaN : Number(raw);
      const u = k === 'down_deg' ? 'deg' : 'mm';
      if (!isFinite(v)) { return { error: k.replace('_', ' ') + ' must be a number (' + u + ')' }; }
      const rg = ranges[k];
      if (rg && (v < rg[0] || v > rg[1])) { return { error: k.replace('_', ' ') + ' ' + v + ' ' + u + ' is outside [' + rg[0] + ', ' + rg[1] + '] ' + u }; }
      out[names[k]] = v;
    }
    return out;
  }
  for (const arm of OFF_ARMS) {
    for (const k of OFF_KEYS) offIn(arm, k).addEventListener(k === 'edge_lift' ? 'change' : 'input', () => { offDirty[arm] = true; });
    $('off-' + arm + '-apply').addEventListener('click', async () => {
      const args = offRead(arm);
      if (args.error) { setLast('bad', 'Side-cut offsets (' + arm + '): ' + args.error); return; }
      const r = await runAction('off-' + arm, 'set_side_cut_offsets', args);
      offErr = r.ok ? '' : String(r.message || 'failed');
      if (r.ok) { offDirty[arm] = false; offShown[arm] = null; }
      if (S) renderOffsets();
    });
    $('off-' + arm + '-reset').addEventListener('click', async () => {
      const r = await runAction('off-' + arm, 'reset_side_cut_offsets', { arm });
      offErr = r.ok ? '' : String(r.message || 'failed');
      if (r.ok) { offDirty[arm] = false; offShown[arm] = null; }
      if (S) renderOffsets();
    });
    $('off-' + arm + '-restore').addEventListener('click', async () => {
      const r = await runAction('off-' + arm, 'restore_side_cut_offsets', { arm });
      offErr = r.ok ? '' : String(r.message || 'failed');
      if (r.ok) { offDirty[arm] = false; offShown[arm] = null; }
      if (S) renderOffsets();
    });
  }

  // ---------------------------------------------------------------- result
  function kpi(label, value, sub, cls) {
    return '<div class="kpi ' + (cls || '') + '"><div class="k">' + esc(label) + '</div><div class="v">' + esc(value) + '</div><div class="s">' + esc(sub || '') + '</div></div>';
  }
  function planState() {
    const p = S.plan, c = S.coordinator || {};
    if (!p || p.parsed === false) return { kind: 'none' };
    if (p.ok === false) return { kind: 'failed' };
    if (!c.online) return { kind: 'unknown' };
    if (!c.plan_retained && c.state_name !== 'PLANNING') return { kind: 'gone' };
    return { kind: 'ok' };
  }
  function noticeHTML(ps) {
    const p = S.plan;
    if (ps.kind === 'gone') return '<div class="notice">Plan not retained any more (rearm / new plan needed).</div>';
    if (ps.kind === 'failed') return '<div class="notice bad">The last plan attempt failed: ' + esc(short(p.message, 160)) + '</div>';
    if (ps.kind === 'unknown') return '<div class="notice">Coordinator offline: the plan state is unknown.</div>';
    return '';
  }
  function kpiTiles() {
    const sn = S.snapshot || {}, plan = S.plan, ps = planState();
    const planOk = ps.kind === 'ok';
    const cov = plan && plan.top_coverage;
    const plancls = planOk ? '' : 'dim';
    const t = [];
    t.push('<div class="' + plancls + '">' + kpi('Makespan', plan && plan.makespan_s != null ? num(plan.makespan_s, 0, ' s') : DASH, plan && plan.makespan_s != null ? (plan.makespan_kind === 'est.' ? 'estimate' : plan.makespan_kind) : '') + '</div>');
    t.push('<div class="' + plancls + '">' + kpi('Top cut L / R', cov ? pct(cov.left_fraction) + ' / ' + pct(cov.right_fraction) + ' %' : DASH, cov ? 'overlap ' + num(cov.overlap_mm, 0, ' mm') : '', plan && plan.top_coverage_ok === false ? 'bad' : '') + '</div>');
    t.push('<div class="' + plancls + '">' + kpi('Min cross', plan && plan.min_cross_m != null ? num(plan.min_cross_m * 1000, 0, ' mm') : DASH, 'planned') + '</div>');
    const rem = sn.remaining_s;
    t.push(kpi('Snapshot age', sn.age_s != null ? num(sn.age_s, 0, ' s') : DASH, sn.fresh ? num(rem, 0, ' s left') : (sn.available ? 'STALE' : 'none'), sn.fresh ? (rem < 60 ? 'warn' : 'ok') : 'bad'));
    const cp = sn.cut_permission;
    t.push(kpi('Cut permission', cp ? any(cp.status) : DASH, cp && cp.reasons && cp.reasons.length ? cp.reasons.map((r) => r.code).join(', ') : (cp && cp.override ? 'override ' + cp.override : ''),
      cp && cp.status === 'blocked' ? 'bad' : (cp && cp.status === 'allowed' ? 'ok' : '')));
    const pl = sn.placement, nw = pl && pl.warnings ? pl.warnings.length : 0;
    const hardWarn = pl && (pl.warnings || []).some((w) => w.level === 'warn');
    t.push(kpi('Placement (info)', pl ? (nw ? nw + (hardWarn ? ' warning' : ' note') + (nw > 1 ? 's' : '') : 'in tested area') : DASH,
      pl ? 'yaw ' + num(pl.yaw_deg, 1, '°') + ', x ' + num(pl.centre_x_m, 3) + ' y ' + num(pl.centre_y_m, 3) : '', hardWarn ? 'warn' : ''));
    return '<div class="kpis">' + t.join('') + '</div>';
  }
  function execReportsHTML() {
    const ex = (S.exec_reports || []).map((e) => {
      if (e.parsed === false) return '';
      return '<p>Phase ' + esc(any(e.phase)) + ': ' + (e.completed ? '<strong class="msg-ok">completed</strong>' : '<strong class="msg-bad">NOT completed</strong>') +
        ' (' + esc(any(e.mode)) + '), wall ' + num(e.wall_s, 1, ' s') + ', min cross ' + num(e.min_cross_distance_during_execution_m != null ? e.min_cross_distance_during_execution_m * 1000 : null, 0, ' mm') +
        ', tracking error ' + num(e.max_tracking_error_rad, 3, ' rad') + (e.stop_reason ? ', stop: ' + esc(e.stop_reason) : '') + '</p>';
    }).join('');
    return ex ? '<h3>Last execution</h3>' + ex : '';
  }
  function summaryHTML() {
    const ps = planState();
    let h = noticeHTML(ps) + kpiTiles();
    if (S.svg) h += '<div class="topdown">' + S.svg + '</div>';
    return h + execReportsHTML();
  }
  function permissionText(cp) {
    if (!cp) return DASH;
    const codes = (cp.reasons || []).map((r) => r.code + (r.detail ? ' (' + r.detail + ')' : ''));
    let t = String(cp.status || DASH);
    if (codes.length) t += ': ' + codes.join('; ');
    if (cp.override) t += '  [override: ' + cp.override + ']';
    return t;
  }
  function detectionHTML() {
    const sn = S.snapshot || {};
    let h = detUrl ? '<img class="thumb" src="' + detUrl + '" alt="detection overlay (click to enlarge)" title="click to enlarge">' : '<p class="muted">No detection overlay for the current snapshot.</p>';
    if (!sn.available) return h + '<p class="msg-bad">' + esc(sn.error || 'no snapshot') + '</p>';
    h += '<dl class="facts"><dt>Snapshot</dt><dd>' + esc(any(sn.snapshot_id)) + '</dd><dt>Detector</dt><dd>' + esc(any(sn.detector_method)) +
      '</dd><dt>Cut permission</dt><dd>' + esc(permissionText(sn.cut_permission)) + '</dd><dt>Age</dt><dd>' + num(sn.age_s, 0, ' s') + ' of ' + num(sn.max_age_s, 0, ' s') +
      (sn.fresh ? '' : ' (stale)') + '</dd><dt>Plane rms</dt><dd>' + num(sn.plane_rms_m != null ? sn.plane_rms_m * 1000 : null, 1, ' mm') + '</dd>';
    const p = sn.placement;
    if (p) {
      const r = p.region || {};
      h += '<dt>Placement</dt><dd>seam yaw ' + num(p.yaw_deg, 1, ' deg') + ', centre x ' + num(p.centre_x_m, 3) + ' y ' + num(p.centre_y_m, 3) + ' m - information only, nothing is blocked</dd>' +
        '<dt>Tested region</dt><dd>' + (r.inside ? 'inside' : '<strong>outside</strong>') + ' the box where today\'s detections planned (x ' + (r.x_m || []).map((v) => num(v, 3)).join(' .. ') +
        ', y ' + (r.y_m || []).map((v) => num(v, 3)).join(' .. ') + ' m, yaw ' + (r.yaw_deg || []).map((v) => num(v, 1)).join(' .. ') + ' deg)</dd>';
      const tr = p.two_arm_reach;
      if (tr) h += '<dt>Two-arm reach</dt><dd>model margin ' + num(tr.margin_mm, 0, ' mm') + ' (' + esc(String(tr.binding || '').replace('_', ' ')) + '): ' +
        (tr.status === 'fail' ? '<strong>probably cannot be cut by both arms</strong>' : (tr.status === 'marginal' ? '<strong>marginal</strong>' : 'ok')) + ' - estimate, the planner decides</dd>';
      const lr = p.left_reach;
      if (lr) h += '<dt>Left face reach</dt><dd>wrist centre ' + num(lr.wrist_radius_mm, 0, ' mm') + ' from the shoulder at the back of the tape band (flag above ' + num(lr.flag_radius_mm, 0, ' mm') +
        ', arm limit ' + num(lr.envelope_mm, 0, ' mm') + '): ' + (lr.flag ? '<strong>probably out of reach</strong>' : 'ok') + '</dd>';
      const rt = p.right_table;
      if (rt) h += '<dt>Right holder / table</dt><dd>' + (rt.flag ? '<strong>may be refused</strong>' : 'no known problem') + ' (refused for x &le; ' + num(rt.x_max_m, 4) + ' and yaw &le; ' + num(rt.yaw_max_deg, 1) + ')</dd>';
    }
    h += '</dl>';
    for (const w of (p && p.warnings) || []) {
      h += '<div class="pnote ' + esc(w.level) + '"><span class="tag">' + (w.level === 'warn' ? 'placement warning' : 'placement note') + '</span><strong>' + esc(w.title) + '.</strong> ' + esc(w.text) +
        '<span class="hint">' + esc(w.hint) + '</span></div>';
    }
    return h;
  }
  function phasesHTML() {
    const plan = S.plan;
    if (!plan || plan.parsed === false) return '<p class="muted">No plan report yet.</p>';
    let h = noticeHTML(planState());
    const seq = plan.sequence;
    if (plan.schedule_mode === 'sequence' && seq && !seq.fallback_to_phases) {
      h += '<p>Sequence schedule: ' + (seq.delayed_arm ? esc(seq.delayed_arm) + ' arm waits ' + num(seq.delay_s, 1, ' s') : 'no delay') +
        '; left ' + num(seq.duration_left_s, 1, ' s') + ', right ' + num(seq.duration_right_s, 1, ' s') + ' before the delay; makespan ' + num(plan.makespan_s, 1, ' s') + '.</p>';
    }
    if (plan.phases && plan.phases.length) {
      h += '<table class="phases"><tr><th>Phase</th><th>Mode</th><th>Left</th><th>Right</th><th>Duration</th><th>Min cross</th></tr>' +
        plan.phases.map((p) => '<tr><td>' + esc(p.name) + (p.ok === false ? ' (failed)' : '') + '</td><td>' + esc(any(p.mode)) + (p.serial_first ? ' (' + esc(p.serial_first) + ' first)' : '') +
          '</td><td>' + num(p.duration_left_s, 1, ' s') + '</td><td>' + num(p.duration_right_s, 1, ' s') + '</td><td>' + num(p.duration_s, 1, ' s') +
          (p.duration_how && p.duration_how !== 'parallel' && p.duration_how !== 'serial' ? ' (assumed: sum)' : '') + '</td><td>' + num(p.min_cross_effective_m != null ? p.min_cross_effective_m * 1000 : null, 0, ' mm') + '</td></tr>').join('') + '</table>' +
        '<p class="muted">Parallel phases take the longer arm, serial phases the sum of both arms. Makespan ' + num(plan.makespan_s, 1, ' s') + (plan.makespan_kind === 'est.' ? ' (est.)' : '') + '.</p>';
    } else if (!(plan.schedule_mode === 'sequence')) h += '<p class="muted">No phase data in this report.</p>';
    return h;
  }
  function planHTML() {
    const plan = S.plan, ps = planState();
    let h = noticeHTML(ps);
    if (!plan || plan.parsed === false) h += '<p class="muted">' + esc(plan ? plan.message : 'No plan report yet.') + '</p>';
    else {
      h += '<p class="' + (plan.ok ? 'msg-ok' : 'msg-bad') + '">' + (plan.ok ? 'Plan OK' : 'Plan refused / failed') + '</p><p>' + esc(any(plan.message)) + '</p>' +
        '<dl class="facts"><dt>Schedule</dt><dd>' + esc(any(plan.schedule_mode)) + '</dd><dt>Phase order</dt><dd>' + esc(any(plan.phase_order)) +
        '</dd><dt>Top split</dt><dd>' + esc(any(plan.top_split_mode)) + '</dd><dt>Top, left arm</dt><dd>' + esc(mm(plan.top_coverage && plan.top_coverage.left_mm)) +
        '</dd><dt>Top, right arm</dt><dd>' + esc(mm(plan.top_coverage && plan.top_coverage.right_mm)) + '</dd></dl>';
    }
    const cut = S.cut || {};
    if (!cut.can_cut && (cut.blockers || []).length) h += '<h3>Why Cut is blocked</h3><ul class="blockers">' + cut.blockers.map((b) => '<li>' + esc(b) + '</li>').join('') + '</ul>';
    return h + execReportsHTML();
  }
  function logHTML() {
    const job = S.job;
    if (!job) return '<p class="muted">No job yet.</p>';
    return '<p class="' + (job.state === 'done' ? 'msg-ok' : (job.state === 'running' ? 'msg-info' : 'msg-bad')) + '">' + esc(job.kind) + ' ' + esc(job.state) +
      (job.message ? ': ' + esc(short(job.message, 160)) : '') + '</p><pre class="log">' + esc((job.log || []).join('\n')) + '</pre>';
  }
  function progressHTML() {
    const ex = S.execution || {}, c = S.coordinator || {};
    if (ex.active) {
      const planned = plannedFor(ex.phase), total = at(S, 'plan', 'makespan_s');
      const frac = planned ? Math.min(1, ex.phase_elapsed_s / planned) : 0;
      const waiting = c.state_name === 'WAITING_BARRIER';
      return '<div class="progress"><div class="ptitle">' + (waiting ? 'Waiting at the barrier' : 'Executing') + (ex.phase ? ' - phase ' + esc(ex.phase) : '') + '</div>' +
        '<div>' + (waiting ? esc(short(c.barrier_message, 120)) : 'Phase: ' + num(ex.phase_elapsed_s, 0, ' s') + (planned != null ? ' of ' + planned.toFixed(0) + ' s planned' : '') +
          ' &nbsp; Run: ' + num(ex.run_elapsed_s, 0, ' s') + (total != null ? ' of ' + total.toFixed(0) + ' s est.' : '')) + '</div>' +
        '<div class="pbar"><div style="width:' + (frac * 100).toFixed(0) + '%"></div></div></div>';
    }
    const last = (S.exec_reports || []).filter((e) => e.parsed !== false).slice(-1)[0];
    return '<div class="progress"><div class="ptitle">' + (c.state_name === 'STOPPED' ? 'Stopped' : (last ? 'Last run: phase ' + esc(any(last.phase)) + (last.completed ? ' completed' : ' NOT completed') : 'No run in progress')) +
      '</div>' + (last ? '<div>wall ' + num(last.wall_s, 0, ' s') + ', min cross ' + num(last.min_cross_distance_during_execution_m != null ? last.min_cross_distance_during_execution_m * 1000 : null, 0, ' mm') + '</div>' : '') + '</div>';
  }
  function presenterHTML() {
    return '<div class="pgrid">' + progressHTML() + '<div>' + noticeHTML(planState()) + '</div>' + kpiTiles() +
      '<div class="pview"><div class="topdown">' + (S.svg || '<span class="muted">no carton data</span>') + '</div><div>' +
      (detUrl ? '<img class="thumb" src="' + detUrl + '" alt="detection overlay">' : '<span class="muted">no detection overlay</span>') + '</div></div></div>';
  }
  function renderTabs() {
    for (const b of document.querySelectorAll('.tab')) b.classList.toggle('active', b.dataset.tab === tab);
  }
  function renderResult() {
    const body = $('result-body');
    if (tab === 'inspection' && !present) return;                  // the Inspection tab has its own container (renderInspection)
    let html;
    if (present) html = presenterHTML();
    else if (tab === 'detection') html = detectionHTML();
    else if (tab === 'phases') html = phasesHTML();
    else if (tab === 'plan') html = planHTML();
    else if (tab === 'log') html = logHTML();
    else html = summaryHTML();
    setHTML(body, html);
    if (tab === 'log' && !present && body._atBottom !== false) body.scrollTop = body.scrollHeight;
  }

  // detection overlay (large JPEG, fetched when needed and when the snapshot changed)
  let detUrl = null, detKey = null, detBusy = false;
  async function refreshOverlay() {
    const d = S.detection || {};
    if (!d.available) { detUrl = null; detKey = null; return; }
    if (!(present || tab === 'detection') || detKey === d.mtime || detBusy) return;
    detBusy = true;
    try {
      const r = await fetch('/api/detection.jpg?size=large', { headers: { 'X-Token': token }, cache: 'no-store' });
      if (r.ok) { detUrl = URL.createObjectURL(await r.blob()); detKey = d.mtime; renderResult(); }
    } catch (e) { /* retried at the next poll */ }
    detBusy = false;
  }

  // a stop the SERVER issued on its own (plan changed under the Cut confirmation) must reach the operator
  let lastAlert = 0;
  function checkAlert() {
    const a = S.alert;
    if (!a || a.id <= lastAlert) return;
    lastAlert = a.id;
    if (S.server_time - a.at < 120) { showError(a.message); setLast('bad', short(a.message, 200)); }
  }

  function renderKnife() {
    const k = S.knife;
    $('knife-line').hidden = $('btn-knives-off').hidden = !k;
    if (!k) return;
    const t = (v) => (v === 'on' ? 'on' : (v === 'off' ? 'off' : 'UNKNOWN'));
    setText($('knife-line'), 'Knife: left ' + t(k.left) + ', right ' + t(k.right) + (k.auto ? '' : ' (auto trigger disabled)'));
    $('knife-line').className = (k.left === 'unknown' || k.right === 'unknown') ? 'bad' : 'muted';
    $('btn-knives-off').disabled = !S.operator || !S.operator.is_operator;
  }
  $('btn-knives-off').addEventListener('click', () => runAction('knives', 'knives_checked_off', {}));

  function render() {
    checkAlert();
    renderKnife();
    renderTop();
    renderSteps();
    watchJob();
    renderControls();
    renderTabs();
    refreshOverlay().then(() => {});
    renderResult();
    renderCamList();
    renderInspection();
    renderOffsets();
  }
  for (const b of document.querySelectorAll('.tab')) {
    b.addEventListener('click', () => { tab = b.dataset.tab; if (S) render(); });
  }

  // --------------------------------------------------------------- buttons
  async function runAction(key, name, args) {
    pending.add(key);
    if (S) renderControls();
    setLast('info', (LABELS[name] || name) + '...');
    const r = await action(name, args);
    pending.delete(key);
    setLast(r.ok ? 'ok' : 'bad', (LABELS[name] || name) + ': ' + short(r.message || (r.ok ? 'ok' : 'failed'), 200));
    if (r.ok && r.job) jobWatch = { id: r.job, label: LABELS[name] || name, seq: lastSeq };      // replace the "started" line when the job ends
    if (!r.ok && r.status !== 409) showError((LABELS[name] || name) + ': ' + (r.message || 'failed'));
    pollNow();
    return r;
  }
  $('btn-dp').addEventListener('click', () => runAction('dp', 'detect_and_plan', {}));
  $('btn-detect').addEventListener('click', () => runAction('detect', 'detect', {}));
  $('btn-plan').addEventListener('click', () => runAction('plan', 'plan', {}));
  $('btn-cancel-job').addEventListener('click', () => runAction('cancel', 'cancel_job', {}));
  $('btn-more').addEventListener('click', () => {
    const row = $('adv-row');
    row.hidden = !row.hidden;
    $('btn-more').setAttribute('aria-expanded', row.hidden ? 'false' : 'true');
  });
  $('btn-rearm').addEventListener('click', async () => {
    if (await confirmDialog('Rearm?', 'Rearm clears the stop and the retained plan. The arms must be at rest. You will have to plan again.', 'Rearm')) {
      runAction('rearm', 'rearm', {});
    }
  });
  $('btn-enable').addEventListener('click', async () => {
    const on = gatesKnown() && !!S.gates.all_enabled;
    if (on || !gatesKnown()) { runAction('enable', 'set_execution_enabled', { enabled: false }); return; }
    if (await confirmDialog('Arm the cell for motion?', 'This lets the coordinator execute the retained plan when you press Cut. It switches off again after the run, on Software stop, or when this UI closes.', 'Enable')) {
      runAction('enable', 'set_execution_enabled', { enabled: true });
    }
  });
  // Blocked-detection switch: sets the coordinator parameter allow_blocked_detection.  Off again by itself after the run, on Software
  // stop, at the next Detect and when the UI closes (the server does that); the page only shows the READ-BACK.
  $('btn-allow').addEventListener('click', async () => {
    const ab = (S && S.allow_blocked) || {};
    if (ab.value === true) { runAction('allow', 'set_allow_blocked_detection', { enabled: false }); return; }
    const codes = (ab.reason_codes || []).join(', ');
    if (await confirmDialog('Cut a BLOCKED detection?', 'The detector marked this carton cut_permission BLOCKED' + (codes ? ' (' + codes + ')' : '') +
      '. The coordinator refuses to execute its plan unless you allow it here. This switches off again after the run, on Software stop, at the next Detect, or when this UI closes.', 'Allow')) {
      runAction('allow', 'set_allow_blocked_detection', { enabled: true });
    }
  });
  $('take-control').addEventListener('click', async () => {
    setLast('info', 'Take control...');
    let r = await action('take_control', {});
    if (!r.ok && r.needs_force) {
      if (await confirmDialog('Take over?', 'Another screen is the operator. Take over from the other screen?', 'Take over')) {
        r = await action('take_control', { force: true });
      } else { setLast('info', 'Take control: cancelled'); pollNow(); return; }
    }
    setLast(r.ok ? 'ok' : 'bad', 'Take control: ' + short(r.message || (r.ok ? 'ok' : 'failed'), 160));
    pollNow();
  });

  // ------------------------------------------------------ cut + hold to confirm
  let cutSeq = null, holdStart = null, holdRaf = null;
  $('cut-btn').addEventListener('click', () => {
    if (!S || !S.cut || !S.cut.can_cut) return;
    cutSeq = at(S, 'coordinator', 'plan_seq');
    const plan = S.plan || {}, sn = S.snapshot || {}, cov = plan.top_coverage || {};
    const rows = [['Plan', '#' + cutSeq], ['Makespan', num(plan.makespan_s, 1, ' s') + (plan.makespan_kind === 'est.' ? ' (est.)' : '')],
      ['Top, left arm', mm(cov.left_mm)], ['Top, right arm', mm(cov.right_mm)],
      ['Min cross', num(plan.min_cross_m != null ? plan.min_cross_m * 1000 : null, 0, ' mm')], ['Snapshot age', num(sn.age_s, 0, ' s') + ' of ' + num(sn.max_age_s, 0, ' s')]];
    setHTML($('dlg-cut-summary'), rows.map(([k, v]) => '<dt>' + esc(k) + '</dt><dd>' + esc(v) + '</dd>').join(''));
    $('hold-bar').style.width = '0';
    openDlg('dlg-cut');
  });
  $('dlg-cut-no').addEventListener('click', () => { stopHold(); $('dlg-cut').close(); });
  $('dlg-cut').addEventListener('close', stopHold);
  function stopHold() {
    holdStart = null;
    if (holdRaf) cancelAnimationFrame(holdRaf);
    holdRaf = null;
    $('hold-bar').style.width = '0';
  }
  function holdStep() {
    if (holdStart == null) return;
    // the plan must not change underneath the dialog
    if (!S || !S.cut || !S.cut.can_cut || at(S, 'coordinator', 'plan_seq') !== cutSeq) {
      stopHold(); $('dlg-cut').close(); showError('The plan or the cell state changed: look at the result and press Cut again.'); return;
    }
    const p = Math.min(1, (performance.now() - holdStart) / HOLD_MS);
    $('hold-bar').style.width = (p * 100).toFixed(0) + '%';
    if (p >= 1) { const seq = cutSeq; stopHold(); $('dlg-cut').close(); runAction('execute', 'execute', { plan_seq: seq }); return; }
    holdRaf = requestAnimationFrame(holdStep);
  }
  function startHold() { if (holdStart == null) { holdStart = performance.now(); holdRaf = requestAnimationFrame(holdStep); } }
  const hb = $('dlg-cut-hold');
  hb.addEventListener('pointerdown', (e) => { e.preventDefault(); startHold(); });
  for (const ev of ['pointerup', 'pointercancel', 'pointerleave', 'blur']) hb.addEventListener(ev, stopHold);
  hb.addEventListener('keydown', (e) => { if ((e.key === ' ' || e.key === 'Enter') && !e.repeat) { e.preventDefault(); startHold(); } });
  hb.addEventListener('keyup', (e) => { if (e.key === ' ' || e.key === 'Enter') stopHold(); });

  // ------------------------------------------------------------------ cameras
  let bigCam = 'scene', showDet = false, camKey = '';
  const tiles = new Map();         // id -> {name, size, img, nosig, last, inflight, fails}
  function tileHTML(name) {
    return '<div class="tile small" data-cam="' + esc(name) + '"><img alt="' + esc(name) + '"><span class="cap">' + esc(name.replace(/_/g, ' ')) + '</span><span class="nosig">no signal</span></div>';
  }
  // cameras switched on/off in this browser (localStorage; first visit: the server's cameras_default_off).  An off camera
  // is never fetched, so the server drops its subscription after its idle time and it costs no CPU.
  const CAM_OFF_KEY = 'dual_cut_ui.cameras_off';
  let camOff = null, camMenuKey = '';
  function loadCamOff() {
    try {
      const v = JSON.parse(localStorage.getItem(CAM_OFF_KEY));
      if (Array.isArray(v)) return new Set(v.filter((n) => typeof n === 'string'));
    } catch (e) { /* unreadable: use the default */ }
    return new Set(S.cameras_default_off || []);
  }
  function saveCamOff() {
    try { localStorage.setItem(CAM_OFF_KEY, JSON.stringify([...camOff])); } catch (e) { /* private mode: not remembered */ }
  }
  function renderCamMenu(all) {
    const key = all.join(',') + '|' + [...camOff].join(',');
    if (key === camMenuKey) return;
    camMenuKey = key;
    $('cam-menu').innerHTML = all.map((n) => '<label><input type="checkbox" data-cam="' + esc(n) + '"' + (camOff.has(n) ? '' : ' checked') +
      '> ' + esc(n.replace(/_/g, ' ')) + '</label>').join('') + '<span class="hint">Off = not streamed. Saved in this browser.</span>';
  }
  $('cam-menu').addEventListener('change', (e) => {
    const n = e.target.dataset && e.target.dataset.cam;
    if (!n || !camOff) return;
    if (e.target.checked) camOff.delete(n); else camOff.add(n);
    saveCamOff();
    camKey = '';
    renderCamList();
  });
  function setCamMenu(open) {
    $('cam-menu').hidden = !open;
    $('cam-menu-btn').setAttribute('aria-expanded', open ? 'true' : 'false');
  }
  setCamMenu(false);
  $('cam-menu-btn').addEventListener('click', () => setCamMenu($('cam-menu').hidden));
  document.addEventListener('click', (e) => { if (!e.target.closest('.cam-menu-wrap')) setCamMenu(false); });
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') setCamMenu(false); });

  function renderCamList() {
    const all = Object.keys(S.cameras || {});
    if (!camOff) camOff = loadCamOff();
    renderCamMenu(all);
    const names = all.filter((n) => !camOff.has(n));
    const key = all.join(',') + '|' + [...camOff].join(',') + '|' + bigCam + '|' + showDet;
    if (key === camKey) return;
    camKey = key;
    if (!names.includes(bigCam)) { bigCam = names[0] || ''; if (bigCam !== 'scene') showDet = false; }
    const small = $('small-tiles');
    const others = names.filter((n) => n !== bigCam);          // the big camera's own small tile is never built, so never polled
    small.style.gridTemplateColumns = 'repeat(' + Math.max(1, others.length) + ', minmax(0, 1fr))';
    small.innerHTML = others.map(tileHTML).join('');
    tiles.clear();
    tiles.set('large', { name: bigCam, size: 'large', img: $('img-large'), nosig: $('nosig-large'), last: 0, inflight: false, fails: 0, det: showDet && bigCam === 'scene' });
    setText($('cap-large'), (bigCam || '').replace(/_/g, ' ') + (showDet && bigCam === 'scene' ? ' - detection' : ''));
    $('img-large').removeAttribute('src');
    $('nosig-large').textContent = bigCam ? 'no signal' : 'All cameras are switched off (Cameras on/off)';
    if (!bigCam) $('nosig-large').hidden = false;
    for (const el of small.querySelectorAll('.tile')) {
      const n = el.dataset.cam;
      tiles.set('s:' + n, { name: n, size: 'small', img: el.querySelector('img'), nosig: el.querySelector('.nosig'), last: 0, inflight: false, fails: 0 });
      el.addEventListener('click', () => { bigCam = n; if (n !== 'scene') showDet = false; camKey = ''; renderCamList(); });
    }
    const dt = $('det-toggle');
    dt.hidden = bigCam !== 'scene';
    dt.setAttribute('aria-pressed', showDet ? 'true' : 'false');
    setText(dt, showDet ? 'Show live camera' : 'Show detection');
  }
  $('det-toggle').addEventListener('click', () => { showDet = !showDet; camKey = ''; if (S) renderCamList(); });

  async function fetchTile(rec) {
    rec.inflight = true;
    const url = rec.det ? '/api/detection.jpg?size=large' : '/api/camera/' + encodeURIComponent(rec.name) + '.jpg?size=' + rec.size;
    try {
      const r = await fetch(url, { headers: { 'X-Token': token }, cache: 'no-store' });
      if (r.ok) {
        const u = URL.createObjectURL(await r.blob());
        const old = rec.img.dataset.u;
        rec.img.src = u;
        rec.img.dataset.u = u;
        if (old) URL.revokeObjectURL(old);
        rec.nosig.hidden = true;
        rec.fails = 0;
      } else {
        rec.fails++;
        rec.nosig.textContent = rec.det ? 'no detection overlay' : 'no signal';
        rec.nosig.hidden = false;
        if (rec.fails >= 2) rec.img.removeAttribute('src');
      }
    } catch (e) {
      rec.fails++;
      rec.nosig.hidden = false;
    } finally {
      rec.inflight = false;
      rec.last = performance.now();
    }
  }
  setInterval(() => {
    if (document.hidden || !S) return;                      // nothing is fetched while the tab is hidden
    const now = performance.now();
    for (const rec of tiles.values()) {
      if (rec.inflight || !rec.name) continue;
      const period = rec.det ? 2000 : (rec.fails > 2 ? FAIL_PERIOD_MS : PERIOD[rec.size]);
      if (now - rec.last >= period) fetchTile(rec);
    }
  }, 60);

  // zoom the detection overlay
  $('result-body').addEventListener('click', (e) => {
    if (!e.target.classList || !e.target.classList.contains('thumb') || !detUrl) return;
    $('img-zoom').src = detUrl;
    openDlg('dlg-image');
  });
  $('dlg-image-close').addEventListener('click', () => $('dlg-image').close());
  document.addEventListener('visibilitychange', () => { if (!document.hidden) pollNow(); });


  // ------------------------------------------------------------------ inspection (tools/cut_inspection/capture.py, supervised by the server)
  // The page only shows what the server reports and sends answers to the CURRENT prompt; every gate lives in capture.py and the server.
  // Moves (MOVE / per-move go) need the hold-to-confirm (1.5 s) and the execution switch ON; STOP works from any page.
  const STOP_UNCONFIRMED_AFTER_S = 5;       // a STOP with no move_cancelled / end event after this many seconds is shown as 'not confirmed'
  const STOP_UNCONF_TEXT = 'STOP UNCONFIRMED - USE THE E-STOP. The inspection tool could not confirm that the arm stands still.';
  const insp = { orphanEndedSeen: null, init: false, boxTouched: false, imgs: new Map(), truth: null, truthBox: null, offerDismissed: 0, seenEnd: null, hold: null, starting: false };
  const IS = () => (S && S.inspection) || null;
  function two(n) { return (n < 10 ? '0' : '') + n; }
  function defaultBoxId() {
    const d = new Date();
    return 'box_' + d.getFullYear() + two(d.getMonth() + 1) + two(d.getDate()) + '_' + two(d.getHours()) + two(d.getMinutes()) + two(d.getSeconds());
  }
  // images need the token header, so they are fetched and shown as blob URLs (cached; null while loading)
  function imgUrl(box, rel) {
    if (!box || !rel) return null;
    const key = box + '/' + rel, got = insp.imgs.get(key);
    if (typeof got === 'string') return got === 'fail' ? null : got;
    if (got === 'loading') return null;
    insp.imgs.set(key, 'loading');
    fetch('/api/inspection/image?box_id=' + encodeURIComponent(box) + '&path=' + encodeURIComponent(rel), { headers: { 'X-Token': token }, cache: 'no-store' })
      .then(async (r) => { if (!r.ok) throw new Error('HTTP ' + r.status); insp.imgs.set(key, URL.createObjectURL(await r.blob())); if (S) renderInspection(); })
      .catch(() => { insp.imgs.set(key, 'fail'); });
    return null;
  }
  const inspRunning = (j) => !!(j && j.state !== 'ended');
  function inspBlockers(stage) {
    const I = IS();
    let b = ((I && I.blockers && I.blockers[stage]) || []).slice();
    if (stage === 'after' && $('insp-cutdone').checked) b = b.filter((x) => !String(x).startsWith('Inspect AFTER needs'));
    return b;
  }
  function inspStatusText(j) {
    if (!j) return 'No inspection yet.';
    const base = (j.stage === 'before' ? 'BEFORE' : 'AFTER') + ' ' + j.box_id;
    if (inspRunning(j)) {
      const m = j.move;
      return base + ': running' + (m ? ' - ' + (m.arm || '') + ' ' + (m.label || '') + ' ' + (m.phase === 'gates' ? '(final gates)' : (m.phase || '')) : '') + (j.stop_requested_at ? ' - STOP sent' : '');
    }
    const oc = { completed: 'finished', planned: 'plan only finished (no motion)', stopped: 'STOPPED', stop_unconfirmed: 'STOP UNCONFIRMED', refused: 'REFUSED', failed: 'FAILED' }[j.outcome] || j.outcome;
    return base + ': ' + oc + (j.exit_code != null ? ' (exit ' + j.exit_code + ')' : '') + (j.refusal ? ' - ' + short(j.refusal, 160) : '');
  }
  function promptHTML(j, I, canMove) {
    const pp = j && inspRunning(j) ? j.pending_prompt : null;
    if (!pp) return '';
    const hold = (answer, label) => '<button type="button" class="hold insp-hold opctl" data-pid="' + esc(pp.id) + '" data-answer="' + answer + '"' + (canMove ? '' : ' disabled') +
      '><div class="bar"></div><span>' + label + '</span></button>';
    const btn = (answer, label, extra) => '<button type="button" class="insp-ans opctl ' + (extra || '') + '" data-pid="' + esc(pp.id) + '" data-answer="' + answer + '">' + label + '</button>';
    const warn = canMove ? '' : '<p class="muted">Switch "Enable inspection motion" on to be able to move.</p>';
    if (pp.kind === 'move_confirm_once') {
      return '<div class="insp-prompt real"><h3>REAL hardware: the arms WILL move, one at a time</h3><p>Views: ' + esc((pp.views || []).join(', ')) +
        '. Box where the snapshot says, e-stop in hand. Hold to type MOVE for capture.py.</p>' + warn + '<div class="row">' + hold('move', 'HOLD TO MOVE') + btn('decline', 'Cancel inspection') + '</div></div>';
    }
    if (pp.kind === 'per_move') {
      const u = imgUrl(j.box_id, pp.preview_rel);
      return '<div class="insp-prompt"><h3>' + (pp.arm === 'both' ? 'Move BOTH arms at the same time: ' : 'Move ' + esc(pp.arm) + ' arm to ') + esc(pp.label) + '</h3><p>' + num(pp.max_change_deg, 0, ' deg') + ' max joint change, about ' + num(pp.duration_s, 0, ' s') +
        '. The final gates run after you confirm; the planned view is below (yellow = tape line, green = must be in the picture, red = knife).</p>' +
        (u ? '<img data-full="' + u + '" src="' + u + '" alt="planned view">' : (pp.preview_rel ? '<p class="muted">loading the planned view...</p>' : '')) + warn +
        '<div class="row">' + hold('go', 'HOLD TO GO') + btn('skip', 'Skip this move') + btn('quit', 'Quit inspection') + '</div></div>';
    }
    if (pp.kind === 'ack_unconfirmed') {
      return '<div class="insp-prompt real"><h3>STOP UNCONFIRMED - USE THE E-STOP</h3><p>The tool left its collision objects in the planning scene. Remove them only once the arm is safe (ACK), or keep them.</p>' +
        '<div class="row">' + btn('ack', 'ACK: remove the collision objects', 'danger') + btn('decline', 'Keep them') + '</div></div>';
    }
    return '<div class="insp-prompt"><p>Prompt "' + esc(pp.kind) + '" cannot be answered from this page.</p></div>';
  }
  function renderInspection() {
    const I = IS();
    const showTab = tab === 'inspection' && !present;
    $('result-body').hidden = showTab;
    $('inspection-body').hidden = !showTab;
    const job = I && I.job, running = inspRunning(job);
    if (running && job.pending_prompt && insp.autoTab !== job.id) { insp.autoTab = job.id; tab = 'inspection'; }   // show the MOVE prompt at once
    const op = !!at(S, 'operator', 'is_operator');
    // control-card lines (always visible): running inspection with its STOP, the "Inspect AFTER" offer
    $('insp-run-line').hidden = !running;
    if (running) setText($('insp-run-text'), 'Inspection ' + inspStatusText(job) + ' ');
    $('insp-stop-ctl').disabled = !running;
    const offer = !!(I && I.after_offer && !running && I.cut_done && I.cut_done.count > insp.offerDismissed && op);
    $('insp-offer-card').hidden = !offer;
    const unconf = !!(job && (job.outcome === 'stop_unconfirmed' || (job.stop_unconfirmed && inspRunning(job))));
    // a STOP that never finishes is invisible otherwise: after STOP_UNCONFIRMED_AFTER_S without move_cancelled / end, say so loudly
    const stuck = !!(job && inspRunning(job) && !unconf && job.stop_wait_s != null && job.stop_wait_s >= STOP_UNCONFIRMED_AFTER_S && !(job.move && job.move.phase === 'cancelled'));
    const alarm = unconf || stuck;
    const alarmText = stuck ? 'STOP not confirmed after ' + n0(job.stop_wait_s) + ' s - USE THE E-STOP' : STOP_UNCONF_TEXT;
    $('banner-unconfirmed').hidden = !alarm;
    setText($('banner-unconfirmed'), alarmText);
    // an inspection left running by an earlier UI process (found through its marker): blocks Cut / Detect / Plan / Rearm / new inspections
    const orph = I && I.orphan;
    $('banner-orphan').hidden = !orph;
    if (orph) setText($('banner-orphan-text'), 'ORPHAN inspection (' + (orph.stage || '?') + ' ' + (orph.box_id || '?') + ', pid ' + orph.pid + ') of an earlier UI session is still running. Cut, Detect, Plan, Rearm and new inspections are blocked until it ends.');
    const oe = I && I.orphan_end;
    if (oe && insp.orphanEndedSeen !== oe.at) { insp.orphanEndedSeen = oe.at; setLast('info', oe.message); }
    if (!I) return;
    if (!insp.init) { $('insp-box').value = I.last_box_id || defaultBoxId(); insp.init = true; }
    if (job && job.state === 'ended' && job.id !== insp.seenEnd) {            // a finished job: next box id, truth form after AFTER
      insp.seenEnd = job.id;
      if (job.stage === 'after' && !insp.boxTouched) $('insp-box').value = defaultBoxId();
      if (job.stage === 'after' && job.outcome === 'completed') loadTruth(job.box_id);
    } else if (job && job.state !== 'ended') insp.seenEnd = null;
    if (!showTab) return;
    const mode = $('insp-mode');
    mode.className = 'chip ' + (I.real ? 'bad' : 'ok');
    setText(mode, I.real ? 'REAL cell' : 'mock');
    setText($('insp-status'), I.problem ? 'Inspection unavailable: ' + I.problem : inspStatusText(job));
    const un = $('insp-unconfirmed');
    un.hidden = !alarm;
    setText(un, alarm ? (stuck ? alarmText : 'STOP UNCONFIRMED - USE THE E-STOP. ' + short((job && job.unconfirmed_detail) || '', 200)) : '');
    $('insp-offer').hidden = !offer;
    const motionOn = !!(I.motion && I.motion.on);
    const planOnly = $('insp-planonly').checked;
    const sw = $('insp-motion');
    sw.setAttribute('aria-checked', motionOn ? 'true' : 'false');
    setText(sw, motionOn ? 'Inspection motion ENABLED - click to disable' : 'Enable inspection motion');
    sw.disabled = !op || (!motionOn && !!(I.motion && (I.motion.blockers || []).length)) || pending.has('insp-motion');
    setText($('insp-motion-rb'), motionOn ? 'ENABLED' : ((I.motion && (I.motion.blockers || []).length) ? 'blocked: ' + short(I.motion.blockers[0], 140) : 'off'));
    let why = '';
    for (const st of ['before', 'after']) {
      const b = inspBlockers(st).concat(!planOnly && !motionOn ? ['inspection motion is not enabled: use "Enable inspection motion" first (it switches off again when the inspection ends or is stopped)'] : []);
      const dis = !op || running || b.length > 0 || insp.starting;
      $(st === 'before' ? 'insp-before' : 'insp-after').disabled = dis;
      if (!why && !running && op && b.length) why = (st === 'before' ? 'BEFORE: ' : 'AFTER: ') + short(b[0], 150) + (b.length > 1 ? ' (+' + (b.length - 1) + ' more)' : '');
    }
    setText($('insp-why'), running ? '' : (op ? why : 'read-only: you are not the operator'));
    $('insp-stop').disabled = !running;
    setHTML($('insp-prompt'), promptHTML(job, I, op && motionOn && !(job && job.stop_requested_at)));
    const mv = job && running && job.move ? 'Move: ' + (job.move.arm || '') + ' ' + (job.move.label || '') + ' - ' + (job.move.phase || '') + (job.move.reason ? ' (' + short(job.move.reason, 120) + ')' : '') : '';
    setText($('insp-move'), mv);
    const fig = (u, cap, cls) => '<figure class="' + (cls || '') + '">' + (u ? '<img data-full="' + u + '" src="' + u + '" alt="' + esc(cap) + '">' : '<div class="muted" style="height:5.5rem">' + (cls === 'skip' ? 'no view' : 'loading') + '</div>') + '<figcaption>' + esc(cap) + '</figcaption></figure>';
    const pv = job ? Object.values(job.plan_views || {}) : [];
    setHTML($('insp-plan'), pv.map((v) => v.ok ? fig(imgUrl(job.box_id, v.preview_rel), 'plan ' + v.view + (v.reused ? ' (reused)' : '')) : fig(null, v.view + ': ' + short(v.reason, 80), 'skip')).join(''));
    setHTML($('insp-caps'), job ? (job.captures || []).map((c) => fig(imgUrl(job.box_id, c.color_rel), (c.view || '') + (c.pose_error_mm != null ? ' (' + num(c.pose_error_mm, 1, ' mm') + ')' : ''))).join('') : '');
    const lg = $('insp-log');
    const text = job ? (job.log || []).join('\n') : '';
    if (lg._t !== text) { lg._t = text; lg.textContent = text; lg.scrollTop = lg.scrollHeight; }
  }

  async function inspStart(stage) {
    const arms = ['left', 'right'].filter((a) => $('insp-arm-' + a).checked);
    const args = { stage, box_id: $('insp-box').value.trim(), views: $('insp-views').value.trim() || 'all', arms, scale: parseFloat($('insp-scale').value),
      execute: !$('insp-planonly').checked, parallel: $('insp-parallel').checked, approve_all: $('insp-approveall').checked, run_id: $('insp-runid').value.trim(), recording_dir: $('insp-recdir').value.trim(), assume_cut_done: $('insp-cutdone').checked };
    if (args.execute) {
      const real = !!(IS() && IS().real);
      if (!(await confirmDialog('Photograph the carton (' + stage.toUpperCase() + ')?', 'The ' + arms.join(' and ') + ' arm' + (arms.length > 1 ? 's' : '') + ' will move to photograph box ' + args.box_id +
        (args.parallel ? ', BOTH arms at the same time' : ', one arm at a time') + ', each move confirmed by you with hold-to-confirm. ' + (real ? 'REAL hardware: keep the e-stop in reach. ' : '') + 'The inspection motion switch goes off again when it ends.', 'Start'))) return;
    }
    insp.starting = true;
    setLast('info', 'Inspection ' + stage + '...');
    const r = await api('POST', '/api/inspection/start', args);
    insp.starting = false;
    setLast(r.ok ? 'ok' : 'bad', 'Inspection: ' + short(r.message || (r.ok ? 'started' : 'failed'), 200));
    if (!r.ok && r.status !== 409) showError('Inspection: ' + (r.message || 'failed'));
    if (r.ok) tab = 'inspection';
    pollNow();
  }
  $('insp-motion').addEventListener('click', async () => {
    const on = !!(at(IS(), 'motion', 'on'));
    if (on) { const r = await api('POST', '/api/inspection/motion', { enabled: false }); setLast(r.ok ? 'ok' : 'bad', 'Inspection motion: ' + short(r.message, 160)); pollNow(); return; }
    if (!(await confirmDialog('Allow the inspection to move the arms?', 'This lets you confirm moves of the inspection (capture.py) with hold-to-confirm. It does NOT arm the cut: the coordinator\'s execution gates stay off and must stay off. It switches off again when the inspection ends, on STOP, on Software stop, or when this UI closes.', 'Enable'))) return;
    pending.add('insp-motion');
    const r = await api('POST', '/api/inspection/motion', { enabled: true });
    pending.delete('insp-motion');
    setLast(r.ok ? 'ok' : 'bad', 'Inspection motion: ' + short(r.message, 200));
    if (!r.ok && r.status !== 409) showError('Inspection motion: ' + (r.message || 'failed'));
    pollNow();
  });
  $('insp-before').addEventListener('click', () => inspStart('before'));
  $('insp-after').addEventListener('click', () => inspStart('after'));
  $('insp-box').addEventListener('input', () => { insp.boxTouched = true; });
  async function inspStop() {
    setLast('info', 'Inspection STOP: sending...');
    const r = await api('POST', '/api/inspection/stop', {});
    setLast(r.ok ? 'ok' : 'bad', 'Inspection STOP: ' + short(r.message || (r.ok ? 'sent' : 'failed'), 200));
    pollNow();
  }
  $('insp-stop').addEventListener('click', inspStop);
  $('insp-stop-ctl').addEventListener('click', inspStop);
  $('orphan-stop').addEventListener('click', async () => {
    setLast('info', 'Stop orphan inspection: sending...');
    const r = await api('POST', '/api/inspection/stop_orphan', {});
    setLast(r.ok ? 'ok' : 'bad', 'Stop orphan inspection: ' + short(r.message || (r.ok ? 'sent' : 'failed'), 200));
    pollNow();
  });
  $('insp-offer-go').addEventListener('click', () => { tab = 'inspection'; if (S) render(); });
  $('insp-offer-x').addEventListener('click', () => { insp.offerDismissed = at(IS(), 'cut_done', 'count') || 0; if (S) render(); });

  async function inspAnswer(pid, answer, extra) {
    const job = at(IS(), 'job');
    if (!job) return;
    const r = await api('POST', '/api/inspection/answer', Object.assign({ job: job.id, prompt_id: pid, answer }, extra || {}));
    setLast(r.ok ? 'ok' : 'bad', 'Inspection: ' + short(r.message || (r.ok ? 'answered' : 'failed'), 200));
    if (!r.ok && r.status !== 409) showError('Inspection: ' + (r.message || 'failed'));
    pollNow();
  }
  // hold-to-confirm (inline, no dialog: the Software stop stays reachable); a changed prompt cancels it
  function inspHoldStop() {
    const h = insp.hold;
    if (!h) return;
    if (h.raf) cancelAnimationFrame(h.raf);
    const bar = h.btn && h.btn.querySelector && h.btn.querySelector('.bar');
    if (bar) bar.style.width = '0';
    insp.hold = null;
  }
  function inspHoldStep() {
    const h = insp.hold;
    if (!h) return;
    const pp = at(IS(), 'job', 'pending_prompt');
    if (!pp || pp.id !== h.pid || h.btn.disabled) { inspHoldStop(); return; }
    const p = Math.min(1, (performance.now() - h.t0) / HOLD_MS);
    const bar = h.btn.querySelector && h.btn.querySelector('.bar');
    if (bar) bar.style.width = (p * 100).toFixed(0) + '%';
    if (p >= 1) { const { pid, answer } = h; inspHoldStop(); inspAnswer(pid, answer, { hold_ms: HOLD_MS }); return; }
    h.raf = requestAnimationFrame(inspHoldStep);
  }
  function inspHoldStart(btn) {
    if (insp.hold || !btn || btn.disabled) return;
    insp.hold = { btn, t0: performance.now(), pid: Number(btn.dataset.pid), answer: btn.dataset.answer, raf: 0 };
    insp.hold.raf = requestAnimationFrame(inspHoldStep);
  }
  const inspHoldTarget = (e) => (e && e.target && e.target.closest) ? e.target.closest('.insp-hold') : null;
  $('insp-prompt').addEventListener('pointerdown', (e) => { const b = inspHoldTarget(e); if (b) { e.preventDefault(); inspHoldStart(b); } });
  for (const ev of ['pointerup', 'pointercancel']) $('insp-prompt').addEventListener(ev, inspHoldStop);
  $('insp-prompt').addEventListener('pointerleave', (e) => { if (insp.hold && e.target === insp.hold.btn) inspHoldStop(); }, true);   // not for the inner span
  $('insp-prompt').addEventListener('keydown', (e) => { const b = inspHoldTarget(e); if (b && (e.key === ' ' || e.key === 'Enter') && !e.repeat) { e.preventDefault(); inspHoldStart(b); } });
  $('insp-prompt').addEventListener('keyup', (e) => { if (e.key === ' ' || e.key === 'Enter') inspHoldStop(); });
  $('insp-prompt').addEventListener('click', async (e) => {
    const b = e.target && e.target.closest ? e.target.closest('.insp-ans') : null;
    if (b) {
      const pid = Number(b.dataset.pid), answer = b.dataset.answer;
      if (answer === 'ack') {
        if (await confirmDialog('Remove the collision objects?', 'Only do this once the arm is safe (stopped and checked, or the e-stop pressed).', 'ACK')) inspAnswer(pid, 'ack', { confirm: true });
      } else inspAnswer(pid, answer);
      return;
    }
    const im = e.target && e.target.dataset && e.target.dataset.full;
    if (im) { $('img-zoom').src = im; openDlg('dlg-image'); }
  });
  $('inspection-body').addEventListener('click', (e) => {
    const im = e.target && e.target.dataset && e.target.dataset.full;
    if (im && !(e.target.closest && e.target.closest('#insp-prompt'))) { $('img-zoom').src = im; openDlg('dlg-image'); }
  });

  // truth form (physical ground truth per tape line; validated by the server with truth.py's functions)
  const TRUTH_LINES = ['top_seam', 'left_face', 'right_face'];
  // "Draw the uncut part": paint over the photo where the line is still uncut; painted pixels near the projected line become mm.
  // v.line_px[i] is the pixel at span_mm[0] + (span_mm[1] - span_mm[0]) * i / (n - 1) mm from the reference end (same direction as truth.py's REFERENCE).
  const DRAW_NEAR_PX = 25, DRAW_GAP_MM = 3, DRAW_MIN_MM = 2, TICK_MM = 50;
  const draw = new Map();
  const drawHtml = (v) => '<div class="tdraw" data-view="' + esc(v.view) + '"><div class="row"><strong>' + esc(v.view) + '</strong>' +
    '<label><input type="radio" name="tool-' + esc(v.view) + '" data-act="draw-tool" data-tool="brush" checked> brush</label>' +
    '<label><input type="radio" name="tool-' + esc(v.view) + '" data-act="draw-tool" data-tool="erase"> eraser</label>' +
    '<label>size <input type="range" min="2" max="60" value="14" data-act="draw-size"></label>' +
    '<button type="button" class="small" data-act="draw-clear">Clear</button>' +
    '<button type="button" class="small" data-act="draw-snap" title="Rebuild the painted mask as a ' + (v.band_mm || 12) + ' mm band along the line from the uncut stretches (the mask file then follows the edge, not the brush strokes)">Snap to line</button>' +
    '<button type="button" class="small" data-act="draw-download" title="Download the photo with the line and the mask as a PNG">Overlay PNG</button></div>' +
    '<canvas class="tcanvas" data-view="' + esc(v.view) + '" width="' + v.size_wh[0] + '" height="' + v.size_wh[1] + '"></canvas>' +
    '<p class="muted">line: ' + (v.line_source === 'detected_edge_and_corners' ? 'edge and corners found in the photo' : v.line_source === 'detected_edge_projected_ends' ? 'edge found in the photo (ends from the plan)' : v.line_source === 'refined' ? 'seam from the snapshot, snapped onto the slit seen in the photo' : v.line_source === 'projected' ? 'seam projected from the snapshot (not snapped to the photo - check it)' : 'planned (not found in the photo - check it)') + '</p></div>';
  const joinMm = (iv, gap, min) => {
    iv = iv.slice().sort((a, b) => a[0] - b[0]);
    const out = [];
    for (const p of iv) { const l = out[out.length - 1]; if (l && p[0] - l[1] < gap) l[1] = Math.max(l[1], p[1]); else out.push([p[0], p[1]]); }
    return out.filter((p) => p[1] - p[0] >= min);
  };
  // data: RGBA ImageData data (alpha > 127 = painted); returns [[start_mm, end_mm], ...] merged (gaps < 3 mm filled, pieces < 2 mm dropped), clamped to [0, limit].
  function uncutIntervals(v, data, w, h, limit) {
    const pts = v.line_px, n = pts.length, segs = [];
    const mm = (i) => v.span_mm[0] + (v.span_mm[1] - v.span_mm[0]) * i / (n - 1);
    for (let i = 0; i < n - 1; i++) {
      const a = pts[i], b = pts[i + 1];
      if (!a || !b || a[0] == null || b[0] == null) continue;
      segs.push([a[0], a[1], b[0] - a[0], b[1] - a[1], mm(i), mm(i + 1)]);
    }
    const bins = new Uint8Array(Math.ceil(limit) + 2), r2 = DRAW_NEAR_PX * DRAW_NEAR_PX;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      if (data[(y * w + x) * 4 + 3] <= 127) continue;
      let best = r2, at = null;
      for (const s of segs) {
        const l2 = s[2] * s[2] + s[3] * s[3];
        const t = l2 > 0 ? Math.max(0, Math.min(1, ((x - s[0]) * s[2] + (y - s[1]) * s[3]) / l2)) : 0;
        const dx = x - s[0] - t * s[2], dy = y - s[1] - t * s[3], d = dx * dx + dy * dy;
        if (d <= best) { best = d; at = s[4] + t * (s[5] - s[4]); }
      }
      if (at !== null) bins[Math.floor(Math.max(0, Math.min(limit, at)))] = 1;
    }
    const iv = [];
    for (let k = 0; k < bins.length; k++) if (bins[k]) { const e = Math.min(k + 1, limit); if (e > k) iv.push([k, e]); }
    return joinMm(joinMm(iv, 1e-6, 0), DRAW_GAP_MM, DRAW_MIN_MM).map((p) => [Math.round(p[0] * 10) / 10, Math.round(p[1] * 10) / 10]);
  }
  function lineAt(v, m) {                                  // [x, y, dx, dy] at mm along the line (piecewise linear between the samples), null outside / out of view
    const pts = v.line_px, n = pts.length;
    const f = (m - v.span_mm[0]) / (v.span_mm[1] - v.span_mm[0]) * (n - 1), i = Math.max(0, Math.min(n - 2, Math.floor(f))), a = pts[i], b = pts[i + 1];
    if (!a || !b || a[0] == null || b[0] == null || f < -1e-9 || f > n - 1 + 1e-9) return null;
    const t = f - i; return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, b[0] - a[0], b[1] - a[1]];
  }
  function ppmAt(v, m) {                                   // pixels per mm at mm along the line (camera distance), 2 if unknown
    const p = v.px_per_mm; if (!p || !p.length) return 2;
    const f = Math.max(0, Math.min(p.length - 1, (m - v.span_mm[0]) / (v.span_mm[1] - v.span_mm[0]) * (p.length - 1))), i = Math.min(p.length - 2, Math.floor(f));
    return p.length < 2 ? p[0] : p[i] + (p[i + 1] - p[i]) * (f - i);
  }
  // Fill the band (band_mm wide, converted with px_per_mm) around the line for each [start_mm, end_mm]; same geometry as tools/cut_inspection/cin_mask.py render_mask.
  function snapMask(d, intervals) {
    const v = d.v, m = d.mask.getContext('2d'), band = v.band_mm || 12;
    m.clearRect(0, 0, d.mask.width, d.mask.height);
    m.globalCompositeOperation = 'source-over'; m.fillStyle = '#ff0000';
    for (const iv of intervals) {
      const a = Math.max(iv[0], v.span_mm[0]), b = Math.min(iv[1], v.span_mm[1]);
      if (!(b > a)) continue;
      const ts = []; for (let t = a; t < b; t += 2) ts.push(t); ts.push(b);
      const L = [], R = [];
      for (const t of ts) {
        const p = lineAt(v, t); if (!p) continue;
        const len = Math.hypot(p[2], p[3]) || 1, nx = -p[3] / len, ny = p[2] / len, hw = 0.5 * band * ppmAt(v, t);
        L.push([p[0] + nx * hw, p[1] + ny * hw]); R.push([p[0] - nx * hw, p[1] - ny * hw]);
      }
      if (L.length < 2) continue;
      m.beginPath(); L.concat(R.reverse()).forEach((q, k) => (k ? m.lineTo(q[0], q[1]) : m.moveTo(q[0], q[1]))); m.closePath(); m.fill();
    }
    d.touched = true; drawRedraw(d);
  }
  function parseUncutText(text, limit) {                   // '120-190, 300-441' / 'all' -> [[a, b], ...]
    const t = (text || '').trim().toLowerCase();
    if (t === 'all') return [[0, limit]];
    const out = [];
    for (const part of t.split(/[;,]/)) { const mm = part.trim().match(/^(\d+(?:\.\d+)?)\s*(?:-|to|\.\.)\s*(\d+(?:\.\d+)?)/); if (mm) out.push([parseFloat(mm[1]), parseFloat(mm[2])]); }
    return out;
  }
  function drawRedraw(d) {
    const c = d.ctx, v = d.v, pts = v.line_px, n = pts.length;
    c.clearRect(0, 0, d.cv.width, d.cv.height);
    if (d.img) c.drawImage(d.img, 0, 0);
    c.globalAlpha = 0.45; c.drawImage(d.mask, 0, 0); c.globalAlpha = 1;
    const at = (m) => lineAt(v, m);
    c.strokeStyle = '#ffd400'; c.lineWidth = 2; c.beginPath();
    let pen = false;
    for (const p of pts) { if (!p || p[0] == null) { pen = false; continue; } if (pen) c.lineTo(p[0], p[1]); else c.moveTo(p[0], p[1]); pen = true; }
    c.stroke();
    c.font = '18px sans-serif'; c.fillStyle = '#ffd400'; c.strokeStyle = '#000'; c.lineWidth = 3;
    for (let m = Math.ceil(v.span_mm[0] / TICK_MM) * TICK_MM; m <= v.span_mm[1]; m += TICK_MM) {
      const p = at(m); if (!p) continue;
      const len = Math.hypot(p[2], p[3]) || 1, nx = -p[3] / len, ny = p[2] / len;
      c.beginPath(); c.moveTo(p[0] - nx * 10, p[1] - ny * 10); c.lineTo(p[0] + nx * 10, p[1] + ny * 10); c.stroke();
      c.strokeText(m + '', p[0] + nx * 14, p[1] + ny * 14 + 6); c.fillText(m + '', p[0] + nx * 14, p[1] + ny * 14 + 6);
    }
  }
  function drawSync(d) {                                   // painted mask -> text field + fully-cut select of its line (all views of the line merged)
    const el = $('insp-truth').querySelector('.tline[data-line="' + d.ln + '"]');
    if (!el) return;
    const f = (k) => el.querySelector('[data-f="' + k + '"]');
    const len = parseFloat(f('length').value);
    let iv = [];
    for (const o of draw.values()) {
      if (o.ln !== d.ln || !o.touched) continue;
      const w = o.cv.width, h = o.cv.height;
      iv = iv.concat(uncutIntervals(o.v, o.mask.getContext('2d').getImageData(0, 0, w, h).data, w, h, isFinite(len) ? len : o.v.span_mm[1]));
    }
    iv = joinMm(iv, DRAW_GAP_MM, DRAW_MIN_MM);
    f('uncut').value = iv.map((p) => p[0] + '-' + p[1]).join(', ');
    if (iv.length) { f('fully').value = 'n'; f('fully').dataset.auto = '1'; }
    else if (f('fully').value === 'n' && f('fully').dataset.auto) f('fully').value = 'y';
  }
  async function initDraw(box, ln, v) {
    const cv = $('insp-truth').querySelector('canvas[data-view="' + v.view + '"]');
    if (!cv || !cv.getContext) return;
    const mask = document.createElement('canvas'); mask.width = cv.width; mask.height = cv.height;
    const d = { ln, v, cv, mask, ctx: cv.getContext('2d'), img: null, tool: 'brush', size: 14, down: false, last: null, touched: false };
    draw.set(v.view, d);
    const load = async (rel) => {
      const r = await fetch('/api/inspection/image?box_id=' + encodeURIComponent(box) + '&path=' + encodeURIComponent(rel), { headers: { 'X-Token': token }, cache: 'no-store' });
      if (!r.ok) throw new Error('HTTP ' + r.status);
      const im = new Image(), url = URL.createObjectURL(await r.blob());
      await new Promise((ok, bad) => { im.onload = ok; im.onerror = () => bad(new Error('bad image')); im.src = url; });
      return im;
    };
    try { d.img = await load(v.image); } catch (e) { setText($('insp-truth-msg'), 'Photo ' + v.view + ' not loaded: ' + short(String(e.message || e), 100)); }
    if (v.mask) {
      try {                                                // an earlier drawing: white = painted
        const t = document.createElement('canvas'); t.width = cv.width; t.height = cv.height;
        const tc = t.getContext('2d'); tc.drawImage(await load(v.mask), 0, 0);
        const px = tc.getImageData(0, 0, t.width, t.height), dd = px.data;
        for (let i = 0; i < dd.length; i += 4) { dd[i + 3] = dd[i] > 127 ? 255 : 0; dd[i] = 255; dd[i + 1] = 0; dd[i + 2] = 0; }
        mask.getContext('2d').putImageData(px, 0, 0); d.touched = true;
      } catch (e) { /* no usable old mask: start empty */ }
    }
    drawRedraw(d);
    const pos = (ev) => { const b = cv.getBoundingClientRect(); return [(ev.clientX - b.left) * cv.width / b.width, (ev.clientY - b.top) * cv.height / b.height]; };
    const stroke = (a, b) => {
      const m = mask.getContext('2d');
      m.globalCompositeOperation = d.tool === 'erase' ? 'destination-out' : 'source-over';
      m.strokeStyle = m.fillStyle = '#ff0000'; m.lineWidth = d.size; m.lineCap = m.lineJoin = 'round';
      m.beginPath(); m.moveTo(a[0], a[1]); m.lineTo(b[0], b[1] + 0.01); m.stroke();
      d.touched = true; drawRedraw(d);
    };
    cv.addEventListener('pointerdown', (ev) => { ev.preventDefault(); if (cv.setPointerCapture) cv.setPointerCapture(ev.pointerId); d.down = true; d.last = pos(ev); stroke(d.last, d.last); });
    cv.addEventListener('pointermove', (ev) => { if (!d.down) return; const p = pos(ev); stroke(d.last, p); d.last = p; });
    const up = () => { if (d.down) { d.down = false; drawSync(d); } };
    cv.addEventListener('pointerup', up); cv.addEventListener('pointercancel', up);
  }
  function maskPng(d) {                                    // 8-bit gray PNG as data URL (255 = painted), null when nothing is painted
    const w = d.cv.width, h = d.cv.height, src = d.mask.getContext('2d').getImageData(0, 0, w, h), a = src.data;
    let any = false;
    for (let i = 0; i < a.length; i += 4) { const g = a[i + 3] > 127 ? 255 : 0; if (g) any = true; a[i] = a[i + 1] = a[i + 2] = g; a[i + 3] = 255; }
    if (!any) return null;
    const t = document.createElement('canvas'); t.width = w; t.height = h; t.getContext('2d').putImageData(src, 0, 0);
    return t.toDataURL('image/png');
  }

  async function loadTruth(box, keepMsg) {
    if (!box) return;
    const r = await api('GET', '/api/inspection/truth?box_id=' + encodeURIComponent(box));
    const msg = $('insp-truth-msg');
    if (!r.ok) { setText(msg, 'Truth form: ' + short(r.message, 160)); return; }
    insp.truth = r; insp.truthBox = box;
    const ex = r.existing && r.existing.lines || {};
    const row = (ln) => {
      const l = r.lines[ln] || {}, e = ex[ln];
      const sel = e ? (e.fully_cut ? 'y' : 'n') : '';
      const unc = e && !e.fully_cut ? (e.uncut_mm || []).map((p) => p[0] + '-' + p[1]).join(', ') : '';
      const len = e ? e.length_mm : (l.length_mm != null ? Math.round(l.length_mm * 10) / 10 : '');
      return '<div class="tline" data-line="' + ln + '"><strong>' + ln + '</strong><span class="muted">' + esc(l.reference || '') + (l.cut_path_span_mm ? ' (side cut covers ' + esc(l.cut_path_span_mm.join(' to ')) + ' mm)' : '') + '</span>' +
        '<label>Fully cut? <select data-f="fully"><option value=""' + (sel === '' ? ' selected' : '') + '>skip this line</option><option value="y"' + (sel === 'y' ? ' selected' : '') + '>yes, fully cut</option><option value="n"' + (sel === 'n' ? ' selected' : '') + '>no, uncut stretches</option></select></label>' +
        '<label>Uncut mm <input type="text" data-f="uncut" value="' + esc(unc) + '" placeholder="120-190, 300-441 or all"></label>' +
        '<label>Length mm <input type="number" step="0.1" data-f="length" value="' + esc(len) + '"></label>' +
        '<label>Note <input type="text" data-f="note" maxlength="500" value="' + esc(e ? e.note : '') + '"></label>' +
        ((r.views && r.views[ln]) || []).map(drawHtml).join('') + '</div>';
    };
    draw.clear();
    setHTML($('insp-truth'), '<h3>Ground truth for ' + esc(box) + '</h3>' + (r.existing ? '<div class="notice">truth.json exists (recorded ' + esc(any(r.existing.recorded_at)) + '): saving replaces it, the old file is kept as .bak.</div>' : '') +
      TRUTH_LINES.map(row).join('') + '<div class="row"><button type="button" class="primary opctl" data-act="truth-save">Save truth.json</button></div>');
    if (!keepMsg) setText(msg, '');
    for (const ln of TRUTH_LINES) for (const v of ((r.views && r.views[ln]) || [])) initDraw(box, ln, v);
  }
  $('insp-truth-open').addEventListener('click', () => loadTruth($('insp-box').value.trim()));
  $('insp-truth').addEventListener('input', (e) => {
    const t = e.target, dv = t && t.dataset && t.dataset.act === 'draw-size' && t.closest ? draw.get(t.closest('.tdraw').dataset.view) : null;
    if (dv) dv.size = parseFloat(t.value) || 14;
  });
  $('insp-truth').addEventListener('click', async (e) => {
    const b = e.target && e.target.dataset && e.target.dataset.act;
    const dv = (e.target && e.target.closest && e.target.closest('.tdraw')) ? draw.get(e.target.closest('.tdraw').dataset.view) : null;
    if (dv && b === 'draw-tool') { dv.tool = e.target.dataset.tool; return; }
    if (dv && b === 'draw-clear') { dv.mask.getContext('2d').clearRect(0, 0, dv.mask.width, dv.mask.height); dv.touched = true; drawRedraw(dv); drawSync(dv); return; }
    if (dv && b === 'draw-snap') {                          // the stretches (painted, else the text field) -> the accurate band along the line
      const el = $('insp-truth').querySelector('.tline[data-line="' + dv.ln + '"]'), len = parseFloat(el.querySelector('[data-f="length"]').value), limit = isFinite(len) ? len : dv.v.span_mm[1];
      // the text field: painting already writes its stretches there (drawSync), and a typed edit or a Clear must not be overridden by an old painting
      const iv = parseUncutText(el.querySelector('[data-f="uncut"]').value, limit);
      snapMask(dv, iv);
      setText($('insp-truth-msg'), 'Mask of ' + dv.v.view + ' rebuilt along the line: ' + (iv.length ? iv.map((p) => p[0] + '-' + p[1]).join(', ') + ' mm' : 'nothing uncut') + '.');
      return;
    }
    if (dv && b === 'draw-download') {
      dv.cv.toBlob((bl) => { const a = document.createElement('a'); a.href = URL.createObjectURL(bl); a.download = (insp.truthBox || 'box') + '_' + dv.v.view + '_overlay.png'; document.body.appendChild(a); a.click(); a.remove(); });
      return;
    }
    if (b !== 'truth-save') return;
    const lines = {};
    for (const el of $('insp-truth').querySelectorAll('.tline')) {
      const f = (n) => el.querySelector('[data-f="' + n + '"]');
      const fully = f('fully').value;
      if (!fully) continue;
      const len = parseFloat(f('length').value);
      lines[el.dataset.line] = { fully_cut: fully === 'y', uncut_text: fully === 'y' ? '' : f('uncut').value, note: f('note').value, length_mm: isFinite(len) ? len : undefined };
    }
    const masks = {};
    for (const d of draw.values()) if (lines[d.ln] && d.touched) masks[d.v.view] = maskPng(d);
    const body = { box_id: insp.truthBox, lines, masks };
    let r = await api('POST', '/api/inspection/truth', body);
    if (!r.ok && r.needs_overwrite) {
      if (await confirmDialog('Replace truth.json?', 'This box already has a truth.json. The old file is kept as .bak.', 'Replace')) r = await api('POST', '/api/inspection/truth', Object.assign({ overwrite: true }, body));
      else { setText($('insp-truth-msg'), 'Not saved.'); return; }
    }
    const msg = $('insp-truth-msg');
    msg.className = r.ok ? 'msg-ok' : 'msg-bad';
    setText(msg, r.ok ? 'Saved: ' + (r.summary || []).join(' | ') : 'Not saved: ' + short(r.message, 200));
    if (r.ok) loadTruth(insp.truthBox, true);
  });

  poll();
})();
