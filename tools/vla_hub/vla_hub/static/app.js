/* VLA hub: shell (side menu, top bar, banners, hash router, job polling).  Pages live in datasets.js, models.js, runs.js. */
(function () {
  'use strict';
  const VH = window.VH;
  const h = VH.h;
  const $ = (id) => document.getElementById(id);

  VH.navItems.unshift({ name: 'datasets', label: 'Datasets' }, { name: 'models', label: 'Models' }, { name: 'runs', label: 'Runs' }, { name: 'reports', label: 'Reports' });
  const NAV_OF = { dataset: 'datasets', episode: 'datasets', model: 'models', run: 'runs' };

  // ------------------------------------------------------------------ banners
  function banners() {
    if (VH.state.failCount === 1) VH.state.firstFailAt = Date.now();
    $('banner-backend').hidden = !(VH.state.failCount >= 3 && Date.now() - (VH.state.firstFailAt || Date.now()) > 3000);     // a short gap (page reload) is not shown
    $('banner-auth').hidden = !VH.state.authBad;
  }
  VH.onAuth = banners;
  let msgTimer = null;
  VH.flash = function (text) {
    $('banner-msg-text').textContent = text;
    $('banner-msg').hidden = false;
    clearTimeout(msgTimer);
    msgTimer = setTimeout(() => { $('banner-msg').hidden = true; }, 8000);
  };
  $('banner-msg-close').addEventListener('click', () => { $('banner-msg').hidden = true; });

  // ------------------------------------------------------------------ side menu: nav, chips, Cut link; top bar: crumb
  // the side menu is the same on every page: no "Pages" label, and the app switch only when there is a Cut link to switch to
  function syncShell() {
    $('nav-label').hidden = true;
    $('appswitch').hidden = $('nav-cut').hidden;
  }
  function renderNav(active) {
    const nav = $('nav');
    VH.clear(nav);
    for (const it of VH.navItems) nav.appendChild(h('a', { href: '#/' + it.name, class: it.name === active ? 'active' : '', 'aria-current': it.name === active ? 'page' : null }, it.label));
  }
  // the name of the current page as a path in the top bar: "Datasets / mocap_right_31oct"
  const PAGE_NAME = { datasets: 'Datasets', dataset: 'Datasets', episode: 'Datasets', models: 'Models', model: 'Models', runs: 'Runs', run: 'Runs', reports: 'Reports', robot: 'Robot' };
  function crumbItems(r) {
    const head = PAGE_NAME[r.name];
    if (!head) return [{ text: String(r.name) }];
    const root = '#/' + (NAV_OF[r.name] || r.name);
    const out = [];
    if (['dataset', 'episode', 'model', 'run'].includes(r.name)) {
      out.push({ text: head, href: root });
      const id = r.parts[0] || '';
      if (r.name === 'episode') { out.push({ text: id, href: '#/dataset/' + VH.enc(id) }); out.push({ text: 'episode ' + (r.parts[1] != null ? r.parts[1] : '?') }); } else out.push({ text: id });
    } else if (r.name === 'models' && r.parts[0] === 'add') { out.push({ text: head, href: '#/models' }); out.push({ text: 'Add a model' }); }
    else out.push({ text: head });
    if (r.name === 'robot' && r.query && r.query.model) { out[0].href = '#/robot'; out.push({ text: r.query.model }); }
    return out;
  }
  function renderCrumb(r) {
    const el = $('crumb');
    if (!el) return;
    VH.clear(el);
    const items = crumbItems(r);
    items.forEach((it, i) => {
      if (i) el.appendChild(h('span', { class: 'sep', 'aria-hidden': 'true' }, '/'));
      el.appendChild(i < items.length - 1 && it.href ? h('a', { href: it.href }, it.text) : h('span', { class: i === items.length - 1 ? 'here' : null, 'aria-current': i === items.length - 1 ? 'page' : null }, it.text));
    });
  }
  async function renderStatus() {
    const r = await VH.loadOverview();
    const chips = $('chips');
    VH.clear(chips);
    if (!r.ok) { chips.appendChild(VH.chip(r.status === 401 ? 'not authorised' : 'no answer', 'bad', r.message)); return; }
    const ov = r.data;
    const drive = (ov.roots || []).find((x) => x.kind === 'drive');
    const missing = (ov.roots || []).filter((x) => !x.exists);
    chips.appendChild(drive && drive.exists ? VH.chip('drive mounted', 'ok', drive.path) : VH.chip('drive missing', 'bad', drive ? drive.path : ''));
    chips.appendChild(ov.store && ov.store.fallback ? VH.chip('store: fallback', 'warn', ov.store.dir) : VH.chip('store ok', 'ok', ov.store ? ov.store.dir : ''));
    const lan = (ov.hub && ov.hub.lan) || {};
    const note = $('lan-note');
    if (lan.on) {
      if (lan.via_lan) {                      // this page was opened through the LAN address: a persistent note in the top bar
        note.textContent = 'Opened over the network from ' + (lan.client_ip || 'unknown address');
        note.title = 'Plain HTTP on the local network. Same rights as the local page.';
        note.hidden = false;
      } else {
        note.hidden = true;
        const lanChip = VH.chip('LAN: ' + String(lan.url || '').replace(/^https?:\/\//, ''), 'warn', 'LAN access on: ' + lan.url + '. Plain HTTP; clients of the local network can open this address with the token.');
        lanChip.classList.add('lanchip');                  // one line at every width of the side menu (css)
        chips.appendChild(lanChip);
      }
    } else if (note) note.hidden = true;
    const w = (ov.warnings || []).length;
    if (w) chips.appendChild(VH.chip(w + ' warning' + (w > 1 ? 's' : ''), 'warn', (ov.warnings || []).slice(0, 8).join('\n')));
    const c = ov.counts || {};
    chips.appendChild(VH.chip(c.datasets + ' datasets, ' + ((c.models || {}).total || 0) + ' models, ' + ((c.runs || {}).total || 0) + ' runs', 'unk'));
    const bd = $('banner-drive');
    if (missing.length && !(drive && drive.exists)) {
      bd.hidden = false;
      bd.textContent = 'Drive not mounted (' + (drive ? drive.path : 'drive') + '): datasets, models and runs cannot be listed until it is mounted. Then press Refresh.';
    } else if (missing.length) {
      bd.hidden = false;
      bd.textContent = 'Missing folders: ' + missing.map((x) => x.kind + ' ' + x.path).join('; ');
    } else bd.hidden = true;
    const bs = $('banner-store');
    if (ov.store && ov.store.fallback) { bs.hidden = false; bs.textContent = 'The drive store is not available: notes and reports are saved in the fallback folder ' + ov.store.dir + '.'; } else bs.hidden = true;
    const cut = ov.hub && ov.hub.cut_ui_url;
    const nav = $('nav-cut');
    if (cut && /^http:\/\/(127\.0\.0\.1|localhost):\d+\//.test(cut)) { nav.hidden = false; nav.setAttribute('href', cut); } else nav.hidden = true;
    syncShell();
  }

  // ------------------------------------------------------------------ jobs
  function robotJobText(j) {
    if (!j || !j.state || !['planning', 'awaiting_confirm', 'approach_wait', 'approaching', 'replay_wait', 'replaying'].includes(j.state)) return null;
    const where = (j.kind === 'policy' ? 'Model run on ' : 'Replay on ') + (j.target || 'robot') + ': ';
    const n = { confirm: 1, approach: 2, replay: 3 };
    const prog = (VH.isNum(j.t) && VH.isNum(j.total)) ? ' ' + Math.round(j.t) + '/' + Math.round(j.total) + ' s' : '';
    return where + ({ planning: 'starting', awaiting_confirm: 'waiting for your confirmation (step 1)', approach_wait: 'waiting for your confirmation (step 2)', replay_wait: 'waiting for your confirmation (step 3)',
      approaching: 'approaching' + prog, replaying: (j.kind === 'policy' ? 'running' : 'replaying') + prog }[j.state]);
  }
  let jobTimer = null, jobsBusy = false, lastRobotRun;          // undefined until the first poll answered
  async function pollJobs() {
    clearTimeout(jobTimer);
    let running = false;
    if (!jobsBusy) {
      jobsBusy = true;
      const r = await VH.get('/api/jobs');
      jobsBusy = false;
      const ind = $('job-indicator');
      if (r.ok) {
        const jobs = r.data.jobs || [];
        const run = jobs.filter((j) => j.state === 'running');
        running = run.length > 0;
        const rj = (r.data.robot || {}).job || {};
        const robotText = (r.data.robot || {}).script_run ? 'Script run on ' + r.data.robot.script_run.target + ' (' + (r.data.robot.script_run.moves ? 'moves the arm' : 'does not move the arm') + ')' : robotJobText(rj);
        if (robotText) { ind.className = 'chip run'; VH.setChildren(ind, h('a', { href: '#/robot', id: 'job-robot-link' }, robotText)); ind.title = 'Open the Robot page'; }
        else if (run.length) { ind.className = 'chip run'; ind.textContent = run.map((j) => j.label || j.kind).join('; '); ind.title = ''; }
        else {
          const last = jobs.filter((j) => j.state !== 'idle').sort((x, y) => (y.ended_epoch || 0) - (x.ended_epoch || 0))[0];
          ind.className = 'chip ' + (last ? (last.state === 'failed' ? 'bad' : (last.state === 'done' ? 'ok' : 'unk')) : 'unk');
          ind.textContent = last ? (last.label || last.kind) + ': ' + last.state : 'no jobs';
          ind.title = last ? VH.describeJob(last) || '' : '';
        }
        VH.lastJobs = r.data;
        const rv = r.data.rerun || {};
        $('viewer-box').hidden = !rv.running;
        const rb = r.data.robot || {};
        // a finished robot job wrote a new run record (the server refreshed its catalog): drop the page's cached lists and counters
        const fin = rb.job && rb.job.state === 'finished' ? rb.job.run_id : null;
        if (fin && fin !== lastRobotRun) {
          const first = lastRobotRun === undefined;
          lastRobotRun = fin;
          if (!first) { VH.invalidate(); renderStatus(); if (/^#\/runs/.test(location.hash)) route(); }
        } else if (lastRobotRun === undefined) lastRobotRun = null;
        const scriptRun = rb.script_run || null;                        // a running script run (the colleague's terminal script) is stopped by the same Software stop
        const moving0 = ['planning', 'awaiting_confirm', 'approach_wait', 'approaching', 'replay_wait', 'replaying'].includes(rb.job_state) || !!scriptRun;
        const stackUp = Object.values(rb.stacks || {}).includes('running');
        // the Robot page may already know about an active job (it polls twice a second): this poll never hides what it shows
        const pg = VH.robotPageJob;
        const moving = moving0 || !!(pg && pg.active);
        const real = !!((moving0 && !scriptRun && rb.job && rb.job.real) || (scriptRun && scriptRun.real && scriptRun.moves) || (pg && pg.active && pg.real));
        const target = (scriptRun && scriptRun.target) || (moving0 && rb.job && rb.job.target) || (pg && pg.target) || null;
        const kind = (scriptRun ? 'script' : null) || (moving0 && rb.job && rb.job.kind) || (pg && pg.kind) || null;
        VH.applyStop({ visible: moving || stackUp, moving, real, target, kind });
        lastMoving = moving;
        stopFeed(rb);
        running = running || moving;
        for (const fn of Array.from(VH.jobListeners)) { try { fn(jobs, r.data.rerun); } catch (e) { /* a page listener must not stop polling */ } }
      }
    }
    jobTimer = setTimeout(pollJobs, document.hidden ? 15000 : (running ? 1500 : 5000));
  }
  $('viewer-close').addEventListener('click', async () => {
    const r = await VH.action('close_rerun');
    VH.flash(r.ok ? r.data.message : 'Could not close the viewer: ' + r.message);
    VH.pollJobsSoon();
  });
  // Software stop in the header: on every page; enabled (red) while a robot job runs or a stack is up, otherwise disabled and grey.  NOT an emergency stop.
  // After a click a small line (its own strip under the stop button) shows what is known, only for the run that was actually stopped (the run id in
  // the stop response): "Stop sent", "Process ended", then "Standstill verified" / "Standstill NOT verified: use the E-stop" / "Standstill unknown".
  // Bad lines and the real-target "unknown" line stay until dismissed or replaced by the next stop click; ok and plain lines clear after 60 s.
  const RUNNING = ['planning', 'awaiting_confirm', 'approach_wait', 'approaching', 'replay_wait', 'replaying'];
  let stopSt = null, stopTimer = null, lastMoving = false;
  function stopShow(txt, cls) {
    const el = $('stop-state'), strip = $('stop-strip'), x = $('stop-dismiss');
    if (!el) return;
    el.textContent = txt || ''; el.hidden = !txt; el.className = 'stopstate' + (cls ? ' ' + cls : '');
    if (strip) strip.hidden = !txt;
    if (x) x.hidden = !txt || !cls;                                   // only a sticky (bad / warn) line has the dismiss button
  }
  function stopSticky() { const el = $('stop-state'); return !!el && !el.hidden && /\b(bad|warn)\b/.test(el.className); }
  function stopClear() { clearTimeout(stopTimer); stopTimer = null; stopSt = null; stopShow(''); }
  function stopArm() {
    clearTimeout(stopTimer);
    const t0 = Date.now();
    stopTimer = setTimeout(function tick() {
      if (stopSticky()) return;                                       // a bad or warn line never clears by a timer
      if (Date.now() - t0 < 59000) { stopTimer = setTimeout(tick, 1000); return; }
      const t = stopSt;
      if (t && t.ids && !t.ended) { stopArm(); return; }              // the stopped run is still going: the line stays
      stopClear();
    }, 60000);
  }
  function stopRender() {
    const t = stopSt;
    if (!t) return;
    const parts = [t.signalled || t.agents.length ? (t.signalled ? 'Stop sent' : 'Stop sent to the arm controller (no job process)') : 'Stop sent: nothing was running'];
    let cls = '';
    if (t.ended) {
      parts.push('Process ended');
      if (t.standstill === true) parts.push('Standstill verified');
      else if (t.standstill === false) { parts.push('Standstill NOT verified: use the E-stop'); cls = 'bad'; }
      else if (t.resolved) { if (t.real) { parts.push('Standstill unknown: check the arm'); cls = cls || 'warn'; } else parts.push('Standstill unknown'); }
      if (t.cancel === false) { parts.push('Cancel NOT confirmed: use the E-stop'); cls = 'bad'; }
    }
    stopShow(parts.join('. '), cls);
  }
  function stopFeed(rb) {
    const t = stopSt;
    if (!t || t.frozen || !t.ids) return;
    const job = rb.job || {}, sr = rb.script_run || null;
    const jobRunning = RUNNING.includes(job.state);
    const sameJob = !!t.runId && job.run_id === t.runId;
    const scriptDiffers = !!sr && sr.run_id !== t.scriptId;
    const newAction = (jobRunning && job.run_id !== t.runId) || scriptDiffers;
    let ended = true;
    if (t.runId && !(sameJob && !jobRunning)) ended = false;
    if (t.scriptId && sr && !scriptDiffers) ended = false;
    if (t.scriptId && !sr) ended = true;
    if (!t.runId && !t.scriptId) ended = false;
    if (ended) {
      if (t.ended) t.polls++; else t.ended = true;
      if (sameJob) {
        if (job.standstill_verified === true || job.standstill_verified === false) t.standstill = job.standstill_verified;
        if (job.cancel_confirmed === false) t.cancel = false;
      }
      if (t.standstill === true || t.standstill === false) t.resolved = true;
      else if (t.scriptId || t.polls >= 1) t.resolved = true;          // no standstill field: say unknown, never "verified"
      stopRender();
    }
    if (newAction) { if (stopSticky()) t.frozen = true; else stopClear(); }
    else if (ended && stopSticky()) clearTimeout(stopTimer);
  }
  $('stop-dismiss').addEventListener('click', stopClear);
  $('global-stop').addEventListener('click', async () => {
    const realTop = !!(VH.realFlags && VH.realFlags.job);
    const r = await VH.post('/api/robot/stop', {});
    VH.flash(r.ok ? 'Software stop sent (job signalled: ' + (r.data.job_signalled ? 'yes' : 'no') + '). It is not an emergency stop.' : 'Software stop FAILED: ' + r.message + ' - use the physical e-stop.');
    clearTimeout(stopTimer);
    if (r.ok) {
      const d = r.data || {};
      const runId = d.stopped_run_id || null, scriptId = d.script_run_id || null;
      const real = (d.stopped_real != null || d.script_real != null) ? !!(d.stopped_real || d.script_real) : realTop;
      stopSt = { runId, scriptId, ids: !!(runId || scriptId), real, signalled: !!d.job_signalled, agents: Array.isArray(d.agent_targets) ? d.agent_targets : [], ended: false, polls: 0, standstill: undefined, cancel: undefined, resolved: false, frozen: false };
      stopRender();
      stopArm();
    } else {
      stopSt = null;
      stopShow('Software stop FAILED: ' + r.message + ' - use the physical e-stop.', 'bad');
    }
    VH.pollJobsSoon();
  });
  VH.applyStop({ visible: false });

  VH.pollJobsSoon = function () { clearTimeout(jobTimer); jobTimer = setTimeout(pollJobs, 50); };

  // ------------------------------------------------------------------ tab title: a model load takes minutes, the title tells when it is done
  // "Loading 4:32 - VLA hub" while the inference server loads; "Model ready - VLA hub" / "Load failed - VLA hub" when it ended, until the tab is looked at
  // again (or for 10 s when the tab was in front all the time).  No sound, no notification permission.  Fed by the Robot page's own poll and by a slow poll here.
  const BASE_TITLE = 'VLA hub';
  const titleState = { loading: false, flag: null, flagTimer: null, timer: null };
  function setTitle() {
    const t = titleState;
    document.title = t.flag ? t.flag + ' - ' + BASE_TITLE : (t.loading ? 'Loading ' + (t.mmss || '') + ' - ' + BASE_TITLE : BASE_TITLE);
  }
  function clearFlag() { clearTimeout(titleState.flagTimer); if (titleState.flag) { titleState.flag = null; setTitle(); } }
  VH.titleFeed = function (srv) {
    const t = titleState;
    if (!srv || typeof srv !== 'object') return;
    if (srv.state === 'loading') {
      const sec = Math.max(0, Math.floor(VH.isNum(srv.elapsed_s) ? srv.elapsed_s : 0));
      t.loading = true; t.flag = null; clearTimeout(t.flagTimer);
      t.mmss = Math.floor(sec / 60) + ':' + String(sec % 60).padStart(2, '0');
    } else {
      if (t.loading && (srv.state === 'ready' || srv.state === 'failed')) {                  // a load that was cancelled (idle) or taken over (foreign) says nothing
        t.flag = srv.state === 'ready' ? 'Model ready' : 'Load failed';
        if (!document.hidden && (typeof document.hasFocus !== 'function' || document.hasFocus())) { clearTimeout(t.flagTimer); t.flagTimer = setTimeout(clearFlag, 10000); }
      }
      t.loading = false;
    }
    setTitle();
  };
  document.addEventListener('visibilitychange', () => { if (!document.hidden) clearFlag(); });
  window.addEventListener('focus', clearFlag);
  async function pollTitle() {
    clearTimeout(titleState.timer);
    const r = await VH.get('/api/model_server');
    if (r.ok) VH.titleFeed(r.data);
    titleState.timer = setTimeout(pollTitle, titleState.loading ? 2000 : 10000);
  }

  // ------------------------------------------------------------------ router
  let cleanups = [], container = null, routeToken = 0;
  function parseHash() {
    const raw = (location.hash || '').replace(/^#/, '') || '/datasets';
    const q = raw.indexOf('?');
    const path = q >= 0 ? raw.slice(0, q) : raw;
    const query = {};
    if (q >= 0) new URLSearchParams(raw.slice(q + 1)).forEach((v, k) => { query[k] = v; });
    let parts = path.split('/').filter(Boolean).map((p) => decodeURIComponent(p));
    let name = parts[0] || 'datasets';
    parts = parts.slice(1);
    if (name === 'datasets' && parts.length) name = 'dataset';                       // #/datasets/<id> is the dataset page too
    // ids contain '/': a hand-typed #/dataset/a/b works like the encoded #/dataset/a%2Fb
    if (name === 'dataset' || name === 'model' || name === 'run') parts = [parts.join('/')];
    else if (name === 'episode' && parts.length > 2) parts = [parts.slice(0, -1).join('/'), parts[parts.length - 1]];
    return { name, parts, query };
  }
  function leave() {
    for (const fn of cleanups.splice(0)) { try { fn(); } catch (e) { /* ignore */ } }
    for (const p of VH.plotRegistry || []) { try { p.destroy(); } catch (e) { /* ignore */ } }
    VH.plotRegistry = [];
  }
  async function route() {
    leave();
    const token = ++routeToken;
    const view = $('view');
    if (container && container.parentNode === view) view.removeChild(container);     // a slow old page keeps writing into its own detached node
    container = h('div', { class: 'page' });
    view.appendChild(container);
    let r;
    try { r = parseHash(); } catch (e) { r = { name: '?', parts: [], query: {} }; }
    container.setAttribute('data-page', r.name);          // lets the stylesheet treat the Robot page apart from the catalog pages
    renderNav(NAV_OF[r.name] || r.name);
    renderCrumb(r);
    syncShell();
    const page = VH.pages[r.name];
    if (!page) { container.appendChild(VH.notice('Unknown page "' + r.name + '".', 'bad')); container.appendChild(h('p', null, VH.link('Go to the datasets', '#/datasets'))); return; }
    const ctx = { view: container, parts: r.parts, query: r.query, rerender: () => { if (token === routeToken) route(); },
      onLeave: (fn) => cleanups.push(fn), get gone() { return token !== routeToken; } };
    const pending = h('div', { class: 'muted page-loading', role: 'status' }, 'Loading...');          // no blank page while the page waits for its data
    if (!page.ownLoading) container.appendChild(pending);
    try { await page.render(ctx); }
    catch (e) { for (const c of container.children.slice()) if (/\bskel\b/.test(c.className || '')) container.removeChild(c); container.appendChild(VH.notice('This page failed to render: ' + (e && e.message ? e.message : e), 'bad')); if (window.console) console.error(e); }
    if (pending.parentNode) pending.parentNode.removeChild(pending);
    if (token === routeToken) { try { view.scrollTop = 0; } catch (e) { /* ignore */ } }
  }
  window.addEventListener('hashchange', route);

  // ------------------------------------------------------------------ refresh
  $('refresh').addEventListener('click', async () => {
    const a = await VH.busy($('refresh'), VH.action('refresh'));
    VH.invalidate();
    VH.flash(a.ok ? 'Catalog refreshed.' : 'Refresh failed: ' + a.message);
    await renderStatus();
    route();
  });

  // ------------------------------------------------------------------ start
  (async function start() {
    renderNav('datasets');
    renderCrumb({ name: 'datasets', parts: [], query: {} });
    VH.plotRegistry = [];
    await VH.session();
    VH.ensurePage();                                            // the robot page waits for it itself
    renderStatus();
    pollJobs();
    pollTitle();
    route();
  })();
})();
