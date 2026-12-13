/* VLA hub: shared helpers.  Plain JS, no dependencies, works offline.
   Every string that comes from disk is inserted with textContent / text nodes (h() never uses innerHTML). */
(function () {
  'use strict';
  const VH = (window.VH = window.VH || {});
  VH.pages = {};            // route name -> { render(ctx) -> optional cleanup function }
  VH.navItems = [];         // [{ name, label }]  (a future Robot page pushes its entry here)
  VH.slotProviders = {};    // slot name -> [fn(ctx) -> Node]  (future "Replay on robot" buttons)
  VH.cache = {};
  VH.jobListeners = new Set();

  // ------------------------------------------------------------------ text size (A- / A+): applied first, so the page does not jump after load
  VH.TEXT_STEPS = [0.85, 1, 1.15, 1.3, 1.5];
  VH.TEXT_SCALE_KEY = 'vla_hub_text_scale';
  VH.parseTextScale = function (raw) { return raw != null && VH.TEXT_STEPS.map(String).includes(String(raw)) ? Number(raw) : 1; };   // anything that is not a step is ignored
  VH.textScale = 1;
  VH.applyTextScale = function (scale) {
    VH.textScale = scale;
    try { document.documentElement.style.setProperty('--text-scale', String(scale)); } catch (e) { /* no root element: nothing to scale */ }
    const small = document.getElementById('text-smaller'), large = document.getElementById('text-larger');
    const i = VH.TEXT_STEPS.indexOf(scale), pct = Math.round(scale * 100) + ' %';
    if (small) { small.disabled = i <= 0; small.title = 'Smaller text (now ' + pct + ')'; }
    if (large) { large.disabled = i >= VH.TEXT_STEPS.length - 1; large.title = 'Larger text (now ' + pct + ')'; }
  };
  VH.stepTextScale = function (dir) {
    const i = VH.TEXT_STEPS.indexOf(VH.textScale) + dir;
    if (i < 0 || i >= VH.TEXT_STEPS.length) return;
    VH.applyTextScale(VH.TEXT_STEPS[i]);
    try { window.localStorage.setItem(VH.TEXT_SCALE_KEY, String(VH.textScale)); } catch (e) { /* the size just is not kept */ }
  };
  (function () {
    let raw = null;
    try { raw = window.localStorage.getItem(VH.TEXT_SCALE_KEY); } catch (e) { /* storage blocked: default size */ }
    VH.applyTextScale(VH.parseTextScale(raw));
    const small = document.getElementById('text-smaller'), large = document.getElementById('text-larger');
    if (small) small.addEventListener('click', () => VH.stepTextScale(-1));
    if (large) large.addEventListener('click', () => VH.stepTextScale(1));
  })();

  // ------------------------------------------------------------------ DOM builder (text only)
  function append(el, kids) {
    for (const k of kids) {
      if (k == null || k === false || k === true) continue;
      if (Array.isArray(k)) append(el, k);
      else if (typeof k === 'object') el.appendChild(k);
      else if (typeof k === 'number' && !isFinite(k)) el.appendChild(document.createTextNode('-'));        // NaN / Infinity are never printed
      else if (k === 'undefined' || k === 'NaN' || k === 'null') el.appendChild(document.createTextNode('-'));
      else el.appendChild(document.createTextNode(String(k)));
    }
  }
  const PROPS = new Set(['value', 'checked', 'disabled', 'selected', 'hidden', 'muted', 'controls', 'multiple', 'readOnly']);
  function h(tag, attrs, ...kids) {
    const el = document.createElement(tag);
    if (attrs) {
      for (const k of Object.keys(attrs)) {
        const v = attrs[k];
        if (v == null || v === false) { if (PROPS.has(k) && v === false) el[k] = false; continue; }
        if (k === 'class') el.className = v;
        else if (k === 'text') el.textContent = String(v);
        else if (k === 'dataset') Object.assign(el.dataset, v);
        else if (k.length > 2 && k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
        else if (PROPS.has(k)) el[k] = v;
        else el.setAttribute(k, String(v));
      }
    }
    append(el, kids);
    return el;
  }
  function clear(el) { while (el.firstChild) el.removeChild(el.firstChild); return el; }
  function setChildren(el, ...kids) { clear(el); append(el, kids); return el; }
  VH.h = h; VH.clear = clear; VH.setChildren = setChildren;

  // ---------------------------------------------------------------- folds and help markers (2026-11-19 UI declutter)
  // VH.fold(key, summary, kids, opts): a native <details> whose open/closed state survives re-renders and reloads of this tab
  // (kept per key in memory and in sessionStorage).  opts: { open: default state, id, class, summaryId }.
  const FOLD_KEY = 'vla_hub_folds';
  let foldState = null;
  function folds() {
    if (foldState) return foldState;
    foldState = {};
    try { const raw = window.sessionStorage && window.sessionStorage.getItem(FOLD_KEY); if (raw) foldState = JSON.parse(raw) || {}; } catch (e) { foldState = {}; }
    return foldState;
  }
  VH.foldOpen = function (key, dflt) { const s = folds(); return Object.prototype.hasOwnProperty.call(s, key) ? !!s[key] : !!dflt; };
  VH.setFoldOpen = function (key, open) {
    folds()[key] = !!open;
    try { if (window.sessionStorage) window.sessionStorage.setItem(FOLD_KEY, JSON.stringify(foldState)); } catch (e) { /* storage blocked: memory only */ }
  };
  VH.fold = function (key, summary, kids, opts) {
    const o = opts || {};
    const sum = h('summary', { id: o.summaryId || null }, summary);
    const d = h('details', { class: 'fold' + (o.class ? ' ' + o.class : ''), id: o.id || null, dataset: { fold: key } }, sum, kids);
    d.open = VH.foldOpen(key, o.open);
    d.addEventListener('toggle', () => VH.setFoldOpen(key, d.open));
    return d;
  };
  // VH.help(text): a small "(?)" disclosure.  Enter, Space or a tap toggles a small visible popover with the text; Escape or losing the focus closes it.
  // The text is also its tooltip (title) and accessible name (aria-label).  The listeners sit on the element itself (none on the document, nothing to
  // clean up when the page changes); the popover node exists only while it is open.  el.setHelp(text) replaces the text.
  VH.help = function (text) {
    const el = h('span', { class: 'help', tabindex: '0', role: 'button', 'aria-expanded': 'false', title: text, 'aria-label': text }, '?');
    let pop = null;
    const close = () => { if (pop) { el.removeChild(pop); pop = null; } el.setAttribute('aria-expanded', 'false'); el.className = 'help'; };
    const open = () => {
      pop = h('span', { class: 'help-pop', role: 'tooltip' }, el.getAttribute('aria-label') || '');
      el.appendChild(pop); el.setAttribute('aria-expanded', 'true'); el.className = 'help open';
    };
    const toggle = () => (pop ? close() : open());
    el.addEventListener('click', toggle);
    el.addEventListener('keydown', (ev) => {
      if (ev.key === 'Enter' || ev.key === ' ' || ev.key === 'Spacebar') { if (ev.preventDefault) ev.preventDefault(); toggle(); }
      else if (ev.key === 'Escape' && pop) { if (ev.stopPropagation) ev.stopPropagation(); close(); }
    });
    el.addEventListener('blur', close);
    el.setHelp = (t) => { el.setAttribute('title', t); el.setAttribute('aria-label', t); if (pop) pop.textContent = t; };
    return el;
  };

  // ------------------------------------------------------------------ formatting
  const DASH = '-';
  const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  function isNum(v) { return typeof v === 'number' && isFinite(v); }
  function num(v, d, unit) { return isNum(v) ? v.toFixed(d == null ? 2 : d) + (unit || '') : DASH; }
  function any(v) { return (v == null || v === '') ? DASH : String(v); }
  function short(s, n) { s = String(s == null ? '' : s).replace(/\s+/g, ' ').trim(); return s.length <= n ? s : s.slice(0, n - 1) + '…'; }
  function dur(s) {
    if (!isNum(s)) return DASH;
    if (s < 90) return s.toFixed(s < 10 ? 1 : 0) + ' s';
    const m = Math.floor(s / 60), r = Math.round(s - m * 60);
    return m < 90 ? m + ' min ' + r + ' s' : (s / 3600).toFixed(1) + ' h';
  }
  function bytes(n) {
    if (!isNum(n)) return DASH;
    const u = ['B', 'KB', 'MB', 'GB', 'TB'];
    let i = 0;
    while (n >= 1024 && i < u.length - 1) { n /= 1024; i++; }
    return (i === 0 ? n.toFixed(0) : n.toFixed(n < 10 ? 2 : 1)) + ' ' + u[i];
  }
  function when(iso) { return iso ? String(iso).replace('T', ' ').slice(0, 16) : DASH; }
  // one short line: "16 Nov 20:58" (the year is added only when it is not this year); the stamp is local time already, so nothing is converted
  function whenShort(iso) {
    const m = /^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2})/.exec(String(iso || ''));
    if (!m) return DASH;
    const mon = MONTHS[parseInt(m[2], 10) - 1];
    if (!mon) return DASH;
    return parseInt(m[3], 10) + ' ' + mon + (parseInt(m[1], 10) !== new Date().getFullYear() ? ' ' + m[1] : '') + ' ' + m[4] + ':' + m[5];
  }
  function pct(v, d) { return isNum(v) ? (v * 100).toFixed(d == null ? 0 : d) + ' %' : DASH; }
  function ratioClass(v) { return !isNum(v) ? '' : (v < 1 ? 'good' : (v <= 1.5 ? 'warn' : 'bad')); }
  function ratioNode(v) { return h('span', { class: 'ratio ' + ratioClass(v) }, num(v, 2)); }
  function chip(text, cls, title) { return h('span', { class: 'chip ' + (cls || 'unk'), title: title || null }, text); }
  function notice(text, cls) { return h('div', { class: 'notice ' + (cls || '') }, text); }
  function empty(text) { return h('div', { class: 'empty' }, text); }
  function shortArm(a) { return a ? String(a).replace(/^arm_/, '') : DASH; }
  Object.assign(VH, { isNum, num, any, short, dur, bytes, when, whenShort, pct, ratioClass, ratioNode, chip, notice, empty, shortArm, DASH });

  // ------------------------------------------------------------------ routes / links
  const enc = encodeURIComponent;
  VH.enc = enc;
  VH.link = (text, hash, attrs) => h('a', Object.assign({ href: hash }, attrs || {}), text);
  VH.datasetLink = (id) => VH.link(id, '#/dataset/' + enc(id));
  VH.modelLink = (id, text) => VH.link(text || id, '#/model/' + enc(id));
  VH.runLink = (id, text) => VH.link(text || id, '#/run/' + enc(id));
  VH.episodeLink = (id, n, text) => VH.link(text || ('episode ' + n), '#/episode/' + enc(id) + '/' + n);

  // ------------------------------------------------------------------ token, api, session
  const TOKEN_KEY = 'vla_hub_token';
  let token = '';
  try {
    const url = new URL(window.location.href);
    const t = url.searchParams.get('token');
    if (t) {
      sessionStorage.setItem(TOKEN_KEY, t);
      url.searchParams.delete('token');
      history.replaceState(null, '', url.pathname + (url.search || '') + url.hash);   // the token leaves the address bar
    }
    token = sessionStorage.getItem(TOKEN_KEY) || '';
  } catch (e) { /* storage blocked: the server answers 401 and the page says so */ }
  // The page id is issued by the server (POST /api/robot/page) and kept in this JS variable ONLY (no storage): a reload or a
  // duplicated tab is a new page with a new id and is read-only until it takes control of the robot page again.
  VH.pageId = '';
  let pagePromise = null;
  VH.ensurePage = function () {
    if (VH.pageId) return Promise.resolve(VH.pageId);
    if (!pagePromise) pagePromise = api('POST', '/api/robot/page', {}).then((r) => {
      pagePromise = null;
      if (r.ok && r.data && typeof r.data.page_id === 'string') VH.pageId = r.data.page_id;
      return VH.pageId;
    });
    return pagePromise;
  };
  // was this page loaded again in the same tab (reload / duplicate)?  Only used for the hint "take control again".
  VH.reloaded = false;
  try {
    const nav = (typeof performance !== 'undefined' && performance.getEntriesByType) ? performance.getEntriesByType('navigation')[0] : null;
    VH.reloaded = !!((nav && (nav.type === 'reload' || nav.type === 'back_forward')) || sessionStorage.getItem('vla_hub_loaded_before'));
    sessionStorage.setItem('vla_hub_loaded_before', '1');
  } catch (e) { /* storage blocked: no hint */ }
  // "REAL ROBOT" marker in the header: keys 'job' (a real job is active) and 'page' (the robot page shows the real target)
  VH.realFlags = { job: false, page: false, script: false, strong: false };
  VH.updateRealBadge = function () {
    const el = document.getElementById('real-badge');
    if (!el) return;
    const f = VH.realFlags;
    el.hidden = !(f.job || f.page || f.script);
    el.className = 'chip realbadge' + (f.job || f.strong ? ' strong' : '');
    // only the Terminal form's target selection drives it: say so (it is a selection, not a running or enabled real motion)
    el.textContent = f.job ? 'REAL ROBOT - MOVING' : (f.strong ? 'REAL ROBOT - ENABLED' : (f.page ? 'REAL ROBOT' : 'TERMINAL TARGET: REAL'));
  };
  // The ONE Software stop lives in the top bar (#global-stop).  Its visibility and caption come from one function, used by the jobs
  // poll (app.js) and by the Robot page (robot.js), so both always agree.  NOT an emergency stop.
  VH.REAL_STOP_TEXT = 'Software stop: cancels the motion this page started. It is not an emergency stop. Keep a hand on the E-STOP.';
  VH.stopCaption = function (moving, real, target, kind) {
    if (moving && real) return VH.REAL_STOP_TEXT;
    return (moving ? (kind === 'script' ? 'Sends Ctrl+C to the running script on ' : (kind === 'policy' ? 'Stops the running model run on ' : 'Stops the running replay on ')) + (target || 'the robot') + '.' : 'No replay is running: cancels any trajectory goal on the mock arms.') + ' Not an emergency stop.';
  };
  // s = { visible, moving, real, target }.  The stop button is always in the top bar: "visible" now means "something can be stopped"
  // (enabled, red, with the caption); otherwise it is disabled and neutral grey.
  VH.IDLE_STOP_TITLE = 'Nothing is running that the hub can stop. Not an emergency stop.';
  VH.applyStop = function (s) {
    const g = document.getElementById('stop-group'), cap = document.getElementById('global-stop-cap'), btn = document.getElementById('global-stop');
    const active = !!s.visible;
    if (g) { g.hidden = false; g.dataset.active = active ? '1' : '0'; }
    if (btn) {
      btn.disabled = !active;
      btn.className = 'stopbtn' + (active ? '' : ' idle');
      btn.setAttribute('aria-disabled', active ? 'false' : 'true');
      if (active) btn.removeAttribute('title'); else btn.setAttribute('title', VH.IDLE_STOP_TITLE);
    }
    VH.realFlags.job = !!(s.moving && s.real);
    VH.updateRealBadge();
    if (cap) { cap.hidden = !active; cap.textContent = active ? VH.stopCaption(!!s.moving, !!s.real, s.target, s.kind) : ''; }
  };
  // What the Robot page itself reports about the job: { active, real, target } or null (page left).  While it says "active" the
  // jobs poll never hides the stop.  Called by robot.js in the same update in which the page first sees the job.
  VH.robotPageJob = null;
  VH.reportRobotJob = function (info) {
    const was = VH.robotPageJob;
    VH.robotPageJob = info && info.active ? { active: true, real: !!info.real, target: info.target || null, kind: info.kind || null } : null;
    const now = VH.robotPageJob;
    if (now) VH.applyStop({ visible: true, moving: true, real: now.real, target: now.target, kind: now.kind });
    const changed = !!was !== !!now || (now && was && (now.real !== was.real || now.target !== was.target || now.kind !== was.kind));
    if (changed && VH.pollJobsSoon) VH.pollJobsSoon();           // bring the rest of the header (job text) in line soon
  };
  VH.state = { failCount: 0, authBad: false };
  VH.onAuth = null;

  function qs(params) {
    if (!params) return '';
    const parts = [];
    for (const k of Object.keys(params)) if (params[k] != null) parts.push(enc(k) + '=' + enc(params[k]));
    return parts.length ? '?' + parts.join('&') : '';
  }
  VH.qs = qs;
  VH.mediaUrl = (route, params) => '/media/' + route + qs(params);

  async function rawApi(method, path, body) {
    const headers = { 'X-Token': token };
    if (VH.pageId) headers['X-Page-Id'] = VH.pageId;
    const opts = { method, headers, cache: 'no-store' };
    if (body !== undefined) { headers['Content-Type'] = 'application/json'; opts.body = JSON.stringify(body); }
    let resp;
    try { resp = await fetch(path, opts); }
    catch (e) { VH.state.failCount++; if (VH.onAuth) VH.onAuth(); return { ok: false, status: 0, message: 'request failed: ' + (e && e.message ? e.message : e) }; }
    VH.state.failCount = 0;
    if (resp.status === 401) VH.state.authBad = true; else if (resp.status < 400) VH.state.authBad = false;
    if (VH.onAuth) VH.onAuth();
    let data = null;
    try { data = await resp.json(); } catch (e) { /* not JSON */ }
    if (resp.status >= 400) {
      const msg = data && typeof data === 'object' && data.message ? data.message : 'HTTP ' + resp.status;
      return { ok: false, status: resp.status, message: msg, data };
    }
    return { ok: true, status: resp.status, data };
  }

  // ---------------------------------------------------------------- busy controls (2026-11-26): every button answers at once
  // A capture-phase listener records the control that was pressed.  A non-GET request that starts within 300 ms of the press makes that control busy
  // (class is-busy, aria-busy, disabled) until the request settles; VH.busy(el, promise) does the same for chains and late requests.
  // Stop / cancel / interrupt controls (data-no-busy, or a label that says stop / cancel / interrupt / abort / Ctrl+C) show the spinner but stay enabled:
  // a second press still sends.  A press on any other busy control is swallowed: no second request.
  const PRESS_MS = 300, BAR_MS = 400;
  const BG_PATHS = ['/api/session', '/api/robot/page'];            // posts that the pages send on their own
  let pressed = null;                                              // { el, t }
  let barTimer = null, barCount = 0;                               // press-started requests still running after BAR_MS show the activity bar
  const busyState = new Map();                                     // el -> { n, prevDisabled, keep }
  function isControl(el) {
    if (!el || el.nodeType !== 1) return false;
    const tag = String(el.tagName || '').toUpperCase();
    if (tag === 'BUTTON') return true;
    if (tag === 'A') return /(^|\s)btnlink(\s|$)/.test(String(el.className || ''));
    if (tag === 'INPUT') return String((el.getAttribute && el.getAttribute('type')) || el.type || '').toLowerCase() === 'submit';
    return false;
  }
  function controlOf(node) { for (let e = node; e; e = e.parentNode) if (isControl(e)) return e; return null; }
  const NO_BUSY_TEXT = /\b(stop|cancel|interrupt|abort)\b|ctrl\s*\+\s*c/i;
  function noBusy(el) {
    if (el.getAttribute && el.getAttribute('data-no-busy') !== null) return true;
    if (el.dataset && Object.prototype.hasOwnProperty.call(el.dataset, 'noBusy')) return true;
    return NO_BUSY_TEXT.test(String(el.textContent || '')) || /(^|[-_])(stop|cancel|abort)([-_]|$)/i.test(String((el.getAttribute && el.getAttribute('id')) || ''));
  }
  VH.isNoBusy = noBusy;
  function addClass(el, c) { const cur = String(el.className || ''); if (!(' ' + cur + ' ').includes(' ' + c + ' ')) el.className = cur ? cur + ' ' + c : c; }
  function dropClass(el, c) { el.className = String(el.className || '').split(/\s+/).filter((x) => x && x !== c).join(' '); }
  function onPress(ev) {
    const el = controlOf(ev.target);
    if (!el) return;
    if (ev.type === 'click' && busyState.has(el) && !noBusy(el)) {      // a second press on a busy control does nothing
      if (ev.preventDefault) ev.preventDefault();
      if (ev.stopImmediatePropagation) ev.stopImmediatePropagation();
      if (ev.stopPropagation) ev.stopPropagation();
      ev.vhSwallowed = true;
      return;
    }
    pressed = { el, t: Date.now(), prev: !!el.disabled };         // the disabled value BEFORE the page's own handler touches it
  }
  document.addEventListener('click', onPress, true);
  document.addEventListener('submit', onPress, true);
  for (const t of ['input', 'change', 'keydown']) document.addEventListener(t, () => { pressed = null; }, true);          // a later input is not part of the press: a request it starts is not linked to the old button
  function barSet(on) {
    const bar = document.getElementById('activity-bar');
    if (bar) bar.hidden = !on;
  }
  function barStart() {
    barCount++;
    if (barCount === 1 && barTimer == null) barTimer = setTimeout(() => { barTimer = null; if (barCount > 0) barSet(true); }, BAR_MS);
  }
  function barEnd() {
    if (barCount > 0) barCount--;
    if (barCount === 0) { if (barTimer != null) { clearTimeout(barTimer); barTimer = null; } barSet(false); }
  }
  function busyOn(el, prev) {
    let st = busyState.get(el);
    if (st) { st.n++; return; }
    st = { n: 1, prevDisabled: prev == null ? !!el.disabled : prev, keep: noBusy(el) };
    busyState.set(el, st);
    addClass(el, 'is-busy');
    el.setAttribute('aria-busy', 'true');
    if (!st.keep) el.disabled = true;
  }
  function busyOff(el) {
    const st = busyState.get(el);
    if (!st) return;
    if (--st.n > 0) return;
    busyState.delete(el);
    dropClass(el, 'is-busy');
    el.removeAttribute('aria-busy');
    if (!st.keep) el.disabled = st.prevDisabled;
  }
  VH.isBusy = (el) => busyState.has(el);
  // VH.busy(el, promiseOrFn): the control is busy until the promise (the whole chain) settles; returns that promise.
  VH.busy = function (el, work) {
    let p;
    try { p = typeof work === 'function' ? work() : work; } catch (e) { p = Promise.reject(e); }
    p = Promise.resolve(p);
    if (!el) return p;
    busyOn(el); barStart();
    const done = () => { busyOff(el); barEnd(); };
    p.then(done, done);
    return p;
  };
  async function api(method, path, body) {
    let el = null, prev;
    if (method !== 'GET' && pressed && Date.now() - pressed.t <= PRESS_MS && !BG_PATHS.includes(String(path).split('?')[0])) { el = pressed.el; prev = pressed.prev; }
    if (!el) return rawApi(method, path, body);
    busyOn(el, prev); barStart();
    try { return await rawApi(method, path, body); }
    finally { busyOff(el); barEnd(); }
  }
  VH.api = api;
  VH.get = (path, params) => api('GET', path + qs(params));
  VH.post = (path, body) => api('POST', path, body);
  VH.action = (name, args) => api('POST', '/api/action', Object.assign({ action: name }, args || {}));

  // The media cookie (separate secret) is what <video>/<img> send; it is obtained with the token once per page load.
  let sessionPromise = null;
  VH.session = function () {
    if (!sessionPromise) sessionPromise = api('POST', '/api/session', {}).then((r) => { if (!r.ok) sessionPromise = null; return r; });
    return sessionPromise;
  };

  // cached list loaders (Refresh clears them)
  VH.load = async function (name, path, params) {
    const key = name + qs(params);
    if (!VH.cache[key]) VH.cache[key] = api('GET', path + qs(params)).then((r) => { if (!r.ok) delete VH.cache[key]; return r; });
    return VH.cache[key];
  };
  VH.loadDatasets = () => VH.load('datasets', '/api/datasets');
  VH.loadModels = () => VH.load('models', '/api/models');
  VH.loadRuns = () => VH.load('runs', '/api/runs');
  VH.loadReports = () => VH.load('reports', '/api/reports');
  VH.loadOverview = () => VH.load('overview', '/api/overview');
  VH.invalidate = () => { VH.cache = {}; };

  // the one inference server (GET /api/model_server): short-lived cache so a page with many model cards asks once
  let srvCache = null;
  VH.modelServerState = function (maxAgeMs) {
    const t = Date.now();
    if (srvCache && t - srvCache.t < (maxAgeMs == null ? 3000 : maxAgeMs)) return srvCache.p;
    const p = api('GET', '/api/model_server');
    srvCache = { t, p };
    return p;
  };
  VH.modelServerForget = () => { srvCache = null; };
  // "loaded" / "loading" tag of a model: empty until the server answers, and empty for every model but the one the server holds
  // compact = a small coloured dot with the words in its title (the Models list: the width of the Run column must not depend on the tag)
  VH.modelLoadedTag = function (modelId, compact) {
    const el = h('span', { class: 'loadedtag', dataset: { loadedTag: modelId } });
    const dot = (word, cls, title) => { el.appendChild(h('span', { class: 'tagdot ' + cls, tabindex: '0', title: word + ': ' + title, 'aria-label': word + ': ' + title })); };
    VH.modelServerState().then((r) => {
      if (!r.ok || !r.data || r.data.model !== modelId) return;
      if (compact) {
        if (r.data.state === 'ready') dot(r.data.stub ? 'loaded (stub)' : 'loaded', 'ok', 'an inference server for this model is loaded');
        else if (r.data.state === 'loading') dot('loading', 'run', 'the inference server for this model is loading');
        else if (r.data.state === 'failed') dot('failed', 'bad', 'the inference server for this model failed to load' + (r.data.reason ? ': ' + r.data.reason : ''));
        return;
      }
      if (r.data.state === 'ready') el.appendChild(VH.chip(r.data.stub ? 'loaded (stub)' : 'loaded', 'ok', 'An inference server for this model is loaded'));
      else if (r.data.state === 'loading') el.appendChild(VH.chip('loading', 'run', 'The inference server for this model is loading'));
      else if (r.data.state === 'failed') el.appendChild(VH.chip('failed', 'bad', 'The inference server for this model failed to load' + (r.data.reason ? ': ' + r.data.reason : '')));
    });
    return el;
  };

  // "Set up run" control of a model: opens the Robot page for it (inference server, terminal script, mock client); nothing starts by the click
  VH.RUN_HINT = 'Opens the Robot page for this model; nothing starts';
  VH.RUN_CONTENTS = 'Inference server, terminal script, mock client';
  VH.modelRunButton = (modelId, primary) => h('a', { class: 'btnlink' + (primary ? ' primary' : ''), href: '#/robot?model=' + VH.enc(modelId), dataset: { run: modelId },
    title: VH.RUN_HINT }, 'Set up run ›');
  VH.errorBox = (r, what) => h('div', { class: 'notice bad', role: 'alert' }, (what ? what + ': ' : '') + (r && r.message ? r.message : 'failed'));
  VH.loadingBox = (text) => h('div', { class: 'muted' }, text || 'Loading...');
  // Loading keeps the geometry of the finished page: quiet static blocks (no shimmer) that only show after ~150 ms, so a fast load does not flash;
  // the region says aria-busy and carries ONE polite status text.  kind: 'list' | 'dataset' | 'episode'.
  VH.skeleton = function (kind, text) {
    const blk = (cls) => h('div', { class: 'skel-block ' + (cls || '') });
    const lines = (n, cls) => Array.from({ length: n }, () => blk(cls || 'skel-line'));
    let kids;
    if (kind === 'episode') {
      kids = [h('div', { class: 'skel-row' }, blk('skel-title'), blk('skel-btns')), blk('skel-text'), h('div', { class: 'skel-wells' }, blk('skel-well'), blk('skel-well'), blk('skel-well')),
        h('div', { class: 'skel-panel' }, blk('skel-ctl'), blk('skel-scrub'), blk('skel-ctl'), blk('skel-plot'))];
    } else if (kind === 'dataset') {
      kids = [blk('skel-title'), blk('skel-text'), blk('skel-strip'), h('div', { class: 'skel-cols' }, h('div', null, lines(8)), h('div', null, blk('skel-card'), blk('skel-card')))];
    } else kids = [h('div', { class: 'skel-row' }, blk('skel-title')), h('div', { class: 'skel-row' }, blk('skel-field'), blk('skel-sel'), blk('skel-sel')), h('div', { class: 'skel-table' }, lines(9))];
    const el = h('div', { class: 'skel skel-' + kind, 'aria-busy': 'true' }, kids, h('p', { class: 'muted skel-status', role: 'status' }, text || 'Loading...'));
    setTimeout(() => el.setAttribute('data-show', '1'), 150);
    return el;
  };
  // a failed read: the error, and a read-only Retry that only reads again
  VH.failBox = (ctx, r, what) => h('div', { class: 'failbox' }, VH.errorBox(r, what), h('p', null, h('button', { type: 'button', class: 'small', id: 'retry-read', onclick: () => ctx.rerender() }, 'Retry')));

  // jobs
  VH.onJobs = (fn) => { VH.jobListeners.add(fn); return () => VH.jobListeners.delete(fn); };
  VH.jobFor = (jobs, kind) => (jobs || []).find((j) => j.kind === kind) || null;
  VH.describeJob = function (j) {
    if (!j || j.state === 'idle') return null;
    const base = (j.label || j.kind) + ': ' + j.state + (j.state === 'running' ? '...' : '');
    return j.state === 'running' ? base : base + (j.message ? ' (' + j.message + ')' : '');
  };

  // ------------------------------------------------------------------ slots for later pages (robot replay buttons)
  VH.slot = function (name, ctx) {
    const box = h('div', { class: 'robot-slot', dataset: { slot: name } });
    for (const fn of VH.slotProviders[name] || []) {
      try { const n = fn(ctx || {}); if (n) box.appendChild(n); } catch (e) { /* a provider must not break the page */ }
    }
    return box;
  };

  // ------------------------------------------------------------------ filter bar and sortable table
  VH.filterBar = function (fields, onChange) {
    const els = {};
    const root = h('div', { class: 'filters' });
    for (const f of fields) {
      let input;
      if (f.type === 'select') {
        input = h('select', { id: 'f-' + f.id }, (f.options || []).map((o) => h('option', { value: o.value }, o.label)));
        input.value = f.value == null ? '' : f.value;
      } else {
        input = h('input', { id: 'f-' + f.id, type: f.type || 'text', placeholder: f.placeholder || '' });
        if (f.value) input.value = f.value;
      }
      input.addEventListener(f.type === 'select' || f.type === 'date' ? 'change' : 'input', () => onChange(values()));
      els[f.id] = input;
      root.appendChild(h('label', null, f.label, input));
    }
    function values() { const o = {}; for (const k of Object.keys(els)) o[k] = els[k].value; return o; }
    return { el: root, values, set(id, v) { if (els[id]) els[id].value = v; }, focus(id) { if (els[id]) els[id].focus(); } };
  };

  /* columns: [{ key, label, value(row) -> sortable primitive, cell(row) -> Node|string (default value), cls, num, firstDir (-1 = the first click sorts descending),
                  more: true = shown only while "More columns" is on, keep: true = a key column that never wraps (nowrap, min-width) }]
     cfg.showMore (default true: a table without `more` columns is unchanged), cfg.pageSize (0 = no paging), cfg.noun ("runs": "12 runs match"), cfg.pagerId.
     Filtering and sorting always happen on ALL rows; only then is the page cut out. */
  VH.dataTable = function (cfg) {
    const cols = cfg.columns;
    let rows = cfg.rows || [];
    let sort = cfg.sort ? { key: cfg.sort.key, dir: cfg.sort.dir || 1 } : null;
    let showMore = cfg.showMore !== false;
    let page = 0;
    const pageSize = cfg.pageSize > 0 ? cfg.pageSize : 0;
    const table = h('table', { class: 'data' });
    const thead = h('thead'), tbody = h('tbody');
    table.appendChild(thead); table.appendChild(tbody);
    const wrap = h('div', { class: 'tablewrap' }, table);
    const ths = {};
    const isHidden = (c) => !!(c.more && !showMore);
    // a `more` column is always built; while "More columns" is off its header and cells are hidden (the table is never rebuilt by the toggle)
    const hr = h('tr');
    for (const c of cols) {
      const th = h('th', { class: (c.num ? 'num ' : '') + (c.keep ? 'keep ' : '') + (c.headCls ? c.headCls + ' ' : '') + (c.sortable === false ? '' : 'sortable'), scope: 'col', title: c.title || null, hidden: isHidden(c) }, c.label);
      if (c.sortable !== false) th.addEventListener('click', () => { sort = sort && sort.key === c.key ? { key: c.key, dir: -sort.dir } : { key: c.key, dir: c.firstDir || 1 }; page = 0; render(); if (cfg.onSort) cfg.onSort({ key: sort.key, dir: sort.dir }); });
      ths[c.key] = th; hr.appendChild(th);
    }
    thead.appendChild(hr);
    // paging bar (only with cfg.pageSize): "N runs match", Prev / Next, "Page x of y"
    const pager = h('div', { class: 'pager', id: cfg.pagerId || null });
    const pager2 = h('div', { class: 'pager pager-bottom', id: cfg.pagerId ? cfg.pagerId + '-bottom' : null });          // the same pager again, for the bottom of the table
    function drawPager(total, pages) {
      if (!pageSize) return;
      for (const el of [pager, pager2]) drawPagerInto(el, total, pages);
    }
    function drawPagerInto(el, total, pages) {
      const noun = cfg.noun || 'rows';
      const one = total === 1 ? noun.replace(/s$/, '') : noun;
      const kids = [h('span', { class: 'pager-count', dataset: { pagerCount: String(total) } }, total + ' ' + one + (total === 1 ? ' matches' : ' match'))];
      if (pages > 1) {
        const prev = h('button', { type: 'button', class: 'small', dataset: { pager: 'prev' }, disabled: page <= 0, 'aria-label': 'Previous page' }, '‹ Prev');
        const next = h('button', { type: 'button', class: 'small', dataset: { pager: 'next' }, disabled: page >= pages - 1, 'aria-label': 'Next page' }, 'Next ›');
        prev.addEventListener('click', () => { if (page > 0) { page--; render(); } });
        next.addEventListener('click', () => { if (page < pages - 1) { page++; render(); } });
        kids.push(prev, h('span', { class: 'pager-page', dataset: { pagerPage: String(page + 1) } }, 'Page ' + (page + 1) + ' of ' + pages), next);
      }
      setChildren(el, ...kids);
    }
    function cmp(a, b) {
      const an = a == null || (typeof a === 'number' && !isFinite(a)), bn = b == null || (typeof b === 'number' && !isFinite(b));
      if (an || bn) return an && bn ? 0 : (an ? 1 : -1);          // empty values always last
      if (typeof a === 'number' && typeof b === 'number') return a - b;
      return String(a).localeCompare(String(b), undefined, { numeric: true });
    }
    function render() {
      let list = rows.slice();
      if (sort) {
        const col = cols.find((c) => c.key === sort.key);
        if (col) {
          const val = col.value || ((r) => r[col.key]);
          const keyed = list.map((r) => [val(r), r]);
          keyed.sort((x, y) => {
            const ex = x[0] == null || (typeof x[0] === 'number' && !isFinite(x[0])), ey = y[0] == null || (typeof y[0] === 'number' && !isFinite(y[0]));
            if (ex || ey) return ex && ey ? 0 : (ex ? 1 : -1);
            return cmp(x[0], y[0]) * sort.dir;
          });
          list = keyed.map((k) => k[1]);
        }
      }
      table.className = 'data' + (showMore && cols.some((c) => c.more) ? ' more-on' : '');
      for (const c of cols) { ths[c.key].hidden = isHidden(c); ths[c.key].setAttribute('aria-sort', sort && sort.key === c.key ? (sort.dir > 0 ? 'ascending' : 'descending') : 'none'); }
      const total = list.length, pages = pageSize ? Math.max(1, Math.ceil(total / pageSize)) : 1;
      if (page >= pages) page = pages - 1;
      if (page < 0) page = 0;
      if (pageSize) list = list.slice(page * pageSize, (page + 1) * pageSize);
      drawPager(total, pages);
      clear(tbody);
      if (!list.length) {
        const td = h('td', { colspan: String(cols.filter((c) => !isHidden(c)).length), class: 'muted' }, cfg.emptyText || 'No rows.');
        tbody.appendChild(h('tr', null, td));
        return;
      }
      for (const r of list) {
        const tr = h('tr', { class: (cfg.onRow ? 'clickable ' : '') + ((cfg.rowClass && cfg.rowClass(r)) || '') });
        if (cfg.rowKey) tr.dataset.key = String(cfg.rowKey(r));
        for (const c of cols) {
          const v = c.cell ? c.cell(r) : (c.value ? c.value(r) : r[c.key]);
          const td = h('td', { class: (c.num ? 'num ' : '') + (c.keep ? 'keep ' : '') + (c.cls || ''), hidden: isHidden(c) });
          append(td, [v == null || v === '' ? DASH : v]);
          tr.appendChild(td);
        }
        if (cfg.onRow) tr.addEventListener('click', (ev) => { if (ev.target && ev.target.tagName === 'A') return; cfg.onRow(r); });
        tbody.appendChild(tr);
      }
    }
    render();
    return { el: wrap, pager, pager2, setRows(r) { rows = r; page = 0; render(); }, count: () => rows.length, setMore(v) { showMore = !!v; render(); }, page: () => page + 1,
      sortState: () => (sort ? { key: sort.key, dir: sort.dir } : null), rowEl: (key) => tbody.children.find ? tbody.children.find((tr) => tr.dataset && tr.dataset.key === String(key)) : Array.from(tbody.children).find((tr) => tr.dataset && tr.dataset.key === String(key)) };
  };

  // true while a key press belongs to something the user is typing into or operating: text fields, selects, editable content, dialogs
  VH.typingTarget = function (t) {
    t = t || {};
    const tag = String(t.tagName || '').toUpperCase();
    const type = String(t.type || (t.getAttribute && t.getAttribute('type')) || '').toLowerCase();
    if (t.isContentEditable || tag === 'TEXTAREA' || tag === 'SELECT') return true;
    if (tag === 'INPUT') return !['checkbox', 'radio', 'button', 'range', 'submit', 'reset'].includes(type);
    return typeof t.closest === 'function' && !!t.closest('dialog, [role="dialog"], [contenteditable="true"]');
  };
  // "More columns" toggle of a dataTable made with `more: true` columns; its state is remembered per key (VH.foldOpen), so a re-render keeps it.
  // Returns { btn, on }: create the table with showMore: on, then put btn next to it.
  VH.moreColumns = function (key, table, id) {
    const btn = h('button', { type: 'button', class: 'small toggle', id: id || null, title: 'Show or hide the other columns' }, 'More columns');
    const sync = () => { const on = VH.foldOpen(key, false); btn.setAttribute('aria-pressed', on ? 'true' : 'false'); if (table) table.setMore(on); };
    btn.addEventListener('click', () => { VH.setFoldOpen(key, !VH.foldOpen(key, false)); sync(); });
    btn.setAttribute('aria-pressed', VH.foldOpen(key, false) ? 'true' : 'false');
    return { btn, on: VH.foldOpen(key, false), bind(t) { table = t; sync(); } };
  };

  // key/value facts list; items: [[label, value(Node|string)]].  A row whose value is empty or "-" is not shown (2026-11-19 declutter);
  // opts.keepEmpty = true shows such a row with "-" as before.
  VH.facts = function (items, opts) {
    const keep = !!(opts && opts.keepEmpty);
    const dl = h('dl', { class: 'facts' });
    for (const [k, v] of items) {
      if (v === undefined) continue;
      const empty = v == null || v === '' || v === DASH || (typeof v === 'number' && !isFinite(v));
      if (empty && !keep) continue;
      dl.appendChild(h('dt', null, k));
      dl.appendChild(h('dd', null, empty ? DASH : v));
    }
    return dl;
  };

  // horizontal bar chart of ratios; items: [{label(Node|string), value, cls}]; the white line marks 1.0 (= holding still)
  VH.barChart = function (items, opts) {
    const o = Object.assign({ ref: 1 }, opts || {});
    const maxV = Math.max(o.max || 0, o.ref * 1.2, ...items.map((i) => (isNum(i.value) ? i.value : 0)));
    const box = h('div', { class: 'bars' });
    for (const it of items) {
      const w = Math.max(0, Math.min(100, (it.value / maxV) * 100));
      const track = h('div', { class: 'bartrack' }, h('div', { class: 'bar ' + (it.cls || ratioClass(it.value)), style: null }));
      track.firstChild.style.width = w + '%';
      const ref = h('div', { class: 'barref', title: 'holding still = ' + o.ref });
      ref.style.left = Math.min(100, (o.ref / maxV) * 100) + '%';
      track.appendChild(ref);
      box.appendChild(h('div', { class: 'barrow' }, h('div', null, it.label), track, h('div', { class: 'ratio ' + ratioClass(it.value) }, num(it.value, 2))));
    }
    return box;
  };

  // Plain UI wording for the job's checks (the job logs its own raw text; it stays as the tooltip)
  const CHECK_LABELS = { speed: 'Speed', joint_series: 'Recorded joint series', trajectory_limits: 'Smoothed path inside the joint limits', deviation: 'Deviation from the recording',
    dynamics: 'Velocity and acceleration', plan: 'Plan', env_ros_domain_id: 'ROS domain of the job', env_ros_localhost_only: 'ROS localhost-only of the job',
    target_allows_motion: 'Target allows motion', domain_not_real_for_mock: 'Mock target is not on the real robot\'s domain', hardware_components: 'Hardware components',
    action_server: 'Trajectory action server', joint_states_fresh: 'Live joint states' };
  function plainDetail(d) {
    return String(d == null ? '' : d)
      .replace(/--speed (\S+) \(cap [^)]*\)/g, 'speed $1x of the recording (more than 1x is not offered here)')
      .replace(/at --speed (\S+)/g, 'at speed $1x')
      .replace(/--speed (\S+)/g, 'speed $1x')
      .replace(/faster than recorded needs --allow-faster/g, 'faster than recorded is not offered here')
      .replace(/--allow-faster/g, 'the faster-than-recorded mode')
      .replace(/\(refuse > ([0-9.]+)\)/g, '(refused above $1 deg)').replace(/\(<= ([0-9.]+)\)/g, '(limit $1)')
      .replace(/URDF limits - ([0-9.]+) deg/g, 'joint limits with a $1 deg margin').replace(/inside the URDF limits/g, 'inside the joint limits').replace(/URDF/g, 'robot model')
      .replace(/--max-dev-deg/g, 'the deviation limit').replace(/--smooth-s/g, 'smoothing').replace(/--max-vel/g, 'the velocity limit').replace(/--[a-z][a-z-]*/g, (m) => m.slice(2).replace(/-/g, ' '));
  }
  VH.plainCheck = (c) => ({ label: CHECK_LABELS[c.name] || String(c.name || '').replace(/_/g, ' '), detail: plainDetail(c.detail), raw: (c.name || '') + ': ' + (c.detail || '') });

  // one goal (approach / replay) of a run record in words: planned vs executed time, tracking over the executed part, final error only when there is one
  VH.goalText = function (g) {
    if (!g || !Object.keys(g).length) return null;
    const planned = isNum(g.planned_duration_s) ? g.planned_duration_s : null;       // old records: duration_s is all there is
    const executed = isNum(g.executed_s) ? g.executed_s : (planned == null && isNum(g.duration_s) ? g.duration_s : null);
    const parts = [];
    if (executed != null && planned != null && executed < planned - 0.5) parts.push('ran ' + dur(executed) + ' of ' + dur(planned) + ' planned (stopped)');
    else if (executed != null) parts.push(dur(executed));
    else if (planned != null) parts.push('planned ' + dur(planned));
    if (isNum(g.worst_track_err_deg)) parts.push('worst tracking error ' + g.worst_track_err_deg.toFixed(2) + ' deg' + (executed != null && planned != null && executed < planned - 0.5 ? ' over the executed part' : ''));
    if (isNum(g.arrival_err_deg)) parts.push('arrival error ' + g.arrival_err_deg.toFixed(2) + ' deg');
    if (isNum(g.final_err_deg)) parts.push('final error ' + g.final_err_deg.toFixed(2) + ' deg');
    return parts.length ? parts.join(', ') : null;
  };

  // small two-column table of a plain object (values may be arrays)
  VH.kvTable = function (obj) {
    const t = h('table', { class: 'data kv' });
    for (const k of Object.keys(obj || {})) {
      const v = obj[k];
      t.appendChild(h('tr', null, h('th', { scope: 'row' }, k), h('td', null, v === undefined || v === null || (typeof v === 'number' && !isFinite(v)) ? DASH : (Array.isArray(v) ? v.map((x) => (x == null ? DASH : x)).join(', ') : (typeof v === 'object' ? JSON.stringify(v) : String(v))))));
    }
    return h('div', { class: 'tablewrap' }, t);
  };

  /* Hold-to-confirm button (same idea as the Cut dialog of the cutting UI): the action fires once after `ms` of continuous holding;
     letting go, leaving the button or losing focus cancels.  Space / Enter work as a hold as well (keydown .. keyup). */
  VH.holdButton = function (label, onConfirm, opts) {
    const o = Object.assign({ ms: 1000, cls: 'hold', id: null }, opts || {});
    const bar = h('div', { class: 'bar' });
    const btn = h('button', { type: 'button', class: o.cls, id: o.id, 'aria-label': label + ' (hold for ' + (o.ms / 1000) + ' s)' }, bar, h('span', null, 'HOLD: ' + label));
    let start = null, raf = null, fired = false;
    const now = () => (typeof performance !== 'undefined' && performance.now ? performance.now() : Date.now());
    function reset() { start = null; if (raf != null && typeof cancelAnimationFrame === 'function') cancelAnimationFrame(raf); raf = null; bar.style.width = '0'; }
    function step() {
      if (start == null) return;
      const p = Math.min(1, (now() - start) / o.ms);
      bar.style.width = (p * 100).toFixed(0) + '%';
      if (p >= 1) { const go = !fired; fired = true; reset(); if (go && !btn.disabled) onConfirm(); return; }
      raf = requestAnimationFrame(step);
    }
    function down() { if (btn.disabled || start != null) return; fired = false; start = now(); raf = requestAnimationFrame(step); }
    for (const ev of ['mousedown', 'touchstart']) btn.addEventListener(ev, (e) => { if (e && e.preventDefault && ev === 'touchstart') e.preventDefault(); down(); });
    for (const ev of ['mouseup', 'mouseleave', 'touchend', 'touchcancel', 'blur']) btn.addEventListener(ev, reset);
    btn.addEventListener('keydown', (e) => { if ((e.key === ' ' || e.key === 'Enter') && !e.repeat) { if (e.preventDefault) e.preventDefault(); down(); } });
    btn.addEventListener('keyup', (e) => { if (e.key === ' ' || e.key === 'Enter') reset(); });
    return btn;
  };

  // sidecar save helper: returns the server reply; shows the message in `statusEl`
  VH.saveSidecar = async function (section, id, fields, statusEl) {
    if (statusEl) { statusEl.className = 'muted'; statusEl.textContent = 'Saving...'; }
    const r = await VH.post('/api/sidecar', { section, id, fields });
    if (statusEl) { statusEl.className = r.ok ? 'outcome-success' : 'outcome-fail'; statusEl.textContent = r.ok ? 'Saved.' : 'Not saved: ' + r.message; }
    if (r.ok) VH.invalidate();
    return r;
  };
  // ------------------------------------------------------------------ model statistics: tiles + runs table (dataset page and model page)
  const NA = 'not recorded';
  const na = (text) => h('span', { class: 'na' }, text || NA);
  const outcomeText = (o) => (o === 'unknown' || !o ? 'not marked' : o);
  const isInference = (x) => x.kind === 'rollout' || x.kind === 'gr00t_real_infer' || x.kind === 'policy';
  function modelRuns(m, runs) {
    return runs.filter((x) => (isInference(x) && x.model_id === m.id) || (x.kind === 'replay' && x.source_model_id === m.id))
      .sort((a, b) => String(b.started_iso || '').localeCompare(String(a.started_iso || '')));
  }
  function runsLine(m) {
    const rs = m.run_stats || {};
    const n = rs.inference ? rs.inference.count : (m.real_runs ? m.real_runs.count : null);
    const hd = VH.modelHeadline(m);
    const parts = [n == null ? 'runs: ' + NA : (n ? n + ' run' + (n === 1 ? '' : 's') : 'never run'), hd ? 'offline ' + VH.num(hd.value, 2) + ' x hold-still' : 'no offline evaluation'];
    return parts.join(' · ');
  }
  // a tile without data says only "not recorded"; its explanation is the tooltip of the tile
  function tile(label, value, sub, missing, id) {
    return h('div', { class: 'stat' + (missing ? ' missing' : ''), id: id || null, title: missing && sub ? sub : null }, h('div', { class: 'k' }, label), h('div', { class: 'v' }, missing ? NA : value), !missing && sub ? h('div', { class: 'sub' }, sub) : null);
  }
  // GR00T checkpoints come in two kinds (from the checkpoint's own modality): joint = state / action are the six joints, eef = the state also carries
  // eef_9d (FK of the measured joints) and the model answers with an EEF cross-check that is never executed
  VH.variantChip = (variant) => (variant === 'eef' ? VH.chip('EEF model', 'info', 'GR00T EEF checkpoint: the state also carries eef_9d (forward kinematics of the measured joints); only the joint output is executed, the EEF output is a cross-check (the eef gap).')
    : (variant === 'joint' ? VH.chip('joint model', 'unk', 'GR00T joint checkpoint: state and action are the six arm joints.') : null));
  VH.variantText = (variant) => (variant === 'eef' ? 'EEF model (state also carries eef_9d; the EEF output is only a cross-check)' : (variant === 'joint' ? 'joint model (state and action are the six joints)' : null));
  function endedText(e, keys) { return keys.filter((k) => e && e[k.key] != null).map((k) => k.text + ' ' + e[k.key]).join(', '); }
  function statTiles(m, opts) {
    const noOffline = !!(opts && opts.noOfflineTile);            // the model page: its Offline evaluation section already says "No offline evaluation"
    const tiles = statTilesAll(m);
    return noOffline && !VH.modelHeadline(m) ? tiles.filter((t) => !(t.attrs && t.attrs.id === 'st-offline') && !(t.getAttribute && t.getAttribute('id') === 'st-offline')) : tiles;
  }
  function statTilesAll(m) {
    const rs = m.run_stats;
    const out = [];
    if (!rs) return [tile('Runs', null, null, true, 'st-runs'), tile('Outcomes', null, null, true, 'st-outcomes'), tile('Tracking error', null, null, true, 'st-tracking'), tile('Inference time', null, null, true, 'st-inference'), offlineTile(m)];
    const ni = rs.inference.count, nr = rs.replays.count;
    const sub = [ni ? endedText(rs.inference.ended, [{ key: 'completed', text: 'completed' }, { key: 'stopped', text: 'stopped' }, { key: 'refused', text: 'refused' }, { key: 'failed', text: 'failed' }])
      + (rs.inference.ended.unfinished ? ', no end record ' + rs.inference.ended.unfinished : '') + (rs.inference.ended.not_recorded ? ', end not recorded ' + rs.inference.ended.not_recorded : '') : 'never run on the robot',
      nr ? '+ ' + nr + ' replay' + (nr === 1 ? '' : 's') + ' of these runs (' + endedText(rs.replays.ended, [{ key: 'completed', text: 'completed' }, { key: 'stopped', text: 'stopped' }, { key: 'refused', text: 'refused' }, { key: 'failed', text: 'failed' }]) + ')' : null].filter(Boolean).join('; ');
    const pl = rs.policy || {};
    const polSub = pl.count || pl.stub ? [pl.count ? 'model runs on the mock robot: ' + pl.count + ' (observe ' + ((pl.modes || {}).observe || 0) + ', execute ' + ((pl.modes || {}).execute || 0) + '; ended: '
      + ['completed', 'stopped', 'refused', 'failed'].filter((k) => (pl.status || {})[k]).map((k) => k + ' ' + pl.status[k]).join(', ') + ')' : null, pl.stub ? pl.stub + ' stub run' + (pl.stub === 1 ? '' : 's') + ' listed, not counted' : null].filter(Boolean).join('; ') : null;
    out.push(tile('Runs', String(ni), [sub, polSub].filter(Boolean).join('; '), false, 'st-runs'));
    const o = rs.outcomes || {};
    out.push(h('div', { class: 'stat', id: 'st-outcomes', title: 'Outcomes are marked by you on the run page' }, h('div', { class: 'k' }, 'Outcomes'),
      ni + nr ? h('div', { class: 'v small' }, h('span', { class: 'outcome-success' }, 'success ' + (o.success || 0)), ' · ', h('span', { class: 'outcome-partial' }, 'partial ' + (o.partial || 0)), ' · ', h('span', { class: 'outcome-fail' }, 'fail ' + (o.fail || 0)), ' · ', h('span', { class: 'outcome-unknown' }, 'not marked ' + (o.unknown || 0)))
        : h('div', { class: 'v small' }, 'no run yet')));
    const t = rs.tracking_error_deg || {};
    out.push(t.n > 0 && VH.isNum(t.mean) ? tile('Tracking error', VH.isNum(t.rms_mean) ? 'RMS ' + VH.num(t.rms_mean, 2, ' deg') : VH.num(t.mean, 2, ' deg'),
      (VH.isNum(t.rms_mean) ? 'mean of the per-run RMS (' + t.rms_n + ' model run' + (t.rms_n === 1 ? '' : 's') + '); ' : 'mean of the worst error per run; ') + t.n + ' run' + (t.n === 1 ? '' : 's') + ' with a number' + (VH.isNum(t.max) ? ', worst ' + VH.num(t.max, 2, ' deg') : ''), false, 'st-tracking')
      : tile('Tracking error', null, 'only robot replays, executed model runs and rollouts that logged exec.max_tracking_err record it', true, 'st-tracking'));
    const q = rs.inference_ms || {};
    out.push(q.n > 0 && VH.isNum(q.mean) ? tile('Inference time', VH.num(VH.isNum(q.median) ? q.median : q.mean, 0, ' ms'), 'median of the per-run median time per query, ' + q.n + ' run' + (q.n === 1 ? '' : 's') + (VH.isNum(q.p95) ? ', p95 up to ' + VH.num(q.p95, 0, ' ms') : ''), false, 'st-inference')
      : tile('Inference time', null, 'no run of this model recorded it', true, 'st-inference'));
    const g = rs.eef_gap_cm;                                 // EEF models only: present when a counted model run recorded it
    if (g && VH.isNum(g.median)) out.push(tile('EEF gap', VH.num(g.median, 2, ' cm'), 'median of the per-run median distance between the model\'s EEF output and the forward kinematics of its joint output' + (VH.isNum(g.max) ? ', worst ' + VH.num(g.max, 2, ' cm') : '') + ', ' + g.n + ' run' + (g.n === 1 ? '' : 's'), false, 'st-eef-gap'));
    out.push(offlineTile(m));
    return out;
  }
  function offlineTile(m) {
    const hd = VH.modelHeadline(m);
    return hd ? tile('Offline error', VH.num(hd.value, 2) + ' x', 'of holding still' + (hd.step != null ? ', step ' + hd.step : '') + ', ' + hd.metric, false, 'st-offline') : tile('Offline error', null, 'no offline evaluation for this model', true, 'st-offline');
  }
  Object.assign(VH, { modelRunsLine: runsLine });
  const SHOW_RUNS = 5;                                       // runs listed by default; "Show all (N)" lists the rest (remembered per model)
  // fills `statBox` with the heading, the tiles and the runs table of model `m` (m.missing: only a note); `runs` is the list of all runs.
  // This is the ONE run history of a model (dataset page and model page).  Row set: inference runs of the model (rollout, terminal script, model run on the
  // mock robot) plus replays of one of its runs, newest first.
  VH.modelStats = function (ctx, statBox, m, runs, label, opts) {
      VH.clear(statBox);
      statBox.appendChild(h('h3', { class: 'sectionlabel', id: 'ds-stats-label' }, label));
      if (m.missing) { statBox.appendChild(VH.empty('This model is linked but not found on disk, so nothing is known about it.')); return; }
      const rows = modelRuns(m, runs);
      if (!rows.length) {                                      // nothing was run: ONE line instead of five empty tiles, an empty table and "All runs (0)" (the offline number is in the Summary / the model card)
        statBox.appendChild(h('p', { class: 'muted', id: 'ds-no-runs' }, 'No runs on the robot yet'));
        return;
      }
      statBox.appendChild(h('div', { class: 'statgrid', id: 'ds-stat-tiles' }, statTiles(m, opts)));
      const allKey = 'runs-all:' + m.id;
      const tbl = h('table', { class: 'data', id: 'ds-runs-table' });
      const heads = [['Date', 'Newest first. Click a date to see the trajectory and video of the run here.'], ['Kind / mode', null], ['Target', null], ['Outcome', null], ['Duration', 'not recorded = this kind of run does not keep that number'],
        ['Tracking error', 'not recorded = this kind of run does not keep that number'], ['Query time', 'not recorded = this kind of run does not keep that number'], ['Queries', null], ['', null]];
      tbl.appendChild(h('thead', null, h('tr', null, heads.map((c, i) => h('th', { scope: 'col', class: i >= 4 && i <= 7 ? 'num' : '', title: c[1] }, c[0])))));
      const tb = h('tbody');
      tbl.appendChild(tb);
      const moreBtn = h('button', { type: 'button', class: 'small', id: 'ds-runs-all' });
      function rowFor(x) {
        const tr = h('tr', { class: 'runrow', dataset: { run: x.id } });
        const tk = x.tracking && typeof x.tracking === 'object' ? x.tracking : null;
        const trk = x.kind === 'replay' && x.replay && VH.isNum(x.replay.worst_track_err_deg) ? VH.num(x.replay.worst_track_err_deg, 2, ' deg')
          : (tk && VH.isNum(tk.rms_err_deg) ? 'RMS ' + VH.num(tk.rms_err_deg, 2) + ' / worst ' + VH.num(tk.max_err_deg, 2, ' deg') : (tk && VH.isNum(tk.max_err_deg) ? 'worst ' + VH.num(tk.max_err_deg, 2, ' deg')
            : (x.kind === 'policy' && x.approach && VH.isNum(x.approach.worst_track_err_deg) ? 'approach only: worst ' + VH.num(x.approach.worst_track_err_deg, 2, ' deg') : null)));
        const opener = h('button', { type: 'button', class: 'small', 'aria-expanded': 'false', 'aria-label': 'Show trajectory and video of ' + x.id }, VH.when(x.started_iso));
        const cells = [h('td', null, opener),
          h('td', null, x.kind === 'replay' ? 'replay of run ' + VH.any(x.source_run_id) + (x.mode ? ' / ' + x.mode : '') : (x.kind === 'policy' ? 'model run / ' + VH.any(x.mode) : x.kind + (x.mode ? ' / ' + x.mode : '')), x.stub ? [' ', VH.chip('stub', 'unk', 'A stub server answered: not counted in the statistics')] : null),
          h('td', null, (x.kind === 'replay' || x.kind === 'policy') && x.target ? x.target : na()),
          h('td', null, h('span', { class: 'outcome-' + (x.outcome || 'unknown') }, outcomeText(x.outcome))),
          h('td', { class: 'num' }, VH.isNum(x.duration_s) ? VH.dur(x.duration_s) : na()),
          h('td', { class: 'num' }, trk || na()),
          h('td', { class: 'num' }, VH.isNum(x.latency_ms_median) ? VH.num(x.latency_ms_median, 0, ' ms') : na()),
          h('td', { class: 'num' }, x.kind !== 'replay' && x.queries != null ? String(x.queries) : na()),
          h('td', null, VH.runLink(x.id, 'Open ›'))];
        for (const c of cells) tr.appendChild(c);
        tb.appendChild(tr);
        let detail = null, loaded = false;
        const toggle = () => {
          if (!detail) {
            const box = h('div', { class: 'rundetail-box' });
            detail = h('tr', { class: 'rundetail', dataset: { detail: x.id } }, h('td', { colspan: '9', class: 'rundetail' }, box));
            tb.insertBefore(detail, tr.nextSibling);
            if (!loaded) { loaded = true; VH.runInline(box, x.id, () => ctx.gone); }
            tr.className = 'runrow open'; opener.setAttribute('aria-expanded', 'true');
          } else { tb.removeChild(detail); detail = null; tr.className = 'runrow'; opener.setAttribute('aria-expanded', 'false'); loaded = false; }
        };
        opener.addEventListener('click', (ev) => { if (ev.stopPropagation) ev.stopPropagation(); toggle(); });
        tr.addEventListener('click', (ev) => { if (ev.target && (ev.target.tagName === 'A' || ev.target.tagName === 'BUTTON')) return; toggle(); });
      }
      function fill() {
        const all = VH.foldOpen(allKey, false);
        VH.clear(tb);
        for (const x of all ? rows : rows.slice(0, SHOW_RUNS)) rowFor(x);
        moreBtn.hidden = rows.length <= SHOW_RUNS;
        moreBtn.setAttribute('aria-pressed', all ? 'true' : 'false');
        moreBtn.textContent = all ? 'Show only the newest ' + SHOW_RUNS : 'Show all (' + rows.length + ')';
      }
      moreBtn.addEventListener('click', () => { VH.setFoldOpen(allKey, !VH.foldOpen(allKey, false)); fill(); });
      fill();
      statBox.appendChild(h('div', { class: 'card' }, h('div', { class: 'tablewrap' }, tbl), h('div', { class: 'row' }, moreBtn)));
  };
})();
