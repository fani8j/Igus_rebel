// Runs the page scripts of vla_hub (static/*.js) against a stub DOM and canned API responses, to catch runtime errors in every
// route and to check that text from disk is never turned into elements.
// usage: node frontend_smoke.js <static dir> <fixture.json>      (prints one JSON object on the last stdout line)
const fs = require('fs');
const path = require('path');
const [staticDir, fixturePath] = process.argv.slice(2);
const fx = JSON.parse(fs.readFileSync(fixturePath, 'utf8'));   // { api: {key: obj}, routes: [...], ids: {...} }

// ------------------------------------------------------------------------------------------------ stub DOM
let innerHTMLWrites = [];
class TextNode {
  constructor(data) { this.nodeType = 3; this.data = String(data); this.parentNode = null; }
  get textContent() { return this.data; }
}
const SELF = new Set(['IMG', 'INPUT']);
class El {
  constructor(tag) {
    this.nodeType = 1; this.tagName = String(tag).toUpperCase(); this.children = []; this.attrs = {}; this.dataset = {}; this.style = {};
    this.className = ''; this.parentNode = null; this.listeners = {}; this.hidden = false; this.disabled = false; this.value = '';
    this.currentTime = 0; this.playbackRate = 1; this.paused = true; this.videoWidth = 640; this.error = null; this.checked = false;
    this.scrollTop = 0; this.clientWidth = 600; this.width = 300; this.height = 150; this.open = false;
  }
  get firstChild() { return this.children[0] || null; }
  get textContent() { return this.children.map((c) => c.textContent).join(''); }
  set textContent(v) { for (const c of this.children) c.parentNode = null; this.children = []; if (v !== '' && v != null) this.appendChild(new TextNode(v)); }
  set innerHTML(v) { innerHTMLWrites.push(String(v)); if (String(v) !== '') throw new Error('innerHTML must not be used with content: ' + String(v).slice(0, 60)); this.children = []; }
  get innerHTML() { return ''; }
  appendChild(c) { if (c.parentNode) c.parentNode.removeChild(c); this.children.push(c); c.parentNode = this; return c; }
  insertBefore(c, ref) { if (c.parentNode) c.parentNode.removeChild(c); const i = ref ? this.children.indexOf(ref) : -1; if (i < 0) this.children.push(c); else this.children.splice(i, 0, c); c.parentNode = this; return c; }
  removeChild(c) { const i = this.children.indexOf(c); if (i >= 0) this.children.splice(i, 1); c.parentNode = null; return c; }
  setAttribute(k, v) { this.attrs[k] = String(v); if (k === 'class') this.className = String(v); if (k === 'hidden') this.hidden = true; }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  removeAttribute(k) { delete this.attrs[k]; }
  addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); }
  removeEventListener(ev, fn) { this.listeners[ev] = (this.listeners[ev] || []).filter((f) => f !== fn); }
  fire(ev, extra) {
    const e = Object.assign({ type: ev, target: this, clientX: 0, clientY: 0, key: '', preventDefault() {}, stopPropagation() {}, stopImmediatePropagation() { this.vhSwallowed = true; } }, extra || {});
    if (ev === 'click' || ev === 'submit' || ev === 'input' || ev === 'change' || ev === 'keydown') { for (const fn of (docListeners[ev] || []).slice()) fn(e); if (e.vhSwallowed) return e; }          // the document's capture-phase listeners run first, as in a browser
    for (const fn of (this.listeners[ev] || []).slice()) fn(e); return e; }
  click() { return this.fire('click'); }
  getBoundingClientRect() { return { left: 0, top: 0, width: 600, height: 300 }; }
  getContext() { return ctx2d; }
  play() { this.paused = false; return Promise.resolve(); }
  pause() { this.paused = true; }
  get classList() { const self = this; return { add() {}, remove() {}, contains: (c) => self.className.split(' ').includes(c), toggle() {} }; }
  querySelectorAll() { return []; }
  focus() { document.activeElement = this; }
  scrollIntoView(o) { scrolled.push({ id: this.attrs.id || '', opts: o || null }); }
}
const calls2d = [];
const scrolled = [];
const ctx2d = new Proxy({}, { get: (t, k) => (k in t ? t[k] : (...a) => { calls2d.push(String(k)); }), set: (t, k, v) => { t[k] = v; return true; } });

const elements = {};
const stopHidden = () => elements['stop-group'].dataset.active !== '1';      // the stop button is always shown; "hidden" = nothing to stop (disabled, grey)
const indexHtml = fs.readFileSync(path.join(staticDir, 'index.html'), 'utf8');
for (const m of indexHtml.matchAll(/<(\w+)\b([^>]*)\bid="([^"]+)"([^>]*)>/g)) {
  const el = new El(m[1]);
  el.attrs.id = m[3];
  if (/\bhidden\b/.test(m[2] + m[4])) el.hidden = true;
  if (/\bdata-no-busy\b/.test(m[2] + m[4])) el.attrs['data-no-busy'] = '';
  elements[m[3]] = el;
}
const scriptSrcs = [...indexHtml.matchAll(/<script src="\/static\/([^"]+)"/g)].map((m) => m[1]);
const docListeners = {};
const rafQueue = [];
const timers = [];
const document = {
  hidden: false, activeElement: null, body: new El('body'),
  createElement: (t) => new El(t), createTextNode: (t) => new TextNode(t),
  getElementById: (id) => elements[id] || null,
  addEventListener: (ev, fn) => { (docListeners[ev] = docListeners[ev] || []).push(fn); },
  removeEventListener: (ev, fn) => { docListeners[ev] = (docListeners[ev] || []).filter((f) => f !== fn); },
};
const winListeners = {};
// text size control: a root element with a recording style, and a localStorage that already holds a step from an earlier visit
document.documentElement = new El('html');
document.documentElement.style = { props: {}, setProperty(k, v) { this.props[k] = v; } };
const lsStore = { vla_hub_text_scale: '1.15' };
const localStorageStub = { getItem: (k) => (k in lsStore ? lsStore[k] : null), setItem: (k, v) => { lsStore[k] = String(v); } };
let hashValue = '';
const location = { href: 'http://127.0.0.1:8097/?token=SECRET-T', pathname: '/', search: '' };
Object.defineProperty(location, 'hash', { get: () => hashValue, set: (v) => { hashValue = String(v).startsWith('#') ? String(v) : '#' + v; } });
const window = {
  location, devicePixelRatio: 1, console,
  addEventListener: (ev, fn) => { (winListeners[ev] = winListeners[ev] || []).push(fn); },
  removeEventListener: (ev, fn) => { winListeners[ev] = (winListeners[ev] || []).filter((f) => f !== fn); },
};
window.localStorage = localStorageStub;
Object.assign(global, { window, document, location, console });
const store = { vla_hub_loaded_before: '1' };      // this tab was loaded before: the page is a reload (page ids are not stored anywhere)
global.sessionStorage = { getItem: (k) => (k in store ? store[k] : null), setItem: (k, v) => { store[k] = String(v); } };
let replaced = null;
const replacedAll = [];
global.history = { replaceState: (a, b, u) => { replaced = u; replacedAll.push(String(u)); if (String(u).startsWith('#')) hashValue = String(u); else location.href = 'http://127.0.0.1:8097' + u; } };
global.requestAnimationFrame = (fn) => { rafQueue.push(fn); return rafQueue.length; };
global.cancelAnimationFrame = () => {};
global.setTimeout = (fn) => { timers.push(fn); return timers.length; };
global.clearTimeout = () => {};
window.requestAnimationFrame = global.requestAnimationFrame;

// ------------------------------------------------------------------------------------------------ fetch stub
const fetched = [], posts = [], badTokens = [], pageIds = new Set();
function canon(p) {
  const u = new URL(p, 'http://x');
  const q = [...u.searchParams.entries()].sort((a, b) => (a[0] < b[0] ? -1 : 1)).map(([k, v]) => k + '=' + v).join('&');
  return u.pathname + (q ? '?' + q : '');
}
const IDLE_SRV = { state: 'idle', backend: null, model: null, profile: null, stub: false, unit: null, pid: null, port: null, elapsed_s: null, log_tail: [], gpu_mib: null, identity: {}, reason: null, foreign: [], can_unload: false, busy: false };
const dyn = { scriptApi: (b) => ({ status: 200, ok: true, json: async () => ({ ok: true, message: 'action ok: ' + b.action }) }), modelServer: IDLE_SRV, stackFail: null, jobs: null, robot: fx.robot ? fx.robot.states.idle : null, takeCount: 0, policyFail: null, planFail: false, pageCount: 0, controller: null, planDoc: null };
let nowVal = 0;
global.performance = { now: () => nowVal };
global.fetch = async (p, opts) => {
  const method = (opts && opts.method) || 'GET';
  fetched.push(method + ' ' + p);
  if (!opts || !opts.headers || opts.headers['X-Token'] !== 'SECRET-T') badTokens.push(p);
  if (opts && opts.headers) pageIds.add(opts.headers['X-Page-Id']);
  const reply = (obj, status) => ({ status: status || 200, ok: !status || status < 400, json: async () => obj });
  if (method === 'POST') {
    const body = opts.body ? JSON.parse(opts.body) : {};
    posts.push({ path: p, body });
    if (p === '/api/session') return reply({ ok: true });
    if (p === '/api/robot/page') return reply({ page_id: 'issued-' + (++dyn.pageCount) });
    if (p === '/api/robot/stop') { if (dyn.stopHook) { const hr = dyn.stopHook(body); if (hr) return reply(hr.body, hr.status); } }
    if (p === '/api/robot/stop') return reply({ ok: true, job_signalled: true, agent_targets: ['mock'] });
    if (p === '/api/robot/action') {
      if (dyn.robotActionHook) { const hr = dyn.robotActionHook(body); if (hr) return reply(hr.body, hr.status); }          // a scenario (fx.scenario) answers robot actions itself
      if (body.action === 'plan') return dyn.planFail ? reply({ ok: false, message: 'peak velocity too high; --speed 0.8 would pass', suggested_speed: 0.8, checks: [{ name: 'dynamics', ok: false, detail: 'too fast' }] }, 409) : reply({ ok: true, plan: dyn.planDoc || fx.robot.plan });
      if ((body.action === 'start_stack' || body.action === 'stop_stack') && dyn.stackFail) return reply({ ok: false, message: dyn.stackFail }, 409);
      if (body.action === 'policy_limits') {
        const eef = /eef/.test(body.spec.rollout_config || '');
        const rows = [{ name: 'time limit', value: '60 s (hard cap 180 s)' }, { name: 'envelope', value: 'no joint further than 60 deg from the start pose' }]
          .concat(eef ? [{ name: 'gate joint_upper_rad', value: 'j2 <= 1.55' }, { name: 'EEF model', value: 'state also carries eef_9d' }, { name: 'camera fit', value: 'refuse (a camera whose aspect differs by more than 1 %)' }] : []);
        return reply(Object.assign({ ok: true, rows, instruction: eef ? 'open the box flaps' : 'open the flap', backend: eef ? 'groot' : 'turbovla', cameras: {}, config: body.spec.rollout_config },
          eef ? { variant: 'eef', fit: 'refuse', camera_keys: ['head', 'wrist_right'], needs_dataset_with_cameras: ['head', 'wrist_right'] } : {}));
      }
      if (body.action === 'start_policy' && dyn.policyFail) return reply({ ok: false, message: dyn.policyFail, refused: true }, 409);
      if (String(body.action).startsWith('script_run_')) return dyn.scriptApi(body);
      if (body.action === 'take_control') { dyn.takeCount++; return reply({ ok: true, message: 'you control the robot page' }); }
      if (body.action === 'confirm' && body.nonce === 'stale') return reply({ ok: false, message: 'ignored: pending is step confirm with another nonce' }, 409);
      return reply({ ok: true, run_dir: '/x/run' });
    }
    if (p === '/api/sidecar') return reply(fx.sidecarError ? { ok: false, message: 'bad field' } : { ok: true, entry: {} }, fx.sidecarError ? 400 : 200);
    if (p === '/api/action' && dyn.actionHook) { const hr = dyn.actionHook(body); if (hr) return reply(hr.body, hr.status); }          // a scenario (fx.scenario) answers actions itself
    if (p === '/api/action' && body.action === 'load_model') {
      dyn.modelServer = Object.assign({}, IDLE_SRV, { state: 'loading', backend: body.stub ? 'stub' : 'turbovla', model: body.model, profile: body.profile || null, stub: !!body.stub, elapsed_s: 0, can_unload: true });
      return reply({ ok: true, message: 'loading started', warnings: ['nvidia-smi gave no answer: GPU memory was not checked'], server: dyn.modelServer });
    }
    if (p === '/api/action' && body.action === 'stop_outside_server') {
      if (dyn.stopFail) return reply({ ok: false, message: dyn.stopFail }, 409);
      dyn.modelServer = IDLE_SRV; return reply({ ok: true, message: 'GR00T server stopped (groot-server, pid ' + body.pid + ')', server: IDLE_SRV });
    }
    if (p === '/api/action' && body.action === 'unload_model') { dyn.modelServer = IDLE_SRV; return reply({ ok: true, message: 'TurboVLA server stopped', server: IDLE_SRV }); }
    if (p === '/api/action') return reply({ ok: true, message: 'action ok: ' + body.action, job: {} });
    return reply({ ok: false, message: 'unexpected POST' }, 404);
  }
  if (p.split('?')[0] === '/api/model_imports' && dyn.imports !== undefined) return dyn.imports ? reply(dyn.imports) : reply({ ok: false, message: 'no such API route' }, 404);
  if (p.split('?')[0] === '/api/model_server') return dyn.modelServer ? reply(dyn.modelServer) : reply({ ok: false, message: 'server state unavailable' }, 500);
  if (p === '/api/jobs' && dyn.jobs) return reply(dyn.jobs);
  if (p.split('?')[0] === '/api/robot' && dyn.robot) {
    fetched.push('ROBOTQ ' + p);
    const withOut = (d0) => {                                   // the server answers the output FROM the requested offset (script_since)
      const d = JSON.parse(JSON.stringify(d0));
      const sr = d.script_run;
      if (sr && typeof sr.full === 'string') {
        const since = Math.max(0, parseInt(new URL(p, 'http://x').searchParams.get('script_since') || '0', 10) || 0);
        sr.out = { from: Math.min(since, sr.full.length), to: sr.full.length, text: sr.full.slice(since), reset: false, base: 0 };
        delete sr.full;
      }
      return d;
    };
    if (dyn.controller == null) return reply(withOut(dyn.robot));
    const doc = withOut(dyn.robot);          // the server decides per page id who controls
    doc.control.is_controller = !!(opts && opts.headers && opts.headers['X-Page-Id'] === dyn.controller);
    doc.control.other_active = !doc.control.is_controller;
    return reply(doc);
  }
  const key = canon(p);
  if (key in fx.api) return reply(fx.api[key]);
  return reply({ ok: false, message: 'no fixture for ' + key }, 404);
};

// ------------------------------------------------------------------------------------------------ helpers
const settle = async (n) => { for (let i = 0; i < (n || 25); i++) await new Promise((r) => setImmediate(r)); };
function walk(n, fn) { fn(n); for (const c of n.children || []) walk(c, fn); }
function find(n, pred) { const out = []; walk(n, (x) => { if (x.nodeType === 1 && pred(x)) out.push(x); }); return out; }
const byId = (root, id) => find(root, (x) => x.attrs.id === id)[0] || null;
const inside = (n, id) => { for (let p = n && n.parentNode; p; p = p.parentNode) if (p.attrs && p.attrs.id === id) return true; return false; };
const byTag = (root, t) => find(root, (x) => x.tagName === t.toUpperCase());
const text = (n) => n.textContent;
async function go(hash) {
  location.hash = hash;
  for (const fn of (winListeners.hashchange || []).slice()) fn({});
  await settle(40);
  return elements.view.children[elements.view.children.length - 1];
}
function runRaf(ts) { const q = rafQueue.splice(0); for (const fn of q) fn(ts); }
function evilReport(root) {
  const bad = [];
  walk(root, (x) => {
    if (x.nodeType !== 1) return;
    if (x.tagName === 'SCRIPT') bad.push('script element');
    for (const k of Object.keys(x.attrs)) if (/^on/i.test(k)) bad.push('attribute ' + k + ' on ' + x.tagName);
  });
  return bad;
}

(async () => {
  const errors = [];
  const origErr = console.error;
  console.error = (...a) => { errors.push(a.map(String).join(' ')); };
  process.on('unhandledRejection', (e) => errors.push('unhandled: ' + (e && e.stack || e)));
  for (const f of scriptSrcs) new Function(fs.readFileSync(path.join(staticDir, f), 'utf8'))();
  await settle(40);

  const out = { scripts: scriptSrcs, errors, routes: {}, checks: {} };
  if (fx.scenario) {                  // test_frontend_copies.py: run ONE scenario file against the same stub DOM instead of the whole smoke
    out.scenario = await require(path.resolve(fx.scenario))({ window, byId, find, text, go, settle, dyn, IDLE_SRV, posts, fetched, errors, timers, elements, walk, location, fx, store });
    out.errorsFinal = errors;
    console.error = origErr;
    console.log(JSON.stringify(out));
    return;
  }
  out.tokenInUrl = location.href.includes('token');
  out.tokenStored = store.vla_hub_token === 'SECRET-T';
  out.urlReplacedWith = replaced;
  out.nav = text(elements.nav);
  out.chips = text(elements.chips);
  out.cutHidden = elements['nav-cut'].hidden;
  out.cutHref = elements['nav-cut'].attrs.href || null;
  out.jobIndicator = text(elements['job-indicator']);
  out.shell = { crumbInitial: text(elements.crumb), navActive: elements.nav.children.filter((a) => a.attrs['aria-current'] === 'page').map(text) };
  {
    const rootStyle = document.documentElement.style.props, sm = elements['text-smaller'], lg = elements['text-larger'];
    const snap = () => ({ scale: rootStyle['--text-scale'], smallerDisabled: sm.disabled, largerDisabled: lg.disabled, stored: lsStore.vla_hub_text_scale, smallTitle: sm.title, largeTitle: lg.title });
    out.textsize = { start: snap(), steps: window.VH.TEXT_STEPS, labels: [sm.attrs['aria-label'], lg.attrs['aria-label']], texts: [text(sm), text(lg)] };
    lg.fire('click'); out.textsize.up1 = snap();
    lg.fire('click'); out.textsize.up2 = snap();
    lg.fire('click'); out.textsize.up3 = snap();            // already at the end: nothing changes
    for (let i = 0; i < 6; i++) sm.fire('click');
    out.textsize.bottom = snap();
    lg.fire('click'); out.textsize.back = snap();
    out.textsize.parse = ['0.85', '1', '1.15', '1.3', '1.5', '2', '1.0', 'abc', '', null, '0', '1,3', 'NaN'].map((v) => window.VH.parseTextScale(v));
    window.VH.applyTextScale(1);
  }

  // ---- every route renders without exceptions
  const evil = [];
  for (const hash of fx.routes) {
    const before = errors.length;
    const root = await go(hash);
    const t = text(root);
    out.routes[hash] = { text: t.slice(0, 40000), titles: find(root, (x) => x.attrs && x.attrs.title).map((x) => x.attrs.title).join('\n').slice(0, 40000), failed: t.includes('failed to render'), unknown: t.includes('Unknown page'), newErrors: errors.slice(before),
      tags: [...new Set(find(root, () => true).map((x) => x.tagName))], evil: evilReport(root), canvases: byTag(root, 'canvas').length, videos: byTag(root, 'video').length,
      imgs: byTag(root, 'img').length, tables: byTag(root, 'table').length, rows: byTag(root, 'tr').length };
    evil.push(...out.routes[hash].evil);
  }
  out.checks.evil = evil;

  // ---- datasets list: filter + sort
  let root = await go('#/datasets');
  const rowsBefore = byTag(root, 'tr').length;
  const q = byId(root, 'f-q');
  q.value = fx.ids.evilName.slice(0, 8).toLowerCase();
  q.fire('input');
  out.checks.filterRows = [rowsBefore, byTag(root, 'tr').length];
  q.value = 'zzzz-no-match'; q.fire('input');
  out.checks.filterEmpty = text(root).includes('No dataset matches');
  q.value = ''; q.fire('input');
  const th = find(root, (x) => x.tagName === 'TH' && text(x) === 'Episodes')[0];
  th.fire('click');
  out.checks.sortAria = th.attrs['aria-sort'];
  th.fire('click');
  out.checks.sortAria2 = th.attrs['aria-sort'];

  // ---- dataset page: save notes, run quality
  root = await go('#/dataset/' + encodeURIComponent(fx.ids.dataset));
  byId(root, 'ds-notes').value = 'hello notes';
  byId(root, 'ds-save').fire('click');
  await settle();
  byId(root, 'ds-quality').fire('click');
  await settle();
  out.checks.datasetHasQualityFlag = text(root).includes('review');

  // ---- section D: the dataset page is the hub of the flow
  {
    const D = (out.dataset = {});
    const cardsOf = (r) => find(r, (x) => x.dataset && x.dataset.model);
    root = await go('#/datasets');
    D.listHeaders = find(root, (x) => x.tagName === 'TH').map(text);
    D.listModelsCells = find(root, (x) => x.tagName === 'TD' && x.className.includes('num')).map(text).slice(0, 40);
    root = await go('#/dataset/' + encodeURIComponent('ds_clean'));
    D.crumb = text(elements.crumb);
    D.navActive = elements.nav.children.filter((a) => a.attrs['aria-current'] === 'page').map(text);
    D.facts = text(byId(root, 'ds-facts'));
    D.cards = cardsOf(root).map((c) => ({ id: c.dataset.model, text: text(c), cls: c.className, run: find(c, (x) => x.dataset && x.dataset.run).map((a) => a.attrs.href), link: find(c, (x) => x.tagName === 'A' && /^#\/model\//.test(x.attrs.href || '')).map((a) => a.attrs.href), pressed: find(c, (x) => x.tagName === 'BUTTON').map((b) => b.attrs['aria-pressed']) }));
    D.defaultLabel = text(byId(root, 'ds-stats-label'));
    {
      const within = (n, id) => { for (let p = n && n.parentNode; p; p = p.parentNode) if (p.attrs && p.attrs.id === id) return true; return false; };
      const statsEl = byId(root, 'ds-model-stats');
      D.regions = { cardsInRail: within(byId(root, 'ds-model-cards'), 'ds-rail'), statsAboveBody: !within(statsEl, 'ds-body') && statsEl.parentNode.children.indexOf(statsEl) < statsEl.parentNode.children.indexOf(byId(root, 'ds-body')), metaAfter: text(root).indexOf('Metadata') > text(root).indexOf('Episodes (') };
      D.statsDefault = { hidden: statsEl.hidden === true, anySel: cardsOf(root).some((c) => /\bsel\b/.test(c.className)), pressed: find(root, (x) => x.tagName === 'BUTTON' && x.dataset && x.dataset.stats).map((b) => b.attrs['aria-pressed']) };
    }
    // selecting a card: tiles change, the URL keeps the selection, nothing else is reloaded
    const nRep = replacedAll.length, nRunFetch = fetched.filter((f) => /^GET \/api\/run\?/.test(f)).length;
    const pick = (mid) => find(root, (x) => x.tagName === 'BUTTON' && x.dataset && x.dataset.stats === mid)[0];
    pick('runA-10k').fire('click'); await settle();
    { const allBtn = byId(root, 'ds-runs-all'); if (allBtn && /^Show all/.test(text(allBtn))) { allBtn.fire('click'); await settle(); } }          // the run history shows 5 runs; "Show all" lists the rest
    D.selA = { label: text(byId(root, 'ds-stats-label')), url: replacedAll.slice(nRep), tiles: text(byId(root, 'ds-stat-tiles')), rows: find(root, (x) => x.tagName === 'TR' && x.dataset && x.dataset.run).map((x) => x.dataset.run),
      cls: cardsOf(root).map((c) => [c.dataset.model, c.className]), runFetchesBeforeOpen: fetched.filter((f) => /^GET \/api\/run\?/.test(f)).length - nRunFetch };
    // a row opens in place: trajectory plot and video come from that run only now
    const rowIn = (id) => find(root, (x) => x.tagName === 'TR' && x.dataset && x.dataset.run === id)[0];
    const canv0 = byTag(root, 'canvas').length, vid0 = byTag(root, 'video').length;
    const f0 = fetched.filter((f) => /^GET \/api\/run\?id=20261110_100000/.test(f)).length;
    try {                                                       // a failure of this part (the Runs table of the dataset page) must not stop the rest of the smoke run: the Python test of it fails instead
    find(rowIn('20261110_100000'), (x) => x.tagName === 'BUTTON')[0].fire('click'); await settle();
    D.openInference = { fetched: fetched.filter((f) => /^GET \/api\/run\?id=20261110_100000/.test(f)).length - f0, canvases: byTag(root, 'canvas').length - canv0, videos: byTag(root, 'video').length - vid0, text: text(find(root, (x) => x.dataset && x.dataset.detail === '20261110_100000')[0]) };
    const canv1 = byTag(root, 'canvas').length, vid1 = byTag(root, 'video').length;
    rowIn('replay_2').fire('click'); await settle();
    D.openReplay = { canvases: byTag(root, 'canvas').length - canv1, videos: byTag(root, 'video').length - vid1, text: text(find(root, (x) => x.dataset && x.dataset.detail === 'replay_2')[0]) };
    find(rowIn('replay_2'), (x) => x.tagName === 'BUTTON')[0].fire('click');
    D.closedAgain = find(root, (x) => x.dataset && x.dataset.detail === 'replay_2').length;
    D.selAOpen = { hidden: byId(root, 'ds-model-stats').hidden, pressed: find(root, (x) => x.tagName === 'BUTTON' && x.dataset && x.dataset.stats).map((b) => b.attrs['aria-pressed']), focusId: document.activeElement && document.activeElement.attrs.id };
    pick('runA-10k').fire('click');                                                      // the same Statistics button again closes
    D.closedByButton = { hidden: byId(root, 'ds-model-stats').hidden, focusIsButton: document.activeElement === pick('runA-10k'), url: replacedAll[replacedAll.length - 1] };
    pick('runB-10k').fire('click'); byId(root, 'ds-stats-close').fire('click');
    D.closedByClose = { hidden: byId(root, 'ds-model-stats').hidden, focusIsButton: document.activeElement === pick('runB-10k') };
    } catch (e) { D.openRowsError = String(e && e.message || e); }
    // the selection comes from the URL (reload / back)
    root = await go('#/dataset/' + encodeURIComponent('ds_clean') + '?model=runA-10k');
    D.fromUrl = { label: text(byId(root, 'ds-stats-label')), cls: cardsOf(root).map((c) => [c.dataset.model, c.className]), hidden: byId(root, 'ds-model-stats').hidden };
    root = await go('#/dataset/' + encodeURIComponent('ds_clean') + '?model=nope');
    D.badUrl = text(byId(root, 'ds-stats-label'));
    root = await go('#/datasets/' + encodeURIComponent('ds_clean') + '?model=runB-10k');
    D.alias = { crumb: text(elements.crumb), label: text(byId(root, 'ds-stats-label')), noRuns: text(byId(root, 'ds-no-runs')), tilesGone: !byId(root, 'ds-stat-tiles') };
    root = await go('#/dataset/' + encodeURIComponent('ds_clean') + '?model=modelX');
    D.tilesModelX = text(byId(root, 'ds-stat-tiles'));
    root = await go('#/dataset/' + encodeURIComponent('ds6'));
    D.noModels = { links: find(byId(root, 'ds-no-models') || root, (x) => x.tagName === 'A').map((a) => a.attrs.href), text: text(byId(root, 'ds-no-models') || { textContent: '' }), cards: cardsOf(root).length, stats: !!byId(root, 'ds-model-stats') };
    // the Run button leads to the Robot page with the model
    root = await go('#/robot?model=' + encodeURIComponent('runA-10k'));
    const mc = byId(root, 'model-run-card');
    const pc0 = byId(root, 'policy-run-card');
    D.robotCard = { present: !!mc, text: (mc ? text(mc) : '') + ' ' + (pc0 ? text(pc0) : ''), loadDisabled: mc ? byId(mc, 'model-load').disabled : null, links: mc ? find(mc, (x) => x.tagName === 'A').map((a) => a.attrs.href) : [] };
    D.robotStrip = { text: text(byId(root, 'robot-strip')), chips: find(byId(root, 'robot-strip'), (x) => /\bchiplink\b/.test(x.className)).map((x) => [x.attrs.id, text(x)]), detailsFold: !!byId(mc, 'model-details') && byId(mc, 'model-details').tagName === 'DETAILS' && byId(mc, 'model-details').open === false };
    D.robotCardOrder = (() => { const kids = root.children; const iCard = kids.findIndex((c) => c.attrs.id === 'model-run-card'); const iSrc = kids.findIndex((c) => !!byId(c, 'src-type')); const iTgt = kids.findIndex((c) => !!byId(c, 'robot-targets')); return iCard >= 0 && iCard < iTgt && iCard < iSrc; })();
    root = await go('#/robot');
    D.robotNoCard = !byId(root, 'model-run-card');
    root = await go('#/robot?model=' + encodeURIComponent('no-such-model'));
    D.robotUnknown = text(byId(root, 'model-run-card'));
    // ---- the card loads / unloads the one inference server
    const RM = {};
    const pollCard = async () => { for (const fn of timers.splice(0)) await fn(); await settle(); };
    const cardState = (r) => { const c = byId(r, 'model-run-card'); return { state: byId(c, 'model-status').dataset.state, text: text(c), loadDisabled: byId(c, 'model-load').disabled, unloadHidden: byId(c, 'model-unload').hidden, unloadText: text(byId(c, 'model-unload')), unloadDisabled: byId(c, 'model-unload').disabled, logOpenable: !!byId(c, 'model-log'), logText: byId(c, 'model-log') ? text(byId(c, 'model-log-text')) : null, code: find(c, (x) => x.tagName === 'CODE').map(text) }; };
    dyn.modelServer = IDLE_SRV; window.VH.modelServerForget();
    root = await go('#/robot?model=' + encodeURIComponent('runA-10k'));
    let mcard = byId(root, 'model-run-card');
    RM.idle = Object.assign(cardState(root), { profile: byId(mcard, 'model-profile').value, hasStub: !!byId(mcard, 'model-stub'), hasPolicySection: !!byId(byId(root, 'policy-run-card'), 'policy-run') && !byId(mcard, 'policy-run') });
    const nP = posts.length;
    byId(mcard, 'model-stub').checked = true; byId(mcard, 'model-stub').fire('change');
    byId(mcard, 'model-load').fire('click'); await settle();
    RM.stubPost = posts.slice(nP).map((q) => q.body);
    RM.afterStubClick = cardState(root);
    byId(mcard, 'model-unload').fire('click'); await settle();
    RM.unloadPost = posts.slice(nP).map((q) => q.body).slice(-1);
    RM.afterUnload = cardState(root);
    byId(mcard, 'model-stub').checked = false; byId(mcard, 'model-stub').fire('change');
    const nQ = posts.length;
    byId(mcard, 'model-load').fire('click'); await settle();
    RM.loadPost = posts.slice(nQ).map((q) => q.body);
    RM.afterLoadClick = cardState(root);
    RM.actionMsg = text(byId(mcard, 'model-action-msg'));
    // loading: elapsed time and the log tail, collapsed
    dyn.modelServer = Object.assign({}, IDLE_SRV, { state: 'loading', backend: 'turbovla', model: 'runA-10k', profile: 'pA', elapsed_s: 83, can_unload: true, log_tail: ['loading weights', 'shard 2 of 4'] });
    await pollCard();
    RM.loading = cardState(root);
    RM.logOpen = byId(mcard, 'model-log').open;
    dyn.modelServer = Object.assign({}, dyn.modelServer, { elapsed_s: 90, log_tail: ['loading weights', 'shard 3 of 4'] });
    await pollCard();
    RM.loading2 = cardState(root);
    RM.sameLogNode = byId(mcard, 'model-log') === byId(root, 'model-log');
    // ready
    dyn.modelServer = Object.assign({}, IDLE_SRV, { state: 'ready', backend: 'turbovla', model: 'runA-10k', profile: 'pA', pid: 4321, port: 5556, gpu_mib: 2100, can_unload: true, elapsed_s: 100, identity: { checkpoint_sha256: 'ab'.repeat(32), arm_channels: [7, 13], language: 'open it' } });
    await pollCard();
    RM.ready = cardState(root);
    // the same server seen from the Robot page without a model, and from the dataset / model pages (tags)
    window.VH.modelServerForget();
    root = await go('#/robot');
    RM.readyNoQuery = !!byId(root, 'model-run-card') && cardState(root).state;
    RM.readyNoQueryName = text(byId(root, 'model-run-card')).includes('runA-10k');
    window.VH.modelServerForget();
    root = await go('#/dataset/' + encodeURIComponent('ds_clean'));
    RM.tagsReady = cardsOf(root).map((c) => [c.dataset.model, find(c, (x) => x.dataset && x.dataset.loadedTag !== undefined).map(text).join('')]);
    window.VH.modelServerForget();
    root = await go('#/model/runA-10k');
    RM.modelPageTag = find(root, (x) => x.dataset && x.dataset.loadedTag === 'runA-10k').map(text).join('');
    // Run control + server badge on the Models list and the model page (a model without profile / config keeps the button)
    const runLinks = (r) => find(r, (x) => x.tagName === 'A' && x.dataset && x.dataset.run).map((a) => [a.dataset.run, a.attrs.href]);
    const badges = (r) => find(r, (x) => x.dataset && x.dataset.loadedTag !== undefined).map((x) => [x.dataset.loadedTag, text(x) || find(x, (d) => /\btagdot\b/.test(d.className)).map((d) => d.attrs['aria-label'].split(':')[0]).join('')]).filter((p) => p[1]);
    const keepSrv = dyn.modelServer;
    window.VH.modelServerForget();
    root = await go('#/models');
    RM.listRun = runLinks(root); RM.listBadgeReady = badges(root);
    RM.listRunHeader = find(root, (x) => x.tagName === 'TH').map(text).includes('Run');
    dyn.modelServer = Object.assign({}, keepSrv, { state: 'failed', reason: 'died' }); window.VH.modelServerForget();
    root = await go('#/models'); RM.listBadgeFailed = badges(root);
    dyn.modelServer = Object.assign({}, keepSrv, { state: 'loading' }); window.VH.modelServerForget();
    root = await go('#/models'); RM.listBadgeLoading = badges(root);
    dyn.modelServer = keepSrv; window.VH.modelServerForget();
    root = await go('#/model/runA-10k');
    RM.pageRun = runLinks(root); RM.pageHint = text(byId(root, 'model-run-hint')); RM.pageBadge = badges(root);
    RM.pageStats = { label: text(byId(root, 'ds-stats-label')), tiles: !!byId(root, 'ds-stat-tiles'), table: !!byId(root, 'ds-runs-table'), tileIds: find(byId(root, 'ds-stat-tiles'), (x) => /^st-/.test(x.attrs.id || '')).map((x) => x.attrs.id) };
    RM.pageRunHead = find(root, (x) => x.tagName === 'A' && x.className.includes('primary') && x.dataset && x.dataset.run).length;
    root = await go('#/model/modelZ');
    RM.noProfileRun = runLinks(root);
    RM.noProfileProfiles = text(root).includes('No inference profile or rollout config is linked');
    window.VH.modelServerForget();
    dyn.modelServer = Object.assign({}, dyn.modelServer, { state: 'loading', elapsed_s: 5 });
    window.VH.modelServerForget();
    root = await go('#/dataset/' + encodeURIComponent('ds_clean'));
    RM.tagsLoading = cardsOf(root).map((c) => [c.dataset.model, find(c, (x) => x.dataset && x.dataset.loadedTag !== undefined).map(text).join('')]);
    // another model: the Run page of runB while runA is loaded
    dyn.modelServer = Object.assign({}, dyn.modelServer, { state: 'ready' });
    window.VH.modelServerForget();
    root = await go('#/robot?model=' + encodeURIComponent('runB-10k'));
    RM.otherModel = cardState(root);
    // failed
    dyn.modelServer = Object.assign({}, IDLE_SRV, { state: 'failed', backend: 'turbovla', model: 'runA-10k', profile: 'pA', reason: 'server died during startup', log_tail: ['CUDA out of memory'], can_unload: true });
    root = await go('#/robot?model=' + encodeURIComponent('runA-10k'));
    RM.failed = cardState(root);
    // foreign: shown with the terminal command and no button; also without ?model=
    dyn.modelServer = Object.assign({}, IDLE_SRV, { state: 'foreign', foreign: [{ backend: 'groot', label: 'GR00T', unit: 'groot-server', pid: 99, port: 5555, stop_command: 'systemctl --user stop groot-server' }] });
    window.VH.modelServerForget();
    root = await go('#/robot');
    RM.foreignNoQuery = cardState(root);
    root = await go('#/robot?model=' + encodeURIComponent('runA-10k'));
    RM.foreign = cardState(root);
    // a foreign server says what it runs (2026-11-16)
    {
      const fx1 = (o) => [Object.assign({ backend: 'groot', label: 'GR00T', unit: 'groot-server', pid: 99, port: 5555, stop_command: 'systemctl --user stop groot-server' }, o)];
      const noteOf = (r) => find(r, (x) => /\bforeign\b/.test(x.className || '')).map(text).join(' | ');
      out.foreignModel = {};
      dyn.modelServer = Object.assign({}, IDLE_SRV, { state: 'foreign', foreign: fx1({ identity: { checkpoint: '/x/runA-10k/checkpoint-6000' }, model: 'runA-10k', step: 6000, answers: true }) });
      window.VH.modelServerForget();
      root = await go('#/robot?model=' + encodeURIComponent('runA-10k'));
      out.foreignModel.known = noteOf(root);
      dyn.modelServer = Object.assign({}, IDLE_SRV, { state: 'foreign', foreign: fx1({ identity: { checkpoint: '/x/checkpoint-5' }, model: null, step: null, answers: false }) });
      window.VH.modelServerForget();
      root = await go('#/robot?model=' + encodeURIComponent('runA-10k'));
      out.foreignModel.unknown = noteOf(root);
    }
    // a model run uses the server: unload is not offered
    dyn.modelServer = Object.assign({}, IDLE_SRV, { state: 'ready', backend: 'turbovla', model: 'runA-10k', profile: 'pA', can_unload: true, busy: true });
    root = await go('#/robot?model=' + encodeURIComponent('runA-10k'));
    RM.busy = cardState(root);
    // state not readable
    dyn.modelServer = null;
    root = await go('#/robot?model=' + encodeURIComponent('runA-10k'));
    RM.unknown = cardState(root);
    dyn.modelServer = IDLE_SRV; window.VH.modelServerForget();
    D.model = RM;
    // ---- phase 5 stage 2: the "Run on the mock robot" section of the card
    const PS = {};
    const READY_SRV = Object.assign({}, IDLE_SRV, { state: 'ready', backend: 'turbovla', model: 'runA-10k', profile: 'pA', pid: 4321, port: 5556, can_unload: true, elapsed_s: 100 });
    const secState = (r) => { const c = byId(r, 'policy-run-card') || byId(r, 'model-run-card'); return { formHidden: byId(c, 'pol-form').hidden, startDisabled: byId(c, 'pol-start').disabled, hint: text(byId(c, 'pol-hint')), text: text(c), helps: find(c, (x) => x.className === 'help').map((x) => x.attrs.title), mode: byId(c, 'pol-mode').value,
      configs: find(byId(c, 'pol-config'), (x) => x.tagName === 'OPTION').map(text), dataset: byId(c, 'pol-dataset').value, episode: byId(c, 'pol-episode').value, time: byId(c, 'pol-time').value, limits: byId(c, 'pol-limits') ? text(byId(c, 'pol-limits')) : '', instruction: text(byId(c, 'pol-instruction')), msg: text(byId(c, 'pol-msg')) }; };
    dyn.modelServer = IDLE_SRV; window.VH.modelServerForget(); dyn.robot = fx.robot.states.idle;
    root = await go('#/robot?model=runA-10k');
    PS.notReady = secState(root);
    dyn.modelServer = READY_SRV; window.VH.modelServerForget();
    root = await go('#/robot?model=runA-10k');
    PS.ready = secState(root);
    let pcard = byId(root, 'policy-run-card') || byId(root, 'model-run-card');
    let nP0 = posts.length;
    byId(pcard, 'pol-start').fire('click'); await settle();
    PS.observePost = posts.slice(nP0).map((q) => q.body).filter((b) => b.action === 'start_policy');
    byId(pcard, 'pol-mode').value = 'execute'; byId(pcard, 'pol-mode').fire('change'); await settle();
    byId(pcard, 'pol-time').value = '30'; byId(pcard, 'pol-time').fire('input'); byId(pcard, 'pol-episode').value = '1'; byId(pcard, 'pol-episode').fire('input'); await settle();
    PS.limitsPosts = posts.slice(nP0).map((q) => q.body).filter((b) => b.action === 'policy_limits').map((b) => b.spec);
    nP0 = posts.length;
    byId(pcard, 'pol-start').fire('click'); await settle();
    PS.executePost = posts.slice(nP0).map((q) => q.body).filter((b) => b.action === 'start_policy');
    byId(pcard, 'pol-time').value = '500'; byId(pcard, 'pol-time').fire('input'); await settle();
    PS.badTime = secState(root);
    byId(pcard, 'pol-time').value = '60'; byId(pcard, 'pol-time').fire('input');
    dyn.policyFail = 'the loaded server is for model other, not runA-10k: unload it and load this model';
    byId(pcard, 'pol-start').fire('click'); await settle();
    PS.refused = secState(root);
    dyn.policyFail = null;
    for (const [k, st] of [['readonly', 'readonly'], ['noStack', 'starting'], ['jobRunning', 'policy_execute_live'], ['rosDown', 'ros_unavailable']]) {
      dyn.robot = fx.robot.states[st]; root = await go('#/robot?model=runA-10k'); PS[k] = secState(root);
    }
    dyn.robot = fx.robot.states.idle;
    dyn.modelServer = Object.assign({}, READY_SRV, { model: 'runB-10k' }); window.VH.modelServerForget();
    root = await go('#/robot?model=runA-10k');
    PS.otherModel = secState(root);
    dyn.modelServer = IDLE_SRV; window.VH.modelServerForget();
    D.policy = PS;
    // ---- GR00T (2026-11-14): checkpoint step selector, load progress, identity, the EEF run form, the result of an EEF run
    const G = {};
    const GR_IDLE = () => { dyn.modelServer = IDLE_SRV; window.VH.modelServerForget(); };
    GR_IDLE(); dyn.robot = fx.robot.states.idle;
    root = await go('#/robot?model=modelX');
    let gcard = byId(root, 'model-run-card');
    G.stepOptions = find(byId(gcard, 'model-step'), (x) => x.tagName === 'OPTION').map(text); G.stepDefault = byId(gcard, 'model-step').value;
    G.cardChips = text(gcard);
    let nG = posts.length;
    byId(gcard, 'model-load').fire('click'); await settle();
    G.loadNewest = posts.slice(nG).map((q) => q.body).filter((b) => b.action === 'load_model');
    GR_IDLE(); root = await go('#/robot?model=modelX'); gcard = byId(root, 'model-run-card');
    byId(gcard, 'model-step').value = '100'; byId(gcard, 'model-step').fire('change');
    nG = posts.length;
    byId(gcard, 'model-load').fire('click'); await settle();
    G.loadStep100 = posts.slice(nG).map((q) => q.body).filter((b) => b.action === 'load_model');
    byId(gcard, 'model-stub').checked = true; byId(gcard, 'model-stub').fire('change'); GR_IDLE(); root = await go('#/robot?model=modelX'); gcard = byId(root, 'model-run-card');
    byId(gcard, 'model-stub').checked = true; byId(gcard, 'model-stub').fire('change'); nG = posts.length;
    byId(gcard, 'model-load').fire('click'); await settle();
    G.stubNoStep = posts.slice(nG).map((q) => q.body).filter((b) => b.action === 'load_model');
    dyn.modelServer = Object.assign({}, IDLE_SRV, { state: 'loading', backend: 'groot', model: 'modelX', elapsed_s: 650, timeout_s: 1500, phase: 'reading the weights', checkpoint: '/ck/modelX/checkpoint-100', step: 100,
      load_note: 'loading for 10 min 50 s; a GR00T load takes 3 to 11 minutes and is only called failed after 25 minutes without an answer', log_tail: ['=== start ===', 'Loading checkpoint shards: 1/3'], can_unload: true });
    window.VH.modelServerForget(); root = await go('#/robot?model=modelX'); G.loading = text(byId(root, 'model-run-card')); G.loadingState = byId(byId(root, 'model-run-card'), 'model-status').dataset.state;
    G.loadingLog = text(byId(byId(root, 'model-run-card'), 'model-log-text'));
    dyn.modelServer = Object.assign({}, IDLE_SRV, { state: 'ready', backend: 'groot', model: 'modelX', pid: 777, port: 5755, gpu_mib: 6900, can_unload: true, checkpoint: '/ck/modelX/checkpoint-100', step: 100,
      identity: { checkpoint: '/ck/modelX/checkpoint-100', step: 100, model_dir: 'modelX', sha256: 'cd'.repeat(32), sha256_kind: 'fingerprint of the small files' } });
    window.VH.modelServerForget(); root = await go('#/robot?model=modelX'); G.ready = text(byId(root, 'model-run-card'));
    dyn.modelServer = Object.assign({}, IDLE_SRV, { state: 'foreign', reason: 'the vla-groot-server server runs /other/checkpoint-7, not the requested /ck/modelX/checkpoint-100: it was not started by this load and is left alone',
      foreign: [{ backend: 'groot', label: 'GR00T', unit: 'vla-groot-server', pid: 9, port: 5755, stop_command: 'systemctl --user stop vla-groot-server' }] });
    window.VH.modelServerForget(); root = await go('#/robot?model=modelX'); G.foreign = text(byId(root, 'model-run-card'));
    // the EEF model has no linked dataset: every dataset is offered, with a note; its config says EEF; the limits and the kind / fit / cameras are shown; a refusal shows the server's text
    dyn.modelServer = Object.assign({}, IDLE_SRV, { state: 'ready', backend: 'groot', model: 'eefModel', pid: 778, port: 5755, can_unload: true, identity: { checkpoint: '/ck/eefModel/checkpoint-3200', step: 3200 } });
    window.VH.modelServerForget(); dyn.robot = fx.robot.states.idle; root = await go('#/robot?model=eefModel');
    const ec = byId(root, 'policy-run-card') || byId(root, 'model-run-card'), emc = byId(root, 'model-run-card');
    G.eefForm = { text: text(emc) + ' ' + text(ec), configs: find(byId(ec, 'pol-config'), (x) => x.tagName === 'OPTION').map(text), datasets: find(byId(ec, 'pol-dataset'), (x) => x.tagName === 'OPTION').map(text), noDataset: text(byId(ec, 'pol-no-dataset')), noDatasetHelp: find(byId(ec, 'pol-no-dataset'), (x) => x.className === 'help').map((x) => x.attrs.title).join(' '),
      kind: text(byId(ec, 'pol-kind')), limits: text(byId(ec, 'pol-limits')), variant: text(byId(emc, 'model-run-variant')) };
    nG = posts.length;
    dyn.policyFail = "dataset ds6 has no camera for 'wrist_right': the rollout config needs the camera keys ['head', 'wrist_right'] and the dataset has head: pick an episode that has them";
    byId(ec, 'pol-dataset').value = 'ds6'; byId(ec, 'pol-dataset').fire('change'); await settle();
    byId(ec, 'pol-start').fire('click'); await settle();
    G.eefRefused = text(byId(ec, 'pol-msg')); G.eefPost = posts.slice(nG).map((q) => q.body).filter((b) => b.action === 'start_policy');
    dyn.policyFail = null; GR_IDLE();
    // the result panel of an EEF run
    const rec = { mode: 'execute', stub: false, outcome: { end_code: 'time_limit', end_reason: 'ended: time limit 60 s', counts: { queries: 20, segments_sent: 19, segments_dropped: 1, holds: 0 } },
      inference: { n: 20, latency_ms: { median: 90, p95: 120, max: 130 }, eef_gap_cm: { n: 20, median: 0.62, max: 1.4 } }, tracking: { segments: 19, rms_err_deg: 0.01, max_err_deg: 0.03, max_residual_deg: 0.0, peak_vel: 0.02 },
      envelope: { max_dev_from_start_deg: 4.0, limit_deg: 60 }, holds: [], segment_times_s: [0.5, 0.6], cameras: { source: 'dataset playback', frame_sizes: { head: [640, 480], wrist_right: [640, 480] }, fit: 'refuse' },
      source_episode: { dataset: 'mocap_x', episode: 0, playback: 'state_synced', frames: 100, last_frame: 40 }, model: { id: 'eefModel', variant: 'eef', step: 3200 } };
    G.finished = text(window.VH.policy.finishedNode({ run_dir: '/x/20261114_120000_policy_mock', result: { status: 'completed', reason: 'ended: time limit 60 s' } }, rec));
    D.groot = G;
    root = await go('#/dataset/' + encodeURIComponent('ds_clean'));
  }

  // ---- episode page: transport, plots, video failure
  root = await go('#/episode/' + encodeURIComponent(fx.ids.dataset) + '/0');
  const vids = byTag(root, 'video');
  out.checks.videoSrc = vids.map((v) => v.attrs.src || v.src || null);
  const timeEl = byId(root, 'ep-time');
  byId(root, 'ep-play').fire('click');
  out.checks.playButtonText = text(byId(root, 'ep-play'));
  const master = vids[0];
  master.currentTime = 0.5;               // episode 0 starts at 0 s in its mp4
  runRaf(1000); runRaf(1016);
  out.checks.timeAfterPlay = text(timeEl);
  out.checks.rateAfterPlay = vids.map((v) => v.playbackRate);
  const speed = byId(root, 'ep-speed'); speed.value = '0.5'; speed.fire('change');
  out.checks.rateAfterSpeed = vids.map((v) => v.playbackRate);
  byId(root, 'ep-play').fire('click');                        // pause
  out.checks.pausedAll = vids.every((v) => v.paused);
  byId(root, 'ep-fwd').fire('click');
  out.checks.timeAfterStep = text(timeEl);
  const scrub = byId(root, 'ep-scrub'); scrub.value = '1.0'; scrub.fire('input');
  out.checks.timeAfterScrub = text(timeEl);
  out.checks.videoTimeAfterScrub = vids.map((v) => v.currentTime);
  // drag in the plot seeks the timeline
  const canv = byTag(root, 'canvas')[0];
  canv.fire('mousedown', { clientX: 300 });
  out.checks.timeAfterPlotDrag = text(timeEl);
  canv.fire('mousemove', { clientX: 200 });
  canv.fire('mouseleave');
  byId(root, 'ep-unit').fire('click');
  out.checks.unitText = text(byId(root, 'ep-unit'));
  out.checks.canvasesAfterUnit = byTag(root, 'canvas').length;
  // a video the browser cannot decode: clear message, plots stay
  vids[0].error = { message: 'DEMUXER_ERROR_NO_SUPPORTED_STREAMS' };
  vids[0].fire('error');
  out.checks.videoMessage = find(root, (x) => /vmsg/.test(x.className)).map(text);
  out.checks.canvasesAfterVideoError = byTag(root, 'canvas').length;
  byId(root, 'ep-rerun').fire('click');
  await settle();
  out.checks.rerunStatus = text(byId(root, 'ep-rerun-status'));

  // ---- episode workspace: first paint, end clamp, hover without seek, nulls as gaps, zoom/pan, camera focus, keyboard guard, route cleanup
  {
    const E = {};
    const epKey = '/api/episode?episode=0&id=' + fx.ids.dataset + '&max_points=2000';
    const orig = fx.api[epKey];
    const armName = Object.keys(orig.arms)[0];
    const holed = JSON.parse(JSON.stringify(orig));
    holed.arms[armName].state[3][2] = null;                       // one missing component ...
    holed.arms[armName].state[5] = null;                          // ... and one missing sample
    fx.api[epKey] = holed;
    const kd = (el, key, extra) => el.fire('keydown', Object.assign({ key }, extra || {}));
    const listeners = () => (docListeners.keydown || []).length;
    await go('#/models');
    const n0 = listeners();
    let r2 = await go('#/episode/' + encodeURIComponent(fx.ids.dataset) + '/0');
    E.listenersOpen = listeners() - n0;
    E.firstPaint = text(byId(r2, 'ep-time'));
    const dur = parseFloat(/\/ ([\d.]+) s/.exec(E.firstPaint)[1]);
    const tlen = parseInt(/\/ (\d+)\)/.exec(E.firstPaint)[1], 10);
    const sc2 = byId(r2, 'ep-scrub');
    const v2 = byTag(r2, 'video');
    const plot = () => (window.VH.plotRegistry || [])[0];
    // end of the episode: the frame is clamped to the last one
    const scrubTo = (x) => { sc2.value = String(x); sc2.fire('input'); };
    scrubTo(9999);
    E.atEnd = text(byId(r2, 'ep-time'));
    E.endVideo = v2.map((v) => v.currentTime);
    // nulls stay gaps (null * f is 0), also in the readout
    const ser = plot().series();
    E.gapState = ser.find((x) => /joint3 state$/.test(x.name)).y[3];
    E.gapSample = ser.find((x) => /joint1 state$/.test(x.name)).y[5];
    E.actionPresent = ser.some((x) => x.dash === true) && ser.findIndex((x) => x.dash === true) > ser.findIndex((x) => !x.dash);      // actions are drawn after (on top of) the states
    // hover previews, never seeks
    scrubTo(0);
    const cv = byTag(r2, 'canvas')[0];
    const before = { t: text(byId(r2, 'ep-time')), v: v2.map((v) => v.currentTime), s: sc2.value };
    cv.fire('mousemove', { clientX: 300 }); runRaf(2000); runRaf(2016);
    const when = () => text(find(r2, (x) => x.className === 'ep-when')[0]);
    E.hover = { when: when(), same: text(byId(r2, 'ep-time')) === before.t && sc2.value === before.s && JSON.stringify(v2.map((v) => v.currentTime)) === JSON.stringify(before.v) };
    cv.fire('mouseleave'); runRaf(2032); runRaf(2048);
    E.leave = when();
    // zoom: plain wheel is not taken, Ctrl+wheel zooms at the pointer, Shift+wheel pans, double click and Fit reset
    let prevented = [];
    const wheel = (extra) => { let p = false; cv.fire('wheel', Object.assign({ clientX: 300, deltaY: -120, deltaX: 0, preventDefault() { p = true; } }, extra)); prevented.push(p); };
    wheel({});
    E.plainWheel = { prevented: prevented[0], fitDisabled: byId(r2, 'ep-fit').disabled };
    wheel({ ctrlKey: true }); wheel({ ctrlKey: true }); wheel({ ctrlKey: true });
    E.zoomed = { prevented: prevented[1], fitDisabled: byId(r2, 'ep-fit').disabled, view: text(byId(r2, 'ep-viewtxt')), band: find(r2, (x) => x.className === 'ep-band')[0].hidden };
    const lo0 = parseFloat(/view ([\d.]+)/.exec(E.zoomed.view)[1]);
    wheel({ shiftKey: true, deltaY: 100 });
    E.panned = parseFloat(/view ([\d.]+)/.exec(text(byId(r2, 'ep-viewtxt')))[1]) > lo0;
    scrubTo(dur * 0.9);                                              // a seek outside the window brings the playhead back into it
    const vw = /view ([\d.]+) - ([\d.]+)/.exec(text(byId(r2, 'ep-viewtxt')));
    E.followed = parseFloat(vw[1]) <= dur * 0.9 && dur * 0.9 <= parseFloat(vw[2]);
    E.fullRangeKept = Math.abs(parseFloat(sc2.attrs.max) - dur) < 0.006 && sc2.attrs.min === '0';
    cv.fire('dblclick');
    E.dbl = { fitDisabled: byId(r2, 'ep-fit').disabled, view: text(byId(r2, 'ep-viewtxt')) };
    wheel({ ctrlKey: true }); byId(r2, 'ep-fit').fire('click');
    E.fit = { fitDisabled: byId(r2, 'ep-fit').disabled, view: text(byId(r2, 'ep-viewtxt')) };
    for (let i = 0; i < 60; i++) wheel({ ctrlKey: true, deltaY: -300 });
    const vz = /view ([\d.]+) - ([\d.]+)/.exec(text(byId(r2, 'ep-viewtxt')));
    E.minSpan = parseFloat(vz[2]) - parseFloat(vz[1]);
    for (let i = 0; i < 40; i++) wheel({ shiftKey: true, deltaY: 5000 });
    E.panClamp = parseFloat(/- ([\d.]+) s/.exec(text(byId(r2, 'ep-viewtxt')))[1]) <= dur + 1e-6;
    byId(r2, 'ep-fit').fire('click');
    // unit switch: the readout follows, a missing value is a dash
    scrubTo(0); runRaf(3000);
    const cells = () => find(r2, (x) => x.className === 'ro-v').map(text);
    const px = (i) => 72 + holed.t[i] / dur * 512;                     // clientX of sample i (canvas stub: 600 px wide, 16 px rem)
    const hoverAt = (i) => { cv.fire('mousemove', { clientX: px(i) }); runRaf(3040); runRaf(3056); };
    hoverAt(5); E.dashSample = cells()[0];                              // joint1 state of the missing sample
    hoverAt(3); E.dashComponent = cells()[4];                           // joint3 state of the missing component
    cv.fire('mouseleave'); runRaf(3060); runRaf(3070);
    E.cellsDeg = cells().slice(0, 4);
    byId(r2, 'ep-unit').fire('click'); runRaf(3016); runRaf(3032);
    E.cellsRad = cells().slice(0, 4);
    byId(r2, 'ep-unit').fire('click');
    // camera focus: all videos stay mounted, keys 1/2/3 toggle, Escape returns
    const grid = find(r2, (x) => x.className === 'ep-videos')[0];
    const vidsBefore = byTag(r2, 'video');
    const key = (k, extra) => kd(elements.view, k, extra);
    key('2'); E.focus2 = grid.attrs['data-focus']; E.videosKept = byTag(r2, 'video').every((v, i) => v === vidsBefore[i]) && byTag(r2, 'video').length === vidsBefore.length;
    E.focusLabels = find(r2, (x) => /ep-focusbtn/.test(x.className)).map((b) => b.attrs['aria-label']);
    key('2'); E.focusToggled = grid.attrs['data-focus'] === undefined;
    key('3'); key('Escape'); E.focusEsc = grid.attrs['data-focus'] === undefined;
    find(r2, (x) => /ep-focusbtn/.test(x.className))[0].fire('click'); E.focusBtn = grid.attrs['data-focus'];
    key('Escape');
    // keyboard guard: Space plays, controls / dialogs / modified / IME keys are left alone
    const inp = new El('input'); inp.attrs.type = 'text'; inp.type = 'text';
    const sel = new El('select'); const btn = new El('button');
    const dlg = new El('div'); dlg.closest = (q) => (/dialog/.test(q) ? dlg : null);
    const rng = new El('input'); rng.type = 'range';
    scrubTo(0);
    key(' ', { target: inp }); E.guardInput = v2.every((v) => v.paused);
    key(' ', { target: dlg }); E.guardDialog = v2.every((v) => v.paused);
    key(' ', { ctrlKey: true }); key(' ', { metaKey: true }); key(' ', { isComposing: true }); key(' ', { keyCode: 229 }); E.guardMods = v2.every((v) => v.paused);
    key(' ', { target: btn }); E.guardButtonSpace = v2.every((v) => v.paused);
    key('ArrowRight', { target: sel }); key('ArrowRight', { target: rng }); E.guardArrows = text(byId(r2, 'ep-time')).startsWith('0.00 s');
    key('ArrowRight', { target: btn }); E.arrowOnButton = text(byId(r2, 'ep-time')).startsWith('0.03 s');
    key(' '); E.spacePlays = v2.every((v) => !v.paused);
    key(' '); E.spacePauses = v2.every((v) => v.paused);
    key('Home'); key('End'); E.endKey = text(byId(r2, 'ep-time'));
    key('Home'); E.homeKey = text(byId(r2, 'ep-time'));
    E.helpHasShortcuts = text(byId(r2, 'ep-help'));
    // A1: the frame number is the one truth; every camera sits in the middle of that frame; End -> Left -> natural end never leave this episode
    {
      const fpsE = orig.fps || 30, fromOf = (i) => (orig.videos[i] && orig.videos[i].from_s) || 0, midT = (i, f) => fromOf(i) + (f + 0.5) / fpsE;
      const lastF = tlen;
      key('End'); E.endFrame = { text: text(byId(r2, 'ep-time')), videos: v2.map((v) => v.currentTime), want: v2.map((_, i) => midT(i, lastF)), scrub: parseFloat(sc2.value) };
      key('ArrowLeft'); E.leftFrame = { text: text(byId(r2, 'ep-time')), videos: v2.map((v) => v.currentTime), want: v2.map((_, i) => midT(i, lastF - 1)) };
      key('Home'); key('ArrowRight'); E.rightFrame = { text: text(byId(r2, 'ep-time')), videos: v2.map((v) => v.currentTime), want: v2.map((_, i) => midT(i, 1)) };
      // natural end: the master clock reaches the last frames, playback finishes ON the last frame and no camera is ever told to go past it
      key('End'); key('Home');
      v2.forEach((v, i) => { v.currentTime = fromOf(i) + (lastF - 1) / fpsE; });
      key(' '); runRaf(5000); runRaf(5016);
      E.natural = { paused: v2.every((v) => v.paused), text: text(byId(r2, 'ep-time')), videos: v2.map((v) => v.currentTime), limit: v2.map((_, i) => fromOf(i) + (lastF + 1) / fpsE), want: v2.map((_, i) => midT(i, lastF)), btn: text(byId(r2, 'ep-play')) };
      key('Home');
      // A4: pause samples the master once and every camera, label and thumb land on that one frame
      key(' ');
      v2[0].currentTime = fromOf(0) + 30 / fpsE; v2[1].currentTime = fromOf(1) + 30 / fpsE + 0.09;
      runRaf(5100); runRaf(5116);
      key(' ');
      E.pause = { text: text(byId(r2, 'ep-time')), videos: v2.map((v) => v.currentTime), want: v2.map((_, i) => midT(i, 30)), scrub: parseFloat(sc2.value) };
      // A7: a double click (Fit) leaves the playhead where it was
      scrubTo(10 / fpsE); const t10 = text(byId(r2, 'ep-time'));
      cv.fire('mousedown', { clientX: 400, detail: 1, button: 0 }); cv.fire('mousedown', { clientX: 400, detail: 2, button: 0 }); cv.fire('dblclick');
      (winListeners.mouseup || []).slice().forEach((fn) => fn({}));                  // the button goes up
      E.dbl2 = { before: t10, after: text(byId(r2, 'ep-time')) };
      // A5: a preview never outlives the window it was made in
      scrubTo(0);
      cv.fire('mousemove', { clientX: 500 }); runRaf(5200); runRaf(5216);
      E.previewBefore = when();
      wheel({ ctrlKey: true, clientX: 100 }); runRaf(5300); runRaf(5316);
      E.previewAfter = when();
      byId(r2, 'ep-fit').fire('click');
      // A6: Shift (and every other modifier) turns a shortcut off
      scrubTo(0); const tz = text(byId(r2, 'ep-time'));
      key('End', { shiftKey: true }); key('ArrowRight', { shiftKey: true }); key('2', { shiftKey: true });
      E.shiftIgnored = text(byId(r2, 'ep-time')) === tz && grid.attrs['data-focus'] === undefined;
    }
    // repeated navigation and leaving: no listener stays, no key reaches a page that is gone
    await go('#/episode/' + encodeURIComponent(fx.ids.dataset) + '/1'); await go('#/episode/' + encodeURIComponent(fx.ids.dataset) + '/0');
    E.listenersThree = listeners() - n0;
    const r3 = await go('#/models');
    const gone = v2.map((v) => v.paused);
    key(' ');
    E.afterLeave = { listeners: listeners() - n0, untouched: v2.every((v, i) => v.paused === gone[i]), plots: (window.VH.plotRegistry || []).length };
    // A2: a missing camera (first, last) or one that fails while playing never breaks speed, play or pause for the others
    {
      const errBefore = errors.length;
      const R = {};
      for (const miss of [0, 1]) {
        const m = JSON.parse(JSON.stringify(orig)); m.videos[miss].exists = false;
        fx.api[epKey] = m; window.VH.invalidate && window.VH.invalidate();
        const r7 = await go('#/episode/' + encodeURIComponent(fx.ids.dataset) + '/0');
        const vv = byTag(r7, 'video');
        const spd = byId(r7, 'ep-speed'); spd.value = '2'; spd.fire('change');
        const pl = byId(r7, 'ep-play'); pl.fire('click'); pl.fire('click');
        R['missing' + miss] = { videos: vv.length, rates: vv.map((v) => v.playbackRate), msg: find(r7, (x) => /vmsg/.test(x.className)).map(text), states: find(r7, (x) => /ep-vstate/.test(x.className)).map(text) };
      }
      fx.api[epKey] = orig;
      const r8 = await go('#/episode/' + encodeURIComponent(fx.ids.dataset) + '/0');
      const v8 = byTag(r8, 'video');
      byId(r8, 'ep-play').fire('click');
      v8[0].error = { message: 'DECODE' }; v8[0].fire('error');                              // the master fails while playing
      runRaf(6000); runRaf(6016);
      const sp8 = byId(r8, 'ep-speed'); sp8.value = '1.5'; sp8.fire('change');
      byId(r8, 'ep-play').fire('click');
      R.failing = { rates: v8.map((v) => v.playbackRate), paused: v8.map((v) => v.paused), msg: find(r8, (x) => /vmsg/.test(x.className)).length };
      R.newErrors = errors.slice(errBefore);
      E.missing = R;
    }
    fx.api[epKey] = orig;
    out.ep = E;
  }

  // ---- E4/E5: unsaved notes survive a finished quality check and opening the statistics; the list keeps filter, sort and row; "/" is guarded
  {
    const L = (out.dsflow = {});
    let r4 = await go('#/dataset/ds_clean');
    const notes4 = byId(r4, 'ds-notes');
    notes4.value = 'draft that is not saved'; notes4.fire('input');
    L.dirty = byId(r4, 'ds-notes-dirty').hidden === false;
    const firstStat = find(r4, (x) => x.tagName === 'BUTTON' && x.dataset && x.dataset.stats)[0];
    firstStat.fire('click'); await settle();
    L.afterStats = { same: byId(r4, 'ds-notes') === notes4 && notes4.value === 'draft that is not saved', open: byId(r4, 'ds-model-stats').hidden === false };
    const jobs = (state) => [{ kind: 'quality_report', state, params: { id: 'ds_clean' } }];
    for (const fn of [...window.VH.jobListeners]) fn(jobs('running'));
    for (const fn of [...window.VH.jobListeners]) fn(jobs('done'));
    await settle(60);
    r4 = elements.view.children[elements.view.children.length - 1];
    L.afterQuality = { notes: byId(r4, 'ds-notes').value, dirty: byId(r4, 'ds-notes-dirty').hidden === false, rendered: !!byId(r4, 'ds-quality-card') };
    byId(r4, 'ds-save').fire('click'); await settle();
    L.afterSave = byId(r4, 'ds-notes-dirty').hidden === true;
    // the list: filter + sort + row come back after a visit to a dataset
    let r5 = await go('#/datasets');
    const fq = byId(r5, 'f-q');
    const thEp = find(r5, (x) => x.tagName === 'TH' && text(x) === 'Episodes')[0];
    if (thEp.attrs['aria-sort'] !== 'descending') { thEp.fire('click'); if (thEp.attrs['aria-sort'] !== 'descending') thEp.fire('click'); }
    fq.value = 'ds_c'; fq.fire('input');
    L.count = text(byId(r5, 'ds-count'));
    const rowEl = find(r5, (x) => x.tagName === 'TR' && x.dataset && x.dataset.key === 'ds_clean')[0];
    rowEl.fire('click');                                                                     // opens the row and remembers it ...
    r5 = await go('#/dataset/ds_clean'); r5 = await go('#/datasets');                         // ... and Back (a fresh render) restores it
    const th2 = find(r5, (x) => x.tagName === 'TH' && text(x) === 'Episodes')[0];
    L.back = { q: byId(r5, 'f-q').value, sort: th2.attrs['aria-sort'], focused: !!document.activeElement && document.activeElement.attrs.href === '#/dataset/ds_clean', count: text(byId(r5, 'ds-count')) };
    // zero matches say so and offer Clear; Clear resets the filters but keeps the sort
    byId(r5, 'f-q').value = 'zzz-no-such'; byId(r5, 'f-q').fire('input');
    L.zero = { count: text(byId(r5, 'ds-count')), clear: !!byId(r5, 'ds-clear-empty'), text: text(r5).includes('No dataset matches') };
    byId(r5, 'ds-clear-empty').fire('click');
    L.cleared = { q: byId(r5, 'f-q').value, sort: find(r5, (x) => x.tagName === 'TH' && text(x) === 'Episodes')[0].attrs['aria-sort'], count: text(byId(r5, 'ds-count')) };
    // "/" focuses the search unless the key belongs to a field, a select, a dialog or carries a modifier
    const kdq = (extra) => { document.activeElement = null; elements.view.fire('keydown', Object.assign({ key: '/' }, extra || {})); return document.activeElement === byId(r5, 'f-q'); };
    const txt = new El('input'); txt.type = 'text'; const sel5 = new El('select'); const dlg5 = new El('div'); dlg5.closest = () => dlg5; const btn5 = new El('button');
    L.slash = { plain: kdq(), inField: kdq({ target: txt }), inSelect: kdq({ target: sel5 }), inDialog: kdq({ target: dlg5 }), ctrl: kdq({ ctrlKey: true }), ime: kdq({ isComposing: true }), onButton: kdq({ target: btn5 }) };
    const n6 = (docListeners.keydown || []).length;
    await go('#/models');
    L.slashListenerGone = (docListeners.keydown || []).length === n6 - 1;
    // ?model=<id> opens that model's statistics at once; without it they are closed
    const r6 = await go('#/dataset/ds_clean?model=runA-10k');
    L.fromQuery = { hidden: byId(r6, 'ds-model-stats').hidden, label: text(byId(r6, 'ds-stats-label')) };
  }

  // ---- B8: loading placeholders keep the geometry, are busy + ONE polite status and appear only after ~150 ms; every failed read has a read-only Retry
  {
    const B = (out.loading = {});
    const nT = timers.length;
    const sk = window.VH.skeleton('episode', 'Loading episode...');
    B.before = { busy: sk.attrs['aria-busy'], shown: sk.attrs['data-show'] || null, status: find(sk, (x) => x.attrs.role === 'status').map(text), blocks: find(sk, (x) => /skel-block/.test(x.className)).length };
    for (const fn of timers.slice(nT)) fn();
    B.after = sk.attrs['data-show'];
    B.kinds = ['list', 'dataset', 'episode'].map((k) => find(window.VH.skeleton(k), (x) => /skel-block/.test(x.className)).length);
    B.own = ['datasets', 'dataset', 'episode'].every((k) => window.VH.pages[k].ownLoading === true);
    for (const [name, hash] of [['dataset', '#/dataset/does-not-exist'], ['episode', '#/episode/ds_clean/9']]) {
      const rb = await go(hash);
      const btn = byId(rb, 'retry-read');
      const g0 = fetched.length, p0 = posts.length;
      if (btn) { btn.fire('click'); await settle(60); }
      B[name] = { retry: !!btn, text: btn ? text(btn) : null, onlyReads: fetched.slice(g0).every((x) => /^GET /.test(x)) && posts.length === p0, refetched: fetched.slice(g0).some((x) => /^GET \/api\/(dataset|episode)/.test(x)) };
    }
  }

  // ---- model page save, run page save, reports button
  root = await go('#/model/' + encodeURIComponent(fx.ids.modelTv));
  byId(root, 'm-notes').value = 'model note';
  byId(root, 'm-save').fire('click');
  await settle();
  root = await go('#/run/' + encodeURIComponent(fx.ids.run));
  byId(root, 'run-outcome').value = 'success';
  byId(root, 'run-notes').value = 'ok run';
  byId(root, 'run-save').fire('click');
  await settle();
  const slider = byId(root, 'run-img-slider');
  if (slider) { slider.value = '2'; slider.fire('input'); out.checks.imgCaption = text(byId(root, 'run-img-cap')); out.checks.imgCount = byTag(root, 'img').length; }
  root = await go('#/reports');
  for (const d of find(root, (x) => x.tagName === 'DETAILS' && x.dataset.report)) { d.open = true; d.fire('toggle'); }      // the reports are closed by default
  const showBtn = find(root, (x) => x.tagName === 'BUTTON' && /^Show /.test(text(x)))[0];
  showBtn.fire('click');
  await settle();
  out.checks.reportText = text(root).includes(fx.ids.reportSnippet);

  // ---- robot page: every state renders; interactions
  if (fx.robot) {
    const R = fx.robot;
    const pollAgain = async () => { for (const fn of timers.splice(0)) await fn(); await settle(); };
    out.robot = { states: {} };
    for (const name of Object.keys(R.states)) {
      dyn.robot = R.states[name];
      const before = errors.length;
      const root = await go('#/robot');
      out.robot.states[name] = { text: text(root), evil: evilReport(root), newErrors: errors.slice(before), canvases: byTag(root, 'canvas').length,
        buttons: find(root, (x) => x.tagName === 'BUTTON').map((b) => [text(b), !!b.disabled]), hasStep: find(root, (x) => /^step-/.test(x.attrs.id || '')).map((x) => x.attrs.id),
        sig: byId(root, 'src-help') ? byId(root, 'src-help').attrs.title : null, cap: text(elements['global-stop-cap']), stepChips: find(byId(root, 'steps-bar') || { children: [] }, (x) => x.tagName === 'SPAN').map(text) };
    }
    // real target selected
    dyn.robot = R.states.idle;
    let root = await go('#/robot');
    const realRadio = find(root, (x) => x.tagName === 'INPUT' && x.value === 'real')[0];
    realRadio.fire('change');
    await settle();
    out.robot.realSelected = { text: text(byId(root, 'robot-status')).slice(0, 2000), startDisabled: byId(root, 'btn-start').disabled, hint: text(byId(root, 'start-hint')), planDisabled: byId(root, 'btn-plan').disabled,
      planOnlyLine: text(byId(root, 'real-plan-only')), planOnlyHidden: byId(root, 'real-plan-only').hidden, planOnlyInReplayPanel: inside(byId(root, 'real-plan-only'), 'robot-panel-replay'), bannerHidden: byId(root, 'real-banner').hidden, startTarget: text(byId(root, 'start-target')), rootText: text(root) };
    // plan flow on the mock target
    store.vla_hub_robot_form = '{}';
    root = await go('#/robot');
    byId(root, 'src-speed').value = '0.5'; byId(root, 'src-speed').fire('input');
    out.robot.startBeforePlan = { disabled: byId(root, 'btn-start').disabled, hint: text(byId(root, 'start-hint')) };
    dyn.planFail = true;
    byId(root, 'btn-plan').fire('click'); await settle();
    out.robot.refused = { text: text(byId(root, 'robot-plan')), hasUse: !!byId(root, 'use-suggested') };
    byId(root, 'use-suggested').fire('click'); await settle();
    out.robot.afterUse = byId(root, 'src-speed').value;
    dyn.planFail = false;
    byId(root, 'btn-plan').fire('click'); await settle();
    out.robot.plan = { text: text(byId(root, 'robot-plan')), canvases: byTag(byId(root, 'robot-plan'), 'canvas').length, startDisabled: byId(root, 'btn-start').disabled, hint: text(byId(root, 'start-hint')) };
    out.robot.planInvalidatedByEdit = (() => { byId(root, 'src-end').value = '5'; byId(root, 'src-end').fire('input'); return { planEmpty: byId(root, 'robot-plan').children.length === 0, startDisabled: byId(root, 'btn-start').disabled }; })();
    byId(root, 'src-end').value = ''; byId(root, 'src-end').fire('input');
    byId(root, 'btn-plan').fire('click'); await settle();
    const nPost = posts.length;
    byId(root, 'btn-start').fire('click'); await settle();
    out.robot.startPost = posts.slice(nPost).map((p) => p.body);
    // job states: confirm, then holds
    dyn.robot = R.states.awaiting_confirm; await pollAgain();
    out.robot.step1 = { text: text(byId(root, 'step-confirm')), sidebyside: find(byId(root, 'step-confirm'), (x) => x.dataset && x.dataset.kind === 'sidebyside').length };
    const n1 = posts.length;
    byId(root, 'btn-confirm').fire('click'); await settle();
    out.robot.confirm1 = posts.slice(n1).map((p) => p.body);
    dyn.robot = R.states.approach_wait; await pollAgain();
    const holdBtn = byId(root, 'btn-approach');
    out.robot.holdIsButton = !!holdBtn && /HOLD/.test(text(holdBtn));
    const n2 = posts.length;
    nowVal = 1000; holdBtn.fire('mousedown'); nowVal = 1400; runRaf(nowVal); holdBtn.fire('mouseup'); runRaf(1500); await settle();
    out.robot.earlyRelease = posts.slice(n2).length;
    nowVal = 5000; holdBtn.fire('mousedown'); nowVal = 5500; runRaf(nowVal); nowVal = 6100; runRaf(nowVal); await settle();
    out.robot.hold2 = posts.slice(n2).map((p) => p.body);
    dyn.robot = R.states.replay_wait; await pollAgain();
    const hb3 = byId(root, 'btn-replay'); const n3 = posts.length;
    nowVal = 9000; hb3.fire('mousedown'); nowVal = 10200; runRaf(nowVal); await settle();
    out.robot.hold3 = posts.slice(n3).map((p) => p.body);
    dyn.robot = R.states.replaying; await pollAgain();
    out.robot.liveText = text(byId(root, 'robot-job'));
    const nS = posts.length;
    elements['global-stop'].fire('click'); await settle();
    out.robot.stopPost = posts.slice(nS).map((p) => p.path);
    dyn.robot = R.states.awaiting_confirm; await pollAgain();
    const nA = posts.length;
    byId(root, 'btn-abort').fire('click'); await settle();
    out.robot.abortPost = posts.slice(nA).map((p) => p.body);
    // a stale nonce cannot confirm: the server says 409 and the page shows it
    dyn.robot = R.states.awaiting_stale; await pollAgain();
    byId(root, 'btn-confirm').fire('click'); await settle();
    out.robot.staleMsg = text(byId(root, 'confirm-msg'));
    // read-only page: one clear dialog, no changing label
    dyn.robot = R.states.readonly; root = await go('#/robot');
    byId(root, 'btn-take').fire('click'); await settle();
    out.robot.takeDialog = { text: text(byId(root, 'take-dialog') || { textContent: '' }), buttons: find(root, (x) => x.tagName === 'BUTTON' && /^btn-take/.test(x.attrs.id || '')).map((b) => text(b)) };
    byId(root, 'btn-take-cancel').fire('click'); await settle();
    out.robot.afterCancel = { dialog: !!byId(root, 'take-dialog'), posts: posts.filter((p) => p.body.action === 'take_control').length };
    byId(root, 'btn-take').fire('click'); await settle();
    byId(root, 'btn-take-confirm').fire('click'); await settle();
    out.robot.takePosts = posts.filter((p) => p.body.action === 'take_control').map((p) => p.body);
    // nobody controls yet: one click, no dialog
    dyn.robot = R.states.nobody; root = await go('#/robot');
    byId(root, 'btn-take').fire('click'); await settle();
    out.robot.takeFree = { dialog: !!byId(root, 'take-dialog'), last: posts.filter((p) => p.body.action === 'take_control').slice(-1)[0].body };
    // before the first poll has answered: connecting..., no read-only / error state
    dyn.robot = null; root = await go('#/robot');
    out.robot.connecting = { text: text(root), hasReadOnly: /Read-only|read-only page/.test(text(root)), hasError: /No answer|failed/.test(text(root)) };
    dyn.robot = R.states.idle;
    // form values survive a reload; speed defaults to 1.0; an invalid speed says why
    root = await go('#/robot');
    byId(root, 'src-speed').value = '0.4'; byId(root, 'src-speed').fire('input');
    byId(root, 'src-start').value = '3'; byId(root, 'src-start').fire('input');
    root = await go('#/robot?x=1');
    out.robot.persisted = { speed: byId(root, 'src-speed').value, start: byId(root, 'src-start').value };
    store.vla_hub_robot_form = JSON.stringify({ speed: 'abc' });
    root = await go('#/robot?y=1');
    out.robot.speedDefault = byId(root, 'src-speed').value;
    out.robot.planEnabledByDefault = byId(root, 'btn-plan').disabled === false;
    byId(root, 'src-speed').value = '2'; byId(root, 'src-speed').fire('input');
    out.robot.badSpeed = { msg: text(byId(root, 'speed-msg')), planDisabled: byId(root, 'btn-plan').disabled };
    byId(root, 'src-speed').value = '1.0'; byId(root, 'src-speed').fire('input');
    // ---- section C: ONE Software stop (top bar); the job card has none; the top bar learns about a job in the same update
    {
      const C = (out.robot.oneStop = { jobCard: {} });
      for (const st of ['planning', 'awaiting_confirm', 'approach_wait', 'approaching', 'replay_wait', 'replaying']) {
        dyn.robot = R.states[st]; root = await go('#/robot');
        C.jobCard[st] = { stopButtons: find(root, (x) => x.tagName === 'BUTTON' && /Software stop/i.test(text(x))).length, robotStopIds: find(root, (x) => /^robot-stop/.test(x.attrs.id || '')).length, hasCard: !!byId(root, 'job-card') };
      }
      dyn.robot = R.states.idle; dyn.jobs = null; await go('#/datasets'); await pollAgain();
      C.hiddenBefore = stopHidden();
      const soon0 = window.VH.pollJobsSoon; let soonCalls = 0;
      window.VH.pollJobsSoon = (...a) => { soonCalls++; return soon0(...a); };
      const jobsFetches = () => fetched.filter((f) => f === 'GET /api/jobs').length, j0 = jobsFetches();
      dyn.robot = R.states.approaching; root = await go('#/robot');                     // NO jobs poll has run: only the Robot page has seen the job
      C.firstSight = { hidden: stopHidden(), cap: text(elements['global-stop-cap']), jobsPolled: jobsFetches() - j0, soonCalls };
      await pollAgain();                                                                // the jobs poll answers "idle": it must not hide the stop
      C.afterIdlePoll = { hidden: stopHidden(), cap: text(elements['global-stop-cap']), jobsPolled: jobsFetches() - j0 };
      dyn.robot = R.states.idle; await pollAgain(); await pollAgain();                  // the page sees the job end: the top bar follows
      C.afterEnd = stopHidden();
      window.VH.pollJobsSoon = soon0;
      // mock job: the caption names the target and says it is not an emergency stop; a real job gets the E-STOP caption
      dyn.robot = R.states.replaying; root = await go('#/robot');
      C.mockReplaying = text(elements['global-stop-cap']);
      dyn.robot = R.states.idle; await pollAgain(); await pollAgain(); await go('#/datasets'); await pollAgain();
    }
    // stack stop is disabled while a job is active
    dyn.robot = R.states.approaching; root = await go('#/robot');
    out.robot.stopStackActive = { disabled: byId(root, 'btn-stack-stop').disabled, hint: text(byId(root, 'stop-stack-hint') || { textContent: '' }), cap: text(elements['global-stop-cap']) };
    dyn.robot = R.states.idle; root = await go('#/robot');
    out.robot.stopStackIdle = { disabled: byId(root, 'btn-stack-stop').disabled, statusLine: text(byId(root, 'status-line')), mockRow: text(byId(root, 'mock-stack-row')), rowInStatus: inside(byId(root, 'btn-stack-stop'), 'robot-status') };
    dyn.robot = R.states.no_stack; root = await go('#/robot');
    out.robot.noStack = text(byId(root, 'mock-stack-row'));
    dyn.robot = R.states.ros_unavailable; root = await go('#/robot');
    out.robot.rosLine = text(byId(root, 'status-line'));
    dyn.robot = R.states.starting; root = await go('#/robot');
    out.robot.startingLine = text(byId(root, 'mock-stack-row'));
    dyn.robot = R.states.exited; root = await go('#/robot');
    out.robot.exitedLine = text(byId(root, 'mock-stack-row'));
    // stale arms: a stopped stack / an old joint state is greyed and the action server is unknown
    dyn.robot = R.states.stack_stopped; root = await go('#/robot');
    out.robot.armsStopped = text(byId(root, 'robot-status'));
    dyn.robot = R.states.joint_stale; root = await go('#/robot');
    out.robot.armsStale = text(byId(root, 'robot-status'));
    dyn.robot = R.states.idle; root = await go('#/robot');
    out.robot.armsFresh = text(byId(root, 'robot-status'));
    // a replay record as the source of a plan
    byId(root, 'src-type').value = 'run'; byId(root, 'src-type').fire('change');
    byId(root, 'src-run').value = fx.ids.replayRecord; byId(root, 'src-run').fire('change');
    byId(root, 'btn-plan').fire('click'); await settle();
    out.robot.replayRecordPlan = text(byId(root, 'robot-plan'));
    // step 1 without an approach estimate
    dyn.robot = R.states.awaiting_noest; root = await go('#/robot');
    out.robot.step1NoEstimate = text(byId(root, 'step-confirm'));
    // entry points
    dyn.robot = R.states.idle;
    root = await go('#/episode/' + encodeURIComponent(fx.ids.dataset) + '/1');
    out.robot.episodeLink = (byId(root, 'replay-on-robot') || { attrs: {} }).attrs.href || null;
    root = await go('#/run/' + encodeURIComponent(fx.ids.run));
    out.robot.runLink = (byId(root, 'replay-on-robot') || { attrs: {} }).attrs.href || null;
    root = await go('#/run/' + encodeURIComponent(fx.ids.bag));
    out.robot.bagLink = !!byId(root, 'replay-on-robot');
    root = await go('#/robot?dataset=' + encodeURIComponent(fx.ids.dataset) + '&episode=1');
    out.robot.prefill = { dataset: byId(root, 'src-dataset').value, episode: byId(root, 'src-episode').value };
    root = await go('#/robot?run=' + encodeURIComponent(fx.ids.run));
    out.robot.prefillRun = { type: byId(root, 'src-type').value, run: byId(root, 'src-run').value };
    // ---- real target (phase 4)
    const RS = R.real_states, realOut = (out.robot.real = {});
    const lastPost = (action) => posts.filter((q) => q.path === '/api/robot/action' && q.body.action === action).slice(-1)[0];
    const holdFull = async (btn, t0) => { nowVal = t0; btn.fire('mousedown'); nowVal = t0 + 500; runRaf(nowVal); nowVal = t0 + 1700; runRaf(nowVal); await settle(); };
    store.vla_hub_robot_form = JSON.stringify({ target: 'real', arm: 'arm_left' });
    dyn.robot = RS.checks_fail; root = await go('#/robot');
    realOut.checksFail = { banner: text(byId(root, 'real-banner')), bannerHidden: byId(root, 'real-banner').hidden, panel: text(byId(root, 'real-panel')), enableDisabled: byId(root, 'btn-enable-real').disabled,
      hint: text(byId(root, 'enable-hint')), badgeHidden: elements['real-badge'].hidden, badge: text(elements['real-badge']), speed: byId(root, 'src-speed').value, speedMax: byId(root, 'src-speed').attrs.max };
    const nE0 = posts.length;
    await holdFull(byId(root, 'btn-enable-real'), 20000);
    realOut.holdWhileChecksFail = posts.slice(nE0).filter((q) => q.body.action === 'enable_real').length;
    dyn.robot = RS.ready; root = await go('#/robot');
    realOut.ready = { enableDisabled: byId(root, 'btn-enable-real').disabled, panel: text(byId(root, 'real-panel')), banner: text(byId(root, 'real-banner')) };
    const nE1 = posts.length;
    nowVal = 30000; byId(root, 'btn-enable-real').fire('mousedown'); nowVal = 30800; runRaf(nowVal); byId(root, 'btn-enable-real').fire('mouseup'); await settle();
    realOut.earlyReleaseEnable = posts.slice(nE1).filter((q) => q.body.action === 'enable_real').length;
    await holdFull(byId(root, 'btn-enable-real'), 40000);
    realOut.enablePost = lastPost('enable_real').body;
    dyn.robot = RS.readonly; root = await go('#/robot');
    realOut.readonly = { enableDisabled: byId(root, 'btn-enable-real').disabled, hint: text(byId(root, 'enable-hint')) };
    dyn.robot = RS.unresolved; root = await go('#/robot');
    realOut.unresolved = { text: text(byId(root, 'real-panel')), enableDisabled: byId(root, 'btn-enable-real').disabled };
    dyn.robot = RS.enabled; root = await go('#/robot');
    realOut.enabled = { panel: text(byId(root, 'real-panel')), banner: text(byId(root, 'real-banner')), bannerClass: byId(root, 'real-banner').className, hasDisable: !!byId(root, 'btn-disable-real'), hasEnable: !!byId(root, 'btn-enable-real'),
      badge: text(elements['real-badge']), stopCap: text(elements['global-stop-cap']) };
    const nD = posts.length;
    byId(root, 'btn-disable-real').fire('click'); await settle();
    realOut.disablePost = posts.slice(nD).map((q) => q.body);
    // plan + start on the enabled real target: the epoch goes with the start
    byId(root, 'btn-plan').fire('click'); await settle();
    realOut.startReady = { disabled: byId(root, 'btn-start').disabled, hint: text(byId(root, 'start-hint')) };
    const nS1 = posts.length;
    byId(root, 'btn-start').fire('click'); await settle();
    realOut.startPost = posts.slice(nS1).map((q) => q.body);
    // a plan whose path check failed cannot be started; one that passed shows the numbers
    dyn.planDoc = Object.assign({}, R.plan, { path_check: { required: true, ok: false, detail: 'tool would hit the table', approach_max_deg: 30, approach_deg: [1, 2, 45.5, 0, 0, 3] } });
    byId(root, 'btn-plan').fire('click'); await settle();
    realOut.pathBad = { plan: text(byId(root, 'robot-plan')), startDisabled: byId(root, 'btn-start').disabled, hint: text(byId(root, 'start-hint')) };
    dyn.planDoc = Object.assign({}, R.plan, { path_check: { required: true, ok: true, detail: 'no collision', approach_max_deg: 30, approach_deg: [1, 2, 3, 0, 0, 3] } });
    byId(root, 'btn-plan').fire('click'); await settle();
    realOut.pathOk = { plan: text(byId(root, 'robot-plan')), startDisabled: byId(root, 'btn-start').disabled };
    dyn.planDoc = null;
    // real job: confirm carries the epoch; hold buttons too; the enable drops while a question is open
    dyn.robot = RS.await_confirm; root = await go('#/robot');
    realOut.step1 = { text: text(byId(root, 'real-banner')) + ' | ' + text(byId(root, 'step-confirm')), cap: text(elements['global-stop-cap']) };
    const nC = posts.length;
    byId(root, 'btn-confirm').fire('click'); await settle();
    realOut.confirmPost = posts.slice(nC).map((q) => q.body);
    dyn.robot = RS.await_approach; await pollAgain();
    const nC2 = posts.length;
    await holdFull(byId(root, 'btn-approach'), 50000);
    realOut.approachPost = posts.slice(nC2).map((q) => q.body);
    dyn.robot = RS.dropped; await pollAgain();
    realOut.dropped = { text: text(byId(root, 'step-approach')), hasHold: !!byId(root, 'btn-approach'), hasConfirm: !!byId(root, 'btn-confirm'), hasAbort: !!byId(root, 'btn-abort') };
    dyn.robot = RS.finished_unverified; root = await go('#/robot');
    realOut.unverified = { text: text(byId(root, 'job-card')), hasBlock: !!byId(root, 'estop-block-job'), blockClass: (byId(root, 'estop-block-job') || { className: '' }).className };
    dyn.robot = RS.finished_not_cancelled; root = await go('#/robot');
    realOut.notCancelled = { hasBlock: !!byId(root, 'estop-block-job') };
    dyn.robot = RS.finished_verified; root = await go('#/robot');
    realOut.verified = { text: text(byId(root, 'job-card')), hasBlock: !!byId(root, 'estop-block-job') };
    dyn.robot = RS.finished_completed_real; root = await go('#/robot');
    realOut.completedReal = { hasBlock: !!byId(root, 'estop-block-job'), text: text(byId(root, 'job-card')) };
    // ---- round 4 (U1-U5, D1)
    const r4 = (realOut.r4 = {});
    const cardTexts = {};
    for (const [k, st] of [['confirm', 'await_live_pc'], ['approach', 'await_live_pc_approach'], ['replay', 'await_live_pc_replay']]) {
      dyn.robot = RS[st]; root = await go('#/robot');
      cardTexts[k] = { card: text(byId(root, 'step-' + k)), pcId: !!byId(root, 'path-check'), hasMissing: !!byId(root, 'path-check-missing') };
    }
    r4.cards = cardTexts;
    dyn.robot = RS.await_no_pc; root = await go('#/robot');
    r4.noPc = { card: text(byId(root, 'step-confirm')), hasMissing: !!byId(root, 'path-check-missing') };
    dyn.robot = RS.await_mock_with_check; root = await go('#/robot');
    r4.mockWithCheck = { card: text(byId(root, 'step-confirm')) };
    dyn.robot = R.states.awaiting_confirm; root = await go('#/robot');
    r4.mockWithoutCheck = { card: text(byId(root, 'step-confirm')) };
    // the plan card of the real target before the job: placeholder, not "not reported"
    store.vla_hub_robot_form = JSON.stringify({ target: 'real', arm: 'arm_left' });
    dyn.robot = RS.enabled; root = await go('#/robot');
    dyn.planDoc = Object.assign({}, R.plan, { path_check: R.placeholder });
    byId(root, 'btn-plan').fire('click'); await settle();
    r4.planPlaceholder = text(byId(root, 'robot-plan'));
    dyn.planDoc = null;
    // U2 / U3: the status chip and the heading pill agree with the real state
    const chips = {};
    for (const k of ['ready', 'enabled', 'await_live_pc', 'moving', 'finished_completed_real']) {
      dyn.robot = RS[k]; root = await go('#/robot');
      chips[k] = { status: text(byId(root, 'status-line')), pill: text(byId(root, 'robot-mode-chip')), banner: text(byId(root, 'real-banner')) };
    }
    dyn.robot = RS.ready; root = await go('#/robot'); dyn.robot = RS.enabled; await pollAgain();            // switching the enable on while the page is open (same page, polled)
    chips.liveSwitch = { status: text(byId(root, 'status-line')), pill: text(byId(root, 'robot-mode-chip')), banner: text(byId(root, 'real-banner')) };
    dyn.robot = RS.ready; await pollAgain();
    chips.liveSwitchOff = { status: text(byId(root, 'status-line')), pill: text(byId(root, 'robot-mode-chip')), banner: text(byId(root, 'real-banner')) };
    r4.chips = chips;
    // U5: the awaited confirmation is brought into view once per question; the requirement list folds while a job is active
    scrolled.length = 0;
    dyn.robot = RS.enabled; root = await go('#/robot');
    r4.reqIdle = { open: byId(root, 'real-requirements-box').open, hasList: !!byId(root, 'real-requirements') };
    dyn.robot = RS.await_live_pc; root = await go('#/robot');
    r4.scrollFirst = scrolled.filter((x) => x.id === 'job-card').length;
    r4.reqActive = { open: byId(root, 'real-requirements-box').open, hasList: !!byId(root, 'real-requirements'), summary: text(byTag(byId(root, 'real-requirements-box'), 'summary')[0]) };
    await pollAgain(); await pollAgain();
    r4.scrollSameNonce = scrolled.filter((x) => x.id === 'job-card').length;
    dyn.robot = RS.await_live_pc_approach; await pollAgain();
    r4.scrollNextStep = scrolled.filter((x) => x.id === 'job-card').length;
    // D1: a late downgrade of the result keeps nothing of the old status
    dyn.robot = RS.finished_completed_real; root = await go('#/robot');
    r4.resultBefore = text(byId(root, 'job-status')) + ' | ' + text(byId(root, 'job-reason'));
    dyn.robot = RS.finished_failed_real; await pollAgain();
    r4.resultAfter = text(byId(root, 'job-status')) + ' | ' + text(byId(root, 'job-reason'));
    // U4: a refused stack start / stop shows its message on the page, also after the next poll
    store.vla_hub_robot_form = JSON.stringify({ target: 'mock' });
    dyn.robot = R.states.no_stack; root = await go('#/robot');
    dyn.stackFail = "ROS domain 143 is not free: 1 node(s) present: ['/vla_hub_guard']";
    byId(root, 'btn-stack-start').fire('click'); await settle();
    r4.stackStart = text(byId(root, 'stack-msg'));
    await pollAgain(); await pollAgain();
    r4.stackStartAfterPoll = text(byId(root, 'stack-msg'));
    dyn.robot = R.states.idle; await pollAgain();
    r4.stackMsgOtherState = text(byId(root, 'stack-msg'));
    dyn.stackFail = 'the stack is not owned by this hub';
    byId(root, 'btn-stack-stop').fire('click'); await settle(); await pollAgain();
    r4.stackStop = text(byId(root, 'stack-msg'));
    dyn.stackFail = null;
    byId(root, 'btn-stack-stop').fire('click'); await settle(); await pollAgain();
    r4.stackStopOk = text(byId(root, 'stack-msg'));
    store.vla_hub_robot_form = JSON.stringify({ target: 'real', arm: 'arm_left' });
    // header marker while a real job runs
    dyn.jobs = { jobs: [], rerun: { running: false }, robot: { job_state: 'replaying', stacks: {}, job: { state: 'replaying', target: 'real', real: true, t: 3, total: 10 } } };
    await go('#/datasets'); await pollAgain();
    realOut.header = { badge: text(elements['real-badge']), hidden: elements['real-badge'].hidden, cap: text(elements['global-stop-cap']) };
    dyn.jobs = null; await pollAgain();
    // leaving the Robot page while this page controls a real job keeps polling (the server's watchdog)
    realOut.stopHiddenBeforeMoving = stopHidden();
    dyn.robot = RS.moving; root = await go('#/robot');
    realOut.firstSightReal = { hidden: stopHidden(), cap: text(elements['global-stop-cap']), badge: text(elements['real-badge']), badgeHidden: elements['real-badge'].hidden };
    realOut.movingCap = text(elements['global-stop-cap']);
    const nPoll = fetched.length;
    await go('#/datasets');
    for (let i = 0; i < 3; i++) await pollAgain();
    realOut.keepAlivePolls = fetched.slice(nPoll).filter((f) => f === 'GET /api/robot').length;
    dyn.robot = R.states.idle; await pollAgain(); await pollAgain();
    const nPoll2 = fetched.length;
    await pollAgain(); await pollAgain();
    realOut.keepAliveStopped = fetched.slice(nPoll2).filter((f) => f === 'GET /api/robot').length;
    // a reload is a new page: new id from the server, read-only until it takes control again
    store.vla_hub_robot_form = JSON.stringify({ target: 'mock' });
    dyn.robot = R.states.idle; dyn.controller = window.VH.pageId;
    root = await go('#/robot');
    realOut.beforeReload = { ctl: text(byId(root, 'robot-control')), id: window.VH.pageId };
    window.VH.pageId = '';                                     // what a reload does: the id lived in a variable only
    root = await go('#/robot');
    realOut.afterReload = { ctl: text(byId(root, 'robot-control')), id: window.VH.pageId, hint: !!byId(root, 'reload-hint'), planDisabled: byId(root, 'btn-plan').disabled };
    dyn.controller = null;
    // header: software stop visible on every page while a job runs or a stack is up
    dyn.jobs = { jobs: [{ kind: 'quality_report', state: 'idle', params: {}, tail: [] }, { kind: 'open_rerun', state: 'idle', params: {}, tail: [] }], rerun: { running: true }, robot: { job_state: 'approaching', stacks: { mock: 'running' }, job: { state: 'approaching', target: 'mock', t: 12.2, total: 15.7 } } };
    await go('#/datasets'); await pollAgain();
    out.robot.headerStopVisible = stopHidden() === false;
    out.robot.headerBadge = { text: text(elements['job-indicator']), href: (byTag(elements['job-indicator'], 'a')[0] || { attrs: {} }).attrs.href, cap: text(elements['global-stop-cap']) };
    out.robot.viewerBoxVisible = elements['viewer-box'].hidden === false;
    // fix round 1: the same header for a MODEL run says "Model run on mock" / "Stops the running model run"; the replay texts above stay unchanged
    dyn.jobs = { jobs: [], rerun: { running: false }, robot: { job_state: 'replaying', stacks: { mock: 'running' }, job: { state: 'replaying', kind: 'policy', target: 'mock', t: 12.2, total: 60 } } };
    await go('#/datasets'); await pollAgain();
    out.robot.headerPolicy = { text: text(elements['job-indicator']), cap: text(elements['global-stop-cap']) };
    dyn.jobs = { jobs: [{ kind: 'quality_report', state: 'idle', params: {}, tail: [] }, { kind: 'open_rerun', state: 'idle', params: {}, tail: [] }], rerun: { running: true }, robot: { job_state: 'approaching', stacks: { mock: 'running' }, job: { state: 'approaching', target: 'mock', t: 12.2, total: 15.7 } } };
    await go('#/datasets'); await pollAgain();
    const nV = posts.length;
    elements['viewer-close'].fire('click'); await settle();
    out.robot.viewerClosePost = posts.slice(nV).map((p) => p.body);
    const nH = posts.length;
    elements['global-stop'].fire('click'); await settle();
    out.robot.headerStopPost = posts.slice(nH).map((p) => p.path);
    const cnt = (re) => fetched.filter((f) => re.test(f)).length;
    await go('#/runs'); await pollAgain();
    const runsBefore = cnt(/GET \/api\/runs/), ovBefore = cnt(/GET \/api\/overview/);
    dyn.jobs.robot = { job_state: 'finished', stacks: { mock: 'running' }, job: { state: 'finished', target: 'mock', run_id: 'run-a' } };
    await pollAgain(); await pollAgain();
    out.robot.refreshOnFinish = { runsFetches: cnt(/GET \/api\/runs/) - runsBefore, overviewFetches: cnt(/GET \/api\/overview/) - ovBefore };
    const runsMid = cnt(/GET \/api\/runs/);
    await pollAgain();
    out.robot.noRefreshTwice = cnt(/GET \/api\/runs/) === runsMid;
    dyn.jobs.robot = { job_state: 'idle', stacks: { mock: 'none' }, job: { state: 'idle' } }; dyn.jobs.rerun = { running: false }; await pollAgain();
    out.robot.headerStopHiddenWhenIdle = stopHidden() === true && elements['viewer-box'].hidden === true;
    dyn.jobs = null;
  }

  // ---- "Run with the terminal script" card (script_run.js): form, command, confirmation card, live console and keys, finished test run
  {
    const SC = out.script = {};
    const reply = (obj, status) => ({ status: status || 200, ok: !status || status < 400, json: async () => obj });
    const MODES = [{ id: 'test', label: 'Test: the arm does not move', moves: false, speed: false }, { id: 'step_half', label: 'Step by step, half speed', moves: true, speed: true },
      { id: 'cont_half', label: 'Continuous, half speed', moves: true, speed: true }, { id: 'full', label: 'Full speed', moves: true, speed: false }];
    const calls = [];
    let flapsModel = false;
    dyn.scriptApi = (b) => {
      calls.push(b);
      if (b.action === 'script_run_preview') {
        if (b.spec.model_id === 'no-profile-model') return reply({ ok: false, message: 'model has no script-run profile', no_profile: true }, 404);
        const real = b.spec.target === 'real';
        const names = Object.assign({ joint_states_topic: '/joint_states', arm_prefix: 'arm_right_', head_topic: '/camera/color/image_raw/compressed', wrist_topic: '/arm_right/gripper_camera/image_raw/compressed', controller: '/arm_right_trajectory_controller/follow_joint_trajectory' }, b.spec.names || {});
        const dom = real ? ((b.spec.ros || {}).domain_id !== undefined ? b.spec.ros.domain_id : 11) : 143;
        return reply({ ok: true, spec_digest: 'd:' + JSON.stringify(b.spec), ok_: true, argv: ['py', 'gr00t_real_infer.py'], command_line: 'cd /drive/rebel_flap_gr00t && ROS_DOMAIN_ID=' + dom + ' ROS_LOCALHOST_ONLY=1 py gr00t_real_infer.py --head-topic ' + names.head_topic + ' --mode ' + b.spec.mode + (b.spec.speed ? ' --speed-scale ' + b.spec.speed : '') + (b.spec.flaps ? ' --goal-sequence ' + b.spec.flaps.join(',') : ''),
          env: { ROS_DOMAIN_ID: String(dom), ROS_LOCALHOST_ONLY: '1' }, checks: [{ id: 'server', ok: true, blocking: true, text: 'the inference server of the model is ready on port 5599' }, { id: 'ros_domain', ok: true, blocking: false, text: 'ROS_DOMAIN_ID=' + dom }].concat(dyn.scriptProblem ? [{ id: 'script', ok: false, blocking: true, text: dyn.scriptProblem }] : []),
          problems: dyn.scriptProblem ? [dyn.scriptProblem] : [], ok: !dyn.scriptProblem, moves: b.spec.mode !== 'test', mode: b.spec.mode, mode_label: (MODES.find((m) => m.id === b.spec.mode) || {}).label, target: b.spec.target, real, model_id: b.spec.model_id,
          arm: 'arm_right', names, defaults: names, flaps: b.spec.flaps || null, speed: b.spec.speed || null, guide: { available: true, refs: ['train_head_start.jpg', 'train_wrist_right_start.jpg'] }, needs_confirmation: b.spec.mode !== 'test',
          server: { state: 'ready' }, profile: { modes: MODES, flaps: flapsModel, flap_names: ['LidFront', 'LidBack', 'LidRight', 'LidLeft'], speeds: [0.25, 0.5, 1.0], has_guide: true },
          targets: [{ name: 'mock', kind: 'mock', allow_script_runs: true, ros_domain_id: 143, ros_localhost_only: 1 }, { name: 'real', kind: 'real', allow_script_runs: true, ros_domain_id: 11, ros_localhost_only: 1 }],
          ros_editable: real, names_editable: real, stacks: [{ pid: 4242, ros_domain_id: '15', ros_localhost_only: '0' }], target_ros: { ros_domain_id: real ? 11 : 143, ros_localhost_only: 1 } });
      }
      if (b.action === 'script_run_start') return dyn.scriptStartFail ? reply({ ok: false, message: dyn.scriptStartFail, refused: true }, 409) : reply({ ok: true, run_id: '20261115_101010', run_dir: '/store/script_runs/20261115_101010', pid: 1 });
      if (b.action === 'script_run_history') return reply({ ok: true, runs: [{ run_id: '20261115_090000', started_iso: '2026-11-15T09:00:00', model: 'runA-10k', mode: 'test', mode_label: 'Test: the arm does not move', target: 'mock', state: 'finished', end_kind: 'stopped', ended_by: 'stopped by Stop now (Ctrl+C) (exit code 130)', exit_code: 130 }] });
      return reply({ ok: true, message: 'Ctrl+C was sent to the script' });
    };
    const base = JSON.parse(JSON.stringify(fx.robot.states.idle));
    const srDoc = (o) => Object.assign({ available: true, problem: null, state: 'idle' }, o);
    const runDoc = (o) => srDoc(Object.assign({ state: 'running', run_id: '20261115_101010', run_dir: '/store/script_runs/20261115_101010', mode: 'step_half', mode_label: 'Step by step, half speed', target: 'mock', real: false, model: 'runA-10k', moves: true,
      argv: ['py'], command_line: 'cd /drive && py gr00t_real_infer.py --execute --step', started_iso: '2026-11-15T10:10:10', ended_iso: null, exit_code: null, end_kind: null, ended_by: null, stop_requested: null, note: null, keys: [], flaps_model: false, prompt: null, snap: [],
      full: 'hello world\n' }, o || {}));
    const setStatus = (doc) => { const d = JSON.parse(JSON.stringify(base)); d.script_run = doc; dyn.robot = d; };
    const tick = async () => { for (const fn of timers.splice(0)) await fn(); await settle(); };
    setStatus(srDoc());
    dyn.controller = null;
    root = await go('#/robot?model=' + encodeURIComponent('runA-10k'));
    await settle(); await tick();
    let card = byId(root, 'script-run-slot') ? byId(byId(root, 'script-run-slot'), 'script-run-card') : null;
    SC.present = !!card;
    SC.title = text(byId(root, 'robot-tab-label-script')); SC.titleAttr = byId(root, 'robot-tab-script').attrs.title;
    SC.intro = card ? text(byId(card, 'sr-intro')) : null;
    SC.introHelp = card ? find(byId(card, 'sr-intro'), (x) => x.className === 'help').map((x) => x.attrs.title).join(' ') : null;
    const foldOf = (id) => { const d = byId(card, id); return d ? { tag: d.tagName, open: d.open, summary: text(d.children[0]) } : null; };
    SC.namesFold = foldOf('sr-names-fold'); SC.cmdFold = foldOf('sr-command-fold'); SC.checksFold = foldOf('sr-checks-ok-fold'); SC.historyFold = foldOf('sr-history-fold');
    SC.startArea = { target: text(byId(card, 'sr-start-target')), inline: find(byId(card, 'sr-checks-open') || { children: [] }, (x) => x.tagName === 'LI').map(text), okCount: find(byId(card, 'sr-checks-ok') || { children: [] }, (x) => x.tagName === 'LI').length };
    SC.modes = card ? find(byId(card, 'sr-modes'), (x) => x.tagName === 'BUTTON').map((b) => ({ id: b.attrs.id, text: text(b), sel: /\bsel\b/.test(b.className) })) : [];
    SC.names = card ? text(byId(card, 'sr-names')) : null;
    SC.nameInputsMock = card ? find(byId(card, 'sr-names'), (x) => x.tagName === 'INPUT').length : -1;
    SC.rosMock = card ? text(byId(card, 'sr-ros')) : null;
    SC.cmdTest = card ? text(byId(card, 'sr-command')) : null;
    SC.checks = card ? text(byId(card, 'sr-checks')) : null;
    SC.startDisabled = card ? byId(card, 'sr-start').disabled : null;
    SC.history = card ? text(byId(card, 'sr-history')) : null;
    SC.flapsHidden = card ? !byId(card, 'sr-flaps') : null;
    SC.speedHiddenInTest = card ? !byId(card, 'sr-speed') : null;
    // ---- mock target: a plain Start (no confirmation card) for a mode that moves
    const n0 = calls.length;
    byId(card, 'sr-mode-step_half').fire('click'); await settle(); await tick();
    SC.speedShown = !!byId(card, 'sr-speed');
    byId(card, 'sr-speed').value = '0.25'; byId(card, 'sr-speed').fire('change'); await settle(); await tick();
    SC.cmdStep = text(byId(card, 'sr-command'));
    byId(card, 'sr-start').fire('click'); await settle();
    SC.mockStart = calls.slice(n0).filter((c) => c.action === 'script_run_start');
    SC.mockConfirmCard = !!byId(card, 'sr-confirm');
    // ---- real target: names and ROS are editable, a mode that moves asks first
    byId(card, 'sr-target-real').checked = true; byId(card, 'sr-target-real').fire('change'); await settle(); await tick();
    SC.nameInputsReal = find(byId(card, 'sr-names'), (x) => x.tagName === 'INPUT').map((x) => x.attrs.id + '=' + x.value);
    SC.rosReal = { domain: byId(card, 'sr-ros-domain').value, localTag: byId(card, 'sr-ros-local').tagName, stacks: text(byId(card, 'sr-stacks')) };
    const head = byId(card, 'sr-name-head_topic'); head.value = '/dual_arm/gemini336L/rgb/image_raw'; head.fire('input'); await settle(); await tick();
    byId(card, 'sr-ros-domain').value = '15'; byId(card, 'sr-ros-domain').fire('input'); await settle(); await tick();
    SC.cmdReal = text(byId(card, 'sr-command'));
    const n1 = calls.length;
    byId(card, 'sr-start').fire('click'); await settle();
    const cc = byId(card, 'sr-confirm');
    SC.confirm = cc ? { text: text(cc), real: text(byId(cc, 'sr-confirm-real')), cmd: text(byId(cc, 'sr-confirm-command')), startDisabled: byId(cc, 'sr-confirm-start').disabled, ackLabel: text(find(cc, (x) => x.tagName === 'LABEL')[0]) } : null;
    SC.startsBeforeAck = calls.slice(n1).filter((c) => c.action === 'script_run_start').length;
    byId(cc, 'sr-confirm-ack').checked = true; byId(cc, 'sr-confirm-ack').fire('change');
    SC.startDisabledAfterAck = byId(cc, 'sr-confirm-start').disabled;
    byId(cc, 'sr-confirm-start').fire('click'); await settle();
    SC.realStart = calls.slice(n1).filter((c) => c.action === 'script_run_start');
    // ---- Cancel on the confirmation card
    byId(card, 'sr-start').fire('click'); await settle();
    byId(byId(card, 'sr-confirm'), 'sr-confirm-cancel').fire('click'); await settle();
    SC.cancelled = !byId(card, 'sr-confirm');
    // ---- a blocked start says why
    dyn.scriptProblem = 'no inference server is ready for this model (state: idle): load the model first';
    byId(card, 'sr-mode-test').fire('click'); await settle(); await tick();
    SC.blocked = { startDisabled: byId(card, 'sr-start').disabled, hint: text(byId(card, 'sr-start-hint')), checks: text(byId(card, 'sr-checks')), inline: text(byId(card, 'sr-checks-open')), okFold: text(byId(card, 'sr-checks-ok-fold').children[0]) };
    dyn.scriptProblem = null;
    // ---- running: incremental output, the Enter highlight, the keys and Stop
    byId(card, 'sr-target-mock').checked = true; byId(card, 'sr-target-mock').fire('change'); await settle(); await tick();
    setStatus(runDoc());
    await tick();
    const con = () => byId(card, 'sr-console');
    SC.run1 = { state: text(byId(card, 'sr-state')), console: text(con()), enterClass: byId(card, 'sr-key-enter').className, nHidden: byId(card, 'sr-key-n').hidden, stopDisabled: byId(card, 'sr-stop').disabled, formDisabled: byId(card, 'sr-start').disabled,
      keyTexts: ['sr-key-enter', 'sr-key-n', 'sr-key-q', 'sr-stop'].map((i) => text(byId(card, i))), consoleClass: con().className };
    SC.queryParams = fetched.filter((f) => /^ROBOTQ /.test(f)).slice(-2);
    setStatus(runDoc({ prompt: '  Enter = execute this chunk (n = next flap, q = stop): ', full: 'hello world\n#0001 <script>alert(1)</script>\n  Enter = execute this chunk' }));
    await tick();
    SC.run2 = { console: text(con()), enterClass: byId(card, 'sr-key-enter').className, scripts: find(con(), (x) => x.tagName === 'SCRIPT').length };
    SC.queryParams2 = fetched.filter((f) => /^ROBOTQ /.test(f)).slice(-1);
    const n2 = calls.length;
    byId(card, 'sr-key-enter').fire('click'); await settle();
    byId(card, 'sr-key-q').fire('click'); await settle();
    byId(card, 'sr-stop').fire('click'); await settle();
    SC.keyPosts = calls.slice(n2).map((c) => c.action + (c.key ? ':' + c.key : ''));
    flapsModel = false;
    setStatus(runDoc({ state: 'stopping', note: 'stopped by Stop now (Ctrl+C): Ctrl+C was sent to the script, waiting for it to cancel the trajectory and exit', stop_requested: { why: 'stop_button' }, full: 'hello world\n#0001 <script>alert(1)</script>\n  Enter = execute this chunk' }));
    await tick();
    SC.stopping = { state: text(byId(card, 'sr-state')), keysDisabled: byId(card, 'sr-key-enter').disabled, stopDisabled: byId(card, 'sr-stop').disabled };
    // ---- a segmented model shows n; the top bar stop follows the script run
    SC.headerStop = { hidden: stopHidden(), cap: text(elements['global-stop-cap']) };
    setStatus(runDoc({ run_id: '20261115_111111', flaps_model: true, full: 'run 2\n' }));
    await tick();
    SC.run3 = { console: text(con()), nHidden: byId(card, 'sr-key-n').hidden };
    // ---- finished test run: result, snapshots next to the guide's reference photos, the guide link, history
    setStatus(runDoc({ state: 'finished', run_id: '20261115_111111', mode: 'test', moves: false, mode_label: 'Test: the arm does not move', ended_iso: '2026-11-15T10:11:00', exit_code: 130, end_kind: 'stopped', ended_by: 'stopped by Stop now (Ctrl+C) (exit code 130)', snap: ['head.png', 'wrist_right.png'], full: 'run 2\n' }));
    await tick();
    const res = byId(card, 'sr-result');
    SC.finished = { text: text(res), endChip: text(byId(card, 'sr-end-chip')), imgs: find(res, (x) => x.tagName === 'IMG').map((i) => i.attrs.src), guide: byId(card, 'sr-guide') ? byId(card, 'sr-guide').attrs.href : null, guideTarget: byId(card, 'sr-guide') ? byId(card, 'sr-guide').attrs.target : null,
      consoleLink: byId(card, 'sr-console-link') ? byId(card, 'sr-console-link').attrs.href : null, startDisabled: byId(card, 'sr-start').disabled, history: text(byId(card, 'sr-history')) };
    SC.evil = evilReport(card);
    // ---- another page controls: Start and the keys are disabled, Stop is not
    dyn.controller = 'someone-else';
    setStatus(runDoc({ full: 'x\n', run_id: '20261115_121212' }));
    await tick();
    SC.readonly = { startDisabled: byId(card, 'sr-start').disabled, hint: text(byId(card, 'sr-start-hint')), enterDisabled: byId(card, 'sr-key-enter').disabled, stopDisabled: byId(card, 'sr-stop').disabled };
    dyn.controller = null;
    // ---- a server without the API (404) or a model without a profile: no card, the rest of the page is untouched
    dyn.scriptApi = (b) => reply({ ok: false, message: 'no such API route' }, 404);
    root = await go('#/robot?model=' + encodeURIComponent('runA-10k'));
    await settle(); await tick();
    SC.oldServer = { slot: !!byId(root, 'script-run-slot'), card: !!byId(root, 'script-run-card'), modelCard: !!byId(root, 'model-run-card') };
    dyn.scriptApi = (b) => (b.action === 'script_run_preview' ? reply({ ok: false, message: 'model has no profile', no_profile: true }, 404) : reply({ ok: true }));
    root = await go('#/robot?model=' + encodeURIComponent('runB-10k'));
    await settle(); await tick();
    SC.noProfile = { card: !!byId(root, 'script-run-card'), modelCard: !!byId(root, 'model-run-card') };
    setStatus(srDoc());
    dyn.robot = fx.robot.states.idle;
  }

  // ---- script card, run options of 2026-11-16: go-start, step limit, start pose, script version, "Use" for a stack, options in the history
  {
    const O = out.scriptOpts = {};
    const reply = (obj, status) => ({ status: status || 200, ok: !status || status < 400, json: async () => obj });
    const MODES2 = [{ id: 'test', label: 'Test: the arm does not move', moves: false, speed: false, go_start: false },
      { id: 'cont_half', label: 'Continuous, half speed', moves: true, speed: true, go_start: true }];
    const calls = [];
    const LAST = { q: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], run_id: '20261116_110000', ended_iso: '2026-11-16T11:30:00' };
    dyn.scriptApi = (b) => {
      calls.push(b);
      if (b.action === 'script_run_preview') {
        const sp = b.spec, real = sp.target === 'real', moving = sp.mode !== 'test';
        const goOn = moving && sp.go_start !== false;
        const steps = sp.max_steps || 1500;
        const names = { joint_states_topic: '/joint_states', arm_prefix: 'arm_right_', head_topic: '/h', wrist_topic: '/w', controller: '/c/follow_joint_trajectory' };
        return reply({ ok: true, spec_digest: 'd:' + JSON.stringify(b.spec || sp), argv: ['py', 'x.py'], command_line: 'cd /d && py x.py --mode ' + sp.mode + (goOn ? ' --go-start' : '') + (sp.max_steps ? ' --max-steps ' + sp.max_steps : '') + (sp.start_pose ? ' --start-pose=' + sp.start_pose.join(',') : ''),
          env: { ROS_DOMAIN_ID: '11', ROS_LOCALHOST_ONLY: '1' }, checks: [{ id: 'ros_domain', ok: true, blocking: false, text: 'ROS_DOMAIN_ID=' + (real ? 11 : 143) }, { id: 'script_note', ok: false, blocking: false, text: 'script version note: flap_monitor.py is a placeholder' },
            { id: 'ros_stack', ok: false, blocking: false, text: 'no ros2_control stack found with ROS_DOMAIN_ID=11' }].concat(real ? [] : [{ id: 'note_mock', ok: false, blocking: false, text: 'Needs images on both camera topics; the terminal script does not start camera playback.' }]), problems: [], ok: true, moves: moving, mode: sp.mode, mode_label: (MODES2.find((m) => m.id === sp.mode) || {}).label, target: sp.target, real, model_id: sp.model_id,
          arm: 'arm_right', names, defaults: names, flaps: sp.flaps || null, speed: null, guide: null, needs_confirmation: moving, server: { state: 'ready' },
          options: { go_start: moving ? goOn : null, max_steps: steps, max_steps_from: sp.max_steps ? 'page' : 'script default', speed_scale: 0.5, start_pose: sp.start_pose || null, first_motion: !moving ? null : (goOn ? (sp.start_pose ? 'start_pose' : 'training_start') : 'none') },
          script: { name: 'nov15', label: '15 Nov 2026 (flap selector)', sha256: 'abcdef0123456789'.repeat(4), note: 'flap_monitor.py is a placeholder' },
          profile: { modes: MODES2, flaps: true, flap_names: ['LidFront', 'LidBack', 'LidRight', 'LidLeft'], speeds: [0.25, 0.5, 1.0], has_guide: false, start_pose: true, max_steps_range: [1, 20000], steps_per_s: 15, start_pose_move_s: 8,
            joint_limits: [[-3.11, 3.11], [-1.38, 2.43], [-1.38, 2.43], [-3.11, 3.11], [-1.64, 1.64], [-3.11, 3.11]], goal_onehot: true },
          last_end_pose: LAST, targets: [{ name: 'mock', kind: 'mock' }, { name: 'real', kind: 'real' }], ros_editable: real, names_editable: real,
          stacks: [{ pid: 4242, ros_domain_id: '15', ros_localhost_only: '0' }], target_ros: { ros_domain_id: real ? 11 : 143, ros_localhost_only: 1 } });
      }
      if (b.action === 'script_run_history') return reply({ ok: true, runs: [{ run_id: '20261116_110000', started_iso: '2026-11-16T11:00:00', model: 'runA-10k', mode: 'cont_half', mode_label: 'Continuous, half speed', target: 'real', state: 'finished', end_kind: 'stopped', ended_by: 'stopped', exit_code: 0,
        flaps: ['LidBack'], options: { go_start: true, max_steps: 600, speed_scale: 0.5, start_pose: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6] }, script: { name: 'nov15', label: '15 Nov 2026', sha256: 'abcdef0123456789'.repeat(4) } }] });
      return reply({ ok: true });
    };
    const d0 = JSON.parse(JSON.stringify(fx.robot.states.idle)); d0.script_run = { available: true, problem: null, state: 'idle' }; dyn.robot = d0;
    dyn.controller = null;
    const tick = async () => { for (const fn of timers.splice(0)) await fn(); await settle(); };
    root = await go('#/robot?model=' + encodeURIComponent('runA-10k'));
    await settle(); await tick();
    const card = byId(byId(root, 'script-run-slot'), 'script-run-card');
    const lastSpec = (a) => calls.filter((c) => c.action === a).slice(-1)[0].spec;
    const foldOf2 = (c, id) => { const d = byId(c, id); return d ? { tag: d.tagName, open: d.open, summary: text(d.children[0]) } : null; };
    O.testMode = { goStart: !!byId(card, 'sr-gostart'), pose: !!byId(card, 'sr-startpose'), steps: !!byId(card, 'sr-maxsteps') };
    byId(card, 'sr-mode-cont_half').fire('click'); await settle(); await tick();
    O.moving = { goChecked: byId(card, 'sr-gostart').checked, placeholder: byId(card, 'sr-maxsteps').attrs.placeholder, hint: text(byId(card, 'sr-maxsteps-hint')), poseInputs: find(byId(card, 'sr-startpose'), (x) => x.tagName === 'INPUT').length,
      useLast: !!byId(card, 'sr-pose-last'), lastInfo: text(byId(card, 'sr-pose-last-info')), script: text(byId(card, 'sr-script')), scriptTitle: byId(card, 'sr-script').attrs.title, noOptionsNote: !byId(card, 'sr-script-note'), noteLi: byId(card, 'sr-checks-open') ? find(byId(card, 'sr-checks-open'), (x) => x.tagName === 'LI' && (x.dataset.check === 'script_note' || x.dataset.check === 'note_mock')).map((x) => ({ text: text(x), cls: x.className, ok: x.dataset.ok })) : [], hintTitle: byId(card, 'sr-maxsteps-hint').attrs.title,
      noteCount: text(card).split('flap_monitor.py is a placeholder').length - 1, checks: { inline: find(byId(card, 'sr-checks-open') || { children: [] }, (x) => x.tagName === 'LI').map(text), fold: foldOf2(card, 'sr-checks-ok-fold') }, spec: lastSpec('script_run_preview') };
    byId(card, 'sr-pose-last').fire('click'); await settle(); await tick();
    O.useLast = { vals: [1, 2, 3, 4, 5, 6].map((i) => byId(card, 'sr-pose-' + i).value), spec: lastSpec('script_run_preview'), cmd: text(byId(card, 'sr-command')) };
    byId(card, 'sr-pose-clear').fire('click'); await settle(); await tick();
    O.cleared = { vals: [1, 2, 3, 4, 5, 6].map((i) => byId(card, 'sr-pose-' + i).value), hasPose: 'start_pose' in lastSpec('script_run_preview') };
    byId(card, 'sr-maxsteps').value = '600'; byId(card, 'sr-maxsteps').fire('input'); await settle(); await tick();
    O.steps600 = { hint: text(byId(card, 'sr-maxsteps-hint')), hintTitle: byId(card, 'sr-maxsteps-hint').attrs.title, spec: lastSpec('script_run_preview') };
    byId(card, 'sr-maxsteps').value = '0'; byId(card, 'sr-maxsteps').fire('input'); await settle(); await tick();
    O.stepsBad = { msg: text(byId(card, 'sr-maxsteps-bad')), startDisabled: byId(card, 'sr-start').disabled, hasSteps: 'max_steps' in lastSpec('script_run_preview') };
    byId(card, 'sr-maxsteps').value = '600'; byId(card, 'sr-maxsteps').fire('input'); await settle(); await tick();
    byId(card, 'sr-pose-1').value = '0.5'; byId(card, 'sr-pose-1').fire('input'); await settle(); await tick();
    O.partial = { msg: text(byId(card, 'sr-pose-bad')), startDisabled: byId(card, 'sr-start').disabled, hasPose: 'start_pose' in lastSpec('script_run_preview') };
    byId(card, 'sr-pose-clear').fire('click'); await settle(); await tick();
    byId(card, 'sr-pose-last').fire('click'); await settle(); await tick();
    // the confirmation card names the first motion (real target)
    byId(card, 'sr-target-real').checked = true; byId(card, 'sr-target-real').fire('change'); await settle(); await tick();
    O.stackUse = null;
    byId(card, 'sr-stack-use-4242').fire('click'); await settle(); await tick();
    O.stackUse = { domain: byId(card, 'sr-ros-domain').value, local: byId(card, 'sr-ros-local').value, posts: calls.filter((c) => c.action === 'script_run_start').length };
    byId(card, 'sr-start').fire('click'); await settle();
    O.confirmPose = text(byId(card, 'sr-confirm-motion'));
    byId(card, 'sr-confirm-cancel').fire('click'); await settle();
    byId(card, 'sr-gostart').checked = false; byId(card, 'sr-gostart').fire('change'); await settle(); await tick();
    O.off = { poseGone: !byId(card, 'sr-startpose'), sentence: text(byId(card, 'sr-gostart-off')), help: find(byId(card, 'sr-gostart-off'), (x) => x.className === 'help').map((x) => x.attrs.title).join(' '), spec: lastSpec('script_run_preview') };
    byId(card, 'sr-start').fire('click'); await settle();
    O.confirmNone = text(byId(card, 'sr-confirm-motion'));
    byId(card, 'sr-confirm-cancel').fire('click'); await settle();
    byId(card, 'sr-gostart').checked = true; byId(card, 'sr-gostart').fire('change'); await settle(); await tick();
    byId(card, 'sr-pose-clear').fire('click'); await settle(); await tick();
    byId(card, 'sr-start').fire('click'); await settle();
    O.confirmTraining = text(byId(card, 'sr-confirm-motion'));
    byId(card, 'sr-confirm-cancel').fire('click'); await settle();
    O.history = text(byId(card, 'sr-history'));
    O.saved = JSON.parse(sessionStorage.getItem('vla_hub_script_run_form:runA-10k'));
    root = await go('#/robot?model=' + encodeURIComponent('runA-10k'));
    await settle(); await tick();
    const card2 = byId(byId(root, 'script-run-slot'), 'script-run-card');
    O.remembered = { maxSteps: byId(card2, 'sr-maxsteps') ? byId(card2, 'sr-maxsteps').value : null, mode: /\bsel\b/.test(byId(card2, 'sr-mode-cont_half').className) };
    dyn.scriptApi = (b) => reply({ ok: false, message: 'no such API route' }, 404);
  }

  // ---- workflow of 2026-11-16 (evening): page order (D), stop a server started outside (A), switch (A), bag box (B), ROS values from the stack (E), tab title (F)
  {
    const W = out.workflow = {};
    const reply = (obj, status) => ({ status: status || 200, ok: !status || status < 400, json: async () => obj });
    const tick = async () => { for (const fn of timers.splice(0)) await fn(); await settle(); };
    const orderOf = (r) => { const ids = ['robot-strip', 'model-run-card', 'robot-tabs', 'real-stack-box']; return ids.map((id) => r.children.findIndex((c) => c.attrs.id === id || !!byId(c, id))); };
    const tabOrderOf = (r) => { const tabs = byId(r, 'robot-tabs'); const ids = ['script-run-slot', 'policy-run-card', 'robot-targets', 'src-type']; return ids.map((id) => tabs.children.findIndex((c) => c.attrs.id === id || !!byId(c, id))); };
    const GFOREIGN = (o) => Object.assign({ backend: 'groot', label: 'GR00T', unit: 'groot-server', pid: 99, port: 5555, stop_command: 'systemctl --user stop groot-server', identity: { checkpoint: '/ck/modelX/checkpoint-100', step: 100 }, model: 'modelX', step: 100, answers: true }, o || {});
    const FOREIGN_SRV = (o) => Object.assign({}, IDLE_SRV, { state: 'foreign', foreign: [GFOREIGN(o)] });
    const calls = [];
    let bagOn = null;
    const MODES = [{ id: 'test', label: 'Test: the arm does not move', moves: false, speed: false, go_start: false }, { id: 'cont_half', label: 'Continuous, half speed', moves: true, speed: true, go_start: true }];
    dyn.W = { stacks: [{ pid: 4242, ros_domain_id: '15', ros_localhost_only: '0' }] };
    dyn.scriptApi = (b) => {
      calls.push(b);
      if (b.action === 'script_run_preview') {
        const sp = b.spec, real = sp.target === 'real', moving = sp.mode !== 'test';
        const topics = ['/joint_states', '/h', '/w'].concat(real ? ['/igus_rebel_right/hardware_state'] : []);
        const names = { joint_states_topic: '/joint_states', arm_prefix: 'arm_right_', head_topic: '/h', wrist_topic: '/w', controller: '/c/follow_joint_trajectory' };
        return reply({ ok: true, argv: ['py'], command_line: 'cd /d && py x.py --mode ' + sp.mode, env: { ROS_DOMAIN_ID: String(sp.ros ? sp.ros.domain_id : (real ? 11 : 143)), ROS_LOCALHOST_ONLY: '1' }, checks: [], problems: [], ok: true, moves: moving, mode: sp.mode,
          mode_label: (MODES.find((m) => m.id === sp.mode) || {}).label, target: sp.target, real, model_id: sp.model_id, arm: 'arm_right', names, defaults: names, flaps: null, speed: null, guide: null, needs_confirmation: moving, server: { state: 'ready' },
          options: { go_start: moving ? true : null, max_steps: 1500, max_steps_from: 'script default', speed_scale: 0.5, start_pose: null, first_motion: moving ? 'training_start' : null },
          script: { name: 'nov09', label: '9 Nov 2026', sha256: 'abcdef0123456789'.repeat(4), note: null },
          profile: { modes: MODES, flaps: false, flap_names: [], speeds: [0.25, 0.5, 1.0], has_guide: false, start_pose: false, max_steps_range: [1, 20000], steps_per_s: 15, start_pose_move_s: 8, joint_limits: [], goal_onehot: false },
          bag: { on: !!sp.record_bag, dir: '/store/script_runs/20261116_120000/bag', topics, argv: ['ros2', 'bag', 'record'], command_line: 'ros2 bag record', ros2: '/opt/ros/humble/bin/ros2', free_bytes: 50e9 },
          last_end_pose: null, targets: [{ name: 'mock', kind: 'mock', ros_domain_id: 143, ros_localhost_only: 1 }, { name: 'real', kind: 'real', ros_domain_id: 11, ros_localhost_only: 1 }], ros_editable: real, names_editable: real,
          stacks: dyn.W.stacks, target_ros: { ros_domain_id: real ? 11 : 143, ros_localhost_only: 1 } });
      }
      if (b.action === 'script_run_history') return reply({ ok: true, runs: [{ run_id: '20261116_110000', catalog_id: 'real_infer_20261116_110005', started_iso: '2026-11-16T11:00:00', model: 'runA-10k', mode: 'cont_half', mode_label: 'Continuous, half speed', target: 'real', state: 'finished', end_kind: 'finished', ended_by: 'the script ended by itself (exit code 0)',
        options: { go_start: true, max_steps: 600, speed_scale: 0.5 }, script: { name: 'nov09', label: '9 Nov 2026', sha256: 'ab'.repeat(32) }, bag: { state: 'saved', size_bytes: 2.5e9, duration_s: 90 } }] });
      return reply({ ok: true, run_id: '20261116_120000' });
    };
    const base = JSON.parse(JSON.stringify(fx.robot.states.idle));
    const setStatus = (doc) => { const d = JSON.parse(JSON.stringify(base)); d.script_run = doc; dyn.robot = d; };
    setStatus({ available: true, problem: null, state: 'idle' });
    dyn.controller = null;
    for (const k of Object.keys(store)) if (k.startsWith('vla_hub_script_run_form')) delete store[k];
    // ---- D: the page of a model is about running that model; the order is model card, script card, own-client card, then the rest
    dyn.modelServer = IDLE_SRV; window.VH.modelServerForget();
    let root = await go('#/robot?model=runA-10k'); await settle(); await tick();
    W.heading = text(byId(root, 'robot-heading'));
    W.order = orderOf(root);
    W.tabOrder = tabOrderOf(root);
    W.tabLabels = ['script', 'policy', 'replay'].map((k) => text(byId(root, 'robot-tab-label-' + k)));
    W.mockOnlyInThisVersion = text(root).split('mock only in this version').length - 1;
    W.policyCard = text(byId(root, 'policy-run-card'));
    W.noReplayHeading = !text(root).includes('Robot replay ');
    W.modelCardHasNoPolicyForm = !byId(byId(root, 'model-run-card'), 'pol-form');
    root = await go('#/robot'); await settle();
    W.plain = { h1: text(find(root, (x) => x.tagName === 'H1')[0]).trim(), chip: text(byId(root, 'robot-mode-chip')), card: !!byId(root, 'model-run-card'), policyCard: !!byId(root, 'policy-run-card') };
    // ---- the three ways to run are tabs: the default, the remembered one, the tab of a running job, the hidden panels stay in the DOM
    {
      const tabSel = (r) => ['script', 'policy', 'replay'].map((k) => ({ k, sel: byId(r, 'robot-tab-' + k).attrs['aria-selected'], hidden: byId(r, 'robot-panel-' + k).hidden, tabindex: byId(r, 'robot-tab-' + k).attrs.tabindex }));
      const runChip = (r, k) => find(byId(r, 'robot-tab-' + k), (x) => x.className === 'robot-tab-running').map((x) => ({ hidden: x.hidden, text: text(x) }))[0];
      const selected = (r) => tabSel(r).filter((t) => t.sel === 'true').map((t) => t.k);
      delete store.vla_hub_robot_tab;
      dyn.robot = fx.robot.states.idle;
      let r = await go('#/robot?model=runA-10k'); await settle(); await tick();
      W.tabsDefault = { sel: tabSel(r), selected: selected(r), stored: store.vla_hub_robot_tab || null, role: byId(r, 'robot-tablist').attrs.role, roles: ['script', 'policy', 'replay'].map((k) => [byId(r, 'robot-tab-' + k).attrs.role, byId(r, 'robot-panel-' + k).attrs.role, byId(r, 'robot-tab-' + k).attrs['aria-controls']]) };
      byId(r, 'robot-tab-policy').fire('click');
      W.tabsClick = { sel: tabSel(r), stored: store.vla_hub_robot_tab };
      r = await go('#/robot?model=runA-10k'); await settle(); await tick();
      W.tabsRemembered = selected(r);
      byId(r, 'robot-tab-policy').fire('keydown', { key: 'ArrowRight' });
      const k1 = selected(r)[0];
      byId(r, 'robot-tab-replay').fire('keydown', { key: 'ArrowRight' });
      const k2 = selected(r)[0];
      byId(r, 'robot-tab-script').fire('keydown', { key: 'ArrowLeft' });
      const k3 = selected(r)[0];
      byId(r, 'robot-tab-replay').fire('keydown', { key: 'Home' });
      const k4 = selected(r)[0];
      byId(r, 'robot-tab-script').fire('keydown', { key: 'End' });
      W.tabsKeys = { right: k1, wrap: k2, left: k3, home: k4, end: selected(r)[0], stored: store.vla_hub_robot_tab };
      W.tabsPanelsInDom = ['script', 'policy', 'replay'].map((k) => !!byId(r, 'robot-panel-' + k));
      byId(r, 'robot-tab-script').fire('click');
      W.tabsHiddenContent = { replayForm: !!byId(byId(r, 'robot-panel-replay'), 'src-type') && byId(r, 'robot-panel-replay').hidden, policy: !!byId(byId(r, 'robot-panel-policy'), 'policy-run-card') };
      store.vla_hub_robot_tab = 'script';
      dyn.robot = fx.robot.states.approaching; r = await go('#/robot?model=runA-10k'); await settle(); await tick();
      W.tabsReplayJob = { selected: selected(r), jobIn: !!byId(byId(r, 'robot-panel-replay'), 'robot-job') && !!byId(byId(r, 'robot-panel-replay'), 'job-card'), chipOnOwnTab: runChip(r, 'replay') };
      byId(r, 'robot-tab-script').fire('click');
      W.tabsReplayJobOtherOpen = { selected: selected(r), chip: runChip(r, 'replay'), chipPolicy: runChip(r, 'policy') };
      store.vla_hub_robot_tab = 'script';
      dyn.robot = fx.robot.states.policy_observe_live; r = await go('#/robot?model=runA-10k'); await settle(); await tick();
      W.tabsPolicyJob = { selected: selected(r), jobIn: !!byId(byId(r, 'robot-panel-policy'), 'job-card') };
      store.vla_hub_robot_tab = 'script';
      dyn.robot = fx.robot.states.policy_confirm; r = await go('#/robot?model=runA-10k'); await settle(); await tick();
      byId(r, 'robot-tab-script').fire('click');
      W.tabsWaiting = runChip(r, 'policy');
      const d1 = JSON.parse(JSON.stringify(fx.robot.states.idle)); d1.script_run = { available: true, problem: null, state: 'running', run_id: 'r1', mode: 'test', target: 'mock', moves: false, command_line: 'x', flaps: [], keys: [], out: { from: 0, to: 0, text: '', reset: false, base: 0 } };
      store.vla_hub_robot_tab = 'policy';
      dyn.robot = d1; r = await go('#/robot?model=runA-10k'); await settle(); await tick();
      W.tabsScriptRun = { selected: selected(r), chip: runChip(r, 'script') };
      dyn.robot = fx.robot.states.idle; store.vla_hub_robot_tab = 'script';
      r = await go('#/robot?model=runA-10k&dataset=ds_clean&episode=0'); await settle(); await tick();
      W.tabsEntryLink = selected(r);
      delete store.vla_hub_robot_tab;
      r = await go('#/robot'); await settle();
      W.tabsNoModel = { tablist: !!byId(r, 'robot-tablist'), replayForm: !!byId(r, 'src-type'), heading: text(byId(r, 'replay-heading')) };
      delete store.vla_hub_robot_tab;
    }
    // ---- A: a server started outside the hub: Stop this server -> inline confirmation -> Cancel / Stop it
    dyn.modelServer = FOREIGN_SRV(); window.VH.modelServerForget();
    root = await go('#/robot?model=runA-10k'); await settle(); await tick();
    const stopBtn = () => byId(root, 'model-stop-outside-groot');
    W.stopBtn = { present: !!stopBtn(), text: stopBtn() ? text(stopBtn()) : null, terminalCmd: text(byId(root, 'model-state').parentNode).includes('systemctl --user stop groot-server') };
    const n0 = posts.length;
    stopBtn().fire('click'); await settle();
    W.confirm = text(byId(root, 'model-confirm-stop'));
    W.confirmWhat = text(byId(root, 'model-confirm-what'));
    byId(root, 'model-stop-cancel').fire('click'); await settle();
    W.afterCancel = { gone: !byId(root, 'model-confirm-stop'), posts: posts.slice(n0).filter((q) => q.body.action === 'stop_outside_server').length };
    stopBtn().fire('click'); await settle();
    byId(root, 'model-stop-confirm').fire('click'); await settle(); await tick();
    W.stopPost = posts.slice(n0).filter((q) => q.body.action === 'stop_outside_server').map((q) => q.body);
    W.afterStop = { state: byId(root, 'model-status').dataset.state, msg: text(byId(root, 'model-action-msg')) };
    // a refusal is shown as the server's sentence
    dyn.modelServer = FOREIGN_SRV(); dyn.stopFail = 'a terminal inference script is running (pid 321): stop it first (Ctrl+C in its terminal)'; window.VH.modelServerForget();
    root = await go('#/robot?model=runA-10k'); await settle(); await tick();
    stopBtn().fire('click'); await settle(); byId(root, 'model-stop-confirm').fire('click'); await settle(); await tick();
    W.stopRefused = { msg: text(byId(root, 'model-action-msg')), state: byId(root, 'model-status').dataset.state };
    dyn.stopFail = null;
    // the Stop button is on the page without ?model= too (every place the notice shows)
    dyn.modelServer = FOREIGN_SRV({ model: null, step: null, identity: { checkpoint: '/x/unknown/checkpoint-5' } }); window.VH.modelServerForget();
    root = await go('#/robot'); await settle(); await tick();
    stopBtn().fire('click'); await settle();
    W.unknownConfirm = text(byId(root, 'model-confirm-what'));
    // ---- A: Switch to this model (outside server of another model): one confirmation, stop then load; a failed stop loads nothing
    dyn.modelServer = FOREIGN_SRV(); window.VH.modelServerForget();
    root = await go('#/robot?model=runA-10k'); await settle(); await tick();
    W.switchBtn = { hidden: byId(root, 'model-switch').hidden, disabled: byId(root, 'model-switch').disabled, text: text(byId(root, 'model-switch')) };
    const n1 = posts.length;
    byId(root, 'model-switch').fire('click'); await settle();
    W.switchConfirm = text(byId(root, 'model-confirm-switch'));
    byId(root, 'model-switch-cancel').fire('click'); await settle();
    W.switchCancelled = posts.length === n1;
    byId(root, 'model-switch').fire('click'); await settle();
    byId(root, 'model-switch-confirm').fire('click'); await settle(); await tick();
    W.switchPosts = posts.slice(n1).filter((q) => q.path === '/api/action').map((q) => q.body.action + (q.body.backend ? ':' + q.body.backend + ':' + q.body.pid : '') + (q.body.model ? ':' + q.body.model : ''));
    W.switchMsg = text(byId(root, 'model-action-msg'));
    dyn.modelServer = FOREIGN_SRV(); dyn.stopFail = 'the GR00T server is now pid 100, not pid 99: it was restarted'; window.VH.modelServerForget();
    root = await go('#/robot?model=runA-10k'); await settle(); await tick();
    const n2 = posts.length;
    byId(root, 'model-switch').fire('click'); await settle(); byId(root, 'model-switch-confirm').fire('click'); await settle(); await tick();
    W.switchFail = { posts: posts.slice(n2).filter((q) => q.path === '/api/action').map((q) => q.body.action), msg: text(byId(root, 'model-action-msg')) };
    dyn.stopFail = null;
    // the hub's own server of another model: unload, then load
    dyn.modelServer = Object.assign({}, IDLE_SRV, { state: 'ready', backend: 'turbovla', model: 'runB-10k', profile: 'pB', pid: 4321, unit: 'turbovla-server', port: 5556, can_unload: true, elapsed_s: 100 }); window.VH.modelServerForget();
    root = await go('#/robot?model=runA-10k'); await settle(); await tick();
    const n3 = posts.length;
    byId(root, 'model-switch').fire('click'); await settle();
    W.switchOwnConfirm = text(byId(root, 'model-confirm-what'));
    byId(root, 'model-switch-confirm').fire('click'); await settle(); await tick();
    W.switchOwnPosts = posts.slice(n3).filter((q) => q.path === '/api/action').map((q) => q.body.action);
    // the right model already loaded: no switch button; an outside server of the right model: none either
    dyn.modelServer = Object.assign({}, IDLE_SRV, { state: 'ready', backend: 'turbovla', model: 'runA-10k', profile: 'pA', pid: 4321, port: 5556, can_unload: true, elapsed_s: 100 }); window.VH.modelServerForget();
    root = await go('#/robot?model=runA-10k'); await settle(); await tick();
    W.sameOwn = byId(root, 'model-switch').hidden;
    dyn.modelServer = FOREIGN_SRV({ model: 'runA-10k', step: null }); window.VH.modelServerForget();
    root = await go('#/robot?model=runA-10k'); await settle(); await tick();
    W.sameOutside = byId(root, 'model-switch').hidden;
    dyn.modelServer = IDLE_SRV; window.VH.modelServerForget();
    // ---- B: the bag box (default by target and mode, remembered per model) and E: the ROS values of the running stack
    root = await go('#/robot?model=runA-10k'); await settle(); await tick();
    const card = byId(byId(root, 'script-run-slot'), 'script-run-card');
    const lastSpec = () => calls.filter((c) => c.action === 'script_run_preview').slice(-1)[0].spec;
    W.bagMockTest = { checked: byId(card, 'sr-bag-on').checked, label: text(byId(card, 'sr-bag')), spec: lastSpec().record_bag, off: text(byId(card, 'sr-bag-off')) };
    byId(card, 'sr-target-real').checked = true; byId(card, 'sr-target-real').fire('change'); await settle(); await tick();
    W.bagRealTest = { checked: byId(card, 'sr-bag-on').checked, spec: lastSpec().record_bag };
    byId(card, 'sr-mode-cont_half').fire('click'); await settle(); await tick();
    W.bagRealMoving = { checked: byId(card, 'sr-bag-on').checked, spec: lastSpec().record_bag, topics: text(byId(card, 'sr-bag-topics')) };
    W.ros = { domain: byId(card, 'sr-ros-domain').value, local: byId(card, 'sr-ros-local').value, note: text(byId(card, 'sr-ros-auto')), spec: lastSpec().ros || null };
    byId(card, 'sr-start').fire('click'); await settle();
    W.confirmBag = text(byId(card, 'sr-confirm-bag'));
    byId(card, 'sr-confirm-cancel').fire('click'); await settle();
    byId(card, 'sr-bag-on').checked = false; byId(card, 'sr-bag-on').fire('change'); await settle(); await tick();
    byId(card, 'sr-mode-test').fire('click'); await settle(); await tick();
    byId(card, 'sr-mode-cont_half').fire('click'); await settle(); await tick();
    W.bagOperatorOff = { checked: byId(card, 'sr-bag-on').checked, spec: lastSpec().record_bag, saved: JSON.parse(store['vla_hub_script_run_form:runA-10k']).bag };
    byId(card, 'sr-start').fire('click'); await settle();
    W.confirmNoBag = text(byId(card, 'sr-confirm-bag'));
    byId(card, 'sr-confirm-cancel').fire('click'); await settle();
    // the operator changes a ROS field: the note goes, their value is used and kept
    byId(card, 'sr-ros-domain').value = '7'; byId(card, 'sr-ros-domain').fire('input'); await settle(); await tick();
    W.rosEdited = { note: !!byId(card, 'sr-ros-auto'), spec: lastSpec().ros, saved: JSON.parse(store['vla_hub_script_run_form:runA-10k']).ros };
    // remembered after a reload of the page
    root = await go('#/robot?model=runA-10k'); await settle(); await tick();
    const card2 = byId(byId(root, 'script-run-slot'), 'script-run-card');
    W.bagRemembered = { checked: byId(card2, 'sr-bag-on').checked, spec: lastSpec().record_bag };
    // two stacks, or one on the mock target's domain: nothing is filled in
    for (const k of Object.keys(store)) if (k.startsWith('vla_hub_script_run_form')) delete store[k];
    dyn.W.stacks = [{ pid: 4242, ros_domain_id: '15', ros_localhost_only: '0' }, { pid: 4343, ros_domain_id: '16', ros_localhost_only: '0' }];
    store['vla_hub_script_run_form:runA-10k'] = JSON.stringify({ target: 'real', mode: 'test' });
    root = await go('#/robot?model=runA-10k'); await settle(); await tick();
    let c3 = byId(byId(root, 'script-run-slot'), 'script-run-card');
    W.rosTwo = { domain: byId(c3, 'sr-ros-domain').value, note: !!byId(c3, 'sr-ros-auto'), spec: lastSpec().ros || null };
    dyn.W.stacks = [{ pid: 4242, ros_domain_id: '143', ros_localhost_only: '1' }];
    root = await go('#/robot?model=runA-10k'); await settle(); await tick();
    c3 = byId(byId(root, 'script-run-slot'), 'script-run-card');
    W.rosMockDomain = { domain: byId(c3, 'sr-ros-domain').value, note: !!byId(c3, 'sr-ros-auto') };
    // the run view shows the bag; the history has its size and the link to the Runs page
    dyn.W.stacks = [];
    const runDoc = (o) => Object.assign({ available: true, problem: null, state: 'finished', run_id: '20261116_120000', run_dir: '/store/script_runs/20261116_120000', mode: 'cont_half', mode_label: 'Continuous, half speed', target: 'real', real: true, model: 'runA-10k', moves: true,
      argv: ['py'], command_line: 'cd /d && py x.py', started_iso: '2026-11-16T12:00:00', ended_iso: '2026-11-16T12:01:30', exit_code: 0, end_kind: 'finished', ended_by: 'the script ended by itself (exit code 0)', stop_requested: null, note: null, keys: [], flaps_model: false, prompt: null, snap: [], full: 'done\n',
      options: { go_start: true, max_steps: 600, speed_scale: 0.5 } }, o || {});
    setStatus(runDoc({ bag: { on: true, state: 'saved', dir: '/store/script_runs/20261116_120000/bag', size_bytes: 2.5e9, duration_s: 90, problem: null, topic_counts: [{ name: '/joint_states', count: 1350 }, { name: '/igus_rebel_right/hardware_state', count: 90 }] } }));
    root = await go('#/robot?model=runA-10k'); await settle(); await tick();
    let c4 = byId(byId(root, 'script-run-slot'), 'script-run-card');
    W.runBag = text(byId(c4, 'sr-bag-state'));
    setStatus(runDoc({ bag: { on: true, state: 'failed', dir: '/b', size_bytes: 0, problem: 'the bag recorder stopped by itself while the script was running (exit code 3): no space' } }));
    await tick();
    W.runBagFailed = { text: text(byId(c4, 'sr-bag-state')), problem: text(byId(c4, 'sr-bag-problem')) };
    W.history = { text: text(byId(c4, 'sr-history-table')), links: find(byId(c4, 'sr-history-table'), (x) => x.tagName === 'A').map((a) => a.attrs.href) };
    setStatus({ available: true, problem: null, state: 'idle' });
    // ---- F: the tab title
    const T = (o) => { window.VH.titleFeed(Object.assign({}, IDLE_SRV, o)); return document.title; };
    document.hidden = true;
    W.title = [T({ state: 'idle' }), T({ state: 'loading', elapsed_s: 272 }), T({ state: 'loading', elapsed_s: 300 }), T({ state: 'ready' }), T({ state: 'ready' })];
    for (const fn of docListeners.visibilitychange || []) { document.hidden = false; fn({}); }
    W.titleAfterLook = document.title;
    document.hidden = true;
    W.titleFailed = [T({ state: 'loading', elapsed_s: 5 }), T({ state: 'failed', reason: 'x' })];
    for (const fn of winListeners.focus || []) fn({});
    W.titleAfterFocus = document.title;
    document.hidden = false;
    dyn.modelServer = IDLE_SRV; window.VH.modelServerForget(); dyn.scriptApi = (b) => reply({ ok: false, message: 'no such API route' }, 404);
  }

  // ---- Add a model page (#/models/add): the three states of the brief, the Models list button, an older server without the API
  {
    const A = (out.modelAdd = {});
    const S = fx.imports;
    const btn = (r) => byId(r, 'add-model-btn');
    dyn.imports = S.list;
    let root = await go('#/models');
    await settle();
    A.button = { present: !!btn(root), href: btn(root) ? btn(root).attrs.href : null, text: btn(root) ? text(btn(root)) : null };
    dyn.imports = null;                                                  // an older server answers 404: no button, the list is untouched
    root = await go('#/models'); await settle();
    A.noButton = { present: !!btn(root), table: byTag(root, 'table').length, text: text(root).slice(0, 200) };
    root = await go('#/models/add');
    A.oldServer = text(root);
    // state 1: the list
    dyn.imports = S.list;
    root = await go('#/models/add');
    A.crumb = text(elements.crumb); A.navActive = elements.nav.children.filter((a) => a.attrs['aria-current'] === 'page').map(text);
    A.list = { text: text(root), look: find(root, (x) => x.dataset && x.dataset.look).map((b) => b.dataset.look), step2: text(byId(root, 'import-step2')), noStep3: !byId(root, 'import-step3'), evil: evilReport(root) };
    const nP = posts.length;
    find(root, (x) => x.dataset && x.dataset.look === 'new_mocap_flaps_norm.tar')[0].fire('click'); await settle();
    A.lookPost = posts.slice(nP).map((q) => q.body);
    // state 2: inside, with matching models
    dyn.imports = S.inside;
    root = await go('#/models/add');
    A.inside = { text: text(root), step2: text(byId(root, 'import-step2')), name: byId(root, 'import-name').value, runs: byId(root, 'import-runs-like').value, runsOptions: find(byId(root, 'import-runs-like'), (x) => x.tagName === 'OPTION').map((o) => text(o)),
      instruction: byId(root, 'import-instruction').value, space: text(byId(root, 'import-space')), goDisabled: byId(root, 'import-go').disabled, extras: find(root, (x) => x.dataset && x.dataset.extra).map((x) => [x.dataset.extra, text(x)]), evil: evilReport(root),
      pre: find(root, (x) => x.tagName === 'PRE').length, why: text(byId(root, 'import-go-why')), fitOptions: find(byId(root, 'import-fit'), (x) => x.tagName === 'INPUT').map((i) => [i.value !== undefined ? i.value : i.attrs.value, !!i.checked]),
      fitText: text(byId(root, 'import-fit')) };
    byId(root, 'import-name').value = 'bad name!'; byId(root, 'import-name').fire('input');
    A.badName = { disabled: byId(root, 'import-go').disabled, msg: text(byId(root, 'import-name-msg')) };
    byId(root, 'import-name').value = 'new_model_x'; byId(root, 'import-name').fire('input');
    byId(root, 'import-instruction').value = 'open the back flap of the box'; byId(root, 'import-instruction').fire('input');
    A.goBeforeFit = byId(root, 'import-go').disabled;                                  // the answer about the training images is required: no default
    byId(root, 'import-fit-stretch').checked = true; byId(root, 'import-fit-stretch').fire('change');
    A.goEnabled = !byId(root, 'import-go').disabled; A.whyAfter = text(byId(root, 'import-go-why'));
    const nI = posts.length;
    byId(root, 'import-go').fire('click'); await settle();
    A.importPost = posts.slice(nI).map((q) => q.body);
    byId(root, 'import-runs-like').value = ''; byId(root, 'import-runs-like').fire('change');
    A.noSettings = { instructionBox: !byId(root, 'import-instruction'), info: text(byId(root, 'import-runs-info')) };
    const nJ = posts.length;
    byId(root, 'import-go').fire('click'); await settle();
    A.importPostNoSettings = posts.slice(nJ).map((q) => q.body);
    // state 2b: a goal-one-hot kind offers the exact instructions only
    dyn.imports = S.inside_goal;
    root = await go('#/models/add');
    A.goal = { options: find(byId(root, 'import-instruction'), (x) => x.tagName === 'OPTION').map(text), tag: byId(root, 'import-instruction').tagName };
    // state 3: nothing matches
    dyn.imports = S.inside_nomatch;
    root = await go('#/models/add');
    A.nomatchBeforeFit = byId(root, 'import-go').disabled;
    byId(root, 'import-fit-unknown').checked = true; byId(root, 'import-fit-unknown').fire('change');
    A.nomatch = { step2: text(byId(root, 'import-step2')), hasRunsLike: !!byId(root, 'import-runs-like'), goDisabled: byId(root, 'import-go').disabled, runsValue: byId(root, 'import-runs-like').value };
    // a file that cannot be added
    dyn.imports = S.inside_bad;
    root = await go('#/models/add');
    A.bad = { step2: text(byId(root, 'import-step2')), hasGo: !!byId(root, 'import-go') };
    dyn.imports = S.inside_nospace;
    root = await go('#/models/add');
    A.nospace = { space: text(byId(root, 'import-space')), goDisabled: byId(root, 'import-go').disabled };
    dyn.imports = S.looking;
    root = await go('#/models/add');
    A.looking = text(byId(root, 'import-step2'));
    // state 4: copying with progress, then done / failed / cancelled
    dyn.imports = S.copying;
    root = await go('#/models/add');
    A.copying = { step3: text(byId(root, 'import-step3')), now: byId(root, 'import-bar').attrs['aria-valuenow'], width: byId(root, 'import-bar').children[0].attrs.style, cancel: !!byId(root, 'import-cancel'), goDisabled: byId(root, 'import-go') ? byId(root, 'import-go').disabled : null,
      timers: timers.length };
    const nC = posts.length;
    byId(root, 'import-cancel').fire('click'); await settle();
    A.cancelPost = posts.slice(nC).map((q) => q.body);
    for (const k of ['done', 'failed', 'cancelled']) {
      dyn.imports = S[k];
      root = await go('#/models/add');
      A[k] = { step3: text(byId(root, 'import-step3')), links: find(byId(root, 'import-step3'), (x) => x.tagName === 'A').map((a) => a.attrs.href), state: byId(root, 'import-step3').dataset.state };
    }
    // models that are already on the drive without run settings
    dyn.imports = S.without;
    root = await go('#/models/add');
    A.without = { text: text(byId(root, 'import-without')), boxes: find(root, (x) => x.dataset && x.dataset.without).map((x) => x.dataset.without), leftover: text(root).includes('.import-old') };
    const nS = posts.length;
    find(root, (x) => x.dataset && x.dataset.setup === 'by_hand')[0].fire('click'); await settle();
    A.setupPost = posts.slice(nS).map((q) => q.body);
    dyn.imports = S.list_none;
    root = await go('#/models/add');
    A.empty = { text: text(root), none: text(byId(root, 'import-none-without')) };
    dyn.imports = undefined;
  }

  // ---- job indicator while something runs
  dyn.jobs = { jobs: [{ kind: 'quality_report', state: 'running', label: 'Quality check: x', params: { id: 'x' }, tail: [] }, { kind: 'open_rerun', state: 'idle', params: {}, tail: [] }], rerun: { running: false } };
  for (const fn of timers.splice(0)) await fn();
  await settle();
  out.checks.jobRunning = text(elements['job-indicator']);
  // auth failure shows the banner
  global.fetch = async () => ({ status: 401, ok: false, json: async () => ({ ok: false, message: 'missing or wrong token' }) });
  for (const fn of timers.splice(0)) await fn();
  await settle();
  out.checks.authBannerHidden = elements['banner-auth'].hidden;

  out.replacedAll = replacedAll;
  out.pageIds = [...pageIds]; out.storedPageId = store.vla_hub_page_id || null; out.storeKeys = Object.keys(store);
  out.posts = posts;
  out.fetched = fetched;
  out.badTokenRequests = badTokens;
  out.innerHTMLWrites = innerHTMLWrites;
  out.errorsFinal = errors;
  console.error = origErr;
  console.log(JSON.stringify(out));
})().catch((e) => { process.stderr.write('SMOKE FAILED ' + (e && e.stack || e) + '\n'); process.exit(1); });
