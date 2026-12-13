// Run flow of the script card and the Runs list (2026-11-17), against a stub DOM and canned API answers: remembered settings (order, fallback,
// ROS source), "Use these settings" / "Run again", rating a run where it ends, results per model, the outcome control of the Runs list.
// usage: node frontend_runflow.js <static dir>      (prints one JSON object on the last stdout line)
const fs = require('fs');
const path = require('path');
const [staticDir] = process.argv.slice(2);

// ------------------------------------------------------------------------------------------------ stub DOM (same idea as frontend_smoke.js; focus is tracked)
class TextNode { constructor(d) { this.nodeType = 3; this.data = String(d); this.parentNode = null; } get textContent() { return this.data; } }
class El {
  constructor(tag) {
    this.nodeType = 1; this.tagName = String(tag).toUpperCase(); this.children = []; this.attrs = {}; this.dataset = {}; this.style = {}; this.className = ''; this.parentNode = null;
    this.listeners = {}; this.hidden = false; this.disabled = false; this.value = ''; this.checked = false; this.scrollTop = 0; this.clientWidth = 600; this.open = false;
  }
  get firstChild() { return this.children[0] || null; }
  get textContent() { return this.children.map((c) => c.textContent).join(''); }
  set textContent(v) { for (const c of this.children) c.parentNode = null; this.children = []; if (v !== '' && v != null) this.appendChild(new TextNode(v)); }
  set innerHTML(v) { if (String(v) !== '') throw new Error('innerHTML must not be used with content'); this.children = []; }
  get innerHTML() { return ''; }
  appendChild(c) { if (c.parentNode) c.parentNode.removeChild(c); this.children.push(c); c.parentNode = this; return c; }
  insertBefore(c, ref) { if (c.parentNode) c.parentNode.removeChild(c); const i = ref ? this.children.indexOf(ref) : -1; if (i < 0) this.children.push(c); else this.children.splice(i, 0, c); c.parentNode = this; return c; }
  removeChild(c) { const i = this.children.indexOf(c); if (i >= 0) this.children.splice(i, 1); c.parentNode = null; return c; }
  setAttribute(k, v) { this.attrs[k] = String(v); if (k === 'class') this.className = String(v); if (k === 'hidden') this.hidden = true; }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  removeAttribute(k) { delete this.attrs[k]; }
  addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); }
  removeEventListener(ev, fn) { this.listeners[ev] = (this.listeners[ev] || []).filter((f) => f !== fn); }
  fire(ev, extra) { const e = Object.assign({ target: this, key: '', stopped: false, preventDefault() {}, stopPropagation() { this.stopped = true; } }, extra || {}); for (const fn of (this.listeners[ev] || []).slice()) fn(e); return e; }
  focus() { document.activeElement = this; }
  contains(n) { while (n) { if (n === this) return true; n = n.parentNode; } return false; }
  scrollIntoView() { scrolled.push(this.attrs.id || ''); }
  get classList() { const self = this; return { add() {}, remove() {}, contains: (c) => self.className.split(' ').includes(c), toggle() {} }; }
  querySelectorAll() { return []; }
}
const scrolled = [];
const elements = {};
const indexHtml = fs.readFileSync(path.join(staticDir, 'index.html'), 'utf8');
for (const m of indexHtml.matchAll(/<(\w+)\b([^>]*)\bid="([^"]+)"([^>]*)>/g)) { const el = new El(m[1]); el.attrs.id = m[3]; elements[m[3]] = el; }
const document = { hidden: false, activeElement: null, body: new El('body'), documentElement: new El('html'), createElement: (t) => new El(t), createTextNode: (t) => new TextNode(t),
  getElementById: (id) => elements[id] || (live[id] || null), addEventListener() {} };
document.documentElement.style = { setProperty() {} };
const live = {};                                                    // elements by id that are currently in a test view (getElementById for the scroll)
let hashValue = '';
const location = { href: 'http://127.0.0.1:8097/', pathname: '/', search: '' };
Object.defineProperty(location, 'hash', { get: () => hashValue, set: (v) => { hashValue = String(v); } });
const window = { location, devicePixelRatio: 1, console, addEventListener() {}, removeEventListener() {}, localStorage: { getItem: () => null, setItem() {} } };
Object.assign(global, { window, document, location, console });
const store = {};
global.sessionStorage = { getItem: (k) => (k in store ? store[k] : null), setItem: (k, v) => { store[k] = String(v); }, removeItem: (k) => { delete store[k]; } };
const timers = [];
global.setTimeout = (fn) => { timers.push(fn); return timers.length; };
global.clearTimeout = () => {};
global.requestAnimationFrame = (fn) => fn();
global.history = { replaceState() {} };
global.performance = { now: () => 0 };

// ------------------------------------------------------------------------------------------------ fetch stub
const posts = [];
const dyn = { scriptApi: null, models: [], runs: [], sidecar: (b) => ({ ok: true, entry: {} }), fetchCount: {} };
const reply = (obj, status) => ({ status: status || 200, ok: !status || status < 400, json: async () => obj });
global.fetch = async (p, opts) => {
  const method = (opts && opts.method) || 'GET';
  dyn.fetchCount[method + ' ' + p.split('?')[0]] = (dyn.fetchCount[method + ' ' + p.split('?')[0]] || 0) + 1;
  if (method === 'POST') {
    const body = opts.body ? JSON.parse(opts.body) : {};
    posts.push({ path: p, body });
    if (p === '/api/session') return reply({ ok: true });
    if (p === '/api/robot/page') return reply({ page_id: 'pg' });
    if (p === '/api/robot/action') return dyn.scriptApi(body);
    if (p === '/api/sidecar') { const r = dyn.sidecar(body); return r.ok === false ? reply(r, 400) : reply(r); }
    return reply({ ok: false, message: 'unexpected POST ' + p }, 404);
  }
  if (p.split('?')[0] === '/api/models') return reply(dyn.models);
  if (p.split('?')[0] === '/api/runs') return reply(dyn.runs);
  return reply({ ok: false, message: 'no fixture for ' + p }, 404);
};
const settle = async (n) => { for (let i = 0; i < (n || 30); i++) await new Promise((r) => setImmediate(r)); };
const tick = async () => { for (const fn of timers.splice(0)) await fn(); await settle(); };
function walk(n, fn) { fn(n); for (const c of n.children || []) walk(c, fn); }
function find(n, pred) { const out = []; walk(n, (x) => { if (x.nodeType === 1 && pred(x)) out.push(x); }); return out; }
const byId = (root, id) => find(root, (x) => x.attrs.id === id)[0] || null;
const text = (n) => (n ? n.textContent : null);
const MODEL = 'runA';

(async () => {
  const errors = [];
  console.error = (...a) => { errors.push(a.map(String).join(' ')); };
  process.on('unhandledRejection', (e) => errors.push('unhandled: ' + (e && e.stack || e)));
  for (const f of ['common.js', 'runs.js', 'script_run.js']) new Function(fs.readFileSync(path.join(staticDir, f), 'utf8'))();
  const VH = window.VH;
  const out = { errors, scripts: 3 };

  // ---------------------------------------------------------------------------------------------- the script card
  const MODES = [{ id: 'test', label: 'Test', moves: false, speed: false, go_start: false }, { id: 'step_half', label: 'Step by step, half speed', moves: true, speed: true, go_start: true },
    { id: 'full', label: 'Full speed', moves: true, speed: false, go_start: true }];
  const LIMITS = [[-3, 3], [-1, 1], [-2, 2], [-3, 3], [-2, 2], [-3, 3]];
  const TARGETS = [{ name: 'mock', kind: 'mock', allow_script_runs: true, ros_domain_id: 143, ros_localhost_only: 1 }, { name: 'real', kind: 'real', allow_script_runs: true, ros_domain_id: 11, ros_localhost_only: 1 }];
  const cfg = { stacks: [], flaps: true, previewFail: null, history: [], last: null, previews: [], starts: [], pvOk: true };
  const defaults = { joint_states_topic: '/joint_states', arm_prefix: 'arm_right_', head_topic: '/h', wrist_topic: '/w', controller: '/c/follow_joint_trajectory' };
  dyn.scriptApi = async (b) => {
    if (b.action === 'script_run_preview') {
      cfg.previews.push(JSON.parse(JSON.stringify(b.spec)));
      if (cfg.previewFail && cfg.previewFail(b.spec)) return reply({ ok: false, message: 'mode must be one of x' }, 400);
      const real = b.spec.target === 'real';
      const ros = real ? Object.assign({ domain_id: 11, localhost_only: 1 }, b.spec.ros || {}) : { domain_id: 143, localhost_only: 1 };
      return reply({ ok: true, spec_digest: 'd:' + JSON.stringify(b.spec), argv: ['py'], command_line: 'cd /d && ROS_DOMAIN_ID=' + ros.domain_id + ' py --mode ' + b.spec.mode, env: { ROS_DOMAIN_ID: String(ros.domain_id), ROS_LOCALHOST_ONLY: String(ros.localhost_only) },
        checks: [{ id: 'server', ok: cfg.pvOk, blocking: true, text: 'server check' }], problems: cfg.pvOk ? [] : ['server check'], ok: cfg.pvOk,
        moves: b.spec.mode !== 'test', mode: b.spec.mode, target: b.spec.target, real, model_id: b.spec.model_id, names: defaults, defaults, flaps: b.spec.flaps || null, speed: b.spec.speed || null,
        guide: { available: false, refs: [] }, needs_confirmation: b.spec.mode !== 'test', server: { state: 'ready' }, bag: { on: !!b.spec.record_bag, dir: '/s/bag', topics: ['/joint_states'] },
        options: { go_start: b.spec.go_start !== false, max_steps: b.spec.max_steps || 1500, max_steps_from: b.spec.max_steps ? 'page' : 'script default', speed_scale: b.spec.speed || 1, first_motion: 'training_start' },
        profile: { modes: MODES, flaps: cfg.flaps, flap_names: ['LidFront', 'LidBack', 'LidRight', 'LidLeft'], speeds: [0.25, 0.5, 1.0], has_guide: false, start_pose: true, max_steps_range: [1, 20000],
          steps_per_s: 15, start_pose_move_s: 8, joint_limits: LIMITS }, script: { name: 'nov15', label: '15 Nov', sha256: 'ab'.repeat(32), note: null },
        targets: TARGETS, ros_editable: real, names_editable: real, stacks: cfg.stacks, target_ros: { ros_domain_id: real ? 11 : 143, ros_localhost_only: 1 } });
    }
    if (b.action === 'script_run_start') { cfg.starts.push(b); return reply({ ok: true, run_id: '20261117_100000', run_dir: '/s/script_runs/20261117_100000', pid: 1 }); }
    if (b.action === 'script_run_history') return reply({ ok: true, runs: cfg.history, last_settings: cfg.last });
    return reply({ ok: true, message: 'ok' });
  };
  const resetStore = () => { for (const k of Object.keys(store)) delete store[k]; };
  const ctxFor = () => ({ gone: false, leave: [], onLeave(fn) { this.leave.push(fn); }, view: null, query: {} });
  let controller = true;
  let statusDoc = { available: true, state: 'idle' };
  let lastCtx = null;
  const open = async (opts) => {
    if (lastCtx) { lastCtx.gone = true; for (const fn of lastCtx.leave) fn(); timers.length = 0; }                // the page was left: the old card stops polling
    cfg.previews.length = 0; cfg.starts.length = 0; posts.length = 0;
    const c = lastCtx = ctxFor();
    const card = await VH.scriptRun.card(c, opts && opts.model || MODEL, { data: () => ({ control: { is_controller: controller }, script_run: statusDoc }), pollSoon() {} });
    await settle();
    if (card) { live['sr-form'] = byId(card, 'sr-form'); card.refresh({ control: { is_controller: controller }, script_run: statusDoc }); await settle(); }
    return { card, ctx: c };
  };
  const mode = (card) => find(byId(card, 'sr-modes'), (b) => /\bsel\b/.test(b.className)).map((b) => b.attrs.id);
  const SPEC = { model_id: MODEL, target: 'mock', mode: 'step_half', record_bag: false, flaps: ['LidBack', 'LidFront'], speed: 0.25, go_start: false, max_steps: 700 };

  // ---- A1: remembered settings fill the form; the banner says when
  resetStore(); cfg.last = { model: { spec: SPEC, saved_iso: '2026-11-16T16:52:07', run_id: '20261116_165207' }, targets: {} }; cfg.history = [];
  let r = await open();
  let card = r.card;
  out.A1 = { present: !!card, mode: mode(card), speed: byId(card, 'sr-speed').value, flaps: find(byId(card, 'sr-flaps'), (x) => x.tagName === 'INPUT' && x.checked).map((x) => x.attrs.id), goStart: byId(card, 'sr-gostart').checked,
    maxSteps: byId(card, 'sr-maxsteps').value, banner: text(byId(card, 'sr-remembered-text')), backBtn: !!byId(card, 'sr-back-defaults'), startCalls: cfg.starts.length,
    lastPreview: cfg.previews[cfg.previews.length - 1], storedByCard: Object.keys(store).length };

  // ---- A4: "Back to the defaults": profile defaults, this tab's stored edits cleared, the line gone
  store['vla_hub_script_run_form:' + MODEL] = JSON.stringify({ mode: 'full' });
  byId(card, 'sr-back-defaults').fire('click'); await settle(); await tick();
  out.A4 = { mode: mode(card), speed: byId(card, 'sr-speed') ? byId(card, 'sr-speed').value : null, banner: byId(card, 'sr-remembered-text') ? text(byId(card, 'sr-remembered-text')) : null,
    stored: Object.keys(store).filter((k) => k.startsWith('vla_hub_script_run_form')).length, lastPreview: cfg.previews[cfg.previews.length - 1], startCalls: cfg.starts.length };

  // ---- A2: this tab's unsent edits win over the remembered settings
  resetStore(); store['vla_hub_script_run_form:' + MODEL] = JSON.stringify({ target: 'mock', mode: 'full', flaps: ['LidRight'] });
  r = await open(); card = r.card;
  out.A2 = { mode: mode(card), banner: !!byId(card, 'sr-remembered-text') };

  // ---- A3: a remembered value that no longer fits falls back to the default for that field only
  resetStore();
  cfg.last = { model: { spec: { model_id: MODEL, target: 'mock', mode: 'step_half', speed: 0.7, flaps: ['Nope'], go_start: true, max_steps: 99999, start_pose: [9, 0, 0, 0, 0, 0], record_bag: true }, saved_iso: '2026-11-16T08:05:00', run_id: 'x' }, targets: {} };
  r = await open(); card = r.card;
  out.A3 = { mode: mode(card), speed: byId(card, 'sr-speed').value, flaps: find(byId(card, 'sr-flaps'), (x) => x.tagName === 'INPUT' && x.checked).map((x) => x.attrs.id), maxSteps: byId(card, 'sr-maxsteps').value,
    pose: [1, 2, 3, 4, 5, 6].map((i) => (byId(card, 'sr-pose-' + i) || {}).value), bag: byId(card, 'sr-bag-on').checked, banner: text(byId(card, 'sr-remembered-text')) };
  cfg.last = { model: { spec: { model_id: MODEL, target: 'mock', mode: 'gone_mode' }, saved_iso: '2026-11-16T08:05:00', run_id: 'x' }, targets: {} };
  resetStore(); r = await open(); card = r.card;
  out.A3b = { mode: mode(card), banner: text(byId(card, 'sr-remembered-text')) };

  // ---- A6: the preview refuses the remembered values -> the defaults, with a sentence; the card still opens
  resetStore();
  cfg.last = { model: { spec: Object.assign({}, SPEC, { names: { head_topic: 'x' } }), saved_iso: '2026-11-16T16:52:07', run_id: 'x' }, targets: {} };
  cfg.previewFail = (sp) => sp.speed === 0.25; r = await open(); card = r.card; cfg.previewFail = null;
  out.A6 = { present: !!card, mode: mode(card), banner: !!byId(card, 'sr-remembered-text'), msg: text(byId(card, 'sr-msg')) };

  // ---- A5: ROS values of a real target: one stack > last used on this target > the default
  const realLast = { model: { spec: { model_id: MODEL, target: 'real', mode: 'test', record_bag: false, ros: { domain_id: 99, localhost_only: 1 } }, saved_iso: '2026-11-16T16:52:07', run_id: 'x' },
    targets: { real: { ros: { domain_id: 15, localhost_only: 0 }, saved_iso: '2026-11-16T16:52:07' } } };
  const rosOf = (card) => ({ domain: byId(card, 'sr-ros-domain').value, local: byId(card, 'sr-ros-local').value, source: byId(card, 'sr-ros-source') ? byId(card, 'sr-ros-source').dataset.source : null, text: text(byId(card, 'sr-ros-source')) });
  resetStore(); cfg.last = realLast; cfg.stacks = [{ pid: 4242, ros_domain_id: '21', ros_localhost_only: '0' }];
  r = await open(); out.A5stack = Object.assign(rosOf(r.card), { preview: cfg.previews[cfg.previews.length - 1].ros });
  resetStore(); cfg.stacks = [];
  r = await open(); out.A5last = Object.assign(rosOf(r.card), { preview: cfg.previews[cfg.previews.length - 1].ros, target: mode(r.card).join(',') });
  resetStore(); cfg.last = { model: realLast.model, targets: {} };
  r = await open(); out.A5default = Object.assign(rosOf(r.card), { preview: cfg.previews[cfg.previews.length - 1].ros });
  resetStore(); cfg.last = realLast; cfg.stacks = [{ pid: 1, ros_domain_id: '21', ros_localhost_only: '0' }, { pid: 2, ros_domain_id: '22', ros_localhost_only: '0' }];     // two stacks: not exactly one
  r = await open(); out.A5two = rosOf(r.card);
  const dom = byId(r.card, 'sr-ros-domain'); dom.value = '33'; dom.fire('input'); await settle(); await tick();
  out.A5set = { source: byId(r.card, 'sr-ros-source').dataset.source };
  cfg.stacks = [];

  // ---- B: "Use these settings" and "Run again"
  resetStore();
  const mkRow = (id, spec, extra) => Object.assign({ run_id: id, started_iso: '2026-11-16T10:00:00', model: MODEL, mode: spec ? spec.mode : 'test', mode_label: 'm', target: spec ? spec.target : 'mock', state: 'finished', end_kind: 'finished', ended_by: 'done', exit_code: 0,
    options: {}, flaps: null, speed: null, catalog_id: 'real_infer_' + id, outcome: 'unknown', notes: '', spec }, extra || {});
  cfg.last = null;
  cfg.history = [mkRow('20261116_100000', { model_id: MODEL, target: 'mock', mode: 'step_half', speed: 0.5, flaps: ['LidFront'], record_bag: false }),
    mkRow('20261116_110000', { model_id: MODEL, target: 'mock', mode: 'retired_mode', record_bag: false }),
    mkRow('20261116_120000', { model_id: 'other-model', target: 'mock', mode: 'test', record_bag: false }),
    mkRow('20261116_130000', null),
    mkRow('20261116_140000', { model_id: MODEL, target: 'real', mode: 'step_half', speed: 0.25, record_bag: true, ros: { domain_id: 15, localhost_only: 0 }, names: { head_topic: '/h2' } })];
  r = await open(); card = r.card;
  const useBtns = find(byId(card, 'sr-history-table'), (x) => x.tagName === 'BUTTON' && /sr-use/.test(x.className));
  out.B1 = { buttons: useBtns.map((b) => b.dataset.run), whys: find(byId(card, 'sr-history-table'), (x) => /sr-use-why/.test(x.className)).map(text), startBefore: cfg.starts.length, modeBefore: mode(card) };
  useBtns[0].fire('click'); await settle(); await tick();
  out.B1after = { mode: mode(card), speed: byId(card, 'sr-speed').value, flaps: find(byId(card, 'sr-flaps'), (x) => x.tagName === 'INPUT' && x.checked).map((x) => x.attrs.id), msg: text(byId(card, 'sr-msg')),
    starts: cfg.starts.length, confirm: !!byId(card, 'sr-confirm'), lastPreview: cfg.previews[cfg.previews.length - 1], remembered: !!byId(card, 'sr-remembered-text') };
  useBtns[1].fire('click'); await settle(); await tick();                      // the real-target row: the run's own ROS values and names go into the form
  out.B1real = { mode: mode(card), ros: { domain: byId(card, 'sr-ros-domain').value, local: byId(card, 'sr-ros-local').value, source: byId(card, 'sr-ros-source').dataset.source }, head: byId(card, 'sr-name-head_topic').value, starts: cfg.starts.length };

  // a finished run on the card: run again with the same settings
  statusDoc = { available: true, state: 'finished', run_id: '20261117_100000', run_dir: '/s/script_runs/20261117_100000', mode: 'step_half', mode_label: 'Step by step, half speed', target: 'mock', real: false, model: MODEL, moves: true,
    argv: ['py'], command_line: 'cd /d && py', started: 1, started_iso: '2026-11-17T10:00:00', ended_iso: '2026-11-17T10:01:00', exit_code: 0, end_kind: 'finished', ended_by: 'the script ended by itself (exit code 0)',
    note: null, keys: [], flaps_model: true, prompt: null, snap: [], out: { from: 0, to: 3, text: 'hey', reset: false, base: 0 }, options: { go_start: true }, flaps: ['LidBack'], speed: 0.5, script: { label: '15 Nov' }, bag: null,
    catalog_id: 'real_infer_20261117_100000', spec: { model_id: MODEL, target: 'mock', mode: 'step_half', speed: 0.5, flaps: ['LidBack'], go_start: true, record_bag: false } };
  cfg.history = cfg.history.concat([mkRow('20261117_100000', statusDoc.spec, { catalog_id: 'real_infer_20261117_100000', outcome: 'partial', notes: 'tape lifted' })]);
  resetStore(); cfg.last = null; r = await open(); card = r.card;
  const again = byId(card, 'sr-again');
  out.B2 = { againText: text(again), disabled: again.disabled, starts: cfg.starts.length };
  const pBefore = cfg.previews.length;
  again.fire('click'); await settle(); await tick();
  const cc = byId(card, 'sr-confirm');
  out.B2after = { mode: mode(card), speed: byId(card, 'sr-speed').value, previewsAfter: cfg.previews.length - pBefore, lastPreview: cfg.previews[cfg.previews.length - 1], confirm: !!cc, confirmText: cc ? text(byId(cc, 'sr-confirm-again')) : null,
    startsBeforeConfirm: cfg.starts.length, startEnabled: cc ? !byId(cc, 'sr-confirm-start').disabled : null, scrolled: scrolled.slice(-1) };
  byId(cc, 'sr-confirm-start').fire('click'); await settle();
  out.B2start = cfg.starts.map((b) => ({ spec: b.spec, confirmed: b.confirmed, digest: b.expect_digest }));
  // a failing check blocks the start of a run again
  cfg.pvOk = false; r = await open(); card = r.card; byId(card, 'sr-again').fire('click'); await settle(); await tick();
  out.B2blocked = { confirm: !!byId(card, 'sr-confirm'), startDisabled: byId(byId(card, 'sr-confirm'), 'sr-confirm-start').disabled, starts: cfg.starts.length };
  cfg.pvOk = true;
  // not the controller: the button says so
  controller = false; r = await open(); out.B2nocontrol = { disabled: byId(r.card, 'sr-again').disabled, title: byId(r.card, 'sr-again').title || null }; controller = true;
  // a real target run again needs the tick for the E-stop
  statusDoc = Object.assign({}, statusDoc, { target: 'real', real: true, spec: { model_id: MODEL, target: 'real', mode: 'step_half', speed: 0.25, flaps: ['LidBack'], record_bag: true, ros: { domain_id: 15, localhost_only: 0 } } });
  r = await open(); card = r.card; byId(card, 'sr-again').fire('click'); await settle(); await tick();
  const cr = byId(card, 'sr-confirm');
  out.B2real = { confirm: !!cr, real: text(byId(cr, 'sr-confirm-real')), startDisabled: byId(cr, 'sr-confirm-start').disabled, ros: byId(card, 'sr-ros-domain').value, starts: cfg.starts.length, lastPreview: cfg.previews[cfg.previews.length - 1] };
  // a run whose settings do not fit any more says why
  statusDoc = Object.assign({}, statusDoc, { target: 'mock', real: false, spec: { model_id: MODEL, target: 'mock', mode: 'retired_mode', record_bag: false } });
  r = await open(); card = r.card; byId(card, 'sr-again').fire('click'); await settle();
  out.B2misfit = { confirm: !!byId(card, 'sr-confirm'), msg: text(byId(card, 'sr-msg')) };

  // ---- C: rating a run where it ends
  statusDoc = Object.assign({}, statusDoc, { target: 'mock', real: false, spec: { model_id: MODEL, target: 'mock', mode: 'step_half', speed: 0.5, record_bag: false } });
  cfg.history = cfg.history.map((x) => (x.run_id === '20261117_100000' ? Object.assign({}, x, { outcome: 'unknown', notes: '' }) : x));
  dyn.models = [{ id: MODEL, script_tally: { model_id: MODEL, moved: 2, observe_only: 1, not_started: 0, guessed_link: 0, totals: { success: 1, partial: 0, fail: 0, not_rated: 1 },
    flaps: [{ flap: 'LidBack', success: 1, partial: 0, fail: 0, not_rated: 1, total: 2 }] } }];
  r = await open(); card = r.card;
  const rateBefore = byId(card, 'sr-rate-success');
  out.C1 = { buttons: ['sr-rate-success', 'sr-rate-partial', 'sr-rate-fail'].map((i) => text(byId(card, i))), pressed: ['success', 'partial', 'fail'].map((o) => byId(card, 'sr-rate-' + o).attrs['aria-pressed']),
    group: byId(card, 'sr-rate-row').attrs.role, note: byId(card, 'sr-rate-note').attrs['aria-label'], statusLive: byId(card, 'sr-rate-status').attrs['aria-live'] };
  dyn.sidecar = (b) => ({ ok: true, entry: b.fields });
  rateBefore.fire('click'); await settle();
  out.C2 = { post: posts.filter((p) => p.path === '/api/sidecar').map((p) => p.body), pressed: ['success', 'partial', 'fail'].map((o) => byId(card, 'sr-rate-' + o).attrs['aria-pressed']), sameNode: byId(card, 'sr-rate-success') === rateBefore,
    status: text(byId(card, 'sr-rate-status')), tallyFetch: dyn.fetchCount['GET /api/models'] };
  // polls do not rebuild the rating block (focus and a half-typed note survive)
  const note = byId(card, 'sr-rate-note'); note.value = 'tape lifted at the corner'; note.fire('input'); note.focus();
  for (let i = 0; i < 4; i++) { card.refresh({ control: { is_controller: true }, script_run: statusDoc }); await settle(5); }
  out.C3 = { sameNote: byId(card, 'sr-rate-note') === note, value: note.value, focus: document.activeElement === note, sameBtn: byId(card, 'sr-rate-success') === rateBefore };
  note.fire('keydown', { key: 'Enter' }); await settle();
  out.C4 = { posts: posts.filter((p) => p.path === '/api/sidecar').map((p) => p.body), status: text(byId(card, 'sr-rate-status')) };
  note.fire('blur'); await settle();
  out.C4b = { postsAfterBlur: posts.filter((p) => p.path === '/api/sidecar').length };                       // saved already: leaving the field saves nothing again
  note.value = 'tape lifted at the corner, second try'; note.fire('input'); note.fire('blur'); await settle();
  out.C4c = { last: posts.filter((p) => p.path === '/api/sidecar').slice(-1)[0].body };
  byId(card, 'sr-rate-partial').fire('click'); await settle();                                                // the choice can be changed
  out.C5 = { pressed: ['success', 'partial', 'fail'].map((o) => byId(card, 'sr-rate-' + o).attrs['aria-pressed']), last: posts.filter((p) => p.path === '/api/sidecar').slice(-1)[0].body };
  byId(card, 'sr-rate-partial').fire('click'); await settle();                                                // a second click on the chosen one clears it
  out.C5b = { pressed: ['success', 'partial', 'fail'].map((o) => byId(card, 'sr-rate-' + o).attrs['aria-pressed']), last: posts.filter((p) => p.path === '/api/sidecar').slice(-1)[0].body };
  dyn.sidecar = () => ({ ok: false, message: 'unknown run id' });
  byId(card, 'sr-rate-fail').fire('click'); await settle();
  out.C6 = { status: text(byId(card, 'sr-rate-status')), role: byId(card, 'sr-rate-status').attrs.role, pressed: ['success', 'partial', 'fail'].map((o) => byId(card, 'sr-rate-' + o).attrs['aria-pressed']) };
  dyn.sidecar = (b) => ({ ok: true, entry: {} });
  // the history of the card already holds an earlier rating of this run: it is shown
  cfg.history = cfg.history.map((x) => (x.run_id === '20261117_100000' ? Object.assign({}, x, { outcome: 'partial', notes: 'earlier note' }) : x));
  r = await open(); card = r.card;
  out.C7 = { pressed: ['success', 'partial', 'fail'].map((o) => byId(card, 'sr-rate-' + o).attrs['aria-pressed']), note: byId(card, 'sr-rate-note').value };

  // ---- D: results so far on the card
  out.D1 = { text: text(byId(card, 'sr-tally')), rows: find(byId(card, 'sr-tally-table'), (x) => x.tagName === 'TR' && x.dataset && x.dataset.flap !== undefined).map((tr) => find(tr, (c) => c.tagName === 'TD' || c.tagName === 'TH').map(text)),
    link: byId(card, 'sr-tally-link').attrs.href, heads: find(byId(card, 'sr-tally-table'), (x) => x.tagName === 'TH' && x.attrs.scope === 'col').map(text) };
  VH.invalidate();
  dyn.models = [{ id: MODEL, script_tally: { model_id: MODEL, moved: 0, observe_only: 2, not_started: 0, guessed_link: 0, totals: { success: 0, partial: 0, fail: 0, not_rated: 0 }, flaps: [] } }];
  r = await open(); out.D2 = text(byId(r.card, 'sr-tally-none'));
  dyn.models = [];
  VH.invalidate();
  r = await open(); out.D3 = !!byId(r.card, 'sr-tally');
  statusDoc = { available: true, state: 'idle' };

  // ---------------------------------------------------------------------------------------------- the Runs list
  const runRow = (id, kind, outcome, model) => ({ id, kind, started_iso: '2026-11-16T12:00:00', model_id: model || null, model_link: model ? 'hub' : null, mode: 'execute', config_name: 'c', instruction: null, arm: 'right', queries: 3, duration_s: 5, outcome, notes: '' });
  dyn.runs = [runRow('real_infer_1', 'gr00t_real_infer', 'unknown', MODEL), runRow('20261110_1', 'rollout', 'partial', 'other'), runRow('bag_1', 'rosbag', 'unknown')];
  dyn.models = [{ id: MODEL, script_tally: { model_id: MODEL, moved: 3, observe_only: 0, not_started: 0, guessed_link: 0, totals: { success: 1, partial: 1, fail: 0, not_rated: 1 },
    flaps: [{ flap: 'LidFront', success: 1, partial: 1, fail: 0, not_rated: 1, total: 3 }] } }, { id: 'other', script_tally: { model_id: 'other', moved: 0, observe_only: 0, flaps: [] } }];
  const view = new El('div');
  const rctx = { view, query: {}, gone: false, onLeave() {}, rerender() {} };
  await VH.pages.runs.render(rctx); await settle();
  const sels = find(view, (x) => x.tagName === 'SELECT' && /run-outcome-sel/.test(x.className));
  out.E1 = { selects: sels.map((s) => s.dataset.run), labels: sels.map((s) => s.attrs['aria-label']), values: sels.map((s) => s.value), options: find(sels[0], (o) => o.tagName === 'OPTION').map((o) => o.value),
    rows: find(view, (x) => x.tagName === 'TR' && x.parentNode && x.parentNode.tagName === 'TBODY').length, topTally: text(byId(view, 'runs-tally')), hashBefore: hashValue };
  posts.length = 0; dyn.sidecar = (b) => ({ ok: true, entry: b.fields });
  const s0 = sels[0];
  s0.focus(); s0.value = 'success';
  const clickEv = s0.fire('click'); s0.fire('change'); await settle();
  out.E2 = { post: posts.map((p) => ({ path: p.path, body: p.body })), cls: s0.className, focus: document.activeElement === s0, sameNode: find(view, (x) => x.tagName === 'SELECT' && /run-outcome-sel/.test(x.className))[0] === s0,
    stopped: clickEv.stopped, hash: hashValue };
  dyn.sidecar = () => ({ ok: false, message: 'disk full' });
  s0.value = 'fail'; s0.fire('change'); await settle();
  out.E3 = { value: s0.value, msg: text(find(view, (x) => /run-outcome-msg/.test(x.className))[0]), role: find(view, (x) => /run-outcome-msg/.test(x.className))[0].attrs.role, cls: s0.className };
  // filtered to one model: the results of that model are at the top, and they follow a rating
  dyn.sidecar = (b) => ({ ok: true, entry: b.fields });
  const view2 = new El('div');
  await VH.pages.runs.render({ view: view2, query: { model: MODEL }, gone: false, onLeave() {}, rerender() {} }); await settle();
  out.E4 = { top: text(byId(view2, 'runs-tally')), rows: find(byId(view2, 'runs-tally'), (x) => x.tagName === 'TR' && x.dataset && x.dataset.flap !== undefined).map((tr) => find(tr, (c) => c.tagName === 'TD' || c.tagName === 'TH').map(text)) };
  const f = byId(view2, 'f-model'); f.value = 'other'; f.fire('change'); await settle();
  out.E5 = { topAfterFilter: text(byId(view2, 'runs-tally')) };
  f.value = ''; f.fire('change'); await settle();
  out.E6 = { top: text(byId(view2, 'runs-tally')) };
  const modelsFetched = dyn.fetchCount['GET /api/models'];
  f.value = MODEL; f.fire('change'); await settle();
  const sel2 = find(view2, (x) => x.tagName === 'SELECT' && /run-outcome-sel/.test(x.className) && x.dataset.run === 'real_infer_1')[0];
  dyn.models = [{ id: MODEL, script_tally: { model_id: MODEL, moved: 3, observe_only: 0, not_started: 0, guessed_link: 0, totals: { success: 2, partial: 1, fail: 0, not_rated: 0 }, flaps: [{ flap: 'LidFront', success: 2, partial: 1, fail: 0, not_rated: 0, total: 3 }] } }];
  sel2.value = 'success'; sel2.fire('change'); await settle();
  out.E7 = { rows: find(byId(view2, 'runs-tally'), (x) => x.tagName === 'TR' && x.dataset && x.dataset.flap !== undefined).map((tr) => find(tr, (c) => c.tagName === 'TD' || c.tagName === 'TH').map(text)) };

  out.errorsFinal = errors;
  console.log(JSON.stringify(out));
})().catch((e) => { process.stderr.write('RUNFLOW FAILED ' + (e && e.stack || e) + '\n'); process.exit(1); });
