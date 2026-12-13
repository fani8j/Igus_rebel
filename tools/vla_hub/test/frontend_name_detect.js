// Names on the robot (2026-11-18): the script card against a stub DOM and canned API answers (script_names_detect).
// usage: node frontend_name_detect.js <static dir>      (prints one JSON object on the last stdout line)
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
  const out = { errors };
  const MODES = [{ id: 'test', label: 'Test', moves: false, speed: false, go_start: false }];
  const TARGETS = [{ name: 'mock', kind: 'mock', allow_script_runs: true, ros_domain_id: 143, ros_localhost_only: 1 }, { name: 'real', kind: 'real', allow_script_runs: true, ros_domain_id: 11, ros_localhost_only: 1 }];
  const defaults = { joint_states_topic: '/joint_states', arm_prefix: 'arm_right_', head_topic: '/h', wrist_topic: '/w', controller: '/c/follow_joint_trajectory' };
  const cfg = { detects: [], detectAnswer: null, previews: [], last: null };
  const F = (asked, value, state, cands, reason) => ({ asked, value, state, candidates: cands || [], reason: reason || 'because', changed: asked !== value });
  const okAll = (names) => ({ ok: true, domain_id: 11, localhost_only: 1, checked_iso: '2026-11-18T10:00:01', error: null, fields: {
    joint_states_topic: F(names.joint_states_topic, names.joint_states_topic, 'found'), arm_prefix: F(names.arm_prefix, names.arm_prefix, 'found'),
    head_topic: F(names.head_topic, names.head_topic, 'found'), wrist_topic: F(names.wrist_topic, names.wrist_topic, 'found'), controller: F(names.controller, names.controller, 'found') } });
  dyn.scriptApi = async (b) => {
    if (b.action === 'script_run_preview') {
      cfg.previews.push(JSON.parse(JSON.stringify(b.spec)));
      const real = b.spec.target === 'real';
      const ros = real ? Object.assign({ domain_id: 11, localhost_only: 1 }, b.spec.ros || {}) : { domain_id: 143, localhost_only: 1 };
      return reply({ ok: true, argv: ['py'], command_line: 'cmd', env: { ROS_DOMAIN_ID: String(ros.domain_id), ROS_LOCALHOST_ONLY: String(ros.localhost_only) },
        checks: [], problems: [], ok: true, moves: false, mode: 'test', target: b.spec.target, real, model_id: b.spec.model_id, names: defaults, defaults, flaps: null, speed: null,
        guide: { available: false, refs: [] }, needs_confirmation: false, server: { state: 'ready' }, bag: { on: false, dir: '/s/bag', topics: [] },
        options: { go_start: null, max_steps: 1500, max_steps_from: 'script default', speed_scale: null, first_motion: null },
        profile: { modes: MODES, flaps: false, flap_names: [], speeds: [1.0], has_guide: false, start_pose: false, max_steps_range: [1, 20000], steps_per_s: 15, start_pose_move_s: 8, joint_limits: [] },
        script: { name: 'n', label: 'n', sha256: 'ab'.repeat(32), note: null }, targets: TARGETS, ros_editable: real, names_editable: real, stacks: [], target_ros: { ros_domain_id: real ? 11 : 143, ros_localhost_only: 1 } });
    }
    if (b.action === 'script_names_detect') {
      cfg.detects.push(JSON.parse(JSON.stringify(b)));
      const a = cfg.detectAnswer ? cfg.detectAnswer(b) : okAll(Object.assign({}, defaults, b.names || {}));
      return a.status ? reply(a.body, a.status) : reply(a);
    }
    if (b.action === 'script_run_history') return reply({ ok: true, runs: [], last_settings: cfg.last });
    return reply({ ok: true, message: 'ok' });
  };
  const ctxFor = () => ({ gone: false, leave: [], onLeave(fn) { this.leave.push(fn); }, view: null, query: {} });
  let lastCtx = null;
  const status = { available: true, state: 'idle' };
  const hookLog = [];
  const open = async (stored) => {
    if (lastCtx) { lastCtx.gone = true; for (const fn of lastCtx.leave) fn(); timers.length = 0; }
    for (const k of Object.keys(store)) delete store[k];
    if (stored) store['vla_hub_script_run_form:' + MODEL] = JSON.stringify(stored);
    cfg.detects.length = 0; cfg.previews.length = 0; posts.length = 0;
    const c = lastCtx = ctxFor();
    hookLog.length = 0;
    const card = await VH.scriptRun.card(c, MODEL, { data: () => ({ control: { is_controller: true }, script_run: status }), pollSoon() {}, onTarget: (r) => hookLog.push(r) });
    await settle();
    live['sr-form'] = byId(card, 'sr-form');
    card.refresh({ control: { is_controller: true }, script_run: status }); await settle();
    await tick(); await tick();                                      // the 1 s debounce and the first idle refresh
    return card;
  };
  const val = (card, k) => byId(card, 'sr-name-' + k).value;
  const tag = (card, k) => { const t = byId(card, 'sr-name-tag-' + k); return t ? { text: text(t), state: t.dataset.state, title: t.attrs.title } : null; };
  const line = (card) => text(byId(card, 'sr-detect-state'));
  const names = (card) => Object.fromEntries(['joint_states_topic', 'arm_prefix', 'head_topic', 'wrist_topic', 'controller'].map((k) => [k, val(card, k)]));

  // ---- N1: the mock target: names fixed, no detection at all
  let card = await open();
  out.N1 = { detects: cfg.detects.length, hasLine: !!byId(card, 'sr-detect-state'), hasAgain: !!byId(card, 'sr-detect-again') };

  // ---- N2: a real target: one detection when the card is shown; found / changed / choose; a status poll does not start another
  cfg.detectAnswer = (b) => ({ ok: true, domain_id: 11, localhost_only: 1, checked_iso: '2026-11-18T10:00:01', error: null, fields: {
    joint_states_topic: F('/joint_states', '/joint_states', 'found'), arm_prefix: F('arm_right_', 'arm_right_', 'found'), head_topic: F('/h', '/h', 'found'),
    wrist_topic: F('/w', '/arm_right/w', 'found', ['/arm_right/w'], 'only candidate'),
    controller: F('/c/follow_joint_trajectory', '/c/follow_joint_trajectory', 'choose', ['/a_right/follow_joint_trajectory', '/b_right/follow_joint_trajectory'], 'two could be it') } });
  card = await open({ target: 'real', mode: 'test' });
  out.N2 = { detects: cfg.detects.length, req: cfg.detects[0], names: names(card), tags: Object.fromEntries(['joint_states_topic', 'wrist_topic', 'controller'].map((k) => [k, tag(card, k)])),
    line: line(card), notes: find(card, (x) => /\bsr-detect-note\b/.test(x.className)).map((x) => text(x)),
    pickOptions: byId(card, 'sr-name-pick-controller') ? find(byId(card, 'sr-name-pick-controller'), (x) => x.tagName === 'OPTION').map((x) => x.value) : null,
    pickOnOthers: !!byId(card, 'sr-name-pick-wrist_topic'), previewNames: cfg.previews[cfg.previews.length - 1].names };
  const nBefore = cfg.detects.length;
  for (let i = 0; i < 3; i++) { card.refresh({ control: { is_controller: true }, script_run: status }); await settle(); await tick(); }
  out.N2.afterPolls = cfg.detects.length - nBefore;
  // the choice: a select value goes into the field and the tag says found
  const pick = byId(card, 'sr-name-pick-controller');
  pick.value = '/b_right/follow_joint_trajectory'; pick.fire('change'); await settle(); await tick();
  out.N2.chosen = { value: val(card, 'controller'), tag: tag(card, 'controller'), spec: cfg.previews[cfg.previews.length - 1].names };

  // ---- N3: this tab's typed value wins; nothing replaced; the tag says not on the robot
  cfg.detectAnswer = (b) => ({ ok: true, domain_id: 11, localhost_only: 1, checked_iso: '2026-11-18T10:00:01', error: null, fields: {
    joint_states_topic: F('/joint_states', '/joint_states', 'found'), arm_prefix: F('arm_right_', 'arm_right_', 'found'), head_topic: F('/h', '/h', 'found'),
    wrist_topic: F(b.names.wrist_topic, '/arm_right/w', 'found', ['/arm_right/w'], 'only candidate'), controller: F('/c/follow_joint_trajectory', '/c/follow_joint_trajectory', 'found') } });
  card = await open({ target: 'real', mode: 'test', names: { wrist_topic: '/mine' }, typed: ['wrist_topic'] });
  out.N3 = { req: cfg.detects[0] && cfg.detects[0].names, wrist: val(card, 'wrist_topic'), tag: tag(card, 'wrist_topic'), notes: find(card, (x) => /\bsr-detect-note\b/.test(x.className)).length };

  // ---- N4: a remembered value is replaced only when it is missing and there is a unique candidate; the line says so
  cfg.last = { model: { spec: { model_id: MODEL, target: 'real', mode: 'test', names: { head_topic: '/old_head', wrist_topic: '/w' } }, saved_iso: '2026-11-16T16:52:07', run_id: '20261116_165207' }, targets: {} };
  cfg.detectAnswer = (b) => ({ ok: true, domain_id: 11, localhost_only: 1, checked_iso: '2026-11-18T10:00:01', error: null, fields: {
    joint_states_topic: F('/joint_states', '/joint_states', 'found'), arm_prefix: F('arm_right_', 'arm_right_', 'found'), head_topic: F(b.names.head_topic, '/new_head', 'found', ['/new_head'], 'only candidate'),
    wrist_topic: F(b.names.wrist_topic, b.names.wrist_topic, 'found'), controller: F('/c/follow_joint_trajectory', '/c/follow_joint_trajectory', 'missing', [], 'no controller') } });
  card = await open();
  out.N4 = { banner: !!byId(card, 'sr-remembered'), req: cfg.detects[0] && cfg.detects[0].names, head: val(card, 'head_topic'), wrist: val(card, 'wrist_topic'), controller: val(card, 'controller'),
    controllerTag: tag(card, 'controller'), notes: find(card, (x) => /\bsr-detect-note\b/.test(x.className)).map((x) => text(x)), spec: cfg.previews[cfg.previews.length - 1].names };
  cfg.last = null;

  // ---- N5: errors: the line says why, nothing is replaced; a refused call too
  cfg.detectAnswer = () => ({ ok: true, domain_id: 11, localhost_only: 1, checked_iso: '2026-11-18T10:00:01', error: 'the look at the ROS graph did not finish within 8 s (domain 11)', fields: {} });
  card = await open({ target: 'real', mode: 'test' });
  out.N5 = { line: line(card), state: byId(card, 'sr-detect-state').dataset.state, tags: ['joint_states_topic', 'controller'].map((k) => tag(card, k)), names: names(card) };
  cfg.detectAnswer = () => ({ status: 409, body: { ok: false, message: 'target real does not allow script runs' } });
  card = await open({ target: 'real', mode: 'test' });
  out.N5b = { line: line(card) };

  // ---- N6: the ROS fields: a change of the domain looks again (debounced), the same values do not; "Look again" forces
  cfg.detectAnswer = null;
  card = await open({ target: 'real', mode: 'test' });
  const dom = byId(card, 'sr-ros-domain');
  dom.value = '15'; dom.fire('input'); await settle();
  const mid = cfg.detects.length;
  await tick(); await tick();
  const afterChange = cfg.detects.slice(1).map((d) => ({ domain_id: d.domain_id, localhost_only: d.localhost_only, force: d.force }));
  const n7 = cfg.detects.length;
  byId(card, 'sr-ros-domain').fire('input'); await settle(); await tick();
  const sameValues = cfg.detects.length - n7;
  byId(card, 'sr-detect-again').fire('click'); await settle();
  out.N6 = { first: { domain_id: cfg.detects[0].domain_id, localhost_only: cfg.detects[0].localhost_only, force: cfg.detects[0].force }, beforeDebounce: mid - 1, afterChange, sameValues,
    again: cfg.detects[cfg.detects.length - 1], line: line(card) };

  // ---- N7: the arm prefix may be empty on purpose: a cleared field is sent as "", the hint is shown, detection and the default never refill it
  cfg.detectAnswer = (b) => ({ ok: true, domain_id: 11, localhost_only: 1, checked_iso: '2026-11-18T10:00:01', error: null, fields: {
    joint_states_topic: F('/joint_states', '/joint_states', 'found'), arm_prefix: F(b.names.arm_prefix, 'arm_right_', 'found', ['arm_right_'], 'only candidate'),
    head_topic: F('/h', '/h', 'found'), wrist_topic: F('/w', '/w', 'found'), controller: F('/c/follow_joint_trajectory', '/c/follow_joint_trajectory', 'found') } });
  card = await open({ target: 'real', mode: 'test' });
  const ap = byId(card, 'sr-name-arm_prefix');
  ap.value = ''; ap.fire('input'); await settle(); await tick(); await tick();
  const hintEl = byId(card, 'sr-name-hint-arm_prefix');
  out.N7 = { hint: text(hintEl), value: val(card, 'arm_prefix'), spec: cfg.previews[cfg.previews.length - 1].names, hasKey: 'arm_prefix' in (cfg.previews[cfg.previews.length - 1].names || {}) };
  const n8 = cfg.detects.length;
  byId(card, 'sr-detect-again').fire('click'); await settle(); await tick();
  out.N7.afterLook = { looks: cfg.detects.length - n8, req: cfg.detects[cfg.detects.length - 1].names.arm_prefix, value: val(card, 'arm_prefix'), spec: cfg.previews[cfg.previews.length - 1].names.arm_prefix };
  // remembered "" survives the reload and is not replaced by the default (the graph has plain joint1..6: found unchanged)
  cfg.detectAnswer = null;
  cfg.last = { model: { spec: { model_id: MODEL, target: 'real', mode: 'test', names: { arm_prefix: '' } }, saved_iso: '2026-11-16T16:52:07', run_id: '20261116_165207' }, targets: {} };
  card = await open();
  out.N7.remembered = { value: val(card, 'arm_prefix'), spec: cfg.previews[cfg.previews.length - 1].names };
  cfg.last = null;
  // a tab's stored edit with an empty prefix keeps it too
  card = await open({ target: 'real', mode: 'test', names: { arm_prefix: '' }, typed: ['arm_prefix'] });
  out.N7.stored = { value: val(card, 'arm_prefix'), req: cfg.detects[0] && cfg.detects[0].names.arm_prefix, notes: find(card, (x) => /\bsr-detect-note\b/.test(x.className)).length };

  // ---- N8 (round 4): the real-target cue, the target hook, the final button labels, a names result without domain or time
  const cueOf = (c) => { const e = byId(c, 'sr-real-cue'); return e ? text(e) : null; };
  cfg.detectAnswer = null;
  card = await open({ target: 'real', mode: 'test' });
  out.N8 = { realTest: { cue: cueOf(card), start: text(byId(card, 'sr-start')), hook: hookLog.slice(), cueFirst: byId(card, 'sr-form').children[0].attrs.id } };
  card = await open({ target: 'mock', mode: 'test' });
  out.N8.mockTest = { cue: cueOf(card), start: text(byId(card, 'sr-start')), hook: hookLog.slice() };
  byId(card, 'sr-target-real').checked = true; byId(card, 'sr-target-real').fire('change'); await settle(); await tick();
  out.N8.switchedToReal = { cue: cueOf(card), hookLast: hookLog[hookLog.length - 1] };
  byId(card, 'sr-target-mock').fire('change'); await settle(); await tick();
  out.N8.backToMock = { cue: cueOf(card), hookLast: hookLog[hookLog.length - 1] };
  MODES.push({ id: 'run', label: 'Run', moves: true, speed: false, go_start: false });
  card = await open({ target: 'real', mode: 'run' });
  out.N8.realMove = { start: text(byId(card, 'sr-start')) };
  byId(card, 'sr-start').fire('click'); await settle();
  out.N8.realConfirm = { go: text(byId(card, 'sr-confirm-start')), realSentence: text(byId(card, 'sr-confirm-real')), ack: text(find(byId(card, 'sr-confirm'), (x) => x.tagName === 'LABEL')[0]) };
  card = await open({ target: 'mock', mode: 'run' });
  byId(card, 'sr-start').fire('click'); await settle();
  out.N8.mockMove = { start: text(byId(card, 'sr-start')), confirm: !!byId(card, 'sr-confirm') };
  cfg.detectAnswer = () => ({ ok: true, error: null, fields: {} });
  card = await open({ target: 'real', mode: 'test' });
  out.N8.noFields = { line: line(card), state: byId(card, 'sr-detect-state').dataset.state };
  cfg.detectAnswer = () => ({ ok: true, domain_id: 11, localhost_only: 1, checked_iso: 'not a time', error: null, fields: {} });
  card = await open({ target: 'real', mode: 'test' });
  out.N8.badTime = { line: line(card), state: byId(card, 'sr-detect-state').dataset.state };
  cfg.detectAnswer = () => ({ ok: true, domain_id: 11, localhost_only: 1, checked_iso: '2026-11-18T10:00:01', error: 'the graph is not readable', fields: {} });
  card = await open({ target: 'real', mode: 'test' });
  out.N8.withError = { line: line(card), state: byId(card, 'sr-detect-state').dataset.state };

  console.log(JSON.stringify(out));
})().catch((e) => { console.log(JSON.stringify({ crash: String(e && e.stack || e) })); process.exit(1); });
