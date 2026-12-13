// Round 5 (2026-11-19): the confirmation is bound to the preview.  Stub DOM and canned API answers as in frontend_name_detect.js.
// usage: node frontend_round5.js <static dir>      (prints one JSON object on the last stdout line)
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
  const MODES = [{ id: 'test', label: 'Test', moves: false, speed: false, go_start: false }, { id: 'run', label: 'Run', moves: true, speed: false, go_start: false }];
  const TARGETS = [{ name: 'mock', kind: 'mock', allow_script_runs: true, ros_domain_id: 143, ros_localhost_only: 1 }, { name: 'real', kind: 'real', allow_script_runs: true, ros_domain_id: 11, ros_localhost_only: 1 }];
  const defaults = { joint_states_topic: '/joint_states', arm_prefix: 'arm_right_', head_topic: '/h', wrist_topic: '/w', controller: '/c/follow_joint_trajectory' };
  const cfg = { hold: false, held: [], previews: [], starts: [], startAnswer: null };
  const digestOf = (spec) => 'digest:' + JSON.stringify(spec) + (cfg.salt || '');
  dyn.scriptApi = async (b) => {
    if (b.action === 'script_run_preview') {
      const spec = JSON.parse(JSON.stringify(b.spec));
      cfg.previews.push(spec);
      if (cfg.hold) await new Promise((res) => cfg.held.push({ spec, release: res }));
      const real = spec.target === 'real';
      const ros = real ? Object.assign({ domain_id: 11, localhost_only: 1 }, spec.ros || {}) : { domain_id: 143, localhost_only: 1 };
      return reply({ ok: true, spec_digest: digestOf(spec), argv: ['py'], command_line: 'cmd ' + JSON.stringify(spec), env: { ROS_DOMAIN_ID: String(ros.domain_id), ROS_LOCALHOST_ONLY: String(ros.localhost_only) },
        checks: cfg.checks || [], problems: [], ok: true, arm: cfg.arm, moves: spec.mode === 'run', mode: spec.mode, mode_label: spec.mode, target: spec.target, real, model_id: spec.model_id, names: defaults, defaults, flaps: null, speed: null,
        guide: { available: false, refs: [] }, needs_confirmation: spec.mode === 'run', server: cfg.server || { state: 'ready' }, bag: { on: false, dir: '/s/bag', topics: [] },
        options: { go_start: null, max_steps: 1500, max_steps_from: 'script default', speed_scale: null, first_motion: null },
        profile: { modes: MODES, flaps: false, flap_names: [], speeds: [1.0], has_guide: false, start_pose: false, max_steps_range: [1, 20000], steps_per_s: 15, start_pose_move_s: 8, joint_limits: [] },
        script: { name: 'n', label: 'n', sha256: 'ab'.repeat(32), note: null }, targets: TARGETS, ros_editable: real, names_editable: real, stacks: [], target_ros: { ros_domain_id: real ? 11 : 143, ros_localhost_only: 1 } });
    }
    if (b.action === 'script_names_detect') return reply({ ok: true, domain_id: 11, localhost_only: 1, checked_iso: '2026-11-19T10:00:01', error: null, fields: {} });
    if (b.action === 'script_run_start') { cfg.starts.push(JSON.parse(JSON.stringify(b))); return cfg.startAnswer ? cfg.startAnswer(b) : reply({ ok: true, run_id: 'r1', run_dir: '/s/r1', pid: 1 }); }
    if (b.action === 'script_run_history') return reply({ ok: true, runs: [], last_settings: null });
    return reply({ ok: true, message: 'ok' });
  };
  const ctxFor = () => ({ gone: false, leave: [], onLeave(fn) { this.leave.push(fn); }, view: null, query: {} });
  let lastCtx = null;
  const status = { available: true, state: 'idle' };
  const open = async (stored) => {
    if (lastCtx) { lastCtx.gone = true; for (const fn of lastCtx.leave) fn(); timers.length = 0; }
    for (const k of Object.keys(store)) delete store[k];
    if (stored) store['vla_hub_script_run_form:' + MODEL] = JSON.stringify(stored);
    cfg.hold = false; cfg.held.length = 0; cfg.previews.length = 0; cfg.starts.length = 0; posts.length = 0;
    const c = lastCtx = ctxFor();
    const card = await VH.scriptRun.card(c, MODEL, { data: () => ({ control: { is_controller: true }, script_run: status }), pollSoon() {}, onTarget() {} });
    await settle();
    live['sr-form'] = byId(card, 'sr-form');
    card.refresh({ control: { is_controller: true }, script_run: status }); await settle();
    await tick(); await tick();
    return card;
  };
  const typeSteps = async (card, v) => { const i = byId(card, 'sr-maxsteps'); i.value = v; i.fire('input'); await settle(); };
  const dbg = (c) => ({ start: !!byId(c, "sr-start"), dis: byId(c, "sr-start") && byId(c, "sr-start").disabled, hint: text(byId(c, "sr-start-hint")), msg: text(byId(c, "sr-msg")), prev: cfg.previews.length });
  const view = (card) => ({ startDisabled: byId(card, 'sr-start').disabled, hint: text(byId(card, 'sr-start-hint')), cue: text(byId(card, 'sr-real-cue')),
    confirm: !!byId(card, 'sr-confirm'), confirmDisabled: byId(card, 'sr-confirm-start') ? byId(card, 'sr-confirm-start').disabled : null,
    ack: byId(card, 'sr-confirm-ack') ? !!byId(card, 'sr-confirm-ack').checked : null, updating: !!byId(card, 'sr-confirm-updating') });
  const kick = async () => { for (const fn of timers.splice(0)) fn(); await settle(); };       // run the timers WITHOUT waiting for their (held) previews
  const releaseAll = async () => { for (const x of cfg.held.splice(0)) x.release(); await settle(); await tick(); };

  // ---- R1: a delayed, out-of-order preview answer is dropped; Start sends the spec of the preview it holds and its digest
  let card = await open({ target: 'real', mode: 'run' });
  out.R1 = { initial: view(card) };
  cfg.hold = true;
  await typeSteps(card, '100'); await kick();                       // request A (held)
  await typeSteps(card, '200'); await kick();                       // request B (held)
  out.R1.heldCount = cfg.held.length; out.R1.heldSpecs = cfg.held.map((x) => x.spec.max_steps);
  out.R1.whileStale = view(card);
  const all = cfg.held.splice(0);                                   // the stub timers also fire the idle refresh: several requests, oldest first
  all[all.length - 1].release(); await settle(); await tick();      // the newest answer first
  out.R1.afterNewer = view(card);
  for (const x of all.slice(0, -1)) x.release();                    // the older ones, late (some for the 100 steps)
  await settle(); await tick();
  out.R1.afterOlder = view(card);
  cfg.hold = false;
  byId(card, 'sr-start').fire('click'); await settle();
  if (!byId(card, 'sr-confirm-ack')) throw new Error('no confirmation: ' + JSON.stringify([dbg(card), out.R1]));
  byId(card, 'sr-confirm-ack').checked = true; byId(card, 'sr-confirm-ack').fire('change');
  byId(card, 'sr-confirm-start').fire('click'); await settle();
  out.R1.start = cfg.starts.slice();
  out.R1.expect = digestOf(Object.assign({}, cfg.previews[cfg.previews.length - 1]));
  out.R1.shownCommand = null;

  // ---- R2: Start is disabled while the preview is stale (edited, debounce not run yet; request out)
  card = await open({ target: 'real', mode: 'run' });
  await typeSteps(card, '300');                                      // the form changed, the preview request is not even sent yet
  out.R2 = { edited: view(card) };
  cfg.hold = true;
  await kick();                                                      // request sent, held
  out.R2.pending = view(card);
  cfg.hold = false;
  await releaseAll();
  out.R2.fresh = view(card);

  // ---- R3: an edit while the confirmation is open closes it and clears the acknowledgement (several inputs)
  out.R3 = {};
  for (const [label, edit] of [
    ['step limit', async (c) => { await typeSteps(c, '411'); }],
    ['domain', async (c) => { const i = byId(c, 'sr-ros-domain'); i.value = '77'; i.fire('input'); i.fire('change'); await settle(); }],
    ['mode', async (c) => { byId(c, 'sr-mode-test').fire('click'); await settle(); }],
    ['target', async (c) => { byId(c, 'sr-target-mock').fire('change'); await settle(); }],
  ]) {
    card = await open({ target: 'real', mode: 'run' });
    byId(card, 'sr-start').fire('click'); await settle();
    if (!byId(card, 'sr-confirm-ack')) throw new Error('no confirmation: ' + JSON.stringify(dbg(card)));
    byId(card, 'sr-confirm-ack').checked = true; byId(card, 'sr-confirm-ack').fire('change');
    const before = view(card);
    await edit(card);
    const during = view(card);
    await tick(); await settle();
    const after = view(card);
    out.R3[label] = { before, during, after, starts: cfg.starts.length };
  }
  // reopened after an edit: the acknowledgement is not remembered
  card = await open({ target: 'real', mode: 'run' });
  byId(card, 'sr-start').fire('click'); await settle();
  byId(card, 'sr-confirm-ack').checked = true; byId(card, 'sr-confirm-ack').fire('change');
  await typeSteps(card, '12'); await tick(); await settle();
  byId(card, 'sr-start').fire('click'); await settle();
  out.R3.reopened = view(card);

  // ---- R4: a refused start (409) says why and keeps nothing running
  card = await open({ target: 'mock', mode: 'run' });
  cfg.startAnswer = () => reply({ ok: false, message: 'The settings changed after the confirmation: review them again', refused: true, digest_mismatch: true }, 409);
  const pvBefore409 = cfg.previews.length;
  byId(card, 'sr-start').fire('click'); await settle();
  out.R4 = { msg: text(byId(card, 'sr-msg')), starts: cfg.starts.map((s) => ({ confirmed: s.confirmed, digest: s.expect_digest })) };
  await settle();
  out.R4.previewedAgain = cfg.previews.length > pvBefore409;          // after a 409 the form asks for a fresh preview at once
  cfg.startAnswer = null;

  // ---- R5 (round 6): a preview for the SAME settings that was already out when the confirmation opened comes back with another digest (e.g. the
  // server resolved something else): the card closes and nothing starts.  With the same digest the card stays open (no false alarm).
  out.R5 = {};
  for (const [label, salt] of [['changed', ':other-checkpoint'], ['same', '']]) {
    card = await open({ target: 'real', mode: 'run' });
    cfg.hold = true;
    await kick();                                                    // the idle refresh: a same-key preview, held
    const held = cfg.held.length;
    const beforeOpen = view(card);
    byId(card, 'sr-start').fire('click'); await settle();
    if (!byId(card, 'sr-confirm-ack')) throw new Error('no confirmation (R5): ' + JSON.stringify(dbg(card)));
    byId(card, 'sr-confirm-ack').checked = true; byId(card, 'sr-confirm-ack').fire('change');
    const opened = view(card);
    cfg.salt = salt; cfg.hold = false;
    for (const x of cfg.held.splice(0)) x.release();
    await settle();
    const after = view(card);
    const msg = text(byId(card, 'sr-msg'));
    if (after.confirm && !after.confirmDisabled) { byId(card, 'sr-confirm-start').fire('click'); await settle(); }
    out.R5[label] = { held, beforeOpen, opened, after, msg, starts: cfg.starts.map((s) => s.expect_digest), lastDigest: digestOf(cfg.previews[cfg.previews.length - 1]) };
    cfg.salt = '';
  }
  // ---- R6 (round 6): the real card says the resolved arm, lists the notes, shows the server line (stub / outside marked); the checks fold says "updating" while stale
  out.R6 = {};
  const NOTES = [{ id: 'script_note', ok: false, blocking: false, text: 'script version note: the off-track monitor is off' },
                 { id: 'names_on_robot', ok: false, blocking: false, text: 'names not checked on the robot (Could not look: none) - look again' },
                 { id: 'python', ok: true, blocking: true, text: 'python ok' }, { id: 'ros_env', ok: true, blocking: true, text: 'ros ok' }];
  for (const [label, arm, server, checks] of [
    ['left', 'arm_left', { state: 'ready', model: 'runA', step: 6000, checkpoint: '/ck/runA/checkpoint-6000', outside: false, stub: false, port: 5555 }, NOTES],
    ['right', 'arm_right', { state: 'foreign', model: 'runA', step: 3200, outside: true, stub: false, port: 5599 }, []],
    ['stub', 'arm_left', { state: 'ready', model: 'runA', step: null, outside: false, stub: true, port: 5600 }, []],
    ['unknown', undefined, { state: 'ready' }, []],
    ['blocked', 'arm_left', { state: 'ready', model: 'runA', step: 1, outside: false, stub: false, port: 1 }, [{ id: 'server', ok: false, blocking: true, text: 'no server' }]],
  ]) {
    cfg.arm = arm; cfg.server = server; cfg.checks = checks;
    card = await open({ target: 'real', mode: 'run' });
    const cueBefore = text(byId(card, 'sr-real-cue'));
    const chip = find(byId(card, 'sr-start-target'), (x) => x.className.includes('chip')).map(text).join('|');
    const foldFresh = byId(card, 'sr-checks-ok-fold') ? text(find(byId(card, 'sr-checks-ok-fold'), (x) => x.tagName === 'SUMMARY')[0]) : null;
    cfg.hold = true;
    await typeSteps(card, '500'); await kick();                      // the preview is stale now
    const foldStale = byId(card, 'sr-checks-ok-fold') ? text(find(byId(card, 'sr-checks-ok-fold'), (x) => x.tagName === 'SUMMARY')[0]) : null;
    cfg.hold = false; await releaseAll();
    byId(card, 'sr-start').fire('click'); await settle();
    const notes = byId(card, 'sr-confirm-notes');
    byId(card, 'sr-confirm-ack').checked = true; byId(card, 'sr-confirm-ack').fire('change');
    out.R6[label] = { sentence: text(byId(card, 'sr-confirm-real')), cueBefore, chip, server: text(byId(card, 'sr-confirm-server')), notes: notes ? find(notes, (x) => x.tagName === 'LI').map((li) => ({ cls: li.className, text: text(li) })) : [],
      confirmDisabled: byId(card, 'sr-confirm-start').disabled, foldFresh, foldStale, scrolled: scrolled.includes('sr-confirm') };
  }
  cfg.arm = undefined; cfg.server = null; cfg.checks = null;
  console.log(JSON.stringify(out));
})().catch((e) => { console.log(JSON.stringify({ crash: String(e && e.stack || e) })); process.exit(1); });
