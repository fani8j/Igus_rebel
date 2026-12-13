// Runs static/app.js against a stub DOM and a canned /api/state, to catch runtime errors in every render path.
// usage: node frontend_smoke.js app.js state.json [present]
const fs = require('fs');
const [appPath, statePath, mode] = process.argv.slice(2);
const state = JSON.parse(fs.readFileSync(statePath, 'utf8'));
const elements = {};
const listeners = {};
const TABS = ['summary', 'detection', 'phases', 'plan', 'log', 'inspection'];
function makeEl(id, extra) {
  const el = Object.assign({ id, dataset: {}, style: {}, hidden: false, textContent: '', innerHTML: '', value: '', checked: false, className: '', disabled: false, scrollTop: 0, scrollHeight: 0,
    classList: { add() {}, remove() {}, contains() { return false; }, toggle() {} },
    addEventListener(ev, fn) { (listeners[id + ':' + ev] = listeners[id + ':' + ev] || []).push(fn); },
    setAttribute(k, v) { el['attr_' + k] = v; }, removeAttribute(k) { delete el[k]; }, querySelectorAll() { return []; }, querySelector() { return makeEl(id + '>'); },
    showModal() { throw new Error('showModal() must not be used: it makes the Software stop button inert'); },
    show() { el.open = true; el.opened = true; if (id === 'dlg-confirm' && autoYes) setImmediate(() => el_yes()); },
    close() { const was = el.open; el.open = false; el.opened = false; if (was) for (const fn of listeners[id + ':close'] || []) fn(); } }, extra || {});
  return el;
}
let autoYes = true;
const el_yes = () => { const y = elements['dlg-confirm-yes']; if (y && y.onclick) y.onclick(); };
const tabEls = TABS.map((t) => makeEl('tab-' + t, { dataset: { tab: t } }));
for (const t of tabEls) elements[t.id] = t;
const document = { hidden: false, getElementById(id) { return elements[id] = elements[id] || makeEl(id); },
  querySelectorAll(sel) { return sel === '.tab' ? tabEls : []; }, addEventListener(ev, fn) { (listeners['document:' + ev] = listeners['document:' + ev] || []).push(fn); }, body: { classList: { add() {} } } };
const calls = [];
global.document = document;
global.window = { location: { href: 'http://127.0.0.1:1/' + (mode === 'present' ? '?view=present' : '') + '?token=T', search: mode === 'present' ? '?view=present' : '' }, crypto: { randomUUID: () => 'page-1' } };
global.crypto = global.window.crypto;
const store = {};
global.sessionStorage = { getItem: (k) => store[k] || null, setItem: (k, v) => { store[k] = v; } };
const lstore = process.env.SMOKE_LOCALSTORAGE ? JSON.parse(process.env.SMOKE_LOCALSTORAGE) : {};
global.localStorage = { getItem: (k) => (k in lstore ? lstore[k] : null), setItem: (k, v) => { lstore[k] = String(v); } };
global.history = { replaceState() {} };
global.performance = { now: () => Date.now() };
global.requestAnimationFrame = () => 1;
global.cancelAnimationFrame = () => {};
global.setInterval = () => 1;
global.setTimeout = () => 1;
global.clearTimeout = () => {};
global.URL = Object.assign(URL, { createObjectURL: () => 'blob:x', revokeObjectURL() {} });
global.fetch = async (path, opts) => {
  calls.push({ path, method: (opts && opts.method) || 'GET', body: opts && opts.body });
  const json = (obj, status) => ({ ok: !status || status < 400, status: status || 200, json: async () => obj, blob: async () => ({}) });
  if (path.startsWith('/api/state')) return json(state);
  if (path.startsWith('/api/detection')) return { ok: true, status: 200, json: async () => ({}), blob: async () => ({}) };
  if (path.startsWith('/api/inspection/image')) return { ok: true, status: 200, json: async () => ({}), blob: async () => ({}) };
  if (path.startsWith('/api/inspection/truth')) {
    if (opts && opts.method === 'POST') {
      const b = JSON.parse(opts.body);
      if (global.truthNeedsOverwrite && !b.overwrite) return json({ ok: false, needs_overwrite: true, message: 'truth.json already exists' }, 409);
      return json({ ok: true, summary: ['top_seam: FULLY CUT (physical truth), length 441 mm'] });
    }
    return json({ ok: true, box_id: 'boxA', has_session: true, existing: null,
      lines: { top_seam: { length_mm: 441.2, reference: 'ref top', cut_path_span_mm: null }, left_face: { length_mm: 310, reference: 'ref left', cut_path_span_mm: [75, 233] }, right_face: { length_mm: 310, reference: 'ref right', cut_path_span_mm: null } } });
  }
  if (path.startsWith('/api/inspection/')) return json({ ok: true, message: path.split('/').pop() + ' ok', job: 'insp1' });
  if (path.startsWith('/api/action')) {
    const a = JSON.parse(opts.body).action;
    const extra = ['detect', 'plan', 'detect_and_plan'].includes(a) && state.job ? { job: state.job.id } : {};
    return json(Object.assign({ ok: true, message: a === 'rearm' ? 'rearmed (plan cleared)' : (extra.job ? a + ' started' : 'sent'), steps: {} }, extra));
  }
  return { ok: false, status: 503, json: async () => ({ message: 'no signal' }), blob: async () => ({}) };
};
const code = fs.readFileSync(appPath, 'utf8');
const settle = async (n) => { for (let i = 0; i < (n || 20); i++) await new Promise((r) => setImmediate(r)); };
(async () => {
  new Function(code)();
  await settle();
  const out = {
    uiSwitchHidden: elements['ui-switch'].hidden, vlaHref: elements['vla-link'].href,
    pill: elements['state-pill'].textContent, pillClass: elements['state-pill'].className,
    chips: elements['chips'].innerHTML, steps: elements['steps'].innerHTML,
    cutDisabled: elements['cut-btn'].disabled, enableText: elements['btn-enable'].textContent, enable: elements['btn-enable']['attr_aria-checked'],
    readback: elements['gates-readback'].textContent, op: elements['op-label'].textContent, takeHidden: elements['take-control'].hidden,
    why: elements['why'].textContent, execLine: elements['exec-line'].textContent, execLineHidden: elements['exec-line'].hidden,
    calls: calls.map((c) => c.method + ' ' + c.path), tabs: {}, result: elements['result-body'].innerHTML,
    perm: { text: elements['perm-line'].textContent, cls: elements['perm-line'].className, hidden: elements['perm-line'].hidden },
    place: { html: elements['place-notes'].innerHTML, hidden: elements['place-notes'].hidden },
    allow: { hidden: elements['allow-row'].hidden, text: elements['btn-allow'].textContent, checked: elements['btn-allow']['attr_aria-checked'],
      disabled: elements['btn-allow'].disabled, readback: elements['allow-readback'].textContent },
  };
  // camera on/off menu
  const camChange = (cam, checked) => { for (const fn of listeners['cam-menu:change'] || []) fn({ target: { dataset: { cam }, checked } }); };
  out.cams = { menu: elements['cam-menu'].innerHTML, small: elements['small-tiles'].innerHTML, large: elements['cap-large'].textContent };
  camChange('scene', false);
  out.cams.afterSceneOff = { large: elements['cap-large'].textContent, small: elements['small-tiles'].innerHTML, saved: lstore['dual_cut_ui.cameras_off'] };
  const names = Object.keys(state.cameras || {});
  for (const n of names) camChange(n, false);
  out.cams.allOff = { large: elements['cap-large'].textContent, nosig: elements['nosig-large'].textContent, nosigHidden: elements['nosig-large'].hidden, small: elements['small-tiles'].innerHTML };
  for (const n of names) camChange(n, true);
  out.cams.allOn = { small: elements['small-tiles'].innerHTML, saved: lstore['dual_cut_ui.cameras_off'] };
  for (const fn of listeners['cam-menu-btn:click'] || []) fn();
  out.cams.menuOpen = elements['cam-menu'].hidden === false && elements['cam-menu-btn']['attr_aria-expanded'] === 'true';
  for (const fn of listeners['document:keydown'] || []) fn({ key: 'Escape' });
  out.cams.menuClosedByEsc = elements['cam-menu'].hidden === true;
  for (const t of tabEls) {
    for (const fn of listeners[t.id + ':click'] || []) fn();
    await settle(5);
    out.tabs[t.dataset.tab] = t.dataset.tab === 'inspection' ? 'inspection-body hidden=' + elements['inspection-body'].hidden + ' result-body hidden=' + elements['result-body'].hidden : elements['result-body'].innerHTML;
  }
  for (const fn of listeners['tab-summary:click'] || []) fn();
  await settle(5);
  // an action reply must survive later renders
  if (mode !== 'present') {
    for (const fn of listeners['btn-rearm:click'] || []) fn();
    await settle(30);
    out.lastAfterRearm = elements['last-action'].textContent;
    out.lastClass = elements['last-action'].className;
    for (const fn of listeners['tab-plan:click'] || []) fn();      // forces render()
    for (const fn of listeners['tab-summary:click'] || []) fn();
    await settle(5);
    out.lastAfterRender = elements['last-action'].textContent;
  }
  const posts = (name) => calls.filter((c) => c.method === 'POST' && c.body && c.body.includes('"' + name + '"')).length;
  if (mode !== 'present') {
    // a job this page started: the last-action line shows its result once it has ended
    for (const fn of listeners['btn-dp:click'] || []) fn();
    await settle(30);
    out.lastAfterJob = elements['last-action'].textContent;
    out.lastAfterJobClass = elements['last-action'].className;
    // Software stop must stay clickable with every dialog open
    out.dialogs = {};
    const stopWorks = async () => { const n = posts('software_stop'); for (const fn of listeners['stop:click'] || []) await fn(); await settle(5); return posts('software_stop') === n + 1; };
    const backdropHidden = () => elements['backdrop'].hidden;
    for (const fn of listeners['cut-btn:click'] || []) fn();
    out.dialogs.cut = { open: elements['dlg-cut'].open === true, backdropShown: backdropHidden() === false, stop: await stopWorks(), stillOpen: elements['dlg-cut'].open === true };
    for (const fn of listeners['dlg-cut-no:click'] || []) fn();
    out.dialogs.cut.backdropGone = backdropHidden() === true;
    for (const fn of listeners['tab-detection:click'] || []) fn();
    await settle(20);
    for (const fn of listeners['result-body:click'] || []) fn({ target: { classList: { contains: () => true } } });
    out.dialogs.image = { open: elements['dlg-image'].open === true, backdropShown: backdropHidden() === false, stop: await stopWorks() };
    for (const fn of listeners['document:keydown'] || []) fn({ key: 'Escape' });
    out.dialogs.image.closedByEsc = elements['dlg-image'].open !== true && backdropHidden() === true;
    autoYes = false;
    const rearmBefore = posts('rearm');
    for (const fn of listeners['btn-rearm:click'] || []) fn();
    await settle(5);
    out.dialogs.confirm = { open: elements['dlg-confirm'].open === true, backdropShown: backdropHidden() === false, stop: await stopWorks() };
    for (const fn of listeners['backdrop:click'] || []) fn();
    await settle(5);
    out.dialogs.confirm.cancelledByBackdrop = elements['dlg-confirm'].open !== true && backdropHidden() === true && posts('rearm') === rearmBefore;
    autoYes = true;
  }
  if (mode !== 'present') {
    // the blocked-detection switch: a confirm dialog first (ON), no dialog for OFF
    for (const fn of listeners['btn-allow:click'] || []) fn();
    await settle(10);
    out.allowPosts = calls.filter((c) => c.method === 'POST' && c.body && c.body.includes('set_allow_blocked_detection')).map((c) => c.body);
    out.allowDialogTitle = elements['dlg-confirm-title'].textContent;
    out.allowDialogText = elements['dlg-confirm-text'].textContent;
  }
  if (mode !== 'present') {
    // ---- the per-arm side-cut offsets card: read-back, restore note, client-side range check, Apply / Reset posts
    const E = (id) => document.getElementById(id);
    const offPosts = () => calls.filter((c) => c.method === 'POST' && c.body && c.body.includes('side_cut_offsets')).map((c) => JSON.parse(c.body));
    out.off = { summary: E('off-summary').textContent, leftRb: E('off-left-readback').textContent, rightRb: E('off-right-readback').textContent,
      leftIn: ['toward', 'up', 'end_out', 'top_across', 'back_up', 'down_deg'].map((k) => E('off-left-' + k).value), rightIn: ['toward', 'up', 'end_out', 'top_across', 'back_up', 'down_deg'].map((k) => E('off-right-' + k).value),
      leftAngled: E('off-left-angled').textContent, leftAngledClass: E('off-left-angled').className, rightAngled: E('off-right-angled').textContent, rightAngledClass: E('off-right-angled').className, leftNote: E('off-left-note').textContent, leftLift: E('off-left-edgelift').textContent, leftLiftClass: E('off-left-edgelift').className, rightLift: E('off-right-edgelift').textContent, leftLiftChecked: E('off-left-edge_lift').checked, rightLiftChecked: E('off-right-edge_lift').checked, snapLift: E('off-snapshot-lift').textContent, rightNote: E('off-right-note').textContent, notice: E('off-notice').textContent, noticeHidden: E('off-notice').hidden,
      leftRestoreHidden: E('off-left-restore').hidden, rightRestoreHidden: E('off-right-restore').hidden, applyDisabled: E('off-left-apply').disabled, resetDisabled: E('off-right-reset').disabled };
    const before = offPosts().length;
    E('off-left-toward').value = '99'; E('off-left-up').value = '4'; E('off-left-end_out').value = '5'; E('off-left-top_across').value = '2'; E('off-left-down_deg').value = '31';
    for (const fn of listeners['off-left-toward:input'] || []) fn();
    for (const fn of listeners['off-left-apply:click'] || []) await fn();
    await settle(10);
    out.off.rangePosts = offPosts().length - before;
    out.off.rangeMsg = E('last-action').textContent;
    E('off-left-toward').value = '3';          // toward fine now, down_deg 31 is out of [0, 30]
    for (const fn of listeners['off-left-apply:click'] || []) await fn();
    await settle(10);
    out.off.rangeMsgDeg = E('last-action').textContent;
    out.off.rangePostsDeg = offPosts().length - before;
    E('off-left-down_deg').value = '15';
    for (const fn of listeners['off-left-apply:click'] || []) await fn();
    await settle(10);
    out.off.applyPosts = offPosts().slice(before);
    for (const fn of listeners['off-right-reset:click'] || []) await fn();
    await settle(10);
    out.off.allPosts = offPosts().slice(before);
  }
  if (mode !== 'present' && state.inspection) {
    // ---- the Inspection tab
    const el = (id) => document.getElementById(id);
    const P = (sub) => calls.filter((c) => c.method === 'POST' && c.path === '/api/inspection/' + sub).map((c) => JSON.parse(c.body));
    for (const fn of listeners['tab-inspection:click'] || []) fn();
    await settle(10);
    out.insp = { resultHidden: el('result-body').hidden, inspHidden: el('inspection-body').hidden, mode: el('insp-mode').textContent, modeClass: el('insp-mode').className,
      status: el('insp-status').textContent, box: el('insp-box').value, before: el('insp-before').disabled, after: el('insp-after').disabled, why: el('insp-why').textContent,
      stopDisabled: el('insp-stop').disabled, prompt: el('insp-prompt').innerHTML, move: el('insp-move').textContent, plan: el('insp-plan').innerHTML, caps: el('insp-caps').innerHTML,
      log: el('insp-log').textContent, unconfirmedHidden: el('insp-unconfirmed').hidden, bannerUnconfirmedHidden: el('banner-unconfirmed').hidden,
      bannerUnconfirmedText: el('banner-unconfirmed').textContent, unconfirmedText: el('insp-unconfirmed').textContent, orphanHidden: el('banner-orphan').hidden, orphanText: el('banner-orphan-text').textContent, runLineHidden: el('insp-run-line').hidden, runText: el('insp-run-text').textContent, offerCardHidden: el('insp-offer-card').hidden, offerHidden: el('insp-offer').hidden };
    // the UI-local motion switch: disabled when blocked; otherwise confirm dialog, then POST /api/inspection/motion
    const sw = el('insp-motion');
    out.insp.motionText = sw.textContent; out.insp.motionChecked = sw['attr_aria-checked']; out.insp.motionDisabled = sw.disabled; out.insp.motionRb = el('insp-motion-rb').textContent;
    if (!sw.disabled && !state.inspection.motion.on) { for (const fn of listeners['insp-motion:click'] || []) await fn(); await settle(10); }
    out.insp.motionPosts = P('motion');
    for (const fn of listeners['orphan-stop:click'] || []) await fn();
    await settle(5);
    out.insp.orphanStopPosts = P('stop_orphan').length;
    // hold-to-confirm: a release before 1.5 s sends nothing, a full hold sends the answer with hold_ms, for the CURRENT prompt only
    let fakeNow = 1000;
    performance.now = () => fakeNow;
    const rafs = [];
    global.requestAnimationFrame = (fn) => { rafs.push(fn); return rafs.length; };
    const runRaf = () => { const q = rafs.splice(0); for (const f of q) f(); };
    const pp = state.inspection.job && state.inspection.job.pending_prompt;
    if (pp) {
      const bar = { style: {} };
      const holdBtn = { dataset: { pid: String(pp.id), answer: pp.kind === 'move_confirm_once' ? 'move' : 'go' }, disabled: false, querySelector: () => bar, closest: () => holdBtn };
      const down = { target: holdBtn, preventDefault() {} };
      for (const fn of listeners['insp-prompt:pointerdown'] || []) fn(down);
      fakeNow += 500; runRaf();
      for (const fn of listeners['insp-prompt:pointerup'] || []) fn({});
      await settle(5);
      out.insp.earlyRelease = { posts: P('answer').length, bar: bar.style.width };
      fakeNow += 100;
      for (const fn of listeners['insp-prompt:pointerdown'] || []) fn(down);
      fakeNow += 700; runRaf(); out.insp.midBar = bar.style.width;
      fakeNow += 900; runRaf();
      await settle(10);
      out.insp.fullHold = P('answer');
      // a button that is not a hold (skip) answers at once; ACK asks first
      const skip = { dataset: { pid: String(pp.id), answer: 'skip' }, closest: () => skip };
      for (const fn of listeners['insp-prompt:click'] || []) await fn({ target: skip });
      await settle(10);
      out.insp.answers = P('answer');
      // an old prompt id is never held (the page cancels it when the pending prompt changed)
      const stale = { dataset: { pid: String(pp.id + 99), answer: 'go' }, disabled: false, querySelector: () => bar, closest: () => stale };
      const before = P('answer').length;
      for (const fn of listeners['insp-prompt:pointerdown'] || []) fn({ target: stale, preventDefault() {} });
      fakeNow += 2000; runRaf(); await settle(5);
      out.insp.staleHold = P('answer').length - before;
    }
    for (const fn of listeners['insp-stop:click'] || []) await fn();
    await settle(5);
    out.insp.stopPosts = P('stop').length;
    el('insp-box').value = 'boxA'; el('insp-scale').value = '0.10'; el('insp-views').value = 'all'; el('insp-arm-left').checked = true; el('insp-arm-right').checked = true;
    for (const fn of listeners['insp-before:click'] || []) await fn();
    await settle(10);
    out.insp.startPosts = P('start');
    // truth form
    for (const fn of listeners['insp-truth-open:click'] || []) await fn();
    await settle(10);
    out.insp.truthForm = el('insp-truth').innerHTML;
    const lineEl = (name, fully, uncut, len) => ({ dataset: { line: name }, querySelector: (sel) => ({ '[data-f="fully"]': { value: fully }, '[data-f="uncut"]': { value: uncut }, '[data-f="length"]': { value: len }, '[data-f="note"]': { value: 'n' } })[sel] });
    el('insp-truth').querySelectorAll = () => [lineEl('top_seam', 'y', '', '441.2'), lineEl('left_face', 'n', '75-120', '310'), lineEl('right_face', '', '', '310')];
    global.truthNeedsOverwrite = true;
    for (const fn of listeners['insp-truth:click'] || []) await fn({ target: { dataset: { act: 'truth-save' } } });
    await settle(10);
    out.insp.truthPosts = calls.filter((c) => c.method === 'POST' && c.path.startsWith('/api/inspection/truth')).map((c) => JSON.parse(c.body));
    out.insp.truthMsg = el('insp-truth-msg').textContent;
    for (const fn of listeners['tab-summary:click'] || []) fn();
    await settle(5);
  }
  for (const fn of listeners['stop:click'] || []) await fn();
  await settle(10);
  out.afterStop = calls.filter((c) => c.method === 'POST').map((c) => c.body);
  out.stopBanner = elements['banner-stop-text'].textContent;
  out.lastAfterStop = elements['last-action'].textContent;
  for (const fn of listeners['cut-btn:click'] || []) fn();
  out.cutDialogOpen = document.getElementById('dlg-cut').opened === true;
  out.cutSummary = document.getElementById('dlg-cut-summary').innerHTML;
  console.log(JSON.stringify(out));
})().catch((e) => { console.error('SMOKE FAILED', e); process.exit(1); });
