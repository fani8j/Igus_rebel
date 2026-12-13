// Scenario for test_frontend_copies.py (run through frontend_smoke.js with fixture key "scenario"): every state of the "On this computer" block
// of the Run page of a GR00T model, the "read from" lines of the server card, and the link on the Add a model page.
module.exports = async (H) => {
  const { byId, find, text, go, settle, dyn, IDLE_SRV, posts, timers } = H;
  const R = {};
  const GB = 1e9;
  const LOC_OK = { key: 'system', label: 'System SSD', path: '/home/u/.local/share/vla_hub/models', available: true, reason: null, free_bytes: 83 * GB };
  const LOC_OFF = { key: 'ssd2', label: 'Second internal SSD (Windows data disk)', path: '/media/x/vla_hub_models', available: false, reason: 'not mounted', free_bytes: null };
  const LOC_SMALL = { key: 'tiny', label: 'Small disk', path: '/tiny', available: true, reason: null, free_bytes: 4.6 * GB };
  const step = (o) => Object.assign({ state: 'none', size_bytes: 12.6 * GB, location: null, label: null, reason: null, created_iso: null, path: null, folder: null, source: '/drive/modelX/checkpoint-100' }, o || {});
  const copiesDoc = (steps, job, locs) => ({ enabled: true, min_free_after_bytes: 10 * GB, locations: locs || [LOC_OK, LOC_OFF, LOC_SMALL], steps, job: job || null });
  const serve = (copies, extra) => { dyn.modelServer = Object.assign({}, IDLE_SRV, { copies }, extra || {}); window.VH.modelServerForget(); };
  const card = async (hash) => { const root = await go(hash || '#/robot?model=modelX'); return { root, card: byId(root, 'model-run-card') }; };
  const block = (c) => byId(c, 'model-copies');
  const buttons = (c) => find(block(c), (x) => x.tagName === 'BUTTON').map((b) => ({ id: b.attrs.id || '', text: text(b), disabled: !!b.disabled, title: b.title || '' }));
  const snap = (c) => ({ text: text(block(c)), buttons: buttons(c), empty: block(c).children.length === 0 });
  const picks = async (c, n) => { byId(c, 'model-step').value = String(n); byId(c, 'model-step').fire('change'); await settle(); };
  // the default step is the newest (200); step 100 has the states below
  const STEPS = (s100, s200) => ({ '100': s100, '200': s200 || step({ source: '/drive/modelX/checkpoint-200' }) });

  // ---- no copy
  serve(copiesDoc(STEPS(step())));
  let { root, card: c } = await card();
  R.stepOptions = find(byId(c, 'model-step'), (x) => x.tagName === 'OPTION').map(text);
  R.defaultStep = byId(c, 'model-step').value;
  R.noneDefault = snap(c);
  await picks(c, 100);
  R.none = snap(c);
  R.noneBtnIds = find(block(c), (x) => x.dataset && x.dataset.loc).map((x) => [x.dataset.loc, x.dataset.state]);
  // keep a copy: one click starts it, with the model, the step and the location
  const keep = find(block(c), (x) => x.tagName === 'BUTTON' && /Keep a copy on System SSD/.test(text(x)))[0];
  dyn.actionHook = (b) => (b.action === 'copy_model_local' ? { body: { ok: true, message: 'copying modelX step 100 to this computer', job: {}, server: Object.assign({}, IDLE_SRV, { copies: copiesDoc(STEPS(step({ state: 'copying' }), null), { state: 'running', model_id: 'modelX', step: 100, location: 'system', progress: { phase: 'copy', done_bytes: 1 * GB, total_bytes: 12.6 * GB, bytes_per_s: 74e6, percent: 7.9 }, eta_s: 156 }) }) } } : null);
  const nP = posts.length;
  keep.fire('click'); await settle();
  R.keepPost = posts.slice(nP).map((q) => q.body);
  R.afterKeep = snap(c);
  dyn.actionHook = null;

  // ---- copying (copy phase, then check phase), cancel
  serve(copiesDoc(STEPS(step({ state: 'copying' })), { state: 'running', model_id: 'modelX', step: 100, location: 'system', progress: { phase: 'copy', done_bytes: 4.2 * GB, total_bytes: 12.6 * GB, bytes_per_s: 74e6, percent: 33.3 }, eta_s: 113 }));
  ({ root, card: c } = await card()); await picks(c, 100);
  R.copying = snap(c);
  R.copyingBar = byId(c, 'copy-bar').attrs['aria-valuenow'];
  serve(copiesDoc(STEPS(step({ state: 'copying' })), { state: 'running', model_id: 'modelX', step: 100, location: 'system', progress: { phase: 'verify', done_bytes: 6.3 * GB, total_bytes: 12.6 * GB, bytes_per_s: 900e6, percent: 50 }, eta_s: null }));
  ({ root, card: c } = await card()); await picks(c, 100);
  R.verifying = snap(c);
  dyn.actionHook = (b) => (b.action === 'cancel_model_copy' ? { body: { ok: true, message: 'copy cancelled; the half-made files are removed' } } : null);
  const nC = posts.length;
  byId(c, 'copy-cancel').fire('click'); await settle();
  R.cancelPost = posts.slice(nC).map((q) => q.body);
  dyn.actionHook = null;
  // another step is being copied: this one (200) shows no copy but the buttons are disabled
  serve(copiesDoc(STEPS(step({ state: 'copying' })), { state: 'running', model_id: 'modelX', step: 100, location: 'system', progress: { phase: 'copy', done_bytes: 1 * GB, total_bytes: 12.6 * GB, bytes_per_s: 74e6, percent: 8 }, eta_s: 150 }));
  ({ root, card: c } = await card());
  R.otherRunning = snap(c);
  // a failed copy of this step is told
  serve(copiesDoc(STEPS(step(), step({ source: '/drive/modelX/checkpoint-200' })), { state: 'failed', model_id: 'modelX', step: 200, location: 'system', error: 'needs 12.6 GB and must leave 10 GB free; 4.6 GB free', message: 'x', progress: null }));
  ({ root, card: c } = await card());
  R.failedJob = snap(c);

  // ---- valid copy: path, remove with a confirmation
  const valid = step({ state: 'valid', location: 'system', label: 'System SSD', created_iso: '2026-11-17T10:12:03', path: '/home/u/.local/share/vla_hub/models/modelX/checkpoint-100', folder: '/x' });
  serve(copiesDoc(STEPS(valid)));
  ({ root, card: c } = await card()); await picks(c, 100);
  R.valid = snap(c);
  R.validPath = text(byId(c, 'copy-path'));
  R.validConfirmBefore = !!byId(c, 'copy-confirm');
  byId(c, 'copy-remove').fire('click'); await settle();
  R.validConfirm = text(byId(c, 'copy-confirm'));
  R.validPostBeforeConfirm = posts.filter((q) => q.body && q.body.action === 'remove_model_copy').length;
  byId(c, 'copy-remove-cancel').fire('click'); await settle();
  R.validAfterCancel = { confirm: !!byId(c, 'copy-confirm'), removeButton: !!byId(c, 'copy-remove') };
  dyn.actionHook = (b) => (b.action === 'remove_model_copy' ? { body: { ok: true, message: 'the copy of modelX step 100 was removed; the model on the drive is untouched', server: Object.assign({}, IDLE_SRV, { copies: copiesDoc(STEPS(step())) }) } } : null);
  byId(c, 'copy-remove').fire('click'); await settle();
  const nR = posts.length;
  byId(c, 'copy-remove-confirm').fire('click'); await settle();
  R.removePost = posts.slice(nR).map((q) => q.body);
  R.afterRemove = snap(c);
  R.removeMsg = text(byId(c, 'model-action-msg'));
  dyn.actionHook = null;
  // a refusal from the server is shown as the sentence it is
  serve(copiesDoc(STEPS(valid)));
  ({ root, card: c } = await card()); await picks(c, 100);
  dyn.actionHook = (b) => (b.action === 'remove_model_copy' ? { status: 409, body: { ok: false, message: 'the model server of this hub runs from this copy: unload it first' } } : null);
  byId(c, 'copy-remove').fire('click'); await settle();
  byId(c, 'copy-remove-confirm').fire('click'); await settle();
  R.removeRefused = text(byId(c, 'model-action-msg'));
  dyn.actionHook = null;

  // ---- not valid: the reason, remove, copy again (remove, then copy)
  const bad = step({ state: 'invalid', location: 'system', label: 'System SSD', reason: 'the model on the drive changed after the copy was made', created_iso: '2026-11-16T09:00:00' });
  serve(copiesDoc(STEPS(bad)));
  ({ root, card: c } = await card()); await picks(c, 100);
  R.invalid = snap(c);
  const log = [];
  dyn.actionHook = (b) => { log.push(b.action); return b.action === 'remove_model_copy' ? { body: { ok: true, message: 'removed', server: Object.assign({}, IDLE_SRV, { copies: copiesDoc(STEPS(step())) }) } }
    : b.action === 'copy_model_local' ? { body: { ok: true, message: 'copying', job: {}, server: Object.assign({}, IDLE_SRV, { copies: copiesDoc(STEPS(step({ state: 'copying' })), { state: 'running', model_id: 'modelX', step: 100, location: 'system', progress: null, eta_s: null }) }) } } : null; };
  byId(c, 'copy-again').fire('click'); await settle();
  R.againConfirm = text(byId(c, 'copy-confirm'));
  R.againLogBefore = log.slice();
  byId(c, 'copy-remove-confirm').fire('click'); await settle(60);
  R.againLog = log.slice();
  R.againAfter = snap(c);
  dyn.actionHook = null;

  // ---- feature off / not a GR00T model / no data
  serve({ enabled: false });
  ({ root, card: c } = await card());
  R.off = snap(c);
  serve(undefined);
  ({ root, card: c } = await card());
  R.noData = snap(c);
  serve(copiesDoc(STEPS(step())));
  ({ root, card: c } = await card('#/robot?model=runA-10k'));
  R.turbovla = { block: !!(c && block(c) && block(c).children.length) };

  // ---- server card: where the model was read from
  serve(copiesDoc(STEPS(valid)), { state: 'loading', backend: 'groot', model: 'modelX', step: 100, elapsed_s: 30, can_unload: true, checkpoint: valid.path, checkpoint_source: '/drive/modelX/checkpoint-100', from_copy: 'System SSD', phase: 'reading the weights' });
  ({ root, card: c } = await card());
  R.loadingFromCopy = text(byId(c, 'model-load-from'));
  serve(copiesDoc(STEPS(step())), { state: 'loading', backend: 'groot', model: 'modelX', step: 100, elapsed_s: 30, can_unload: true, checkpoint: '/drive/modelX/checkpoint-100', from_copy: null });
  ({ root, card: c } = await card());
  R.loadingFromDrive = text(byId(c, 'model-load-from'));
  serve(copiesDoc(STEPS(valid)), { state: 'ready', backend: 'groot', model: 'modelX', step: 100, pid: 5, port: 5555, can_unload: true, checkpoint: valid.path, from_copy: 'System SSD', identity: { checkpoint: valid.path, step: 100 } });
  ({ root, card: c } = await card());
  R.readyFromCopy = text(byId(c, 'model-status'));
  serve(copiesDoc(STEPS(step())), { state: 'ready', backend: 'groot', model: 'modelX', step: 100, pid: 5, port: 5555, can_unload: true, checkpoint: '/drive/modelX/checkpoint-100', from_copy: null, identity: { checkpoint: '/drive/modelX/checkpoint-100', step: 100 } });
  ({ root, card: c } = await card());
  R.readyFromDrive = text(byId(c, 'model-status'));
  dyn.modelServer = Object.assign({}, IDLE_SRV, { state: 'foreign', foreign: [{ backend: 'groot', label: 'GR00T', unit: 'groot-server', pid: 99, port: 5555, stop_command: 'systemctl --user stop groot-server', model: 'modelX', step: 100, answers: true,
    identity: { checkpoint: '/drive/modelX/checkpoint-100', checkpoint_local: valid.path }, checkpoint_local: valid.path }] });
  window.VH.modelServerForget();
  ({ root, card: c } = await card());
  R.foreignFromCopy = text(byId(c, 'model-status'));

  // ---- Add a model page: the link after a successful import (only when the feature is on)
  const imp = (on) => { const d = JSON.parse(JSON.stringify(dyn.importsBase)); d.local_copies = on; d.job = { kind: 'model_import', state: 'done', label: 'Adding model newM', params: { id: 'newM', archive: 'a.tar', total_bytes: 100 }, message: 'the model was added', progress: { done_bytes: 100, total_bytes: 100, percent: 100 }, tail: [], started_epoch: 1 }; return d; };
  dyn.importsBase = dyn.imports || { inboxes: [], inspect: { state: 'idle', result: null }, job: null, without_settings: [], leftovers: [], models_folder: '/x', free_bytes: 1e12, min_free_extra_bytes: 2e9, writable: true };
  dyn.imports = imp(true);
  root = await go('#/models/add');
  R.importLink = (() => { const a = byId(root, 'import-keep-copy-link'); return a ? { href: a.attrs.href, text: text(a) } : null; })();
  dyn.imports = imp(false);
  root = await go('#/models/add');
  R.importLinkOff = !byId(root, 'import-keep-copy-link');
  return R;
};
