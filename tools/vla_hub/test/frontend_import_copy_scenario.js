// Scenario for test_frontend_import_copy.py (run through frontend_smoke.js with fixture key "scenario"): the "Where to keep it" choice of the Add a
// model page and the progress block of the copy that the import started.
module.exports = async (H) => {
  const { byId, find, text, go, settle, dyn, IDLE_SRV, posts } = H;
  const R = {};
  const GB = 1024 ** 3;
  const LOCS = (over) => ([
    Object.assign({ key: 'system', label: 'System SSD', free_bytes: 83 * GB, usable: true, reason: null }, (over || {}).system),
    Object.assign({ key: 'ssd2', label: 'Second internal SSD', free_bytes: null, usable: false, reason: 'not mounted' }, (over || {}).ssd2),
    Object.assign({ key: 'tiny', label: 'Small disk', free_bytes: 4.6 * GB, usable: false, reason: 'needs 12.6 GB and must leave 10 GB free; 4.6 GB free' }, (over || {}).tiny)]);
  const result = (lc) => ({ ok: true, problems: [], archive: { name: 'new_model.tar', size_bytes: 13e9, mtime: 1790000000 }, checkpoints: [{ step: 6000, folder: 'checkpoint-6000', size_bytes: 12.6e9 }], total_bytes: 12.6e9,
    arm: 'right', variant: 'eef', video_keys: ['head'], state_keys: ['single_arm'], action_keys: ['single_arm'], signature: ['eef', 'right', ['head'], ['single_arm'], ['single_arm'], 16], train_dataset_name: 'train_x', training_steps: 6000,
    extra_files: [], script: { included: false }, suggested_id: 'new_model', templates: [{ id: 'tplA', rollout_config: 'rollout_config_a.yaml', instruction: 'open the front flap', instruction_choices: null, arm: 'right', same_delta: true, delta_note: null, imported: false, has_script_profile: true }],
    nearest: null, free_bytes: 500 * GB, needed_bytes: 14.6e9, local_copy: lc });
  const base = { inboxes: [{ index: 0, dir: '/inbox', exists: true, files: [{ name: 'new_model.tar', size_bytes: 13e9, mtime: 1790000000 }] }], job: null, without_settings: [], leftovers: [], models_folder: '/x', free_bytes: 500 * GB, min_free_extra_bytes: 2e9, writable: true, local_copies: true };
  const inside = (lc, extra) => Object.assign({}, base, { inspect: { state: 'done', inbox: 0, name: 'new_model.tar', message: '', result: result(lc) } }, extra || {});
  const lcDoc = (over) => ({ step_bytes: 12.6e9, min_free_after_bytes: 10e9, locations: LOCS(over) });
  const radios = (root) => find(byId(root, 'import-keep'), (x) => x.tagName === 'INPUT');
  const rowsOf = (root) => find(byId(root, 'import-keep'), (x) => x.dataset && x.dataset.keepRow !== undefined).map((x) => ({ key: x.dataset.keepRow, state: x.dataset.state, text: text(x).trim() }));
  const pick = (root, key) => { for (const r of radios(root)) r.checked = (r.dataset.keep === key); const r = radios(root).find((x) => x.dataset.keep === key); r.fire('change'); };
  const importPosts = (n) => posts.slice(n).filter((q) => q.body && q.body.action === 'import_model').map((q) => q.body);
  dyn.actionHook = (b) => (b.action === 'import_model' ? { body: { ok: true, message: 'copying 12.6 GB into the models folder', job: {}, id: b.id } } : null);

  // ---- the choice: default = drive only; a usable place; unusable ones are disabled with the reason
  dyn.imports = inside(lcDoc());
  let root = await go('#/models/add');
  R.rows = rowsOf(root);
  R.radios = radios(root).map((r) => ({ id: r.attrs.id, keep: r.dataset.keep, checked: !!r.checked, disabled: !!r.disabled, name: r.attrs.name }));
  R.hint = text(byId(root, 'import-keep-hint'));
  R.hintHelp = find(byId(root, 'import-keep-hint'), (x) => x.attrs.title).map((x) => x.attrs.title).join(' ');          // the rest of the explanation is the (?) help text (declutter 2026-11-19)
  R.noSsdOnly = !radios(root).some((r) => /only/i.test(r.dataset.keep));
  // default: the field is not sent
  let n = posts.length;
  byId(root, 'import-go').fire('click'); await settle();
  R.postDefault = importPosts(n);
  // choose the SSD: the field is sent with its key
  pick(root, 'system');
  R.afterPick = radios(root).map((r) => [r.dataset.keep, !!r.checked]);
  n = posts.length;
  byId(root, 'import-go').fire('click'); await settle();
  R.postChosen = importPosts(n);
  // back to the drive only: no field again
  pick(root, '');
  n = posts.length;
  byId(root, 'import-go').fire('click'); await settle();
  R.postBack = importPosts(n);
  // an unusable option can not be chosen (disabled), and a stale choice of one falls back to the drive
  R.disabled = radios(root).filter((r) => r.disabled).map((r) => r.dataset.keep);

  // ---- no usable place at all / feature not set up
  dyn.imports = inside(lcDoc({ system: { usable: false, reason: 'the folder cannot be written to', free_bytes: null } }));
  root = await go('#/models/add');
  R.noUsable = rowsOf(root);
  dyn.imports = inside(null, { local_copies: false });
  root = await go('#/models/add');
  R.off = { group: !!byId(root, 'import-keep'), go: !!byId(root, 'import-go') };
  n = posts.length;
  byId(root, 'import-go').fire('click'); await settle();
  R.offPost = importPosts(n);

  // ---- after the import: progress of the copy, Cancel, the link
  const job = (state, message, lc) => ({ kind: 'model_import', state, label: 'Adding model new_model', params: { id: 'new_model', archive: 'new_model.tar', total_bytes: 12.6e9, local_copy: lc === undefined ? 'system' : lc }, message,
    progress: { done_bytes: 12.6e9, total_bytes: 12.6e9, percent: 100 }, tail: [], started_epoch: 5 });
  const copies = (cjob) => ({ enabled: true, min_free_after_bytes: 10e9, locations: [{ key: 'system', label: 'System SSD', available: true, reason: null, free_bytes: 83 * GB }], steps: {}, job: cjob });
  const cj = (o) => Object.assign({ state: 'running', model_id: 'new_model', step: 6000, location: 'system', progress: { phase: 'copy', done_bytes: 4.2 * GB, total_bytes: 12.6 * GB, bytes_per_s: 74e6, percent: 33.3 }, eta_s: 113, params: { total_bytes: 12.6e9 } }, o || {});
  const serve = (c) => { dyn.modelServer = Object.assign({}, IDLE_SRV, { copies: c }); };
  const msg = 'the model was added with run settings copied from tplA. A copy of step 6000 on System SSD was started: see its progress on this page.';
  dyn.imports = Object.assign({}, base, { inspect: { state: 'idle', result: null }, job: job('done', msg) });
  serve(copies(cj()));
  root = await go('#/models/add');
  R.running = { step3: text(byId(root, 'import-step3')), bar: byId(root, 'import-lcopy-bar').attrs['aria-valuenow'], phase: text(byId(root, 'import-lcopy-phase')), link: byId(root, 'import-lcopy-link').attrs.href, cancel: !!byId(root, 'import-lcopy-cancel'), oldLink: !!byId(root, 'import-keep-copy-link') };
  R.fetchedModel = H.fetched.filter((f) => /model_server/.test(f)).slice(-1)[0];
  dyn.actionHook = (b) => (b.action === 'cancel_model_copy' ? { body: { ok: true, message: 'copy cancelled; the half-made files are removed' } } : null);
  n = posts.length;
  byId(root, 'import-lcopy-cancel').fire('click'); await settle();
  R.cancelPost = posts.slice(n).map((q) => q.body);
  dyn.actionHook = null;
  serve(copies(cj({ progress: { phase: 'verify', done_bytes: 6 * GB, total_bytes: 12.6 * GB, percent: 50 } })));
  root = await go('#/models/add');
  R.verify = text(byId(root, 'import-lcopy-phase'));
  serve(copies(cj({ state: 'done', progress: null })));
  root = await go('#/models/add');
  R.copyDone = { text: text(byId(root, 'import-lcopy')), cancel: !!byId(root, 'import-lcopy-cancel') };
  serve(copies(cj({ state: 'failed', error: 'needs 12.6 GB and must leave 10 GB free; 4.6 GB free', progress: null })));
  root = await go('#/models/add');
  R.copyFailed = text(byId(root, 'import-lcopy'));
  serve(copies(cj({ state: 'cancelled', progress: null })));
  root = await go('#/models/add');
  R.copyCancelled = text(byId(root, 'import-lcopy'));
  // the copy was not started: the final message says why; the block still links to the Run page
  dyn.imports = Object.assign({}, base, { inspect: { state: 'idle', result: null }, job: job('done', "the model was added with run settings copied from tplA. The copy on System SSD was not started: a model load of this hub is running: wait until it is loaded (or cancel it), then make the copy. Start it on the model's Run page.") });
  serve(copies(null));
  root = await go('#/models/add');
  R.notStarted = { step3: text(byId(root, 'import-step3')), none: !!byId(root, 'import-lcopy-none'), link: byId(root, 'import-lcopy-link').attrs.href };
  // listed but with a problem (partial success) and a copy that was started
  dyn.imports = Object.assign({}, base, { inspect: { state: 'idle', result: null }, job: job('failed', 'The model is in the models folder and listed, but: no run settings were written: x A copy of step 6000 on System SSD was started: see its progress on this page.') });
  serve(copies(cj()));
  root = await go('#/models/add');
  R.partial = { step3: text(byId(root, 'import-step3')), bar: !!byId(root, 'import-lcopy-bar') };
  // no copy chosen: today's link, no block
  dyn.imports = Object.assign({}, base, { inspect: { state: 'idle', result: null }, job: job('done', 'the model was added', '') });
  root = await go('#/models/add');
  R.noCopy = { block: !!byId(root, 'import-lcopy'), link: byId(root, 'import-keep-copy-link').attrs.href };
  // a cancelled import has no copy block
  dyn.imports = Object.assign({}, base, { inspect: { state: 'idle', result: null }, job: job('cancelled', 'cancelled') });
  root = await go('#/models/add');
  R.cancelledImport = { block: !!byId(root, 'import-lcopy') };
  return R;
};
