// Scenario for test_frontend_import_parallel.py: several imports at once on the Add a model page, and the step of a folder named "checkpoint".
module.exports = async (H) => {
  const { byId, find, text, go, settle, dyn, posts } = H;
  const R = {};
  const GB = 1024 ** 3;
  const job = (id, state, pct, extra) => Object.assign({ kind: 'model_import:' + id, state, label: 'Adding model ' + id, params: { id, archive: id + '.tar', total_bytes: 10e9, local_copy: null }, message: state === 'done' ? 'the model was added' : '',
    progress: { done_bytes: pct * 1e8, total_bytes: 10e9, percent: pct }, tail: [], started_epoch: 10 + (extra || 0) });
  const result = (steps) => ({ ok: true, problems: [], archive: { name: 'c.tar', size_bytes: 13e9, mtime: 1790000000 }, checkpoints: steps, total_bytes: 12.6e9,
    arm: 'right', variant: 'eef', video_keys: ['head'], state_keys: ['single_arm'], action_keys: ['single_arm'], signature: ['eef', 'right', ['head'], ['single_arm'], ['single_arm'], 16], train_dataset_name: 'train_x', training_steps: 20000,
    extra_files: [], script: { included: false }, suggested_id: 'c_model', templates: [], nearest: null, free_bytes: 500 * GB, needed_bytes: 14.6e9, local_copy: null });
  const base = { inboxes: [{ index: 0, dir: '/inbox', exists: true, files: [{ name: 'c.tar', size_bytes: 13e9, mtime: 1790000000 }] }], without_settings: [], leftovers: [], models_folder: '/x', free_bytes: 500 * GB, min_free_extra_bytes: 2e9, writable: true, local_copies: false, max_parallel: 2 };
  const imp = (jobs, inspect) => Object.assign({}, base, { jobs, job: jobs[0] || null, inspect: inspect || { state: 'idle', result: null } });
  const doneInspect = (steps) => ({ state: 'done', inbox: 0, name: 'c.tar', message: '', result: result(steps) });
  const ck = [{ step: 20000, folder: 'checkpoint', size_bytes: 12.6e9, step_source: 'conf.yaml max_steps', extracted_as: 'checkpoint-20000' }];

  // two running: two bars, two cancel buttons, the form to start another one stays usable (limit 2 reached -> says why, only at the limit)
  dyn.imports = imp([job('model_a', 'running', 30), job('model_b', 'running', 60, 1)]);
  let root = await go('#/models/add');
  R.bars = find(root, (x) => x.dataset && x.dataset.importId !== undefined).map((c) => ({ id: c.dataset.importId, cardId: c.attrs.id, state: c.dataset.state }));
  R.barIds = find(root, (x) => x.attrs && /^import-bar/.test(x.attrs.id || '')).map((x) => [x.attrs.id, x.attrs['aria-valuenow']]);
  R.cancels = find(root, (x) => x.dataset && x.dataset.cancelImport !== undefined).map((x) => x.dataset.cancelImport);
  R.texts = find(root, (x) => /^import-progress-text/.test(x.attrs && x.attrs.id || '')).map((x) => text(x));
  const n = posts.length;
  find(root, (x) => x.dataset && x.dataset.cancelImport === 'model_b')[0].fire('click'); await settle();
  R.cancelPost = posts.slice(n).map((q) => q.body);

  // one running + the form open on an inspected archive: Add is possible under the limit
  dyn.imports = imp([job('model_a', 'running', 30)], doneInspect(ck));
  root = await go('#/models/add');
  R.formUsable = { goDisabledBeforeFit: byId(root, 'import-go').disabled === true };
  byId(root, 'import-fit-crop').checked = true; byId(root, 'import-fit-crop').fire('change');
  R.formUsable.goEnabled = byId(root, 'import-go').disabled !== true;
  R.formUsable.why = text(byId(root, 'import-go-why'));
  R.step = text(byId(root, 'import-step2'));
  // at the limit
  dyn.imports = imp([job('model_a', 'running', 30), job('model_b', 'running', 60, 1)], doneInspect(ck));
  root = await go('#/models/add');
  byId(root, 'import-fit-crop').checked = true; byId(root, 'import-fit-crop').fire('change');
  R.atLimit = { disabled: byId(root, 'import-go').disabled === true, why: text(byId(root, 'import-go-why')) };
  // the same archive is running already
  dyn.imports = imp([Object.assign(job('model_a', 'running', 30), { params: { id: 'model_a', archive: 'c.tar', total_bytes: 10e9, local_copy: null } })], doneInspect(ck));
  root = await go('#/models/add');
  byId(root, 'import-fit-crop').checked = true; byId(root, 'import-fit-crop').fire('change');
  R.sameArchive = { disabled: byId(root, 'import-go').disabled === true, why: text(byId(root, 'import-go-why')) };

  // finished results per import
  dyn.imports = imp([job('model_a', 'running', 30), job('model_x', 'done', 100, -2), Object.assign(job('model_y', 'failed', 40, -1), { message: 'ran out of room' })]);
  root = await go('#/models/add');
  R.mixed = find(root, (x) => x.dataset && x.dataset.importId !== undefined).map((c) => ({ id: c.dataset.importId, state: c.dataset.state, text: text(c) }));
  return R;
};
