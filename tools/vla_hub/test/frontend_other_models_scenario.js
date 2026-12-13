// Scenario for test_frontend_other_models.py (run through frontend_smoke.js with fixture key "scenario"): the Add a model page for an ACT zip, the Models
// page chip for the other kinds, and the model page of an ACT model with the image-fit form.  The API answers come from the fixture JSON.
module.exports = async (H) => { try { return await run(H); } catch (e) { process.stderr.write('SCENARIO ERROR ' + (e && e.stack || e) + '\n'); throw e; } };
async function run(H) {
  const { byId, find, text, go, settle, dyn, posts } = H;
  const evilReport = (root) => find(root, (x) => ['SCRIPT', 'IMG', 'IFRAME'].includes(x.tagName));          // text from a file must never become an element
  const R = {};
  const act = H.fx.scenario_data.inspect;
  const base = { inboxes: [{ index: 0, dir: '/inbox', exists: true, files: [{ name: 'thor_act.zip', size_bytes: 382e6, mtime: 1790000000 }, { name: 'new_model.tar', size_bytes: 13e9, mtime: 1790000000 }] }],
    job: null, without_settings: [], leftovers: [], models_folder: '/x', free_bytes: 500e9, min_free_extra_bytes: 2 * 1024 ** 3, writable: true, local_copies: true,
    inspect: { state: 'done', inbox: 0, name: 'thor_act.zip', message: '', result: act } };
  dyn.actionHook = (b) => (b.action === 'import_model' ? { body: { ok: true, message: 'copying 0.4 GB into the models folder', job: {}, id: b.id } }
    : (b.action === 'set_model_image_fit' ? { body: { ok: true, message: 'image fit of thor_act: crop', value: b.value } } : null));

  // ---- the page with the zip inspected
  dyn.imports = base;
  let root = await go('#/models/add');
  const step1 = byId(root, 'import-step1');
  R.list = find(step1, (x) => x.dataset && x.dataset.look).map((b) => b.dataset.look);
  const s2 = byId(root, 'import-step2');
  R.step2 = text(s2);
  R.other = text(byId(root, 'import-other-facts'));
  R.hasRunsLike = !!byId(root, 'import-runs-like');
  R.hasKeep = !!byId(root, 'import-keep');
  R.extras = find(root, (x) => x.dataset && x.dataset.extra).map((x) => x.dataset.extra);
  R.evil = evilReport(root);
  R.fitOptions = find(byId(root, 'import-fit'), (x) => x.tagName === 'INPUT').map((i) => [i.value !== undefined ? i.value : i.attrs.value, !!i.checked]);
  R.goBefore = byId(root, 'import-go').disabled;
  R.whyBefore = text(byId(root, 'import-go-why'));
  byId(root, 'import-name').value = 'thor_act'; byId(root, 'import-name').fire('input');
  byId(root, 'import-fit-crop').checked = true; byId(root, 'import-fit-crop').fire('change');
  R.goAfter = byId(root, 'import-go').disabled;
  const n = posts.length;
  byId(root, 'import-go').fire('click'); await settle();
  R.post = posts.slice(n).map((q) => q.body);
  // a done job of another kind offers no copy on this computer
  dyn.imports = Object.assign({}, base, { inspect: { state: 'idle', result: null }, job: { kind: 'model_import', state: 'done', label: 'Adding model thor_act', params: { id: 'thor_act', archive: 'thor_act.zip', total_bytes: 4e5, local_copy: null, kind: 'lerobot' },
    message: 'the model was added: this kind of model runs from its own terminal script; the hub cannot run it yet', progress: { done_bytes: 4e5, total_bytes: 4e5, percent: 100 }, tail: [], started_epoch: 5 } });
  root = await go('#/models/add');
  R.done = text(byId(root, 'import-step3')); R.keepCopyLink = !!byId(root, 'import-keep-copy-link');
  // a GR00T zip of the same page keeps the run-settings form
  dyn.imports = Object.assign({}, base, { inspect: { state: 'done', inbox: 0, name: 'new_model.tar', message: '', result: H.fx.scenario_data.groot } });
  root = await go('#/models/add');
  R.groot = { runsLike: !!byId(root, 'import-runs-like'), fit: !!byId(root, 'import-fit'), keep: !!byId(root, 'import-keep') };
  // an unwritable folder
  dyn.imports = Object.assign({}, base, { inspect: { state: 'done', inbox: 0, name: 'thor_act.zip', message: '', result: Object.assign({}, act, { target_writable: false, target_folder: '/media/x/models' }) } });
  root = await go('#/models/add');
  R.unwritable = text(byId(root, 'import-step2'));

  // ---- the Models page: chips, no Run button for the other kinds
  root = await go('#/models');
  const rowsT = find(root, (x) => x.tagName === 'TR' && x.textContent.includes('thor_act'));
  R.listRow = rowsT.length ? text(rowsT[0]) : null;
  R.listRowRunButtons = rowsT.length ? find(rowsT[0], (x) => x.tagName === 'BUTTON' || (x.attrs && x.attrs.id && String(x.attrs.id).startsWith('run-'))).length : null;
  const grootRow = find(root, (x) => x.tagName === 'TR' && x.textContent.includes('grootA'));
  R.grootRowHasRun = grootRow.length ? find(grootRow[0], (x) => x.tagName === 'BUTTON' || x.tagName === 'A').length : null;
  R.chips = find(root, (x) => x.className && String(x.className).includes('chip')).map(text);

  // ---- the model page of the ACT model, and of a GR00T model
  root = await go('#/model/thor_act');
  R.page = text(root);
  R.pageHint = text(byId(root, 'model-run-hint'));
  R.runButton = !!find(root, (x) => x.attrs && x.attrs.id === 'model-run-button').length;
  R.fitText = text(byId(root, 'model-image-fit-text'));
  R.fitNotice = find(byId(root, 'model-image-fit'), (x) => x.className && String(x.className).includes('notice')).map(text);
  R.extraPre = find(root, (x) => x.tagName === 'PRE').map(text);
  R.stepsTable = text(byId(root, 'model-steps'));
  R.datasetLink = find(byId(root, 'model-summary'), (x) => x.tagName === 'A').map((a) => a.attrs.href);
  byId(root, 'm-image-fit').value = 'crop';
  const n2 = posts.length;
  byId(root, 'm-image-fit-save').fire('click'); await settle();
  R.fitPost = posts.slice(n2).map((q) => q.body);
  root = await go('#/model/grootA');
  R.grootFit = text(byId(root, 'model-image-fit'));
  R.grootFitValue = byId(root, 'm-image-fit').value;
  return R;
}
