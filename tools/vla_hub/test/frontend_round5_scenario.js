// Scenario for test_frontend_round5.py (run through frontend_smoke.js with fixture key "scenario"): UI round 5 small items: the model name column, the Dataset page task
// filter (remembered per dataset in sessionStorage), the model page's dataset chips behind a fold when nothing is linked and nothing was guessed.
module.exports = async (H) => {
  const { byId, find, text, go, settle, dyn, window } = H;
  const VH = window.VH;
  const R = {};
  let root = await go('#/models'); await settle();
  const nameCells = find(root, (x) => x.tagName === 'TD' && /\bnamecol\b/.test(x.className));
  R.models = { nameCells: nameCells.length, titled: nameCells.every((td) => find(td, (x) => !!x.attrs.title).length > 0), ids: nameCells.map((td) => text(td)) };
  const models = JSON.parse(JSON.stringify(await (await fetch('/api/models')).json()));
  R.folds = {};
  for (const m of models) {
    root = await go('#/model/' + encodeURIComponent(m.id)); await settle();
    const fold = byId(root, 'model-fold-datasets');
    R.folds[m.id] = { linked: (m.dataset_ids || []).length, link: m.dataset_link || null, fold: !!fold, isDetails: !!fold && fold.tagName === 'DETAILS', open: fold ? !!fold.open : null,
      heading: find(root, (x) => x.tagName === 'H3' && text(x) === 'Trained on these datasets').length, boxes: find(fold || root, (x) => x.tagName === 'INPUT' && x.attrs.type === 'checkbox').length };
  }
  const datasets = JSON.parse(JSON.stringify(await (await fetch('/api/datasets')).json()));
  R.ds = {};
  for (const d of datasets) {
    root = await go('#/dataset/' + encodeURIComponent(d.id)); await settle();
    const sel = byId(root, 'ds-task-filter');
    const rowsOf = () => find(root, (x) => x.tagName === 'TR' && x.parent !== null && x.attrs && x.className && /clickable/.test(x.className)).length;
    const head = () => text(byId(root, 'ds-episodes'));
    const one = { has: !!sel, head: head(), rows: rowsOf() };
    if (sel) {
      const opts = find(sel, (x) => x.tagName === 'OPTION').map((o) => (o.value !== undefined && o.value !== '' ? o.value : o.attrs.value));
      one.options = opts;
      const pick = opts[1];
      sel.value = pick; sel.fire('change'); await settle();
      one.filtered = { head: head(), rows: rowsOf(), stored: sessionStorage.getItem('vla_hub_ds_task:' + d.id) };
      root = await go('#/models'); await settle();
      root = await go('#/dataset/' + encodeURIComponent(d.id)); await settle();
      const s2 = byId(root, 'ds-task-filter');
      one.remembered = { value: s2.value, head: head(), rows: rowsOf() };
      s2.value = 'all'; s2.fire('change'); await settle();
      one.back = { head: head(), rows: rowsOf() };
    }
    R.ds[d.id] = one;
  }
  return R;
};
