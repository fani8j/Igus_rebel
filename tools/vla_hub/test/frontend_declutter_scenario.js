// Scenario for test_frontend_declutter.py (run through frontend_smoke.js with fixture key "scenario"): the declutter of the Datasets, Models, Add a model and
// Runs pages (2026-11-19): paging of the Runs list, the "More columns" toggles, the one run history of the model page, hidden empty facts, the order of
// the archives on the Add a model page.
module.exports = async (H) => {
  const { byId, find, text, go, settle, dyn, window } = H;
  const VH = window.VH;
  const R = {};
  const tag = (r, t) => find(r, (x) => x.tagName === t);
  const heads = (root) => find(root, (x) => x.tagName === 'TH' && !x.hidden).map(text);
  const allHeads = (root) => find(root, (x) => x.tagName === 'TH').map(text);
  const bodyRows = (root) => (find(root, (x) => x.tagName === 'TBODY')[0] || { children: [] }).children;
  const pagerCount = (root) => { const c = find(root, (x) => x.dataset && x.dataset.pagerCount !== undefined)[0]; return c ? text(c) : null; };
  const pagerPage = (root) => { const c = find(root, (x) => x.dataset && x.dataset.pagerPage !== undefined)[0]; return c ? text(c) : null; };
  const pagerBtn = (root, which) => find(root, (x) => x.tagName === 'BUTTON' && x.dataset && x.dataset.pager === which)[0] || null;
  const setSel = (root, id, v) => { const el = byId(root, id); el.value = v; el.fire('change'); };
  const setText = (root, id, v) => { const el = byId(root, id); el.value = v; el.fire('input'); };

  // ------------------------------------------------------------------------------------------------ Runs list
  let root = await go('#/runs');
  R.runsDefault = { heads: heads(root), allHeads: allHeads(root), count: pagerCount(root), page: pagerPage(root), rows: bodyRows(root).length, hasMoreBtn: !!byId(root, 'runs-more'), moreHidden: tag(root, 'TH').filter((x) => x.hidden).map(text) };
  const firstTime = text(bodyRows(root)[0].children[0]);
  R.runsTime = { text: firstTime, cls: bodyRows(root)[0].children[0].className, lines: firstTime.split('\n').length };
  R.runsChips = { folder: find(root, (x) => /folder name/.test(text(x)) && x.children.length <= 1 && x.tagName === 'SPAN').length, markers: find(root, (x) => /\bmarker\b/.test(x.className)).map(text),
    chipsWithGuess: find(root, (x) => /\bchip\b/.test(x.className) && /guess/.test(text(x))).length };
  const rowOf = (r, id) => find(r, (x) => x.tagName === 'TR').filter((tr) => find(tr, (a) => a.tagName === 'A' && a.attrs.href === '#/run/' + encodeURIComponent(id) && text(a) === 'Open ›').length)[0];
  R.runsShaRow = text(rowOf(root, '20261110_100000'));
  R.runsNotRecorded = text(rowOf(root, '20261110_100000')).includes('not recorded');
  R.runsShaCells = find(rowOf(root, '20261110_100000'), (x) => x.tagName === 'TD' && !x.hidden).map(text);
  // page 2 and back; the page is cut AFTER the filter
  pagerBtn(root, 'next').fire('click'); await settle();
  R.runsPage2 = { page: pagerPage(root), rows: bodyRows(root).length, count: pagerCount(root), prevEnabled: !pagerBtn(root, 'prev').disabled, nextDisabled: pagerBtn(root, 'next').disabled };
  pagerBtn(root, 'prev').fire('click'); await settle();
  R.runsBack = { page: pagerPage(root), rows: bodyRows(root).length };
  setSel(root, 'f-model', 'runA-10k'); await settle();
  R.runsFilterModel = { count: pagerCount(root), page: pagerPage(root), rows: bodyRows(root).length };
  pagerBtn(root, 'next').fire('click'); await settle();
  R.runsFilterModelP2 = { page: pagerPage(root), rows: bodyRows(root).length };
  setSel(root, 'f-model', ''); await settle();
  R.runsFilterReset = { count: pagerCount(root), page: pagerPage(root), rows: bodyRows(root).length };          // a filter change goes back to page 1
  setText(root, 'f-text', 'syn_0'); await settle();
  R.runsFilterText = { count: pagerCount(root), rows: bodyRows(root).length, noPager: !pagerBtn(root, 'next') };
  setText(root, 'f-text', 'no-run-has-this'); await settle();
  R.runsFilterNone = { count: pagerCount(root), text: text(bodyRows(root)[0]) };
  setText(root, 'f-text', ''); await settle();
  // sorting is applied to all rows before the page is cut
  const th = find(root, (x) => x.tagName === 'TH' && text(x) === 'Time')[0];
  th.fire('click'); await settle();                                   // the list starts newest first: a click sorts oldest first
  R.runsSortOldest = { first: text(bodyRows(root)[0].children[0]), page: pagerPage(root) };
  th.fire('click'); await settle();
  // More columns: on, remembered by a new render, off again
  byId(root, 'runs-more').fire('click'); await settle();
  R.runsMoreOn = { heads: heads(root), pressed: byId(root, 'runs-more').attrs['aria-pressed'] };
  root = await go('#/runs');
  R.runsMoreKept = { heads: heads(root), pressed: byId(root, 'runs-more').attrs['aria-pressed'], rowCells: find(bodyRows(root)[0], (x) => x.tagName === 'TD' && !x.hidden).length };
  byId(root, 'runs-more').fire('click'); await settle();
  R.runsMoreOff = { heads: heads(root), pressed: byId(root, 'runs-more').attrs['aria-pressed'] };

  // ------------------------------------------------------------------------------------------------ Datasets list
  root = await go('#/datasets');
  R.dsDefault = { heads: heads(root), armCells: find(root, (x) => x.tagName === 'TD' && !x.hidden).map(text).filter((t) => /\(of /.test(t)), armHeadTitle: (find(root, (x) => x.tagName === 'TH' && text(x) === 'Arm(s)')[0] || { attrs: {} }).attrs.title };
  byId(root, 'datasets-more').fire('click'); await settle();
  R.dsMoreOn = { heads: heads(root) };
  root = await go('#/datasets');
  R.dsMoreKept = { heads: heads(root) };
  byId(root, 'datasets-more').fire('click'); await settle();
  R.dsMoreOff = { heads: heads(root) };
  root = await go('#/datasets');
  R.dsNoHint = !/Click a row to open the dataset/.test(text(root));

  // ------------------------------------------------------------------------------------------------ Models list
  root = await go('#/models');
  R.modelsList = { heads: heads(root), noLegend: !byId(root, 'ratio-legend') && !byId(root, 'gate-legend'), noLegendText: !/Below 1 means better than doing nothing/.test(text(root)),
    ratioTitle: (find(root, (x) => x.tagName === 'TH' && text(x) === 'Error vs holding still')[0] || { attrs: {} }).attrs.title, gateTitle: (find(root, (x) => x.tagName === 'TH' && text(x) === 'Gate pass')[0] || { attrs: {} }).attrs.title,
    helps: find(root, (x) => x.className === 'help').map((x) => x.attrs.title), markers: find(root, (x) => /\bmarker\b/.test(x.className)).map(text), autoChips: find(root, (x) => /\bchip\b/.test(x.className) && /auto guess/.test(text(x))).length,
    runLinks: find(root, (x) => x.tagName === 'A' && x.dataset && x.dataset.run).map(text), runLinkTitle: (find(root, (x) => x.tagName === 'A' && x.dataset && x.dataset.run)[0] || { attrs: {} }).attrs.title,
    chartSubs: find(root, (x) => x.tagName === 'P' && /Not comparable with the TurboVLA chart/.test(text(x))).length };
  byId(root, 'models-more').fire('click'); await settle();
  R.modelsMoreOn = { heads: heads(root) };
  byId(root, 'models-more').fire('click'); await settle();

  // ------------------------------------------------------------------------------------------------ Model page: one run history, folded details, hidden empty facts
  root = await go('#/model/runA-10k');
  const runRows = (r) => find(r, (x) => x.tagName === 'TR' && x.dataset && x.dataset.run);
  R.model = {
    tables: find(root, (x) => x.tagName === 'TABLE' && x.attrs.id === 'ds-runs-table').length,
    h2: find(root, (x) => x.tagName === 'H2').map(text),
    rows: runRows(root).length, allBtn: text(byId(root, 'ds-runs-all')), allLink: text(byId(root, 'model-all-runs')), allHref: byId(root, 'model-all-runs').attrs.href,
    dashFacts: find(root, (x) => x.tagName === 'DD' && text(x) === '-').length, dts: find(root, (x) => x.tagName === 'DT').map(text),
    folds: find(root, (x) => x.tagName === 'DETAILS').map((d) => ({ summary: text(d.children[0]), open: d.open })),
    summaryText: text(byId(root, 'model-summary')), hint: text(byId(root, 'model-run-hint')), runLink: find(root, (x) => x.tagName === 'A' && x.dataset && x.dataset.run).map(text),
    headTexts: find(root, (x) => x.tagName === 'TH').map(text).filter((t) => ['Queries', 'Date', 'Target'].includes(t)),
    openLinks: find(byId(root, 'ds-runs-table'), (x) => x.tagName === 'A' && /^#\/run\//.test(x.attrs.href || '')).length,
  };
  byId(root, 'ds-runs-all').fire('click'); await settle();
  R.modelAll = { rows: runRows(root).length, ids: runRows(root).map((x) => x.dataset.run), btn: text(byId(root, 'ds-runs-all')) };
  root = await go('#/model/runA-10k');
  R.modelAllKept = { rows: runRows(root).length };
  byId(root, 'ds-runs-all').fire('click'); await settle();
  R.modelFewAgain = { rows: runRows(root).length };
  root = await go('#/model/runB-10k');
  R.modelNoRuns = { line: byId(root, 'ds-no-runs') ? text(byId(root, 'ds-no-runs')) : null, tables: find(root, (x) => x.attrs.id === 'ds-runs-table').length, tiles: !!byId(root, 'ds-stat-tiles') };
  R.modelNoRunsOne = { text: text(byId(root, 'model-summary')) + '|' + text(byId(root, 'ds-model-stats-x') || { textContent: '' }), allLink: !!byId(root, 'model-all-runs'), offlineRow: find(root, (x) => x.tagName === 'DT').map(text).includes('Offline error'),
    sectionLine: find(root, (x) => /No offline evaluation for this model/.test(x.textContent || '') && x.className === 'empty').length, tileIds: find(root, (x) => /\bstat\b/.test(x.className)).map((x) => x.attrs.id) };
  const tile = (r, id) => { const t = byId(r, id) || { textContent: 'MISSING', className: '', attrs: {}, children: [] }; return { text: text(t), cls: t.className, title: t.attrs.title || '', subs: find(t, (x) => /\bsub\b/.test(x.className)).length }; };
  root = await go('#/model/modelX');
  R.tiles = { tracking: tile(root, 'st-tracking'), inference: tile(root, 'st-inference'), offline: tile(root, 'st-offline') };

  // ------------------------------------------------------------------------------------------------ Dataset page: quality and episodes before the model statistics
  root = await go('#/dataset/ds_clean');
  const pos = (pred) => root.children.findIndex(pred);
  const has = (id) => (c) => c.attrs.id === id || !!byId(c, id);
  const within = (n, id) => { for (let p = n && n.parentNode; p; p = p.parentNode) if (p.attrs && p.attrs.id === id) return true; return false; };
  const pg = byId(root, 'ds-body').parentNode;
  const posp = (pred) => pg.children.findIndex(pred);
  R.dsPage = { label: within(byId(root, 'ds-models-label'), 'ds-rail'), cardsInRail: within(byId(root, 'ds-model-cards'), 'ds-rail'), saveInRail: within(byId(root, 'ds-save'), 'ds-rail'),
    qualityAboveBody: posp(has('ds-quality-card')) >= 0 && posp(has('ds-quality-card')) < posp(has('ds-body')), episodesInMain: within(byId(root, 'ds-episodes'), 'ds-episodes-col'),
    metaAfterBody: posp(has('ds-body')) < posp((c) => /Metadata/.test(text(c)) && /Provenance/.test(text(c))), statsClosed: byId(root, 'ds-model-stats').hidden === true,
    compact: find(root, (x) => /\bcompact\b/.test(x.className)).length, runBtn: find(root, (x) => x.tagName === 'A' && x.dataset && x.dataset.run).map(text),
    rows: find(root, (x) => x.tagName === 'TR' && x.dataset && x.dataset.run).length, folds: find(root, (x) => x.tagName === 'DETAILS').map((d) => text(d.children[0])) };
  root = await go('#/dataset/ds_clean?model=runB-10k');
  R.dsNoRuns = { line: byId(root, 'ds-no-runs') ? text(byId(root, 'ds-no-runs')) : null };

  // ------------------------------------------------------------------------------------------------ empty facts
  const f1 = VH.facts([['a', 'x'], ['b', '-'], ['c', ''], ['d', null], ['e', undefined], ['f', 0]]);
  const f2 = VH.facts([['a', 'x'], ['b', '-'], ['c', ''], ['d', null]], { keepEmpty: true });
  R.facts = { default: find(f1, (x) => x.tagName === 'DT').map(text), keep: find(f2, (x) => x.tagName === 'DT').map(text), keepDd: find(f2, (x) => x.tagName === 'DD').map(text) };

  // ------------------------------------------------------------------------------------------------ Add a model: models first, other archives under a fold, filter, incompatible model
  const GB = 1024 ** 3;
  const files = [{ name: 'OrbbecSDK_v2.0.tar.gz', size_bytes: 80e6, mtime: 1790000000 }, { name: 'robot_sim.tar.gz', size_bytes: 4 * GB, mtime: 1790000001 }, { name: 'new_model.tar', size_bytes: 13e9, mtime: 1790000002 },
    { name: 'checkpoint_x.tgz', size_bytes: 12e9, mtime: 1790000003 }, { name: 'notes.zip', size_bytes: 1e6, mtime: 1790000004 }];
  const st = (extra) => Object.assign({ inboxes: [{ index: 0, dir: '/home/u/Downloads', exists: true, files }], inspect: { state: 'idle', inbox: null, name: null, message: '', result: null }, job: null, without_settings: [], leftovers: [],
    models_folder: '/x', free_bytes: 500 * GB, min_free_extra_bytes: 2e9, writable: true, local_copies: false }, extra || {});
  dyn.imports = st();
  root = await go('#/models/add');
  const looks = (r) => find(r, (x) => x.dataset && x.dataset.look).map((b) => b.dataset.look);
  const fold = (r) => byId(r, 'import-other-archives');
  R.add = { looks: looks(root), buttons: find(root, (x) => x.tagName === 'BUTTON' && x.dataset && x.dataset.look).map(text), foldSummary: text(fold(root).children[0]), foldOpen: fold(root).open,
    foldLooks: looks(fold(root)), modelTables: find(byId(root, 'import-step1'), (x) => x.tagName === 'TABLE').length, hasFilter: !!byId(root, 'import-filter'), folderFold: find(root, (x) => x.tagName === 'DETAILS').map((d) => text(d.children[0])) };
  setText(root, 'import-filter', 'orbbec'); await settle();
  R.addFilter = { looks: looks(root), foldLooks: fold(root) ? looks(fold(root)) : null, noModels: byId(root, 'import-nomodels') ? text(byId(root, 'import-nomodels')) : null, value: byId(root, 'import-filter').value };
  setText(root, 'import-filter', ''); await settle();
  R.addFilterCleared = { looks: looks(root) };
  // an incompatible model: one line first, the nearest model and the differences under "Compatibility details"
  const res = { ok: true, problems: [], archive: { name: 'new_model.tar', size_bytes: 13e9, mtime: 1790000000 }, checkpoints: [{ step: 6000, folder: 'checkpoint-6000', size_bytes: 12.6e9 }], total_bytes: 12.6e9,
    arm: 'right', variant: 'eef', video_keys: ['head'], state_keys: ['eef_9d', 'goal_onehot'], action_keys: ['eef_9d'], signature: ['eef', 'right', ['head'], ['eef_9d', 'goal_onehot'], ['eef_9d'], 16], train_dataset_name: 'train_x', training_steps: 6000,
    extra_files: [], script: { included: false }, suggested_id: 'new_model', templates: [], nearest: { model: 'wp_by_rounds_v21_eef', differences: ['takes an extra input: goal_onehot'] }, free_bytes: 500 * GB, needed_bytes: 14.6e9, local_copy: null };
  dyn.imports = st({ inspect: { state: 'done', inbox: 0, name: 'new_model.tar', message: '', result: res } });
  root = await go('#/models/add');
  const step2 = byId(root, 'import-step2');
  const cf = find(step2, (x) => x.tagName === 'DETAILS' && /Compatibility details/.test(text(x.children[0])))[0];
  R.addIncompat = { notices: find(step2, (x) => /\bnotice\b/.test(x.className)).map(text), foldSummary: cf ? text(cf.children[0]) : null, foldOpen: cf ? cf.open : null, foldText: cf ? text(byId(cf, 'import-compat-text')) : null,
    hasGo: !!byId(root, 'import-go') };
  dyn.imports = undefined;
  return R;
};
