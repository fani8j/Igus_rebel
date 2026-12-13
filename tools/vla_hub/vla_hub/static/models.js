/* VLA hub: model list, comparison chart, model page. */
(function () {
  'use strict';
  const VH = window.VH;
  const h = VH.h;
  const BACKEND = { turbovla: 'TurboVLA', groot: 'GR00T', lerobot: 'LeRobot', dit: 'DiT' };
  const NOT_RUNNABLE = 'This kind of model runs from its own terminal script; the hub cannot run it yet.';
  const FIT_LABEL = { crop: 'Cut the sides off (centre crop)', stretch: 'Squeezed to fit (stretch)', unknown: 'Not known' };

  const LEGEND = 'Error relative to holding still = the model\'s prediction error divided by the error of an arm that simply stays where it is. '
    + 'Below 1 means better than doing nothing (green); above 1 means worse than doing nothing (amber up to 1.5, red above). 1.00 is the white line in the charts.';

  // share of frames whose predicted action would pass the rollout client's safety gates
  function gateLegend(rows) {
    let lim = null;
    for (const m of rows) { const l = m.offline && m.offline.best && m.offline.best.limits_rad; if (l && (l.first_step != null || l.target_step != null)) { lim = l; break; } }
    return 'Gate pass = share of evaluated frames in which the model\'s predicted action would pass the rollout client\'s safety gates (the first predicted step must stay close to the current pose and the target step must not jump). '
      + (lim ? 'Limits used in these evaluations: first step <= ' + lim.first_step + ' rad, target step <= ' + lim.target_step + ' rad (TurboVLA "both" = both gates pass; GR00T reports give the first-step gate only). '
             : 'The limits are given in each evaluation report when known. ');
  }
  function latestStep(m) { const st = m.steps || []; return st.length ? st[st.length - 1].step : null; }

  function backendChip(b) { return VH.chip(BACKEND[b] || b, b === 'groot' ? 'info' : 'ok'); }
  // the kind of a model as a chip: "ACT" for a LeRobot act policy, "DiT", "GR00T", "TurboVLA"
  function kindChip(m) {
    if (m.backend === 'lerobot') return VH.chip(String(m.policy_type || 'lerobot').toUpperCase(), 'ok', 'LeRobot policy: ' + (m.policy_type || 'type not stated'));
    return backendChip(m.backend);
  }
  const isOther = (m) => m.runnable === false;
  const fitText = (m) => FIT_LABEL[m.image_fit] || FIT_LABEL.unknown;

  // the headline offline number of a model and the metric it comes from
  function headline(m) {
    const best = m.offline && m.offline.best;
    if (!best || !VH.isNum(best.model_over_hold)) return null;
    let metric;
    if (m.backend === 'turbovla') metric = best.source === 'analysis' ? 'held-out analysis' : 'held-out summary';
    else metric = 'GR00T offline check' + (best.dataset ? ' on ' + String(best.dataset).split('/').pop() : '');
    const gate = VH.isNum(best.both_pass) ? best.both_pass : (VH.isNum(best.pass_first_step) ? best.pass_first_step : null);
    const gateName = VH.isNum(best.both_pass) ? 'first-step and target-step gates both pass' : 'first-step gate passes';
    return { value: best.model_over_hold, step: best.step, metric, short: m.backend === 'turbovla' ? metric : 'offline check', gate, gateName, eval: best.eval };
  }
  function bestStep(m) {
    const best = m.offline && m.offline.best;
    if (best && best.step != null) return best.step;
    const steps = m.steps || [];
    return steps.length ? steps[steps.length - 1].step : null;
  }
  // how sure the dataset link is: a small muted marker.  The list shows it only when the link is a guess (always = true: the model page shows it for every link)
  const marker = (text, title) => h('span', { class: 'marker', tabindex: '0', title, 'aria-label': text + ': ' + title }, text);
  function datasetMarker(m, always) {
    if (m.dataset_link === 'auto') return marker('auto guess', 'Guessed: ' + (m.dataset_link_basis || 'basis not recorded'));
    if (m.dataset_link === 'sidecar' && m.dataset_link_basis === 'seed') return marker('seed notes', 'From the operator seed notes (config/catalog.seed.yaml), not checked against the training files');
    if (m.dataset_link === 'sidecar' && always) return marker('set by you', 'Saved in the hub store');
    return null;
  }
  function datasetCell(m, always) {
    const ids = m.dataset_ids || [];
    if (!ids.length && m.train_dataset_id) return h('span', null, VH.datasetLink(m.train_dataset_id));
    if (!ids.length) return h('span', { class: 'muted' }, m.train_dataset_name ? 'not linked (trained on ' + m.train_dataset_name + ')' : 'not linked');
    return h('span', null, ids.map((id, i) => h('span', null, i ? ', ' : '', VH.datasetLink(id))), ' ', datasetMarker(m, always));
  }
  Object.assign(VH, { modelHeadline: headline, backendChip, kindChip, datasetMarker });          // used by the dataset page (model cards) and the Robot page
  function runsText(rr) {
    if (!rr || !rr.count) return '0';
    const o = rr.outcomes || {};
    return rr.count + ' (' + (o.success || 0) + ' ok, ' + (o.partial || 0) + ' partial, ' + (o.fail || 0) + ' fail, ' + (o.unknown || 0) + ' unlabelled)';
  }
  function profilesText(m) { return (m.inference_profiles || []).map((p) => p.name).filter((v, i, a) => a.indexOf(v) === i).join(', '); }

  // ---------------------------------------------------------------------------------------------- list
  VH.pages.models = {
    async render(ctx) {
      const view = ctx.view;
      if (ctx.parts && ctx.parts[0] === 'add' && VH.pages.modelAdd) return VH.pages.modelAdd.render(ctx);          // #/models/add: the Add a model page
      view.appendChild(VH.loadingBox('Loading models...'));
      const r = await VH.loadModels();
      VH.clear(view);
      const headActions = h('div', { class: 'actions', id: 'models-actions' });
      view.appendChild(h('div', { class: 'pagehead' }, h('div', null, h('h1', null, 'Models')), headActions));
      if (VH.modelImportAvailable) {                                  // the button only exists when this server has the Add a model API (a 404 = an older server)
        VH.modelImportAvailable().then((ok) => { if (ok && !ctx.gone) headActions.appendChild(h('a', { class: 'btnlink primary', id: 'add-model-btn', href: '#/models/add' }, 'Add a model')); });
      }
      if (!r.ok) { view.appendChild(VH.errorBox(r, 'Models')); return; }
      const rows = r.data;
      if (!rows.length) { view.appendChild(VH.empty('No models found. Is the drive mounted?')); return; }
      // the two legends are the tooltips of the column headers and of the (?) next to the comparison heading
      const gateText = gateLegend(rows);
      const mc = VH.moreColumns('models-more-columns', null, 'models-more');
      const filters = VH.filterBar([{ id: 'q', label: 'Filter', placeholder: 'model name...' }], () => apply());
      const table = VH.dataTable({
        rows, showMore: mc.on, sort: { key: 'name', dir: 1 }, emptyText: 'No model matches the filter.', onRow: (m) => { location.hash = '#/model/' + VH.enc(m.id); },
        columns: [
          { key: 'name', label: 'Name', cls: 'namecol', value: (m) => m.id, cell: (m) => h('span', { title: m.id }, VH.modelLink(m.id)) },
          { key: 'run', label: 'Run', keep: true, sortable: false, cell: (m) => (isOther(m) ? h('span', { class: 'muted', title: NOT_RUNNABLE }, VH.DASH) : h('span', { class: 'runcell' }, VH.modelRunButton(m.id), VH.modelLoadedTag(m.id, true))) },
          { key: 'backend', label: 'Backend', cls: 'nowrap', value: (m) => m.backend, cell: (m) => h('span', null, kindChip(m), m.variant ? ' ' : null, VH.variantChip(m.variant)) },
          { key: 'arm', label: 'Arm', value: (m) => m.arm, cell: (m) => VH.shortArm(m.arm) },
          { key: 'ratio', label: 'Error vs holding still', num: true, keep: true, title: LEGEND, value: (m) => { const x = headline(m); return x ? x.value : null; },
            cell: (m) => { const x = headline(m); return x ? h('span', { class: 'ratiocell' }, VH.ratioNode(x.value), ' ', h('span', { class: 'muted small-text metric', title: x.metric }, x.short)) : h('span', { class: 'muted' }, 'no offline evaluation'); } },
          { key: 'gate', label: 'Gate pass', num: true, title: gateText, value: (m) => { const x = headline(m); return x ? x.gate : null; },
            cell: (m) => { const x = headline(m); return x && x.gate != null ? h('span', { title: x.gateName }, VH.pct(x.gate)) : VH.DASH; } },
          { key: 'runs', label: 'Real runs', num: true, title: 'Number of recorded runs of this model', value: (m) => (m.real_runs ? m.real_runs.count : 0), cell: (m) => h('span', { title: runsText(m.real_runs) }, String((m.real_runs && m.real_runs.count) || 0)) },
          { key: 'date', label: 'Last change', keep: true, headCls: 'wraphead', value: (m) => m.mtime || null, cell: (m) => (m.mtime_iso ? h('span', { title: VH.when(m.mtime_iso) }, VH.when(m.mtime_iso).slice(5, 10)) : VH.DASH), firstDir: -1, title: 'Date of the newest checkpoint file. Click to sort: newest first, click again for oldest first.' },
          { key: 'fit', label: 'Image fit', more: true, value: (m) => m.image_fit, cell: (m) => h('span', { class: m.image_fit === 'unknown' ? 'muted' : null }, fitText(m)), title: 'How the training images were made 640x480' },
          { key: 'datasets', label: 'Trained on', more: true, cls: 'ellip', value: (m) => (m.dataset_ids || []).join(', '), cell: (m) => h('span', { title: (m.dataset_ids || []).join(', ') || 'not linked' }, datasetCell(m, false)) },
          { key: 'step', label: 'Best step', more: true, num: true, value: bestStep, cell: (m) => VH.any(bestStep(m)), title: 'Checkpoint step with the lowest error relative to holding still (latest checkpoint when there is no evaluation)' },
          { key: 'outcomes', label: 'Run outcomes', more: true, value: (m) => (m.real_runs ? m.real_runs.count : 0), cell: (m) => h('span', { title: runsText(m.real_runs) }, runsText(m.real_runs)), cls: 'ellip' },
          { key: 'profiles', label: 'Inference profiles / configs', more: true, cls: 'ellip', value: profilesText, cell: (m) => h('span', { title: profilesText(m) }, profilesText(m)) },
        ],
      });
      mc.bind(table);
      function apply() {
        const q = (filters.values().q || '').trim().toLowerCase();
        table.setRows(q ? rows.filter((m) => String(m.id).toLowerCase().includes(q)) : rows);
      }
      filters.el.className += ' toolbar';                              // the listing look shared with Datasets: one toolbar row, More columns at its right end
      mc.btn.className += ' ds-more';
      filters.el.appendChild(mc.btn);
      view.appendChild(filters.el);
      view.appendChild(h('div', { class: 'catalog-table' }, table.el));

      // comparison charts: one per metric so that different metrics are never mixed in one chart
      view.appendChild(h('h2', null, 'Comparison: error relative to holding still', VH.help(LEGEND)));
      const groups = [
        { backend: 'turbovla', title: 'TurboVLA: held-out episodes of the training set', sub: 'Model error / hold-still error, best checkpoint.', cls: '' },
        { backend: 'groot', title: 'GR00T: offline check reports', sub: 'ratio_vs_hold on the dataset each report names. Not comparable with the TurboVLA chart.', cls: 'groot' },
      ];
      let any = false;
      for (const g of groups) {
        const items = rows.filter((m) => m.backend === g.backend && headline(m)).map((m) => ({ label: VH.modelLink(m.id), value: headline(m).value, cls: null, m }))
          .sort((a, b) => a.value - b.value);
        if (!items.length) continue;
        any = true;
        for (const it of items) it.cls = VH.ratioClass(it.value) + (g.cls ? ' ' + g.cls : '');
        view.appendChild(h('div', { class: 'card' }, h('h3', null, g.title), h('p', { class: 'muted small-text' }, g.sub), VH.barChart(items)));
      }
      if (!any) view.appendChild(VH.empty('No model has an offline evaluation number yet.'));
    },
  };

  // ---------------------------------------------------------------------------------------------- model page
  function offlineColumns(latest) {
    return [
      { key: 'eval', label: 'Evaluation', value: (r) => r.eval },
      { key: 'step', label: 'Step', num: true, value: (r) => (r.step != null ? r.step : latest),
        cell: (r) => (r.step != null ? String(r.step) : (latest != null ? h('span', { title: 'The report does not name its checkpoint; this is the latest checkpoint of the model' }, latest + ' (latest)') : VH.DASH)) },
      { key: 'variant', label: 'Variant', value: (r) => r.variant },
      { key: 'frames', label: 'Frames', num: true, value: (r) => r.frames },
      { key: 'model_mae_rad', label: 'Model MAE (rad)', num: true, value: (r) => r.model_mae_rad, cell: (r) => VH.num(r.model_mae_rad, 4) },
      { key: 'hold_mae_rad', label: 'Hold-still MAE (rad)', num: true, value: (r) => r.hold_mae_rad, cell: (r) => VH.num(r.hold_mae_rad, 4) },
      { key: 'model_over_hold', label: 'Model / hold-still', num: true, value: (r) => r.model_over_hold, cell: (r) => VH.ratioNode(r.model_over_hold) },
      { key: 'cosine_median', label: 'Cosine (median)', num: true, value: (r) => r.cosine_median, cell: (r) => VH.num(r.cosine_median, 2) },
      { key: 'first', label: 'First step', num: true, value: (r) => (r.first_step_deg_median != null ? r.first_step_deg_median : r.first_step_median),
        cell: (r) => (r.first_step_deg_median != null ? VH.num(r.first_step_deg_median, 2, ' deg') : VH.num(r.first_step_median, 4)) },
      { key: 'first_pass', label: 'First-step pass', num: true, value: (r) => (r.first_step_pass != null ? r.first_step_pass : r.pass_first_step), cell: (r) => VH.pct(r.first_step_pass != null ? r.first_step_pass : r.pass_first_step) },
      { key: 'target_pass', label: 'Target-step pass', num: true, value: (r) => r.target_step_pass, cell: (r) => VH.pct(r.target_step_pass) },
      { key: 'both_pass', label: 'Both pass', num: true, value: (r) => r.both_pass, cell: (r) => VH.pct(r.both_pass) },
    ];
  }

  // the page of a model that is not GR00T / TurboVLA: what it is (read from its files), its step folders, the archive's small text files
  function renderOther(ctx, view, m, fitCard) {
    const i = m.info || {};
    const steps = m.steps || [];
    const cams = (i.cameras || []).map((c) => c.name + (c.shape ? ' (' + c.shape.join('x') + ')' : '')).join(', ');
    const dsId = m.train_dataset_id;
    const dsName = m.train_dataset_name || i.dataset_repo_id;
    view.appendChild(h('div', { class: 'card', id: 'model-summary' }, h('h3', null, 'Summary'), VH.facts([
      ['Kind', (m.backend === 'dit' ? 'DiT' : 'LeRobot') + (m.backend === 'lerobot' && m.policy_type ? ', ' + String(m.policy_type).toUpperCase() : '')],
      ['Cameras', cams],
      ['Takes in', VH.isNum(i.state_size) ? i.state_size + ' numbers' : null],
      ['Gives out', VH.isNum(i.action_size) ? i.action_size + ' numbers' : null],
      ['Steps at a time', VH.isNum(i.chunk_size) ? String(i.chunk_size) + (VH.isNum(i.n_action_steps) && i.n_action_steps !== i.chunk_size ? ', runs ' + i.n_action_steps + ' of them' : '') : null],
      ['Frames per second', VH.isNum(i.fps) ? String(i.fps) : null],
      ['Robot', i.robot_type],
      ['Training steps', VH.isNum(i.train_steps) ? String(i.train_steps) + (VH.isNum(i.batch_size) ? ', batch ' + i.batch_size : '') : null],
      ['Training dataset', dsId ? VH.datasetLink(dsId) : dsName],
      ['Image changes while training', i.image_transforms === true ? 'on' : (i.image_transforms === false ? 'off' : null)],
      ['Size', VH.bytes(m.size_bytes)],
      ['Added', m.imported && m.imported.imported_at ? VH.when(m.imported.imported_at) : null],
    ])));
    view.appendChild(fitCard);
    view.appendChild(h('h2', null, 'Step folders (' + steps.length + ')'));
    view.appendChild(steps.length ? h('div', { class: 'card', id: 'model-steps' }, VH.dataTable({
      rows: steps, sort: { key: 'name', dir: 1 },
      columns: [{ key: 'name', label: 'Folder', value: (s) => s.name }, { key: 'train_steps', label: 'Trained for', num: true, value: (s) => s.train_steps, cell: (s) => (VH.isNum(s.train_steps) ? s.train_steps + ' steps' : VH.DASH) },
        { key: 'size', label: 'Size', num: true, value: (s) => s.size_bytes, cell: (s) => VH.bytes(s.size_bytes) },
        { key: 'files', label: 'Files', num: true, value: (s) => s.n_files },
        { key: 'mtime', label: 'Written', value: (s) => s.mtime, cell: (s) => (s.mtime ? VH.when(new Date(s.mtime * 1000).toISOString()) : VH.DASH) }],
    }).el) : VH.empty('No step folder found.'));
    if (i.args && Object.keys(i.args).length) view.appendChild(VH.fold('model-dit-args', 'Settings it was trained with', h('div', { class: 'card' }, VH.facts(Object.keys(i.args).map((k) => [k, String(i.args[k])]))), { id: 'model-fold-args' }));
    const extra = m.extra_files || [];
    if (extra.length) {
      view.appendChild(h('h2', null, 'Files that came with it'));
      for (const e of extra) {
        view.appendChild(VH.fold('model-extra-' + e.name, e.name, e.text != null ? h('pre', { class: 'text', dataset: { extra: e.name } }, e.text) : h('p', { class: 'muted small-text' }, 'Not a text file or too large to show (' + VH.bytes(e.size_bytes) + ').'), { id: 'model-extra-' + e.name.replace(/[^A-Za-z0-9_-]/g, '_') }));
      }
    }
  }

  VH.pages.model = {
    async render(ctx) {
      const view = ctx.view, id = ctx.parts[0];
      view.appendChild(VH.loadingBox('Loading model...'));
      const [r, runsR, dsR] = await Promise.all([VH.get('/api/model', { id }), VH.loadRuns(), VH.loadDatasets()]);
      VH.clear(view);
      view.appendChild(h('p', null, VH.link('← Models', '#/models')));
      if (!r.ok) { view.appendChild(VH.errorBox(r, 'Model')); return; }
      const m = r.data;
      for (const w of m.warnings || []) view.appendChild(VH.notice(w));
      const other = isOther(m);                                  // ACT / LeRobot, DiT: listed and described, never run by the hub
      view.appendChild(h('div', { class: 'pagehead' }, h('div', null, h('h1', null, m.id, ' ', kindChip(m), ' ', VH.variantChip(m.variant), ' ', other ? null : VH.modelLoadedTag(m.id)),
        h('p', { class: 'facts-line', id: 'model-run-hint' }, other ? NOT_RUNNABLE : VH.RUN_CONTENTS + '.')),
        h('div', { class: 'actions' }, other ? null : VH.modelRunButton(m.id, true))));

      const hd = headline(m);
      const prog = m.progress || {};
      const rolloutCfgs = (m.inference_profiles || []).filter((p) => p.kind === 'rollout_config');
      const ckpt = hd && hd.step != null ? 'step ' + hd.step + ' (best)' : (latestStep(m) != null ? 'step ' + latestStep(m) + ' (latest)' : null);
      let linkFold = null;
      // editable: notes, arm, dataset links (sidecar).  The dataset checkboxes are in a fold directly under the summary ("Trained on: not linked ·
      // Link datasets" when nothing is linked, "Edit dataset links" otherwise); ?link=1 opens it.  One save for everything.
      const notes = h('textarea', { id: 'm-notes', maxlength: '4000', 'aria-label': 'notes' });
      notes.value = m.notes || '';
      const armSel = h('select', { id: 'm-arm' }, ['', 'left', 'right', 'both'].map((a) => h('option', { value: a }, a || '(derived)')));
      armSel.value = m.arm_source === 'sidecar' ? (m.arm || '') : '';
      const dsList = dsR.ok ? dsR.data : [];
      const checks = {};
      const dsBox = h('div', { class: 'row', style: null });
      for (const d of dsList) {
        const cb = h('input', { type: 'checkbox', checked: (m.dataset_ids || []).includes(d.id) });
        checks[d.id] = cb;
        dsBox.appendChild(h('label', { class: 'chip unk' }, cb, ' ' + d.id));
      }
      const unknownLinked = (m.dataset_ids || []).filter((x) => !dsList.some((d) => d.id === x));
      const st = h('span', { class: 'muted' });
      const save = h('button', { type: 'button', class: 'primary', id: 'm-save' }, 'Save');
      const doSave = async () => {
        const fields = { notes: notes.value };
        const chosen = Object.keys(checks).filter((k) => checks[k].checked).concat(unknownLinked);
        const before = (m.dataset_ids || []).slice().sort().join('\n');
        if (chosen.slice().sort().join('\n') !== before) fields.dataset_ids = chosen;       // an untouched guess stays a guess
        if (armSel.value !== (m.arm_source === 'sidecar' ? (m.arm || '') : '')) fields.arm = armSel.value;
        const a = await VH.saveSidecar('models', m.id, fields, st);
        if (a.ok) ctx.rerender();
      };
      save.addEventListener('click', doSave);
      const doReset = async () => { const a = await VH.saveSidecar('models', m.id, { dataset_ids: null }, st); if (a.ok) ctx.rerender(); };
      if (dsList.length) {
        const isLinked = !!(m.dataset_ids || []).length;
        const linkSave = h('button', { type: 'button', class: 'primary', id: 'm-link-save' }, 'Save');
        linkSave.addEventListener('click', doSave);
        const reset = h('button', { type: 'button', id: 'm-reset', title: 'Remove your dataset links and let the hub guess again' }, 'Reset dataset links to automatic');
        reset.addEventListener('click', doReset);
        const key = 'model:datasets:' + m.id;
        const wantOpen = !!(ctx.query && ctx.query.link === '1');
        if (wantOpen) VH.setFoldOpen(key, true);
        const sumText = isLinked ? 'Edit dataset links' : [h('span', { class: 'muted' }, 'Trained on: not linked'), ' \u00b7 Link datasets'];
        linkFold = VH.fold(key, sumText, h('div', { class: 'card' }, dsBox,
          unknownLinked.length ? h('p', { class: 'muted small-text' }, 'Also linked, not found on disk: ' + unknownLinked.join(', ')) : null,
          h('div', { class: 'row' }, linkSave, reset)), { id: 'model-fold-datasets', summaryId: 'model-link-summary', class: isLinked ? '' : 'linkrow' });
        if (wantOpen && linkFold.scrollIntoView) linkFold.scrollIntoView({ block: 'start' });
      }

      // how the training images were made 640x480 (every model): shown, and changed with a small form
      const fitSel = h('select', { id: 'm-image-fit', 'aria-label': 'Image fit' }, VH.imageFitOptions ? VH.imageFitOptions.map(([v, l]) => h('option', { value: v }, l)) : Object.keys(FIT_LABEL).map((v) => h('option', { value: v }, FIT_LABEL[v])));
      fitSel.value = m.image_fit || 'unknown';
      const fitSt = h('span', { class: 'muted', id: 'm-image-fit-status' });
      const fitSave = h('button', { type: 'button', class: 'small', id: 'm-image-fit-save' }, 'Save');
      fitSave.addEventListener('click', async () => {
        fitSt.className = 'muted'; fitSt.textContent = 'Saving...';
        const a = await VH.action('set_model_image_fit', { model_id: m.id, value: fitSel.value });
        if (a.ok) { VH.invalidate(); ctx.rerender(); } else { fitSt.className = 'outcome-fail'; fitSt.textContent = 'Not saved: ' + a.message; }
      });
      const fitCard = h('div', { class: 'card', id: 'model-image-fit' }, h('h3', null, 'Training images', VH.help('The live camera has to be fitted the same way as the training data: cut the sides off (centre crop) or squeezed to fit (stretch). The hub only shows this; no model run reads it yet.')),
        h('p', { id: 'model-image-fit-text' }, 'Made 640x480 by: ' + fitText(m) + (m.image_fit_source === 'import' ? ' (said when the model was added)' : (m.image_fit_source === 'page' ? ' (set here)' : ''))),
        m.image_fit === 'unknown' || !m.image_fit ? VH.notice('Check which fit the training data used before running on the robot', 'warn') : null,
        h('div', { class: 'row' }, h('label', null, 'Change it ', fitSel), fitSave, fitSt));

      if (other) {
        renderOther(ctx, view, m, fitCard);
        view.appendChild(h('h2', null, 'Notes and links (saved in the hub store)'));
        view.appendChild(h('div', { class: 'card' }, notes, h('div', { class: 'row' }, h('label', null, 'Arm ', armSel)), h('div', { class: 'row' }, save, st)));
        return;
      }

      // 1. what the model is: kind, arm, dataset (with how sure the link is), checkpoint, the offline headline
      view.appendChild(h('div', { class: 'card', id: 'model-summary' }, h('h3', null, 'Summary'), VH.facts([
        ['Kind', VH.variantText(m.variant)],
        ['Arm', VH.shortArm(m.arm) + (m.arm_source === 'sidecar' ? ' (set by you)' : (m.arm_source === 'derived' ? ' (derived from the files)' : ''))],
        ['Training dataset', (m.dataset_ids || []).length || m.train_dataset_name ? h('span', null, datasetCell(m, true), (m.dataset_ids || []).length && linkFold ? [' ', h('button', { type: 'button', class: 'small', id: 'model-edit-links', onclick: () => { linkFold.open = true; VH.setFoldOpen('model:datasets:' + m.id, true); if (linkFold.scrollIntoView) linkFold.scrollIntoView({ block: 'nearest' }); } }, 'Edit')] : null) : null],
        ['Checkpoint', ckpt],
        ['Offline error', hd ? h('span', null, VH.ratioNode(hd.value), ' x holding still (' + hd.metric + (hd.eval ? ', ' + hd.eval : '') + ')', VH.help(LEGEND), h('span', { class: 'muted small-text caveat' }, ' Not comparable between GR00T and TurboVLA.'))
          : null],                                                  // "no offline evaluation" is said once, by the Offline evaluation section
      ])));

      if (linkFold) view.appendChild(linkFold);
      view.appendChild(fitCard);

      // 2. the ONE run history: tiles and the runs table (the inline history; the older second table of the same runs is gone)
      const statsBox = h('div', { id: 'model-stats-box' });
      view.appendChild(statsBox);
      VH.modelStats(ctx, statsBox, m, runsR.ok ? runsR.data : [], m.id + ': statistics and runs', { noOfflineTile: !(((m.offline && m.offline.rows) || []).length) });
      const linked = runsR.ok ? runsR.data.filter((x) => x.model_id === m.id) : [];
      if (linked.length) view.appendChild(h('p', null, VH.link('All runs of this model (' + linked.length + ') ›', '#/runs?model=' + VH.enc(m.id), { id: 'model-all-runs' })));

      // 3. offline evaluation (the evidence), then the folded details
      view.appendChild(h('h2', null, 'Offline evaluation', VH.help(LEGEND + ' ' + gateLegend([m]) + 'Greyed rows are variants (for example a still-hold test); the headline uses the plain rows only.')));
      const rows = (m.offline && m.offline.rows) || [];
      if (!rows.length) view.appendChild(VH.empty('No offline evaluation for this model.'));
      else view.appendChild(h('div', { class: 'card' }, VH.dataTable({ rows, columns: offlineColumns(latestStep(m)), sort: { key: 'step', dir: 1 }, rowClass: (x) => (x.variant ? 'dim' : '') }).el));
      const eps = m.offline_episodes || [];
      if (eps.length) {
        view.appendChild(VH.fold('model-per-episode', 'Per-episode evaluation (' + eps.length + ')', h('div', { class: 'card' }, VH.dataTable({
          rows: eps, sort: { key: 'step', dir: 1 },
          columns: [
            { key: 'eval', label: 'Evaluation', value: (r) => r.eval }, { key: 'step', label: 'Step', num: true, value: (r) => r.step },
            { key: 'episode', label: 'Episode', value: (r) => r.episode }, { key: 'frames', label: 'Frames', num: true, value: (r) => r.frames },
            { key: 'model_mae_rad', label: 'Model MAE (rad)', num: true, value: (r) => r.model_mae_rad, cell: (r) => VH.num(r.model_mae_rad, 4) },
            { key: 'hold_mae_rad', label: 'Hold-still MAE (rad)', num: true, value: (r) => r.hold_mae_rad, cell: (r) => VH.num(r.hold_mae_rad, 4) },
            { key: 'model_over_hold', label: 'Model / hold-still', num: true, value: (r) => r.model_over_hold, cell: (r) => VH.ratioNode(r.model_over_hold) },
            { key: 'cosine_median', label: 'Cosine (median)', num: true, value: (r) => r.cosine_median, cell: (r) => VH.num(r.cosine_median, 2) },
          ],
        }).el), { id: 'model-fold-episodes' }));
      }

      // training curves
      view.appendChild(h('h2', null, 'Training'));
      const tc = m.training_curve || {};
      const pts = tc.points || [];
      const curveBox = h('div', { class: 'cols' });
      if (pts.length) {
        const p = VH.linePlot({ height: 220, xLabel: 'training step', yLabel: tc.metric || 'loss', series: [{ name: tc.metric || 'loss', color: VH.JOINT_COLORS[2], x: pts.map((a) => a[0]), y: pts.map((a) => a[1]) }], xFmt: (v) => v.toFixed(0), yFmt: (v) => v.toFixed(3) });
        curveBox.appendChild(h('div', { class: 'card' }, h('h3', null, 'Training loss (' + (tc.metric || 'loss') + ', ' + (tc.n || pts.length) + ' logged steps)'), p.el));
      } else curveBox.appendChild(h('div', { class: 'card' }, VH.empty('No training curve found.')));
      const val = (m.validation || []).filter((v) => VH.isNum(v.mae_rad));
      if (val.length) {
        const p = VH.linePlot({ height: 220, xLabel: 'training step', yLabel: 'validation MAE (rad)', series: [{ name: 'validation MAE', color: VH.JOINT_COLORS[3], x: val.map((v) => v.step), y: val.map((v) => v.mae_rad), points: true }], xFmt: (v) => v.toFixed(0), yFmt: (v) => v.toFixed(3) });
        curveBox.appendChild(h('div', { class: 'card' }, h('h3', null, 'Validation MAE per checkpoint step'), p.el));
      } else if ((tc.validation || []).length) {
        const vv = tc.validation;
        const p = VH.linePlot({ height: 220, xLabel: 'training step', yLabel: 'validation L1', series: [{ name: 'validation L1', color: VH.JOINT_COLORS[3], x: vv.map((a) => a[0]), y: vv.map((a) => a[1]), points: true }], xFmt: (v) => v.toFixed(0) });
        curveBox.appendChild(h('div', { class: 'card' }, h('h3', null, 'Validation L1'), p.el));
      }
      view.appendChild(curveBox);
      if ((m.validation || []).length) {
        view.appendChild(h('div', { class: 'card' }, VH.dataTable({
          rows: m.validation, sort: { key: 'step', dir: 1 },
          columns: [{ key: 'step', label: 'Step', num: true, value: (v) => v.step }, { key: 'weights', label: 'Weights', value: (v) => v.weights },
            { key: 'frames', label: 'Frames', num: true, value: (v) => v.frames }, { key: 'mae_rad', label: 'Validation MAE (rad)', num: true, value: (v) => v.mae_rad, cell: (v) => VH.num(v.mae_rad, 4) },
            { key: 'normalized_l1_full14', label: 'Normalised L1', num: true, value: (v) => v.normalized_l1_full14, cell: (v) => VH.num(v.normalized_l1_full14, 4) }],
        }).el));
      }

      // folded details: training setup and files, checkpoints, rollout configs
      const steps = m.steps || [];
      const training = m.training && Object.keys(m.training).length ? VH.facts(Object.keys(m.training).map((k) => [k, String(m.training[k])])) : h('p', { class: 'muted' }, 'No training configuration found.');
      view.appendChild(VH.fold('model-training-setup', 'Training setup and files', h('div', { class: 'card', id: 'model-training-card' }, VH.facts([
        ['Path', m.path], ['Set', m.set], ['Last change', VH.when(m.mtime_iso)], ['Size', VH.bytes(m.size_bytes)],
        ['Progress', prog.phase ? prog.phase + ' at step ' + VH.any(prog.optimizer_step) + ' of ' + VH.any(prog.max_steps) : (prog.global_step != null ? 'step ' + prog.global_step + ' of ' + VH.any(prog.max_steps) + (prog.final_loss != null ? ', final loss ' + prog.final_loss : '') : null)],
        ['Link basis', m.dataset_link_basis],
        ['Training episodes', m.train_episodes ? m.train_episodes.length + ' (held out: ' + (m.heldout_episodes || []).length + ')' : null],
        ['Modality', m.modality ? VH.kvTable(m.modality) : null], ['Action horizon', m.action_horizon != null ? String(m.action_horizon) : null],
      ]), h('h3', null, 'Training parameters'), training), { id: 'model-fold-training' }));
      view.appendChild(VH.fold('model-checkpoints', 'Checkpoints (' + steps.length + ')', steps.length ? h('div', { class: 'card' }, VH.dataTable({
        rows: steps, sort: { key: 'step', dir: 1 },
        columns: [{ key: 'step', label: 'Step', num: true, value: (s) => s.step }, { key: 'variant', label: 'Variant', value: (s) => s.variant },
          { key: 'size', label: 'Size', num: true, value: (s) => s.size_bytes, cell: (s) => VH.bytes(s.size_bytes) },
          { key: 'files', label: 'Files', value: (s) => (s.files || []).length, cell: (s) => (s.files || []).map((f) => f.name).slice(0, 4).join(', ') + ((s.files || []).length > 4 ? ', ...' : '') },
          { key: 'mtime', label: 'Written', value: (s) => s.mtime, cell: (s) => (s.mtime ? VH.when(new Date(s.mtime * 1000).toISOString()) : VH.DASH) }],
      }).el) : VH.empty('No checkpoints found.'), { id: 'model-fold-checkpoints' }));
      const profs = m.inference_profiles || [];
      view.appendChild(VH.fold('model-rollout-configs', 'Inference profiles and rollout configs (' + profs.length + ')', h('div', null,
        rolloutCfgs.length ? h('p', { id: 'model-configs' }, rolloutCfgs.map((p, i) => h('span', null, i ? '; ' : '', p.name, ' (', p.variant || 'variant not stated', p.fit ? ', camera fit ' + p.fit : '', p.camera_keys ? ', cameras ' + p.camera_keys.join(' + ') : '', p.imported ? ', made by Add a model' : '', ')'))) : null,
        profs.length ? h('div', { class: 'card' }, VH.dataTable({
          rows: profs, columns: [{ key: 'kind', label: 'Kind', value: (p) => p.kind }, { key: 'name', label: 'Name', value: (p) => p.name },
            { key: 'match', label: 'Linked by', value: (p) => p.match, cell: (p) => (p.match === 'seed' ? VH.chip('seed notes', 'warn') : (p.match === 'import' ? VH.chip('made by Add a model', 'info', 'Run settings made by the Add a model page; the file is in the hub store') : p.match)) },
            { key: 'step', label: 'Step', num: true, value: (p) => p.step }, { key: 'instruction', label: 'Instruction', value: (p) => p.instruction || p.language }],
        }).el) : VH.empty('No inference profile or rollout config is linked to this model.')), { id: 'model-fold-configs' }));

      // editable: notes and arm (sidecar); the dataset links are edited in the fold under the summary (same fields, same save)
      view.appendChild(h('h2', null, 'Notes and links (saved in the hub store)'));
      view.appendChild(h('div', { class: 'card' }, notes, h('div', { class: 'row' }, h('label', null, 'Arm ', armSel)), h('div', { class: 'row' }, save, st)));
    },
  };
})();
