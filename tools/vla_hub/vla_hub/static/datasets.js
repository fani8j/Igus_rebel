/* VLA hub: dataset list, dataset page, episode viewer. */
(function () {
  'use strict';
  const VH = window.VH;
  const h = VH.h;
  const KINDS = ['clean', 'raw', 'augmented', 'scratch', 'unknown'];

  // the kind is a quiet label with a dot (amber is for warnings only, so "augmented" is not amber)
  function kindTag(k) { return h('span', { class: 'kind kind-' + (KINDS.includes(k) ? k : 'unknown') }, k || 'unknown'); }
  function armsText(d) {
    if (d.active_arm) return VH.shortArm(d.active_arm) + ((d.arms || []).length > 1 ? ' (of ' + d.arms.map(VH.shortArm).join('+') + ')' : '');
    return (d.arms || []).map(VH.shortArm).join('+') || VH.DASH;
  }
  // 12m 08s, 1h 26m: a column of these scans well (dataset pages only; VH.dur stays as it is)
  const durCompact = (sec) => {
    if (!VH.isNum(sec)) return VH.DASH;
    const t = Math.round(sec);
    if (t < 60) return t + 's';
    if (t < 3600) return Math.floor(t / 60) + 'm ' + String(t % 60).padStart(2, '0') + 's';
    return Math.floor(t / 3600) + 'h ' + String(Math.floor((t % 3600) / 60)).padStart(2, '0') + 'm';
  };
  const armOnly = (d) => (d.active_arm ? VH.shortArm(d.active_arm) : ((d.arms || []).map(VH.shortArm).join('+') || VH.DASH));
  function jobStatusLine(statusEl, kind, matchFn) {
    return (jobs) => {
      const j = VH.jobFor(jobs, kind);
      const mine = j && j.state !== 'idle' && (!matchFn || matchFn(j));
      VH.setChildren(statusEl);
      if (!mine) return;
      statusEl.className = 'small-text ' + (j.state === 'failed' ? 'outcome-fail' : (j.state === 'done' ? 'outcome-success' : 'muted'));
      statusEl.textContent = VH.describeJob(j);
      if (j.state === 'failed' && j.tail && j.tail.length) statusEl.appendChild(h('pre', { class: 'log' }, j.tail.slice(-8).join('\n')));
    };
  }

  // ---------------------------------------------------------------------------------------------- dataset list
  // filters, sort and the row opened last are kept per browser tab (sessionStorage), so Back lands where the user was
  const LIST_KEY = 'vla_hub_dslist';
  const ARMS = ['', 'arm_left', 'arm_right'];
  function listState(sortKeys) {
    let o = null;
    try { o = JSON.parse(sessionStorage.getItem(LIST_KEY) || 'null'); } catch (e) { /* storage blocked or not JSON */ }
    if (!o || typeof o !== 'object') return {};
    const out = {};
    if (typeof o.q === 'string' && o.q.length <= 200) out.q = o.q;
    if (typeof o.kind === 'string' && (o.kind === '' || KINDS.includes(o.kind))) out.kind = o.kind;
    if (typeof o.arm === 'string' && ARMS.includes(o.arm)) out.arm = o.arm;
    if (o.sort && sortKeys.includes(o.sort.key) && (o.sort.dir === 1 || o.sort.dir === -1)) out.sort = { key: o.sort.key, dir: o.sort.dir };
    if (typeof o.row === 'string' && o.row.length <= 400) out.row = o.row;
    return out;
  }
  function saveListState(patch) {
    let o = {};
    try { o = JSON.parse(sessionStorage.getItem(LIST_KEY) || '{}') || {}; } catch (e) { o = {}; }
    try { sessionStorage.setItem(LIST_KEY, JSON.stringify(Object.assign(o, patch))); } catch (e) { /* the state is just not kept */ }
  }
  function firstLink(el) {
    if (!el || el.nodeType !== 1) return null;
    if (el.tagName === 'A') return el;
    for (const c of el.children || []) { const f = firstLink(c); if (f) return f; }
    return null;
  }

  VH.pages.datasets = {
    ownLoading: true,
    async render(ctx) {
      const view = ctx.view;
      view.appendChild(VH.skeleton('list', 'Loading datasets...'));
      const r = await VH.loadDatasets();
      VH.clear(view);
      const count = h('span', { class: 'muted', id: 'ds-count' });
      view.appendChild(h('div', { class: 'listhead' }, h('h1', null, 'Datasets'), count));
      if (!r.ok) { view.appendChild(VH.failBox(ctx, r, 'Datasets')); return; }
      const rows = r.data;
      if (!rows.length) {                                            // the drive being away and the drive holding nothing are different problems
        const ov = await VH.loadOverview();
        const drive = ov.ok ? ((ov.data.roots || []).find((x) => x.kind === 'drive') || null) : null;
        view.appendChild(VH.empty(drive && !drive.exists ? 'The drive is not mounted, so no datasets can be listed. Mount it and press Refresh.'
          : 'No datasets found. The drive is mounted but holds no dataset folders.'));
        return;
      }
      const sortKeys = ['name', 'kind', 'arm', 'episodes', 'duration_s', 'models', 'nmodels', 'frames', 'fps', 'cameras', 'tasks', 'size', 'notes'];
      const saved = listState(sortKeys);
      const filters = VH.filterBar([
        { id: 'q', label: 'Search', placeholder: 'name, task, notes, model...', value: saved.q },
        { id: 'kind', label: 'Kind', type: 'select', value: saved.kind, options: [{ value: '', label: 'all' }].concat(KINDS.map((k) => ({ value: k, label: k }))) },
        { id: 'arm', label: 'Arm', type: 'select', value: saved.arm, options: [{ value: '', label: 'any' }, { value: 'arm_left', label: 'left' }, { value: 'arm_right', label: 'right' }] },
      ], apply);
      filters.el.className += ' toolbar';
      const sizesMissing = rows.some((d) => d.size_bytes == null);
      const mc = VH.moreColumns('datasets-more-columns', null, 'datasets-more');
      const clear = h('button', { type: 'button', class: 'small', id: 'ds-clear' }, 'Clear');
      clear.addEventListener('click', () => { for (const k of ['q', 'kind', 'arm']) filters.set(k, ''); apply(); });
      const emptyBox = h('span', null, 'No dataset matches the filter. ', h('button', { type: 'button', class: 'small', id: 'ds-clear-empty', onclick: () => clear.click() }, 'Clear the filter'));
      const table = VH.dataTable({
        rows, showMore: mc.on, sort: saved.sort || { key: 'name', dir: 1 }, emptyText: emptyBox, rowKey: (d) => d.id,
        onSort: (s) => saveListState({ sort: s }),
        onRow: (d) => { saveListState({ row: d.id }); location.hash = '#/dataset/' + VH.enc(d.id); },
        columns: [
          { key: 'name', label: 'Name', value: (d) => d.id, cell: (d) => h('span', null, VH.datasetLink(d.id), (d.warnings && d.warnings.length) ? VH.chip('warning', 'warn', d.warnings.join('; ')) : null) },
          { key: 'kind', label: 'Kind', value: (d) => d.kind, cell: (d) => kindTag(d.kind) },
          { key: 'arm', label: 'Arm(s)', title: 'The arm the recording is for. A recording of both arms lists them as left+right.', value: (d) => armsText(d), cell: (d) => armOnly(d) },
          { key: 'episodes', label: 'Episodes', num: true, value: (d) => d.episodes },
          { key: 'duration_s', label: 'Duration', num: true, cls: 'col-dur', headCls: 'col-dur', value: (d) => d.duration_s, cell: (d) => durCompact(d.duration_s) },
          { key: 'models', label: 'Trained models', title: 'Models trained on this dataset', value: (d) => (d.used_by_models || []).join(', '), cell: (d) => ((d.used_by_models || []).length ? (d.used_by_models || []).map((m, i) => h('span', null, i ? ', ' : '', VH.modelLink(m))) : h('span', { class: 'dash', title: 'No model is trained on this dataset' }, VH.DASH)) },
          { key: 'nmodels', label: 'Models', more: true, num: true, title: 'Number of models trained on this dataset', value: (d) => (d.used_by_models || []).length },
          { key: 'frames', label: 'Frames', more: true, num: true, value: (d) => d.frames },
          { key: 'fps', label: 'fps', more: true, num: true, value: (d) => d.fps },
          { key: 'cameras', label: 'Cameras', more: true, value: (d) => (d.cameras || []).map((c) => c.name).join(', '), cell: (d) => (d.cameras || []).map((c) => c.name).join(', ') },
          { key: 'tasks', label: 'Tasks', more: true, cls: 'clip', value: (d) => (d.tasks || []).join('; '), cell: (d) => h('span', { title: (d.tasks || []).join('; ') }, VH.short((d.tasks || []).join('; '), 70)) },
          { key: 'size', label: 'Size', more: true, num: true, value: (d) => d.size_bytes, cell: (d) => (d.size_bytes == null ? 'measuring...' : VH.bytes(d.size_bytes)) },
          { key: 'notes', label: 'Notes', more: true, cls: 'clip', value: (d) => d.notes, cell: (d) => h('span', { title: d.notes || '' }, VH.short(d.notes, 60)) },
        ],
      });
      mc.bind(table);
      function apply() {
        const f = filters.values();
        const q = (f.q || '').trim().toLowerCase();
        const list = rows.filter((d) => {
          if (f.kind && d.kind !== f.kind) return false;
          if (f.arm && !(d.arms || []).includes(f.arm) && d.active_arm !== f.arm) return false;
          if (!q) return true;
          const hay = [d.id, (d.tasks || []).join(' '), d.notes, (d.used_by_models || []).join(' '), (d.cameras || []).map((c) => c.name).join(' ')].join(' ').toLowerCase();
          return hay.includes(q);
        });
        table.setRows(list);
        count.textContent = list.length + ' of ' + rows.length;
        clear.hidden = !(f.q || f.kind || f.arm);
        saveListState({ q: f.q || '', kind: f.kind || '', arm: f.arm || '' });
      }
      mc.btn.className += ' ds-more';
      filters.el.appendChild(clear);
      filters.el.appendChild(mc.btn);
      view.appendChild(filters.el);
      view.appendChild(h('div', { class: 'catalog-table' }, table.el));
      apply();
      // a click on a link inside a row remembers that row too
      table.el.addEventListener('click', (ev) => { for (let n = ev.target; n; n = n.parentNode) if (n.dataset && n.dataset.key) { saveListState({ row: n.dataset.key }); break; } });
      // "/" jumps to the search field unless the key belongs to a field, a select or a dialog
      const onKey = (ev) => {
        if (ev.key !== '/' || ev.defaultPrevented || ev.ctrlKey || ev.metaKey || ev.altKey || ev.isComposing || ev.keyCode === 229 || VH.typingTarget(ev.target)) return;
        filters.focus('q');
        if (ev.preventDefault) ev.preventDefault();
      };
      document.addEventListener('keydown', onKey);
      ctx.onLeave(() => document.removeEventListener('keydown', onKey));
      if (saved.row) {                                              // Back from a dataset: focus the row that was opened, once
        const a = firstLink(table.rowEl(saved.row));
        saveListState({ row: null });
        if (a) { a.focus(); if (a.scrollIntoView) a.scrollIntoView({ block: 'center' }); }
      }
      if (sizesMissing) {            // folder sizes are measured in the background: look again once
        const t = setTimeout(async () => { VH.invalidate(); const again = await VH.loadDatasets(); if (again.ok && !ctx.gone) { rows.splice(0, rows.length, ...again.data); apply(); } }, 5000);
        ctx.onLeave(() => clearTimeout(t));
      }
    },
  };

  // ---------------------------------------------------------------------------------------------- models of a dataset
  // Fills `host` (the rail) with the model cards or the "no model" box and returns { statBox }: the statistics box is closed (hidden but mounted)
  // until a Statistics button or ?model=<id> opens it; the page puts it above the two-column body.
  function modelsSection(ctx, host, d, models, runs) {
    const linked = (d.used_by_models || []).map((mid) => models.find((m) => m.id === mid) || { id: mid, missing: true });
    if (!linked.length) {
      // each model that could be linked: a direct link to its page with the link editor open (models without any link first); the list sits in a disclosure
      const cand = models.filter((m) => !(m.dataset_ids || []).includes(d.id)).sort((a, b) => ((a.dataset_ids || []).length ? 1 : 0) - ((b.dataset_ids || []).length ? 1 : 0));
      const shown = cand.slice(0, 8);
      host.appendChild(h('div', { class: 'empty', id: 'ds-no-models' }, 'No model is linked to this dataset yet.',
        shown.length ? VH.fold('ds-link-candidates:' + d.id, 'Link a model (' + cand.length + ' to choose from)', h('p', { id: 'ds-link-candidates' }, 'Link a model: ', shown.map((m, i) => h('span', null, i ? ', ' : '', VH.link(m.id, '#/model/' + VH.enc(m.id) + '?link=1', { dataset: { linkModel: m.id } }))),
          cand.length > shown.length ? h('span', { class: 'muted' }, ' and ' + (cand.length - shown.length) + ' more under ', VH.link('Models', '#/models')) : null)) : null));
      return { statBox: null };
    }
    const q = ctx.query || {};
    let selected = linked.some((m) => m.id === q.model) ? q.model : linked[0].id;
    let openId = linked.some((m) => m.id === q.model) ? q.model : null;
    const grid = h('div', { class: 'mcards compact', id: 'ds-model-cards' });
    const statInner = h('div', { class: 'ds-stats-body' });
    const closeBtn = h('button', { type: 'button', class: 'small', id: 'ds-stats-close' }, 'Close statistics');
    const statBox = h('div', { id: 'ds-model-stats', class: 'ds-stats', hidden: true }, h('div', { class: 'ds-stats-head' }, closeBtn), statInner);
    const cards = {};
    for (const m of linked) {
      const statBtn = h('button', { type: 'button', class: 'small', 'aria-pressed': 'false', dataset: { stats: m.id } }, 'Statistics');
      const auto = m.dataset_link === 'auto' ? VH.chip('link guessed', 'warn', 'Link guessed automatically (' + (m.dataset_link_basis || 'basis not recorded') + ').')
        : (m.dataset_link === 'sidecar' && m.dataset_link_basis === 'seed' ? VH.chip('seed notes', 'warn', 'Link taken from the operator seed notes, not checked against the training files.') : null);
      const card = h('div', { class: 'mcard', dataset: { model: m.id } },
        h('div', { class: 'mname' }, VH.modelLink(m.id), m.backend ? VH.backendChip(m.backend) : null, m.variant ? VH.variantChip(m.variant) : null, m.arm ? VH.chip(VH.shortArm(m.arm) + ' arm', 'unk') : null, auto, m.missing ? null : VH.modelLoadedTag(m.id)),
        h('div', { class: 'mline' }, m.missing ? 'model not found on disk' : VH.modelRunsLine(m)),
        h('div', { class: 'mbtns' }, VH.modelRunButton(m.id), statBtn));
      statBtn.addEventListener('click', () => (openId === m.id ? closeStats() : openStats(m.id)));
      cards[m.id] = { card, statBtn };
      grid.appendChild(card);
    }
    host.appendChild(grid);
    function sync() {
      for (const m of linked) { const on = openId === m.id; cards[m.id].card.className = 'mcard' + (on ? ' sel' : ''); cards[m.id].statBtn.setAttribute('aria-pressed', on ? 'true' : 'false'); }
      statBox.hidden = openId == null;
    }
    function renderStats() {
      const m = linked.find((x) => x.id === selected);
      VH.modelStats(ctx, statInner, m, runs, selected + ': statistics and runs');
      if (statInner.firstChild && statInner.firstChild.setAttribute) statInner.firstChild.setAttribute('tabindex', '-1');
    }
    function openStats(mid) {
      selected = mid; openId = mid;
      renderStats(); sync();
      try { history.replaceState(null, '', '#/dataset/' + VH.enc(d.id) + '?model=' + VH.enc(mid)); } catch (e) { /* the selection just is not kept in the address */ }
      if (statInner.firstChild && statInner.firstChild.focus) statInner.firstChild.focus();         // the heading takes the focus; Close or Statistics again closes
      if (statBox.scrollIntoView) statBox.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
    function closeStats() {
      const was = openId;
      openId = null; sync();
      try { history.replaceState(null, '', '#/dataset/' + VH.enc(d.id)); } catch (e) { /* ignore */ }
      if (was && cards[was] && cards[was].statBtn.focus) cards[was].statBtn.focus();                  // back to the button that opened it
    }
    closeBtn.addEventListener('click', closeStats);
    renderStats(); sync();
    return { statBox };
  }

  // ---------------------------------------------------------------------------------------------- dataset page
  let pendingDraft = null;          // the unsaved notes of a dataset page that re-renders itself (a finished quality check): the one thing a re-render must not lose
  VH.pages.dataset = {
    ownLoading: true,
    async render(ctx) {
      const view = ctx.view, id = ctx.parts[0];
      view.appendChild(VH.skeleton('dataset', 'Loading dataset...'));
      const [r, mr, rr] = await Promise.all([VH.get('/api/dataset', { id }), VH.loadModels(), VH.loadRuns()]);
      if (ctx.gone) return;
      VH.clear(view);
      if (!r.ok) { view.appendChild(h('p', null, VH.link('← Datasets', '#/datasets'))); view.appendChild(VH.failBox(ctx, r, 'Dataset')); return; }
      const d = r.data.dataset, eps = r.data.episodes, quality = r.data.quality;
      const draft = pendingDraft && pendingDraft.id === d.id ? pendingDraft : null;
      pendingDraft = null;
      const page = h('div', { class: 'ds-page' });
      view.appendChild(page);
      // ---- 1. header: name, one line of facts
      const nCam = (d.cameras || []).length;
      const factsLine = [d.episodes != null ? d.episodes + ' episode' + (d.episodes === 1 ? '' : 's') : null, nCam ? nCam + ' camera' + (nCam === 1 ? '' : 's') : null,
        VH.isNum(d.fps) ? d.fps + ' fps' : null, armsText(d) !== VH.DASH ? armsText(d) + ' arm' : null].filter(Boolean).join(' · ');
      page.appendChild(h('div', { class: 'pagehead' }, h('div', null, h('h1', null, d.id, ' ', kindTag(d.kind)), h('p', { class: 'facts-line', id: 'ds-facts' }, factsLine || 'no facts recorded'))));
      for (const w of d.warnings || []) page.appendChild(VH.notice(w));

      // ---- 2. quality check: one strip across the page
      const qStatus = h('span', { class: 'ds-q-status' });
      const runBtn = h('button', { type: 'button', class: 'small', id: 'ds-quality' }, quality ? 'Re-run quality check' : 'Run quality check');
      runBtn.addEventListener('click', async () => {
        VH.setChildren(qStatus, h('span', { class: 'muted', id: 'ds-quality-wait', role: 'status' }, 'Starting...'));
        const a = await VH.action('quality_report', { id: d.id });
        if (!a.ok) { VH.setChildren(qStatus, VH.notice(a.message, 'bad')); return; }
        VH.setChildren(qStatus, VH.notice(a.data.message, 'info'));
        VH.pollJobsSoon && VH.pollJobsSoon();
      });
      const qcard = h('div', { class: 'ds-quality', id: 'ds-quality-card' }, h('strong', { class: 'ds-q-title' }, 'Quality check'));
      if (quality) {
        const c = quality.counts || {};
        qcard.appendChild(h('span', { class: 'ds-q-text' }, 'Report from ' + VH.when(new Date((quality.generated_epoch || 0) * 1000).toISOString()) + ' (arm ' + VH.shortArm(quality.arm) + '): ',
          h('span', { class: 'flag-keep' }, (c.keep || 0) + ' keep'), ', ', h('span', { class: 'flag-review' }, (c.review || 0) + ' review'), ' of ' + (c.episodes || 0) + ' episodes.', VH.help('The flag is a suggestion, not a decision.'), ' ',
          quality.html ? h('a', { id: 'ds-goto-quality', href: VH.mediaUrl('quality', { id: d.id, path: quality.html }), target: '_blank', rel: 'noopener' }, 'Open the full report') : null));
        if (quality.holdout_text) qcard.appendChild(h('span', { class: 'muted small-text ds-q-hold' }, quality.holdout_text));
      } else {
        qcard.appendChild(h('span', { class: 'ds-q-text muted' }, 'No quality report yet.', VH.help('The check runs at low priority and takes a few minutes for large sets.')));
      }
      qcard.appendChild(runBtn); qcard.appendChild(qStatus);
      page.appendChild(qcard);

      // ---- 3. the right rail: model cards, notes; the statistics of a model open above the two columns
      const modelsHost = h('div', { class: 'ds-models' });
      const { statBox } = modelsSection(ctx, modelsHost, d, mr.ok ? mr.data : [], rr.ok ? rr.data : []);
      if (statBox) page.appendChild(statBox);
      const wideFolds = [];
      const rail = h('aside', { id: 'ds-rail', class: 'ds-rail', 'aria-label': 'Models and notes' });
      // a rail section is always open on a wide page and a closed disclosure on a narrow one (its content stays mounted either way)
      const railFold = (summary, kids, cls) => {
        const det = h('details', { class: 'ds-fold ' + cls }, h('summary', null, summary), kids);
        let userOpen = false, wide = false;
        det.addEventListener('toggle', () => { if (!wide) userOpen = det.open; });
        det.firstChild.addEventListener('click', (ev) => { if (wide && ev.preventDefault) ev.preventDefault(); });
        wideFolds.push((w) => { wide = w; det.open = w ? true : userOpen; });
        return det;
      };
      const nLinked = (d.used_by_models || []).length;
      rail.appendChild(railFold([h('span', { id: 'ds-models-label' }, 'Models trained on this dataset'), ' (' + nLinked + ')'], modelsHost, 'ds-fold-models'));

      const prov = d.provenance || {};
      const parents = (prov.parent_ids || []).map((p, i) => h('span', null, i ? ', ' : '', VH.datasetLink(p)));
      const facts = VH.facts([
        ['Path', d.path], ['Format', (d.version || VH.DASH) + (d.robot_type ? ', robot ' + d.robot_type : '')],
        ['Episodes', String(d.episodes)], ['Frames', String(d.frames)], ['Duration', durCompact(d.duration_s)], ['fps', VH.any(d.fps)],
        ['Arm(s)', armsText(d)],
        ['Cameras', (d.cameras || []).map((c) => c.name + ' ' + (c.width || '?') + 'x' + (c.height || '?') + ' ' + (c.codec || '?')).join('; ')],
        ['Tasks', (d.tasks || []).join('; ')], ['Size', d.size_bytes == null ? 'measuring...' : VH.bytes(d.size_bytes)],
        ['Trained models', (d.used_by_models || []).length ? (d.used_by_models || []).map((m, i) => h('span', null, i ? ', ' : '', VH.modelLink(m))) : null],          // "none linked" is said by the model section above
      ]);
      const provFacts = VH.facts([
        ['Kind', d.kind], ['Created', prov.created], ['Tool', prov.tool], ['Summary', prov.summary],
        ['Derived from', parents.length ? parents : (prov.parents || []).join('; ')],
      ]);
      const metaRow = h('div', { class: 'cols' }, h('div', { class: 'card' }, h('h3', null, 'Metadata'), facts),
        h('div', { class: 'card' }, h('h3', null, 'Provenance'), provFacts, prov.command ? VH.fold('ds-preprocessing-command', 'Show preprocessing command', h('code', { id: 'ds-prov-command' }, prov.command)) : null));

      // operator notes (sidecar); the fields stay mounted, an unsaved edit is flagged in the heading
      const notes = h('textarea', { id: 'ds-notes', 'aria-label': 'notes', maxlength: '4000' });
      const on = h('input', { id: 'ds-on', type: 'text', placeholder: 'e.g. 2026-10-29', maxlength: '40' });
      const by = h('input', { id: 'ds-by', type: 'text', placeholder: 'who', maxlength: '120' });
      const base = { notes: d.notes || '', on: d.collected_on || '', by: d.collected_by || '' };
      notes.value = draft ? draft.notes : base.notes; on.value = draft ? draft.on : base.on; by.value = draft ? draft.by : base.by;
      const dirtyEl = h('span', { class: 'ds-dirty', id: 'ds-notes-dirty', hidden: true }, 'unsaved changes');
      const isDirty = () => notes.value !== base.notes || on.value !== base.on || by.value !== base.by;
      const syncDirty = () => { dirtyEl.hidden = !isDirty(); };
      for (const el of [notes, on, by]) el.addEventListener('input', syncDirty);
      syncDirty();
      const st = h('span', { class: 'muted' });
      const saveBtn = h('button', { type: 'button', class: 'small primary', id: 'ds-save' }, 'Save');
      saveBtn.addEventListener('click', async () => {
        const vals = { notes: notes.value, collected_on: on.value, collected_by: by.value };
        const res = await VH.saveSidecar('datasets', d.id, vals, st);
        if (res && res.ok) { base.notes = vals.notes; base.on = vals.collected_on; base.by = vals.collected_by; syncDirty(); }
      });
      rail.appendChild(railFold(['Notes ', dirtyEl], [h('p', { class: 'muted small-text' }, 'Saved in the hub store, never in the dataset.'), notes,
        h('div', { class: 'ds-fields' }, h('label', null, h('span', null, 'Collected on'), on), h('label', null, h('span', null, 'Collected by'), by)),
        h('div', { class: 'ds-notesfoot' }, st, saveBtn)], 'ds-fold-notes'));
      const unsub = VH.onJobs((jobs) => {
        const j = VH.jobFor(jobs, 'quality_report');
        const mine = j && j.params && j.params.id === d.id;
        if (mine) {
          jobStatusLine(qStatus, 'quality_report')(jobs);
          if (j.state === 'done' && ctx.seenRunning) { ctx.seenRunning = false; pendingDraft = isDirty() ? { id: d.id, notes: notes.value, on: on.value, by: by.value } : null; ctx.rerender(); }
          if (j.state === 'running') ctx.seenRunning = true;
        }
      });
      ctx.onLeave(unsub);
      VH.pollJobsSoon && VH.pollJobsSoon();

      // ---- 4. episodes (the main column)
      const rowsE = eps;
      const withQ = !!quality;
      const epHead = h('h2', { id: 'ds-episodes' }, 'Episodes (' + rowsE.length + ')');
      // task filter: the distinct tasks plus "all"; its value is remembered per dataset for this tab
      const tasks = [...new Set(rowsE.map((e) => e.task).filter((t) => t))];
      const TASK_KEY = 'vla_hub_ds_task:' + d.id;
      let taskSel = 'all';
      try { taskSel = sessionStorage.getItem(TASK_KEY) || 'all'; } catch (e) { /* storage blocked */ }
      if (taskSel !== 'all' && !tasks.includes(taskSel)) taskSel = 'all';
      let epTable = null;
      const applyTask = () => {
        const list = taskSel === 'all' ? rowsE : rowsE.filter((e) => e.task === taskSel);
        epHead.textContent = 'Episodes (' + (taskSel === 'all' ? rowsE.length : list.length + ' of ' + rowsE.length) + ')';
        if (epTable) epTable.setRows(list);
        return list;
      };
      const epTools = h('div', { class: 'ds-ephead' }, epHead);
      if (tasks.length > 1) {
        const sel = h('select', { id: 'ds-task-filter', 'aria-label': 'Filter the episodes by task' }, h('option', { value: 'all' }, 'all'),
          tasks.map((t) => h('option', { value: t, title: t }, VH.short(t, 70))));
        sel.value = taskSel;
        sel.addEventListener('change', () => { taskSel = sel.value; try { sessionStorage.setItem(TASK_KEY, taskSel); } catch (e) { /* storage blocked */ } applyTask(); });
        epTools.appendChild(h('div', { class: 'row', id: 'ds-task-row' }, h('label', { for: 'ds-task-filter' }, 'Task '), sel));
      }
      // a name that only repeats "<dataset>_epNNN" is not worth the widest column: the task is the main text, the name stays in "More columns" and in a tooltip
      const esc = d.id.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
      const nameRedundant = rowsE.length > 0 && rowsE.every((e) => new RegExp('^' + esc + '_?ep\\d+$', 'i').test(String(e.name || '')));
      const mcEp = VH.moreColumns('ds-episodes-more-columns', null, 'ds-episodes-more');
      const cols = [
        { key: 'index', label: '#', num: true, cls: 'idxcol', headCls: 'idxcol', value: (e) => e.index, cell: (e) => h('span', { title: e.name || '' }, String(e.index)) },
        { key: 'name', label: 'Name', more: nameRedundant, value: (e) => e.name },
        { key: 'duration_s', label: 'Duration', num: true, value: (e) => e.duration_s, cell: (e) => durCompact(e.duration_s) },
        { key: 'task', label: 'Task', cls: 'taskcol', value: (e) => e.task, cell: (e) => h('span', { title: e.task || '' }, e.task || VH.DASH) },
        { key: 'source', label: 'Source', more: true, cls: 'clip', value: (e) => e.source },
      ];
      if (withQ) {
        cols.push({
          key: 'quality', label: 'Quality', value: (e) => (e.quality ? e.quality.flag : null),
          cell: (e) => (e.quality ? h('span', null, h('span', { class: 'flag-' + e.quality.flag }, e.quality.flag || '?'), (e.quality.reasons || []).length ? h('span', { class: 'muted small-text' }, ' ' + e.quality.reasons.join('; ')) : null,
            e.quality.plot ? h('span', null, ' ', h('a', { href: VH.mediaUrl('quality', { id: d.id, path: e.quality.plot }), target: '_blank', rel: 'noopener' }, 'plot')) : null) : 'not in report'),
        });
      }
      cols.push({ key: 'view', label: '', sortable: false, cls: 'viewcol', headCls: 'viewcol', cell: (e) => VH.episodeLink(d.id, e.index, 'View') });
      epTable = VH.dataTable({ rows: rowsE, columns: cols, showMore: mcEp.on, sort: { key: 'index', dir: 1 }, emptyText: 'No episodes listed.', rowKey: (e) => e.index,
        onRow: (e) => { location.hash = '#/episode/' + VH.enc(d.id) + '/' + e.index; } });
      mcEp.bind(epTable);
      epTools.appendChild(mcEp.btn);
      if (taskSel !== 'all') applyTask();
      const eps2 = h('section', { id: 'ds-episodes-col', class: 'ds-eps', 'aria-label': 'Episodes' }, epTools, h('div', { class: 'catalog-table' }, epTable.el));
      page.appendChild(h('div', { id: 'ds-body', class: 'ds-body' }, rail, eps2));
      page.appendChild(metaRow);

      // wide page: rail sections are always open (a heading, not a button); narrow page: closed disclosures above the episodes
      const setWide = (w) => { page.setAttribute('data-wide', w ? '1' : '0'); for (const f of wideFolds) f(w); };
      setWide(false);
      if (typeof ResizeObserver === 'function') {
        const ro = new ResizeObserver(() => {
          let rem = 16;
          try { rem = parseFloat(getComputedStyle(document.documentElement).fontSize) || 16; } catch (e) { /* no DOM style */ }
          const w = (page.clientWidth || 0) / rem >= 86;
          if ((page.getAttribute('data-wide') === '1') !== w) setWide(w);
        });
        ro.observe(page);
        ctx.onLeave(() => ro.disconnect());
      }
    },
  };

  // ---------------------------------------------------------------------------------------------- episode viewer
  // The frame number is the one source of truth: an integer f in [0, frames-1], t = f / fps.  Several episodes can share one video file, so a
  // video is always put in the MIDDLE of frame f (offset + (f + 0.5) / fps): a rounding error can then never show the neighbouring picture,
  // and playback stops a few frames before the end instead of running into the next episode.
  function makeTimeline(videos, duration, fps, frames) {
    fps = fps || 30;
    const N = Math.max(1, frames != null ? frames : Math.round(duration * fps));
    const last = N - 1;
    const tl = { f: 0, t: 0, playing: false, speed: 1, duration, frames: N, lastFrame: last, listeners: [], fallbackClock: null };
    let raf = null, lastTs = 0, pos = 0, lastMaster = null;
    const withEl = () => videos.filter((v) => v.el);                 // a missing camera has no element
    const okVideos = () => videos.filter((v) => v.ok && v.el);
    const clampF = (f) => Math.max(0, Math.min(last, Math.round(f)));
    const mid = (v, f) => v.from + (f + 0.5) / fps;
    const emit = () => { for (const fn of tl.listeners) fn(tl.t, tl.playing, tl.f); };
    const settle = (f) => { for (const v of okVideos()) { try { v.el.currentTime = mid(v, f); } catch (e) { /* not loaded yet */ } } };
    tl.seekFrame = (f) => {
      tl.f = clampF(f); tl.t = tl.f / fps; pos = tl.f;
      settle(tl.f);
      emit();
    };
    tl.seek = (t) => tl.seekFrame(Math.round(t * fps));
    // pause: read the master clock ONCE, settle every camera and every readout on that one frame
    tl.pause = () => {
      const was = tl.playing;
      tl.playing = false;
      if (raf != null && typeof cancelAnimationFrame === 'function') cancelAnimationFrame(raf);
      raf = null;
      const master = okVideos()[0];
      let f = tl.f;
      if (was) f = clampF(master && isFinite(master.el.currentTime) && !master.el.paused ? (master.el.currentTime - master.from) * fps : pos);
      for (const v of withEl()) { try { v.el.pause(); } catch (e) { /* ignore */ } }
      if (was) { tl.f = f; tl.t = f / fps; pos = f; settle(f); }
      emit();
    };
    // the end of playback: the last real frame of THIS episode, on every camera
    tl.finish = () => { tl.playing = false; if (raf != null && typeof cancelAnimationFrame === 'function') cancelAnimationFrame(raf); raf = null; for (const v of withEl()) { try { v.el.pause(); } catch (e) { /* ignore */ } } tl.seekFrame(last); };
    function loop(ts) {
      if (!tl.playing) return;
      const vs = okVideos(), master = vs[0];
      const dt = lastTs ? (ts - lastTs) / 1000 : 0;
      lastTs = ts;
      if (master && !master.el.paused && isFinite(master.el.currentTime)) {
        if (lastMaster && master !== lastMaster) { /* the master failed: the others carry on from the position reached */ }
        pos = (master.el.currentTime - master.from) * fps;
      } else pos += dt * tl.speed * fps;                       // no playable video: the wall clock drives the plots
      lastMaster = master || null;
      const margin = master ? Math.ceil(2 * tl.speed) + 1 : 0;    // stop a few frames early: the videos must not show the next episode even for one picture
      if (pos >= last - margin) { tl.finish(); return; }
      if (master && !master.el.paused) {
        // keep the cameras within about one frame of the master: a small playbackRate nudge for a small drift, a seek only for a large one
        for (const v of vs) {
          if (v === master || v.el.paused) continue;
          const d = (v.el.currentTime - v.from) - (master.el.currentTime - master.from);
          if (Math.abs(d) > 4 / fps) { try { v.el.currentTime = v.from + (master.el.currentTime - master.from); } catch (e) { /* ignore */ } v.el.playbackRate = tl.speed; }
          else if (Math.abs(d) > 0.5 / fps) v.el.playbackRate = tl.speed * (d > 0 ? 0.94 : 1.06);
          else if (v.el.playbackRate !== tl.speed) v.el.playbackRate = tl.speed;
        }
      }
      tl.f = clampF(pos); tl.t = tl.f / fps;
      emit();
      raf = requestAnimationFrame(loop);
    }
    tl.play = () => {
      if (tl.f >= last) tl.seekFrame(0);
      tl.playing = true; lastTs = 0; pos = tl.f; lastMaster = null;
      for (const v of okVideos()) {
        v.el.playbackRate = tl.speed;
        const p = v.el.play();
        if (p && p.catch) p.catch(() => { /* autoplay refused or decode error: the error handler reports it */ });
      }
      emit();
      raf = requestAnimationFrame(loop);
    };
    tl.toggle = () => (tl.playing ? tl.pause() : tl.play());
    tl.step = (n) => { tl.pause(); tl.seekFrame(tl.f + n); };
    tl.setSpeed = (s) => { tl.speed = s; for (const v of okVideos()) v.el.playbackRate = s; };
    tl.onTick = (fn) => tl.listeners.push(fn);
    return tl;
  }

  function codecMessage(name, codec, why) {
    const c = (codec || '').toLowerCase();
    return 'The ' + name + ' video cannot be shown in this browser' + (c ? ' (codec ' + c.toUpperCase() + ')' : '') + (why ? ': ' + why : '') + '. '
      + (c === 'av1' ? 'AV1 needs a browser or GPU with an AV1 decoder. ' : '') + 'The joint plots below still work, and "Open in Rerun" plays the video natively.';
  }

  VH.pages.episode = {
    ownLoading: true,
    async render(ctx) {
      const view = ctx.view;
      const id = ctx.parts[0], n = parseInt(ctx.parts[1], 10);
      view.appendChild(VH.skeleton('episode', 'Loading episode...'));
      await VH.session();
      const [r, dsr] = await Promise.all([VH.get('/api/episode', { id, episode: isFinite(n) ? n : 0, max_points: 2000 }), VH.loadDatasets()]);
      if (ctx.gone) return;                                          // another route was opened while the data loaded
      VH.clear(view);
      if (!r.ok) {
        view.appendChild(h('p', null, VH.link('← Datasets', '#/datasets'), ' / ', VH.datasetLink(id)));
        view.appendChild(VH.failBox(ctx, r, 'Episode'));
        return;
      }
      const s = r.data;
      const entry = dsr.ok ? dsr.data.find((d) => d.id === id) : null;
      const total = entry ? entry.episodes : null;
      const camMeta = {};
      for (const c of (entry && entry.cameras) || []) camMeta[c.name] = c;
      const page = h('div', { class: 'ep-page' });
      view.appendChild(page);
      const fps = s.fps || 30;
      const duration = s.frames / fps;
      const later = (fn) => (typeof requestAnimationFrame === 'function' ? requestAnimationFrame(fn) : fn());

      // header: neighbours, actual episode id, the recording name and facts as secondary text, external actions in their own group
      const neighbour = (k, text, ok, rel) => (ok ? VH.link(text, '#/episode/' + VH.enc(id) + '/' + k, { class: 'btnlink small', rel })
        : h('span', { class: 'btnlink small dis', 'aria-disabled': 'true' }, text));
      const facts = [(total && isFinite(n) ? (n + 1) + ' of ' + total : null), s.frames + ' frames', VH.any(s.fps) + ' fps'];
      if (s.decimated_from > s.points) facts.push('plots show ' + s.points + ' of ' + s.decimated_from + ' samples');
      const rst = h('span', { class: 'small-text muted ep-status', id: 'ep-rerun-status' });
      const rbtn = h('button', { type: 'button', id: 'ep-rerun' }, 'Open in Rerun');
      rbtn.addEventListener('click', async () => {
        rst.className = 'small-text muted ep-status'; rst.textContent = 'Opening...';
        const a = await VH.action('open_rerun', { id, episode: s.episode });
        rst.className = 'small-text ep-status ' + (a.ok ? 'muted' : 'outcome-fail');
        rst.textContent = a.ok ? a.data.message : a.message;
        VH.pollJobsSoon && VH.pollJobsSoon();
      });
      page.appendChild(h('header', { class: 'ep-head' },
        h('div', { class: 'ep-id' }, neighbour(n - 1, '‹ Previous', n > 0, 'prev'), h('h1', { class: 'ep-title' }, 'Episode ' + s.episode),
          neighbour(n + 1, 'Next ›', total == null || n < total - 1, 'next')),
        h('div', { class: 'ep-actions' }, rbtn,
          // Reserved/extension point: "Replay on robot" for an episode (registered by robot.js)
          VH.slot('episode-actions', { datasetId: id, episode: s.episode }))));
      // second header row: the task, then the recording name and facts as secondary text (wraps under the task when narrow)
      page.appendChild(h('div', { class: 'ep-taskrow' }, h('div', { class: 'task', id: 'ep-task' }, s.task ? 'Task: ' + s.task : 'Task: (none recorded)'),
        h('p', { class: 'ep-sub muted' }, h('span', { class: 'ep-name' }, s.name || ('episode ' + s.episode)), ' · ' + facts.filter((x) => x).join(' · ')), rst));

      // cameras: all videos stay mounted; enlarging one only changes the grid
      const vids = [];
      const grid = h('div', { class: 'ep-videos' });
      const tiles = [];
      const focusBtns = [];
      let focused = null;
      const setFocus = (i) => {
        focused = i;
        if (i == null) { grid.removeAttribute('data-focus'); grid.removeAttribute('style'); } else { grid.setAttribute('data-focus', String(i)); grid.setAttribute('style', '--vo:' + Math.max(1, tiles.length - 1)); }
        tiles.forEach((t, k) => { if (k === i) t.setAttribute('data-focused', ''); else t.removeAttribute('data-focused'); });
        focusBtns.forEach((b, k) => {
          const name = vids[k].name, on = k === i;
          const label = on ? 'Show all cameras' : 'Enlarge ' + name;
          b.setAttribute('aria-label', label); b.setAttribute('title', label + (k < 3 ? ' (key ' + (k + 1) + ')' : ''));
          if (on) b.setAttribute('data-on', ''); else b.removeAttribute('data-on');
        });
      };
      for (const v of s.videos || []) {
        const idx = vids.length;
        const o = { name: v.name, from: v.from_s || 0, to: v.to_s, el: null, ok: false, loaded: false };
        const meta = camMeta[v.name] || {};
        const stateEl = h('span', { class: 'ep-vstate' });
        const setState = (txt) => { stateEl.textContent = txt; };
        const fbtn = h('button', { type: 'button', class: 'ep-focusbtn' });
        const well = h('div', { class: 'ep-well' });
        const tile = h('div', { class: 'ep-tile', 'data-cam': v.name }, h('div', { class: 'ep-tilehead' }, h('span', { class: 'ep-cam' }, v.name), stateEl, fbtn), well);
        fbtn.addEventListener('click', () => setFocus(focused === idx ? null : idx));
        if (!v.exists) {
          setState('File missing');
          well.appendChild(h('div', { class: 'vmsg' }, 'The video file for ' + v.name + ' is missing on disk.'));
        } else {
          const el = h('video', { preload: 'metadata', playsinline: '', muted: true });
          el.muted = true;
          o.el = el; o.ok = true;
          setState('Loading...');
          const fail = (why) => {
            if (!o.ok) return;
            o.ok = false;
            setState('Cannot be shown');
            if (el.parentNode) el.parentNode.removeChild(el);
            well.appendChild(h('div', { class: 'vmsg' }, codecMessage(v.name, meta.codec, why)));
          };
          el.addEventListener('error', () => fail(el.error && el.error.message ? el.error.message : ''));
          el.addEventListener('loadedmetadata', () => { if (el.videoWidth === 0) fail('no decodable picture'); else { try { el.currentTime = o.from + 0.5 / fps; } catch (e) { /* ignore */ } } });
          el.addEventListener('loadeddata', () => { if (o.ok) { o.loaded = true; setState(''); } });          // a decoded first frame ends "loading"
          el.addEventListener('waiting', () => { if (o.ok && o.loaded) setState('Buffering...'); });
          for (const ev of ['playing', 'seeked', 'canplay']) el.addEventListener(ev, () => { if (o.ok && o.loaded) setState(''); });
          el.src = VH.mediaUrl('dataset_video', { id, episode: s.episode, key: v.name });
          well.appendChild(el);
        }
        vids.push(o); tiles.push(tile); focusBtns.push(fbtn);
        grid.appendChild(tile);
      }
      grid.setAttribute('data-n', String(Math.min(4, vids.length)));
      focusBtns.forEach((b) => { b.hidden = vids.length < 2; });
      setFocus(null);
      page.appendChild(vids.length ? h('section', { class: 'ep-cams', 'aria-label': 'Cameras' }, grid) : VH.notice('This episode has no camera videos.'));

      // transport: controls, then the shared time scrubber
      const tl = makeTimeline(vids, duration, fps, s.frames);
      const lastFrame = tl.lastFrame;
      const timeEl = h('span', { class: 'time', id: 'ep-time' });
      const scrub = h('input', { type: 'range', class: 'scrub', id: 'ep-scrub', min: '0', max: String(duration), step: String(1 / fps), value: '0', 'aria-label': 'timeline' });
      scrub.addEventListener('input', () => tl.seek(parseFloat(scrub.value)));
      let scrubDown = false;
      scrub.addEventListener('pointerdown', () => { scrubDown = true; });
      for (const ev of ['pointerup', 'pointercancel', 'blur']) scrub.addEventListener(ev, () => { scrubDown = false; });
      const playBtn = h('button', { type: 'button', class: 'primary ep-playbtn', id: 'ep-play', 'data-playing': '0' }, 'Play');
      playBtn.addEventListener('click', () => tl.toggle());
      const speed = h('select', { id: 'ep-speed', 'aria-label': 'speed' }, [0.25, 0.5, 1, 1.5, 2].map((x) => h('option', { value: String(x) }, x + 'x')));
      speed.value = '1';
      speed.addEventListener('change', () => tl.setSpeed(parseFloat(speed.value)));
      const ctlRow = h('div', { class: 'ep-ctl' },
        h('button', { type: 'button', class: 'small ep-iconbtn ep-back', id: 'ep-back', title: 'One frame back', 'aria-label': 'One frame back', onclick: () => tl.step(-1) }), playBtn,
        h('button', { type: 'button', class: 'small ep-iconbtn ep-fwd', id: 'ep-fwd', title: 'One frame forward', 'aria-label': 'One frame forward', onclick: () => tl.step(1) }),
        timeEl, h('label', { class: 'ep-speed' }, 'Speed ', speed));
      const ruler = h('div', { class: 'ep-ruler', 'aria-hidden': 'true' });
      const band = h('div', { class: 'ep-band', hidden: true, 'aria-hidden': 'true' });
      const viewTxt = h('span', { class: 'ep-viewtxt', id: 'ep-viewtxt', hidden: true });
      const scrubRow = h('div', { class: 'ep-cols ep-scrubrow' }, h('div', { class: 'ep-scrubcol' }, h('div', { class: 'ep-track' }, band, scrub), ruler));

      // joint plots, one per arm that moves
      const plots = [];
      const unitState = { deg: true, state: true, action: true, joints: [true, true, true, true, true, true] };
      const armNames = Object.keys(s.arms || {});
      const idleArms = [];
      function armMoves(a) {
        for (const kind of ['state', 'action']) for (const row of a[kind] || []) for (const v of row || []) if (Math.abs(v) > 1e-9) return true;
        return false;
      }
      const num = (v) => typeof v === 'number' && isFinite(v);
      const jname = (arm, j) => (arm.joint_names && arm.joint_names[j]) || ('joint' + (j + 1));
      function seriesFor(arm) {
        const f = unitState.deg ? 180 / Math.PI : 1;
        const col = (rows, j) => rows.map((r) => (r && num(r[j]) ? r[j] * f : null));          // a missing component stays a gap (null * f would be 0)
        const out = [];
        for (let j = 0; j < 6; j++) if ((arm.state || []).length) out.push({ name: jname(arm, j) + ' state', color: VH.JOINT_COLORS[j], x: s.t, y: col(arm.state, j), width: 1.75, visible: unitState.joints[j] && unitState.state });
        for (let j = 0; j < 6; j++) if ((arm.action || []).length) out.push({ name: jname(arm, j) + ' action', color: VH.JOINT_COLORS[j], dash: true, x: s.t, y: col(arm.action, j), width: 1.5, visible: unitState.joints[j] && unitState.action });
        return out;
      }
      const arms = [];
      for (const an of armNames) {
        if (!armMoves(s.arms[an]) && an !== s.active_arm) { idleArms.push(an); continue; }
        arms.push(an);
      }

      // one visible time range [dom0, dom1] for every plot and the ruler; the scrubber keeps the whole episode and shows the window as a band
      let dom = [0, duration];
      const minSpan = Math.min(duration, 10 / fps);
      const margins = (rem) => ({ l: 4.5 * rem, r: 1 * rem, t: 0.5 * rem, b: 1.7 * rem });
      const zoomed = () => duration > 0 && (dom[1] - dom[0]) < duration - 1e-9;
      let rulerPending = false;
      function drawRuler() {                       // ticks of the whole episode, under the scrubber and in the same 4.5rem / 1rem insets as the plots
        rulerPending = false;
        let rem = 16;
        try { rem = parseFloat(getComputedStyle(document.documentElement).fontSize) || 16; } catch (e) { /* no DOM style */ }
        const tk = VH.niceTicks(0, duration, 5 * rem, Math.max(100, ruler.clientWidth || 600) - 5.5 * rem);
        const dec = tk.step >= 1 ? 0 : Math.min(6, Math.ceil(-Math.log10(tk.step)));
        VH.clear(ruler);
        for (const v of tk.ticks) {
          const tick = h('span', { class: 'ep-tick' }, v.toFixed(dec));
          tick.style.left = 'calc(4.5rem + (100% - 5.5rem) * ' + (v / duration) + ')';
          ruler.appendChild(tick);
        }
      }
      const rulerSoon = () => { if (!rulerPending) { rulerPending = true; later(drawRuler); } };
      const fitBtn = h('button', { type: 'button', class: 'small', id: 'ep-fit', disabled: true, title: 'Show the whole episode (double-click a plot)' }, 'Fit');
      function applyDomain(lo, hi) {
        if (!(duration > 0)) return;
        dom = [lo, hi];
        if (hoverT != null) inspect(null);                          // the preview of the old window is gone: the next mouse move sets a new one inside the new window
        for (const p of plots) p.ctl.setDomain(lo, hi);
        band.hidden = !zoomed();
        band.style.left = (lo / duration * 100) + '%'; band.style.width = ((hi - lo) / duration * 100) + '%';
        fitBtn.disabled = !zoomed();
        viewTxt.textContent = 'view ' + lo.toFixed(2) + ' - ' + hi.toFixed(2) + ' s';
        viewTxt.hidden = !zoomed();
      }
      fitBtn.addEventListener('click', () => applyDomain(0, duration));
      // keep the playhead inside the window: playback pages along, a seek centres
      function follow(t, playing) {
        if (!zoomed() || (t >= dom[0] && t <= dom[1])) return;
        const span = dom[1] - dom[0];
        const lo = Math.max(0, Math.min(duration - span, playing ? (t > dom[1] ? t - 0.1 * span : t - 0.9 * span) : t - span / 2));
        applyDomain(lo, lo + span);
      }

      // readout: six joints x state / action at the hovered time (Preview) or the playhead (Playback); hover never seeks
      let hoverT = null;
      const fmtV = (v) => (num(v) ? (unitState.deg ? (v * 180 / Math.PI).toFixed(1) : v.toFixed(2)) : '—');
      const updateReadouts = () => {
        const x = hoverT != null ? hoverT : tl.t;
        for (const p of plots) {
          const arm = s.arms[p.arm], i = VH.nearestIndex(s.t || [], x);
          p.when.textContent = (hoverT != null ? 'Preview ' : 'Playback ') + x.toFixed(2) + ' s';
          for (let j = 0; j < 6; j++) {
            const st = i >= 0 && (arm.state || [])[i], ac = i >= 0 && (arm.action || [])[i];
            p.cells[j][0].textContent = fmtV(st ? st[j] : null); p.cells[j][1].textContent = fmtV(ac ? ac[j] : null);
          }
        }
      };
      let roPending = false;
      const readoutSoon = () => { if (!roPending) { roPending = true; later(() => { roPending = false; updateReadouts(); }); } };
      const inspect = (x) => { hoverT = x; for (const p of plots) p.ctl.setHover(x); readoutSoon(); };

      // legend: native toggles drawn as line keys
      const togs = [];
      const redrawAll = () => {
        for (const p of plots) p.ctl.setSeries(seriesFor(s.arms[p.arm]));
        restore.hidden = unitState.joints.some((x) => x) && (unitState.state || unitState.action);
        readoutSoon();
      };
      const tog = (text, full, color, dash, get, set) => {
        const cb = h('input', { type: 'checkbox', checked: get(), 'aria-label': full });
        cb.addEventListener('change', () => { set(cb.checked); redrawAll(); });
        const key = h('span', { class: 'ep-key' + (dash ? ' dash' : ''), 'aria-hidden': 'true' });
        if (color) key.style.color = color;
        const lab = h('label', { class: 'ep-tog', title: full }, cb, key, h('span', null, text));
        togs.push({ cb, get });
        return lab;
      };
      const jointTogs = [0, 1, 2, 3, 4, 5].map((j) => tog('J' + (j + 1), arms.length ? jname(s.arms[arms[0]], j) : 'joint' + (j + 1), VH.JOINT_COLORS[j], false, () => unitState.joints[j], (v) => { unitState.joints[j] = v; }));
      const restore = h('button', { type: 'button', class: 'small', id: 'ep-restore', hidden: true }, 'Restore all');
      restore.addEventListener('click', () => {
        unitState.state = true; unitState.action = true; unitState.joints = [true, true, true, true, true, true];
        for (const t of togs) t.cb.checked = true;
        redrawAll();
      });
      // a neutral button that shows the unit in use; the click switches
      const unitBtn = h('button', { type: 'button', class: 'small', id: 'ep-unit', 'aria-label': 'Angle unit: degrees. Switch to radians', title: 'Switch the unit' }, 'degrees');
      unitBtn.addEventListener('click', () => {
        unitState.deg = !unitState.deg;
        unitBtn.setAttribute('aria-label', 'Angle unit: ' + (unitState.deg ? 'degrees. Switch to radians' : 'radians. Switch to degrees'));
        unitBtn.textContent = unitState.deg ? 'degrees' : 'radians';
        redrawAll();
      });
      const helpRows = [['Space', 'Play or pause'], ['← →', 'One frame back or forward'], ['Home End', 'First or last frame'], ['1 2 3', 'Enlarge that camera; again for equal views'],
        ['Ctrl+wheel', 'Zoom the plots at the pointer (also a pinch)'], ['Shift+wheel', 'Pan the zoomed plots (also Shift+drag)'], ['Double-click', 'Show the whole episode (also Fit)'],
        ['Click, drag', 'Move the videos to that time in a plot; hovering only previews'], ['Esc', 'Equal camera views; close this list']];
      const helpSum = h('summary', { class: 'small', title: 'Keyboard and mouse shortcuts' }, 'Shortcuts');
      const help = h('details', { class: 'ep-help', id: 'ep-help' }, helpSum,
        h('dl', { class: 'ep-helpbox' }, helpRows.map(([k, d]) => [h('dt', null, h('kbd', null, k)), h('dd', null, d)])));
      const legend = h('div', { class: 'ep-legend' }, h('span', { class: 'ep-lg-title' }, 'Joints'),
        tog('State', 'State (solid line)', null, false, () => unitState.state, (v) => { unitState.state = v; }),
        tog('Action', 'Action (dashed line)', null, true, () => unitState.action, (v) => { unitState.action = v; }),
        h('span', { class: 'ep-lg-sep', 'aria-hidden': 'true' }), jointTogs, restore, h('span', { class: 'ep-lg-fill' }), viewTxt, unitBtn, fitBtn, help);

      // arms
      const armBox = h('div', { class: 'ep-arms' });
      for (const an of arms) {
        const arm = s.arms[an];
        const when = h('span', { class: 'ep-when' });
        // readout cells in grid order: a header row (Joint, State, Action), then one row per joint; the narrow layout flows the same cells by column
        const cells = [0, 1, 2, 3, 4, 5].map(() => [h('span', { class: 'ro-v', role: 'cell' }), h('span', { class: 'ro-v', role: 'cell' })]);
        const row = (kids) => h('div', { class: 'ro-row', role: 'row' }, kids);
        const table = h('div', { class: 'ep-readout', role: 'table', 'aria-label': an + ' values at the cursor' },
          row([h('span', { class: 'ro-h', role: 'columnheader' }, 'Joint'), h('span', { class: 'ro-h num', role: 'columnheader' }, 'State'), h('span', { class: 'ro-h num', role: 'columnheader' }, 'Action')]),
          cells.map((c, j) => { const sw = h('span', { class: 'ep-key', 'aria-hidden': 'true' }); sw.style.color = VH.JOINT_COLORS[j]; return row([h('span', { class: 'ro-j', role: 'rowheader', title: jname(arm, j) }, sw, 'J' + (j + 1)), c]); }));
        const ctl = VH.linePlot({
          instrument: true, heightCss: 'clamp(14rem, 30vh, 26rem)', height: 240, xLabel: 'time (s)', yLabel: 'joint angle', series: seriesFor(arm), cursor: true,
          margins, xMin: dom[0], xMax: dom[1], onCursor: (x) => { hoverT = null; tl.seek(x); for (const p of plots) p.ctl.setHover(null); }, onInspect: inspect,
          zoom: { min: 0, max: duration, minSpan, onChange: applyDomain },
        });
        const rec = { arm: an, ctl, when, cells };
        plots.push(rec);
        armBox.appendChild(h('section', { class: 'ep-arm', 'aria-label': an }, h('div', { class: 'ep-armhead' }, h('h3', null, an), when),
          h('div', { class: 'ep-cols' }, ctl.el, h('div', { class: 'ep-rocol' }, table))));
      }
      if (!arms.length) armBox.appendChild(VH.empty('No joint data in this episode.'));
      if (idleArms.length) armBox.appendChild(h('p', { class: 'muted small-text' }, idleArms.join(', ') + ': all zero in this episode (not used), not plotted.'));
      page.appendChild(h('section', { class: 'ep-ws', 'aria-label': 'Playback and joint plots' }, ctlRow, scrubRow, arms.length ? legend : null, armBox));

      // time text and thumb on every tick (also on the first paint and at the end: the frame is clamped to the last one)
      const showTime = (t, fr) => {
        timeEl.textContent = t.toFixed(2) + ' s / ' + duration.toFixed(2) + ' s  (frame ' + fr + ' / ' + lastFrame + ')';
      };
      tl.onTick((t, playing, f) => {
        showTime(t, f);
        if (!scrubDown) scrub.value = String(t);
        playBtn.textContent = playing ? 'Pause' : 'Play';
        playBtn.setAttribute('data-playing', playing ? '1' : '0');
        follow(t, playing);
        for (const p of plots) p.ctl.setCursor(t);
        readoutSoon();
      });
      showTime(0, 0);
      for (const p of plots) p.ctl.setCursor(0);
      updateReadouts();
      applyDomain(0, duration);
      drawRuler();
      let rro = null;
      if (typeof ResizeObserver === 'function') { rro = new ResizeObserver(() => rulerSoon()); rro.observe(ruler); }

      // keyboard: only for this page, never while the key belongs to a control, a dialog or an input method
      const blocked = (ev) => {
        const t = ev.target || {}, tag = String(t.tagName || '').toUpperCase();
        const type = String(t.type || (t.getAttribute && t.getAttribute('type')) || '').toLowerCase();
        if (t.isContentEditable || tag === 'TEXTAREA' || tag === 'SELECT') return true;
        if (typeof t.closest === 'function' && t.closest('dialog, [role="dialog"], [contenteditable="true"]')) return true;
        if (tag === 'INPUT') {
          if (type === 'range') return ['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'End', 'PageUp', 'PageDown'].includes(ev.key);
          if (type === 'checkbox' || type === 'radio' || type === 'button') return ev.key === ' ' || ev.key === 'Enter';
          return true;
        }
        if (tag === 'BUTTON' || tag === 'A' || tag === 'SUMMARY' || (typeof t.closest === 'function' && t.closest('button, a, summary'))) return ev.key === ' ' || ev.key === 'Enter';      // Space / Enter act as that control's click; arrows, Home/End and 1-3 are not used by a button
        return false;
      };
      const onKey = (ev) => {
        if (ev.defaultPrevented || ev.ctrlKey || ev.metaKey || ev.altKey || ev.shiftKey || ev.isComposing || ev.keyCode === 229) return;
        const k = ev.key;
        if (k === 'Escape') {
          if (typeof (ev.target || {}).closest === 'function' && ev.target.closest('dialog, [role="dialog"]')) return;
          if (help.open) { help.open = false; helpSum.focus(); }
          if (focused != null) setFocus(null);
          return;
        }
        if (blocked(ev)) return;
        const cam = k === '1' || k === '2' || k === '3' ? parseInt(k, 10) - 1 : -1;
        if (k === ' ' || k === 'Spacebar') tl.toggle();
        else if (k === 'ArrowLeft') tl.step(-1);
        else if (k === 'ArrowRight') tl.step(1);
        else if (k === 'Home') { tl.pause(); tl.seekFrame(0); }
        else if (k === 'End') { tl.pause(); tl.seekFrame(lastFrame); }
        else if (cam >= 0 && cam < tiles.length) setFocus(focused === cam ? null : cam);
        else return;
        if (ev.preventDefault) ev.preventDefault();
      };
      document.addEventListener('keydown', onKey);
      // a hidden tab gets no animation frames, so the stop before the next episode would not run while the videos go on: pause instead
      const onHidden = () => { if (document.hidden && tl.playing) tl.pause(); };
      document.addEventListener('visibilitychange', onHidden);
      ctx.onLeave(() => document.removeEventListener('visibilitychange', onHidden));
      ctx.onLeave(() => {
        tl.pause();
        document.removeEventListener('keydown', onKey);
        if (rro) rro.disconnect();
      });

      const unsub = VH.onJobs((jobs) => {
        const j = VH.jobFor(jobs, 'open_rerun');
        if (j && j.state !== 'idle' && j.params && j.params.id === id && j.params.episode === s.episode) {
          rst.className = 'small-text ep-status ' + (j.state === 'failed' ? 'outcome-fail' : 'muted');
          rst.textContent = VH.describeJob(j) + (j.state === 'failed' && j.tail && j.tail.length ? ' | ' + j.tail.slice(-2).join(' | ') : '');
        }
      });
      ctx.onLeave(unsub);
    },
  };
})();
