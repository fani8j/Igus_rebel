/* VLA hub: "Add a model" page (#/models/add): pick a model archive from the inbox folder, look inside, copy it into the models folder, and make
   its run settings.  The backend is vla_hub/model_import.py (GET /api/model_imports, actions inspect_model_archive / import_model /
   setup_model_runs).  A server without that API answers 404: then VH.modelImportAvailable() is false and the Models page shows no button. */
(function () {
  'use strict';
  const VH = window.VH;
  const h = VH.h;
  const ID_RE = /^[A-Za-z0-9][A-Za-z0-9_.-]{1,79}$/;
  const GB = (n) => VH.bytes(n);                                       // 1024-based, with the unit that fits (KB / MB / GB)
  // local time, like every other date of the hub (the server formats those with the PC's clock); toISOString() would be UTC
  const pad2 = (n) => String(n).padStart(2, '0');
  const dateText = (epoch) => {
    if (!VH.isNum(epoch)) return VH.DASH;
    const d = new Date(epoch * 1000);
    return d.getFullYear() + '-' + pad2(d.getMonth() + 1) + '-' + pad2(d.getDate()) + ' ' + pad2(d.getHours()) + ':' + pad2(d.getMinutes());
  };

  // Is the page's API there?  (the Models page shows the button only then)
  VH.modelImportAvailable = async function () {
    const r = await VH.get('/api/model_imports');
    return !!r.ok;
  };

  function kindText(r) { return VH.variantText(r.variant) || 'unknown kind (the checkpoint does not say)'; }
  function nearestText(n) {
    if (!n) return 'No model with run settings is known at all, so there is nothing to copy them from.';
    return 'The nearest known kind is ' + n.model + ': ' + (n.differences.length ? 'the new model ' + n.differences.join('; ') : 'no difference found') + '.';
  }
  function templateLabel(t, i) {
    return t.id + (i === 0 ? ' (best match)' : '') + (t.same_delta ? '' : ' (steps spaced differently)') + (t.imported ? ' (made by Add a model)' : '');
  }

  // "Runs like" select + instruction field for a list of matching models; returns { el, get(), onChange(fn) }
  function runsLikeFields(prefix, templates, fs) {
    const sel = h('select', { id: prefix + '-runs-like', 'aria-label': 'Runs like' }, templates.map((t, i) => h('option', { value: t.id }, templateLabel(t, i))).concat([h('option', { value: '' }, 'No run settings (only list the model)')]));
    sel.value = fs.runs != null && (fs.runs === '' || templates.some((t) => t.id === fs.runs)) ? fs.runs : (templates.length ? templates[0].id : '');
    const insBox = h('div', { id: prefix + '-instruction-box' });
    const info = h('div', { class: 'muted small-text', id: prefix + '-runs-info' });
    let ins = null, listeners = [];
    const tpl = () => templates.find((t) => t.id === sel.value) || null;
    function build() {
      VH.clear(insBox); VH.clear(info);
      const t = tpl();
      ins = null;
      if (!t) { info.textContent = 'Listed only: running it needs run settings.'; info.appendChild(VH.help('The model is listed and its server can be loaded. A developer makes run settings once for each kind of model.')); return; }
      const choices = t.instruction_choices;
      if (Array.isArray(choices) && choices.length) {
        ins = h('select', { id: prefix + '-instruction', 'aria-label': 'Instruction' }, choices.map((c) => h('option', { value: c }, c)));
        ins.value = choices.includes(fs.instruction) ? fs.instruction : (choices.includes(t.instruction) ? t.instruction : choices[0]);
      } else {
        ins = h('input', { id: prefix + '-instruction', type: 'text', maxlength: '200', 'aria-label': 'Instruction', size: '60' });
        ins.value = fs.instruction != null && fs.instruction !== '' ? fs.instruction : (t.instruction || '');
      }
      ins.addEventListener('input', () => { fs.instruction = ins.value; fire(); });
      ins.addEventListener('change', () => { fs.instruction = ins.value; fire(); });
      insBox.appendChild(h('label', null, 'Instruction (the sentence the model is given) ', ins));
      const bits = ['Run settings are copied from ' + t.id + '.'];
      if (t.delta_note) bits.push('Note: ' + t.delta_note + '.');
      bits.push(t.has_script_profile ? 'The script card is set up the same way as for ' + t.id + '.' : t.id + ' has no script card, so the new model gets none.');
      info.textContent = bits.join(' ');
      info.appendChild(VH.help('Limits, cameras and speed come from ' + t.id + '; only the numbers of this model\'s own range and the instruction are new.'));
    }
    function fire() { for (const fn of listeners) fn(); }
    sel.addEventListener('change', () => { fs.runs = sel.value; fs.instruction = ''; build(); fire(); });
    build();
    return { el: h('div', null, h('label', null, 'Runs like ', sel), insBox, info), get: () => ({ runs_like: sel.value, instruction: sel.value && ins ? ins.value : '' }), onChange: (fn) => listeners.push(fn) };
  }

  // "Where to keep it": the drive only (default) or the drive plus a copy on an internal SSD.  There is no "SSD only": the drive stays the
  // reference (a copy is only used while the drive files are unchanged).  lc = the archive's local_copy options (null = feature not set up).
  function keepFields(lc, fs) {
    if (!lc || !(lc.locations || []).length) return null;
    const rows = [];
    const radio = (id, value, disabled, label, reason) => {
      const inp = h('input', { type: 'radio', name: 'import-keep', id, value, disabled: !!disabled, dataset: { keep: value } });
      inp.checked = (fs.keep || '') === value && !disabled;
      return { inp, el: h('div', { class: disabled ? 'row muted' : 'row', dataset: { keepRow: value, state: disabled ? 'unusable' : 'ok' } }, h('label', null, inp, ' ', label), reason ? h('span', { class: 'muted small-text', dataset: { keepReason: value } }, ' ' + reason) : null) };
    };
    const drive = radio('import-keep-drive', '', false, 'External drive only');
    rows.push(drive);
    for (const loc of lc.locations) {
      const free = VH.isNum(loc.free_bytes) ? ' (' + GB(loc.free_bytes) + ' free)' : '';
      if (loc.usable) rows.push(radio('import-keep-' + loc.key, loc.key, false, 'External drive and a copy on ' + loc.label + free + ': loads in about 6 minutes instead of 11'));
      else rows.push(radio('import-keep-' + loc.key, loc.key, true, 'External drive and a copy on ' + loc.label, loc.reason || 'not available'));
    }
    if (!rows.some((r) => r.inp.checked)) { drive.inp.checked = true; fs.keep = ''; }
    const listeners = [];
    for (const r of rows) r.inp.addEventListener('change', () => { if (r.inp.checked) { fs.keep = r.inp.value; for (const fn of listeners) fn(); } });
    const el = h('div', { id: 'import-keep', role: 'radiogroup', 'aria-label': 'Where to keep it' }, h('h4', null, 'Where to keep it'), rows.map((r) => r.el),
      h('p', { class: 'muted small-text', id: 'import-keep-hint' }, 'The external drive always keeps the model.', VH.help('A copy on this computer is only used while the files on the drive are unchanged, so there is no "computer only" choice. The copy starts when the import is finished.')));
    return { el, get: () => (rows.find((r) => r.inp.checked) || drive).inp.value, onChange: (fn) => listeners.push(fn) };
  }

  // "How were the training images made 640x480?": required, no default (the hub never guesses it).  Information for the operator: no model run reads it yet.
  const FIT_OPTIONS = [['crop', 'Cut the sides off (centre crop)'], ['stretch', 'Squeezed to fit (stretch)'], ['unknown', 'Not known']];
  VH.imageFitOptions = FIT_OPTIONS;
  function fitFields(fs) {
    const listeners = [];
    const rows = FIT_OPTIONS.map(([value, label]) => {
      const inp = h('input', { type: 'radio', name: 'import-fit', id: 'import-fit-' + value, value, dataset: { fit: value } });
      inp.checked = fs.fit === value;
      inp.addEventListener('change', () => { if (inp.checked) { fs.fit = value; for (const fn of listeners) fn(); } });
      return h('div', { class: 'row' }, h('label', null, inp, ' ', label));
    });
    const el = h('div', { id: 'import-fit', role: 'radiogroup', 'aria-label': 'How were the training images made 640x480?' },
      h('h4', null, 'How were the training images made 640x480?', VH.help('The live camera has to be fitted the same way as the training data: some datasets cut the sides off, others squeeze the whole image. Look at the dataset the model was trained on.')), rows);
    return { el, get: () => fs.fit || '', onChange: (fn) => listeners.push(fn) };
  }

  // the facts of a model that is not GR00T (ACT / LeRobot, DiT), read from its files when the archive was inspected
  function otherFacts(r) {
    const i = r.info || {};
    const cams = (i.cameras || []).map((c) => c.name + (c.shape ? ' (' + c.shape.join('x') + ')' : '')).join(', ');
    const folders = r.model_folders || [];
    const items = [
      ['Kind', (r.kind === 'dit' ? 'DiT' : 'LeRobot') + (r.kind === 'lerobot' && r.policy_type ? ', ' + String(r.policy_type).toUpperCase() : '')],
      ['Steps saved', folders.map((f) => f.name + ' (' + GB(f.size_bytes) + ')').join(', ') + (folders.length > 1 ? ' - all are copied' : '')],
      ['Size to copy', GB(r.total_bytes)],
      ['Cameras', cams],
      ['Takes in', VH.isNum(i.state_size) ? i.state_size + ' numbers' : null],
      ['Gives out', VH.isNum(i.action_size) ? i.action_size + ' numbers' : null],
      ['Steps at a time', VH.isNum(i.chunk_size) ? String(i.chunk_size) + (VH.isNum(i.n_action_steps) && i.n_action_steps !== i.chunk_size ? ', runs ' + i.n_action_steps + ' of them' : '') : null],
      ['Frames per second', VH.isNum(i.fps) ? String(i.fps) : null],
      ['Robot', i.robot_type],
      ['Training steps', VH.isNum(i.train_steps) ? String(i.train_steps) + (VH.isNum(i.batch_size) ? ', batch ' + i.batch_size : '') : null],
      ['Trained on', i.dataset_name],
    ];
    return VH.facts(items);
  }

  // Every import of the answer: running ones first, then the finished ones, newest first (an older server only has `job`).
  function importJobs(st) {
    const all = Array.isArray(st.jobs) ? st.jobs.slice() : (st.job ? [st.job] : []);
    const run = all.filter((j) => j.state === 'running');
    const fin = all.filter((j) => j.state !== 'running').sort((a, b) => (b.started_epoch || 0) - (a.started_epoch || 0));
    return run.concat(fin).filter((j) => j && j.params && j.params.id);
  }
  const runningJobs = (st) => importJobs(st).filter((j) => j.state === 'running');

  // ---------------------------------------------------------------------------------------------------------- step 1
  // A file that looks like a model (.tar / .tar.gz / .tgz whose name has a model hint: eef, checkpoint, gr00t, groot, flaps, model; and none of sdk, ros_, scripts, hm3d, sim) is listed first; every other archive of the
  // folder is under a fold.  The filter box narrows both lists by file name.
  const ARCHIVE_RE = /\.(tar|tar\.gz|tgz|zip)$/i;
  const SDK_RE = /sdk|ros_|scripts|hm3d|orbbec|(^|[_.-])sim([_.-]|$)|simulat|driver|firmware|toolchain|opencv|cuda/i;          // names that are not a model
  const MODEL_RE = /eef|checkpoint|gr00t|groot|flaps|model|lerobot|(^|[_.-])(act|dit|pi0|smolvla|diffusion)([_.-]|$)/i;                                                            // names that look like one
  const looksLikeModel = (name) => ARCHIVE_RE.test(String(name)) && !SDK_RE.test(String(name)) && MODEL_RE.test(String(name));
  VH.importLooksLikeModel = looksLikeModel;
  function fileTable(list, b, act) {
    return VH.dataTable({
      rows: list, sort: null,
      columns: [{ key: 'name', label: 'File', value: (f) => f.name },
        { key: 'size', label: 'Size', num: true, value: (f) => f.size_bytes, cell: (f) => GB(f.size_bytes) },
        { key: 'date', label: 'Date', value: (f) => f.mtime, cell: (f) => dateText(f.mtime) },
        { key: 'go', label: '', sortable: false, cell: (f) => h('button', { type: 'button', class: 'small', dataset: { look: f.name }, onclick: () => act.look(b.index, f.name) }, 'Inspect archive') }],
    }).el;
  }
  function pickCard(st, act, fsAll) {
    const kids = [h('h3', null, '1. Pick the file')];
    const boxes = st.inboxes || [];
    if (!boxes.length) kids.push(VH.empty('No folder is set up to look for model files (model_inbox_dirs in config/vla_hub.yaml).'));
    const filterInp = h('input', { id: 'import-filter', type: 'text', maxlength: '80', placeholder: 'Filter by file name', 'aria-label': 'Filter files by name', size: '24' });
    filterInp.value = fsAll.filter || '';
    filterInp.addEventListener('input', () => { fsAll.filter = filterInp.value; act.redraw(); });
    const flt = (fsAll.filter || '').trim().toLowerCase();
    const matches = (f) => !flt || String(f.name).toLowerCase().includes(flt);
    if (boxes.some((b) => (b.files || []).length)) kids.push(h('div', { class: 'row' }, filterInp));
    for (const b of boxes) {
      kids.push(h('p', { class: 'facts-line' }, 'Model archives in the inbox folder.'));
      kids.push(VH.fold('import-folder-' + b.index, 'Show folder', h('code', null, b.dir)));
      if (!b.exists) kids.push(VH.notice('This folder does not exist.', 'warn'));
      if (!b.files.length) {
        kids.push(h('p', { class: 'muted', id: 'import-nofiles' }, 'No model file found. Put the .tar file in the folder, then check again.'));
        continue;
      }
      const models = b.files.filter((f) => looksLikeModel(f.name) && matches(f)), others = b.files.filter((f) => !looksLikeModel(f.name) && matches(f));
      if (models.length) kids.push(fileTable(models, b, act));
      else kids.push(h('p', { class: 'muted', id: 'import-nomodels' }, flt && b.files.some((f) => looksLikeModel(f.name)) ? 'No model archive matches the filter.' : 'No file here looks like a model archive.'));
      if (others.length) {
        const where = String(b.dir || '').split('/').filter(Boolean).pop() || 'the inbox';
        kids.push(VH.fold('import-other-' + b.index, 'Other archives in ' + where + ' (' + others.length + ')', fileTable(others, b, act), { id: 'import-other-archives' }));
      }
    }
    kids.push(h('div', { class: 'row' }, h('button', { type: 'button', class: 'small', id: 'import-recheck', onclick: act.recheck }, 'Check the folder again')));
    return h('div', { class: 'card', id: 'import-step1' }, kids);
  }

  // ---------------------------------------------------------------------------------------------------------- step 2
  function insideCard(st, fsAll, act) {
    const ins = st.inspect || {};
    const kids = [h('h3', null, '2. What is inside')];
    if (ins.state === 'running') {
      kids.push(h('p', { id: 'import-looking' }, 'Looking inside ' + (ins.name || 'the file') + ' ...', VH.help('A .tar is quick; a .tar.gz has to be read to the end and can take minutes.')));
      return h('div', { class: 'card', id: 'import-step2' }, kids);
    }
    if (ins.state === 'failed') { kids.push(VH.notice(ins.message || 'The file could not be looked at.', 'bad')); return h('div', { class: 'card', id: 'import-step2' }, kids); }
    const r = ins.result;
    if (ins.state !== 'done' || !r) { kids.push(h('p', { class: 'muted' }, 'Inspect an archive above. Nothing is copied by that.')); return h('div', { class: 'card', id: 'import-step2' }, kids); }
    const a = r.archive || {};
    kids.push(h('p', { class: 'facts-line' }, 'File ', h('code', null, a.name || ins.name), ' - nothing has been copied yet.'));
    if (!r.ok) {
      kids.push(VH.notice('This file cannot be added: ' + (r.problems || []).join(' | '), 'bad'));
      return h('div', { class: 'card', id: 'import-step2' }, kids);
    }
    const other = !!r.kind && r.kind !== 'groot';
    const steps = (r.checkpoints || []).map((c) => c.step);
    if (other) kids.push(h('div', { id: 'import-other-facts' }, otherFacts(r)));
    else kids.push(VH.facts([
      ['Training steps saved', steps.join(', ') + (steps.length > 1 ? ' (all are copied)' : '')],
      ['Step taken from', (r.checkpoints || []).filter((c) => c.step_source && c.step_source !== 'folder name').map((c) => 'checkpoint (step ' + c.step + ', from ' + c.step_source + ')').join(', ')],
      ['Size to copy', GB(r.total_bytes)],
      ['Arm', VH.shortArm(r.arm)],
      ['Kind', kindText(r)],
      ['Cameras', (r.video_keys || []).join(', ')],
      ['Takes in', (r.state_keys || []).join(', ')],
      ['Gives out', (r.action_keys || []).join(', ') + (r.signature && r.signature[5] != null ? ' (' + r.signature[5] + ' steps at a time)' : '')],
      ['Trained on', r.train_dataset_name],
      ['Training steps', r.training_steps != null ? String(r.training_steps) : null],
    ]));
    if (other && r.info && r.info.args && Object.keys(r.info.args).length) {
      kids.push(VH.fold('import-dit-args', 'Settings it was trained with', VH.facts(Object.keys(r.info.args).map((k) => [k, String(r.info.args[k])])), { id: 'import-dit-args' }));
    }
    for (const e of r.extra_files || []) {
      kids.push(h('h4', null, 'From the colleague: ' + e.name));
      kids.push(e.text != null ? h('pre', { class: 'text', dataset: { extra: e.name } }, e.text) : h('p', { class: 'muted small-text' }, 'Not a text file or too large to show (' + GB(e.size_bytes) + ').'));
    }
    const sc = r.script || {};
    if (sc.included && !other) {
      kids.push(VH.notice(sc.same_as_tested === true ? 'The file brings its own gr00t_real_infer.py: it is the same file as the tested one.'
        : (sc.same_as_tested === false ? 'The file brings its own gr00t_real_infer.py: it is a different version. The hub only runs the tested version; the one in the file is kept for reference and never run.'
          : 'The file brings its own gr00t_real_infer.py; it could not be compared with the tested one. The hub only runs the tested version.'), sc.same_as_tested === true ? 'ok' : 'warn'));
    }
    // the form
    const fs = fsAll.add;
    const temps = r.templates || [];
    const nameInp = h('input', { id: 'import-name', type: 'text', maxlength: '80', 'aria-label': 'Name', size: '40' });
    nameInp.value = fs.name != null ? fs.name : (r.suggested_id || '');
    const rl = other ? null : runsLikeFields('import', temps, fs);
    const keep = other ? null : keepFields(r.local_copy, fs);
    const fit = fitFields(fs);
    const whyNot = h('p', { class: 'muted small-text', id: 'import-go-why' });
    const nameMsg = h('span', { class: 'muted small-text', id: 'import-name-msg' });
    const space = VH.isNum(r.free_bytes) && VH.isNum(r.needed_bytes) ? (r.free_bytes >= r.needed_bytes) : null;
    const goBtn = h('button', { type: 'button', class: 'primary', id: 'import-go' }, 'Add the model');
    function refresh() {
      const nm = nameInp.value;
      const okName = ID_RE.test(nm);
      nameMsg.textContent = okName ? '' : 'Use 2 to 80 letters, digits, "_", "-" or "."; start with a letter or digit.';
      const run = runningJobs(st);
      const limit = VH.isNum(st.max_parallel) ? st.max_parallel : 1;
      const same = run.find((j) => j.params.archive === (ins.name || (r.archive || {}).name));
      const full = run.length >= limit;
      goBtn.disabled = !okName || space === false || full || !!same || !fit.get();
      whyNot.textContent = same ? 'This archive is being imported already (as ' + same.params.id + ').'
        : (full ? run.length + ' imports are running: the most that may run at once is ' + limit + '.' : (!fit.get() ? 'Answer the question about the training images first.' : ''));
    }
    nameInp.addEventListener('input', () => { fs.name = nameInp.value; refresh(); });
    if (rl) rl.onChange(refresh);
    fit.onChange(refresh);
    goBtn.addEventListener('click', async () => {
      const v = rl ? rl.get() : { runs_like: '', instruction: '' };
      const body = { inbox: ins.inbox, name: ins.name, id: nameInp.value, runs_like: v.runs_like, instruction: v.instruction, image_fit: fit.get() };
      const k = keep ? keep.get() : '';
      if (k) body.local_copy = k;                                  // the field is sent only when a copy was chosen
      await act.importModel(body);
    });
    kids.push(h('h4', null, 'Add it to the models'));
    if (other) kids.push(VH.notice('This kind of model runs from its own terminal script; the hub cannot run it yet.', 'info'));
    else if (!temps.length) {
      kids.push(VH.notice('Cannot run yet: no compatible run settings.', 'info'));
      kids.push(VH.fold('import-compat', 'Compatibility details', h('p', { id: 'import-compat-text' }, 'No model of the same kind is known yet. ' + nearestText(r.nearest) + ' The model will be listed on the Models page and its server can be loaded, but running it needs a one-time setup by a developer. You can still add it.')));
    }
    kids.push(h('div', { class: 'row' }, h('label', null, 'Name ', nameInp), nameMsg));
    if (rl) kids.push(rl.el);
    if (keep) kids.push(keep.el);
    kids.push(fit.el);
    kids.push(h('p', { id: 'import-space', class: space === false ? 'notice bad' : 'muted' }, 'Free space on the drive: ' + GB(r.free_bytes) + '; needed: ' + GB(r.needed_bytes)
      + ' (' + GB(r.total_bytes) + ' of model files plus a 2 GB reserve).' + (space === false ? ' Not enough space: free some space first.' : '')));
    kids.push(h('div', { class: 'row' }, goBtn));
    kids.push(whyNot);
    if (r.target_writable === false) kids.push(VH.notice('The folder ' + r.target_folder + ' is not writable (is the drive mounted?): nothing can be added.', 'bad'));
    refresh();
    return h('div', { class: 'card', id: 'import-step2' }, kids);
  }

  // ---------------------------------------------------------------------------------------------------------- step 3
  // The copy on the internal SSD that the import started: its progress is what the Run page shows (GET /api/model_server?model=<id> -> copies).
  function localCopyBlock(j, cps, act, sfx) {
    sfx = sfx || '';
    const kids = [h('h4', null, 'Copy on this computer')];
    const cp = cps && cps.enabled ? cps : null;
    const job = cp && cp.job && cp.job.model_id === j.params.id ? cp.job : null;
    const label = (cp && cp.locations && (cp.locations.find((l) => l.key === j.params.local_copy) || {}).label) || j.params.local_copy;
    if (job && job.state === 'running') {
      const p = job.progress || {};
      const pct = VH.isNum(p.percent) ? p.percent : 0;
      const verify = p.phase === 'verify';
      kids.push(h('p', { id: 'import-lcopy-phase' + sfx }, verify ? 'Checking the copy against the drive...' : 'Copying to ' + label + '...'));
      kids.push(h('div', { class: 'bartrack', id: 'import-lcopy-bar' + sfx, role: 'progressbar', 'aria-valuemin': '0', 'aria-valuemax': '100', 'aria-valuenow': String(Math.round(pct)) }, h('div', { class: 'bar good', style: 'width: ' + Math.max(0, Math.min(100, pct)) + '%' })));
      kids.push(h('p', { id: 'import-lcopy-text' + sfx }, GB(p.done_bytes) + ' of ' + GB(p.total_bytes || job.params.total_bytes) + ' (' + pct.toFixed(0) + ' %)' + (VH.isNum(p.bytes_per_s) && p.bytes_per_s > 0 ? ', ' + (p.bytes_per_s / 1e6).toFixed(0) + ' MB/s' : '')));
      kids.push(h('div', { class: 'row' }, h('button', { type: 'button', id: 'import-lcopy-cancel' + sfx, onclick: act.cancelCopy }, 'Cancel copy')));
    } else if (job && job.state === 'done') {
      kids.push(VH.notice('The copy on ' + label + ' is ready: this model loads from it.', 'ok'));
    } else if (job && job.state === 'failed') {
      kids.push(VH.notice('The copy on ' + label + ' did not finish: ' + (job.error || job.message || 'unknown reason') + '. The model is on the drive; start the copy again on its Run page.', 'bad'));
    } else if (job && job.state === 'cancelled') {
      kids.push(VH.notice('The copy on ' + label + ' was cancelled; the half-made files were removed. The model is on the drive.', 'warn'));
    } else if (!cp) {
      kids.push(h('p', { class: 'muted small-text', id: 'import-lcopy-unknown' + sfx }, 'The state of the copy is not known right now.'));
    } else {
      kids.push(h('p', { class: 'muted small-text', id: 'import-lcopy-none' + sfx }, 'No copy is running.'));
    }
    kids.push(h('p', null, VH.link('Open the Run page of ' + j.params.id, '#/robot?model=' + VH.enc(j.params.id), { id: 'import-lcopy-link' + sfx }), ' (the copy, its state and Remove are there).'));
    return h('div', { id: 'import-lcopy' + sfx, dataset: { state: job ? job.state : 'unknown' } }, kids);
  }

  // One card per import.  The first keeps the element ids of the single-import page (import-step3, import-bar, import-cancel ...); the others
  // carry the model id as a suffix.  Every card has data-import-id.
  function copyCard(st, act, cps, j, first) {
    const sfx = first ? '' : '-' + j.params.id;
    const kids = [h('h3', null, '3. Copying: ' + j.params.id)];
    const p = j.progress || {};
    const pct = VH.isNum(p.percent) ? p.percent : 0;
    if (j.state === 'running') {
      kids.push(h('div', { class: 'bartrack', id: 'import-bar' + sfx, role: 'progressbar', 'aria-valuemin': '0', 'aria-valuemax': '100', 'aria-valuenow': String(Math.round(pct)) }, h('div', { class: 'bar good', style: 'width: ' + Math.max(0, Math.min(100, pct)) + '%' })));
      kids.push(h('p', { id: 'import-progress-text' + sfx }, GB(p.done_bytes) + ' of ' + GB(p.total_bytes || j.params.total_bytes) + ' (' + pct.toFixed(0) + ' %)'));
      kids.push(h('p', { class: 'muted small-text' }, 'Cancel removes the half-copied folder.', VH.help('The copy runs at low priority so the rest of the PC stays usable. Nothing that was there before is touched.')));
      kids.push(h('div', { class: 'row' }, h('button', { type: 'button', id: 'import-cancel' + sfx, dataset: { cancelImport: j.params.id }, onclick: () => act.cancel(j.params.id) }, 'Cancel')));
    } else if (j.state === 'done') {
      kids.push(VH.notice('Done: ' + (j.message || 'the model was added').replace(/\.$/, '') + '.', 'ok'));
      kids.push(h('p', null, VH.modelLink(j.params.id, 'Open the page of ' + j.params.id)));
      if (j.params.local_copy) kids.push(localCopyBlock(j, cps, act, sfx));
      else if (st.local_copies && (j.params.kind || 'groot') === 'groot') kids.push(h('p', { id: 'import-keep-copy' + sfx }, VH.link('Keep a copy on this computer', '#/robot?model=' + VH.enc(j.params.id), { id: 'import-keep-copy-link' + sfx }), ' (loads in about 6 minutes instead of 11; nothing is copied until you click there).'));
      kids.push(h('p', { class: 'muted', id: 'import-delete-note' + sfx }, 'The file ' + (j.params.archive || '') + ' in the folder it came from is not needed any more and can be deleted by hand; the hub never deletes it.'));
    } else if (j.state === 'cancelled') {
      kids.push(VH.notice('Cancelled: the half-copied folder was removed and nothing was added.', 'warn'));
    } else if (/^The model is in the models folder/.test(j.message || '')) {
      kids.push(VH.notice('The model was copied and is listed, but not everything could be set up. ' + j.message, 'warn'));
      if (j.params.local_copy) kids.push(localCopyBlock(j, cps, act, sfx));
      kids.push(h('p', { class: 'muted small-text' }, 'The model has no run settings yet: use "Already on the drive, without run settings" below to make them once the problem is fixed.'));
    } else {
      kids.push(VH.notice('The copy did not finish: ' + (j.message || 'unknown reason'), 'bad'));
      if (p.done_bytes != null) kids.push(h('p', { class: 'muted small-text' }, 'It stopped after ' + GB(p.done_bytes) + '. A half-copied folder is removed; check the Models page for what is listed.'));
    }
    return h('div', { class: 'card', id: 'import-step3' + sfx, dataset: { state: j.state, importId: j.params.id } }, kids);
  }

  // ------------------------------------------------------------------------------------------ models that are already there
  function withoutCard(st, fsAll, act) {
    const list = st.without_settings || [];
    const kids = [h('h3', null, 'Already on the drive, without run settings')];
    if (!list.length) { kids.push(h('p', { class: 'muted', id: 'import-none-without' }, 'Every GR00T model on the drive has run settings.')); return h('div', { class: 'card', id: 'import-without' }, kids); }
    kids.push(h('p', { class: 'muted' }, 'No run settings yet. Pick the model each one runs like.', VH.help('These models are in the models folder but cannot be run from the Robot page until they have run settings.')));
    for (const x of list) {
      const fs = (fsAll.without[x.id] = fsAll.without[x.id] || {});
      const prefix = 'without-' + x.id;
      const box = h('div', { class: 'card', dataset: { without: x.id } });
      box.appendChild(h('p', null, VH.modelLink(x.id), ' ', VH.variantChip(x.variant), ' ', h('span', { class: 'muted' }, VH.shortArm(x.arm) + ' arm, ' + GB(x.size_bytes))));
      if (!(x.templates || []).length) {
        box.appendChild(VH.notice('Cannot run yet: no compatible run settings.', 'info'));
        box.appendChild(VH.fold('import-compat-' + x.id, 'Compatibility details', h('p', null, 'No model of the same kind has run settings. ' + nearestText(x.nearest) + ' A developer has to set this kind up once.')));
      } else {
        const rl = runsLikeFields(prefix, x.templates, fs);
        const go = h('button', { type: 'button', class: 'primary', id: prefix + '-go', dataset: { setup: x.id } }, 'Make run settings');
        const refresh = () => { go.disabled = !rl.get().runs_like || runningJobs(st).length > 0; };
        rl.onChange(refresh); refresh();
        go.addEventListener('click', async () => { const v = rl.get(); await act.setup(x.id, v.runs_like, v.instruction); });
        box.appendChild(rl.el);
        box.appendChild(h('div', { class: 'row' }, go));
      }
      kids.push(box);
    }
    return h('div', { class: 'card', id: 'import-without' }, kids);
  }

  // ---------------------------------------------------------------------------------------------------------- the page
  VH.pages.modelAdd = {
    async render(ctx) {
      const view = ctx.view;
      view.appendChild(VH.loadingBox('Loading...'));
      const fsAll = { add: {}, without: {} };
      let timer = null, lastKey = null, msg = null, cpsById = {}, lastR = null;
      const doneSeen = new Set();
      const stopTimer = () => { if (timer != null) { clearTimeout(timer); timer = null; } };
      ctx.onLeave(stopTimer);
      async function load() {
        const r = await VH.get('/api/model_imports');
        if (ctx.gone) return;
        cpsById = {};
        for (const j of r.ok ? importJobs(r.data) : []) {
          if (j.params.local_copy && j.state !== 'cancelled' && j.state !== 'running') {      // the copy an import started
            const sr = await VH.get('/api/model_server', { model: j.params.id });
            if (ctx.gone) return;
            cpsById[j.params.id] = sr.ok && sr.data ? sr.data.copies || null : null;
          }
        }
        draw(r);
      }
      const act = {
        redraw: () => { if (lastR) draw(lastR); },                    // the filter box changed: draw the page again from the last answer
        recheck: () => { VH.invalidate(); load(); },
        async look(inbox, name) {
          const key = inbox + '/' + name;
          if (key !== lastKey) { fsAll.add = {}; lastKey = key; }
          msg = null;
          const r = await VH.action('inspect_model_archive', { inbox, name });
          if (!r.ok) msg = { text: r.message, cls: 'bad' };
          await load();
        },
        async importModel(body) {
          msg = null;
          const r = await VH.action('import_model', body);
          msg = r.ok ? { text: r.data.message, cls: 'ok' } : { text: r.message, cls: 'bad' };
          VH.pollJobsSoon && VH.pollJobsSoon();
          await load();
        },
        async setup(id, runsLike, instruction) {
          msg = null;
          const r = await VH.action('setup_model_runs', { id, runs_like: runsLike, instruction });
          msg = r.ok ? { text: r.data.message, cls: 'ok' } : { text: r.message, cls: 'bad' };
          VH.invalidate();
          await load();
        },
        async cancelCopy() {
          const r = await VH.action('cancel_model_copy', {});
          msg = r.ok ? { text: r.data.message, cls: 'warn' } : { text: r.message, cls: 'bad' };
          await load();
        },
        async cancel(id) {
          const r = await VH.action('cancel_job', id ? { kind: 'model_import', id } : { kind: 'model_import' });
          msg = r.ok ? { text: 'Cancelling ...', cls: 'warn' } : { text: r.message, cls: 'bad' };
          await load();
        },
      };
      function draw(r) {
        stopTimer();
        lastR = r;
        const ae = typeof document !== 'undefined' ? document.activeElement : null;          // the filter box keeps its focus and caret over a redraw
        const refocus = ae && ae.id === 'import-filter' ? { pos: ae.selectionStart } : null;
        VH.clear(view);
        view.appendChild(h('p', null, VH.link('← Models', '#/models')));
        view.appendChild(h('div', { class: 'pagehead' }, h('div', null, h('h1', null, 'Add a model'),
          h('p', { class: 'facts-line' }, 'Inspect a model archive, then add it. Nothing moves.', VH.help('The hub copies the model into its models folder and makes its run settings. Nothing is started.')))));
        if (!r.ok) { view.appendChild(VH.errorBox(r, 'Add a model')); return; }
        const st = r.data;
        for (const l of st.leftovers || []) view.appendChild(VH.notice('A copy that was interrupted left the folder ' + l + ' in the models folder. Nothing deletes it; remove it by hand when no copy is running.', 'warn'));
        if (st.writable === false) view.appendChild(VH.notice('The models folder ' + st.models_folder + ' is not writable (is the drive mounted?): nothing can be added.', 'bad'));
        if (msg) view.appendChild(VH.notice(msg.text, msg.cls));
        const jobs = importJobs(st);
        let changed = false;
        for (const j of jobs) if (j.state === 'done' && j.started_epoch && !doneSeen.has(j.params.id + '@' + j.started_epoch)) { doneSeen.add(j.params.id + '@' + j.started_epoch); changed = true; }
        if (changed) VH.invalidate();                                  // the model list changed
        jobs.forEach((j, i) => view.appendChild(copyCard(st, act, cpsById[j.params.id] || null, j, i === 0)));          // the running copies first: they are what the operator waits for
        view.appendChild(pickCard(st, act, fsAll));
        view.appendChild(insideCard(st, fsAll, act));
        view.appendChild(withoutCard(st, fsAll, act));
        const busy = runningJobs(st).length > 0 || (st.inspect && st.inspect.state === 'running');
        const copying = Object.values(cpsById).some((c) => c && c.job && c.job.state === 'running');
        if (busy || copying) timer = setTimeout(load, copying && !busy ? 2000 : 1500);
        if (refocus) {
          const f = document.getElementById('import-filter');
          if (f && f.focus) { f.focus(); try { if (refocus.pos != null) f.setSelectionRange(refocus.pos, refocus.pos); } catch (e) { /* no caret to restore */ } }
        }
      }
      await load();
    },
  };
})();
