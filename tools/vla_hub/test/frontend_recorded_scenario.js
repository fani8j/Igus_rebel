// Scenario for test_frontend_recorded.py (run through frontend_smoke.js with fixture key "scenario"): the Runs page of recorded terminal runs (Trial column, session
// filter), the run page of a run with a recorder folder and trial label, and of a recorder-only ACT run.  The API answers come from a real catalog over a fake tree.
module.exports = async (H) => { try { return await run(H); } catch (e) { process.stderr.write('SCENARIO ERROR ' + (e && e.stack || e) + '\n'); throw e; } };
async function run(H) {
  const { byId, find, text, go, settle, posts } = H;
  const R = {};
  const heads = (root) => find(root, (x) => x.tagName === 'TH' && !x.hidden).map(text);
  const bodyRows = (root) => (find(root, (x) => x.tagName === 'TBODY')[0] || { children: [] }).children;
  const rowOf = (root, id) => find(root, (x) => x.tagName === 'TR').filter((tr) => find(tr, (a) => a.tagName === 'A' && a.attrs.href === '#/run/' + encodeURIComponent(id)).length)[0];
  const PAIRED = 'real_infer_20261203_232030', ACT = 'front_20261127_193711';

  // ---- the list
  let root = await go('#/runs');
  R.heads = heads(root);
  R.sessionOptions = find(byId(root, 'f-session'), (x) => x.tagName === 'OPTION').map((o) => (o.value !== undefined ? o.value : o.attrs.value));
  R.pairedRow = text(rowOf(root, PAIRED));
  R.pairedOutcomeTitle = (() => { const e = find(rowOf(root, PAIRED), (x) => x.tagName === 'SELECT')[0]; return e.title !== undefined ? e.title : e.attrs.title; })();
  R.actRow = text(rowOf(root, ACT));
  R.unsafeChips = find(rowOf(root, PAIRED), (x) => /\bchip\b/.test(x.className) && /warn/.test(x.className)).map(text);
  const sel = byId(root, 'f-session');
  sel.value = 's2'; sel.fire('change'); await settle();
  R.filterS2 = bodyRows(root).map((tr) => text(tr).slice(0, 40)).length;
  R.filterS2Ids = find(root, (x) => x.tagName === 'A' && /^#\/run\//.test(x.attrs.href || '')).map((a) => decodeURIComponent(a.attrs.href.slice(6)));
  sel.value = 's1'; sel.fire('change'); await settle();
  R.filterS1 = find(root, (x) => x.tagName === 'A' && /^#\/run\//.test(x.attrs.href || '')).map((a) => decodeURIComponent(a.attrs.href.slice(6))).sort();
  sel.value = ''; sel.fire('change'); await settle();
  byId(root, 'f-text'); // the text filter still exists
  const outSel = byId(root, 'f-outcome'); outSel.value = 'partial'; outSel.fire('change'); await settle();
  R.filterPartial = find(root, (x) => x.tagName === 'A' && /^#\/run\//.test(x.attrs.href || '')).map((a) => decodeURIComponent(a.attrs.href.slice(6))).sort();
  outSel.value = ''; outSel.fire('change'); await settle();

  // ---- the run page with recorder media and a trial label
  root = await go('#/run/' + encodeURIComponent(PAIRED)); await settle();
  R.h1 = text(find(root, (x) => x.tagName === 'H1')[0]);
  R.source = text(byId(root, 'run-outcome-source'));
  R.trial = text(byId(root, 'run-trial'));
  R.trialUnsafe = !!byId(root, 'run-trial-unsafe');
  const ov = byId(root, 'rec-overview');
  R.overviewSrc = ov && ov.src !== undefined ? ov.src : (ov && ov.attrs.src);
  R.cams = find(byId(root, 'rec-cam'), (x) => x.tagName === 'OPTION').map((o) => (o.value !== undefined ? o.value : o.attrs.value));
  R.video = find(byId(root, 'rec-player'), (x) => x.tagName === 'VIDEO').map((v) => v.src !== undefined ? v.src : v.attrs.src);
  byId(root, 'rec-cam').value = 'wrist_left.mp4'; byId(root, 'rec-cam').fire('change'); await settle();
  R.video2 = find(byId(root, 'rec-player'), (x) => x.tagName === 'VIDEO').map((v) => v.src !== undefined ? v.src : v.attrs.src);
  R.events = text(byId(root, 'rec-events'));
  R.recorder = text(byId(root, 'run-recorder'));
  // the notes Save of a run whose outcome comes from the trial label does not write the outcome
  byId(root, 'run-notes').value = 'checked'; byId(root, 'run-notes').fire('input');
  let n = posts.length;
  byId(root, 'run-save').fire('click'); await settle();
  R.savePost = posts.slice(n).map((q) => q.body);
  // choosing an outcome rates the run in the hub; a later notes Save then sends it too
  byId(root, 'run-outcome').value = 'fail'; byId(root, 'run-outcome').fire('change'); await settle();
  n = posts.length;
  byId(root, 'run-save').fire('click'); await settle();
  R.savePost2 = posts.slice(n).map((q) => q.body);
  R.source2 = text(byId(root, 'run-outcome-source'));

  // ---- a recorder-only ACT run: no trial card, the folder shown, the attention video among the cameras
  root = await go('#/run/' + encodeURIComponent(ACT)); await settle();
  R.actH1 = text(find(root, (x) => x.tagName === 'H1')[0]);
  R.actTrial = !!byId(root, 'run-trial');
  R.actCams = find(byId(root, 'rec-cam'), (x) => x.tagName === 'OPTION').map((o) => (o.value !== undefined ? o.value : o.attrs.value));
  R.actPlots = find(byId(root, 'rec-plots'), (x) => x.tagName === 'IMG').map((i) => i.src !== undefined ? i.src : i.attrs.src);
  R.actSummary = text(find(root, (x) => x.className === 'card')[0]);
  R.actSource = text(byId(root, 'run-outcome-source'));
  R.actTimeline = !!find(root, (x) => x.tagName === 'H2' && text(x) === 'Timeline').length;
  // a log-only run: no recorder card
  root = await go('#/run/' + encodeURIComponent('real_infer_20261203_233000')); await settle();
  R.logOnly = { recorder: !!byId(root, 'run-recorder'), trial: !!byId(root, 'run-trial') };
  return R;
}
