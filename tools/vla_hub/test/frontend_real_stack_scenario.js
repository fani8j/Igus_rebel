// Scenario for test_frontend_real_stack.py (run through frontend_smoke.js with fixture key "scenario"): the "Real robot driver" card of the Robot page.
module.exports = async (H) => {
  const { byId, find, text, go, settle, dyn, posts, timers } = H;
  const R = {};
  const base = JSON.parse(JSON.stringify(dyn.robot));
  const CONFIRM_START = 'Start the real robot driver on domain {domain}? The arms are connected and their controllers start; nothing moves until a program sends a motion. Keep the E-stop within reach.';
  const CONFIRM_STOP = 'Stopping the driver while the arm moves stops it where it is: is the arm standing still?';
  const RS = (o) => Object.assign({ available: true, target: 'real', unit: 'vla-real-stack', defaults: { domain_id: 11, localhost_only: 1, source: 'config' }, command: 'ros2 launch rebel_dual_table_description dual_table.launch.py hardware_protocol:=rebel',
    start_confirm: CONFIRM_START, stop_confirm: CONFIRM_STOP, journal: [], outside: [], state: 'not_running' }, o || {});
  const serve = (rs, control) => { const d = JSON.parse(JSON.stringify(base)); d.real_stack = rs; if (control === false) { d.control.is_controller = false; d.control.other_active = true; } dyn.robot = d; };
  const tick = async () => { for (const fn of timers.splice(0)) await fn(); await settle(); };
  const card = (root) => byId(root, 'real-stack-card');
  const snap = (root) => { const c = card(root); return c ? { text: text(c), startDisabled: byId(c, 'btn-real-stack-start').disabled, stopDisabled: byId(c, 'btn-real-stack-stop').disabled,
    domain: byId(c, 'real-stack-domain').value, local: byId(c, 'real-stack-local').value, fieldsDisabled: byId(c, 'real-stack-domain').disabled, confirm: !!byId(c, 'real-stack-confirm-start') || !!byId(c, 'real-stack-confirm-stop'),
    log: byId(c, 'real-stack-log') ? text(byId(c, 'real-stack-log')) : null } : null; };
  const actions = (n0) => posts.slice(n0).filter((q) => q.path === '/api/robot/action').map((q) => q.body).filter((b) => /real_stack/.test(b.action));
  let sentAnswer = null;
  dyn.robotActionHook = (b) => (/real_stack/.test(b.action) ? (sentAnswer ? sentAnswer(b) : { body: { ok: true, real_stack: {} } }) : null);

  // ---- no card when the server has no real launch target
  serve({ available: false });
  let root = await go('#/robot');
  R.absent = card(root) === null;

  // ---- not running: prefilled from the config; nothing starts without the confirmation
  serve(RS());
  root = await go('#/robot');
  R.idle = snap(root);
  const n0 = posts.length;
  byId(root, 'btn-real-stack-start').fire('click'); await settle();
  R.confirmStart = snap(root);
  R.confirmStartText = text(byId(root, 'real-stack-confirm-what'));
  R.postsBeforeConfirm = actions(n0);
  byId(root, 'real-stack-start-cancel').fire('click'); await settle();
  R.afterCancel = { confirm: snap(root).confirm, posts: actions(n0) };
  // a poll while the confirmation is open does not close it, and typing is not wiped by a poll
  const dom = byId(root, 'real-stack-domain'); dom.value = '186'; dom.fire('input');
  byId(root, 'real-stack-local').value = '0'; byId(root, 'real-stack-local').fire('change');
  await tick();
  R.typedKept = { domain: byId(card(root), 'real-stack-domain').value, same: byId(card(root), 'real-stack-domain') === dom };
  // invalid values: no confirmation, a message
  dom.value = '999'; dom.fire('input');
  R.invalid = { startDisabled: byId(card(root), 'btn-real-stack-start').disabled, msgHidden: byId(card(root), 'real-stack-invalid').hidden };
  dom.value = 'x1'; dom.fire('input');
  R.invalidText = { startDisabled: byId(card(root), 'btn-real-stack-start').disabled };
  dom.value = '186'; dom.fire('input');
  R.valid = { startDisabled: byId(card(root), 'btn-real-stack-start').disabled, msgHidden: byId(card(root), 'real-stack-invalid').hidden };
  // confirm -> exactly one action with the typed values
  byId(root, 'btn-real-stack-start').fire('click'); await settle();
  R.confirmStart186 = text(byId(root, 'real-stack-confirm-what'));
  const n1 = posts.length;
  sentAnswer = () => ({ body: { ok: true, real_stack: { state: 'starting' } } });
  byId(root, 'real-stack-start-confirm').fire('click'); await settle();
  R.startPosts = actions(n1);
  R.afterStart = text(card(root));

  // ---- refused start: the server's sentence on the card
  serve(RS());
  root = await go('#/robot');
  sentAnswer = () => ({ body: { ok: false, refused: true, message: 'A real ros2_control_node of this user is already running (pid 4001, domain 11): only one real stack per cell. Stop it in its terminal first.' }, status: 409 });
  byId(root, 'btn-real-stack-start').fire('click'); await settle();
  byId(root, 'real-stack-start-confirm').fire('click'); await settle();
  R.refused = text(byId(root, 'real-stack-msg'));
  sentAnswer = null;

  // ---- remembered values
  serve(RS({ defaults: { domain_id: 15, localhost_only: 0, source: 'last' } }));
  root = await go('#/robot');
  R.last = snap(root);

  // ---- starting / running / stopping with confirmation
  serve(RS({ state: 'starting', domain_id: 186, since: 'Wed 2026-11-18 10:00:00 CST', journal: ['launching'] }));
  root = await go('#/robot');
  R.starting = snap(root);
  serve(RS({ state: 'running', pid: 5001, domain_id: 186, since: 'Wed 2026-11-18 10:00:00 CST', journal: ['[ros2_control_node] ready'] }));
  await tick();
  R.running = snap(root);
  const n2 = posts.length;
  byId(root, 'btn-real-stack-stop').fire('click'); await settle();
  R.confirmStop = snap(root);
  R.confirmStopText = text(byId(root, 'real-stack-confirm-what'));
  R.stopPostsBefore = actions(n2);
  byId(root, 'real-stack-stop-cancel').fire('click'); await settle();
  R.stopCancel = actions(n2);
  byId(root, 'btn-real-stack-stop').fire('click'); await settle();
  byId(root, 'real-stack-stop-confirm').fire('click'); await settle();
  R.stopPosts = actions(n2);

  // ---- failed
  serve(RS({ state: 'failed', domain_id: 186, journal: ['[ERROR] cannot connect to 192.168.3.11'] }));
  root = await go('#/robot');
  R.failed = snap(root);

  // ---- running outside the hub: no stop
  serve(RS({ state: 'outside', pid: 4001, domain_id: 11, outside: [{ pid: 4001, domain_id: 11 }], text: 'A real stack started outside the hub is running (pid 4001, domain 11): stop it in its terminal.' }));
  root = await go('#/robot');
  R.outside = snap(root);

  // ---- read-only page
  serve(RS(), false);
  root = await go('#/robot');
  R.readonly = snap(root);
  dyn.robotActionHook = null;
  return R;
};
