"""TEST WRAPPER: runs the real replay_job but WITHOUT the --mock-hardware declaration reaching the engine (as if the operator had not
declared mock hardware).  The job passes the flag only for a mock target; the wrapper clears it right before the engine uses it."""
import sys as _sys

if "--plan-only" not in _sys.argv:                    # an offline plan creates no ROS participant; a motion job does: G8 applies
    import _domain_guard  # noqa: F401
import sys

from vla_hub.robot import replay_job as J      # puts tools/mocap_dataset on sys.path
import replay_episode as R  # noqa: E402

_orig = R.execute


def execute(args, *a, **k):
    args.mock_hardware = False
    return _orig(args, *a, **k)


R.execute = execute
sys.exit(J.main())
