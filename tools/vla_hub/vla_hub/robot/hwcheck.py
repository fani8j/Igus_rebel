"""controller_manager hardware check shared by replay_job and target_agent.

The implementation lives in tools/mocap_dataset/hw_owner.py (shared with replay_episode so the CLI and the job apply the same
strict ownership rule); this module only makes it importable from vla_hub.  See that module for the field documentation.
"""
from __future__ import annotations

import sys
from pathlib import Path

_MOCAP = str(Path(__file__).resolve().parents[3] / "mocap_dataset")
if _MOCAP not in sys.path:
    sys.path.insert(0, _MOCAP)

from hw_owner import (ACTIVE_ID, SERVICE, components_from_response, evaluate_hardware, owners_of,  # noqa: E402,F401
                      query_hardware, joint_owners, hardware_state_failures, feedback_window_failures)
