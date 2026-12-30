"""Suction tool of the pick pipeline: env MEDBOX_SUCTION = v7 (default, unchanged paths) | v8.  Every file that depends on the tool geometry is named here (robot model, cuRobo collision spheres, home-pose slider limits)."""
import os
from pathlib import Path

NAME = os.environ.get('MEDBOX_SUCTION') or 'v7'
assert NAME in ('v7', 'v8'), f'MEDBOX_SUCTION={NAME!r}: only v7 or v8'
SCRATCH = Path('/home/farhan/.cache_medicine_scratch')
URDF = SCRATCH / f'medicine_{NAME}.urdf'
SPHERES = SCRATCH / f'curobo_spheres_{NAME}.json'
HOME_LIMITS = 'home_slider_limits.json' if NAME == 'v7' else f'home_slider_limits_{NAME}.json'
