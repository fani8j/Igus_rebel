import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import pytest  # noqa: E402


@pytest.fixture
def world(tmp_path):
    from fixtures import build_world
    return build_world(tmp_path)


@pytest.fixture
def catalog(world):
    from vla_hub.catalog import Catalog
    return Catalog(world.config())
