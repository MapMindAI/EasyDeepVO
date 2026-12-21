import importlib.util
import os
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def salad_reference():
    """models/aggregators/salad.py of a clone of https://github.com/serizba/salad (GPL-3.0, so not vendored here)."""
    directory = os.environ.get("SALAD_REFERENCE_DIR")
    if not directory:
        pytest.skip("set SALAD_REFERENCE_DIR to a clone of serizba/salad")
    spec = importlib.util.spec_from_file_location("salad_reference", Path(directory) / "models/aggregators/salad.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
