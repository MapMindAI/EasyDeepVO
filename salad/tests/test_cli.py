import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "command",
    [
        ["-m", "salad.train"],
        ["-m", "salad.evaluate"],
        ["-m", "salad.dataset.extract_features"],
        ["-m", "salad.dataset.inspect_dataset"],
        ["-m", "salad.dataset.prepare_retrieval"],
        ["vggt_mu/benchmark_map_selection.py"],
    ],
)
def test_help(command):
    pytest.importorskip("vggtmu")
    pytest.importorskip("pytorch_metric_learning")
    result = subprocess.run([sys.executable, *command, "--help"], cwd=REPO_ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "usage" in result.stdout
