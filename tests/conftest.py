from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for path in (str(SRC), str(ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)


def pytest_addoption(parser):
    parser.addoption(
        "--write-validation-artifacts",
        action="store_true",
        help="Replace the checked 1D validation figures and arrays in tests/output.",
    )


@pytest.fixture
def validation_dir(request, tmp_path: Path) -> Path:
    """Keep normal test runs independent of the committed reference figures."""
    return ROOT / "tests/output" if request.config.getoption("--write-validation-artifacts") else tmp_path
