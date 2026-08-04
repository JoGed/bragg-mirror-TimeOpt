"""Read canonical run summaries and discover ensemble members."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from grating.artifacts import VARIANTS


def run_root(run_dir: str | Path) -> Path:
    """Return the run root for either a root or evaluated-variant path."""
    path = Path(run_dir)
    return path.parent if path.name in VARIANTS else path


def find_summary_json(run_dir: str | Path) -> Path:
    """Return the canonical summary path or raise a direct error."""
    path = run_root(run_dir) / "summary.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing summary.json in {run_dir}")
    return path


def read_json(path: str | Path) -> dict[str, Any]:
    """Read one JSON object."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected a JSON object in {path}.")
    return payload


def read_run_summary(run_dir: str | Path) -> tuple[Path, dict[str, Any]]:
    """Read a run summary that uses the canonical artifact schema."""
    path = find_summary_json(run_dir)
    summary = read_json(path)
    if not isinstance(summary.get("evaluations"), dict):
        raise ValueError(f"{path} does not use the canonical summary schema.")
    return path, summary


def discover_seed_dirs(statistics_dir: str | Path) -> list[tuple[int, Path]]:
    """Return numerically sorted ``seed_<integer>`` run directories."""
    result: list[tuple[int, Path]] = []
    for path in Path(statistics_dir).glob("seed_*"):
        if not path.is_dir():
            continue
        try:
            seed = int(path.name.removeprefix("seed_"))
        except ValueError:
            continue
        result.append((seed, path))
    return sorted(result)
