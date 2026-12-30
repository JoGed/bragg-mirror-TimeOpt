"""Run artifact I/O and reproducibility metadata."""

from __future__ import annotations

import csv
import json
import platform
import subprocess
import sys
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from grating.config import RunConfig


def ensure_output_dir(config: RunConfig) -> Path:
    """Create and return the configured output directory."""
    path = Path(config.outputs.output_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def json_safe(value: Any) -> Any:
    """Convert NumPy/dataclass values into JSON/YAML-safe objects."""
    if is_dataclass(value):
        return json_safe(asdict(value))
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return json_safe(value.item())
        return [json_safe(item) for item in value.tolist()]
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write indented JSON."""
    with path.open("w", encoding="utf-8") as handle:
        json.dump(json_safe(payload), handle, indent=2, sort_keys=True)
        handle.write("\n")


def write_yaml(path: Path, payload: dict[str, Any]) -> None:
    """Write YAML."""
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(json_safe(payload), handle, sort_keys=True)


def git_metadata() -> dict[str, Any]:
    """Identify the solver checkout, leaving both fields unknown for a source archive."""
    result: dict[str, Any] = {"commit": None, "working_tree_modified": None}
    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").exists():
        return result
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
        status = subprocess.run(
            ["git", "status", "--short"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return result
    result["commit"] = commit.stdout.strip()
    result["working_tree_modified"] = bool(status.stdout.strip())
    return result


def run_metadata(config: RunConfig, derived: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build exact reproducibility metadata for a run."""
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "argv": sys.argv,
        "python": {
            "version": sys.version,
            "executable": sys.executable,
        },
        "platform": platform.platform(),
        "git": git_metadata(),
        "config": config.to_dict(),
        "derived": {} if derived is None else derived,
    }


def save_plot_data(path: Path, metadata: dict[str, Any] | None, arrays: dict[str, np.ndarray]) -> Path | None:
    """Save plot arrays next to an image when enabled by the caller."""
    npz_path = path.with_suffix(".npz")
    payload: dict[str, np.ndarray] = {}
    for key, value in arrays.items():
        if value is not None:
            payload[key] = np.asarray(value)
    payload["metadata_json"] = np.array(json.dumps(json_safe({} if metadata is None else metadata), sort_keys=True))
    np.savez_compressed(npz_path, **payload)
    return npz_path


def write_metrics_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write per-iteration metrics as CSV."""
    if not rows:
        return
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json_safe(row.get(key)) for key in columns})
