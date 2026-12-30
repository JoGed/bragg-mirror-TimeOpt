"""Opt-in campaign timing, exact solve counts, checkpoints, and wall deadline.

Ordinary published workflows are unaffected until ``configure`` is called.
Durations are monotonic; the authorized deadline is an absolute UTC timestamp.
"""

from __future__ import annotations

import json
import os
import resource
import time
from collections import Counter
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

import numpy as np

_directory: Path | None = None
_deadline: float | None = None
_start = 0.0
_counts: Counter = Counter()
_seconds: Counter = Counter()
_stack: list[dict] = []


def configure(directory: str | Path, deadline: float | None = None) -> None:
    global _directory, _deadline, _start
    _directory = Path(directory)
    _directory.mkdir(parents=True, exist_ok=True)
    _deadline = deadline
    _start = time.perf_counter()
    _counts.clear()
    _seconds.clear()
    _stack.clear()


def check_deadline() -> None:
    if _deadline is not None and time.time() >= _deadline:
        raise TimeoutError("Authorized local CPU deadline reached")


def snapshot() -> dict:
    return {
        "wall_seconds": time.perf_counter() - _start if _directory is not None else None,
        "calls": dict(_counts),
        "seconds": dict(_seconds),
        "sweep_equivalents": sum(_counts[k] for k in ("forward", "reference", "adjoint")),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "deadline_unix": _deadline,
        "timing_convention": "phase seconds are exclusive of nested measured phases",
    }


@contextmanager
def measure(phase: str):
    if _directory is None:
        yield
        return
    check_deadline()
    started = time.perf_counter()
    scope = {"child_seconds": 0.0}
    _stack.append(scope)
    status = "complete"
    try:
        yield
    except BaseException:
        status = "failed"
        raise
    finally:
        elapsed = time.perf_counter() - started
        _stack.pop()
        if _stack:
            _stack[-1]["child_seconds"] += elapsed
        exclusive = elapsed - scope["child_seconds"]
        _counts[phase] += 1
        _seconds[phase] += exclusive
        with (_directory / "timing.jsonl").open("a") as handle:
            handle.write(
                json.dumps(
                    {
                        "phase": phase,
                        "seconds": exclusive,
                        "inclusive_seconds": elapsed,
                        "status": status,
                        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    }
                )
                + "\n"
            )


def profiled(phase: str):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            if _directory is None:
                return function(*args, **kwargs)
            label = "reference" if phase == "forward" and kwargs.get("empty", False) else phase
            with measure(label):
                return function(*args, **kwargs)

        return wrapped

    return decorate


def progress(row: dict, raw_density: np.ndarray, physical_density: np.ndarray) -> None:
    if _directory is None:
        return
    record = {**row, "cost": snapshot()}
    with (_directory / "progress.jsonl").open("a") as handle:
        handle.write(json.dumps(record) + "\n")
    temporary = _directory / "checkpoint.tmp"
    with temporary.open("wb") as handle:
        np.savez(
            handle,
            raw_density=raw_density,
            density=physical_density,
            iteration=np.asarray(row["iteration"]),
            metadata_json=np.asarray(json.dumps(record)),
        )
    os.replace(temporary, _directory / "checkpoint.npz")


def record_optimizer_state(row: dict) -> None:
    """Optional MMA diagnostics; no influence on updates or legacy outputs."""
    if _directory is not None:
        with (_directory / "mma-state.jsonl").open("a") as handle:
            handle.write(json.dumps(row) + "\n")
