"""Canonical run artifact paths."""

from __future__ import annotations

from pathlib import Path

VARIANT_THRESHOLDED = "thresholded"
VARIANT_PRE_THRESHOLD = "pre_threshold"
VARIANTS = (VARIANT_THRESHOLDED, VARIANT_PRE_THRESHOLD)


def variant_dir(run_dir: str | Path, variant: str = VARIANT_THRESHOLDED) -> Path:
    """Return the canonical evaluated-design directory for a run."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}.")
    return Path(run_dir) / variant


def resolve_variant_dir(path: str | Path, variant: str = VARIANT_THRESHOLDED) -> Path:
    """Resolve a run root or variant directory to an evaluated-design directory."""
    candidate = Path(path)
    if candidate.name in VARIANTS:
        return candidate
    return variant_dir(candidate, variant)


def density_path(run_dir: str | Path, variant: str = VARIANT_THRESHOLDED) -> Path:
    """Return the canonical density artifact for a run variant."""
    return resolve_variant_dir(run_dir, variant) / "density.npz"


def reflectance_frequency_path(run_dir: str | Path, variant: str = VARIANT_THRESHOLDED) -> Path:
    """Return the canonical frequency-reflectance artifact for a run variant."""
    return resolve_variant_dir(run_dir, variant) / "reflectance_frequency.npz"
