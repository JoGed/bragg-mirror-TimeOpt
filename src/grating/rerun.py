"""Rerun saved designs, optionally on a physically matched finer grid."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from grating.artifacts import VARIANT_THRESHOLDED, VARIANTS, density_path
from grating.config import RunConfig, run_config_from_dict
from grating.design import region_length
from grating.io import write_json, write_yaml
from grating.reconstruction import analyze_run
from grating.resample import resample_density, resolution_scale, scaled_config
from grating.visualize import plot_reconstruction_comparison_from_artifacts
from grating.workflows import run_reference


def load_config_from_run_dir(run_dir: str | Path) -> RunConfig:
    """Load the stored ``run.yaml`` config from a previous run directory."""
    path = Path(run_dir) / "run.yaml"
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    config_data = data.get("config")
    if not isinstance(config_data, dict):
        raise ValueError(f"{path} does not contain a top-level config mapping.")
    return run_config_from_dict(config_data)


def load_variant_density(run_dir: str | Path, variant: str = VARIANT_THRESHOLDED) -> np.ndarray:
    """Load a saved evaluated density from a run root or variant path."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}.")
    path = density_path(run_dir, variant)
    with np.load(path, allow_pickle=False) as data:
        if "density" in data.files:
            return np.asarray(data["density"], dtype=np.float64).ravel()
    raise KeyError(f"{path} must contain the canonical 'density' array.")


def default_rerun_output_dir(source_run_dir: str | Path, variant: str, target_dx: float) -> Path:
    """Return a compact default output directory for a design rerun."""
    dx_nm = target_dx * 1e9
    dx_tag = f"{dx_nm:g}".replace(".", "p")
    return Path(source_run_dir) / "analysis" / f"rerun_{variant}_{dx_tag}nm"


def write_imported_density_npz(
    config: RunConfig,
    output_dir: Path,
    density: np.ndarray,
    *,
    provenance: dict[str, Any],
) -> Path:
    """Write the resampled density as an importable NPZ artifact."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rho = np.asarray(density, dtype=np.float64).ravel()
    x_nm = (np.arange(rho.size, dtype=np.float64) + 0.5) * config.grid.dx * 1e9
    path = output_dir / "imported_density.npz"
    np.savez_compressed(
        path,
        density=rho,
        x_nm=x_nm,
        metadata_json=np.asarray(json.dumps(provenance, sort_keys=True)),
    )
    return path


def _augment_run_metadata(output_dir: Path, metadata: dict[str, Any]) -> None:
    """Attach rerun provenance to summary.json and run.yaml after run_reference."""
    summary_path = output_dir / "summary.json"
    if summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as handle:
            summary = json.load(handle)
        summary["rerun_rescale"] = metadata
        write_json(summary_path, summary)

    run_yaml = output_dir / "run.yaml"
    if run_yaml.exists():
        with run_yaml.open("r", encoding="utf-8") as handle:
            run_meta = yaml.safe_load(handle) or {}
        derived = run_meta.setdefault("derived", {})
        if isinstance(derived, dict):
            derived["rerun_rescale"] = metadata
        write_yaml(run_yaml, run_meta)


def run_rescaled_design_reference(
    source_run_dir: str | Path,
    *,
    output_dir: str | Path | None = None,
    variant: str = VARIANT_THRESHOLDED,
    target_dx: float | None = None,
    t_steps: int | None = None,
    resample_method: str = "nearest",
) -> dict[str, Any]:
    """Rerun a saved design as an imported reference, optionally rescaling ``dx``."""
    source_run_dir = Path(source_run_dir)
    source_config = load_config_from_run_dir(source_run_dir)
    target_dx = float(source_config.grid.dx if target_dx is None else target_dx)
    scaled = scaled_config(source_config, target_dx, t_steps=t_steps)
    run_output_dir = (
        Path(output_dir) if output_dir is not None else default_rerun_output_dir(source_run_dir, variant, target_dx)
    )
    source_density = load_variant_density(source_run_dir, variant)
    target_length = region_length(scaled)
    imported_density = resample_density(source_density, target_length, method=resample_method)
    scale = resolution_scale(source_config, target_dx)
    provenance = {
        "source_run_dir": str(source_run_dir),
        "source_variant": variant,
        "source_density_npz": str(density_path(source_run_dir, variant)),
        "source_dx_m": float(source_config.grid.dx),
        "target_dx_m": float(target_dx),
        "scale": float(scale),
        "source_grid_n": int(source_config.grid.n),
        "target_grid_n": int(scaled.grid.n),
        "source_design_length": int(source_density.size),
        "target_design_length": int(target_length),
        "source_t_steps": int(source_config.grid.t_steps),
        "target_t_steps": int(scaled.grid.t_steps),
        "time_step_rule": "ceil(source_t_steps * source_dx / target_dx)" if t_steps is None else "explicit",
        "resample_method": resample_method,
    }
    imported_npz = write_imported_density_npz(scaled, run_output_dir, imported_density, provenance=provenance)
    config = replace(
        scaled,
        run_type="reference",
        design=replace(scaled.design, kind="imported", imported_npz=str(imported_npz)),
        outputs=replace(scaled.outputs, output_dir=str(run_output_dir)),
    )
    config.validate()
    summary = run_reference(config)
    provenance["imported_npz"] = str(imported_npz)
    _augment_run_metadata(run_output_dir, provenance)
    summary["rerun_rescale"] = provenance
    return summary


def run_reconstructed_design_reference(
    parent_rerun_dir: str | Path,
    reconstructed_npz: str | Path,
    output_dir: str | Path,
) -> Path:
    """Evaluate a reconstructed density and compare it with its parent rerun."""
    parent_rerun_dir = Path(parent_rerun_dir)
    reconstructed_npz = Path(reconstructed_npz)
    output_dir = Path(output_dir)
    config = load_config_from_run_dir(parent_rerun_dir).with_updates(
        run_type="reference",
        output_dir=str(output_dir),
    )
    config = replace(config, design=replace(config.design, kind="imported", imported_npz=str(reconstructed_npz)))
    config.validate()
    summary = run_reference(config)
    comparison = plot_reconstruction_comparison_from_artifacts(
        config,
        parent_rerun_dir,
        Path(summary["output_dir"]),
        reconstructed_density_npz=reconstructed_npz,
    )
    if comparison is None:
        raise RuntimeError("The reconstructed FDTD run finished, but its comparison artifact was not created.")
    return comparison


def evaluate_reconstructed_design(
    source_run_dir: str | Path,
    *,
    variant: str = VARIANT_THRESHOLDED,
    target_dx: float = 5e-9,
    parent_output_dir: str | Path | None = None,
    reconstructed_output_dir: str | Path | None = None,
    t_steps: int | None = None,
    resample_method: str = "nearest",
    phase_samples: int = 2048,
    fit_grid: str = "target",
    reuse_parent_rerun: bool = False,
) -> dict[str, str]:
    """Rerun, geometrically reconstruct, evaluate, and compare one design."""
    if fit_grid not in {"source", "target"}:
        raise ValueError("Choose source or target for the fit grid.")
    if fit_grid == "source":
        if variant != VARIANT_THRESHOLDED or resample_method != "nearest":
            raise ValueError("A source-grid fit requires the binary parent and nearest-neighbor resampling.")
        if reuse_parent_rerun:
            raise ValueError("Use a fresh parent evaluation for the source-grid fit.")
    source_run_dir = Path(source_run_dir)
    dx_tag = f"{target_dx * 1e9:g}".replace(".", "p")
    parent_dir = (
        Path(parent_output_dir)
        if parent_output_dir is not None
        else source_run_dir.with_name(f"{source_run_dir.name}_rerun_{dx_tag}nm")
    )
    reconstructed_dir = (
        Path(reconstructed_output_dir)
        if reconstructed_output_dir is not None
        else parent_dir.with_name(f"{parent_dir.name}_reconstructed")
    )
    if not (reuse_parent_rerun and density_path(parent_dir).exists()):
        run_rescaled_design_reference(
            source_run_dir,
            output_dir=parent_dir,
            variant=variant,
            target_dx=target_dx,
            t_steps=t_steps,
            resample_method=resample_method,
        )
    fit_dir = parent_dir / "analysis" / "g_fit"
    if fit_grid == "source":
        # The phase search minimizes pixel mismatch. Refining first would
        # change the objective of that search and the fabricated geometry.
        original_fit = analyze_run(source_run_dir, fit_dir, phase_samples=phase_samples)
        target_config = load_config_from_run_dir(parent_dir)
        with np.load(original_fit, allow_pickle=False) as data:
            fixed_fit = resample_density(data["density"], region_length(target_config), method="nearest")
        reconstructed_npz = write_imported_density_npz(
            target_config,
            fit_dir / "evaluation",
            fixed_fit,
            provenance={"fit_grid": "source", "source_fit": str(original_fit), "resample_method": "nearest"},
        )
    else:
        reconstructed_npz = analyze_run(parent_dir, fit_dir, phase_samples=phase_samples)
    comparison = run_reconstructed_design_reference(parent_dir, reconstructed_npz, reconstructed_dir)
    return {
        "parent_rerun_dir": str(parent_dir),
        "reconstructed_density_npz": str(reconstructed_npz),
        "reconstructed_run_dir": str(reconstructed_dir),
        "comparison": str(comparison),
    }
