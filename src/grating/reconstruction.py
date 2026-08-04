"""Geometric ``G`` fitting and reconstruction analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from grating.artifacts import density_path
from grating.density import assert_binary_density
from grating.local_period import (
    ConstantFillingFactorModel,
    estimate_local_period_geometric,
    fit_linear_grating_model,
    reconstruct_density_from_frequency_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Run containing thresholded/density.npz.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Default: RUN_DIR/analysis/g_fit.")
    parser.add_argument("--phase-samples", type=int, default=2048, help="Phase offsets used for reconstruction.")
    parser.add_argument("--no-show", action="store_true", help="Accepted for noninteractive reproducibility commands.")
    return parser.parse_args()


def load_thresholded_density(run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load canonical cell-center coordinates and binary density."""
    path = density_path(run_dir)
    with np.load(path, allow_pickle=False) as data:
        if "density" not in data.files or "x_nm" not in data.files:
            raise KeyError(f"{path} must contain 'density' and 'x_nm'.")
        rho = assert_binary_density(data["density"], label="thresholded density")
        x_nm = np.asarray(data["x_nm"], dtype=np.float64).ravel()
    if x_nm.shape != rho.shape:
        raise ValueError(f"Coordinate and density shapes differ in {path}.")
    return x_nm, rho


def fit_and_reconstruct(
    x_nm: np.ndarray,
    density: np.ndarray,
    *,
    phase_samples: int = 2048,
) -> tuple[dict, object, object, dict]:
    """Run geometric extraction, documented-model fitting, and reconstruction."""
    local = estimate_local_period_geometric(x_nm, density)
    g_model = fit_linear_grating_model(
        np.asarray(local["x_local_nm"]),
        np.asarray(local["G_local_rad_per_um"]),
        x_nm,
    )
    filling_model = ConstantFillingFactorModel.fit(
        np.asarray(local["x_local_nm"]),
        np.asarray(local["local_filling_factor"]),
        x_nm,
    )
    reconstruction = reconstruct_density_from_frequency_model(
        x_nm,
        density,
        g_model,
        filling_factor_model=filling_model,
        phase_samples=phase_samples,
    )
    return local, g_model, filling_model, reconstruction


def _save_plot(
    output_path: Path,
    x_nm: np.ndarray,
    density: np.ndarray,
    local: dict,
    g_model,
    reconstruction: dict,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x_um = np.asarray(x_nm) * 1e-3
    local_x_um = np.asarray(local["x_local_nm"]) * 1e-3
    figure, axes = plt.subplots(3, 1, figsize=(7.0, 6.0), sharex=True)
    axes[0].step(x_um, density, where="mid", label="thresholded optimization")
    axes[0].step(x_um, reconstruction["density"], where="mid", alpha=0.75, label="reconstruction")
    axes[0].set_ylabel(r"$\rho$")
    axes[0].legend()
    axes[1].plot(local_x_um, local["G_local_rad_per_um"], ".", label="geometric samples")
    axes[1].plot(x_um, reconstruction["G_fit_rad_per_um"], label=r"$G_\mathrm{fit}(x)$")
    axes[1].set_ylabel(r"$G$ (rad/$\mu$m)")
    axes[1].legend()
    axes[2].plot(local_x_um, local["local_filling_factor"], ".", label="geometric samples")
    axes[2].axhline(reconstruction["filling_factor"], label=r"$D(x)=b_0$")
    axes[2].set_ylabel("high-index fill")
    axes[2].set_xlabel(r"design-local $x$ ($\mu$m)")
    axes[2].legend()
    for axis in axes:
        axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def analyze_run(run_dir: Path, output_dir: Path | None = None, *, phase_samples: int = 2048) -> Path:
    """Create the importable reconstructed design and transparent diagnostics."""
    x_nm, density = load_thresholded_density(run_dir)
    local, g_model, filling_model, reconstruction = fit_and_reconstruct(x_nm, density, phase_samples=phase_samples)
    destination = output_dir or run_dir / "analysis" / "g_fit"
    destination.mkdir(parents=True, exist_ok=True)
    metadata = {
        "source_run_dir": str(run_dir),
        "source_density": str(density_path(run_dir)),
        "local_extraction": "geometric equal-orientation edge spacing",
        "G_fit": g_model.to_metadata(),
        "filling_factor_fit": filling_model.to_metadata(),
        "phase_search_samples": int(phase_samples),
        "phase_offset_rad": float(reconstruction["phase_offset_rad"]),
        "pixel_mismatch_fraction": float(reconstruction["pixel_mismatch_fraction"]),
    }
    artifact = destination / "reconstructed_design.npz"
    np.savez_compressed(
        artifact,
        density=np.asarray(reconstruction["density"], dtype=np.float64),
        x_nm=np.asarray(x_nm, dtype=np.float64),
        G_fit_rad_per_um=np.asarray(reconstruction["G_fit_rad_per_um"], dtype=np.float64),
        period_fit_um=np.asarray(reconstruction["period_fit_um"], dtype=np.float64),
        phase_rad=np.asarray(reconstruction["phase_rad"], dtype=np.float64),
        a1_rad_per_um=np.asarray(g_model.a1),
        a2_rad_per_um=np.asarray(g_model.a2),
        L_nm=np.asarray(g_model.length_nm),
        b0=np.asarray(filling_model.b0),
        phase_offset_rad=np.asarray(reconstruction["phase_offset_rad"]),
        metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
    )
    with (destination / "g_fit_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
        handle.write("\n")
    _save_plot(destination / "g_fit_diagnostics.png", x_nm, density, local, g_model, reconstruction)
    return artifact


def main() -> None:
    args = parse_args()
    artifact = analyze_run(args.run_dir, args.output_dir, phase_samples=args.phase_samples)
    print(f"Saved reconstructed design to {artifact}")


if __name__ == "__main__":
    main()
