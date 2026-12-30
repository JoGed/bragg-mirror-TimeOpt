from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest

from grating.config import RunConfig, load_config
from grating.design import make_chirped_g_grating
from grating.fdtd import run_empty_reference, run_fdtd
from grating.local_period import estimate_local_period_geometric
from grating.objectives import energy_fractions, reflectance_spectrum
from grating.reconstruction import fit_and_reconstruct
from grating.source import fwhm_bounds, signal_spectrum, source_parameters
from grating.visualize import compute_power_plot_ranges, plot_reconstruction_reflectance_comparison

pytestmark = pytest.mark.simulation


@dataclass(frozen=True)
class _ReconstructionCase:
    name: str
    fit_quantity: str
    density: np.ndarray
    x_nm: np.ndarray
    local_x_nm: np.ndarray
    local_period_um: np.ndarray
    local_g_rad_per_um: np.ndarray
    local_filling_factor: np.ndarray
    fitted_period_um: np.ndarray
    fitted_g_rad_per_um: np.ndarray
    reconstructed_density: np.ndarray
    phase_offset_rad: float
    pixel_mismatch_fraction: float
    fit_metadata: dict


def _config() -> RunConfig:
    base = load_config("configs/reference_periodic.yaml")
    return replace(
        base,
        design=replace(base.design, kind="chirped_g"),
        grid=replace(base.grid, store_every=0),
        outputs=replace(base.outputs, save_plots=False, save_plot_data=False),
    )


def _local_grid_nm(config: RunConfig) -> np.ndarray:
    count = config.geometry.slab_i1 - config.geometry.slab_i0
    return (np.arange(count, dtype=np.float64) + 0.5) * config.grid.dx * 1e9


def _linear_lambda_density(config: RunConfig) -> np.ndarray:
    """Return an analytical linear-period reference for independent validation."""
    n_eff = 0.5 * (np.sqrt(config.materials.eps_background) + np.sqrt(config.materials.eps_design))
    params = source_parameters(config.source, dt=1.0)
    period_left = params.lam_half_lo / (2.0 * n_eff)
    period_right = params.lam_half_hi / (2.0 * n_eff)
    count = config.geometry.slab_i1 - config.geometry.slab_i0
    periods_cells = np.linspace(period_left / config.grid.dx, period_right / config.grid.dx, count)
    phase = np.cumsum(2.0 * np.pi / periods_cells)
    return (np.mod(phase, 2.0 * np.pi) < np.pi).astype(np.float64)


def _best_binary_density(phase: np.ndarray, fill: float, target: np.ndarray) -> tuple[np.ndarray, float, float]:
    best_mismatch = np.inf
    best_offset = 0.0
    best_density = np.empty_like(target)
    for offset in np.linspace(0.0, 2.0 * np.pi, 2048, endpoint=False):
        candidate = (np.mod(phase + offset, 2.0 * np.pi) < 2.0 * np.pi * fill).astype(np.float64)
        mismatch = float(np.mean(candidate != target))
        if mismatch < best_mismatch:
            best_mismatch = mismatch
            best_offset = float(offset)
            best_density = candidate
    return best_density, best_offset, best_mismatch


def _linear_period_case(config: RunConfig) -> _ReconstructionCase:
    x_nm = _local_grid_nm(config)
    density = _linear_lambda_density(config)
    local = estimate_local_period_geometric(x_nm, density)
    local_x_nm = np.asarray(local["x_local_nm"], dtype=np.float64)
    local_period_um = np.asarray(local["local_period_um"], dtype=np.float64)
    local_fill = np.asarray(local["local_filling_factor"], dtype=np.float64)
    slope, intercept = np.polyfit(local_x_nm * 1e-3, local_period_um, 1)
    fitted_period_um = intercept + slope * x_nm * 1e-3
    fitted_g = 2.0 * np.pi / fitted_period_um
    fill = float(np.median(local_fill))
    phase = np.cumsum(fitted_g * config.grid.dx * 1e6)
    reconstructed, offset, mismatch = _best_binary_density(phase, fill, density)
    return _ReconstructionCase(
        name="chirped_lambda",
        fit_quantity="period",
        density=density,
        x_nm=x_nm,
        local_x_nm=local_x_nm,
        local_period_um=local_period_um,
        local_g_rad_per_um=2.0 * np.pi / local_period_um,
        local_filling_factor=local_fill,
        fitted_period_um=fitted_period_um,
        fitted_g_rad_per_um=fitted_g,
        reconstructed_density=reconstructed,
        phase_offset_rad=offset,
        pixel_mismatch_fraction=mismatch,
        fit_metadata={
            "model": "test-only LinearPeriodModel",
            "formula": "Lambda_fit(x)=intercept+slope*x",
            "intercept_um": float(intercept),
            "slope_um_per_um": float(slope),
        },
    )


def _linear_g_case(config: RunConfig) -> _ReconstructionCase:
    x_nm = _local_grid_nm(config)
    density = make_chirped_g_grating(config)
    local, model, filling, reconstruction = fit_and_reconstruct(x_nm, density, phase_samples=2048)
    return _ReconstructionCase(
        name="chirped_g",
        fit_quantity="G",
        density=density,
        x_nm=x_nm,
        local_x_nm=np.asarray(local["x_local_nm"], dtype=np.float64),
        local_period_um=np.asarray(local["local_period_um"], dtype=np.float64),
        local_g_rad_per_um=np.asarray(local["G_local_rad_per_um"], dtype=np.float64),
        local_filling_factor=np.asarray(local["local_filling_factor"], dtype=np.float64),
        fitted_period_um=np.asarray(reconstruction["period_fit_um"], dtype=np.float64),
        fitted_g_rad_per_um=np.asarray(reconstruction["G_fit_rad_per_um"], dtype=np.float64),
        reconstructed_density=np.asarray(reconstruction["density"], dtype=np.float64),
        phase_offset_rad=float(reconstruction["phase_offset_rad"]),
        pixel_mismatch_fraction=float(reconstruction["pixel_mismatch_fraction"]),
        fit_metadata={"G_fit": model.to_metadata(), "filling_factor_fit": filling.to_metadata()},
    )


def _save_fit_diagnostics(case: _ReconstructionCase, output: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    suffix = "fitG" if case.fit_quantity == "G" else "fitPeriod"
    path = output / f"{case.name}_local_period_{suffix}.png"
    x_um = case.x_nm * 1e-3
    sample_x_um = case.local_x_nm * 1e-3
    figure, axes = plt.subplots(4, 1, figsize=(7.2, 7.5), sharex=True, constrained_layout=True)
    axes[0].step(x_um, case.density, where="mid", label="analytical reference", color="tab:orange")
    axes[0].step(
        x_um,
        case.reconstructed_density,
        where="mid",
        label=f"linear {case.fit_quantity} reconstruction",
        color="k",
        linestyle="--",
    )
    axes[0].set_ylabel(r"$\rho$")
    axes[0].legend(fontsize="small")
    axes[1].plot(sample_x_um, case.local_period_um, ".", label="geometric samples")
    axes[1].plot(x_um, case.fitted_period_um, label=r"$\Lambda_\mathrm{fit}(x)$")
    axes[1].set_ylabel(r"$\Lambda$ ($\mu$m)")
    axes[1].legend(fontsize="small")
    axes[2].plot(sample_x_um, case.local_g_rad_per_um, ".", label="geometric samples")
    axes[2].plot(x_um, case.fitted_g_rad_per_um, label=r"$G_\mathrm{fit}(x)$")
    axes[2].set_ylabel(r"$G$ (rad/$\mu$m)")
    axes[2].legend(fontsize="small")
    axes[3].plot(sample_x_um, case.local_filling_factor, ".", label="geometric samples")
    axes[3].axhline(np.median(case.local_filling_factor), label="constant duty-cycle fit")
    axes[3].set(xlabel=r"design-local $x$ ($\mu$m)", ylabel="high-index fill")
    axes[3].legend(fontsize="small")
    for axis in axes:
        axis.grid(True, alpha=0.3)
    figure.suptitle(f"{case.name.replace('_', ' ').title()}: Geometric Fit and Reconstruction")
    figure.savefig(path, dpi=200)
    plt.close(figure)
    return path


@pytest.mark.parametrize("case_name", ["chirped_lambda", "chirped_g"])
def test_analytical_chirp_fit_reconstruction_preserves_reflectance(case_name: str, validation_dir: Path) -> None:
    config = _config()
    case = _linear_g_case(config) if case_name == "chirped_g" else _linear_period_case(config)
    n_eff = 0.5 * (np.sqrt(config.materials.eps_background) + np.sqrt(config.materials.eps_design))
    params = source_parameters(config.source, dt=1.0)
    expected_period_left_um = params.lam_half_lo / (2.0 * n_eff) * 1e6
    expected_period_right_um = params.lam_half_hi / (2.0 * n_eff) * 1e6
    if case_name == "chirped_g":
        metadata = case.fit_metadata["G_fit"]
        assert metadata["a1_rad_per_um"] == pytest.approx(2.0 * np.pi / expected_period_left_um, abs=0.03)
        assert metadata["a2_rad_per_um"] == pytest.approx(2.0 * np.pi / expected_period_right_um, abs=0.03)
    else:
        intercept = float(case.fit_metadata["intercept_um"])
        slope = float(case.fit_metadata["slope_um_per_um"])
        length_um = config.grid.dx * (config.geometry.slab_i1 - config.geometry.slab_i0) * 1e6
        assert intercept == pytest.approx(expected_period_left_um, abs=1e-3)
        assert intercept + slope * length_um == pytest.approx(expected_period_right_um, abs=1e-3)
    assert case.pixel_mismatch_fraction < 0.006
    reference = run_empty_reference(config)
    original = run_fdtd(config, density=case.density, reference_refl_monitor=reference.refl_monitor)
    reconstructed = run_fdtd(
        config,
        density=case.reconstructed_density,
        reference_refl_monitor=reference.refl_monitor,
    )
    original_metrics = energy_fractions(original, reference)
    reconstructed_metrics = energy_fractions(reconstructed, reference)
    original_spectrum = reflectance_spectrum(original, reference)
    reconstructed_spectrum = reflectance_spectrum(reconstructed, reference)
    incident = signal_spectrum(reference.inc_monitor, reference.dt)
    incident_frequency = np.asarray(incident["frequency"], dtype=np.float64)
    incident_power = np.asarray(incident["power"], dtype=np.float64)
    f_lo, f_hi, half_max = fwhm_bounds(incident_frequency, incident_power)
    ranges = compute_power_plot_ranges(
        config,
        incident_frequency,
        incident_power,
        fwhm_lo=f_lo,
        fwhm_hi=f_hi,
        half_max=half_max,
    )
    band = (original_spectrum["frequency"] >= f_lo) & (original_spectrum["frequency"] <= f_hi)
    original_band = np.asarray(original_spectrum["reflectance_f"][band], dtype=np.float64)
    reconstructed_band = np.asarray(reconstructed_spectrum["reflectance_f"][band], dtype=np.float64)
    spectral_delta = reconstructed_band - original_band
    eta_difference = abs(reconstructed_metrics["eta_r"] - original_metrics["eta_r"])
    mean_difference = abs(float(np.mean(reconstructed_band) - np.mean(original_band)))
    rmse = float(np.sqrt(np.mean(spectral_delta**2)))
    assert eta_difference < 0.006
    assert mean_difference < 0.01
    assert rmse < 0.03

    output = validation_dir / "local_period_reconstruction"
    fit_plot = _save_fit_diagnostics(case, output)
    comparison_plot = output / f"{case.name}_reconstruction_reflectance.png"
    plot_reconstruction_reflectance_comparison(
        comparison_plot,
        x_nm=case.x_nm,
        rho_original=case.density,
        rho_reconstructed=case.reconstructed_density,
        original_frequency_hz=original_spectrum["frequency"],
        original_reflectance=original_spectrum["reflectance_f"],
        reconstructed_frequency_hz=reconstructed_spectrum["frequency"],
        reconstructed_reflectance=reconstructed_spectrum["reflectance_f"],
        incident_frequency_hz=incident_frequency,
        incident_power=incident_power,
        ranges=ranges,
        original_eta_r=original_metrics["eta_r"],
        reconstructed_eta_r=reconstructed_metrics["eta_r"],
        original_label="original",
        reconstructed_label=f"{case.fit_quantity} fit",
        title=f"{case.name.replace('_', ' ').title()}: Reconstructed Density Used for FDTD",
        save_data=False,
    )
    metrics = {
        "case": case.name,
        "fit_quantity": case.fit_quantity,
        "fit": case.fit_metadata,
        "pixel_mismatch_fraction": case.pixel_mismatch_fraction,
        "phase_offset_rad": case.phase_offset_rad,
        "eta_r_original": float(original_metrics["eta_r"]),
        "eta_r_reconstructed": float(reconstructed_metrics["eta_r"]),
        "eta_r_absolute_difference": float(eta_difference),
        "band_mean_reflectance_absolute_difference": float(mean_difference),
        "band_reflectance_rmse": rmse,
    }
    with (output / f"{case.name}_reconstruction_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True)
        handle.write("\n")
    np.savez_compressed(
        output / f"{case.name}_reconstruction_data.npz",
        x_nm=case.x_nm,
        density_original=case.density,
        density_reconstructed=case.reconstructed_density,
        local_x_nm=case.local_x_nm,
        local_period_um=case.local_period_um,
        local_g_rad_per_um=case.local_g_rad_per_um,
        fitted_period_um=case.fitted_period_um,
        fitted_g_rad_per_um=case.fitted_g_rad_per_um,
    )
    assert fit_plot.exists()
    assert comparison_plot.exists()
