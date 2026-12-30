from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from grating.config import RunConfig, load_config
from grating.constants import C0
from grating.design import initialize_density
from grating.fdtd import run_empty_reference, run_fdtd
from grating.objectives import energy_fractions, reflectance_spectrum
from grating.resample import resample_density, scaled_config
from grating.source import build_source_waveform, fwhm_bounds, signal_spectrum, source_parameters
from grating.visualize import compute_power_plot_ranges

pytestmark = pytest.mark.simulation


def _config() -> RunConfig:
    config = load_config("configs/reference_periodic.yaml")
    return replace(
        config,
        grid=replace(config.grid, store_every=0),
        outputs=replace(config.outputs, save_plots=False, save_plot_data=False),
    )


def _spectral_context(config: RunConfig, reference) -> tuple[dict, dict[str, float]]:
    incident = signal_spectrum(reference.inc_monitor, reference.dt)
    frequency = np.asarray(incident["frequency"], dtype=np.float64)
    power = np.asarray(incident["power"], dtype=np.float64)
    f_lo, f_hi, half_max = fwhm_bounds(frequency, power)
    ranges = compute_power_plot_ranges(
        config,
        frequency,
        power,
        fwhm_lo=f_lo,
        fwhm_hi=f_hi,
        half_max=half_max,
    )
    return incident, ranges


def _transfer_matrix_reflectance(
    eps_layers: np.ndarray,
    dx: float,
    frequency: float,
    eps_in: float,
    eps_out: float,
) -> float:
    r"""Return normal-incidence reflectance of a 1D dielectric layer stack.

    For layer phase :math:`\delta_j=2\pi f n_jd_j/c`, the characteristic
    matrix is

    .. math::
       M_j=\begin{pmatrix}\cos\delta_j&i\sin\delta_j/n_j\\
       in_j\sin\delta_j&\cos\delta_j\end{pmatrix}.

    This frequency-domain calculation is independent of the Yee FDTD update.
    """
    n_in = np.sqrt(eps_in)
    n_out = np.sqrt(eps_out)
    matrix = np.eye(2, dtype=np.complex128)
    for eps_r in np.asarray(eps_layers, dtype=np.float64):
        n_layer = np.sqrt(eps_r)
        phase = 2.0 * np.pi * frequency * n_layer * dx / C0
        layer = np.array(
            [
                [np.cos(phase), 1j * np.sin(phase) / n_layer],
                [1j * n_layer * np.sin(phase), np.cos(phase)],
            ],
            dtype=np.complex128,
        )
        matrix = matrix @ layer
    numerator = n_in * matrix[0, 0] + n_in * n_out * matrix[0, 1] - matrix[1, 0] - n_out * matrix[1, 1]
    denominator = n_in * matrix[0, 0] + n_in * n_out * matrix[0, 1] + matrix[1, 0] + n_out * matrix[1, 1]
    return float(abs(numerator / denominator) ** 2)


def _save_transfer_matrix_plot(
    validation_dir: Path,
    frequency_hz: np.ndarray,
    fdtd_reflectance: np.ndarray,
    transfer_reflectance: np.ndarray,
    incident: dict,
    target_frequency_hz: np.ndarray,
    target_transfer_reflectance: np.ndarray,
    ranges: dict[str, float],
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = validation_dir / "transfer_matrix"
    output.mkdir(parents=True, exist_ok=True)
    path = output / "periodic_transfer_matrix_comparison.png"
    figure, reflectance_axis = plt.subplots(figsize=(5.0, 4.0))
    source_axis = reflectance_axis.twinx()
    transfer_frequency = np.concatenate([frequency_hz, target_frequency_hz])
    transfer_values = np.concatenate([transfer_reflectance, target_transfer_reflectance])
    order = np.argsort(transfer_frequency)
    reflectance_axis.plot(frequency_hz / 1e12, fdtd_reflectance, label="FDTD", color="tab:blue")
    reflectance_axis.plot(
        transfer_frequency[order] / 1e12,
        transfer_values[order],
        marker="o",
        markersize=3.0,
        markerfacecolor="none",
        label="transfer matrix",
        color="tab:green",
        linewidth=1.0,
    )
    incident_frequency = np.asarray(incident["frequency"], dtype=np.float64)
    incident_power = np.asarray(incident["power"], dtype=np.float64)
    valid = (
        np.isfinite(incident_frequency)
        & np.isfinite(incident_power)
        & (incident_frequency > 0.0)
        & (incident_frequency >= ranges["fplot_min"])
        & (incident_frequency <= ranges["fplot_max"])
    )
    source_axis.plot(
        incident_frequency[valid] / 1e12,
        incident_power[valid] / np.max(incident_power),
        linestyle="--",
        linewidth=1.2,
        label="measured incident power",
        color="tab:red",
    )
    reflectance_axis.axvline(ranges["f0"] / 1e12, linestyle="--", linewidth=1.2, color="k", label=r"$f_0$")
    reflectance_axis.axvline(
        ranges["fhm_lo"] / 1e12,
        linestyle="-.",
        linewidth=1.0,
        color="k",
        label="incident half-max",
    )
    reflectance_axis.axvline(ranges["fhm_hi"] / 1e12, linestyle="-.", linewidth=1.0, color="k")
    reflectance_axis.set_xlim(ranges["fplot_min"] / 1e12, ranges["fplot_max"] / 1e12)
    reflectance_axis.set_ylim(0.0, 1.05)
    source_axis.set_ylim(0.0, 1.05)
    reflectance_axis.set_xlabel("frequency (THz)")
    reflectance_axis.set_ylabel(r"$R(f)$")
    source_axis.set_ylabel(r"normalized incident-monitor $|\mathrm{FFT}|^2$", color="tab:red")
    reflectance_axis.set_title("Periodic Reflectance: FDTD vs Transfer Matrix")
    reflectance_axis.grid(True, alpha=0.3)
    lines_r, labels_r = reflectance_axis.get_legend_handles_labels()
    lines_s, labels_s = source_axis.get_legend_handles_labels()
    reflectance_axis.legend(lines_r + lines_s, labels_r + labels_s, loc="best")
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    np.savez_compressed(
        output / "periodic_transfer_matrix_comparison.npz",
        frequency_hz=frequency_hz,
        fdtd_reflectance=fdtd_reflectance,
        transfer_matrix_reflectance=transfer_reflectance,
        absolute_error=np.abs(fdtd_reflectance - transfer_reflectance),
        rms_error=np.asarray(float(np.sqrt(np.mean((fdtd_reflectance - transfer_reflectance) ** 2)))),
        max_error=np.asarray(float(np.max(np.abs(fdtd_reflectance - transfer_reflectance)))),
        target_frequency_hz=target_frequency_hz,
        target_transfer_matrix_reflectance=target_transfer_reflectance,
        incident_monitor_frequency_hz=incident_frequency,
        incident_monitor_fft_power=incident_power,
    )
    return path


def test_periodic_grating_matches_independent_transfer_matrix(validation_dir) -> None:
    config = _config()
    reference = run_empty_reference(config)
    density = initialize_density(config)
    result = run_fdtd(config, density=density, reference_refl_monitor=reference.refl_monitor)
    spectrum = reflectance_spectrum(result, reference)
    incident, ranges = _spectral_context(config, reference)
    band = (spectrum["frequency"] >= ranges["fhm_lo"]) & (spectrum["frequency"] <= ranges["fhm_hi"])
    frequency = np.asarray(spectrum["frequency"][band], dtype=np.float64)
    fdtd = np.asarray(spectrum["reflectance_f"][band], dtype=np.float64)
    eps_layers = config.materials.eps_background + density * (
        config.materials.eps_design - config.materials.eps_background
    )
    transfer = np.asarray(
        [
            _transfer_matrix_reflectance(
                eps_layers,
                config.grid.dx,
                float(value),
                config.materials.eps_background,
                config.materials.eps_background,
            )
            for value in frequency
        ]
    )
    params = source_parameters(config.source, result.dt)
    targets = np.asarray([params.f_half_lo, params.f0, params.f_half_hi])
    target_transfer = np.asarray(
        [
            _transfer_matrix_reflectance(
                eps_layers,
                config.grid.dx,
                float(value),
                config.materials.eps_background,
                config.materials.eps_background,
            )
            for value in targets
        ]
    )
    error = np.abs(fdtd - transfer)
    assert len(frequency) >= 3
    assert float(np.sqrt(np.mean(error**2))) < 1e-2
    assert float(np.max(error)) < 4e-2
    for target, expected in zip(targets, target_transfer, strict=True):
        if frequency[0] <= target <= frequency[-1]:
            assert float(np.interp(target, frequency, fdtd)) == pytest.approx(float(expected), abs=1e-2)
    assert _save_transfer_matrix_plot(
        validation_dir, frequency, fdtd, transfer, incident, targets, target_transfer, ranges
    ).exists()


def _save_resolution_plot(
    validation_dir: Path,
    coarse_spectrum: dict,
    fine_spectrum: dict,
    incident: dict,
    ranges: dict[str, float],
    coarse_eta_r: float,
    fine_eta_r: float,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = validation_dir / "resolution_rerun"
    output.mkdir(parents=True, exist_ok=True)
    path = output / "periodic_resolution_rerun_20nm_10nm_comparison.png"
    figure, reflectance_axis = plt.subplots(figsize=(5.0, 4.0))
    source_axis = reflectance_axis.twinx()
    reflectance_axis.plot(
        coarse_spectrum["frequency"] / 1e12,
        coarse_spectrum["reflectance_f"],
        label=rf"20 nm FDTD, $\eta_r={coarse_eta_r:.4f}$",
        color="tab:blue",
    )
    reflectance_axis.plot(
        fine_spectrum["frequency"] / 1e12,
        fine_spectrum["reflectance_f"],
        label=rf"10 nm rerun, $\eta_r={fine_eta_r:.4f}$",
        color="tab:orange",
        linestyle="--",
        linewidth=1.1,
    )
    incident_frequency = np.asarray(incident["frequency"], dtype=np.float64)
    incident_power = np.asarray(incident["power"], dtype=np.float64)
    visible = (
        (incident_frequency >= ranges["fplot_min"])
        & (incident_frequency <= ranges["fplot_max"])
        & np.isfinite(incident_power)
    )
    source_axis.plot(
        incident_frequency[visible] / 1e12,
        incident_power[visible] / np.max(incident_power),
        linestyle="--",
        linewidth=1.2,
        label="measured incident power",
        color="tab:red",
    )
    reflectance_axis.axvline(ranges["f0"] / 1e12, linestyle="--", linewidth=1.2, color="k", label=r"$f_0$")
    reflectance_axis.axvline(
        ranges["fhm_lo"] / 1e12,
        linestyle="-.",
        linewidth=1.0,
        color="k",
        label="incident half-max",
    )
    reflectance_axis.axvline(ranges["fhm_hi"] / 1e12, linestyle="-.", linewidth=1.0, color="k")
    reflectance_axis.set_xlim(ranges["fplot_min"] / 1e12, ranges["fplot_max"] / 1e12)
    reflectance_axis.set_ylim(0.0, 1.05)
    source_axis.set_ylim(0.0, 1.05)
    reflectance_axis.set_xlabel("frequency (THz)")
    reflectance_axis.set_ylabel(r"$R(f)$")
    source_axis.set_ylabel("normalized incident power", color="tab:red")
    reflectance_axis.set_title("Periodic Grating Resolution Rerun")
    reflectance_axis.grid(True, alpha=0.3)
    lines_r, labels_r = reflectance_axis.get_legend_handles_labels()
    lines_s, labels_s = source_axis.get_legend_handles_labels()
    reflectance_axis.legend(lines_r + lines_s, labels_r + labels_s, loc="best")
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    np.savez_compressed(
        output / "periodic_resolution_rerun_20nm_10nm_comparison.npz",
        coarse_frequency_hz=coarse_spectrum["frequency"],
        coarse_reflectance=coarse_spectrum["reflectance_f"],
        fine_frequency_hz=fine_spectrum["frequency"],
        fine_reflectance=fine_spectrum["reflectance_f"],
        coarse_eta_r=np.asarray(coarse_eta_r),
        fine_eta_r=np.asarray(fine_eta_r),
    )
    return path


def test_periodic_20nm_design_is_stable_in_10nm_rerun(validation_dir) -> None:
    coarse = _config()
    reference_coarse = run_empty_reference(coarse)
    density_coarse = initialize_density(coarse)
    result_coarse = run_fdtd(coarse, density=density_coarse, reference_refl_monitor=reference_coarse.refl_monitor)
    spectrum_coarse = reflectance_spectrum(result_coarse, reference_coarse)

    fine = scaled_config(coarse, 10e-9)
    density_fine = resample_density(density_coarse, fine.geometry.slab_i1 - fine.geometry.slab_i0)
    reference_fine = run_empty_reference(fine)
    result_fine = run_fdtd(fine, density=density_fine, reference_refl_monitor=reference_fine.refl_monitor)
    spectrum_fine = reflectance_spectrum(result_fine, reference_fine)
    coarse_metrics = energy_fractions(result_coarse, reference_coarse)
    fine_metrics = energy_fractions(result_fine, reference_fine)
    eta_r_coarse = coarse_metrics["eta_r"]
    eta_r_fine = fine_metrics["eta_r"]
    assert coarse_metrics["eta_r"] + coarse_metrics["eta_t"] == pytest.approx(1.0, abs=5e-3)
    assert fine_metrics["eta_r"] + fine_metrics["eta_t"] == pytest.approx(1.0, abs=5e-3)
    assert abs(eta_r_fine - eta_r_coarse) < 0.02
    incident, ranges = _spectral_context(coarse, reference_coarse)
    half_band = (spectrum_coarse["frequency"] >= ranges["fhm_lo"]) & (spectrum_coarse["frequency"] <= ranges["fhm_hi"])
    coarse_frequency = np.asarray(spectrum_coarse["frequency"][half_band], dtype=np.float64)
    coarse_reflectance = np.asarray(spectrum_coarse["reflectance_f"][half_band], dtype=np.float64)
    fine_on_coarse = np.interp(
        coarse_frequency,
        np.asarray(spectrum_fine["frequency"], dtype=np.float64),
        np.asarray(spectrum_fine["reflectance_f"], dtype=np.float64),
    )
    spectral_error = np.abs(fine_on_coarse - coarse_reflectance)
    assert float(np.sqrt(np.mean(spectral_error**2))) < 0.01
    assert float(np.max(spectral_error)) < 0.03
    assert _save_resolution_plot(
        validation_dir,
        spectrum_coarse,
        spectrum_fine,
        incident,
        ranges,
        eta_r_coarse,
        eta_r_fine,
    ).exists()


def test_empty_domain_source_and_incident_monitor_match(validation_dir) -> None:
    config = _config()
    reference = run_empty_reference(config)
    _, source_waveform = build_source_waveform(config)
    source = signal_spectrum(source_waveform, reference.dt)
    incident = signal_spectrum(reference.inc_monitor, reference.dt)
    frequency = np.asarray(incident["frequency"], dtype=np.float64)
    source_power = np.asarray(source["power"], dtype=np.float64)
    incident_power = np.asarray(incident["power"], dtype=np.float64)
    source_f_lo, source_f_hi, _ = fwhm_bounds(frequency, source_power)
    incident_f_lo, incident_f_hi, _ = fwhm_bounds(frequency, incident_power)
    df = float(frequency[1] - frequency[0])
    # The analytical waveform and propagated monitor may select adjacent FFT
    # bins at a half-maximum crossing. Allow one bin plus subtraction roundoff.
    one_bin = df * (1.0 + 1e-12)
    assert abs(source_f_lo - incident_f_lo) <= one_bin
    assert abs(source_f_hi - incident_f_hi) <= one_bin
    source_norm = source_power / np.max(source_power)
    incident_norm = incident_power / np.max(incident_power)
    band = (frequency >= incident_f_lo) & (frequency <= incident_f_hi)
    difference = incident_norm[band] - source_norm[band]
    assert float(np.sqrt(np.mean(difference**2))) < 0.015
    assert float(np.max(np.abs(difference))) < 0.03

    source_centered = source_waveform - float(np.mean(source_waveform))
    incident_centered = reference.inc_monitor - float(np.mean(reference.inc_monitor))
    correlation = np.correlate(incident_centered, source_centered, mode="full")
    lag = int(np.argmax(correlation) - (len(source_centered) - 1))
    if lag >= 0:
        compare_source = source_waveform[: len(source_waveform) - lag]
        compare_incident = reference.inc_monitor[lag:]
    else:
        compare_source = source_waveform[-lag:]
        compare_incident = reference.inc_monitor[: len(reference.inc_monitor) + lag]
    scale = float(
        np.dot(compare_incident, compare_source) / max(float(np.dot(compare_incident, compare_incident)), 1e-30)
    )
    aligned_incident = scale * compare_incident
    residual = aligned_incident - compare_source
    compare_time = reference.t_monitor[: len(compare_source)]
    active = np.flatnonzero(np.abs(compare_source) >= 1e-3 * np.max(np.abs(compare_source)))
    pad = max(2, int(0.08 * len(active)))
    window = slice(max(0, int(active[0]) - pad), min(len(compare_source), int(active[-1]) + pad + 1))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = validation_dir / "incident_source_comparison"
    output.mkdir(parents=True, exist_ok=True)
    path = output / "source_vs_incident_monitor.png"
    figure = plt.figure(figsize=(8.0, 4.8))
    grid = figure.add_gridspec(2, 2, height_ratios=[3.0, 1.05], hspace=0.34, wspace=0.28)
    time_axis = figure.add_subplot(grid[0, 0])
    spectrum_axis = figure.add_subplot(grid[0, 1])
    time_residual_axis = figure.add_subplot(grid[1, 0], sharex=time_axis)
    spectrum_residual_axis = figure.add_subplot(grid[1, 1], sharex=spectrum_axis)
    time_axis.plot(compare_time[window] * 1e15, compare_source[window], label=r"source waveform $s(t)$", linewidth=0.9)
    time_axis.plot(
        compare_time[window] * 1e15,
        aligned_incident[window],
        label="incident monitor, delayed + scaled",
        linewidth=0.9,
        linestyle="--",
    )
    time_axis.set(xlabel="aligned time (fs)", ylabel="amplitude", title="Time Trace Comparison")
    time_axis.grid(True, alpha=0.3)
    time_axis.legend(fontsize="small")
    time_residual_axis.plot(compare_time[window] * 1e15, residual[window], color="0.25", linewidth=0.9)
    time_residual_axis.axhline(0.0, color="0.6", linestyle="--", linewidth=0.8)
    time_residual_axis.set(xlabel="aligned time (fs)", ylabel="inc - src")
    time_residual_axis.grid(True, alpha=0.3)
    positive = frequency > 0.0
    spectrum_axis.plot(frequency[positive] / 1e12, source_norm[positive], label=r"source waveform $s(t)$")
    spectrum_axis.plot(
        frequency[positive] / 1e12,
        incident_norm[positive],
        label="measured incident monitor",
        linestyle="--",
    )
    spectrum_axis.axvline(source_f_lo / 1e12, color="tab:blue", linestyle=":", label="source half-max")
    spectrum_axis.axvline(source_f_hi / 1e12, color="tab:blue", linestyle=":")
    spectrum_axis.axvline(incident_f_lo / 1e12, color="tab:orange", linestyle="-.", label="incident half-max")
    spectrum_axis.axvline(incident_f_hi / 1e12, color="tab:orange", linestyle="-.")
    spectrum_axis.set_xlim((incident_f_lo - 8 * df) / 1e12, (incident_f_hi + 8 * df) / 1e12)
    spectrum_axis.set_ylim(0.0, 1.05)
    spectrum_axis.set(ylabel="normalized FFT power", title="Power Spectrum Comparison")
    spectrum_axis.grid(True, alpha=0.3)
    spectrum_axis.legend(fontsize="small")
    spectrum_axis.text(
        0.02,
        0.05,
        f"RMS diff={np.sqrt(np.mean(difference**2)):.3e}\nmax diff={np.max(np.abs(difference)):.3e}",
        transform=spectrum_axis.transAxes,
        fontsize=8,
        va="bottom",
        bbox={"facecolor": "white", "edgecolor": "0.8", "alpha": 0.85},
    )
    spectrum_residual_axis.plot(
        frequency[positive] / 1e12,
        incident_norm[positive] - source_norm[positive],
        color="0.25",
    )
    spectrum_residual_axis.axhline(0.0, color="0.6", linestyle="--", linewidth=0.8)
    spectrum_residual_axis.set(xlabel="frequency (THz)", ylabel="inc - src")
    spectrum_residual_axis.grid(True, alpha=0.3)
    figure.savefig(path, dpi=200)
    plt.close(figure)
    np.savez_compressed(
        output / "source_vs_incident_monitor.npz",
        frequency_hz=frequency,
        source_waveform_fft_power_normalized=source_norm,
        incident_monitor_fft_power_normalized=incident_norm,
        aligned_time_s=compare_time,
        aligned_source_waveform=compare_source,
        aligned_incident_monitor=aligned_incident,
        aligned_time_residual=residual,
        incident_alignment_lag_samples=np.asarray(lag),
        rms_difference_in_incident_half_band=np.asarray(float(np.sqrt(np.mean(difference**2)))),
        max_difference_in_incident_half_band=np.asarray(float(np.max(np.abs(difference)))),
    )
    assert path.exists()


def test_empty_domain_source_is_right_going_and_energy_balanced() -> None:
    config = _config()
    reference = run_empty_reference(config)
    dt = reference.dt
    left_energy = float(dt * np.sum(reference.refl_monitor**2))
    incident_energy = float(dt * np.sum(reference.inc_monitor**2))
    transmitted_energy = float(dt * np.sum(reference.trans_monitor**2))
    assert left_energy / max(incident_energy, 1e-30) < 5e-3
    assert (left_energy + transmitted_energy) / max(incident_energy, 1e-30) == pytest.approx(1.0, abs=5e-3)
