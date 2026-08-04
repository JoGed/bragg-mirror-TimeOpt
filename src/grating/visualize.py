"""Plotting helpers for compact scientific run artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from grating.artifacts import density_path, reflectance_frequency_path
from grating.config import RunConfig
from grating.constants import C0
from grating.constraints import AutocorrelationTerms
from grating.density import assert_binary_density
from grating.fdtd import FDTDResult
from grating.grid import time_step
from grating.io import save_plot_data
from grating.materials import non_discreteness
from grating.objectives import ObjectiveTerms, energy_fractions, reflectance_spectrum
from grating.source import excitation_diagnostics, fwhm_bounds, signal_spectrum, source_parameters

TRUSTED_PLOT_POWER_FLOOR = 0.05


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def compute_excitation_plot_ranges(
    config: RunConfig,
    diag: dict[str, Any],
    trusted_power_floor: float = TRUSTED_PLOT_POWER_FLOOR,
) -> dict[str, float]:
    """Return source-waveform plot ranges for spectral figures."""
    params = diag["params"]
    frequency = np.asarray(diag["frequency"], dtype=np.float64)
    power = np.asarray(diag["power"], dtype=np.float64)
    return compute_power_plot_ranges(
        config,
        frequency,
        power,
        fwhm_lo=float(diag["fwhm_lo"]),
        fwhm_hi=float(diag["fwhm_hi"]),
        half_max=float(diag["half_max"]),
        f0=float(params.f0),
        trusted_power_floor=trusted_power_floor,
    )


def compute_power_plot_ranges(
    config: RunConfig,
    frequency: np.ndarray,
    power: np.ndarray,
    *,
    fwhm_lo: float,
    fwhm_hi: float,
    half_max: float,
    f0: float | None = None,
    trusted_power_floor: float = TRUSTED_PLOT_POWER_FLOOR,
) -> dict[str, float]:
    """Return trusted plot ranges and band markers for a positive-frequency power spectrum."""
    frequency = np.asarray(frequency, dtype=np.float64)
    power = np.asarray(power, dtype=np.float64)
    valid = frequency > 0.0
    f_pos = frequency[valid]
    power_pos = power[valid]
    if f0 is None:
        f0 = float(source_parameters(config.source, time_step(config.grid)).f0)
    f0 = float(f0)

    if len(f_pos) == 0:
        fplot_min = max(0.0, 0.8 * f0)
        fplot_max = 1.2 * f0
    else:
        power_max = max(float(np.max(power_pos)), 1e-30)
        floor = float(trusted_power_floor)
        if not (0.0 < floor < 1.0):
            raise ValueError("trusted_power_floor must satisfy 0 < floor < 1.")
        normalized = power_pos / power_max
        trusted = normalized >= floor
        if np.any(trusted):
            i0 = int(np.argmax(trusted))
            i1 = int(len(trusted) - np.argmax(trusted[::-1]) - 1)
            fplot_min = float(f_pos[i0])
            fplot_max = float(f_pos[i1])
        else:
            fplot_min = max(0.0, 0.8 * f0)
            fplot_max = 1.2 * f0

    fplot_min_nonzero = max(fplot_min, 1e-30)
    wl_plot_min_nm = (C0 / fplot_max) * 1e9
    wl_plot_max_nm = (C0 / fplot_min_nonzero) * 1e9
    params = source_parameters(config.source, time_step(config.grid))
    return {
        "fplot_min": float(fplot_min),
        "fplot_max": float(fplot_max),
        "trusted_plot_f_min": float(fplot_min),
        "trusted_plot_f_max": float(fplot_max),
        "trusted_power_floor": float(trusted_power_floor),
        "plot_range_definition": "positive-frequency bins where normalized plotted power is at least trusted_power_floor",
        "wl_plot_min_nm": float(wl_plot_min_nm),
        "wl_plot_max_nm": float(wl_plot_max_nm),
        "fhm_lo": float(fwhm_lo),
        "fhm_hi": float(fwhm_hi),
        "f0": f0,
        "wl0_nm": float(config.source.center_wavelength * 1e9),
        "wl_half_lo_nm": float(params.lam_half_lo * 1e9),
        "wl_half_hi_nm": float(params.lam_half_hi * 1e9),
        "half_max": float(half_max),
    }


def source_waveform_time_window(time_s: np.ndarray, signal: np.ndarray, threshold_fraction: float = 1e-3) -> slice:
    """Return a compact source-waveform plot window while preserving full FFT arrays."""
    time_s = np.asarray(time_s, dtype=np.float64)
    signal = np.asarray(signal, dtype=np.float64)
    if len(time_s) == 0 or len(signal) == 0:
        return slice(0, len(signal))
    peak = float(np.max(np.abs(signal)))
    if peak <= 0.0:
        return slice(0, len(signal))
    active = np.flatnonzero(np.abs(signal) >= threshold_fraction * peak)
    if len(active) == 0:
        return slice(0, len(signal))
    pad = max(2, int(np.ceil(0.08 * len(active))))
    start = max(0, int(active[0]) - pad)
    stop = min(len(signal), int(active[-1]) + pad + 1)
    return slice(start, stop)


def _save_figure(fig: Any, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight")


def _normalized_positive_power(frequency_hz: np.ndarray, power: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    frequency_hz = np.asarray(frequency_hz, dtype=np.float64)
    power = np.asarray(power, dtype=np.float64)
    valid = (frequency_hz > 0.0) & np.isfinite(frequency_hz) & np.isfinite(power)
    if not np.any(valid):
        return frequency_hz[valid], power[valid]
    power_valid = power[valid]
    scale = float(np.max(power_valid))
    if scale <= 0.0:
        return frequency_hz[valid], power_valid
    return frequency_hz[valid], power_valid / scale


def chirped_design_label(kind: str | None) -> str:
    """Return compact plot label for an explicit analytical chirped design kind."""
    if kind == "chirped_g":
        return "G-linear chirp"
    return "chirped reference"


def _add_binary_density_colorbar(fig, ax, ylabel: str | None = None) -> None:
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    fig.canvas.draw()
    bbox = ax.get_position()
    width = 0.08 / fig.get_figwidth()
    gap = 0.12 / fig.get_figwidth()
    cax = fig.add_axes([bbox.x0 - gap - width, bbox.y0, width, bbox.height])
    sm = ScalarMappable(norm=Normalize(vmin=0.0, vmax=1.0), cmap="gray_r")
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation="vertical", ticks=[0.0, 1.0])
    cbar.ax.set_yticklabels(["0", "1"])
    cbar.ax.yaxis.set_ticks_position("left")
    cbar.ax.yaxis.set_label_position("left")
    cbar.ax.tick_params(length=0, pad=2)
    cbar.outline.set_linewidth(0.6)
    if ylabel is not None:
        cbar.ax.set_ylabel(ylabel, labelpad=4)


def plot_reconstruction_reflectance_comparison(
    output_path: Path,
    *,
    x_nm: np.ndarray,
    rho_original: np.ndarray,
    rho_reconstructed: np.ndarray,
    original_frequency_hz: np.ndarray,
    original_reflectance: np.ndarray,
    reconstructed_frequency_hz: np.ndarray,
    reconstructed_reflectance: np.ndarray,
    incident_frequency_hz: np.ndarray,
    incident_power: np.ndarray,
    ranges: dict[str, float],
    original_eta_r: float | None = None,
    reconstructed_eta_r: float | None = None,
    chirped_frequency_hz: np.ndarray | None = None,
    chirped_reflectance: np.ndarray | None = None,
    chirped_eta_r: float | None = None,
    original_label: str = "original",
    reconstructed_label: str = "reconstructed",
    chirped_label: str = "chirped",
    title: str = "Reconstructed Density Used for FDTD",
    save_data: bool = True,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Plot density and reflectance comparison for a reconstructed design."""
    plt = _pyplot()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    x_um = np.asarray(x_nm, dtype=np.float64) * 1e-3
    rho_original = np.asarray(rho_original, dtype=np.float64)
    rho_reconstructed = np.asarray(rho_reconstructed, dtype=np.float64)
    original_frequency_hz = np.asarray(original_frequency_hz, dtype=np.float64)
    original_reflectance = np.asarray(original_reflectance, dtype=np.float64)
    reconstructed_frequency_hz = np.asarray(reconstructed_frequency_hz, dtype=np.float64)
    reconstructed_reflectance = np.asarray(reconstructed_reflectance, dtype=np.float64)
    incident_frequency_hz = np.asarray(incident_frequency_hz, dtype=np.float64)
    incident_power = np.asarray(incident_power, dtype=np.float64)
    chirped_frequency = None if chirped_frequency_hz is None else np.asarray(chirped_frequency_hz, dtype=np.float64)
    chirped_r = None if chirped_reflectance is None else np.asarray(chirped_reflectance, dtype=np.float64)
    incident_f_positive, incident_power_normalized = _normalized_positive_power(incident_frequency_hz, incident_power)
    positive_power = incident_power[
        (incident_frequency_hz > 0.0) & np.isfinite(incident_frequency_hz) & np.isfinite(incident_power)
    ]
    incident_power_scale = float(np.max(positive_power)) if len(positive_power) > 0 else 0.0
    incident_power_normalized_full = (
        incident_power / incident_power_scale if incident_power_scale > 0.0 else incident_power
    )

    original_color = "tab:orange"
    reconstructed_color = "k"
    chirped_color = "0.45"
    fig, (ax_rho, ax_r) = plt.subplots(
        2,
        1,
        figsize=(4.8, 3.6),
        constrained_layout=True,
        gridspec_kw={"height_ratios": [0.5, 1.0]},
    )

    ax_rho.fill_between(
        x_um,
        0.0,
        rho_original,
        step="mid",
        color=original_color,
        alpha=1.0,
        linewidth=0,
        label=original_label,
    )
    ax_rho.fill_between(
        x_um,
        0.0,
        rho_reconstructed,
        step="mid",
        color=reconstructed_color,
        alpha=1.0,
        linewidth=0,
        label=reconstructed_label,
    )
    ax_rho.step(
        x_um,
        rho_reconstructed,
        color=reconstructed_color,
        linewidth=0.65,
        where="mid",
        alpha=1.0,
    )
    dx_um = float(x_um[1] - x_um[0]) if len(x_um) > 1 else 0.0
    ax_rho.set_xlim(float(x_um[0]) - 0.5 * dx_um, float(x_um[-1]) + 0.5 * dx_um)
    ax_rho.set_ylim(-0.05, 1.05)
    ax_rho.set_yticks([])
    ax_rho.set_title(title)
    ax_rho.grid(True, axis="y", alpha=0.25)
    ax_rho.legend(loc="best", fontsize="small")

    ax_s = ax_r.twinx()
    ax_r.plot(
        original_frequency_hz / 1e12,
        original_reflectance,
        color=original_color,
        linewidth=1.25,
        label=original_label,
    )
    ax_r.plot(
        reconstructed_frequency_hz / 1e12,
        reconstructed_reflectance,
        color=reconstructed_color,
        linewidth=1.25,
        linestyle="--",
        label=reconstructed_label,
    )
    if chirped_frequency is not None and chirped_r is not None:
        ax_r.plot(
            chirped_frequency / 1e12,
            chirped_r,
            color=chirped_color,
            linewidth=1.15,
            alpha=0.9,
            linestyle=":",
            label=chirped_label,
        )
    visible_incident = (incident_f_positive >= ranges["fplot_min"]) & (incident_f_positive <= ranges["fplot_max"])
    if np.any(visible_incident):
        ax_s.plot(
            incident_f_positive[visible_incident] / 1e12,
            incident_power_normalized[visible_incident],
            color="tab:red",
            linestyle=":",
            linewidth=1.1,
            label="measured incident power",
        )
    if np.isfinite(ranges["fhm_lo"]):
        ax_r.axvline(ranges["fhm_lo"] / 1e12, color="k", linestyle="-.", linewidth=0.9, label="incident half-max")
    if np.isfinite(ranges["fhm_hi"]):
        ax_r.axvline(ranges["fhm_hi"] / 1e12, color="k", linestyle="-.", linewidth=0.9)
    ax_r.set_xlim(ranges["fplot_min"] / 1e12, ranges["fplot_max"] / 1e12)
    ax_r.set_ylim(0.0, 1.05)
    ax_s.set_ylim(0.0, 1.05)
    ax_r.set_xlabel("frequency (THz)")
    ax_r.set_ylabel(r"$R(f)$")
    ax_s.set_ylabel("normalized incident power", color="tab:red")
    ax_r.grid(True, alpha=0.25)
    metric_fontsize = "x-small"
    text_items = [
        (original_eta_r, original_label, original_color, 0.02, "left"),
        (reconstructed_eta_r, reconstructed_label, reconstructed_color, 0.44, "center"),
        (chirped_eta_r, chirped_label, chirped_color, 0.98, "right"),
    ]
    for value, label, color, x_pos, ha in text_items:
        if value is not None and np.isfinite(float(value)):
            ax_r.text(
                x_pos,
                1.03,
                rf"{label} $\eta_{{\mathrm{{r}}}}$={float(value):.3f}",
                transform=ax_r.transAxes,
                color=color,
                fontsize=metric_fontsize,
                ha=ha,
                va="bottom",
                clip_on=False,
            )
    lines_r, labels_r = ax_r.get_legend_handles_labels()
    lines_s, labels_s = ax_s.get_legend_handles_labels()
    ax_r.legend(lines_r + lines_s, labels_r + labels_s, loc="best", fontsize="small")
    fig.align_ylabels([ax_rho, ax_r])
    _add_binary_density_colorbar(fig, ax_rho, ylabel=r"$\rho_\mathrm{phys}$")

    _save_figure(fig, output_path)
    plt.close(fig)

    if save_data:
        save_plot_data(
            output_path,
            {
                "plot_kind": "reconstruction_reflectance_comparison",
                "plot_data": ranges,
                **({} if metadata is None else metadata),
            },
            {
                "x_nm": x_nm,
                "rho_original": rho_original,
                "rho_reconstructed": rho_reconstructed,
                "original_frequency_hz": original_frequency_hz,
                "original_reflectance": original_reflectance,
                "reconstructed_frequency_hz": reconstructed_frequency_hz,
                "reconstructed_reflectance": reconstructed_reflectance,
                "chirped_frequency_hz": chirped_frequency,
                "chirped_reflectance": chirped_r,
                "chirped_label": None if chirped_frequency is None else np.asarray(chirped_label),
                "original_eta_r": None if original_eta_r is None else np.asarray(float(original_eta_r)),
                "reconstructed_eta_r": None if reconstructed_eta_r is None else np.asarray(float(reconstructed_eta_r)),
                "chirped_eta_r": None if chirped_eta_r is None else np.asarray(float(chirped_eta_r)),
                "incident_monitor_frequency_hz": incident_frequency_hz,
                "incident_monitor_fft_power": incident_power,
                "incident_monitor_fft_power_normalized": incident_power_normalized_full,
                "incident_monitor_positive_frequency_hz": incident_f_positive,
                "incident_monitor_positive_fft_power_normalized": incident_power_normalized,
            },
        )
    return output_path


def _density_from_npz(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    with np.load(path, allow_pickle=False) as data:
        if "density" not in data:
            raise KeyError(f"{path} does not contain the canonical 'density' array.")
        density = np.asarray(data["density"], dtype=np.float64).ravel()
        x_nm = np.asarray(data["x_nm"], dtype=np.float64).ravel() if "x_nm" in data else None
    return assert_binary_density(density, label=f"density in {path}"), x_nm


def _reflectance_artifact(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {
            "frequency_hz": np.asarray(data["frequency_hz"], dtype=np.float64),
            "reflectance_f": np.asarray(data["reflectance_f"], dtype=np.float64),
            "incident_frequency_hz": np.asarray(data["incident_monitor_frequency_hz"], dtype=np.float64),
            "incident_power": np.asarray(data["incident_monitor_fft_power"], dtype=np.float64),
            "design_eta_r": np.asarray(data["design_eta_r"], dtype=np.float64)
            if "design_eta_r" in data
            else np.asarray(np.nan),
        }


def plot_reconstruction_comparison_from_artifacts(
    config: RunConfig,
    parent_run_dir: Path,
    reconstructed_run_dir: Path,
    *,
    reconstructed_density_npz: Path | None = None,
    output_name: str = "reconstruction_comparison",
) -> Path | None:
    """Create an original-vs-reconstructed comparison plot from saved run artifacts."""
    if not config.outputs.save_plots:
        return None
    parent_run_dir = Path(parent_run_dir)
    reconstructed_run_dir = Path(reconstructed_run_dir)
    parent_density_path = density_path(parent_run_dir)
    parent_reflectance_path = reflectance_frequency_path(parent_run_dir)
    reconstructed_reflectance_path = reflectance_frequency_path(reconstructed_run_dir)
    if reconstructed_density_npz is None:
        reconstructed_density_npz = density_path(reconstructed_run_dir)
    else:
        reconstructed_density_npz = Path(reconstructed_density_npz)
    if (
        not parent_density_path.exists()
        or not parent_reflectance_path.exists()
        or not reconstructed_reflectance_path.exists()
    ):
        return None
    if not reconstructed_density_npz.exists():
        return None

    rho_original, x_nm = _density_from_npz(parent_density_path)
    rho_reconstructed, x_rec_nm = _density_from_npz(reconstructed_density_npz)
    if x_nm is None:
        x_nm = x_rec_nm
    if x_nm is None:
        x_nm = (
            (np.arange(config.geometry.slab_i1 - config.geometry.slab_i0, dtype=np.float64) + 0.5)
            * config.grid.dx
            * 1e9
        )
    parent_reflectance = _reflectance_artifact(parent_reflectance_path)
    reconstructed_reflectance = _reflectance_artifact(reconstructed_reflectance_path)
    incident_fwhm_lo, incident_fwhm_hi, incident_half_max = fwhm_bounds(
        parent_reflectance["incident_frequency_hz"],
        parent_reflectance["incident_power"],
    )
    ranges = compute_power_plot_ranges(
        config,
        parent_reflectance["incident_frequency_hz"],
        parent_reflectance["incident_power"],
        fwhm_lo=incident_fwhm_lo,
        fwhm_hi=incident_fwhm_hi,
        half_max=incident_half_max,
    )
    return plot_reconstruction_reflectance_comparison(
        reconstructed_run_dir / f"{output_name}.{config.outputs.plot_format}",
        x_nm=x_nm,
        rho_original=rho_original,
        rho_reconstructed=rho_reconstructed,
        original_frequency_hz=parent_reflectance["frequency_hz"],
        original_reflectance=parent_reflectance["reflectance_f"],
        reconstructed_frequency_hz=reconstructed_reflectance["frequency_hz"],
        reconstructed_reflectance=reconstructed_reflectance["reflectance_f"],
        incident_frequency_hz=parent_reflectance["incident_frequency_hz"],
        incident_power=parent_reflectance["incident_power"],
        ranges=ranges,
        original_eta_r=float(np.asarray(parent_reflectance["design_eta_r"]).item()),
        reconstructed_eta_r=float(np.asarray(reconstructed_reflectance["design_eta_r"]).item()),
        original_label="parent",
        reconstructed_label="reconstructed",
        title="Parent and Reconstructed Density",
        save_data=config.outputs.save_plot_data,
        metadata={
            "parent_run_dir": str(parent_run_dir),
            "reconstructed_run_dir": str(reconstructed_run_dir),
            "reconstructed_density_npz": str(reconstructed_density_npz),
        },
    )


def plot_source_diagnostics(config: RunConfig, output_dir: Path) -> Path | None:
    """Plot sampled source waveform and its full-length FFT power spectrum."""
    if not config.outputs.save_plots or not config.outputs.plot_source:
        return None
    plt = _pyplot()
    diag = excitation_diagnostics(config)
    ranges = compute_excitation_plot_ranges(config, diag)
    params = diag["params"]
    path = output_dir / f"excitation_diagnostics.{config.outputs.plot_format}"
    time_fs = np.asarray(diag["time"], dtype=np.float64) * 1e15
    signal = np.asarray(diag["signal"], dtype=np.float64)
    frequency_thz = np.asarray(diag["frequency"], dtype=np.float64) / 1e12
    power = np.asarray(diag["power"], dtype=np.float64)
    power_normalized = power / np.max(power) if len(power) > 0 and np.max(power) > 0.0 else power
    frequency_hz = np.asarray(diag["frequency"], dtype=np.float64)
    valid = frequency_hz > 0.0
    time_window = source_waveform_time_window(np.asarray(diag["time"], dtype=np.float64), signal)
    plot_time_fs = time_fs[time_window]
    plot_signal = signal[time_window]

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.2))

    axes[0].plot(plot_time_fs, plot_signal, linewidth=0.8)
    axes[0].set_xlabel("time (fs)")
    axes[0].set_ylabel(r"$s(t)$")
    axes[0].set_title("Source waveform")
    axes[0].grid(True, alpha=0.3)

    half_max_band = valid & (frequency_hz >= ranges["fhm_lo"]) & (frequency_hz <= ranges["fhm_hi"])
    if np.any(half_max_band):
        axes[1].fill_between(
            frequency_hz[half_max_band] / 1e12,
            power_normalized[half_max_band],
            0.0,
            color="tab:blue",
            alpha=0.25,
            zorder=1,
        )
    axes[1].plot(frequency_thz, power_normalized, zorder=2, linewidth=1.0)
    axes[1].axvline(ranges["f0"] / 1e12, linestyle="--", linewidth=1.2, label="f0")
    if np.isfinite(ranges["fhm_lo"]):
        axes[1].axvline(ranges["fhm_lo"] / 1e12, linestyle="-.", linewidth=1.0, label="source half-max f")
    if np.isfinite(ranges["fhm_hi"]):
        axes[1].axvline(ranges["fhm_hi"] / 1e12, linestyle="-.", linewidth=1.0)
    axes[1].set_xlim(ranges["fplot_min"] / 1e12, ranges["fplot_max"] / 1e12)
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_xlabel("frequency (THz)")
    axes[1].set_ylabel(r"Normalized $|\mathrm{FFT}(s)|^2$")
    axes[1].set_title("Source waveform spectrum")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    _save_figure(fig, path)
    plt.close(fig)
    if config.outputs.save_plot_data:
        save_plot_data(
            path,
            {
                "plot_kind": "excitation_diagnostics",
                "quantity": "source_waveform",
                "plot_data": ranges,
                "band_marker_definition": "source waveform FFT power half-maximum of the plotted power spectrum",
                "requested_half_band_lo_hz": float(params.f_half_lo),
                "requested_half_band_hi_hz": float(params.f_half_hi),
                "plotted_frequency_quantity": "normalized_source_waveform_fft_power",
                "spectrum_definition": "np.abs(np.fft.rfft(source_waveform))**2 over full grid.t_steps, normalized by max power for plotting",
                "s_definition": "sampled time-domain source waveform s(t), not an FDTD monitor field",
                "time_plot_start_s": float(np.asarray(diag["time"], dtype=np.float64)[time_window][0]),
                "time_plot_stop_s": float(np.asarray(diag["time"], dtype=np.float64)[time_window][-1]),
            },
            {
                "t_s": np.asarray(diag["time"], dtype=np.float64),
                "t_fs": time_fs,
                "source_waveform_t_s": np.asarray(diag["time"], dtype=np.float64),
                "source_waveform_t_fs": time_fs,
                "source_waveform_t_plot_s": np.asarray(diag["time"], dtype=np.float64)[time_window],
                "source_waveform_t_plot_fs": plot_time_fs,
                "source_waveform": signal,
                "source_waveform_plot": plot_signal,
                "frequency_hz": frequency_hz,
                "frequency_thz": frequency_thz,
                "source_waveform_fft_power": power,
                "source_waveform_fft_power_normalized": power_normalized,
                "source_waveform_fft_magnitude": np.asarray(diag["magnitude"], dtype=np.float64),
                "wavelength_m": np.asarray(diag["wavelength"], dtype=np.float64),
                "wavelength_nm": np.asarray(diag["wavelength"], dtype=np.float64) * 1e9,
                "source_waveform_fft_power_by_wavelength": np.asarray(diag["power_wavelength"], dtype=np.float64),
                "source_waveform_fft_magnitude_by_wavelength": np.asarray(
                    diag["magnitude_wavelength"], dtype=np.float64
                ),
                "source_signal": signal,
                "source_fft_power": power,
                "source_fft_power_normalized": power_normalized,
                "source_fft_magnitude": np.asarray(diag["magnitude"], dtype=np.float64),
                "source_fft_power_by_wavelength": np.asarray(diag["power_wavelength"], dtype=np.float64),
                "source_fft_magnitude_by_wavelength": np.asarray(diag["magnitude_wavelength"], dtype=np.float64),
            },
        )
    return path


def plot_density(
    config: RunConfig,
    output_dir: Path,
    density: np.ndarray,
    name: str = "density",
    comparison_density: np.ndarray | None = None,
    density_label: str = "density",
    comparison_label: str = "pre-threshold rho",
) -> Path | None:
    """Plot a one-dimensional density profile."""
    if not config.outputs.save_plots or not config.outputs.plot_density:
        return None
    plt = _pyplot()
    path = output_dir / f"{name}.{config.outputs.plot_format}"
    x_nm = (
        np.arange(len(density), dtype=np.float64) * config.grid.dx * 1e9
        + config.geometry.slab_i0 * config.grid.dx * 1e9
    )
    density = np.asarray(density, dtype=np.float64)
    fig, ax = plt.subplots(figsize=(9, 3.5))
    arrays = {"x_nm": x_nm, "density": density}
    if comparison_density is not None:
        comparison = np.asarray(comparison_density, dtype=np.float64)
        ax.plot(x_nm, comparison, linewidth=1.0, color="tab:orange", label=comparison_label)
        arrays["pre_threshold_density"] = comparison
    ax.plot(x_nm, density, linewidth=2.0, color="k", label=density_label)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("x (nm)")
    ax.set_ylabel(r"$\rho$")
    ax.set_title(f"{name.replace('_', ' ').title()}   $M_{{nd}}$ = {non_discreteness(density):.3f}%")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    _save_figure(fig, path)
    plt.close(fig)
    if config.outputs.save_plot_data:
        save_plot_data(
            path,
            {"plot_kind": "density_1d", "title": name, "non_discreteness_percent": non_discreteness(density)},
            arrays,
        )
    return path


def plot_setup(
    config: RunConfig,
    output_dir: Path,
    density: np.ndarray | None = None,
    name: str = "setup_initial",
    density_label: str = "initial",
) -> Path | None:
    """Plot the 1D FDTD setup: physical density with monitor/source positions."""
    if not config.outputs.save_plots:
        return None
    plt = _pyplot()
    path = output_dir / f"{name}.{config.outputs.plot_format}"
    x_nm = np.arange(config.grid.n, dtype=np.float64) * config.grid.dx * 1e9
    x_um = x_nm * 1e-3

    rho_full = np.zeros(config.grid.n, dtype=np.float64)
    if density is not None:
        i0 = config.geometry.slab_i0
        i1 = config.geometry.slab_i1
        rho_full[i0:i1] = np.asarray(density, dtype=np.float64).ravel()[: i1 - i0]

    fig, ax = plt.subplots(figsize=(7.2, 1.7))
    i0 = config.geometry.slab_i0
    i1 = config.geometry.slab_i1
    rho_design = rho_full[i0:i1]
    ax.imshow(
        rho_design[np.newaxis, :],
        aspect="auto",
        cmap="gray_r",
        vmin=0.0,
        vmax=1.0,
        extent=[x_um[i0], x_um[i1 - 1], 0.0, 1.0],
        interpolation="nearest",
    )
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([])

    ax.axvline(x_um[config.geometry.src_pos], linestyle="--", linewidth=1.0, color="tab:red", label="source")
    ax.axvline(
        x_um[config.geometry.refl_mon_pos],
        linestyle=":",
        linewidth=1.0,
        color="tab:blue",
        label="refl monitor",
    )
    ax.axvline(
        x_um[config.geometry.inc_mon_pos],
        linestyle="-.",
        linewidth=1.0,
        color="tab:purple",
        label="inc monitor",
    )
    ax.axvline(
        x_um[config.geometry.trans_mon_pos],
        linestyle="-",
        linewidth=1.0,
        color="tab:green",
        label="trans monitor",
    )
    ax.set_xlabel(r"x ($\mu$m)")
    ax.set_xlim(x_um[0], x_um[-1])
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize="small", framealpha=0.85)
    plt.tight_layout()
    _add_binary_density_colorbar(fig, ax, ylabel=r"$\rho_\mathrm{phys}$")
    _save_figure(fig, path)
    plt.close(fig)
    if config.outputs.save_plot_data:
        save_plot_data(
            path,
            {
                "plot_kind": "setup",
                "density_label": density_label,
                "src_pos": config.geometry.src_pos,
                "refl_mon_pos": config.geometry.refl_mon_pos,
                "inc_mon_pos": config.geometry.inc_mon_pos,
                "trans_mon_pos": config.geometry.trans_mon_pos,
                "slab_i0": config.geometry.slab_i0,
                "slab_i1": config.geometry.slab_i1,
            },
            {"x_nm": x_nm, "rho_full": rho_full},
        )
    return path


def plot_reflectance_time(
    config: RunConfig, output_dir: Path, result: FDTDResult, reference: FDTDResult
) -> Path | None:
    """Plot incident and reflected monitor traces."""
    if not config.outputs.save_plots or not config.outputs.plot_reflectance_time:
        return None
    if result.e_refl_monitor is None:
        return None
    plt = _pyplot()
    path = output_dir / f"reflectance_time.{config.outputs.plot_format}"
    t_fs = result.t_monitor[: len(result.e_refl_monitor)] * 1e15
    fig, ax = plt.subplots(1, 1, figsize=(7.2, 2.9))
    ax.plot(t_fs, result.e_refl_monitor, linewidth=0.8, label="reflected")
    ax.plot(t_fs, reference.inc_monitor[: len(t_fs)], linewidth=0.8, linestyle="-", label="incident", alpha=0.85)
    ax.set_xlabel("time (fs)")
    ax.set_ylabel("E")
    ax.set_title("Incident and reflected field")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    _save_figure(fig, path)
    plt.close(fig)
    if config.outputs.save_plot_data:
        save_plot_data(
            path,
            {"plot_kind": "reflectance_time"},
            {
                "t_fs": t_fs,
                "incident_signal": reference.inc_monitor[: len(t_fs)],
                "reflected_signal": result.e_refl_monitor,
                "transmitted_signal": result.trans_monitor[: len(t_fs)],
            },
        )
    return path


def plot_reflectance_frequency(
    config: RunConfig, output_dir: Path, result: FDTDResult, reference: FDTDResult
) -> Path | None:
    """Plot the design reflectance spectrum without an implicit comparator."""
    if not config.outputs.save_plots or not config.outputs.plot_reflectance_frequency:
        return None
    plt = _pyplot()
    spectrum = reflectance_spectrum(result, reference)
    metrics = energy_fractions(result, reference)
    incident_spec = signal_spectrum(reference.inc_monitor, reference.dt)
    incident_fwhm_lo, incident_fwhm_hi, incident_half_max = fwhm_bounds(
        np.asarray(incident_spec["frequency"], dtype=np.float64),
        np.asarray(incident_spec["power"], dtype=np.float64),
    )
    ranges = compute_power_plot_ranges(
        config,
        np.asarray(incident_spec["frequency"], dtype=np.float64),
        np.asarray(incident_spec["power"], dtype=np.float64),
        fwhm_lo=incident_fwhm_lo,
        fwhm_hi=incident_fwhm_hi,
        half_max=incident_half_max,
    )
    design_label = chirped_design_label(config.design.kind) if config.design.kind == "chirped_g" else "design"
    path = output_dir / f"reflectance_frequency.{config.outputs.plot_format}"
    reflectance_formula_label = (
        r"$R(f)=|\hat{E}_{\mathrm{refl}}(f)|^2"
        r"/|\hat{E}_{\mathrm{inc}}(f)|^2$"
    )
    f_incident = np.asarray(incident_spec["frequency"], dtype=np.float64)
    power_incident = np.asarray(incident_spec["power"], dtype=np.float64)
    valid_incident = f_incident > 0.0
    full_power_max = float(np.max(power_incident)) if len(power_incident) > 0 else 0.0
    trusted_incident_mask_full = (
        (f_incident > 0.0)
        & (power_incident >= TRUSTED_PLOT_POWER_FLOOR * max(full_power_max, 1e-30))
        & np.isfinite(power_incident)
    )
    f_incident = f_incident[valid_incident]
    power_incident = power_incident[valid_incident]
    trusted_incident_mask = trusted_incident_mask_full[valid_incident]
    trusted_reflectance = np.where(trusted_incident_mask, spectrum["reflectance_f"], np.nan)

    fig, ax_r = plt.subplots(1, 1, figsize=(5.0, 4.0))
    ax_s = ax_r.twinx()
    ax_r.plot(
        spectrum["frequency"] / 1e12,
        trusted_reflectance,
        label=r"$R(f)$",
        color="tab:blue",
    )

    ax_r.axvline(ranges["f0"] / 1e12, linestyle="--", linewidth=1.2, color="k", label="f0")
    if np.isfinite(ranges["fhm_lo"]):
        ax_r.axvline(
            ranges["fhm_lo"] / 1e12,
            linestyle="-.",
            linewidth=1.0,
            color="k",
            label="incident half-max f",
        )
    if np.isfinite(ranges["fhm_hi"]):
        ax_r.axvline(ranges["fhm_hi"] / 1e12, linestyle="-.", linewidth=1.0, color="k")

    incident_power_normalized = (
        power_incident / np.max(power_incident)
        if len(power_incident) > 0 and np.max(power_incident) > 0.0
        else power_incident
    )
    if len(power_incident) > 0 and np.max(power_incident) > 0.0:
        ax_s.plot(
            f_incident / 1e12,
            incident_power_normalized,
            linestyle="dashed",
            linewidth=1.2,
            label="measured incident power",
            color="tab:red",
        )

    ax_r.set_xlim(ranges["fplot_min"] / 1e12, ranges["fplot_max"] / 1e12)
    ax_r.set_ylim(0.0, 1.05)
    ax_s.set_ylim(0.0, 1.05)
    ax_r.set_xlabel("frequency (THz)")
    ax_r.set_ylabel(reflectance_formula_label, color="tab:blue")
    ax_s.set_ylabel(r"Normalized incident-monitor $|\mathrm{FFT}|^2$", color="tab:red")
    ax_r.set_title("Reflectance", pad=22)
    ax_r.grid(True, alpha=0.3)

    legend_fontsize = plt.rcParams.get("legend.fontsize", "medium")
    ax_r.text(
        0.02,
        1.03,
        rf"design $\eta_{{\mathrm{{r}}}}$ = {metrics['eta_r']:.3f}",
        transform=ax_r.transAxes,
        color="tab:blue",
        fontsize=legend_fontsize,
        ha="left",
        va="bottom",
        clip_on=False,
    )

    lines_r, labels_r = ax_r.get_legend_handles_labels()
    lines_s, labels_s = ax_s.get_legend_handles_labels()
    ax_r.legend(lines_r + lines_s, labels_r + labels_s, loc="best")

    plt.tight_layout()
    _save_figure(fig, path)
    plt.close(fig)
    if config.outputs.save_plot_data:
        save_plot_data(
            path,
            {
                "plot_kind": "reflectance_frequency",
                "reflectance_formula": "R(f)=|FFT(E_refl)(f)|^2/|FFT(E_inc)(f)|^2",
                "reflectance_formula_latex": reflectance_formula_label,
                "excitation_overlay_quantity": "measured_incident_monitor_fft_power",
                "excitation_overlay_definition": "np.abs(np.fft.rfft(reference.inc_monitor))**2 from the empty-domain FDTD run",
                "incident_monitor_definition": "empty-domain incident monitor field, right of the source and before the design region",
                "band_marker_definition": "incident-monitor FFT power half-maximum of the plotted measured incident spectrum",
                "trusted_reflectance_definition": (
                    "reflectance_f_trusted equals reflectance_f only where measured incident-monitor FFT power is "
                    "at least trusted_power_floor times its positive-frequency maximum; other bins are NaN."
                ),
                "design_kind": config.design.kind,
                "design_label": design_label,
                "plot_data": ranges,
                "design_eta_r": metrics["eta_r"],
            },
            {
                "frequency_hz": spectrum["frequency"],
                "frequency_thz": spectrum["frequency"] / 1e12,
                "reflectance_f": spectrum["reflectance_f"],
                "reflectance_f_trusted": trusted_reflectance,
                "trusted_incident_mask": trusted_incident_mask.astype(np.int8),
                "trusted_incident_mask_full": trusted_incident_mask_full.astype(np.int8),
                "design_kind": np.asarray(config.design.kind),
                "design_label": np.asarray(design_label),
                "design_eta_r": np.asarray(metrics["eta_r"]),
                "incident_monitor_t_s": np.asarray(incident_spec["time"], dtype=np.float64),
                "incident_monitor_signal": np.asarray(incident_spec["signal"], dtype=np.float64),
                "incident_monitor_frequency_hz": np.asarray(incident_spec["frequency"], dtype=np.float64),
                "incident_monitor_frequency_thz": np.asarray(incident_spec["frequency"], dtype=np.float64) / 1e12,
                "incident_monitor_fft_power": np.asarray(incident_spec["power"], dtype=np.float64),
                "incident_monitor_fft_magnitude": np.asarray(incident_spec["magnitude"], dtype=np.float64),
                "incident_monitor_fft_power_normalized": np.asarray(incident_spec["power"], dtype=np.float64)
                / np.max(np.asarray(incident_spec["power"], dtype=np.float64))
                if np.max(np.asarray(incident_spec["power"], dtype=np.float64)) > 0.0
                else np.asarray(incident_spec["power"], dtype=np.float64),
                "excitation_frequency_hz": np.asarray(incident_spec["frequency"], dtype=np.float64),
                "excitation_frequency_thz": np.asarray(incident_spec["frequency"], dtype=np.float64) / 1e12,
                "excitation_fft_power": np.asarray(incident_spec["power"], dtype=np.float64),
                "excitation_fft_magnitude": np.asarray(incident_spec["magnitude"], dtype=np.float64),
            },
        )
    return path


def plot_optimization_history(
    config: RunConfig,
    output_dir: Path,
    rows: list[dict[str, Any]],
    thresholded_terms: ObjectiveTerms | None = None,
    thresholded_mnd_percent: float | None = None,
) -> Path | None:
    """Plot objective, optional constraint, M_nd, and gradient histories."""
    if not config.outputs.save_plots or not config.outputs.plot_optimization_history or not rows:
        return None
    plt = _pyplot()
    has_constraint = config.autocorrelation.enabled and config.autocorrelation.constraint
    path = output_dir / f"optimization_history.{config.outputs.plot_format}"
    ncols = 4 if has_constraint else 3
    fig, axes = plt.subplots(1, ncols, figsize=(4.0 * ncols, 3.0))
    axes_array = np.atleast_1d(axes)
    iterations = np.array([row["iteration"] for row in rows], dtype=np.float64)
    filter_radius = np.array([row.get("filter_radius_cells", 0.0) for row in rows], dtype=np.float64)
    density_change = np.array([row.get("density_change", np.nan) for row in rows], dtype=np.float64)
    move_limit = np.array(
        [np.nan if row.get("move_limit") is None else row["move_limit"] for row in rows], dtype=np.float64
    )
    stage_labels = np.array([str(row.get("stage_label", row.get("stage", "mma"))) for row in rows])
    stage_index = np.array([row.get("stage_index", 0) for row in rows], dtype=np.int64)
    filter_turnoff_iteration = None
    if np.any(filter_radius > 0.0):
        off = np.flatnonzero((filter_radius <= 0.0) & (iterations > iterations[np.argmax(filter_radius > 0.0)]))
        if off.size:
            filter_turnoff_iteration = float(iterations[int(off[0])])

    def mark_filter_turnoff(ax, *, label: bool = False) -> None:
        if filter_turnoff_iteration is None:
            return
        ax.axvline(
            filter_turnoff_iteration,
            color="0.25",
            linestyle="--",
            linewidth=0.9,
            alpha=0.8,
            label="filter off" if label else None,
        )

    lw = 1.6
    ax_obj = axes_array[0]
    line_rt = ax_obj.plot(iterations, [row["eta_r"] for row in rows], label="eta_r", linewidth=lw)[0]
    line_tt = ax_obj.plot(iterations, [row["eta_t"] for row in rows], label="eta_t", linewidth=lw)[0]
    line_sum = ax_obj.plot(iterations, [row["eta_r_plus_eta_t"] for row in rows], label="eta_r + eta_t", linewidth=lw)[
        0
    ]
    if any(row.get("T_AC_penalty") is not None for row in rows):
        ax_obj.plot(
            iterations,
            [np.nan if row.get("T_AC_penalty") is None else row["T_AC_penalty"] for row in rows],
            label=r"$\alpha T_{AC}$",
            linewidth=lw,
        )
    line_obj = ax_obj.plot(
        iterations, [row["objective"] for row in rows], color="k", linestyle="--", label="objective", linewidth=lw
    )[0]
    if thresholded_terms is not None:
        x_final = float(iterations[-1] + 1.0)
        marker_style = {"marker": "o", "markersize": 6, "linestyle": "None", "alpha": 0.75}
        ax_obj.plot([x_final], [thresholded_terms.eta_r], color=line_rt.get_color(), **marker_style)
        ax_obj.plot([x_final], [thresholded_terms.eta_t], color=line_tt.get_color(), **marker_style)
        ax_obj.plot([x_final], [thresholded_terms.eta_sum], color=line_sum.get_color(), **marker_style)
        ax_obj.plot(
            [x_final],
            [thresholded_terms.objective],
            color=line_obj.get_color(),
            label="thresholded",
            **marker_style,
        )
    ax_obj.set_xlabel("Iteration")
    ax_obj.set_ylabel("Physical normalized value")
    ax_obj.set_title("Objective and time-domain RT")
    mark_filter_turnoff(ax_obj, label=filter_turnoff_iteration is not None)
    ax_obj.grid(True, alpha=0.3)
    ax_obj.legend(fontsize=8)

    col = 1
    if has_constraint:
        ax_constraint = axes_array[col]
        ax_constraint.plot(
            iterations,
            [np.nan if row.get("T_AC_constraint") is None else row["T_AC_constraint"] for row in rows],
            color="k",
            linewidth=lw,
            label="MMA g(x)",
        )
        ax_constraint.axhline(0.0, color="0.5", linestyle="--", linewidth=1.0, label="constraint boundary")
        ax_constraint.set_xlabel("Iteration")
        ax_constraint.set_ylabel("AC constraint")
        ax_constraint.set_title("Autocorrelation constraint")
        mark_filter_turnoff(ax_constraint)
        ax_constraint.grid(True, alpha=0.3)
        ax_constraint.legend(fontsize=8)
        col += 1

    ax_mnd = axes_array[col]
    ax_change = ax_mnd.twinx()
    ax_change.set_zorder(ax_mnd.get_zorder() - 1)
    ax_mnd.set_frame_on(False)
    if np.any(np.isfinite(density_change)):
        ax_change.plot(
            iterations,
            density_change,
            color="tab:orange",
            linestyle="-",
            label=r"$\Delta\rho_\mathrm{phys}$",
            linewidth=0.8,
        )
    ax_mnd.plot(iterations, [row["M_nd_percent"] for row in rows], color="tab:red", label=r"$M_{nd}$", linewidth=lw)
    if thresholded_mnd_percent is not None:
        ax_mnd.plot(
            [float(iterations[-1] + 1.0)],
            [thresholded_mnd_percent],
            marker="o",
            markersize=6,
            color="tab:red",
            linestyle="None",
            alpha=0.75,
            label="thresholded",
        )
    ax_mnd.set_xlabel("Iteration")
    ax_mnd.set_ylabel(r"physical $M_{nd}$ (%)")
    ax_mnd.set_ylim(0.0, 100.0)
    ax_change.set_ylabel("Physical density change")
    ax_change.set_ylim(0.0, 1.0)
    ax_mnd.set_title("Physical density discreteness")
    mark_filter_turnoff(ax_mnd)
    ax_mnd.grid(True, alpha=0.3)
    lines_1, labels_1 = ax_mnd.get_legend_handles_labels()
    lines_2, labels_2 = ax_change.get_legend_handles_labels()
    ax_mnd.legend(lines_1 + lines_2, labels_1 + labels_2, loc="best", fontsize=8)

    col += 1
    ax_grad = axes_array[col]
    ax_grad.plot(iterations, [row["gradient_norm"] for row in rows], color="k", linewidth=1.2)
    ax_grad.set_xlabel("Iteration")
    ax_grad.set_ylabel("Raw-gradient norm")
    ax_grad.set_title("Raw optimizer gradient")
    mark_filter_turnoff(ax_grad)
    ax_grad.grid(True, alpha=0.3)

    plt.tight_layout()
    _save_figure(fig, path)
    plt.close(fig)
    if config.outputs.save_plot_data:
        arrays = {
            "iteration": iterations,
            "objective": np.array([row["objective"] for row in rows], dtype=np.float64),
            "eta_r": np.array([row["eta_r"] for row in rows], dtype=np.float64),
            "eta_t": np.array([row["eta_t"] for row in rows], dtype=np.float64),
            "eta_r_plus_eta_t": np.array([row["eta_r_plus_eta_t"] for row in rows], dtype=np.float64),
            "T_AC": np.array([np.nan if row.get("T_AC") is None else row["T_AC"] for row in rows], dtype=np.float64),
            "M_nd_percent": np.array([row["M_nd_percent"] for row in rows], dtype=np.float64),
            "gradient_norm": np.array([row["gradient_norm"] for row in rows], dtype=np.float64),
            "density_change": density_change,
            "filter_radius_cells": filter_radius,
            "move_limit": move_limit,
            "stage_index": stage_index,
            "stage_label": stage_labels,
            "filter_turnoff_iteration": np.array(
                np.nan if filter_turnoff_iteration is None else filter_turnoff_iteration, dtype=np.float64
            ),
            "fd_objective_ratio": np.array(
                [np.nan if row.get("fd_objective_ratio") is None else row["fd_objective_ratio"] for row in rows],
                dtype=np.float64,
            ),
            "fd_autocorrelation_ratio": np.array(
                [
                    np.nan if row.get("fd_autocorrelation_ratio") is None else row["fd_autocorrelation_ratio"]
                    for row in rows
                ],
                dtype=np.float64,
            ),
            "fd_objective_density_space": np.array(
                [
                    "" if row.get("fd_objective_density_space") is None else row["fd_objective_density_space"]
                    for row in rows
                ]
            ),
            "fd_autocorrelation_density_space": np.array(
                [
                    ""
                    if row.get("fd_autocorrelation_density_space") is None
                    else row["fd_autocorrelation_density_space"]
                    for row in rows
                ]
            ),
        }
        if any(row.get("T_AC_penalty") is not None for row in rows):
            arrays["T_AC_penalty"] = np.array(
                [np.nan if row.get("T_AC_penalty") is None else row["T_AC_penalty"] for row in rows],
                dtype=np.float64,
            )
        if has_constraint:
            arrays["T_AC_constraint"] = np.array(
                [np.nan if row.get("T_AC_constraint") is None else row["T_AC_constraint"] for row in rows],
                dtype=np.float64,
            )
        if thresholded_terms is not None:
            arrays["thresholded_iteration"] = np.array(float(iterations[-1] + 1.0))
            arrays["thresholded_objective"] = np.array(float(thresholded_terms.objective))
            arrays["thresholded_eta_r"] = np.array(float(thresholded_terms.eta_r))
            arrays["thresholded_eta_t"] = np.array(float(thresholded_terms.eta_t))
            arrays["thresholded_M_nd_percent"] = np.array(
                np.nan if thresholded_mnd_percent is None else thresholded_mnd_percent
            )
        save_plot_data(
            path,
            {
                "plot_kind": "optimization_history",
                "layout": "1x4" if has_constraint else "1x3",
                "thresholded_marker": "circle",
                "filter_turnoff_iteration": filter_turnoff_iteration,
                "stage_labels": list(dict.fromkeys(stage_labels.tolist())),
                "density_change_ylim": [0.0, 1.0],
                "M_nd_percent_ylim": [0.0, 100.0],
                "density_history_note": (
                    "M_nd and density_change are computed from physical densities evaluated by FDTD at optimizer "
                    "callback points."
                ),
                "gradient_history_note": "gradient_norm is the norm of the raw optimizer-variable gradient; in filtered stages this is H.T @ physical_gradient.",
                "fd_note": "FD density_space is raw_filtered during filtered stages and physical after filter turnoff/thresholding.",
            },
            arrays,
        )
    return path


def autocorrelation_plot_arrays(terms: AutocorrelationTerms) -> dict[str, np.ndarray]:
    """Return compact arrays for autocorrelation post-evaluation plots."""
    return {
        "lags_fs": terms.lags_s * 1e15,
        "signal_autocorr_normalized": terms.signal_autocorr_normalized,
        "reference_autocorr_normalized": terms.reference_autocorr_normalized,
        "weights": terms.weights,
        "tail_mask": terms.tail_mask.astype(np.int8),
    }
