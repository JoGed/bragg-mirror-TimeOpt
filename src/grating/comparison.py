"""Reflected-field derivatives, incident half-power band, and Gaussian component settings."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from grating import telemetry
from grating.adjoint import gradient_from_monitor_derivatives
from grating.config import RunConfig
from grating.constants import C0
from grating.constraints import autocorrelation_requested, compute_autocorrelation_terms
from grating.fdtd import FDTDResult, run_fdtd
from grating.filtering import filtered_gradient_to_raw, physical_density_from_raw
from grating.objectives import energy_fractions
from grating.spectral import reflectance_derivative_terms


@dataclass(frozen=True)
class ComparisonTerms:
    objective: float
    eta_r: float
    eta_t: float
    t_ac: float | None
    derivative: float | None
    d_objective_d_reflected: np.ndarray | None
    min_reflectance: float | None


def objective_trace_terms(
    config: RunConfig,
    forward: FDTDResult,
    reference: FDTDResult,
    arm: str,
    strength: float,
    scale: float,
    band: tuple[float, float],
    *,
    compute_gradient: bool,
) -> ComparisonTerms:
    """Assemble the same scalar/trace derivative for gradients and trial values.

    J=eta_r-strength*Q/scale for AC or spectral derivative; J=eta_r for
    energy. The source, reference and band are fixed throughout the evaluation.
    """
    if arm not in {"energy", "ac", "derivative"}:
        raise ValueError("Unknown comparison arm")
    if strength < 0 or not np.isfinite(scale) or scale <= 0:
        raise ValueError("strength must be nonnegative and scale positive")
    fractions = energy_fractions(forward, reference)
    gradient = None
    if compute_gradient:
        normalization = max(float(np.sum(reference.inc_monitor**2)), 1e-30)
        gradient = 2 * forward.e_refl_monitor / normalization
    # The energy and derivative arms may omit AC diagnostics during timing.
    ac = None
    if arm == "ac" or autocorrelation_requested(config):
        ac = compute_autocorrelation_terms(
            config, forward, reference, compute_gradient=compute_gradient and arm == "ac"
        )
    spectral = None
    if config.source.waveform == "hann_sinc":
        spectral = reflectance_derivative_terms(
            forward.e_refl_monitor,
            reference.inc_monitor,
            forward.dt,
            *band,
            compute_gradient=compute_gradient and arm == "derivative",
        )
    penalty = ac.metric if arm == "ac" else spectral.value if arm == "derivative" else 0.0
    if compute_gradient and arm in {"ac", "derivative"}:
        penalty_gradient = ac.d_metric_d_refl if arm == "ac" else spectral.d_value_d_reflected
        gradient = gradient - (strength / scale) * penalty_gradient
    return ComparisonTerms(
        fractions["eta_r"] - strength * penalty / scale,
        fractions["eta_r"],
        fractions["eta_t"],
        None if ac is None else ac.metric,
        None if spectral is None else spectral.value,
        gradient,
        None if spectral is None else float(np.min(spectral.reflectance)),
    )


def gaussian_component(nominal: RunConfig, center_hz: float, width_fraction: float) -> RunConfig:
    """Original sampled Gaussian with the requested power FWHM and automatic delay."""
    if not np.isfinite(center_hz) or center_hz <= 0 or not 0 < width_fraction < 1:
        raise ValueError("The Gaussian center and fractional power FWHM must be positive")

    return replace(
        nominal,
        source=replace(
            nominal.source,
            waveform="gaussian",
            center_wavelength=C0 / center_hz,
            fwhm_fraction=width_fraction,
            delay=0.0,
        ),
    )


def incident_half_power_band(broadband_reference: FDTDResult) -> tuple[float, float]:
    """Interpolated half-power crossings of the connected lobe containing the maximum."""
    signal = np.asarray(broadband_reference.inc_monitor, dtype=np.float64)
    dt = float(broadband_reference.dt)
    if signal.ndim != 1 or signal.size < 4 or not np.all(np.isfinite(signal)) or not np.isfinite(dt) or dt <= 0:
        raise ValueError("Invalid broadband incident reference")
    frequency = np.fft.rfftfreq(signal.size, dt)
    power = np.abs(np.fft.rfft(signal)) ** 2
    peak = int(np.argmax(power))
    if power[peak] <= 0:
        raise ValueError("Zero incident power cannot define a comparison band")
    half = power[peak] / 2
    left = right = peak
    while left > 0 and power[left] >= half:
        left -= 1
    while right < power.size - 1 and power[right] >= half:
        right += 1
    if power[left] >= half or power[right] >= half:
        raise ValueError("Incident half-power lobe is truncated")
    lo = frequency[left] + (half - power[left]) * (frequency[left + 1] - frequency[left]) / (
        power[left + 1] - power[left]
    )
    hi = frequency[right - 1] + (half - power[right - 1]) * (frequency[right] - frequency[right - 1]) / (
        power[right] - power[right - 1]
    )
    return float(lo), float(hi)


def minimum_frequency(forward: FDTDResult, reference: FDTDResult, band: tuple[float, float]) -> float:
    spectrum = reflectance_derivative_terms(
        forward.e_refl_monitor, reference.inc_monitor, forward.dt, *band, compute_gradient=False
    )
    # Nodes increase in frequency; argmin therefore resolves exact ties downward.
    return float(spectrum.frequency[np.argmin(spectrum.reflectance)])


def evaluate(
    config: RunConfig,
    raw: np.ndarray,
    filter_matrix: np.ndarray,
    reference: FDTDResult,
    arm: str,
    strength: float,
    scale: float,
    band: tuple[float, float],
    *,
    compute_gradient: bool,
):
    physical = physical_density_from_raw(raw, filter_matrix)
    forward = run_fdtd(
        config, density=physical, reference_refl_monitor=reference.refl_monitor, store_slab_history=compute_gradient
    )
    with telemetry.measure("metric_comparison"):
        terms = objective_trace_terms(
            config, forward, reference, arm, strength, scale, band, compute_gradient=compute_gradient
        )
    gradient = None
    if compute_gradient:
        gradient = gradient_from_monitor_derivatives(config, forward, terms.d_objective_d_reflected)
        gradient = filtered_gradient_to_raw(gradient, filter_matrix)
    return replace(forward, slab_history=None), terms, gradient, physical
