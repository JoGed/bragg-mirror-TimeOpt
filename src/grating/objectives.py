"""Objective functions and reflectance post-processing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from grating.config import RunConfig
from grating.constants import C0
from grating.fdtd import FDTDResult


@dataclass(frozen=True)
class ObjectiveTerms:
    """Scalar objective components."""

    objective: float
    eta_r: float
    eta_t: float
    eta_sum: float
    normalization: float
    t_ac_penalty: float | None = None
    t_ac: float | None = None
    t_ac_constraint: float | None = None


def require_reflected(result: FDTDResult) -> np.ndarray:
    """Return the scattered reflection trace or raise a clear error."""
    if result.e_refl_monitor is None:
        raise ValueError("FDTDResult does not contain e_refl_monitor; pass a reference monitor.")
    return np.asarray(result.e_refl_monitor, dtype=np.float64)


def energy_fractions(result: FDTDResult, reference: FDTDResult) -> dict[str, float]:
    r"""Return the full-trace reflected and transmitted energy fractions.

    For the common simulated time interval,

    .. math::
       \eta_{\mathrm r}=\frac{\int E_{\mathrm r}^2(t)\,dt}
       {\int E_{\mathrm{inc}}^2(t)\,dt},\qquad
       \eta_{\mathrm t}=\frac{\int E_{\mathrm t}^2(t)\,dt}
       {\int E_{\mathrm{inc}}^2(t)\,dt}.

    The discrete ``dt`` factor is retained in the reported energies and
    cancels only in the ratios. No objective-specific time window is used.
    """
    dt = result.dt
    e_inc = np.asarray(reference.inc_monitor, dtype=np.float64)
    e_refl = require_reflected(result)
    e_trans = np.asarray(result.trans_monitor, dtype=np.float64)
    nt = min(len(e_inc), len(e_refl), len(e_trans))
    inc_energy = float(dt * np.sum(e_inc[:nt] ** 2))
    refl_energy = float(dt * np.sum(e_refl[:nt] ** 2))
    trans_energy = float(dt * np.sum(e_trans[:nt] ** 2))
    norm = max(inc_energy, 1e-30)
    return {
        "inc_energy": inc_energy,
        "refl_energy": refl_energy,
        "trans_energy": trans_energy,
        "eta_r": refl_energy / norm,
        "eta_t": trans_energy / norm,
    }


def objective_terms(
    config: RunConfig,
    result: FDTDResult,
    reference: FDTDResult,
    t_ac_penalty: float | None = None,
    t_ac: float | None = None,
    t_ac_constraint: float | None = None,
) -> ObjectiveTerms:
    r"""Return the configured objective and its physical components.

    Reflection-only runs use :math:`J=\eta_{\mathrm r}`. Penalized
    runs use

    .. math:: J=(1-\alpha)\eta_{\mathrm r}-\alpha\mathcal T_{\mathrm{AC}}.

    ``t_ac_penalty`` is already :math:`\alpha\mathcal T_{\mathrm{AC}}`;
    keeping this product explicit avoids applying the weight twice.
    """
    metrics = energy_fractions(result, reference)
    eta_r = float(metrics["eta_r"])
    if t_ac_penalty is None:
        objective = eta_r
    else:
        objective = (1.0 - float(config.autocorrelation.penalty_alpha)) * eta_r - float(t_ac_penalty)
    return ObjectiveTerms(
        objective=float(objective),
        eta_r=eta_r,
        eta_t=float(metrics["eta_t"]),
        eta_sum=float(metrics["eta_r"] + metrics["eta_t"]),
        normalization=float(max(metrics["inc_energy"] / result.dt, 1e-30)),
        t_ac_penalty=None if t_ac_penalty is None else float(t_ac_penalty),
        t_ac=None if t_ac is None else float(t_ac),
        t_ac_constraint=None if t_ac_constraint is None else float(t_ac_constraint),
    )


def reflectance_spectrum(result: FDTDResult, reference: FDTDResult) -> dict[str, np.ndarray]:
    """Return frequency and wavelength reflectance spectra."""
    e_refl = require_reflected(result)
    e_inc = np.asarray(reference.inc_monitor, dtype=np.float64)
    ncmp = min(len(e_refl), len(e_inc))
    refl_fft = np.fft.rfft(e_refl[:ncmp])
    inc_fft = np.fft.rfft(e_inc[:ncmp])
    frequency = np.fft.rfftfreq(ncmp, d=result.dt)
    reflectance = np.abs(refl_fft) ** 2 / np.maximum(np.abs(inc_fft) ** 2, 1e-30)
    valid = frequency > 0.0
    f_pos = frequency[valid]
    r_pos = reflectance[valid]
    wavelength = C0 / f_pos
    order = np.argsort(wavelength)
    return {
        "time": np.arange(ncmp, dtype=np.float64) * result.dt,
        "reflected_signal": e_refl[:ncmp],
        "incident_signal": e_inc[:ncmp],
        "frequency": f_pos,
        "reflectance_f": r_pos,
        "wavelength": wavelength[order],
        "reflectance_wavelength": r_pos[order],
    }


def integrate_positive_frequency_band(signal_t: np.ndarray, dt: float, f_lo: float, f_hi: float) -> float:
    """Integrate squared FFT magnitude over a positive-frequency band."""
    signal = np.asarray(signal_t, dtype=np.float64).ravel()
    spectrum = np.fft.rfft(signal)
    frequency = np.fft.rfftfreq(len(signal), d=dt)
    mag2 = np.abs(spectrum) ** 2
    band = (frequency > 0.0) & (frequency >= f_lo) & (frequency <= f_hi)
    if not np.any(band):
        return 0.0
    f_band = frequency[band]
    mag_band = mag2[band]
    if len(f_band) == 1:
        return float(mag_band[0])
    return float(np.trapezoid(mag_band, f_band))


def band_limited_spectral_metrics(
    result: FDTDResult, reference: FDTDResult, f_lo: float, f_hi: float
) -> dict[str, float]:
    """Return band-limited spectral reflection and transmission metrics."""
    e_refl = require_reflected(result)
    e_trans = np.asarray(result.trans_monitor, dtype=np.float64)
    e_inc = np.asarray(reference.inc_monitor, dtype=np.float64)
    nt = min(len(e_refl), len(e_trans), len(e_inc))
    inc_band = integrate_positive_frequency_band(e_inc[:nt], result.dt, f_lo, f_hi)
    refl_band = integrate_positive_frequency_band(e_refl[:nt], result.dt, f_lo, f_hi)
    trans_band = integrate_positive_frequency_band(e_trans[:nt], result.dt, f_lo, f_hi)
    norm = max(inc_band, 1e-30)
    return {
        "f_lo": float(f_lo),
        "f_hi": float(f_hi),
        "inc_band": float(inc_band),
        "refl_band": float(refl_band),
        "trans_band": float(trans_band),
        "eta_r_band": float(refl_band / norm),
        "eta_t_band": float(trans_band / norm),
        "eta_r_plus_eta_t_band": float((refl_band + trans_band) / norm),
    }
