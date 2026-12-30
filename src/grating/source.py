"""Broadband source construction and spectral diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from grating.config import RunConfig, SourceConfig
from grating.constants import C0
from grating.grid import time_step


@dataclass(frozen=True)
class SourceParameters:
    """Derived broadband sinc-source parameters."""

    f0: float
    bandwidth_half: float
    df_fwhm_target: float
    f_half_lo: float
    f_half_hi: float
    lam_half_lo: float
    lam_half_hi: float
    t0: float
    t_half_support: float


def source_parameters(source: SourceConfig, dt: float) -> SourceParameters:
    r"""Return parameters of the finite-duration Hann-windowed sinc pulse.

    With :math:`\tilde t=t-t_0`, half-bandwidth :math:`\Delta f`, and
    :math:`T_p=N_{\mathrm{lobes}}/(2\Delta f)`, the nonzero waveform is

    .. math::
       s_0(\tilde t)=\operatorname{sinc}(2\Delta f\tilde t)
       \frac{1+\cos(\pi\tilde t/T_p)}{2}
       \cos(2\pi f_0\tilde t),\quad |\tilde t|\le T_p.

    ``t0`` is delayed just enough that the finite pulse begins after the FDTD
    initial state. Frequencies are in Hz and times are in seconds.
    """
    f0 = C0 / source.center_wavelength
    df_fwhm = source.fwhm_fraction * f0
    bandwidth_half = max(0.5 * df_fwhm, 1e12)
    t_half_support = source.lobes / (2.0 * bandwidth_half)
    if source.waveform == "gaussian":
        # fwhm_fraction denotes the *power* FWHM. Truncate the field envelope
        # at six temporal standard deviations and use identical E/H sampling.
        sigma_t = np.sqrt(np.log(2.0)) / (np.pi * df_fwhm)
        t_half_support = 6.0 * sigma_t
    t0 = max(source.delay, t_half_support + 5.0 * dt)
    f_half_lo = max(f0 - 0.5 * df_fwhm, 1e-30)
    f_half_hi = f0 + 0.5 * df_fwhm
    return SourceParameters(
        f0=float(f0),
        bandwidth_half=float(bandwidth_half),
        df_fwhm_target=float(df_fwhm),
        f_half_lo=float(f_half_lo),
        f_half_hi=float(f_half_hi),
        lam_half_lo=float(C0 / f_half_hi),
        lam_half_hi=float(C0 / f_half_lo),
        t0=float(t0),
        t_half_support=float(t_half_support),
    )


@lru_cache(maxsize=64)
def _waveform_cached(
    center_wavelength: float,
    fwhm_fraction: float,
    lobes: int,
    delay: float,
    dt: float,
    t_steps: int,
    half_step: bool,
    waveform: str = "hann_sinc",
) -> tuple[np.ndarray, np.ndarray]:
    source = SourceConfig(
        center_wavelength=center_wavelength,
        fwhm_fraction=fwhm_fraction,
        lobes=lobes,
        delay=delay,
        waveform=waveform,
    )
    params = source_parameters(source, dt)
    t = (np.arange(t_steps, dtype=np.float64) + 0.5) * dt if half_step else np.arange(t_steps, dtype=np.float64) * dt
    tau = t - params.t0
    signal = np.zeros(t_steps, dtype=np.float64)
    active = np.abs(tau) <= params.t_half_support
    if np.any(active):
        tau_active = tau[active]
        carrier = np.cos(2.0 * np.pi * params.f0 * tau_active)
        if waveform == "gaussian":
            sigma_t = params.t_half_support / 6.0
            signal[active] = np.exp(-0.5 * (tau_active / sigma_t) ** 2) * carrier
        else:
            window = 0.5 * (1.0 + np.cos(np.pi * tau_active / params.t_half_support))
            envelope = np.sinc(2.0 * params.bandwidth_half * tau_active)
            signal[active] = envelope * window * carrier
    return t, signal


def build_source_waveform(config: RunConfig, half_step: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return source samples for electric or half-step magnetic injection."""
    dt = time_step(config.grid)
    return _waveform_cached(
        float(config.source.center_wavelength),
        float(config.source.fwhm_fraction),
        int(config.source.lobes),
        float(config.source.delay),
        float(dt),
        int(config.grid.t_steps),
        bool(half_step),
        config.source.waveform,
    )


def signal_spectrum(signal_t: np.ndarray, dt: float) -> dict[str, np.ndarray | float]:
    """Return FFT spectrum diagnostics for a real time-domain signal."""
    signal = np.asarray(signal_t, dtype=np.float64).ravel()
    spectrum = np.fft.rfft(signal)
    frequency = np.fft.rfftfreq(len(signal), d=dt)
    magnitude = np.abs(spectrum)
    power = magnitude**2
    valid = frequency > 0.0
    wavelength = C0 / frequency[valid]
    order = np.argsort(wavelength)
    return {
        "dt": float(dt),
        "time": np.arange(len(signal), dtype=np.float64) * dt,
        "signal": signal,
        "frequency": frequency,
        "magnitude": magnitude,
        "power": power,
        "wavelength": wavelength[order],
        "magnitude_wavelength": magnitude[valid][order],
        "power_wavelength": power[valid][order],
        "spectrum": spectrum,
    }


def fwhm_bounds(frequency: np.ndarray, magnitude: np.ndarray) -> tuple[float, float, float]:
    """Return positive-frequency half-maximum bounds and half maximum."""
    f = np.asarray(frequency, dtype=np.float64)
    mag = np.asarray(magnitude, dtype=np.float64)
    valid = f > 0.0
    f_pos = f[valid]
    mag_pos = mag[valid]
    if len(f_pos) == 0:
        return np.nan, np.nan, np.nan
    peak_idx = int(np.argmax(mag_pos))
    half_max = float(0.5 * mag_pos[peak_idx])
    above = mag_pos >= half_max
    if not np.any(above):
        return np.nan, np.nan, half_max
    i0 = int(np.argmax(above))
    i1 = int(len(above) - np.argmax(above[::-1]) - 1)
    return float(f_pos[i0]), float(f_pos[i1]), half_max


def excitation_diagnostics(config: RunConfig) -> dict[str, np.ndarray | float | SourceParameters]:
    """Return source waveform and spectral diagnostics for a run."""
    dt = time_step(config.grid)
    _, signal = build_source_waveform(config, half_step=False)
    spec = signal_spectrum(signal, dt)
    f_lo, f_hi, half_max = fwhm_bounds(
        np.asarray(spec["frequency"], dtype=np.float64),
        np.asarray(spec["power"], dtype=np.float64),
    )
    params = source_parameters(config.source, dt)
    result: dict[str, np.ndarray | float | SourceParameters] = dict(spec)
    result.update(
        {
            "params": params,
            "fwhm_lo": f_lo,
            "fwhm_hi": f_hi,
            "half_max": half_max,
            "measured_fwhm": f_hi - f_lo,
        }
    )
    return result
