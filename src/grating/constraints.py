"""Autocorrelation metric and constraint helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from grating.config import RunConfig
from grating.fdtd import FDTDResult
from grating.objectives import require_reflected
from grating.telemetry import profiled


def autocorrelation_requested(config: RunConfig) -> bool:
    """Whether AC is enabled or requested for diagnostic reporting."""
    return config.autocorrelation.enabled or config.autocorrelation.diagnostics


@dataclass(frozen=True)
class AutocorrelationTerms:
    """Autocorrelation metric, derivatives, and diagnostic arrays."""

    metric: float
    bound: float
    constraint_value: float
    lag_min_s: float
    lags: np.ndarray
    lags_s: np.ndarray
    signal_autocorr: np.ndarray
    reference_autocorr: np.ndarray
    signal_autocorr_normalized: np.ndarray
    reference_autocorr_normalized: np.ndarray
    weights: np.ndarray
    tail_mask: np.ndarray
    d_metric_d_refl: np.ndarray | None
    source_tail_norm: float
    signal_tail_raw: float
    signal_energy: float
    reference_energy: float


def hilbert_analytic_signal(signal_t: np.ndarray) -> dict[str, np.ndarray]:
    """Return the analytic signal and envelope via the FFT Hilbert multiplier."""
    signal = np.asarray(signal_t, dtype=np.float64).ravel()
    nt = len(signal)
    spectrum = np.fft.fft(signal)
    multiplier = np.zeros(nt, dtype=np.float64)
    if nt == 0:
        return {"analytic": np.array([], dtype=np.complex128), "envelope": np.array([], dtype=np.float64)}
    if nt % 2 == 0:
        multiplier[0] = 1.0
        multiplier[nt // 2] = 1.0
        multiplier[1 : nt // 2] = 2.0
    else:
        multiplier[0] = 1.0
        multiplier[1 : (nt + 1) // 2] = 2.0
    analytic = np.fft.ifft(spectrum * multiplier)
    return {"analytic": analytic, "envelope": np.abs(analytic)}


def linear_convolve_real(a: np.ndarray, b: np.ndarray, use_fft: bool = True) -> np.ndarray:
    """Return the full linear convolution of two real arrays."""
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if len(x) == 0 or len(y) == 0:
        return np.array([], dtype=np.float64)
    if not use_fft:
        return np.convolve(x, y, mode="full")
    n = len(x) + len(y) - 1
    n_fft = 1 << (n - 1).bit_length()
    return np.fft.irfft(np.fft.rfft(x, n_fft) * np.fft.rfft(y, n_fft), n_fft)[:n]


def autocorr_full(signal_t: np.ndarray, dt: float, use_fft: bool = True) -> tuple[np.ndarray, np.ndarray]:
    r"""Return the full linear autocorrelation and integer lag samples.

    The sampled integral is

    .. math:: C_s[k]=\Delta t\sum_n s[n]s[n+k],

    evaluated by zero-padded FFT convolution by default. The result contains
    negative through positive lags and is not a circular correlation.
    """
    signal = np.asarray(signal_t, dtype=np.float64).ravel()
    if len(signal) == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.int64)
    corr = float(dt) * linear_convolve_real(signal, signal[::-1], use_fft=use_fft)
    lags = np.arange(-(len(signal) - 1), len(signal), dtype=np.int64)
    return corr, lags


def resolve_tau_min(config: RunConfig, reference_window: np.ndarray, dt: float) -> float:
    r"""Return the common lower tail bound :math:`\tau_{\min}`.

    Unless explicitly configured, this is the first positive lag where the
    Hilbert envelope of the normalized incident autocorrelation has fallen to
    one percent of its zero-lag value. The same value is used for incident and
    reflected signals.
    """
    explicit = config.autocorrelation.tau_min_s()
    if explicit is not None:
        return max(0.0, float(explicit))
    ref = np.asarray(reference_window, dtype=np.float64).ravel()
    if len(ref) < 2:
        return 0.0
    corr, lags = autocorr_full(ref, dt)
    zero_idx = len(ref) - 1
    c0 = float(corr[zero_idx])
    if not np.isfinite(c0) or abs(c0) <= config.autocorrelation.eps:
        return 0.0
    normalized = corr / c0
    profile = np.asarray(hilbert_analytic_signal(normalized)["envelope"], dtype=np.float64)
    if np.isfinite(profile[zero_idx]) and profile[zero_idx] > 0.0:
        profile = profile / profile[zero_idx]
    candidates = np.where((lags > 0) & np.isfinite(profile) & (profile <= config.autocorrelation.lag_threshold))[0]
    if len(candidates) > 0:
        return float(lags[candidates[0]]) * dt
    positive = lags > 0
    return float(np.max(lags[positive])) * dt if np.any(positive) else 0.0


@profiled("metric_ac")
def compute_autocorrelation_terms(
    config: RunConfig,
    result: FDTDResult,
    reference: FDTDResult,
    compute_gradient: bool = False,
) -> AutocorrelationTerms:
    r"""Compute the documented normalized autocorrelation-tail metric.

    For :math:`c_s(\tau)=C_s(\tau)/C_s(0)`, the discrete implementation of

    .. math::
       \mathcal E_{\mathrm{AC}}[s]
       =2\int_{\tau_{\min}}^\infty
       \left(\frac{\tau}{\tau_{\min}}\right)^2
       |c_s(\tau)|^2\,d\tau,

    is evaluated on positive lags and doubled. The reported quantity is

    .. math::
       \mathcal T_{\mathrm{AC}}[E_r;E_{\mathrm{inc}}]
       =\mathcal E_{\mathrm{AC}}[E_r]/
        \mathcal E_{\mathrm{AC}}[E_{\mathrm{inc}}].

    ``constraint_value`` is the unscaled MMA inequality
    :math:`\mathcal T_{\mathrm{AC}}-\text{bound}\le0`. When requested,
    ``d_metric_d_refl`` contains the analytical derivative with respect to
    every reflected-field sample, including the derivative of the zero-lag
    normalization :math:`C_s(0)^{-2}`.
    """
    signal_all = require_reflected(result)
    reference_all = np.asarray(reference.inc_monitor, dtype=np.float64)
    nt = min(len(signal_all), len(reference_all))
    d_refl = np.zeros(nt, dtype=np.float64)
    if nt == 0:
        empty = np.array([], dtype=np.float64)
        return AutocorrelationTerms(
            metric=0.0,
            bound=config.autocorrelation.bound,
            constraint_value=-config.autocorrelation.bound,
            lag_min_s=0.0,
            lags=np.array([], dtype=np.int64),
            lags_s=empty,
            signal_autocorr=empty,
            reference_autocorr=empty,
            signal_autocorr_normalized=empty,
            reference_autocorr_normalized=empty,
            weights=empty,
            tail_mask=np.array([], dtype=bool),
            d_metric_d_refl=d_refl if compute_gradient else None,
            source_tail_norm=0.0,
            signal_tail_raw=0.0,
            signal_energy=0.0,
            reference_energy=0.0,
        )

    signal = np.asarray(signal_all[:nt], dtype=np.float64)
    ref = np.asarray(reference_all[:nt], dtype=np.float64)
    dt = result.dt
    corr_signal, lags = autocorr_full(signal, dt)
    corr_ref, _ = autocorr_full(ref, dt)
    zero_idx = len(signal) - 1
    tau_min_s = resolve_tau_min(config, ref, dt)
    lags_s = lags.astype(np.float64) * dt
    abs_lags_s = np.abs(lags_s)
    tail_mask = (lags != 0) & (abs_lags_s >= tau_min_s)
    positive_tail_mask = (lags > 0) & (lags_s >= tau_min_s)
    weights = np.zeros_like(corr_signal)
    if np.any(tail_mask):
        if tau_min_s > 0.0:
            weights[tail_mask] = (abs_lags_s[tail_mask] / tau_min_s) ** 2
        else:
            weights[tail_mask] = 1.0

    eps = config.autocorrelation.eps
    signal_energy = float(corr_signal[zero_idx])
    reference_energy = float(corr_ref[zero_idx])
    e_signal = signal_energy + eps
    e_ref = reference_energy + eps
    signal_norm = corr_signal / e_signal
    ref_norm = corr_ref / e_ref
    # Autocorrelation of real finite-window signals is even, C(tau)=C(-tau).
    # The tail mask and weights depend only on |tau|, so the weighted tail
    # energy can be evaluated on positive lags and doubled. Full-lag arrays are
    # kept for diagnostics and plotting.
    signal_tail_raw = float(2.0 * np.sum(weights[positive_tail_mask] * corr_signal[positive_tail_mask] ** 2))
    source_tail_norm = float(2.0 * np.sum(weights[positive_tail_mask] * ref_norm[positive_tail_mask] ** 2)) + eps
    metric = float(signal_tail_raw / (source_tail_norm * e_signal**2))

    if compute_gradient:
        u = np.zeros_like(corr_signal)
        if np.any(positive_tail_mask):
            pos_idx = np.where(positive_tail_mask)[0]
            neg_idx = 2 * zero_idx - pos_idx
            u_pos = 2.0 * weights[pos_idx] * corr_signal[pos_idx] / (source_tail_norm * e_signal**2)
            u[pos_idx] = u_pos
            u[neg_idx] = u_pos
        u[zero_idx] += -2.0 * signal_tail_raw / (source_tail_norm * e_signal**3)
        conv = linear_convolve_real(signal, u[::-1])
        d_window = 2.0 * dt * conv[zero_idx : zero_idx + len(signal)]
        d_refl[:] = d_window

    bound = float(config.autocorrelation.bound)
    raw_g = metric - bound
    return AutocorrelationTerms(
        metric=metric,
        bound=bound,
        constraint_value=float(raw_g),
        lag_min_s=float(tau_min_s),
        lags=lags,
        lags_s=lags_s,
        signal_autocorr=corr_signal,
        reference_autocorr=corr_ref,
        signal_autocorr_normalized=signal_norm,
        reference_autocorr_normalized=ref_norm,
        weights=weights,
        tail_mask=tail_mask,
        d_metric_d_refl=d_refl if compute_gradient else None,
        source_tail_norm=source_tail_norm,
        signal_tail_raw=signal_tail_raw,
        signal_energy=signal_energy,
        reference_energy=reference_energy,
    )


def linear_penalty_weight(config: RunConfig) -> float:
    """Return d(alpha T_AC) / d(metric) for the linear penalty objective.

    The penalty objective uses the source-normalized AC metric directly as
    ``T_AC``. The ``bound`` field belongs only to the MMA inequality constraint.
    """
    return float(config.autocorrelation.penalty_alpha)
