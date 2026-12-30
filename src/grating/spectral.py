"""Frequency-defined reflectance derivative and its exact finite-record gradient.

This is a spectral objective with a discrete time adjoint, not a design-region
DFT-overlap hybrid backend. The incident trace and frequency band are fixed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SpectralDerivativeTerms:
    value: float
    d_value_d_reflected: np.ndarray | None
    frequency: np.ndarray
    reflectance: np.ndarray
    band_indices: np.ndarray


def reflectance_derivative_terms(
    reflected: np.ndarray,
    incident: np.ndarray,
    dt: float,
    f_lo: float,
    f_hi: float,
    *,
    compute_gradient: bool = True,
    source_power_floor: float = 1e-12,
) -> SpectralDerivativeTerms:
    r"""Return integral_0^1 (dR/du)^2 and its recorded-field derivative.

    R uses the unpadded finite-record rFFT, and u=(f-f_lo)/(f_hi-f_lo).
    Linear interpolation clips the two band edges exactly. The objective is
    the exact squared-derivative integral of this piecewise-linear spectrum:
    sum_j (R[j+1]-R[j])^2/(u[j+1]-u[j]). Its transpose includes interpolation
    and both FFT endpoints; no design-dependent mask or spectral clipping is used.

    ``source_power_floor`` is a *relative support guard*, not a denominator
    regularizer. Unsupported bands raise instead of silently dropping bins.
    The return frequency/reflectance arrays include interpolated band endpoints;
    band_indices lists the native FFT bins supporting those arrays.
    """
    x = np.asarray(reflected, dtype=np.float64)
    s = np.asarray(incident, dtype=np.float64)
    if x.ndim != 1 or s.ndim != 1 or x.shape != s.shape or x.size < 4:
        raise ValueError("incident and reflected must be equal-length 1D records of at least four samples")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(s)):
        raise ValueError("records must contain only finite samples")
    if not np.isfinite(dt) or dt <= 0 or not 0 < source_power_floor < 1:
        raise ValueError("dt must be positive and the relative source-power guard must lie in (0,1)")
    f = np.fft.rfftfreq(x.size, dt)
    if not np.isfinite(f_lo + f_hi) or not 0 <= f_lo < f_hi <= f[-1]:
        raise ValueError("band must have positive width and lie inside the sampled nonnegative frequency interval")
    interior = f[(f > f_lo) & (f < f_hi)]
    nodes = np.r_[f_lo, interior, f_hi]
    right = np.clip(np.searchsorted(f, nodes, side="right"), 1, f.size - 1)
    left = right - 1
    weight = (nodes - f[left]) / (f[right] - f[left])
    # A node exactly on a native bin does not require the unused neighboring bin.
    support = np.unique(np.r_[left[weight < 1], right[weight > 0]])
    transform = np.fft.rfft(x)
    power = np.abs(np.fft.rfft(s)) ** 2
    peak = float(np.max(power))
    if peak == 0 or np.any(power[support] <= source_power_floor * peak):
        raise ValueError("incident spectrum has insufficient power on the fixed comparison band")
    ratio = np.zeros_like(power)
    ratio[support] = np.abs(transform[support]) ** 2 / power[support]
    r = (1 - weight) * ratio[left] + weight * ratio[right]
    du = np.diff(nodes) / (f_hi - f_lo)
    dr = np.diff(r)
    value = float(np.sum(dr * dr / du))
    derivative = None
    if compute_gradient:
        node_cotangent = np.zeros(nodes.size)
        edge_cotangent = 2 * dr / du
        node_cotangent[:-1] -= edge_cotangent
        node_cotangent[1:] += edge_cotangent
        ratio_cotangent = np.zeros_like(power)
        np.add.at(ratio_cotangent, left, (1 - weight) * node_cotangent)
        np.add.at(ratio_cotangent, right, weight * node_cotangent)
        # Positive-frequency coefficients only: 2 Re(F^H(g_R * F(x)/P_inc)).
        # The complex full-size IFFT makes DC/Nyquist multiplicities explicit.
        spectrum_cotangent = np.zeros(x.size, dtype=np.complex128)
        spectrum_cotangent[support] = ratio_cotangent[support] * transform[support] / power[support]
        derivative = 2 * x.size * np.fft.ifft(spectrum_cotangent).real
    return SpectralDerivativeTerms(value, derivative, nodes, r, support)
