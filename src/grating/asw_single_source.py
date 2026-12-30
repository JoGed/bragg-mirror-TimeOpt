"""Single-source adaptive spectral weighting by incident-normalized power mixing.

Only eta_r of the actual combined pulse is optimized. Components are used to
construct a waveform, never to run separate design forward/adjoint pairs.
Historical source definitions and default workflows are unchanged.
"""

import hashlib
from dataclasses import replace

import numpy as np

from grating.adjoint import gradient_from_monitor_derivatives
from grating.fdtd import run_fdtd
from grating.filtering import filtered_gradient_to_raw, physical_density_from_raw
from grating.grid import time_step
from grating.objectives import objective_terms
from grating.source import build_source_waveform, source_parameters


def combined_source(configs, references, weights):
    """Synthesize one E/H source, normalizing components by incident energy.

    The power mixture has the fixed linear phase of the chosen delay.
    Fourfold synthesis padding controls periodic wraparound. The returned
    samples are frozen at the original duration; longer validation zero-pads.
    """
    weights = np.asarray(weights, dtype=float)
    if len(configs) != len(references) or weights.shape != (len(configs),):
        raise ValueError("Component lengths differ")
    if np.any(weights < 0) or not np.isclose(weights.sum(), 1):
        raise ValueError("Weights must be nonnegative and sum to one")
    nt = configs[0].grid.t_steps
    dt = time_step(configs[0].grid)
    if any(c.grid != configs[0].grid or c.geometry != configs[0].geometry for c in configs):
        raise ValueError("Component physics differs")
    incident = np.array([np.dot(r.inc_monitor, r.inc_monitor) for r in references])
    if np.any(incident <= 1e-30):
        raise ValueError("Near-zero incident energy")
    delay = max(source_parameters(c.source, dt).t0 for c in configs)
    scales = np.sqrt(weights * incident[0] / incident)
    nfft = 4 * nt
    frequency = np.fft.rfftfreq(nfft, dt)
    target_power = sum(
        s * s * abs(np.fft.rfft(build_source_waveform(c)[1], n=nfft)) ** 2 for s, c in zip(scales, configs, strict=True)
    )
    spectrum = np.sqrt(target_power) * np.exp(-2j * np.pi * frequency * delay)
    spectrum[0] = 0.0
    if nfft % 2 == 0:
        spectrum[-1] = 0.0
    e_full = np.fft.irfft(spectrum, n=nfft)
    h_full = np.fft.irfft(spectrum * np.exp(1j * np.pi * frequency * dt), n=nfft)
    lost = max(float(np.sum(v[nt:] ** 2) / np.sum(v * v)) for v in (e_full, h_full))
    e, h = e_full[:nt].copy(), h_full[:nt].copy()
    # No per-time-step manipulation; this immutable pair is used in both the
    # matched empty reference and every design evaluation under this source.
    digest = hashlib.sha256(e.tobytes() + h.tobytes()).hexdigest()
    return (e, h), dict(
        mode="power",
        component_count=len(configs),
        weights=weights.tolist(),
        delay_s=float(delay),
        omitted_source_energy_fraction=lost,
        endpoint_field_ratio=[float(abs(v[k]) / max(abs(v))) for v in (e, h) for k in (0, -1)],
        sha256=digest,
        duration_s=nt * dt,
    )


def evaluate_single(config, raw, matrix, reference, samples, *, gradient):
    physical = physical_density_from_raw(raw, matrix)
    forward = run_fdtd(
        config,
        density=physical,
        reference_refl_monitor=reference.refl_monitor,
        store_slab_history=gradient,
        source_samples=samples,
    )
    terms = objective_terms(config, forward, reference)
    grad = None
    if gradient:
        trace_grad = 2 * forward.e_refl_monitor / terms.normalization
        grad = filtered_gradient_to_raw(gradient_from_monitor_derivatives(config, forward, trace_grad), matrix)
    return replace(forward, slab_history=None), terms, grad, physical
