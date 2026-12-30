from __future__ import annotations

import numpy as np
import pytest

from grating.adjoint import gradient_from_monitor_derivatives
from grating.config import GeometryConfig, GridConfig, RunConfig
from grating.fdtd import run_empty_reference, run_fdtd
from grating.filtering import build_density_filter_matrix, filtered_gradient_to_raw, physical_density_from_raw
from grating.spectral import reflectance_derivative_terms


@pytest.mark.parametrize("n,edges", [(63, (0.073, 0.37)), (64, (0.0, 0.5)), (64, (0.0625, 0.375))])
def test_spectral_trace_directional_gradient(n, edges):
    rng = np.random.default_rng(4)
    incident = np.zeros(n)
    incident[4] = 1
    reflected = rng.normal(size=n) / n
    direction = rng.normal(size=n)
    direction /= np.linalg.norm(direction)
    terms = reflectance_derivative_terms(reflected, incident, 1.0, *edges)
    expected = np.dot(terms.d_value_d_reflected, direction)
    errors = []
    for h in (1e-3, 1e-4, 1e-5, 1e-6):
        plus = reflectance_derivative_terms(reflected + h * direction, incident, 1, *edges).value
        minus = reflectance_derivative_terms(reflected - h * direction, incident, 1, *edges).value
        errors.append(abs((plus - minus) / (2 * h) - expected) / max(abs(expected), 1e-12))
    assert errors[1] < errors[0]
    assert min(errors) < 1e-7


def test_affine_reflectance_has_analytically_known_derivative_norm():
    n = 64
    incident = np.zeros(n)
    incident[0] = 1
    f = np.fft.rfftfreq(n)
    reflected = np.fft.irfft(np.sqrt(0.2 + 0.6 * f), n=n)
    terms = reflectance_derivative_terms(reflected, incident, 1, 0.037, 0.413)
    assert terms.value == pytest.approx((0.6 * (0.413 - 0.037)) ** 2, rel=1e-12)


def test_constant_reflectance_and_zero_trace():
    rng = np.random.default_rng(3)
    incident = rng.normal(size=64)
    for factor in (0, 0.7, -1.4):
        terms = reflectance_derivative_terms(factor * incident, incident, 1, 0.01, 0.49)
        assert terms.value < 1e-24
        assert np.max(np.abs(terms.d_value_d_reflected)) < 1e-10


def test_support_guard_is_explicit():
    with pytest.raises(ValueError, match="insufficient power"):
        reflectance_derivative_terms(np.ones(64), np.ones(64), 1, 0.1, 0.4)


def test_complete_filtered_fdtd_spectral_gradient():
    cfg = RunConfig(
        grid=GridConfig(n=80, dx=20e-9, t_steps=1200),
        geometry=GeometryConfig(slab_i0=30, slab_i1=50, src_pos=12, refl_mon_pos=8, inc_mon_pos=20, trans_mon_pos=65),
    )
    raw = np.linspace(0.25, 0.75, 20)
    filt = build_density_filter_matrix(20, 2.001)
    rho = physical_density_from_raw(raw, filt)
    ref = run_empty_reference(cfg)
    forward = run_fdtd(cfg, rho, ref.refl_monitor, store_slab_history=True)
    terms = reflectance_derivative_terms(forward.e_refl_monitor, ref.inc_monitor, forward.dt, 250e12, 350e12)
    grad = filtered_gradient_to_raw(gradient_from_monitor_derivatives(cfg, forward, terms.d_value_d_reflected), filt)
    direction = np.random.default_rng(7).normal(size=raw.size)
    direction /= np.linalg.norm(direction)
    expected = float(np.dot(grad, direction))
    errors = []
    for h in (1e-3, 1e-4, 1e-5):
        vals = []
        for sign in (1, -1):
            fwd = run_fdtd(cfg, physical_density_from_raw(raw + sign * h * direction, filt), ref.refl_monitor)
            vals.append(reflectance_derivative_terms(fwd.e_refl_monitor, ref.inc_monitor, fwd.dt, 250e12, 350e12).value)
        errors.append(abs((vals[0] - vals[1]) / (2 * h) - expected) / max(abs(expected), 1e-12))
    assert min(errors) < 2e-5
