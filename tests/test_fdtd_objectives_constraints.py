from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from grating.config import (
    AutocorrelationConfig,
    GeometryConfig,
    GridConfig,
    ObjectiveConfig,
    OptimizerConfig,
    RunConfig,
    load_config,
)
from grating.constraints import autocorr_full, compute_autocorrelation_terms, resolve_tau_min
from grating.fdtd import FDTDResult, run_empty_reference
from grating.gradients import check_autocorrelation_gradient_directional, check_objective_gradient_directional
from grating.objectives import energy_fractions, objective_terms
from grating.source import build_source_waveform


def _result(signal: np.ndarray, *, incident: np.ndarray | None = None, dt: float = 1e-16) -> FDTDResult:
    trace = np.asarray(signal, dtype=np.float64)
    inc = trace if incident is None else np.asarray(incident, dtype=np.float64)
    return FDTDResult(
        x_nm=np.arange(4, dtype=float),
        dt=dt,
        frames=np.empty((0, 4)),
        t_saved_fs=np.array([]),
        refl_monitor=trace.copy(),
        inc_monitor=inc.copy(),
        trans_monitor=np.zeros_like(trace),
        t_monitor=np.arange(len(trace)) * dt,
        e_refl_monitor=trace.copy(),
        eps_r=np.ones(4),
        density=None,
        slab_history=None,
    )


def test_energy_fractions_use_the_complete_common_trace() -> None:
    incident = np.array([1.0, 2.0, 3.0, 4.0])
    reflected = np.array([0.5, 1.0, 1.5, 8.0])
    transmitted = np.array([0.25, 0.5, 0.75, 1.0])
    reference = _result(incident, incident=incident)
    result = replace(_result(reflected, incident=incident), trans_monitor=transmitted)
    metrics = energy_fractions(result, reference)
    assert metrics["eta_r"] == pytest.approx(np.sum(reflected**2) / np.sum(incident**2))
    assert metrics["eta_t"] == pytest.approx(np.sum(transmitted**2) / np.sum(incident**2))
    assert reflected[-1] ** 2 > np.sum(reflected[:-1] ** 2)  # proves the tail materially participates


def test_autocorrelation_is_full_linear_and_even() -> None:
    signal = np.array([1.0, -2.0, 0.5, 3.0])
    correlation, lags = autocorr_full(signal, dt=0.25)
    assert np.array_equal(lags, np.arange(-3, 4))
    assert np.allclose(correlation, correlation[::-1])
    assert correlation[3] == pytest.approx(0.25 * np.sum(signal**2))


def test_t_ac_is_invariant_to_reflected_amplitude_and_equals_one_for_reference_shape() -> None:
    config = replace(RunConfig(), autocorrelation=AutocorrelationConfig(enabled=True, tau_min=2e-16))
    incident = np.array([0.0, 1.0, -0.4, 0.2, 0.0, 0.0])
    reference = _result(incident, incident=incident)
    metric_a = compute_autocorrelation_terms(config, _result(2.5 * incident), reference).metric
    metric_b = compute_autocorrelation_terms(config, _result(-0.2 * incident), reference).metric
    assert metric_a == pytest.approx(1.0, rel=1e-12, abs=1e-12)
    assert metric_b == pytest.approx(metric_a, rel=1e-12, abs=1e-12)


def test_t_ac_signal_derivative_matches_central_difference() -> None:
    config = replace(RunConfig(), autocorrelation=AutocorrelationConfig(enabled=True, tau_min=2e-16))
    incident = np.array([0.0, 1.0, -0.4, 0.2, 0.1, 0.0])
    signal = np.array([0.0, 0.7, -0.2, 0.4, -0.1, 0.05])
    reference = _result(incident, incident=incident)
    terms = compute_autocorrelation_terms(config, _result(signal), reference, compute_gradient=True)
    index = 3
    h = 1e-6
    plus = signal.copy()
    minus = signal.copy()
    plus[index] += h
    minus[index] -= h
    finite_difference = (
        compute_autocorrelation_terms(config, _result(plus), reference).metric
        - compute_autocorrelation_terms(config, _result(minus), reference).metric
    ) / (2.0 * h)
    assert terms.d_metric_d_refl is not None
    assert terms.d_metric_d_refl[index] == pytest.approx(finite_difference, rel=3e-5, abs=1e-7)


def test_penalty_objective_matches_documented_equation() -> None:
    config = replace(
        RunConfig(),
        objective=ObjectiveConfig(mode="eta_r_t_ac_penalty"),
        autocorrelation=AutocorrelationConfig(enabled=True, penalty_alpha=0.01),
    )
    incident = np.array([1.0, 0.5, 0.0])
    reflected = np.array([0.5, 0.25, 0.0])
    terms = objective_terms(config, _result(reflected), _result(incident, incident=incident), t_ac_penalty=0.0123)
    assert terms.objective == pytest.approx(0.99 * terms.eta_r - 0.0123)


def test_source_tau_min_matches_documented_value() -> None:
    config = load_config("configs/statistics_reflection.yaml")
    _, incident = build_source_waveform(config)
    tau_min = resolve_tau_min(config, incident, config.grid.cfl * config.grid.dx / 299792458.0)
    assert tau_min * 1e15 == pytest.approx(10.14, abs=0.15)


def test_fdtd_adjoint_gradients_match_directional_finite_differences() -> None:
    """Guard optimizer physics after repository refactors."""
    config = RunConfig(
        grid=GridConfig(n=80, dx=20e-9, t_steps=600),
        geometry=GeometryConfig(
            slab_i0=30,
            slab_i1=50,
            src_pos=12,
            refl_mon_pos=8,
            inc_mon_pos=20,
            trans_mon_pos=65,
        ),
        autocorrelation=AutocorrelationConfig(enabled=True, tau_min=2e-15),
        optimizer=OptimizerConfig(fd_h=1e-5),
    )
    density = np.linspace(0.25, 0.75, 20)
    reference = run_empty_reference(config)

    eta_r_check = check_objective_gradient_directional(config, density, reference, seed=4)
    t_ac_check = check_autocorrelation_gradient_directional(config, density, reference, seed=5)

    assert eta_r_check.ratio == pytest.approx(1.0, rel=2e-5)
    assert t_ac_check.ratio == pytest.approx(1.0, rel=2e-5)
