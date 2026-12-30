from dataclasses import replace

import numpy as np
import pytest

from grating.adjoint import gradient_from_monitor_derivatives
from grating.config import AutocorrelationConfig, GeometryConfig, GridConfig, OptimizerConfig, RunConfig
from grating.constraints import compute_autocorrelation_terms
from grating.fdtd import run_empty_reference, run_fdtd
from grating.filtering import build_density_filter_matrix
from grating.optimize import _MMAStage, _MMAStageEvaluator


def tiny_config():
    return RunConfig(
        grid=GridConfig(n=80, dx=20e-9, t_steps=600),
        geometry=GeometryConfig(slab_i0=30, slab_i1=50, src_pos=12, refl_mon_pos=8, inc_mon_pos=20, trans_mon_pos=65),
        autocorrelation=AutocorrelationConfig(enabled=True, constraint=True, tau_min=2e-15),
        optimizer=OptimizerConfig(do_fd_check=False),
    )


@pytest.mark.parametrize("source_kind", ["energy", "ac", "combined"])
def test_row_conversion_matches_full_float64_history_exactly(source_kind):
    config = tiny_config()
    reference = run_empty_reference(config)
    forward = run_fdtd(config, np.linspace(0.25, 0.75, 20), reference.refl_monitor, store_slab_history=True)
    ac = compute_autocorrelation_terms(config, forward, reference, compute_gradient=True)
    energy = 2 * forward.e_refl_monitor / np.sum(reference.inc_monitor**2)
    sources = {"energy": energy, "ac": ac.d_metric_d_refl, "combined": 0.99 * energy - 0.01 * ac.d_metric_d_refl}
    old_storage = replace(forward, slab_history=forward.slab_history.astype(np.float64))
    expected = gradient_from_monitor_derivatives(config, old_storage, sources[source_kind])
    actual = gradient_from_monitor_derivatives(config, forward, sources[source_kind])
    np.testing.assert_array_equal(actual, expected)


def test_evaluator_releases_history_after_both_gradients_and_before_record(monkeypatch):
    config = tiny_config()
    config = replace(config, optimizer=replace(config.optimizer, do_fd_check=True))
    reference = run_empty_reference(config)
    evaluator = _MMAStageEvaluator(
        config,
        reference,
        build_density_filter_matrix(20, 2),
        _MMAStage("test", 2, 2, 0),
        verbose=False,
        iteration_offset=0,
        previous_physical_density=None,
    )
    density = np.linspace(0.25, 0.75, 20)
    first = evaluator.evaluate(density, compute_gradient=True)
    assert first["forward"].slab_history is None
    assert np.all(np.isfinite(first["constraint_grad_raw"]))
    assert evaluator.evaluate(density.copy(), compute_gradient=True) is first
    second = evaluator.evaluate(density + 0.001, compute_gradient=True)
    assert second is not first
    assert second["forward"].slab_history is None

    def diagnostic(*args, **kwargs):
        assert evaluator._cache["forward"].slab_history is None
        return None, None

    monkeypatch.setattr("grating.optimize._run_filtered_fd_checks", diagnostic)
    evaluator.record(density + 0.001, second)
    assert evaluator.rows[0]["iteration"] == 1
