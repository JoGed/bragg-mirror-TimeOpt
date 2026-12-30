from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from grating.config import AutocorrelationConfig, load_config
from grating.source import build_source_waveform, source_parameters


def test_default_penalty_weight_is_0p01() -> None:
    assert AutocorrelationConfig().penalty_alpha == pytest.approx(0.01)


@pytest.mark.parametrize(
    "path",
    [
        "configs/statistics_reflection.yaml",
        "configs/statistics_autocorrelation_constrained.yaml",
        "configs/penalty_sweep_seed84.yaml",
        "examples/long-grating.yaml",
        "configs/reference_periodic.yaml",
        "configs/reference_chirped.yaml",
        "configs/reference_large_periodic.yaml",
        "configs/reference_large_chirped.yaml",
    ],
)
def test_supported_configs_validate(path: str) -> None:
    load_config(path).validate()


def test_configs_contains_exactly_the_seven_supported_yaml_files() -> None:
    assert {path.as_posix() for path in Path("configs").rglob("*.yaml")} == {
        "configs/statistics_reflection.yaml",
        "configs/statistics_autocorrelation_constrained.yaml",
        "configs/penalty_sweep_seed84.yaml",
        "configs/reference_periodic.yaml",
        "configs/reference_chirped.yaml",
        "configs/reference_large_periodic.yaml",
        "configs/reference_large_chirped.yaml",
    }


def test_supported_iteration_budgets_and_geometry() -> None:
    statistics = load_config("configs/statistics_reflection.yaml")
    sweep = load_config("configs/penalty_sweep_seed84.yaml")
    g_fit = load_config("examples/long-grating.yaml")
    assert statistics.optimizer.maxeval + statistics.optimizer.polish_maxeval == 460
    assert sweep.optimizer.maxeval + sweep.optimizer.polish_maxeval == 2000
    assert sweep.outputs.evaluate_thresholded is False
    assert statistics.outputs.evaluate_thresholded is True
    assert g_fit.optimizer.maxeval + g_fit.optimizer.polish_maxeval == 650
    assert g_fit.design.random_seed == 84
    assert g_fit.grid.t_steps == 800000
    assert g_fit.grid.n == 2402
    assert g_fit.geometry.slab_i1 - g_fit.geometry.slab_i0 == 1720
    assert (g_fit.geometry.slab_i1 - g_fit.geometry.slab_i0) * g_fit.grid.dx == pytest.approx(17.2e-6)


def test_source_matches_hann_windowed_sinc_formula() -> None:
    config = load_config("configs/statistics_reflection.yaml")
    time, signal = build_source_waveform(config)
    params = source_parameters(config.source, time[1] - time[0])
    tau = time - params.t0
    active = np.abs(tau) <= params.t_half_support
    expected = np.zeros_like(signal)
    expected[active] = (
        np.sinc(2.0 * params.bandwidth_half * tau[active])
        * 0.5
        * (1.0 + np.cos(np.pi * tau[active] / params.t_half_support))
        * np.cos(2.0 * np.pi * params.f0 * tau[active])
    )
    assert np.allclose(signal, expected)
