from __future__ import annotations

import json
from dataclasses import replace

import numpy as np

from grating.config import AutocorrelationConfig, OutputConfig, RunConfig
from grating.objectives import ObjectiveTerms
from grating.visualize import plot_optimization_history


def _rows() -> list[dict]:
    return [
        {
            "iteration": 1,
            "objective": 0.2,
            "eta_r": 0.2,
            "eta_t": 0.79,
            "eta_r_plus_eta_t": 0.99,
            "T_AC": 1.2,
            "T_AC_constraint": 0.2,
            "T_AC_penalty": None,
            "M_nd_percent": 32.0,
            "density_change": 0.0,
            "gradient_norm": 3.0,
            "filter_radius_cells": 2.001,
            "move_limit": 0.2,
            "stage_index": 0,
            "stage_label": "filtered",
            "fd_objective_ratio": 1.01,
            "fd_objective_density_space": "raw_filtered",
            "fd_autocorrelation_ratio": None,
            "fd_autocorrelation_density_space": None,
        },
        {
            "iteration": 2,
            "objective": 0.4,
            "eta_r": 0.4,
            "eta_t": 0.59,
            "eta_r_plus_eta_t": 0.99,
            "T_AC": 0.9,
            "T_AC_constraint": -0.1,
            "T_AC_penalty": None,
            "M_nd_percent": 18.0,
            "density_change": 0.2,
            "gradient_norm": 2.0,
            "filter_radius_cells": 0.0,
            "move_limit": 0.2,
            "stage_index": 1,
            "stage_label": "polish",
            "fd_objective_ratio": 0.99,
            "fd_objective_density_space": "physical",
            "fd_autocorrelation_ratio": None,
            "fd_autocorrelation_density_space": None,
        },
    ]


def _config(tmp_path, constrained: bool = False) -> RunConfig:
    return replace(
        RunConfig(),
        autocorrelation=AutocorrelationConfig(enabled=constrained, constraint=constrained),
        outputs=OutputConfig(output_dir=str(tmp_path), save_plots=True, save_plot_data=True),
    )


def _terms() -> ObjectiveTerms:
    return ObjectiveTerms(0.5, 0.5, 0.49, 0.99, 1.0, t_ac=0.9, t_ac_constraint=-0.1)


def test_history_artifact_uses_canonical_names(tmp_path) -> None:
    plot_optimization_history(
        _config(tmp_path),
        tmp_path,
        _rows(),
        thresholded_terms=_terms(),
        thresholded_mnd_percent=0.0,
    )
    with np.load(tmp_path / "optimization_history.npz", allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata_json"].item()))
        assert metadata["thresholded_marker"] == "circle"
        assert "thresholded_eta_r" in data.files
        assert "log_rt_eps" not in data.files
        assert "J_R" not in data.files


def test_constraint_history_records_t_ac_constraint(tmp_path) -> None:
    plot_optimization_history(
        _config(tmp_path, constrained=True),
        tmp_path,
        _rows(),
        thresholded_terms=_terms(),
        thresholded_mnd_percent=0.0,
    )
    with np.load(tmp_path / "optimization_history.npz", allow_pickle=False) as data:
        assert "T_AC_constraint" in data.files
        assert np.allclose(data["T_AC_constraint"], [0.2, -0.1])
