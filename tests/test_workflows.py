from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from scripts.evaluate_design import parse_args as parse_evaluate_design_args

from grating.config import GeometryConfig, GridConfig, OptimizerConfig, OutputConfig, RunConfig, SourceConfig
from grating.reconstruction import analyze_run
from grating.rerun import evaluate_reconstructed_design, run_rescaled_design_reference
from grating.visualize import plot_reconstruction_comparison_from_artifacts
from grating.workflows import _autocorrelation_description, run_optimization, run_reference


def tiny_config(tmp_path, *, run_type: str, design_kind: str = "periodic", save_plots: bool = False) -> RunConfig:
    return RunConfig(
        run_type=run_type,
        grid=GridConfig(n=150, dx=20e-9, t_steps=320),
        geometry=GeometryConfig(
            slab_i0=30,
            slab_i1=120,
            src_pos=10,
            refl_mon_pos=7,
            inc_mon_pos=16,
            trans_mon_pos=135,
        ),
        source=SourceConfig(fwhm_fraction=1.0, lobes=1),
        design=replace(RunConfig().design, kind=design_kind, random_seed=4),
        optimizer=OptimizerConfig(
            maxeval=1,
            polish_maxeval=1,
            density_filter_radius_cells=2.001,
            move_limit=0.2,
            do_fd_check=False,
        ),
        outputs=OutputConfig(
            output_dir=str(tmp_path),
            save_plots=save_plots,
            save_plot_data=True,
            save_metrics_csv=True,
        ),
    )


def test_setup_description_distinguishes_autocorrelation_roles() -> None:
    base = RunConfig()
    penalty = replace(
        base,
        objective=replace(base.objective, mode="eta_r_t_ac_penalty"),
        autocorrelation=replace(base.autocorrelation, enabled=True, constraint=False),
    )
    constrained = replace(
        base,
        autocorrelation=replace(base.autocorrelation, enabled=True, constraint=True, bound=1.0),
    )

    assert _autocorrelation_description(penalty) == "T_AC penalty (no constraint), p=2, full simulation trace"
    assert _autocorrelation_description(constrained) == "T_AC constraint <= 1, p=2, full simulation trace"
    assert _autocorrelation_description(base) == "T_AC reported only (not optimized), p=2, full simulation trace"


def test_reference_writes_canonical_schema_and_local_coordinates(tmp_path) -> None:
    summary = run_reference(tiny_config(tmp_path, run_type="reference"))
    assert set(summary) == {"schema_version", "run_type", "output_dir", "evaluations"}
    assert set(summary["evaluations"]) == {"thresholded"}
    path = tmp_path / "thresholded" / "density.npz"
    with np.load(path, allow_pickle=False) as data:
        assert set(data.files) == {"density", "x_nm", "variant"}
        assert data["x_nm"][0] == 10.0
        assert data["x_nm"][-1] == 1790.0
    with (tmp_path / "run.yaml").open(encoding="utf-8") as handle:
        metadata = yaml.safe_load(handle)
    assert metadata["derived"]["metric_time_window"] == "complete simulation trace"
    assert metadata["derived"]["autocorrelation_power"] == 2
    assert set(metadata["git"]) == {"commit", "working_tree_modified"}


def test_mmapy_optimization_writes_two_unambiguous_variants(tmp_path) -> None:
    summary = run_optimization(tiny_config(tmp_path, run_type="optimization", design_kind="random"), verbose=False)
    assert set(summary["evaluations"]) == {"thresholded", "pre_threshold"}
    assert summary["convergence"]["optimizer"] == "mma"
    assert summary["convergence"]["final_iteration_count"] == 2
    with np.load(tmp_path / "thresholded" / "density.npz", allow_pickle=False) as data:
        assert set(np.unique(data["density"])) <= {0.0, 1.0}
    with (tmp_path / "summary.json").open(encoding="utf-8") as handle:
        saved = json.load(handle)
    assert "final_metrics" not in saved
    assert "time_domain_metrics" not in saved


def test_penalty_optimization_can_skip_unused_thresholded_evaluation(tmp_path) -> None:
    config = tiny_config(tmp_path, run_type="optimization", design_kind="random")
    config = replace(config, outputs=replace(config.outputs, evaluate_thresholded=False))
    summary = run_optimization(config, verbose=False)
    assert set(summary["evaluations"]) == {"pre_threshold"}
    assert "thresholded_objective" not in summary["convergence"]
    assert summary["convergence"]["pre_threshold_objective"] == pytest.approx(
        summary["evaluations"]["pre_threshold"]["metrics"]["objective"]
    )
    assert "last_history_objective" in summary["convergence"]
    assert not (tmp_path / "thresholded").exists()


def test_g_fit_artifact_can_be_loaded_as_reference_design(tmp_path) -> None:
    parent = tmp_path / "parent"
    parent_config = tiny_config(parent, run_type="reference", design_kind="chirped_g", save_plots=True)
    run_reference(parent_config)
    reconstructed = analyze_run(parent, phase_samples=128)
    rerun = tmp_path / "reconstructed"
    imported = replace(
        parent_config,
        design=replace(parent_config.design, kind="imported", imported_npz=str(reconstructed)),
        outputs=replace(parent_config.outputs, output_dir=str(rerun)),
    )
    summary = run_reference(imported)
    assert summary["evaluations"]["thresholded"]["metrics"]["eta_r"] >= 0.0
    assert (rerun / "thresholded" / "density.npz").exists()
    comparison = plot_reconstruction_comparison_from_artifacts(
        imported,
        parent,
        rerun,
        reconstructed_density_npz=reconstructed,
    )
    assert comparison is not None
    assert comparison.exists()


def test_evaluate_design_cli_uses_explicit_subcommands() -> None:
    rerun = parse_evaluate_design_args(["rerun", "run"])
    reconstruct = parse_evaluate_design_args(["reconstruct", "run"])
    assert rerun.command == "rerun"
    assert rerun.target_dx_nm is None
    assert reconstruct.command == "reconstruct"
    assert reconstruct.target_dx_nm == 5.0


def test_rerun_and_reconstruction_workflows_share_one_evaluation_api(tmp_path) -> None:
    source = tmp_path / "source"
    run_reference(tiny_config(source, run_type="reference", design_kind="chirped_g", save_plots=True))

    rerun_dir = tmp_path / "rerun"
    rerun_summary = run_rescaled_design_reference(source, output_dir=rerun_dir)
    assert Path(rerun_summary["output_dir"]) == rerun_dir
    assert (rerun_dir / "thresholded" / "density.npz").exists()

    result = evaluate_reconstructed_design(
        source,
        parent_output_dir=tmp_path / "parent_rerun",
        reconstructed_output_dir=tmp_path / "reconstructed_rerun",
        target_dx=20e-9,
        phase_samples=64,
    )
    assert Path(result["reconstructed_density_npz"]).exists()
    assert Path(result["comparison"]).exists()
