"""Portable replay checks. No FDTD solve or optimization runs here."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import yaml
from scripts import run_revision_mma
from scripts.evaluate_design import parse_args
from scripts.prepare_article_asw_scan import asw_settings

from grating import io, rerun
from grating.config import load_config
from grating.design import initialize_density, make_chirped_g_grating
from grating.reconstruction import fit_and_reconstruct, load_thresholded_density


def test_source_archive_has_unknown_version(tmp_path, monkeypatch):
    # A source ZIP may be extracted inside an unrelated Git repository.
    monkeypatch.setattr(io, "__file__", str(tmp_path / "src/grating/io.py"))
    assert io.git_metadata() == {"commit": None, "working_tree_modified": None}


def test_read_asw_acquisition_and_release():
    old = dict(
        mode="power_memory", initial_broadband=50, total_updates=460, refresh=20, width=0.025, source_commit="abc"
    )
    new = dict(
        method="asw",
        initial_B=50,
        evaluations=460,
        refresh_evaluations=20,
        gaussian_power_fwhm_fraction=0.025,
        code_commit="abc",
    )
    for key, value in asw_settings(new).items():
        assert asw_settings(old)[key] == value
    with pytest.raises(ValueError):
        asw_settings({"method": "energy"})


@pytest.mark.parametrize(
    "method, options, expected",
    [
        ("penalty", ["--alpha", "0.01", "--lag-threshold", "0.005"], (False, 1, 0.005)),
        ("constraint", ["--bound", "0.8"], (True, 0.8, 0.01)),
    ],
)
def test_sensitivity_config(tmp_path, monkeypatch, method, options, expected):
    monkeypatch.setattr(run_revision_mma.telemetry, "configure", lambda *args: None)
    monkeypatch.setattr(run_revision_mma, "run_optimization", lambda *args, **kwargs: {})
    output = tmp_path / method
    run_revision_mma.main(["--method", method, "--output-dir", str(output), "--seed", "95", *options])
    cfg = load_config(output / "config.yaml")
    assert cfg.design.random_seed == 95
    ac = cfg.autocorrelation
    assert (ac.constraint, ac.bound, ac.lag_threshold) == expected
    assert (cfg.optimizer.maxeval, cfg.optimizer.polish_maxeval) == (160, 300)


@pytest.mark.parametrize(
    "options",
    [
        ["--method", "energy", "--bound", "1.1"],
        ["--method", "constraint", "--bound", "nan"],
        ["--method", "penalty", "--lag-threshold", "1"],
        ["--method", "energy", "--no-ac-diagnostics", "--lag-threshold", "0.01"],
    ],
)
def test_reject_invalid_ac_controls(tmp_path, options):
    with pytest.raises(SystemExit):
        run_revision_mma.main(["--output-dir", str(tmp_path / "bad"), *options])
    assert not (tmp_path / "bad").exists()


def _replay_source_grid_fit(source, tmp_path, monkeypatch):
    """Run the actual reconstruction workflow with both forward evaluations stubbed."""
    evaluated = []

    def store_density(config):
        density = initialize_density(config)
        evaluated.append(density)
        output = io.ensure_output_dir(config)
        io.write_yaml(output / "run.yaml", {"config": config.to_dict()})
        return {"output_dir": str(output)}

    monkeypatch.setattr(rerun, "run_reference", store_density)
    monkeypatch.setattr(rerun, "plot_reconstruction_comparison_from_artifacts", lambda *args, **kwargs: tmp_path)
    parent = tmp_path / "fine-parent"
    rerun.evaluate_reconstructed_design(
        source,
        fit_grid="source",
        target_dx=2.5e-9,
        t_steps=6400000,
        parent_output_dir=parent,
        reconstructed_output_dir=tmp_path / "fine-fit",
    )
    fit = json.loads((parent / "analysis/g_fit/g_fit_summary.json").read_text())
    return evaluated, fit


def test_reconstruction_grid_choice(tmp_path, monkeypatch):
    assert parse_args(["reconstruct", "run"]).fit_grid == "target"
    assert parse_args(["reconstruct", "run", "--fit-grid", "source"]).fit_grid == "source"
    cfg = load_config("examples/tap-long.yaml")
    density = make_chirped_g_grating(cfg)
    x_nm = (np.arange(density.size) + 0.5) * cfg.grid.dx * 1e9
    source = tmp_path / "source"
    (source / "thresholded").mkdir(parents=True)
    (source / "run.yaml").write_text(yaml.safe_dump({"config": cfg.to_dict()}))
    np.savez(source / "thresholded/density.npz", density=density, x_nm=x_nm)
    evaluated, fit = _replay_source_grid_fit(source, tmp_path, monkeypatch)
    coarse = fit_and_reconstruct(x_nm, density)[3]
    assert fit["phase_offset_rad"] == coarse["phase_offset_rad"]
    np.testing.assert_array_equal(evaluated[0], np.repeat(density, 4))
    np.testing.assert_array_equal(evaluated[1], np.repeat(coarse["density"], 4))


@pytest.mark.skipif("GRATING_DATA" not in os.environ, reason="Set GRATING_DATA to the extracted dataset for Fig. 6")
def test_figure6_saved_binary_geometry(tmp_path, monkeypatch):
    base = Path(os.environ["GRATING_DATA"]) / "bragg-gratings/long"
    source = base / "optimization/jobs/long/penalty/optimization/attempt-0001/run/result"
    evaluated, fit = _replay_source_grid_fit(source, tmp_path, monkeypatch)
    assert fit["phase_offset_rad"] == pytest.approx(3.163068384620192, abs=1e-12, rel=0)
    assert fit["phase_search_samples"] == 2048
    for actual, name in zip(evaluated, ["parent-fine", "fit-fine"], strict=True):
        expected = load_thresholded_density(base / "reconstruction/penalty" / name / "result")[1]
        assert expected.shape == (6880,)
        np.testing.assert_array_equal(actual, expected)
