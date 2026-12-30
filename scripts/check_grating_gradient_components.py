#!/usr/bin/env python3
"""Check every physical-density derivative of one saved binarized grating."""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import yaml

from grating.adjoint import autocorrelation_gradient, objective_gradient
from grating.config import run_config_from_dict
from grating.constraints import compute_autocorrelation_terms
from grating.fdtd import run_empty_reference, run_fdtd
from grating.io import git_metadata
from grating.objectives import energy_fractions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="One archived optimization run")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Compare all gradients to this archived components.csv")
    args = parser.parse_args()

    version = git_metadata()
    config_path = args.input_dir / "run.yaml"
    summary_path = args.input_dir / "summary.json"
    density_path = args.input_dir / "thresholded/density.npz"
    config = run_config_from_dict(yaml.safe_load(config_path.read_text())["config"])
    archive = json.loads(summary_path.read_text())
    with np.load(density_path, allow_pickle=False) as saved:
        density = saved["density"].astype(np.float64)
        x_um = saved["x_nm"] * 1e-3

    if config.objective.mode != "eta_r" or not config.autocorrelation.constraint:
        raise ValueError("Expected an AC-constrained optimization with eta_r as the objective")
    if density.size != config.geometry.slab_i1 - config.geometry.slab_i0 or not np.isin(density, [0.0, 1.0]).all():
        raise ValueError("Expected one binary density per design cell")
    step = float(config.optimizer.fd_h)
    if not 0.0 < step < 0.5:
        raise ValueError("Expected a positive archived perturbation below 0.5")
    signed_steps = np.where(density == 0.0, step, -step)
    if args.reference:
        expected = np.loadtxt(args.reference, delimiter=",", skiprows=1)
        np.testing.assert_array_equal(expected[:, :3], np.column_stack((x_um, density, signed_steps)))

    args.output_dir.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    reference = run_empty_reference(config)
    baseline = run_fdtd(config, density, reference.refl_monitor, store_slab_history=True)
    base_eta = energy_fractions(baseline, reference)["eta_r"]
    base_ac = compute_autocorrelation_terms(config, baseline, reference, compute_gradient=True)
    saved_metrics = archive["evaluations"]["thresholded"]["metrics"]
    np.testing.assert_allclose([base_eta, base_ac.metric], [saved_metrics["eta_r"], saved_metrics["T_AC"]], rtol=1e-9)
    if base_ac.d_metric_d_refl is None:
        raise ValueError("Missing the reflected-field derivative of the AC metric")
    adjoint_eta = objective_gradient(config, baseline, reference)
    adjoint_ac = autocorrelation_gradient(config, baseline, base_ac.d_metric_d_refl)
    del baseline

    fd_eta = np.empty_like(density)
    fd_ac = np.empty_like(density)
    perturbed = density.copy()
    for cell, increment in enumerate(signed_steps):
        perturbed[cell] = density[cell] + increment
        forward = run_fdtd(config, perturbed, reference.refl_monitor)
        eta = energy_fractions(forward, reference)["eta_r"]
        ac = compute_autocorrelation_terms(config, forward, reference).metric
        fd_eta[cell] = (eta - base_eta) / increment
        fd_ac[cell] = (ac - base_ac.metric) / increment
        perturbed[cell] = density[cell]

    errors = {}
    for quantity, adjoint, fd, archive_key in (
        ("eta_r", adjoint_eta, fd_eta, "objective"),
        ("T_AC", adjoint_ac, fd_ac, "autocorrelation"),
    ):
        archived = archive["convergence"]["thresholded_fd_check"][archive_key]
        index = archived["index"]
        np.testing.assert_allclose(
            [adjoint[index], fd[index]],
            [archived["adjoint"], archived["finite_difference"]],
            rtol=1e-7,
            atol=1e-11,
        )
        error = adjoint - fd
        errors[quantity] = {
            "relative_l2": float(np.linalg.norm(error) / np.linalg.norm(fd)),
            "max_absolute": float(np.max(np.abs(error))),
            "max_absolute_cell_zero_based": int(np.argmax(np.abs(error))),
        }

    components = np.column_stack((x_um, density, signed_steps, adjoint_eta, fd_eta, adjoint_ac, fd_ac))
    np.savetxt(
        args.output_dir / "components.csv",
        components,
        delimiter=",",
        header="x_um,density,signed_step,eta_r_adjoint,eta_r_fd,T_AC_adjoint,T_AC_fd",
        comments="",
    )
    if args.reference:
        np.testing.assert_allclose(components[:, 3:], expected[:, 3:], rtol=1e-7, atol=1e-11)
    report = {
        "solver_commit": version["commit"],
        "working_tree_modified": version["working_tree_modified"],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "input_sha256": {
            str(path.relative_to(args.input_dir)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (config_path, summary_path, density_path)
        },
        "design_seed": config.design.random_seed,
        "design_cells": int(density.size),
        "time_steps": config.grid.t_steps,
        "dx_nm": config.grid.dx * 1e9,
        "absolute_density_step": step,
        "reference_solves": 1,
        "baseline_and_perturbed_forward_solves": 1 + int(density.size),
        "adjoint_solves": 2,
        "baseline": {"eta_r": base_eta, "T_AC": base_ac.metric},
        "archived_component_reproduced": True,
        "all_components_compared": args.reference is not None,
        "errors": errors,
        "duration_seconds": time.perf_counter() - start,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
