"""High-level simulation and optimization workflows.

The canonical serialized schema contains one unambiguous name for each
physical quantity.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from grating.artifacts import VARIANT_PRE_THRESHOLD, VARIANT_THRESHOLDED, variant_dir
from grating.config import RunConfig
from grating.constraints import autocorrelation_requested, compute_autocorrelation_terms
from grating.design import initialize_density, region_length
from grating.fdtd import FDTDResult, run_empty_reference, run_fdtd
from grating.filtering import build_density_filter_matrix, physical_density_from_raw
from grating.grid import time_step
from grating.io import ensure_output_dir, run_metadata, save_plot_data, write_json, write_metrics_csv, write_yaml
from grating.materials import non_discreteness
from grating.objectives import band_limited_spectral_metrics, energy_fractions, objective_terms
from grating.optimize import OptimizationResult, evaluate_density, optimize_density
from grating.source import excitation_diagnostics, fwhm_bounds, signal_spectrum
from grating.visualize import (
    autocorrelation_plot_arrays,
    plot_optimization_history,
    plot_reflectance_frequency,
    plot_reflectance_time,
    plot_setup,
    plot_source_diagnostics,
)


def _console():
    try:
        from rich.console import Console
    except ImportError:
        return None
    return Console()


def _objective_description(config: RunConfig) -> str:
    if config.objective.mode == "eta_r_t_ac_penalty":
        alpha = config.autocorrelation.penalty_alpha
        return f"(1-alpha) eta_r - alpha T_AC (alpha={alpha:g})"
    return "eta_r"


def _autocorrelation_description(config: RunConfig) -> str:
    """Describe how T_AC participates in the configured run."""
    if not autocorrelation_requested(config):
        return "disabled, including diagnostic evaluation"
    uses_penalty = config.objective.mode == "eta_r_t_ac_penalty"
    uses_constraint = config.autocorrelation.constraint
    if uses_penalty and uses_constraint:
        role = f"T_AC penalty and constraint <= {config.autocorrelation.bound:g}"
    elif uses_constraint:
        role = f"T_AC constraint <= {config.autocorrelation.bound:g}"
    elif uses_penalty:
        role = "T_AC penalty (no constraint)"
    else:
        role = "T_AC reported only (not optimized)"
    return f"{role}, p=2, full simulation trace"


def print_run_setup(config: RunConfig, output_dir: Path, run_kind: str, objective_label=None) -> None:
    """Print the main physical and numerical settings before a run."""
    dt = time_step(config.grid)
    rows = [
        ("run", run_kind),
        ("output", str(output_dir)),
        ("grid", f"n={config.grid.n}, dx={config.grid.dx * 1e9:.3f} nm, CFL={config.grid.cfl:g}"),
        ("time", f"steps={config.grid.t_steps}, total={dt * config.grid.t_steps * 1e15:.3f} fs"),
        (
            "design region",
            f"{config.geometry.slab_i0}:{config.geometry.slab_i1} "
            f"({region_length(config) * config.grid.dx * 1e6:.3f} um)",
        ),
        ("objective", objective_label or _objective_description(config)),
        (
            "autocorrelation",
            _autocorrelation_description(config),
        ),
    ]
    if run_kind == "optimization":
        rows.append(
            (
                "optimizer",
                f"mmapy MMA, maxeval={config.optimizer.maxeval}, move={config.optimizer.move_limit:g}, "
                f"filter={config.optimizer.density_filter_radius_cells:g} cells, "
                f"polish={config.optimizer.polish_maxeval}",
            )
        )
    console = _console()
    if console is None:
        for key, value in rows:
            print(f"{key}: {value}")
        return
    from rich.table import Table

    table = Table(title=f"{run_kind.title()} setup", show_header=False, box=None)
    for key, value in rows:
        table.add_row(key, value)
    console.print(table)


def print_final_summary(summary: dict[str, Any], run_kind: str) -> None:
    """Print the canonical scalar metrics."""
    evaluations = summary["evaluations"]
    selected = evaluations.get(VARIANT_THRESHOLDED) or next(iter(evaluations.values()))
    metrics = selected["metrics"]
    print(
        f"{run_kind}: objective={metrics['objective']:.6g}, eta_r={metrics['eta_r']:.6g}, "
        f"eta_t={metrics['eta_t']:.6g}, "
        f"T_AC={'disabled' if metrics['T_AC'] is None else format(metrics['T_AC'], '.6g')}, "
        f"M_nd={metrics['M_nd_percent']:.6g}%"
    )


def _derived_source_metadata(config: RunConfig) -> dict[str, Any]:
    diagnostics = excitation_diagnostics(config)
    f_lo, f_hi, _ = fwhm_bounds(diagnostics["frequency"], diagnostics["power"])
    params = diagnostics["params"]
    return {
        "dt_s": time_step(config.grid),
        "simulation_time_s": time_step(config.grid) * config.grid.t_steps,
        "source_f0_hz": params.f0,
        "requested_fwhm_hz": params.df_fwhm_target,
        "measured_fwhm_lo_hz": f_lo,
        "measured_fwhm_hi_hz": f_hi,
        "metric_time_window": "complete simulation trace",
        "autocorrelation_power": 2,
    }


def _evaluate(
    config: RunConfig,
    result: FDTDResult,
    reference: FDTDResult,
    density: np.ndarray,
    density_role: str,
    *,
    terms=None,
    ac_terms=None,
) -> dict[str, Any]:
    if ac_terms is None and autocorrelation_requested(config):
        ac_terms = compute_autocorrelation_terms(config, result, reference, compute_gradient=False)
    penalty = (
        config.autocorrelation.penalty_alpha * ac_terms.metric
        if config.objective.mode == "eta_r_t_ac_penalty"
        else None
    )
    terms = terms or objective_terms(
        config,
        result,
        reference,
        t_ac_penalty=penalty,
        t_ac=None if ac_terms is None else ac_terms.metric,
        t_ac_constraint=None if ac_terms is None else ac_terms.constraint_value,
    )
    fractions = energy_fractions(result, reference)
    incident = signal_spectrum(reference.inc_monitor, reference.dt)
    f_lo, f_hi, _ = fwhm_bounds(incident["frequency"], incident["power"])
    spectral = band_limited_spectral_metrics(result, reference, f_lo, f_hi)
    return {
        "density_role": density_role,
        "metrics": {
            "objective": terms.objective,
            "eta_r": terms.eta_r,
            "eta_t": terms.eta_t,
            "eta_r_plus_eta_t": terms.eta_sum,
            "T_AC": None if ac_terms is None else ac_terms.metric,
            "T_AC_bound": None if ac_terms is None else ac_terms.bound,
            "T_AC_constraint": None if ac_terms is None else ac_terms.constraint_value,
            "T_AC_penalty": penalty,
            "M_nd_percent": non_discreteness(density),
        },
        "energies": {
            "incident": fractions["inc_energy"],
            "reflected": fractions["refl_energy"],
            "transmitted": fractions["trans_energy"],
        },
        "band_limited_spectral_metrics": spectral,
        "autocorrelation": None
        if ac_terms is None
        else {
            "tau_min_fs": ac_terms.lag_min_s * 1e15,
            "power": 2,
            "source_tail_norm": ac_terms.source_tail_norm,
            "signal_tail_raw": ac_terms.signal_tail_raw,
        },
    }


def _write_variant(
    config: RunConfig,
    run_dir: Path,
    reference: FDTDResult,
    density: np.ndarray,
    variant: str,
    density_role: str,
    *,
    result: FDTDResult | None = None,
    terms=None,
    ac_terms=None,
) -> dict[str, Any]:
    output_dir = variant_dir(run_dir, variant)
    output_dir.mkdir(parents=True, exist_ok=True)
    rho = np.asarray(density, dtype=np.float64)
    result = result or run_fdtd(config, density=rho, reference_refl_monitor=reference.refl_monitor)
    if ac_terms is None and autocorrelation_requested(config):
        ac_terms = compute_autocorrelation_terms(config, result, reference, compute_gradient=False)
    plot_setup(config, output_dir, rho, name="setup", density_label=density_role)
    plot_reflectance_time(config, output_dir, result, reference)
    plot_reflectance_frequency(config, output_dir, result, reference)
    if config.outputs.save_plot_data:
        x_nm = (np.arange(rho.size, dtype=np.float64) + 0.5) * config.grid.dx * 1e9
        np.savez_compressed(output_dir / "density.npz", density=rho, x_nm=x_nm, variant=np.asarray(variant))
        if ac_terms is not None:
            save_plot_data(
                output_dir / "autocorrelation_terms.npz",
                {"plot_kind": "autocorrelation_terms", "variant": variant},
                autocorrelation_plot_arrays(ac_terms),
            )
    return _evaluate(config, result, reference, rho, density_role, terms=terms, ac_terms=ac_terms)


def _write_metadata(config: RunConfig, output_dir: Path) -> None:
    write_yaml(output_dir / "run.yaml", run_metadata(config, derived=_derived_source_metadata(config)))


def run_reference(config: RunConfig) -> dict[str, Any]:
    """Run and serialize one fixed design without implicit comparison curves."""
    output_dir = ensure_output_dir(config)
    print_run_setup(config, output_dir, "reference")
    reference = run_empty_reference(config)
    density = initialize_density(config)
    result = run_fdtd(config, density=density, reference_refl_monitor=reference.refl_monitor)
    plot_source_diagnostics(config, output_dir)
    evaluation = _write_variant(
        config,
        output_dir,
        reference,
        density,
        VARIANT_THRESHOLDED,
        "fixed design",
        result=result,
    )
    summary = {
        "schema_version": 1,
        "run_type": "reference",
        "output_dir": str(output_dir),
        "evaluations": {VARIANT_THRESHOLDED: evaluation},
    }
    _write_metadata(config, output_dir)
    write_json(output_dir / "summary.json", summary)
    print_final_summary(summary, "reference")
    return summary


def run_optimization(
    config: RunConfig, verbose: bool = True, *, evaluator_factory=None, endpoint_metrics=None, objective_label=None
) -> dict[str, Any]:
    """Run mmapy MMA optimization and evaluate the requested terminal variants."""
    output_dir = ensure_output_dir(config)
    print_run_setup(config, output_dir, "optimization", objective_label)
    reference = run_empty_reference(config)
    density0 = initialize_density(config)
    plot_source_diagnostics(config, output_dir)
    filter_matrix = build_density_filter_matrix(len(density0), config.optimizer.density_filter_radius_cells)
    initial_physical = physical_density_from_raw(density0, filter_matrix)
    plot_setup(config, output_dir, initial_physical, name="setup_initial", density_label="initial physical density")
    result: OptimizationResult = optimize_density(
        config, density0, reference, verbose=verbose, evaluator_factory=evaluator_factory
    )

    pre_forward, pre_terms, _, pre_ac, _ = evaluate_density(
        config, result.pre_threshold_density, reference, compute_gradient=False
    )
    pre_threshold = _write_variant(
        config,
        output_dir,
        reference,
        result.pre_threshold_density,
        VARIANT_PRE_THRESHOLD,
        "pre-threshold density",
        result=pre_forward,
        terms=pre_terms,
        ac_terms=pre_ac,
    )
    evaluations = {VARIANT_PRE_THRESHOLD: pre_threshold}
    if (
        result.thresholded_density is not None
        and result.thresholded_forward is not None
        and result.thresholded_terms is not None
    ):
        evaluations[VARIANT_THRESHOLDED] = _write_variant(
            config,
            output_dir,
            reference,
            result.thresholded_density,
            VARIANT_THRESHOLDED,
            "thresholded density",
            result=result.thresholded_forward,
            terms=result.thresholded_terms,
            ac_terms=result.thresholded_autocorrelation,
        )
    if endpoint_metrics is not None:
        for variant, forward in (
            (VARIANT_PRE_THRESHOLD, pre_forward),
            (VARIANT_THRESHOLDED, result.thresholded_forward),
        ):
            if variant in evaluations:
                metrics = evaluations[variant]["metrics"]
                metrics.update(endpoint_metrics(forward, reference, metrics))
    plot_optimization_history(
        config,
        output_dir,
        result.metrics,
        thresholded_terms=result.thresholded_terms,
        thresholded_mnd_percent=0.0 if result.thresholded_terms is not None else None,
    )
    if config.outputs.save_metrics_csv:
        write_metrics_csv(output_dir / "metrics.csv", result.metrics)
    summary = {
        "schema_version": 1,
        "run_type": "optimization",
        "output_dir": str(output_dir),
        "evaluations": evaluations,
        "convergence": {
            **result.convergence,
            "pre_threshold_objective": pre_terms.objective,
        },
    }
    if endpoint_metrics is not None:
        for variant, record in evaluations.items():
            summary["convergence"][f"{variant}_objective"] = record["metrics"]["objective"]
    _write_metadata(config, output_dir)
    write_json(output_dir / "summary.json", summary)
    print_final_summary(summary, "optimization")
    return summary
