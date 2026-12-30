"""Optimization loops for 1D density optimization."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from grating.adjoint import autocorrelation_gradient, objective_gradient
from grating.config import RunConfig
from grating.constraints import (
    AutocorrelationTerms,
    autocorrelation_requested,
    compute_autocorrelation_terms,
    linear_penalty_weight,
)
from grating.fdtd import FDTDResult, run_fdtd
from grating.filtering import (
    build_density_filter_matrix,
    filtered_gradient_to_raw,
    max_density_change,
    physical_density_from_raw,
)
from grating.gradients import (
    GradientCheck,
    check_autocorrelation_gradient,
    check_filtered_autocorrelation_gradient,
    check_filtered_objective_gradient,
    check_objective_gradient,
)
from grating.materials import non_discreteness, validate_density
from grating.objectives import ObjectiveTerms, objective_terms
from grating.telemetry import check_deadline, measure, progress


@dataclass(frozen=True)
class OptimizationResult:
    """Final density, metrics, and diagnostics from an optimization run."""

    thresholded_density: np.ndarray | None
    pre_threshold_density: np.ndarray
    metrics: list[dict[str, Any]]
    thresholded_forward: FDTDResult | None
    thresholded_terms: ObjectiveTerms | None
    thresholded_autocorrelation: AutocorrelationTerms | None
    convergence: dict[str, Any]


def _console():
    try:
        from rich.console import Console
    except ImportError:
        return None
    return Console()


def _record_row(
    iteration: int,
    terms: ObjectiveTerms,
    density: np.ndarray,
    grad: np.ndarray,
    ac_terms: AutocorrelationTerms | None,
    t_ac_penalty: float | None,
    fd_objective: GradientCheck | None,
    fd_autocorr: GradientCheck | None,
) -> dict[str, Any]:
    return {
        "iteration": int(iteration),
        "objective": float(terms.objective),
        "eta_r": float(terms.eta_r),
        "eta_t": float(terms.eta_t),
        "eta_r_plus_eta_t": float(terms.eta_sum),
        "T_AC": None if ac_terms is None else float(ac_terms.metric),
        "T_AC_bound": None if ac_terms is None else float(ac_terms.bound),
        "T_AC_constraint": None if ac_terms is None else float(ac_terms.constraint_value),
        "T_AC_penalty": None if t_ac_penalty is None else float(t_ac_penalty),
        "M_nd_percent": non_discreteness(density),
        "gradient_norm": float(np.linalg.norm(grad)),
        "fd_objective_index": None if fd_objective is None else fd_objective.index,
        "fd_objective_finite_difference": None if fd_objective is None else fd_objective.finite_difference,
        "fd_objective_adjoint": None if fd_objective is None else fd_objective.adjoint,
        "fd_objective_ratio": None if fd_objective is None else fd_objective.ratio,
        "fd_objective_density_space": None if fd_objective is None else fd_objective.density_space,
        "fd_autocorrelation_index": None if fd_autocorr is None else fd_autocorr.index,
        "fd_autocorrelation_finite_difference": None if fd_autocorr is None else fd_autocorr.finite_difference,
        "fd_autocorrelation_adjoint": None if fd_autocorr is None else fd_autocorr.adjoint,
        "fd_autocorrelation_ratio": None if fd_autocorr is None else fd_autocorr.ratio,
        "fd_autocorrelation_density_space": None if fd_autocorr is None else fd_autocorr.density_space,
    }


def hard_threshold_density(density: np.ndarray) -> np.ndarray:
    """Return the thresholded binary density using rho >= 0.5."""
    return (np.asarray(density, dtype=np.float64) >= 0.5).astype(np.float64)


def evaluate_density(
    config: RunConfig,
    density: np.ndarray,
    reference: FDTDResult,
    compute_gradient: bool = True,
) -> tuple[FDTDResult, ObjectiveTerms, np.ndarray, AutocorrelationTerms | None, float | None]:
    """Evaluate objective, optional gradient, and autocorrelation terms."""
    forward = run_fdtd(
        config,
        density=density,
        reference_refl_monitor=reference.refl_monitor,
        store_slab_history=compute_gradient,
    )
    ac_terms = None
    penalty = None
    derivative = 0.0
    ac_needs_gradient = compute_gradient and (
        config.objective.mode == "eta_r_t_ac_penalty" or config.autocorrelation.constraint
    )
    if autocorrelation_requested(config):
        ac_terms = compute_autocorrelation_terms(config, forward, reference, compute_gradient=ac_needs_gradient)
    if config.objective.mode == "eta_r_t_ac_penalty":
        penalty = config.autocorrelation.penalty_alpha * ac_terms.metric
        derivative = linear_penalty_weight(config)
    terms = objective_terms(
        config,
        forward,
        reference,
        t_ac_penalty=penalty,
        t_ac=None if ac_terms is None else ac_terms.metric,
        t_ac_constraint=None if ac_terms is None else ac_terms.constraint_value,
    )
    if not compute_gradient:
        return forward, terms, np.zeros_like(density), ac_terms, penalty
    grad = objective_gradient(
        config,
        forward,
        reference,
        ac_derivative_metric=derivative,
        d_ac_d_refl=None if ac_terms is None else ac_terms.d_metric_d_refl,
    )
    return forward, terms, grad, ac_terms, penalty


def _print_row(row: dict[str, Any]) -> None:
    console = _console()
    has_ac = row.get("T_AC") is not None
    if row["iteration"] == 1:
        header = "iteration     J        eta_r        eta_t    eta_r+eta_t  M_nd%     |grad|"
        if has_ac:
            header += "       T_AC          g"
        header += "      FD_J"
        if has_ac:
            header += "     FD_AC"
        if console is None:
            print(header)
        else:
            console.print(header, style="bold")
    msg = (
        f"{row['iteration']:9d}  {row['objective']:9.3e}  {row['eta_r']:9.3e}  {row['eta_t']:9.3e}  "
        f"{row['eta_r_plus_eta_t']:9.3e}  {row['M_nd_percent']:7.3f}  {row['gradient_norm']:9.3e}"
    )
    if row.get("T_AC") is not None:
        msg += f"  {row['T_AC']:9.3e}  {row['T_AC_constraint']:9.3e}"
    if row.get("fd_objective_ratio") is not None:
        msg += f"  {row['fd_objective_ratio']:8.4f}"
    else:
        msg += "          "
    if has_ac:
        if row.get("fd_autocorrelation_ratio") is not None:
            msg += f"  {row['fd_autocorrelation_ratio']:8.4f}"
        else:
            msg += "          "
    if console is None:
        print(msg)
    else:
        console.print(msg, soft_wrap=False)


def _run_fd_checks(
    config: RunConfig, density: np.ndarray, reference: FDTDResult
) -> tuple[GradientCheck | None, GradientCheck | None]:
    if not config.optimizer.do_fd_check:
        return None, None
    fd_objective = check_objective_gradient(config, density, reference)
    fd_ac = None
    if config.autocorrelation.enabled:
        fd_ac = check_autocorrelation_gradient(config, density, reference)
    return fd_objective, fd_ac


def _attach_fd_checks(row: dict[str, Any], fd_objective: GradientCheck | None, fd_ac: GradientCheck | None) -> None:
    row["fd_objective_index"] = None if fd_objective is None else fd_objective.index
    row["fd_objective_finite_difference"] = None if fd_objective is None else fd_objective.finite_difference
    row["fd_objective_adjoint"] = None if fd_objective is None else fd_objective.adjoint
    row["fd_objective_ratio"] = None if fd_objective is None else fd_objective.ratio
    row["fd_objective_density_space"] = None if fd_objective is None else fd_objective.density_space
    row["fd_autocorrelation_index"] = None if fd_ac is None else fd_ac.index
    row["fd_autocorrelation_finite_difference"] = None if fd_ac is None else fd_ac.finite_difference
    row["fd_autocorrelation_adjoint"] = None if fd_ac is None else fd_ac.adjoint
    row["fd_autocorrelation_ratio"] = None if fd_ac is None else fd_ac.ratio
    row["fd_autocorrelation_density_space"] = None if fd_ac is None else fd_ac.density_space


def _fd_summary(fd_objective: GradientCheck | None, fd_ac: GradientCheck | None) -> dict[str, Any]:
    return {
        "objective": None
        if fd_objective is None
        else {
            "index": fd_objective.index,
            "finite_difference": fd_objective.finite_difference,
            "adjoint": fd_objective.adjoint,
            "ratio": fd_objective.ratio,
            "density_space": fd_objective.density_space,
        },
        "autocorrelation": None
        if fd_ac is None
        else {
            "index": fd_ac.index,
            "finite_difference": fd_ac.finite_difference,
            "adjoint": fd_ac.adjoint,
            "ratio": fd_ac.ratio,
            "density_space": fd_ac.density_space,
        },
    }


def mmapy_effective_move_limit(config: RunConfig) -> float:
    """Return the configured mmapy MMA move limit."""
    return float(config.optimizer.move_limit)


def _effective_row_move_limit(config: RunConfig) -> float | None:
    return mmapy_effective_move_limit(config)


def _run_filtered_fd_checks(
    config: RunConfig,
    raw_density: np.ndarray,
    filter_matrix: np.ndarray,
    reference: FDTDResult,
    *,
    identity_filter: bool,
) -> tuple[GradientCheck | None, GradientCheck | None]:
    if not config.optimizer.do_fd_check:
        return None, None
    if identity_filter:
        return _run_fd_checks(config, physical_density_from_raw(raw_density, filter_matrix), reference)
    fd_objective = check_filtered_objective_gradient(config, raw_density, filter_matrix, reference)
    fd_ac = None
    if config.autocorrelation.enabled:
        fd_ac = check_filtered_autocorrelation_gradient(config, raw_density, filter_matrix, reference)
    return fd_objective, fd_ac


@dataclass(frozen=True)
class _MMAStage:
    label: str
    maxeval: int
    filter_radius_cells: float
    stage_index: int


class _MMAStageEvaluator:
    """Cached evaluator for one mmapy MMA stage."""

    def __init__(
        self,
        config: RunConfig,
        reference: FDTDResult,
        filter_matrix: np.ndarray,
        stage: _MMAStage,
        *,
        verbose: bool,
        iteration_offset: int,
        previous_physical_density: np.ndarray | None,
    ) -> None:
        self.config = config
        self.reference = reference
        self.filter_matrix = filter_matrix
        self.stage = stage
        self.verbose = verbose
        self.iteration_offset = int(iteration_offset)
        self.previous_physical_density = (
            None
            if previous_physical_density is None
            else np.asarray(previous_physical_density, dtype=np.float64).copy()
        )
        self.rows: list[dict[str, Any]] = []
        self.last_physical_density: np.ndarray | None = previous_physical_density
        self._cache_raw: np.ndarray | None = None
        self._cache_has_gradient = False
        self._cache: dict[str, Any] | None = None
        self._identity_filter = np.allclose(filter_matrix, np.eye(filter_matrix.shape[0]))

    def evaluate(self, raw_density: np.ndarray, *, compute_gradient: bool) -> dict[str, Any]:
        raw = np.clip(np.asarray(raw_density, dtype=np.float64).ravel(), 0.0, 1.0)
        if (
            self._cache_raw is not None
            and np.array_equal(raw, self._cache_raw)
            and self._cache is not None
            and (self._cache_has_gradient or not compute_gradient)
        ):
            return self._cache

        physical = physical_density_from_raw(raw, self.filter_matrix)
        forward, terms, grad_physical, ac_terms, penalty = evaluate_density(
            self.config,
            physical,
            self.reference,
            compute_gradient=compute_gradient,
        )
        if compute_gradient:
            objective_grad_raw = filtered_gradient_to_raw(grad_physical, self.filter_matrix)
            constraint_grad_raw = None
            if self.config.autocorrelation.constraint and ac_terms is not None:
                if ac_terms.d_metric_d_refl is None:
                    raise RuntimeError("Autocorrelation gradient was not computed.")
                ac_grad_physical = autocorrelation_gradient(self.config, forward, ac_terms.d_metric_d_refl)
                constraint_grad_raw = filtered_gradient_to_raw(ac_grad_physical, self.filter_matrix)
        else:
            objective_grad_raw = np.zeros_like(raw)
            constraint_grad_raw = None

        # Both adjoints have consumed the trajectory. Neither the cache nor the
        # loop's previous `data` should retain it during the next forward solve
        # or the diagnostic finite-difference checks in record().
        forward = replace(forward, slab_history=None)
        cache = {
            "raw_density": raw,
            "physical_density": physical,
            "forward": forward,
            "terms": terms,
            "objective_grad_raw": objective_grad_raw,
            "ac_terms": ac_terms,
            "constraint_grad_raw": constraint_grad_raw,
            "penalty": penalty,
        }
        self._cache_raw = raw.copy()
        self._cache_has_gradient = compute_gradient
        self._cache = cache
        return cache

    def record(self, raw_density: np.ndarray, data: dict[str, Any] | None = None) -> dict[str, Any]:
        data = self.evaluate(raw_density, compute_gradient=True) if data is None else data
        physical = np.asarray(data["physical_density"], dtype=np.float64)
        iteration = self.iteration_offset + len(self.rows) + 1
        fd_objective = None
        fd_ac = None
        local_iteration = len(self.rows) + 1
        if self.config.optimizer.do_fd_check and (local_iteration == 1 or self.config.optimizer.fd_check_every_eval):
            fd_objective, fd_ac = _run_filtered_fd_checks(
                self.config,
                data["raw_density"],
                self.filter_matrix,
                self.reference,
                identity_filter=self._identity_filter,
            )
        row = _record_row(
            iteration,
            data["terms"],
            physical,
            data["objective_grad_raw"],
            data["ac_terms"],
            data["penalty"],
            fd_objective,
            fd_ac,
        )
        row["stage"] = self.stage.label
        row["stage_label"] = self.stage.label
        row["stage_index"] = self.stage.stage_index
        row["filter_radius_cells"] = float(self.stage.filter_radius_cells)
        row["move_limit"] = _effective_row_move_limit(self.config)
        row["density_change"] = max_density_change(self.previous_physical_density, physical)
        self.previous_physical_density = physical.copy()
        self.last_physical_density = physical.copy()
        self.rows.append(row)
        progress(row, data["raw_density"], physical)
        if self.verbose:
            _print_row(row)
        return row


def _run_mmapy_stage(
    config: RunConfig,
    reference: FDTDResult,
    raw_start: np.ndarray,
    stage: _MMAStage,
    *,
    verbose: bool,
    iteration_offset: int,
    previous_physical_density: np.ndarray | None,
    evaluator_factory=None,
) -> tuple[np.ndarray, list[dict[str, Any]], np.ndarray]:
    try:
        from mmapy import mmasub
    except ImportError as exc:
        raise RuntimeError("The required GPLv3 dependency 'mmapy' is not installed.") from exc

    raw = np.clip(np.asarray(raw_start, dtype=np.float64).ravel(), 0.0, 1.0)
    filter_matrix = build_density_filter_matrix(len(raw), stage.filter_radius_cells)
    evaluator = (evaluator_factory or _MMAStageEvaluator)(
        config,
        reference,
        filter_matrix,
        stage,
        verbose=verbose,
        iteration_offset=iteration_offset,
        previous_physical_density=previous_physical_density,
    )
    n = len(raw)
    has_constraint = bool(config.autocorrelation.constraint)
    m = 1
    xmin = np.zeros((n, 1), dtype=np.float64)
    xmax = np.ones((n, 1), dtype=np.float64)
    xval = raw.reshape(n, 1)
    xold1 = xval.copy()
    xold2 = xval.copy()
    low = xmin.copy()
    upp = xmax.copy()
    a0 = 1.0
    a = np.zeros((m, 1), dtype=np.float64)
    c = np.full((m, 1), 1000.0, dtype=np.float64)
    d = np.ones((m, 1), dtype=np.float64)
    move = mmapy_effective_move_limit(config)
    physical = previous_physical_density

    for local_iter in range(1, int(stage.maxeval) + 1):
        check_deadline()
        data = evaluator.evaluate(xval.ravel(), compute_gradient=True)
        evaluator.record(xval.ravel(), data)
        terms: ObjectiveTerms = data["terms"]
        f0val = -float(terms.objective)
        df0dx = -np.asarray(data["objective_grad_raw"], dtype=np.float64).reshape(n, 1)
        if has_constraint:
            ac_terms: AutocorrelationTerms | None = data["ac_terms"]
            if ac_terms is None or data["constraint_grad_raw"] is None:
                raise RuntimeError("Constrained mmapy MMA requires the autocorrelation gradient.")
            fval = np.array([[float(ac_terms.constraint_value)]], dtype=np.float64)
            dfdx = np.asarray(data["constraint_grad_raw"], dtype=np.float64).reshape(m, n)
        else:
            fval = np.array([[-1.0]], dtype=np.float64)
            dfdx = np.zeros((m, n), dtype=np.float64)
        with measure("optimizer"):
            xmma, *_rest, low, upp = mmasub(
                m,
                n,
                local_iter,
                xval,
                xmin,
                xmax,
                xold1,
                xold2,
                f0val,
                df0dx,
                fval,
                dfdx,
                low,
                upp,
                a0,
                a,
                c,
                d,
                move=move,
            )
        if evaluator_factory is not None:
            evaluator.record_optimizer_state(xval, xmma, low, upp)
        xold2 = xold1.copy()
        xold1 = xval.copy()
        xval = np.clip(np.asarray(xmma, dtype=np.float64).reshape(n, 1), 0.0, 1.0)
        physical = evaluator.last_physical_density

    raw_final = xval.ravel()
    if physical is None:
        physical = physical_density_from_raw(raw_final, filter_matrix)
    return raw_final, evaluator.rows, physical


def optimize_density(
    config: RunConfig,
    initial_density: np.ndarray,
    reference: FDTDResult,
    verbose: bool = True,
    *,
    evaluator_factory=None,
) -> OptimizationResult:
    """Run mmapy MMA with an optional filtered stage and unfiltered polish."""
    density0 = validate_density(config, initial_density)
    rows: list[dict[str, Any]] = []
    filter_radius = float(config.optimizer.density_filter_radius_cells)
    polish_maxeval = int(config.optimizer.polish_maxeval)
    stage1 = _MMAStage(
        "filtered" if filter_radius > 0.0 else "mma",
        int(config.optimizer.maxeval),
        filter_radius,
        0,
    )
    raw_final, stage_rows, stage_physical = _run_mmapy_stage(
        config,
        reference,
        density0,
        stage1,
        verbose=verbose,
        iteration_offset=0,
        previous_physical_density=None,
        evaluator_factory=evaluator_factory,
    )
    rows.extend(stage_rows)
    stages = [
        {
            "label": stage1.label,
            "maxeval": stage1.maxeval,
            "filter_radius_cells": stage1.filter_radius_cells,
            "evaluations_recorded": len(stage_rows),
            "move_limit": mmapy_effective_move_limit(config),
        }
    ]
    filter_turnoff_iteration: int | None = None
    final_filter_matrix = build_density_filter_matrix(len(raw_final), stage1.filter_radius_cells)

    if polish_maxeval > 0:
        polish_start = (
            physical_density_from_raw(raw_final, final_filter_matrix)
            if config.optimizer.polish_start_from_filtered_physical
            else raw_final
        )
        if filter_radius > 0.0:
            filter_turnoff_iteration = len(rows) + 1
        polish_stage = _MMAStage(
            "polish",
            polish_maxeval,
            0.0,
            1,
        )
        raw_final, polish_rows, stage_physical = _run_mmapy_stage(
            config,
            reference,
            polish_start,
            polish_stage,
            verbose=verbose,
            iteration_offset=len(rows),
            previous_physical_density=stage_physical,
            evaluator_factory=evaluator_factory,
        )
        rows.extend(polish_rows)
        stages.append(
            {
                "label": polish_stage.label,
                "maxeval": polish_stage.maxeval,
                "filter_radius_cells": polish_stage.filter_radius_cells,
                "evaluations_recorded": len(polish_rows),
                "start_from_filtered_physical": bool(config.optimizer.polish_start_from_filtered_physical),
                "move_limit": mmapy_effective_move_limit(config),
            }
        )
        final_filter_matrix = build_density_filter_matrix(len(raw_final), 0.0)

    pre_threshold_density = physical_density_from_raw(raw_final, final_filter_matrix)
    thresholded_density: np.ndarray | None = None
    thresholded_forward: FDTDResult | None = None
    thresholded_terms: ObjectiveTerms | None = None
    thresholded_ac_terms: AutocorrelationTerms | None = None
    thresholded_fd_objective: GradientCheck | None = None
    thresholded_fd_ac: GradientCheck | None = None
    if config.outputs.evaluate_thresholded:
        thresholded_density = hard_threshold_density(pre_threshold_density)
        if config.optimizer.do_fd_check and config.optimizer.fd_check_final and rows:
            thresholded_fd_objective, thresholded_fd_ac = _run_fd_checks(config, thresholded_density, reference)
            _attach_fd_checks(rows[-1], thresholded_fd_objective, thresholded_fd_ac)
        thresholded_forward, thresholded_terms, _, thresholded_ac_terms, _ = evaluate_density(
            config, thresholded_density, reference, compute_gradient=False
        )
    convergence = {
        "optimizer": "mma",
        "stop_reason": "maxeval",
        "final_iteration_count": len(rows),
        "maxeval": int(config.optimizer.maxeval) + polish_maxeval,
        "stage1_maxeval": int(config.optimizer.maxeval),
        "density_filter_radius_cells": filter_radius,
        "polish_enabled": polish_maxeval > 0,
        "polish_maxeval": polish_maxeval,
        "polish_start_from_filtered_physical": bool(config.optimizer.polish_start_from_filtered_physical),
        "two_stage_filter_polish": bool(filter_radius > 0.0 and polish_maxeval > 0),
        "filter_turnoff_iteration": filter_turnoff_iteration,
        "stages": stages,
        "last_history_objective": rows[-1]["objective"] if rows else None,
        "move_limit": mmapy_effective_move_limit(config),
        "density_filter_formula": "rho_physical = H @ rho_raw, H_ij = max(0, r - |i-j|) / sum_j max(0, r - |i-j|)",
        "density_filter_gradient_rule": "dJ/drho_raw = H.T @ dJ/drho_physical",
    }
    if thresholded_terms is not None:
        convergence.update(
            {
                "thresholded_objective": thresholded_terms.objective,
                "thresholded_fd_check": _fd_summary(thresholded_fd_objective, thresholded_fd_ac),
                "threshold": 0.5,
                "threshold_rule": "rho >= 0.5",
            }
        )
    return OptimizationResult(
        thresholded_density=thresholded_density,
        pre_threshold_density=pre_threshold_density,
        metrics=rows,
        thresholded_forward=thresholded_forward,
        thresholded_terms=thresholded_terms,
        thresholded_autocorrelation=thresholded_ac_terms,
        convergence=convergence,
    )
