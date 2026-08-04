"""Finite-difference gradient checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from grating.adjoint import autocorrelation_gradient, objective_gradient
from grating.config import RunConfig
from grating.constraints import compute_autocorrelation_terms, linear_penalty_weight
from grating.fdtd import FDTDResult, run_fdtd
from grating.filtering import filtered_gradient_to_raw, physical_density_from_raw
from grating.objectives import objective_terms


@dataclass(frozen=True)
class GradientCheck:
    """One finite-difference versus adjoint comparison."""

    index: int
    finite_difference: float
    adjoint: float
    ratio: float | None
    density_space: str = "physical"


@dataclass(frozen=True)
class DirectionalGradientCheck:
    """Random-direction finite-difference versus adjoint-dot-direction check."""

    finite_difference: float
    adjoint_dot_direction: float
    ratio: float | None
    density_space: str
    h: float
    direction_norm: float


def _unit_direction(size: int, direction: np.ndarray | None = None, seed: int = 0) -> np.ndarray:
    """Return a deterministic unit-norm direction."""
    if direction is None:
        rng = np.random.default_rng(seed)
        vec = rng.normal(size=size)
    else:
        vec = np.asarray(direction, dtype=np.float64).ravel()
        if len(vec) != size:
            raise ValueError(f"direction must have length {size}, got {len(vec)}.")
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError("direction must have a positive finite norm.")
    return vec / norm


def _central_step_inside_unit_box(density: np.ndarray, direction: np.ndarray, requested_h: float) -> float:
    """Return a central-difference step that keeps rho +/- h v inside [0, 1]."""
    rho = np.asarray(density, dtype=np.float64).ravel()
    vec = np.asarray(direction, dtype=np.float64).ravel()
    nonzero = np.abs(vec) > 0.0
    if not np.any(nonzero):
        raise ValueError("direction must contain at least one nonzero entry.")
    margin = np.minimum(rho[nonzero], 1.0 - rho[nonzero]) / np.abs(vec[nonzero])
    max_h = float(np.min(margin))
    if not np.isfinite(max_h) or max_h <= 0.0:
        raise ValueError("central directional finite difference requires an interior density along the direction.")
    return float(min(float(requested_h), 0.45 * max_h))


def objective_value(config: RunConfig, density: np.ndarray, reference: FDTDResult) -> float:
    """Evaluate the configured objective for one density."""
    forward = run_fdtd(config, density=density, reference_refl_monitor=reference.refl_monitor)
    ac_terms = None
    penalty = None
    if config.objective.mode == "eta_r_t_ac_penalty":
        ac_terms = compute_autocorrelation_terms(config, forward, reference, compute_gradient=False)
        penalty = config.autocorrelation.penalty_alpha * ac_terms.metric
    terms = objective_terms(
        config,
        forward,
        reference,
        t_ac_penalty=penalty,
        t_ac=None if ac_terms is None else ac_terms.metric,
        t_ac_constraint=None if ac_terms is None else ac_terms.constraint_value,
    )
    return terms.objective


def finite_difference_component(
    config: RunConfig, density: np.ndarray, reference: FDTDResult, index: int, h: float
) -> float:
    """Return a bounded one-component finite-difference derivative."""
    rho = np.asarray(density, dtype=np.float64).copy()
    value = float(rho[index])
    if value > h and value < 1.0 - h:
        rho_p = rho.copy()
        rho_m = rho.copy()
        rho_p[index] = value + h
        rho_m[index] = value - h
        return (objective_value(config, rho_p, reference) - objective_value(config, rho_m, reference)) / (2.0 * h)
    if value <= h:
        rho_p = rho.copy()
        rho_p[index] = min(value + h, 1.0)
        return (objective_value(config, rho_p, reference) - objective_value(config, rho, reference)) / h
    rho_m = rho.copy()
    rho_m[index] = max(value - h, 0.0)
    return (objective_value(config, rho, reference) - objective_value(config, rho_m, reference)) / h


def filtered_objective_value(
    config: RunConfig, raw_density: np.ndarray, filter_matrix: np.ndarray, reference: FDTDResult
) -> float:
    """Evaluate the objective for raw variables mapped through a density filter."""
    physical = physical_density_from_raw(raw_density, filter_matrix)
    return objective_value(config, physical, reference)


def finite_difference_filtered_component(
    config: RunConfig,
    raw_density: np.ndarray,
    filter_matrix: np.ndarray,
    reference: FDTDResult,
    index: int,
    h: float,
) -> float:
    """Return dJ/d(raw rho_i) using finite differences of J(H rho)."""
    rho = np.asarray(raw_density, dtype=np.float64).copy()
    value = float(rho[index])
    if value > h and value < 1.0 - h:
        rho_p = rho.copy()
        rho_m = rho.copy()
        rho_p[index] = value + h
        rho_m[index] = value - h
        return (
            filtered_objective_value(config, rho_p, filter_matrix, reference)
            - filtered_objective_value(config, rho_m, filter_matrix, reference)
        ) / (2.0 * h)
    if value <= h:
        rho_p = rho.copy()
        rho_p[index] = min(value + h, 1.0)
        return (
            filtered_objective_value(config, rho_p, filter_matrix, reference)
            - filtered_objective_value(config, rho, filter_matrix, reference)
        ) / h
    rho_m = rho.copy()
    rho_m[index] = max(value - h, 0.0)
    return (
        filtered_objective_value(config, rho, filter_matrix, reference)
        - filtered_objective_value(config, rho_m, filter_matrix, reference)
    ) / h


def check_objective_gradient(
    config: RunConfig, density: np.ndarray, reference: FDTDResult, index: int | None = None
) -> GradientCheck:
    """Compare objective finite difference and adjoint gradient at one density index."""
    idx = len(density) // 2 if index is None else int(index)
    forward = run_fdtd(config, density=density, reference_refl_monitor=reference.refl_monitor, store_slab_history=True)
    ac_terms = None
    derivative = 0.0
    if config.objective.mode == "eta_r_t_ac_penalty":
        ac_terms = compute_autocorrelation_terms(config, forward, reference, compute_gradient=True)
        derivative = linear_penalty_weight(config)
    grad = objective_gradient(
        config,
        forward,
        reference,
        ac_derivative_metric=derivative,
        d_ac_d_refl=None if ac_terms is None else ac_terms.d_metric_d_refl,
    )
    fd = finite_difference_component(config, density, reference, idx, config.optimizer.fd_h)
    adj = float(grad[idx])
    ratio = None if abs(fd) <= 0.0 else adj / fd
    return GradientCheck(
        index=idx,
        finite_difference=float(fd),
        adjoint=adj,
        ratio=None if ratio is None else float(ratio),
        density_space="physical",
    )


def check_objective_gradient_directional(
    config: RunConfig,
    density: np.ndarray,
    reference: FDTDResult,
    *,
    direction: np.ndarray | None = None,
    seed: int = 0,
) -> DirectionalGradientCheck:
    """Compare objective finite difference and adjoint gradient in a random direction."""
    rho = np.asarray(density, dtype=np.float64).ravel()
    vec = _unit_direction(len(rho), direction=direction, seed=seed)
    h = _central_step_inside_unit_box(rho, vec, config.optimizer.fd_h)
    forward = run_fdtd(config, density=rho, reference_refl_monitor=reference.refl_monitor, store_slab_history=True)
    ac_terms = None
    derivative = 0.0
    if config.objective.mode == "eta_r_t_ac_penalty":
        ac_terms = compute_autocorrelation_terms(config, forward, reference, compute_gradient=True)
        derivative = linear_penalty_weight(config)
    grad = objective_gradient(
        config,
        forward,
        reference,
        ac_derivative_metric=derivative,
        d_ac_d_refl=None if ac_terms is None else ac_terms.d_metric_d_refl,
    )
    fd = (objective_value(config, rho + h * vec, reference) - objective_value(config, rho - h * vec, reference)) / (
        2.0 * h
    )
    adj = float(np.dot(grad, vec))
    ratio = None if abs(fd) <= 0.0 else adj / fd
    return DirectionalGradientCheck(
        finite_difference=float(fd),
        adjoint_dot_direction=adj,
        ratio=None if ratio is None else float(ratio),
        density_space="physical",
        h=h,
        direction_norm=float(np.linalg.norm(vec)),
    )


def check_filtered_objective_gradient(
    config: RunConfig,
    raw_density: np.ndarray,
    filter_matrix: np.ndarray,
    reference: FDTDResult,
    index: int | None = None,
) -> GradientCheck:
    """Compare finite difference and adjoint gradient with respect to raw filtered variables."""
    raw = np.asarray(raw_density, dtype=np.float64).ravel()
    idx = len(raw) // 2 if index is None else int(index)
    physical = physical_density_from_raw(raw, filter_matrix)
    forward = run_fdtd(config, density=physical, reference_refl_monitor=reference.refl_monitor, store_slab_history=True)
    ac_terms = None
    derivative = 0.0
    if config.objective.mode == "eta_r_t_ac_penalty":
        ac_terms = compute_autocorrelation_terms(config, forward, reference, compute_gradient=True)
        derivative = linear_penalty_weight(config)
    grad_physical = objective_gradient(
        config,
        forward,
        reference,
        ac_derivative_metric=derivative,
        d_ac_d_refl=None if ac_terms is None else ac_terms.d_metric_d_refl,
    )
    grad_raw = filtered_gradient_to_raw(grad_physical, filter_matrix)
    fd = finite_difference_filtered_component(config, raw, filter_matrix, reference, idx, config.optimizer.fd_h)
    adj = float(grad_raw[idx])
    ratio = None if abs(fd) <= 0.0 else adj / fd
    return GradientCheck(
        index=idx,
        finite_difference=float(fd),
        adjoint=adj,
        ratio=None if ratio is None else float(ratio),
        density_space="raw_filtered",
    )


def check_filtered_objective_gradient_directional(
    config: RunConfig,
    raw_density: np.ndarray,
    filter_matrix: np.ndarray,
    reference: FDTDResult,
    *,
    direction: np.ndarray | None = None,
    seed: int = 0,
) -> DirectionalGradientCheck:
    """Compare objective FD and adjoint dot product with respect to raw filtered variables."""
    raw = np.asarray(raw_density, dtype=np.float64).ravel()
    vec = _unit_direction(len(raw), direction=direction, seed=seed)
    h = _central_step_inside_unit_box(raw, vec, config.optimizer.fd_h)
    physical = physical_density_from_raw(raw, filter_matrix)
    forward = run_fdtd(config, density=physical, reference_refl_monitor=reference.refl_monitor, store_slab_history=True)
    ac_terms = None
    derivative = 0.0
    if config.objective.mode == "eta_r_t_ac_penalty":
        ac_terms = compute_autocorrelation_terms(config, forward, reference, compute_gradient=True)
        derivative = linear_penalty_weight(config)
    grad_physical = objective_gradient(
        config,
        forward,
        reference,
        ac_derivative_metric=derivative,
        d_ac_d_refl=None if ac_terms is None else ac_terms.d_metric_d_refl,
    )
    grad_raw = filtered_gradient_to_raw(grad_physical, filter_matrix)
    fd = (
        filtered_objective_value(config, raw + h * vec, filter_matrix, reference)
        - filtered_objective_value(config, raw - h * vec, filter_matrix, reference)
    ) / (2.0 * h)
    adj = float(np.dot(grad_raw, vec))
    ratio = None if abs(fd) <= 0.0 else adj / fd
    return DirectionalGradientCheck(
        finite_difference=float(fd),
        adjoint_dot_direction=adj,
        ratio=None if ratio is None else float(ratio),
        density_space="raw_filtered",
        h=h,
        direction_norm=float(np.linalg.norm(vec)),
    )


def autocorrelation_value(config: RunConfig, density: np.ndarray, reference: FDTDResult) -> float:
    """Evaluate the autocorrelation metric for one density."""
    forward = run_fdtd(config, density=density, reference_refl_monitor=reference.refl_monitor)
    return compute_autocorrelation_terms(config, forward, reference, compute_gradient=False).metric


def finite_difference_autocorrelation(
    config: RunConfig, density: np.ndarray, reference: FDTDResult, index: int, h: float
) -> float:
    """Return a bounded finite-difference derivative of the autocorrelation metric."""
    rho = np.asarray(density, dtype=np.float64).copy()
    value = float(rho[index])
    if value > h and value < 1.0 - h:
        rho_p = rho.copy()
        rho_m = rho.copy()
        rho_p[index] = value + h
        rho_m[index] = value - h
        return (autocorrelation_value(config, rho_p, reference) - autocorrelation_value(config, rho_m, reference)) / (
            2.0 * h
        )
    if value <= h:
        rho_p = rho.copy()
        rho_p[index] = min(value + h, 1.0)
        return (autocorrelation_value(config, rho_p, reference) - autocorrelation_value(config, rho, reference)) / h
    rho_m = rho.copy()
    rho_m[index] = max(value - h, 0.0)
    return (autocorrelation_value(config, rho, reference) - autocorrelation_value(config, rho_m, reference)) / h


def filtered_autocorrelation_value(
    config: RunConfig, raw_density: np.ndarray, filter_matrix: np.ndarray, reference: FDTDResult
) -> float:
    """Evaluate the autocorrelation metric for raw variables mapped through a filter."""
    physical = physical_density_from_raw(raw_density, filter_matrix)
    return autocorrelation_value(config, physical, reference)


def finite_difference_filtered_autocorrelation(
    config: RunConfig,
    raw_density: np.ndarray,
    filter_matrix: np.ndarray,
    reference: FDTDResult,
    index: int,
    h: float,
) -> float:
    """Return dA/d(raw rho_i) using finite differences of A(H rho)."""
    rho = np.asarray(raw_density, dtype=np.float64).copy()
    value = float(rho[index])
    if value > h and value < 1.0 - h:
        rho_p = rho.copy()
        rho_m = rho.copy()
        rho_p[index] = value + h
        rho_m[index] = value - h
        return (
            filtered_autocorrelation_value(config, rho_p, filter_matrix, reference)
            - filtered_autocorrelation_value(config, rho_m, filter_matrix, reference)
        ) / (2.0 * h)
    if value <= h:
        rho_p = rho.copy()
        rho_p[index] = min(value + h, 1.0)
        return (
            filtered_autocorrelation_value(config, rho_p, filter_matrix, reference)
            - filtered_autocorrelation_value(config, rho, filter_matrix, reference)
        ) / h
    rho_m = rho.copy()
    rho_m[index] = max(value - h, 0.0)
    return (
        filtered_autocorrelation_value(config, rho, filter_matrix, reference)
        - filtered_autocorrelation_value(config, rho_m, filter_matrix, reference)
    ) / h


def check_autocorrelation_gradient(
    config: RunConfig, density: np.ndarray, reference: FDTDResult, index: int | None = None
) -> GradientCheck:
    """Compare autocorrelation finite difference and adjoint gradient at one density index."""
    idx = len(density) // 2 if index is None else int(index)
    forward = run_fdtd(config, density=density, reference_refl_monitor=reference.refl_monitor, store_slab_history=True)
    terms = compute_autocorrelation_terms(config, forward, reference, compute_gradient=True)
    if terms.d_metric_d_refl is None:
        raise ValueError("Autocorrelation terms were computed without gradients.")
    grad = autocorrelation_gradient(config, forward, terms.d_metric_d_refl)
    fd = finite_difference_autocorrelation(config, density, reference, idx, config.optimizer.fd_h)
    adj = float(grad[idx])
    ratio = None if abs(fd) <= 0.0 else adj / fd
    return GradientCheck(
        index=idx,
        finite_difference=float(fd),
        adjoint=adj,
        ratio=None if ratio is None else float(ratio),
        density_space="physical",
    )


def check_autocorrelation_gradient_directional(
    config: RunConfig,
    density: np.ndarray,
    reference: FDTDResult,
    *,
    direction: np.ndarray | None = None,
    seed: int = 0,
) -> DirectionalGradientCheck:
    """Compare normalized autocorrelation constraint gradient in a random direction."""
    rho = np.asarray(density, dtype=np.float64).ravel()
    vec = _unit_direction(len(rho), direction=direction, seed=seed)
    h = _central_step_inside_unit_box(rho, vec, config.optimizer.fd_h)
    forward = run_fdtd(config, density=rho, reference_refl_monitor=reference.refl_monitor, store_slab_history=True)
    terms = compute_autocorrelation_terms(config, forward, reference, compute_gradient=True)
    if terms.d_metric_d_refl is None:
        raise ValueError("Autocorrelation terms were computed without gradients.")
    grad = autocorrelation_gradient(config, forward, terms.d_metric_d_refl)
    fd = (
        autocorrelation_value(config, rho + h * vec, reference)
        - autocorrelation_value(config, rho - h * vec, reference)
    ) / (2.0 * h)
    adj = float(np.dot(grad, vec))
    ratio = None if abs(fd) <= 0.0 else adj / fd
    return DirectionalGradientCheck(
        finite_difference=float(fd),
        adjoint_dot_direction=adj,
        ratio=None if ratio is None else float(ratio),
        density_space="physical",
        h=h,
        direction_norm=float(np.linalg.norm(vec)),
    )


def check_filtered_autocorrelation_gradient(
    config: RunConfig,
    raw_density: np.ndarray,
    filter_matrix: np.ndarray,
    reference: FDTDResult,
    index: int | None = None,
) -> GradientCheck:
    """Compare autocorrelation finite difference and adjoint gradient with respect to raw filtered variables."""
    raw = np.asarray(raw_density, dtype=np.float64).ravel()
    idx = len(raw) // 2 if index is None else int(index)
    physical = physical_density_from_raw(raw, filter_matrix)
    forward = run_fdtd(config, density=physical, reference_refl_monitor=reference.refl_monitor, store_slab_history=True)
    terms = compute_autocorrelation_terms(config, forward, reference, compute_gradient=True)
    if terms.d_metric_d_refl is None:
        raise ValueError("Autocorrelation terms were computed without gradients.")
    grad_physical = autocorrelation_gradient(config, forward, terms.d_metric_d_refl)
    grad_raw = filtered_gradient_to_raw(grad_physical, filter_matrix)
    fd = finite_difference_filtered_autocorrelation(config, raw, filter_matrix, reference, idx, config.optimizer.fd_h)
    adj = float(grad_raw[idx])
    ratio = None if abs(fd) <= 0.0 else adj / fd
    return GradientCheck(
        index=idx,
        finite_difference=float(fd),
        adjoint=adj,
        ratio=None if ratio is None else float(ratio),
        density_space="raw_filtered",
    )


def check_filtered_autocorrelation_gradient_directional(
    config: RunConfig,
    raw_density: np.ndarray,
    filter_matrix: np.ndarray,
    reference: FDTDResult,
    *,
    direction: np.ndarray | None = None,
    seed: int = 0,
) -> DirectionalGradientCheck:
    """Compare normalized autocorrelation constraint gradient in a raw filtered direction."""
    raw = np.asarray(raw_density, dtype=np.float64).ravel()
    vec = _unit_direction(len(raw), direction=direction, seed=seed)
    h = _central_step_inside_unit_box(raw, vec, config.optimizer.fd_h)
    physical = physical_density_from_raw(raw, filter_matrix)
    forward = run_fdtd(config, density=physical, reference_refl_monitor=reference.refl_monitor, store_slab_history=True)
    terms = compute_autocorrelation_terms(config, forward, reference, compute_gradient=True)
    if terms.d_metric_d_refl is None:
        raise ValueError("Autocorrelation terms were computed without gradients.")
    grad_physical = autocorrelation_gradient(config, forward, terms.d_metric_d_refl)
    grad_raw = filtered_gradient_to_raw(grad_physical, filter_matrix)
    fd = (
        filtered_autocorrelation_value(config, raw + h * vec, filter_matrix, reference)
        - filtered_autocorrelation_value(config, raw - h * vec, filter_matrix, reference)
    ) / (2.0 * h)
    adj = float(np.dot(grad_raw, vec))
    ratio = None if abs(fd) <= 0.0 else adj / fd
    return DirectionalGradientCheck(
        finite_difference=float(fd),
        adjoint_dot_direction=adj,
        ratio=None if ratio is None else float(ratio),
        density_space="raw_filtered",
        h=h,
        direction_norm=float(np.linalg.norm(vec)),
    )
