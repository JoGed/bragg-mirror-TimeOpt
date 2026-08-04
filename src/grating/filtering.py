"""Density filtering helpers for topology optimization."""

from __future__ import annotations

import numpy as np


def build_density_filter_matrix(region_len: int, filter_radius_cells: float) -> np.ndarray:
    """Return a row-normalized triangular density filter matrix.

    The optimizer variable remains the raw density vector ``rho``.  The FDTD
    simulation sees the physical density ``rho_bar = H rho``.  For radius
    ``<= 0`` the filter is the identity map.
    """
    if region_len < 1:
        raise ValueError("region_len must be positive.")
    radius = float(filter_radius_cells)
    if radius <= 0.0:
        return np.eye(region_len, dtype=np.float64)
    idx = np.arange(region_len, dtype=np.float64)
    cell_dist = np.abs(idx[:, None] - idx[None, :])
    weights = np.maximum(0.0, radius - cell_dist)
    denom = np.sum(weights, axis=1, keepdims=True)
    return weights / np.maximum(denom, 1e-30)


def physical_density_from_raw(raw_density: np.ndarray, filter_matrix: np.ndarray) -> np.ndarray:
    """Map raw optimizer variables to the physical density used by FDTD."""
    raw = np.clip(np.asarray(raw_density, dtype=np.float64).ravel(), 0.0, 1.0)
    return np.clip(filter_matrix @ raw, 0.0, 1.0)


def filtered_gradient_to_raw(physical_gradient: np.ndarray, filter_matrix: np.ndarray) -> np.ndarray:
    """Apply the density-filter chain rule to a physical-density gradient."""
    grad = np.asarray(physical_gradient, dtype=np.float64).ravel()
    return filter_matrix.T @ grad


def max_density_change(previous: np.ndarray | None, current: np.ndarray) -> float:
    """Return max absolute physical-density change, or zero for the first sample."""
    cur = np.asarray(current, dtype=np.float64).ravel()
    if previous is None:
        return 0.0
    prev = np.asarray(previous, dtype=np.float64).ravel()
    if prev.shape != cur.shape:
        raise ValueError("Density change requires arrays with matching shape.")
    return float(np.max(np.abs(cur - prev)))
