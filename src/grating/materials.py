"""Material mapping for the 1D density design."""

from __future__ import annotations

import numpy as np

from grating.config import RunConfig
from grating.design import region_length


def validate_density(config: RunConfig, density: np.ndarray) -> np.ndarray:
    """Return a finite clipped density vector with the configured design length."""
    rho = np.asarray(density, dtype=np.float64).ravel()
    expected = region_length(config)
    if len(rho) != expected:
        raise ValueError(f"density must have length {expected}, got {len(rho)}.")
    if not np.all(np.isfinite(rho)):
        raise ValueError("density contains non-finite values.")
    return np.clip(rho, 0.0, 1.0)


def permittivity_from_density(config: RunConfig, density: np.ndarray | None, empty: bool = False) -> np.ndarray:
    """Return full-grid relative permittivity from the density vector."""
    eps = np.full(config.grid.n, config.materials.eps_background, dtype=np.float64)
    if empty:
        return eps
    if density is None:
        return eps
    rho = validate_density(config, density)
    i0 = config.geometry.slab_i0
    i1 = config.geometry.slab_i1
    delta = config.materials.eps_design - config.materials.eps_background
    eps[i0:i1] = config.materials.eps_background + rho * delta
    return eps


def non_discreteness(density: np.ndarray) -> float:
    """Return the percent mean non-discreteness measure."""
    rho = np.asarray(density, dtype=np.float64).ravel()
    if len(rho) == 0:
        return 0.0
    return float(100.0 * np.mean(4.0 * rho * (1.0 - rho)))
