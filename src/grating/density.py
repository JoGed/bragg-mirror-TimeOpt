"""Shared density validation helpers."""

from __future__ import annotations

import numpy as np

BINARY_DENSITY_ATOL = 1e-9


def assert_binary_density(
    density: np.ndarray,
    *,
    atol: float = BINARY_DENSITY_ATOL,
    label: str = "density",
) -> np.ndarray:
    """Return a float density array or raise if it is not physically binary."""
    arr = np.asarray(density, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} contains non-finite values.")
    distance = np.minimum(np.abs(arr), np.abs(arr - 1.0))
    if np.any(distance > float(atol)):
        max_distance = float(np.nanmax(distance))
        bad = int(np.count_nonzero(distance > float(atol)))
        raise ValueError(
            f"{label} must be binary 0/1 within atol={float(atol):.1e}; "
            f"found {bad} intermediate values (max distance {max_distance:.3e})."
        )
    return np.where(arr >= 0.5, 1.0, 0.0).astype(np.float64)
