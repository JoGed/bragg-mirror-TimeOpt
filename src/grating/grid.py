"""Grid helper functions."""

from __future__ import annotations

import numpy as np

from grating.config import GridConfig
from grating.constants import C0


def time_step(grid: GridConfig) -> float:
    """Return the Yee time step in seconds."""
    return float(grid.cfl * grid.dx / C0)


def spatial_axis_nm(grid: GridConfig) -> np.ndarray:
    """Return the electric-field grid axis in nanometers."""
    return np.arange(grid.n, dtype=np.float64) * grid.dx * 1e9


def monitor_time_axis(grid: GridConfig) -> np.ndarray:
    """Return the monitor sample times in seconds."""
    return np.arange(grid.t_steps, dtype=np.float64) * time_step(grid)


def saved_frame_count(grid: GridConfig) -> int:
    """Return the number of stored frames for the configured stride."""
    if grid.store_every == 0:
        return 0
    return (grid.t_steps - 1) // grid.store_every + 1
