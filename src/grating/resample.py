"""Helpers for physically matched grid-resolution reruns."""

from __future__ import annotations

from dataclasses import replace
from math import ceil

import numpy as np

from grating.config import RunConfig


def resolution_scale(config: RunConfig, target_dx: float) -> float:
    """Return the index/time scaling factor from ``config.grid.dx`` to ``target_dx``."""
    if target_dx <= 0.0:
        raise ValueError("target_dx must be positive.")
    return float(config.grid.dx) / float(target_dx)


def _scaled_index(index: int, scale: float) -> int:
    return int(round(int(index) * float(scale)))


def scaled_config(config: RunConfig, target_dx: float, *, t_steps: int | None = None) -> RunConfig:
    """Return ``config`` on a new grid while preserving physical positions and time.

    Spatial indices are scaled by ``old_dx / target_dx``.  By default, time
    steps are scaled by the same factor because the FDTD time step is
    proportional to ``dx`` for fixed CFL, so the total simulated physical time
    is preserved.
    """
    scale = resolution_scale(config, target_dx)
    target_steps = int(t_steps) if t_steps is not None else max(2, int(ceil(config.grid.t_steps * scale)))
    if target_steps < 2:
        raise ValueError("t_steps must be at least 2.")
    cfg = replace(
        config,
        grid=replace(
            config.grid,
            n=max(4, _scaled_index(config.grid.n, scale)),
            dx=float(target_dx),
            t_steps=target_steps,
            store_every=0,
        ),
        geometry=replace(
            config.geometry,
            slab_i0=_scaled_index(config.geometry.slab_i0, scale),
            slab_i1=_scaled_index(config.geometry.slab_i1, scale),
            src_pos=_scaled_index(config.geometry.src_pos, scale),
            refl_mon_pos=_scaled_index(config.geometry.refl_mon_pos, scale),
            inc_mon_pos=_scaled_index(config.geometry.inc_mon_pos, scale),
            trans_mon_pos=_scaled_index(config.geometry.trans_mon_pos, scale),
        ),
        optimizer=replace(
            config.optimizer,
            density_filter_radius_cells=float(config.optimizer.density_filter_radius_cells) * scale,
        ),
    )
    cfg.validate()
    return cfg


def resample_density(density: np.ndarray, new_length: int, *, method: str = "nearest") -> np.ndarray:
    """Resample a 1D density vector to ``new_length`` cells."""
    rho = np.asarray(density, dtype=np.float64).ravel()
    if rho.size < 1:
        raise ValueError("density must contain at least one sample.")
    if new_length < 1:
        raise ValueError("new_length must be positive.")
    if not np.all(np.isfinite(rho)):
        raise ValueError("density contains non-finite values.")
    if np.nanmin(rho) < -1e-12 or np.nanmax(rho) > 1.0 + 1e-12:
        raise ValueError("density values must be in [0, 1].")
    rho = np.clip(rho, 0.0, 1.0)
    if new_length == rho.size:
        return rho.copy()

    old_x = (np.arange(rho.size, dtype=np.float64) + 0.5) / float(rho.size)
    new_x = (np.arange(new_length, dtype=np.float64) + 0.5) / float(new_length)
    if method == "linear":
        return np.clip(np.interp(new_x, old_x, rho, left=rho[0], right=rho[-1]), 0.0, 1.0)
    if method == "nearest":
        indices = np.searchsorted(old_x, new_x, side="left")
        indices = np.clip(indices, 0, rho.size - 1)
        prev = np.clip(indices - 1, 0, rho.size - 1)
        choose_prev = np.abs(new_x - old_x[prev]) <= np.abs(new_x - old_x[indices])
        return rho[np.where(choose_prev, prev, indices)].copy()
    raise ValueError("method must be 'nearest' or 'linear'.")
