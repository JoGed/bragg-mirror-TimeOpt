"""Density initialization and reference grating designs."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from grating.config import RunConfig
from grating.source import source_parameters


def region_length(config: RunConfig) -> int:
    """Return the number of design cells."""
    return config.geometry.slab_i1 - config.geometry.slab_i0


def make_periodic_grating(config: RunConfig) -> np.ndarray:
    """Return the quarter-wave periodic reference-grating density."""
    n_low = np.sqrt(config.materials.eps_background)
    n_high = np.sqrt(config.materials.eps_design)
    d_low = max(1, round((config.source.center_wavelength / (4.0 * n_low)) / config.grid.dx))
    d_high = max(1, round((config.source.center_wavelength / (4.0 * n_high)) / config.grid.dx))
    density = np.zeros(region_length(config), dtype=np.float64)
    period = d_low + d_high
    for start in range(0, len(density), period):
        density[start : start + d_high] = 1.0
    return density


def _chirped_effective_index(config: RunConfig) -> float:
    """Return the simple effective index used for analytical chirped references."""
    n_low = np.sqrt(config.materials.eps_background)
    n_high = np.sqrt(config.materials.eps_design)
    return float(0.5 * (n_low + n_high))


def _density_from_local_g(config: RunConfig, g_rad_per_cell: np.ndarray, fill_factor: float) -> np.ndarray:
    """Return binary grating density from the cumulative local phase."""
    phase = np.cumsum(np.asarray(g_rad_per_cell, dtype=np.float64))
    return (np.mod(phase, 2.0 * np.pi) < 2.0 * np.pi * float(fill_factor)).astype(np.float64)


def make_chirped_g_grating(config: RunConfig, fill_factor: float = 0.5) -> np.ndarray:
    """Return a non-mirrored chirped grating with linear local spatial frequency G(x)."""
    n_eff = _chirped_effective_index(config)
    params = source_parameters(config.source, dt=1.0)
    lambda_left = params.lam_half_lo / (2.0 * n_eff)
    lambda_right = params.lam_half_hi / (2.0 * n_eff)
    g_left_rad_per_cell = 2.0 * np.pi * config.grid.dx / lambda_left
    g_right_rad_per_cell = 2.0 * np.pi * config.grid.dx / lambda_right
    g_rad_per_cell = np.linspace(g_left_rad_per_cell, g_right_rad_per_cell, region_length(config))
    return _density_from_local_g(config, g_rad_per_cell, fill_factor)


def make_chirped_grating(config: RunConfig, fill_factor: float = 0.5) -> np.ndarray:
    """Return the configured explicit analytical chirped grating density."""
    if config.design.kind != "chirped_g":
        raise ValueError("make_chirped_grating requires design.kind='chirped_g'.")
    return make_chirped_g_grating(config, fill_factor=fill_factor)


def load_density_npz(config: RunConfig) -> np.ndarray:
    """Load an imported density from an NPZ file."""
    if config.design.imported_npz is None:
        raise ValueError("design.imported_npz is required for imported densities.")
    path = Path(config.design.imported_npz)
    with np.load(path, allow_pickle=False) as data:
        density = None
        if "density" in data:
            density = np.asarray(data["density"], dtype=np.float64).ravel()
    if density is None:
        raise KeyError(f"{path} must contain the canonical 'density' array.")
    if len(density) != region_length(config):
        raise ValueError(
            f"Imported density length {len(density)} does not match design length {region_length(config)}."
        )
    if not np.all(np.isfinite(density)):
        raise ValueError("Imported density contains non-finite values.")
    if np.min(density) < -1e-12 or np.max(density) > 1.0 + 1e-12:
        raise ValueError(f"Imported density {path} must contain values in [0, 1].")
    return np.clip(density, 0.0, 1.0)


def initialize_density(config: RunConfig) -> np.ndarray:
    """Return the configured density vector in [0, 1]."""
    kind = config.design.kind
    if kind == "uniform":
        return np.full(region_length(config), config.design.value, dtype=np.float64)
    if kind == "random":
        rng = np.random.default_rng(config.design.random_seed)
        return rng.uniform(config.design.random_low, config.design.random_high, size=region_length(config))
    if kind == "periodic":
        return make_periodic_grating(config)
    if kind == "chirped_g":
        return make_chirped_grating(config)
    if kind == "imported":
        return load_density_npz(config)
    raise ValueError(f"Unsupported design kind: {kind}")
