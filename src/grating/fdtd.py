"""One-dimensional Yee FDTD solver."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from grating.boundary import mur_coefficient
from grating.config import RunConfig
from grating.constants import EPS0, ETA0, MU0
from grating.grid import saved_frame_count, spatial_axis_nm, time_step
from grating.materials import permittivity_from_density
from grating.source import build_source_waveform
from grating.telemetry import profiled


@dataclass(frozen=True)
class FDTDResult:
    """Fields, monitors, and metadata produced by an FDTD run."""

    x_nm: np.ndarray
    dt: float
    frames: np.ndarray
    t_saved_fs: np.ndarray
    refl_monitor: np.ndarray
    inc_monitor: np.ndarray
    trans_monitor: np.ndarray
    t_monitor: np.ndarray
    e_refl_monitor: np.ndarray | None
    eps_r: np.ndarray
    density: np.ndarray | None
    slab_history: np.ndarray | None


@profiled("forward")
def run_fdtd(
    config: RunConfig,
    density: np.ndarray | None = None,
    reference_refl_monitor: np.ndarray | None = None,
    store_slab_history: bool = False,
    empty: bool = False,
    *,
    source_samples: tuple[np.ndarray, np.ndarray] | None = None,
) -> FDTDResult:
    """Run the 1D FDTD simulation for a density or the empty reference."""
    n = config.grid.n
    dx = config.grid.dx
    dt = time_step(config.grid)
    nt = config.grid.t_steps
    src = config.geometry.src_pos
    i0 = config.geometry.slab_i0
    i1 = config.geometry.slab_i1
    refl_mon = config.geometry.refl_mon_pos
    inc_mon = config.geometry.inc_mon_pos
    trans_mon = config.geometry.trans_mon_pos

    eps_r = permittivity_from_density(config, density, empty=empty)
    ce = dt / (EPS0 * eps_r * dx)
    ch = dt / (MU0 * dx)
    mur_l = mur_coefficient(float(eps_r[0]), dt, dx)
    mur_r = mur_coefficient(float(eps_r[-1]), dt, dx)

    if source_samples is None:
        _, e_inc = build_source_waveform(config, half_step=False)
        _, h_src = build_source_waveform(config, half_step=True)
    else:
        # Both arrays have electric-field units, at n*dt and (n+.5)*dt.
        # The source is fixed externally throughout every objective/gradient check.
        e_inc, h_src = [np.asarray(v, dtype=np.float64) for v in source_samples]
        if any(v.shape != (nt,) or not np.all(np.isfinite(v)) for v in (e_inc, h_src)):
            raise ValueError("Source samples must be finite arrays of length t_steps")
    h_inc = h_src / ETA0

    ey = np.zeros(n, dtype=np.float64)
    hx = np.zeros(n - 1, dtype=np.float64)
    ey_prev = np.zeros_like(ey)
    refl_trace = np.empty(nt, dtype=np.float64)
    inc_trace = np.empty(nt, dtype=np.float64)
    trans_trace = np.empty(nt, dtype=np.float64)
    slab_hist = np.empty((nt, i1 - i0), dtype=np.float32) if store_slab_history else None
    frames = np.empty((saved_frame_count(config.grid), n), dtype=np.float64)
    save_idx = 0
    ce_inner = ce[1:-1]
    ce_src = ce[src]

    for it in range(nt):
        hx += ch * (ey[1:] - ey[:-1])
        hx[src - 1] -= ch * e_inc[it]

        ey_prev[:] = ey
        ey[1:-1] += ce_inner * (hx[1:] - hx[:-1])
        ey[src] += ce_src * h_inc[it]

        ey[0] = ey_prev[1] + mur_l * (ey[1] - ey_prev[0])
        ey[-1] = ey_prev[-2] + mur_r * (ey[-2] - ey_prev[-1])

        refl_trace[it] = ey[refl_mon]
        inc_trace[it] = ey[inc_mon]
        trans_trace[it] = ey[trans_mon]
        if slab_hist is not None:
            slab_hist[it, :] = ey[i0:i1]
        if config.grid.store_every > 0 and it % config.grid.store_every == 0:
            frames[save_idx, :] = ey
            save_idx += 1

    if reference_refl_monitor is None:
        e_refl = None
    else:
        ref = np.asarray(reference_refl_monitor, dtype=np.float64).ravel()
        ncmp = min(len(ref), len(refl_trace))
        e_refl = refl_trace[:ncmp] - ref[:ncmp]

    return FDTDResult(
        x_nm=spatial_axis_nm(config.grid),
        dt=float(dt),
        frames=frames[:save_idx],
        t_saved_fs=np.arange(save_idx, dtype=np.float64) * config.grid.store_every * dt * 1e15,
        refl_monitor=refl_trace,
        inc_monitor=inc_trace,
        trans_monitor=trans_trace,
        t_monitor=np.arange(nt, dtype=np.float64) * dt,
        e_refl_monitor=e_refl,
        eps_r=eps_r,
        density=None if density is None else np.asarray(density, dtype=np.float64).copy(),
        slab_history=slab_hist,
    )


def run_empty_reference(config: RunConfig, *, source_samples=None) -> FDTDResult:
    """Run the empty-domain reference simulation."""
    return run_fdtd(config, empty=True, source_samples=source_samples)
