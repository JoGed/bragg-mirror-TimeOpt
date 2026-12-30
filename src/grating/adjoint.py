"""Adjoint-gradient calculations for the simplified density parameterization."""

from __future__ import annotations

import numpy as np

from grating.config import RunConfig
from grating.constants import EPS0, MU0
from grating.fdtd import FDTDResult
from grating.grid import time_step
from grating.objectives import require_reflected
from grating.telemetry import profiled


@profiled("adjoint")
def gradient_from_monitor_derivatives(
    config: RunConfig,
    forward: FDTDResult,
    d_objective_d_refl: np.ndarray,
    d_objective_d_trans: np.ndarray | None = None,
) -> np.ndarray:
    r"""Accumulate the discrete density gradient from monitor derivatives.

    ``d_objective_d_refl[n]`` and ``d_objective_d_trans[n]`` define the
    adjoint electric-current sources at the two monitor cells. They are
    injected in reverse time. The returned sensitivity is the discrete
    forward/adjoint overlap associated with

    .. math::
       \frac{\partial\varepsilon_r}{\partial\rho}
       =\varepsilon_d-\varepsilon_b.

    ``slab_history[n, i]`` contains the forward electric field in each design
    cell and is required for this overlap. The update below is the exact
    discrete adjoint of the implemented Yee time step, including its Mur
    boundaries; it is regression-tested against finite differences.
    """
    if forward.slab_history is None:
        raise ValueError("Adjoint gradient requires FDTDResult.slab_history.")
    n = config.grid.n
    dx = config.grid.dx
    dt = time_step(config.grid)
    i0 = config.geometry.slab_i0
    i1 = config.geometry.slab_i1
    refl_mon = config.geometry.refl_mon_pos
    trans_mon = config.geometry.trans_mon_pos
    eps_r = np.asarray(forward.eps_r, dtype=np.float64)
    ce = dt / (EPS0 * eps_r * dx)
    ch = dt / (MU0 * dx)
    c_left = 1.0 / np.sqrt(EPS0 * MU0 * eps_r[0])
    c_right = 1.0 / np.sqrt(EPS0 * MU0 * eps_r[-1])
    mur_l = (c_left * dt - dx) / (c_left * dt + dx)
    mur_r = (c_right * dt - dx) / (c_right * dt + dx)

    d_refl = np.asarray(d_objective_d_refl, dtype=np.float64).ravel()
    if d_objective_d_trans is None:
        d_trans = np.zeros_like(d_refl)
    else:
        d_trans = np.asarray(d_objective_d_trans, dtype=np.float64).ravel()

    # Keep the float32 trajectory in its original storage. Converting the entire
    # long-grating history doubles its element size while retaining the original.
    slab_history = np.asarray(forward.slab_history)
    nt_eff = min(len(d_refl), len(d_trans), len(slab_history))
    d_refl = d_refl[:nt_eff]
    d_trans = d_trans[:nt_eff]
    slab_history = slab_history[:nt_eff]
    adj_refl_src = d_refl / dt
    adj_trans_src = d_trans / dt

    ey_adj = np.zeros(n, dtype=np.float64)
    hx_adj = np.zeros(n - 1, dtype=np.float64)
    ey_prev = np.zeros_like(ey_adj)
    grad = np.zeros(i1 - i0, dtype=np.float64)
    ey_adj_prev_local = np.zeros(i1 - i0, dtype=np.float64)
    ce_inner = ce[1:-1]
    ce_refl = ce[refl_mon]
    ce_trans = ce[trans_mon]
    grad_prefac = EPS0 * (config.materials.eps_design - config.materials.eps_background) * dx

    for m in range(nt_eff):
        hx_adj += ch * (ey_adj[1:] - ey_adj[:-1])
        ey_prev[:] = ey_adj
        ey_adj[1:-1] += ce_inner * (hx_adj[1:] - hx_adj[:-1])
        rev_idx = (nt_eff - 1) - m
        ey_adj[refl_mon] += ce_refl * adj_refl_src[rev_idx]
        ey_adj[trans_mon] += ce_trans * adj_trans_src[rev_idx]
        ey_adj[0] = ey_prev[1] + mur_l * (ey_adj[1] - ey_prev[0])
        ey_adj[-1] = ey_prev[-2] + mur_r * (ey_adj[-2] - ey_prev[-1])
        ey_adj_local = ey_adj[i0:i1]
        # Explicit float64 conversion preserves the arithmetic of the former
        # full-history cast (including NumPy's scalar-promotion semantics).
        ey_forward_rev = np.asarray(slab_history[rev_idx], dtype=np.float64)
        grad -= grad_prefac * ey_forward_rev * (ey_adj_local - ey_adj_prev_local)
        ey_adj_prev_local[:] = ey_adj_local
    return grad


def objective_gradient(
    config: RunConfig,
    forward: FDTDResult,
    reference: FDTDResult,
    ac_derivative_metric: float = 0.0,
    d_ac_d_refl: np.ndarray | None = None,
) -> np.ndarray:
    r"""Return the density gradient for the documented objective.

    The reflection monitor source follows directly from

    .. math::
       \frac{\partial\eta_{\mathrm r}}{\partial E_{\mathrm r}[n]}
       =\frac{2E_{\mathrm r}[n]}{\sum_m E_{\mathrm{inc}}^2[m]}.

    For the penalty objective it becomes
    :math:`(1-\alpha)\,\partial\eta_{\mathrm r}/\partial E_{\mathrm r}
    -\alpha\,\partial\mathcal T_{\mathrm{AC}}/\partial E_{\mathrm r}`.
    """
    e_refl = require_reflected(forward)
    e_inc = np.asarray(reference.inc_monitor, dtype=np.float64)
    nt = min(len(e_refl), len(e_inc))
    normalization = max(float(np.sum(e_inc[:nt] ** 2)), 1e-30)
    d_refl = 2.0 * e_refl[:nt] / normalization
    d_trans = np.zeros(nt, dtype=np.float64)
    if config.objective.mode == "eta_r_t_ac_penalty":
        d_refl *= 1.0 - float(config.autocorrelation.penalty_alpha)
    if d_ac_d_refl is not None:
        d_refl -= ac_derivative_metric * np.asarray(d_ac_d_refl, dtype=np.float64)[:nt]
    return gradient_from_monitor_derivatives(config, forward, d_refl, d_trans)


def autocorrelation_gradient(config: RunConfig, forward: FDTDResult, d_metric_d_refl: np.ndarray) -> np.ndarray:
    """Map the analytical monitor derivative of T_AC to the density cells."""
    return gradient_from_monitor_derivatives(config, forward, d_metric_d_refl)
