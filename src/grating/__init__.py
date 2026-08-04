"""Tools for 1D time-domain grating reference runs and adjoint optimization."""

from grating.config import RunConfig, load_config
from grating.design import (
    initialize_density,
    make_chirped_g_grating,
    make_chirped_grating,
    make_periodic_grating,
)
from grating.fdtd import FDTDResult, run_fdtd
from grating.optimize import OptimizationResult, optimize_density

__all__ = [
    "FDTDResult",
    "OptimizationResult",
    "RunConfig",
    "initialize_density",
    "load_config",
    "make_chirped_g_grating",
    "make_chirped_grating",
    "make_periodic_grating",
    "optimize_density",
    "run_fdtd",
]
