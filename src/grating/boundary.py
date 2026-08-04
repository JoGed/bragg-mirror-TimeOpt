"""Boundary helpers for the 1D Mur absorbing boundary."""

from __future__ import annotations

import numpy as np

from grating.constants import C0


def mur_coefficient(eps_r: float, dt: float, dx: float) -> float:
    """Return the first-order Mur boundary coefficient."""
    local_c = C0 / np.sqrt(float(eps_r))
    return float((local_c * dt - dx) / (local_c * dt + dx))
