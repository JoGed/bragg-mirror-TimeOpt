"""Physical constants used by the 1D FDTD model."""

import numpy as np

EPS0: float = 8.854187817e-12
"""Vacuum permittivity in F/m."""

MU0: float = 4e-7 * np.pi
"""Vacuum permeability in H/m."""

C0: float = float(1.0 / np.sqrt(MU0 * EPS0))
"""Vacuum speed of light in m/s."""

ETA0: float = float(np.sqrt(MU0 / EPS0))
"""Vacuum impedance in ohms."""
