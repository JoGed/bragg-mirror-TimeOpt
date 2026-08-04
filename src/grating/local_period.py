"""Geometric local-``G`` extraction, linear fitting, and reconstruction.

Coordinates are local to the design region: its left boundary is ``x=0`` and
cell-centered density samples lie at ``(i + 1/2) dx``.  The documented model
is

``G_fit(x) = a1 - (a1 - a2) x / L``,  ``0 <= x <= L``.

Here ``a1`` and ``a2`` are the fitted spatial frequencies at the left and
right design boundaries.  No Fourier estimate of local period is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from grating.density import assert_binary_density


class FillingFactorModel(Protocol):
    def evaluate_filling_factor(self, x_nm: np.ndarray) -> np.ndarray: ...

    def to_metadata(self) -> dict[str, object]: ...


def _grid_spacing_nm(x_nm: np.ndarray) -> float:
    x = np.asarray(x_nm, dtype=np.float64).ravel()
    if x.size < 2:
        raise ValueError("At least two density coordinates are required.")
    spacing = np.diff(x)
    dx = float(np.median(spacing))
    if dx <= 0.0 or not np.allclose(spacing, dx, rtol=1e-6, atol=max(dx * 1e-9, 1e-12)):
        raise ValueError("x_nm must be a strictly increasing uniform cell-center grid.")
    return dx


def design_local_coordinates_nm(x_nm: np.ndarray) -> tuple[np.ndarray, float]:
    """Return cell centers relative to the left design boundary and length."""
    x = np.asarray(x_nm, dtype=np.float64).ravel()
    dx = _grid_spacing_nm(x)
    local = x - (x[0] - 0.5 * dx)
    return local, float(x.size * dx)


def relative_error(fit: np.ndarray, target: np.ndarray) -> np.ndarray:
    fit_array = np.asarray(fit, dtype=np.float64)
    target_array = np.asarray(target, dtype=np.float64)
    result = np.full(target_array.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(fit_array) & np.isfinite(target_array) & (target_array > 0.0)
    result[valid] = np.abs(fit_array[valid] - target_array[valid]) / target_array[valid]
    return result


@dataclass(frozen=True)
class LinearGModel:
    r"""Linear spatial-frequency model used in the paper reconstruction.

    .. math::
       G_{\mathrm{fit}}(x)=a_1-(a_1-a_2)\frac{x}{L},\qquad 0\le x\le L.

    ``a1`` and ``a2`` are positive boundary values in rad/um. Coordinates are
    physical design-local coordinates; no normalized fitting variable is
    stored or fitted.
    """

    a1: float
    a2: float
    length_nm: float
    x_fit_nm: np.ndarray
    g_sample_rad_per_um: np.ndarray
    g_fit_sample_rad_per_um: np.ndarray
    relative_error: np.ndarray

    @classmethod
    def fit(
        cls,
        x_sample_nm: np.ndarray,
        g_sample_rad_per_um: np.ndarray,
        x_grid_nm: np.ndarray,
    ) -> LinearGModel:
        grid_local, length_nm = design_local_coordinates_nm(x_grid_nm)
        del grid_local
        sample = np.asarray(x_sample_nm, dtype=np.float64).ravel()
        g_sample = np.asarray(g_sample_rad_per_um, dtype=np.float64).ravel()
        # Geometric extraction returns design-local sample coordinates even
        # when the density grid itself uses globally offset coordinates.
        x_local = sample
        valid = (
            np.isfinite(x_local) & np.isfinite(g_sample) & (g_sample > 0.0) & (x_local >= 0.0) & (x_local <= length_nm)
        )
        x_fit = x_local[valid]
        g_input = g_sample[valid]
        if x_fit.size < 3:
            raise ValueError(f"Need at least three finite positive geometric G samples; got {x_fit.size}.")
        fraction = x_fit / length_nm
        basis = np.column_stack((1.0 - fraction, fraction))
        coefficients, *_ = np.linalg.lstsq(basis, g_input, rcond=None)
        a1, a2 = map(float, coefficients)
        if not np.isfinite(a1) or not np.isfinite(a2) or min(a1, a2) <= 0.0:
            raise ValueError("The fitted boundary spatial frequencies must be finite and positive.")
        fitted = a1 - (a1 - a2) * fraction
        return cls(a1, a2, length_nm, x_fit, g_input, fitted, relative_error(fitted, g_input))

    @property
    def c0(self) -> float:
        """Alias used only inside the current analysis implementation."""
        return self.a1

    @property
    def c1(self) -> float:
        """Return the physical slope coefficient ``a1-a2``."""
        return self.a1 - self.a2

    def evaluate_g_rad_per_um(self, x_nm: np.ndarray) -> np.ndarray:
        x = np.asarray(x_nm, dtype=np.float64)
        g = self.a1 - (self.a1 - self.a2) * x / self.length_nm
        if np.any(~np.isfinite(g)) or np.any(g <= 0.0):
            raise ValueError("G_fit is non-finite or non-positive on the requested coordinates.")
        return g

    def evaluate_period_um(self, x_nm: np.ndarray) -> np.ndarray:
        return 2.0 * np.pi / self.evaluate_g_rad_per_um(x_nm)

    def to_metadata(self) -> dict[str, object]:
        return {
            "model": "LinearGModel",
            "formula": "G_fit(x)=a1-(a1-a2)*x/L",
            "coordinate_definition": "x=0 at the left design boundary",
            "a1_rad_per_um": self.a1,
            "a2_rad_per_um": self.a2,
            "L_nm": self.length_nm,
            "sample_count": int(self.x_fit_nm.size),
        }


def fit_linear_grating_model(
    x_sample_nm: np.ndarray,
    g_sample_rad_per_um: np.ndarray,
    x_grid_nm: np.ndarray,
) -> LinearGModel:
    """Fit the documented linear-``G`` ansatz to geometric samples."""
    return LinearGModel.fit(x_sample_nm, g_sample_rad_per_um, x_grid_nm)


def estimate_local_period_geometric(x_nm: np.ndarray, rho: np.ndarray) -> dict[str, np.ndarray | str]:
    r"""Extract local period, spatial frequency, and duty cycle from edges.

    Equal-orientation material edges delimit one period
    :math:`\Lambda(x_i)`, from which
    :math:`G(x_i)=2\pi/\Lambda(x_i)`. The high-index edge width divided by
    that period gives the local filling fraction. This is a purely geometric
    extraction from the thresholded density; no Fourier estimator is used.
    """
    x_input = np.asarray(x_nm, dtype=np.float64).ravel()
    x, _ = design_local_coordinates_nm(x_input)
    density = assert_binary_density(rho, label="density for geometric G extraction").ravel()
    if x.shape != density.shape:
        raise ValueError("x_nm and density must have the same shape.")
    binary = density >= 0.5
    transitions = np.flatnonzero(binary[1:] != binary[:-1]) + 1
    if transitions.size < 3:
        raise ValueError("At least three binary material transitions are required for geometric G extraction.")
    edge_nm = 0.5 * (x[transitions - 1] + x[transitions])
    orientation = np.where(binary[transitions], 1, -1)
    period_um_all = (edge_nm[2:] - edge_nm[:-2]) * 1e-3
    same_orientation = orientation[2:] == orientation[:-2]
    valid = same_orientation & np.isfinite(period_um_all) & (period_um_all > 0.0)
    local_x = 0.5 * (edge_nm[2:] + edge_nm[:-2])
    period = period_um_all[valid]
    local_x = local_x[valid]
    first_width = (edge_nm[1:-1] - edge_nm[:-2]) * 1e-3
    second_width = (edge_nm[2:] - edge_nm[1:-1]) * 1e-3
    high_width = np.where(orientation[:-2] > 0, first_width, second_width)
    filling = high_width[valid] / period
    return {
        "x_local_nm": local_x,
        "G_local_rad_per_um": 2.0 * np.pi / period,
        "local_period_um": period,
        "local_filling_factor": filling,
        "edge_nm": edge_nm,
        "edge_orientation": orientation,
        "local_g_method": "geometric_edge_spacing",
    }


def estimate_local_filling_factor_geometric(x_nm: np.ndarray, rho: np.ndarray) -> dict[str, np.ndarray | str]:
    local = estimate_local_period_geometric(x_nm, rho)
    return {
        "x_filling_nm": np.asarray(local["x_local_nm"]),
        "local_filling_factor": np.asarray(local["local_filling_factor"]),
        "filling_factor_method": "geometric_edge_width",
    }


@dataclass(frozen=True)
class ConstantFillingFactorModel:
    r"""Constant fitted high-index filling fraction :math:`D(x)=b_0`."""

    b0: float
    x_fit_nm: np.ndarray
    filling_factor_sample: np.ndarray

    @classmethod
    def fit(
        cls,
        x_sample_nm: np.ndarray,
        filling_factor_sample: np.ndarray,
        x_grid_nm: np.ndarray,
    ) -> ConstantFillingFactorModel:
        del x_grid_nm
        x = np.asarray(x_sample_nm, dtype=np.float64).ravel()
        filling = np.asarray(filling_factor_sample, dtype=np.float64).ravel()
        valid = np.isfinite(x) & np.isfinite(filling) & (filling > 0.0) & (filling < 1.0)
        if not np.any(valid):
            raise ValueError("No physical geometric filling-factor samples are available.")
        return cls(float(np.median(filling[valid])), x[valid], filling[valid])

    def evaluate_filling_factor(self, x_nm: np.ndarray) -> np.ndarray:
        return np.full(np.asarray(x_nm).shape, self.b0, dtype=np.float64)

    def to_metadata(self) -> dict[str, object]:
        return {"model": "ConstantFillingFactorModel", "formula": "D(x)=b0", "b0": self.b0}


def reconstruct_binary_grating_from_models(
    x_nm: np.ndarray,
    frequency_model: LinearGModel,
    filling_factor_model: FillingFactorModel,
    *,
    phase_offset_rad: float,
) -> dict[str, np.ndarray | float]:
    r"""Reconstruct the binary grating from the integrated linear G model.

    The phase origin is the physical left design boundary and

    .. math::
       \phi(x)=\phi_0+\int_0^xG_{\mathrm{fit}}(s)\,ds
       =\phi_0+a_1x-\frac{a_1-a_2}{2L}x^2.

    A cell is high-index when
    :math:`\operatorname{mod}(\phi,2\pi)<2\pi D(x)`.
    """
    x_local, length_nm = design_local_coordinates_nm(x_nm)
    if not np.isclose(length_nm, frequency_model.length_nm):
        raise ValueError("Reconstruction grid length differs from the fitted design length.")
    x_um = x_local * 1e-3
    length_um = length_nm * 1e-3
    # Integral_0^x [a1-(a1-a2)s/L] ds.  This fixes phase origin at the
    # physical left design boundary and preserves the paper's explicit minus.
    phase_base = frequency_model.a1 * x_um - 0.5 * (frequency_model.a1 - frequency_model.a2) * x_um**2 / length_um
    phase = phase_base + float(phase_offset_rad)
    filling = np.asarray(filling_factor_model.evaluate_filling_factor(x_local), dtype=np.float64)
    rho = (np.mod(phase / (2.0 * np.pi), 1.0) < filling).astype(np.float64)
    g = frequency_model.evaluate_g_rad_per_um(x_local)
    return {
        "density": rho,
        "G_fit_rad_per_um": g,
        "period_fit_um": 2.0 * np.pi / g,
        "phase_rad": phase,
        "phase_offset_rad": float(phase_offset_rad),
        "filling_factor_grid": filling,
    }


def reconstruct_density_from_frequency_model(
    x_nm: np.ndarray,
    rho_original: np.ndarray,
    frequency_model: LinearGModel,
    *,
    filling_factor_model: FillingFactorModel,
    phase_samples: int = 2048,
) -> dict[str, np.ndarray | float | dict[str, object]]:
    r"""Choose :math:`\phi_0` by minimum pixel mismatch to the parent design."""
    original = assert_binary_density(rho_original, label="original density for reconstruction") >= 0.5
    best: dict[str, np.ndarray | float] | None = None
    best_mismatch = np.inf
    for offset in np.linspace(0.0, 2.0 * np.pi, int(phase_samples), endpoint=False):
        candidate = reconstruct_binary_grating_from_models(
            x_nm, frequency_model, filling_factor_model, phase_offset_rad=float(offset)
        )
        mismatch = float(np.mean((np.asarray(candidate["density"]) >= 0.5) != original))
        if mismatch < best_mismatch:
            best, best_mismatch = candidate, mismatch
    if best is None:
        raise RuntimeError("Phase search did not produce a reconstructed density.")
    return {
        **best,
        "pixel_mismatch_fraction": best_mismatch,
        "filling_factor": float(filling_factor_model.to_metadata()["b0"]),
        "filling_factor_metadata": filling_factor_model.to_metadata(),
    }


def reconstruct_binary_grating_from_linear_coefficients(
    x_nm: np.ndarray,
    a1: float,
    a2: float,
    b0: float,
    phase_offset_rad: float,
) -> dict[str, np.ndarray | float]:
    """Reconstruct directly from the documented parameters."""
    _, length_nm = design_local_coordinates_nm(x_nm)
    model = LinearGModel(
        float(a1),
        float(a2),
        length_nm,
        np.array([]),
        np.array([]),
        np.array([]),
        np.array([]),
    )
    filling = ConstantFillingFactorModel(float(b0), np.array([]), np.array([b0]))
    return reconstruct_binary_grating_from_models(x_nm, model, filling, phase_offset_rad=float(phase_offset_rad))
