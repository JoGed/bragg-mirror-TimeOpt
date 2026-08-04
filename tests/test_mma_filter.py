from __future__ import annotations

import numpy as np

from grating.filtering import build_density_filter_matrix, filtered_gradient_to_raw, physical_density_from_raw
from grating.optimize import hard_threshold_density


def test_density_filter_identity_when_disabled() -> None:
    matrix = build_density_filter_matrix(5, 0.0)
    density = np.linspace(0.0, 1.0, 5)
    assert np.array_equal(matrix, np.eye(5))
    assert np.array_equal(physical_density_from_raw(density, matrix), density)


def test_density_filter_is_row_normalized_and_preserves_constants() -> None:
    matrix = build_density_filter_matrix(9, 2.001)
    constant = np.full(9, 0.37)
    assert np.allclose(np.sum(matrix, axis=1), 1.0)
    assert np.allclose(physical_density_from_raw(constant, matrix), constant)


def test_density_filter_gradient_chain_rule() -> None:
    matrix = build_density_filter_matrix(6, 2.001)
    physical_gradient = np.arange(6, dtype=float)
    assert np.allclose(filtered_gradient_to_raw(physical_gradient, matrix), matrix.T @ physical_gradient)


def test_threshold_rule_is_greater_than_or_equal_to_half() -> None:
    assert hard_threshold_density(np.array([0.0, 0.499, 0.5, 1.0])).tolist() == [0.0, 0.0, 1.0, 1.0]
