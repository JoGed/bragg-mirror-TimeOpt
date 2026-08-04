from __future__ import annotations

import json

import numpy as np
import pytest

from grating.local_period import (
    ConstantFillingFactorModel,
    LinearGModel,
    design_local_coordinates_nm,
    estimate_local_period_geometric,
    fit_linear_grating_model,
    reconstruct_binary_grating_from_linear_coefficients,
    reconstruct_binary_grating_from_models,
)
from grating.reconstruction import analyze_run, fit_and_reconstruct


def _grid(n: int = 3440, dx_nm: float = 5.0) -> np.ndarray:
    return (np.arange(n, dtype=float) + 0.5) * dx_nm


def test_linear_g_fit_uses_documented_coordinates_and_minus_sign() -> None:
    x_grid = _grid(400, 5.0)
    x_sample = np.linspace(50.0, 1950.0, 30)
    length = 2000.0
    expected_a1, expected_a2 = 16.23, 11.18
    samples = expected_a1 - (expected_a1 - expected_a2) * x_sample / length
    model = fit_linear_grating_model(x_sample, samples, x_grid)
    assert model.a1 == pytest.approx(expected_a1)
    assert model.a2 == pytest.approx(expected_a2)
    assert model.length_nm == pytest.approx(length)
    assert model.evaluate_g_rad_per_um(np.array([0.0, length])).tolist() == pytest.approx([expected_a1, expected_a2])
    assert model.to_metadata()["formula"] == "G_fit(x)=a1-(a1-a2)*x/L"


def test_design_axis_places_x_zero_at_left_boundary() -> None:
    global_centers = 3000.0 + _grid(20, 5.0)
    local, length = design_local_coordinates_nm(global_centers)
    assert local[0] == pytest.approx(2.5)
    assert local[-1] == pytest.approx(97.5)
    assert length == pytest.approx(100.0)


def test_fit_accepts_local_samples_from_a_globally_offset_density_grid() -> None:
    local_grid = _grid(400, 5.0)
    global_grid = 3000.0 + local_grid
    x_sample = np.linspace(50.0, 1950.0, 30)
    expected_a1, expected_a2 = 16.23, 11.18
    samples = expected_a1 - (expected_a1 - expected_a2) * x_sample / 2000.0
    model = fit_linear_grating_model(x_sample, samples, global_grid)
    assert model.a1 == pytest.approx(expected_a1)
    assert model.a2 == pytest.approx(expected_a2)


def test_reconstruction_uses_exact_integral_from_x_zero() -> None:
    x = _grid(100, 5.0)
    _, length_nm = design_local_coordinates_nm(x)
    model = LinearGModel(16.0, 12.0, length_nm, np.array([]), np.array([]), np.array([]), np.array([]))
    filling = ConstantFillingFactorModel(0.46, np.array([]), np.array([0.46]))
    result = reconstruct_binary_grating_from_models(x, model, filling, phase_offset_rad=0.3)
    x_um = x * 1e-3
    expected = 0.3 + 16.0 * x_um - 0.5 * (16.0 - 12.0) * x_um**2 / (length_nm * 1e-3)
    assert np.allclose(result["phase_rad"], expected)


def test_geometric_extraction_and_fit_recover_chirp() -> None:
    x = _grid()
    generated = reconstruct_binary_grating_from_linear_coefficients(x, 16.23, 11.18, 0.46, 1.1)
    density = np.asarray(generated["density"])
    local = estimate_local_period_geometric(x, density)
    assert local["local_g_method"] == "geometric_edge_spacing"
    model = fit_linear_grating_model(local["x_local_nm"], local["G_local_rad_per_um"], x)
    assert model.a1 == pytest.approx(16.23, abs=0.25)
    assert model.a2 == pytest.approx(11.18, abs=0.25)
    _, _, filling, reconstruction = fit_and_reconstruct(x, density, phase_samples=512)
    assert filling.b0 == pytest.approx(0.46, abs=0.03)
    assert set(np.unique(reconstruction["density"])) <= {0.0, 1.0}
    assert reconstruction["pixel_mismatch_fraction"] < 0.08


def test_analysis_writes_importable_transparent_artifact(tmp_path) -> None:
    run_dir = tmp_path / "run"
    variant = run_dir / "thresholded"
    variant.mkdir(parents=True)
    x = _grid(800, 5.0)
    density = reconstruct_binary_grating_from_linear_coefficients(x, 16.0, 12.0, 0.46, 0.4)["density"]
    np.savez_compressed(variant / "density.npz", density=density, x_nm=x, variant=np.asarray("thresholded"))
    artifact = analyze_run(run_dir, phase_samples=256)
    assert artifact.exists()
    with np.load(artifact, allow_pickle=False) as data:
        assert set(("density", "x_nm", "a1_rad_per_um", "a2_rad_per_um", "L_nm", "b0")) <= set(data.files)
        metadata = json.loads(str(data["metadata_json"].item()))
        assert metadata["local_extraction"] == "geometric equal-orientation edge spacing"
        assert metadata["G_fit"]["coordinate_definition"] == "x=0 at the left design boundary"
