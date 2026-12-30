#!/usr/bin/env python3
"""Prepare checked Figure-6 article values from completed runs; no FDTD solves."""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml
from analyze_publication import clip_band, fraction_below

C0 = 299792458.0


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--fit-dir", type=Path, required=True)
    parser.add_argument(
        "--figure-dir", type=Path, help="Optional separately rendered article figure"
    )
    parser.add_argument("--long-dir", type=Path, required=True)
    parser.add_argument("--article-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    inputs = {}

    def read_json(path):
        inputs[str(path)] = digest(path)
        return json.loads(path.read_text())

    def read_config(path):
        inputs[str(path)] = digest(path)
        return yaml.safe_load(path.read_text())["config"]

    def campaign_result(arm, stage):
        receipt = read_json(args.long_dir / f"jobs/long/{arm}/{stage}/done.json")
        assert receipt["scientific_pass"]
        attempt = args.long_dir / receipt["attempt"]
        return attempt, receipt

    def verified(path, receipt):
        inputs[str(path)] = digest(path)
        assert inputs[str(path)] == receipt["files"][str(path.relative_to(args.long_dir))]
        return path

    dataset = args.data_dir.resolve()
    figure_dir = args.figure_dir or dataset / "bragg-gratings/long/metrics/fig6"
    fit = read_json(figure_dir / "fit-summary.json")
    completed = read_json(args.fit_dir / "completed-metrics.json")
    assert not fit["simulation_performed"]
    assert fit["spectral_fit_evaluated"] and not fit["shared_initial_spectrum_included"]
    assert fit["shared_initial_setup_verified"]
    fit["input_sha256"] = {str(dataset / name): h for name, h in fit["input_sha256"].items()}
    for name, expected in fit["input_sha256"].items():
        path = Path(name)
        inputs[str(path)] = digest(path)
        assert inputs[str(path)] == expected
    assert read_json(args.fit_dir / "fit-validation.json")["passed"]
    values, configurations = {}, {}
    fine_densities = {}
    nominal = np.array(fit["nominal_band_hz"])
    half_power = np.array(fit["plotted_source_half_power_edges_hz"])
    for name, run in [("Energy", "energy-fine"), ("Penalty", "parent-fine"), ("Fit", "fit-fine")]:
        if name == "Fit":
            root = args.fit_dir / run / "result"
            cfg = read_config(root / "run.yaml")
            summary = read_json(root / "summary.json")["evaluations"]["thresholded"]["metrics"]
            spectrum_path = root / "thresholded/reflectance_frequency.npz"
            density_path = root / "thresholded/density.npz"
            expected_metrics = completed[run]
        else:
            root, receipt = campaign_result(name.lower(), "h4_T8")
            data = read_json(verified(root / "validation.json", receipt))
            cfg = data["settings"]
            summary = next(row for row in data["rows"] if row["variant"] == "thresholded")
            spectrum_path = verified(root / "thresholded.npz", receipt)
            density_path = spectrum_path
            expected_metrics = summary
            assert str(spectrum_path) in fit["input_sha256"] or name == "Penalty"
        configurations[name] = cfg
        inputs[str(density_path)] = digest(density_path)
        with np.load(density_path, allow_pickle=False) as z:
            fine_densities[name] = z["density"].copy()
        inputs[str(spectrum_path)] = digest(spectrum_path)
        with np.load(spectrum_path, allow_pickle=False) as z:
            f = z["frequency_hz"]
            reflectance = z["reflectance_f"] if "reflectance_f" in z else z["reflectance"]
            mask = (f >= nominal[0]) & (f <= nominal[1])
            half_mask = (f >= half_power[0]) & (f <= half_power[1])
            minimum = float(np.min(reflectance[mask]))
            minimum_half = float(np.min(reflectance[half_mask]))
            spacing = float(f[1] - f[0])
            assert np.allclose(np.diff(f[mask]), spacing, rtol=1e-9, atol=1)
            xx, yy = clip_band(f, reflectance, *half_power, valid=np.isfinite(reflectance))
            values[name + "F80"] = fraction_below(xx, yy, 0.8)
            values[name + "F95"] = fraction_below(xx, yy, 0.95)
            if name == "Fit":
                source_f = z["incident_monitor_frequency_hz"]
                source_p = z["incident_monitor_fft_power"]
                source_p = source_p / source_p.max()
                above = np.flatnonzero(source_p >= 0.5)
                lo, hi = int(above[0]), int(above[-1])
                measured = np.array(
                    [
                        np.interp(0.5, source_p[lo - 1 : lo + 1], source_f[lo - 1 : lo + 1]),
                        np.interp(0.5, source_p[hi : hi + 2][::-1], source_f[hi : hi + 2][::-1]),
                    ]
                )
                assert np.allclose(measured, half_power, rtol=1e-13, atol=1)
        assert np.isclose(minimum, expected_metrics["minimum_sampled_R"], rtol=0, atol=1e-12)
        assert all(
            np.isclose(summary[k], expected_metrics[k], rtol=0, atol=1e-12)
            for k in ["eta_r", "T_AC"]
        )
        if name == "Penalty":
            # The figure may reuse the earlier, exactly identical binary parent.
            previous = args.fit_dir / "parent-fine/result/thresholded/reflectance_frequency.npz"
            inputs[str(previous)] = digest(previous)
            with np.load(previous, allow_pickle=False) as z:
                indices = np.searchsorted(z["frequency_hz"], f)
                assert np.array_equal(f, z["frequency_hz"][indices])
                assert np.array_equal(reflectance, z["reflectance_f"][indices])
        values[name + "Eta"] = summary["eta_r"]
        values[name + "Tac"] = summary["T_AC"]
        values[name + "Min"] = minimum
        values[name + "HalfMin"] = minimum_half

    cfg = configurations["Penalty"]
    for other in configurations.values():
        assert all(other[k] == cfg[k] for k in ["grid", "geometry", "materials", "source"])
    roots = {
        name: campaign_result(name.lower(), "optimization")[0] for name in ["Energy", "Penalty"]
    }
    starts = []
    for name, root in roots.items():
        path = root / "imported-density.npz"
        inputs[str(path)] = digest(path)
        with np.load(path, allow_pickle=False) as z:
            starts.append(z["density"].copy())
        configurations[name + "Opt"] = read_config(root / "run/result/run.yaml")
        run_summary = read_json(root / "run/result/summary.json")
        assert run_summary["convergence"]["final_iteration_count"] == 650
        history_path = root / "run/result/optimization_history.npz"
        inputs[str(history_path)] = digest(history_path)
        with np.load(history_path, allow_pickle=False) as z:
            radii = z["filter_radius_cells"]
        optimizer = configurations[name + "Opt"]["optimizer"]
        expected = np.r_[
            np.full(optimizer["maxeval"], optimizer["density_filter_radius_cells"]),
            np.zeros(optimizer["polish_maxeval"]),
        ]
        assert np.array_equal(radii, expected)
    assert np.array_equal(*starts)
    selection = read_json(dataset / "bragg-gratings/long/selection/selection.json")
    seed = selection["selected_seed"]
    source_density = (
        dataset
        / f"bragg-gratings/long/selection/energy_seed{seed}/result/pre_threshold/density.npz"
    )
    inputs[str(source_density)] = digest(source_density)
    with np.load(source_density, allow_pickle=False) as data:
        np.testing.assert_array_equal(starts[0], np.repeat(data["density"], 2))
    opt = configurations["PenaltyOpt"]
    other = configurations["EnergyOpt"]
    assert all(other[k] == opt[k] for k in ["grid", "geometry", "materials", "source", "optimizer"])
    assert opt["autocorrelation"]["penalty_alpha"] == 0.01
    assert other["objective"]["mode"] == "eta_r"
    assert opt["objective"]["mode"] == "eta_r_t_ac_penalty"
    for name in ["Energy", "Penalty"]:
        original_path = roots[name] / "run/result/thresholded/density.npz"
        inputs[str(original_path)] = digest(original_path)
        fine_density = fine_densities[name]
        with np.load(original_path, allow_pickle=False) as z:
            opt_density = z["density"]
        assert len(fine_density) % len(opt_density) == 0
        assert np.array_equal(
            fine_density, np.repeat(opt_density, len(fine_density) // len(opt_density))
        )
    fit_geometry_path = figure_dir / "reconstructed_design.npz"
    fit_fine_path = args.fit_dir / "fit-fine/result/thresholded/density.npz"
    inputs[str(fit_geometry_path)] = digest(fit_geometry_path)
    inputs[str(fit_fine_path)] = digest(fit_fine_path)
    with np.load(fit_geometry_path, allow_pickle=False) as z:
        geometry = z["density"]
    # Fit the 10 nm design again before comparing both stored geometries.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from grating.reconstruction import fit_and_reconstruct

    parent = roots["Penalty"] / "run/result/thresholded/density.npz"
    with np.load(parent, allow_pickle=False) as z:
        _, model, filling, recovered = fit_and_reconstruct(
            z["x_nm"], z["density"], phase_samples=2048
        )
    np.testing.assert_array_equal(geometry, recovered["density"])
    np.testing.assert_allclose(recovered["phase_offset_rad"], 3.163068384620192, atol=1e-12, rtol=0)
    for key in ["a1_rad_per_um", "a2_rad_per_um"]:
        np.testing.assert_allclose(model.to_metadata()[key], fit["G_fit"][key], rtol=1e-12)
    np.testing.assert_allclose(filling.to_metadata()["b0"], fit["filling"]["b0"], rtol=1e-12)
    np.testing.assert_allclose(recovered["phase_offset_rad"], fit["phase_offset_rad"], rtol=1e-12)
    with np.load(fit_fine_path, allow_pickle=False) as z:
        fine = z["density"]
    assert np.array_equal(fine, np.repeat(geometry, len(fine) // len(geometry)))

    center = C0 / cfg["source"]["center_wavelength"]
    expected_band = center * (1 + np.array([-1, 1]) * cfg["source"]["fwhm_fraction"] / 2)
    assert np.allclose(expected_band, nominal, rtol=1e-13, atol=1)
    assert np.isclose(
        (opt["geometry"]["slab_i1"] - opt["geometry"]["slab_i0"]) * opt["grid"]["dx"] * 1e9,
        fit["G_fit"]["L_nm"],
        rtol=0,
        atol=1e-8,
    )

    neff = (
        np.sqrt(cfg["materials"]["eps_background"]) + np.sqrt(cfg["materials"]["eps_design"])
    ) / 2
    g_lo, g_hi = 4 * np.pi * neff * half_power / C0 * 1e-6
    opt_dt = opt["grid"]["cfl"] * opt["grid"]["dx"] / C0
    fine_dt = 1 / (spacing * cfg["grid"]["t_steps"])
    assert np.isclose(fine_dt, cfg["grid"]["cfl"] * cfg["grid"]["dx"] / C0, rtol=1e-8)
    # Confirm the optimization time step from its recorded frequency grid too.
    opt_spectrum_path = roots["Penalty"] / "run/result/thresholded/reflectance_frequency.npz"
    inputs[str(opt_spectrum_path)] = digest(opt_spectrum_path)
    with np.load(opt_spectrum_path, allow_pickle=False) as z:
        opt_f = z["frequency_hz"]
    recorded_opt_dt = 1 / ((opt_f[1] - opt_f[0]) * opt["grid"]["t_steps"])
    assert np.isclose(opt_dt, recorded_opt_dt, rtol=1e-8)
    opt_dt = recorded_opt_dt
    values.update(
        {
            "AOne": fit["G_fit"]["a1_rad_per_um"],
            "ATwo": fit["G_fit"]["a2_rad_per_um"],
            "Duty": fit["filling"]["b0"],
            "Phase": fit["phase_offset_rad"],
            "GLo": g_lo,
            "GHi": g_hi,
            "OptDx": opt["grid"]["dx"] * 1e9,
            "OptDt": opt_dt * 1e18,
            "OptTime": opt["grid"]["t_steps"] * opt_dt * 1e12,
            "FineDx": cfg["grid"]["dx"] * 1e9,
            "FineDt": fine_dt * 1e18,
            "FineTime": cfg["grid"]["t_steps"] * fine_dt * 1e12,
            "DeltaF": spacing * 1e-12,
            "BandLo": nominal[0] * 1e-12,
            "BandHi": nominal[1] * 1e-12,
            "HalfLo": half_power[0] * 1e-12,
            "HalfHi": half_power[1] * 1e-12,
            "OptGridCells": opt["grid"]["n"],
            "OptDesignCells": opt["geometry"]["slab_i1"] - opt["geometry"]["slab_i0"],
            "OptSteps": opt["grid"]["t_steps"],
            "FineSteps": cfg["grid"]["t_steps"],
            "FilterCells": opt["optimizer"]["density_filter_radius_cells"],
            "FilteredIterations": opt["optimizer"]["maxeval"]
            if opt["optimizer"]["density_filter_radius_cells"]
            else 0,
            "PolishIterations": opt["optimizer"]["polish_maxeval"],
        }
    )
    precision = {key: 4 for key in values}
    precision.update(
        {
            "GLo": 3,
            "GHi": 3,
            "AOne": 2,
            "ATwo": 2,
            "OptDx": 0,
            "OptDt": 2,
            "OptTime": 3,
            "FineDx": 1,
            "FineDt": 3,
            "FineTime": 3,
            "DeltaF": 5,
            "BandLo": 3,
            "BandHi": 3,
            "HalfLo": 3,
            "HalfHi": 3,
        }
    )
    precision.update(
        {
            key: 0
            for key in [
                "OptGridCells",
                "OptDesignCells",
                "OptSteps",
                "FineSteps",
                "FilterCells",
                "FilteredIterations",
                "PolishIterations",
            ]
        }
    )
    tex = ["% Generated by scripts/prepare_article_long_grating.py; no simulations."]
    for key, value in values.items():
        formatted = f"{value:.{precision[key]}f}"
        if key in ["OptSteps", "FineSteps"]:
            formatted = f"{int(value):,}".replace(",", r"\,")
        tex_key = key.replace("F80", "FBelowEighty").replace("F95", "FBelowNinetyFive")
        tex.append(r"\newcommand{\Long" + tex_key + "}{" + formatted + "}")
    args.article_dir.joinpath("long-grating-values.tex").write_text("\n".join(tex) + "\n")
    source_figure = figure_dir / "fig6-reconstruction.pdf"
    if args.figure_dir:
        inputs[str(source_figure)] = digest(source_figure)
        shutil.copy2(source_figure, args.article_dir / "images/g-fit-revised.pdf")
    record = {
        "simulations_started": 0,
        "recomputed_fit_grid": "source",
        "selected_formulation": "AC penalty, alpha=0.01; binarized designs",
        "initial_origin": source_density.relative_to(dataset).as_posix(),
        "initial_density_array_sha256": hashlib.sha256(
            starts[0].astype(np.float64).tobytes()
        ).hexdigest(),
        "initial_curve_in_main_figure": False,
        "values": values,
        "optimization_grid": opt["grid"],
        "fine_grid": cfg["grid"],
        "optimizer": opt["optimizer"],
        "long_campaign": str(args.long_dir),
        "fit_reused_from": str(args.fit_dir),
        "nominal_metric_band_hz": nominal.tolist(),
        "plotted_half_power_markers_hz": half_power.tolist(),
        "input_sha256": inputs,
        "figure_sha256": inputs.get(str(source_figure)),
        "commands": {key: str(value) for key, value in vars(args).items()},
    }
    archived = read_json(dataset / "bragg-gratings/long/metrics/long-grating-values.json")
    for key in ("initial_origin", "initial_density_array_sha256"):
        assert record[key] == archived[key], key
    expected = archived["values"]
    if expected.keys() != values.keys():
        raise ValueError("Unexpected long-grating quantities")
    for key in expected:
        np.testing.assert_allclose(values[key], expected[key], rtol=1e-11, atol=1e-13, err_msg=key)
    (args.output_dir / "long-grating-values.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"matched_initial_density": True, "values": values}))


if __name__ == "__main__":
    main()
