#!/usr/bin/env python3
"""Replay saved grating results, Gaussian power mixtures and frozen-source gradients."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from grating.asw_single_source import combined_source, evaluate_single
from grating.comparison import evaluate, gaussian_component, incident_half_power_band
from grating.config import run_config_from_dict
from grating.constraints import compute_autocorrelation_terms
from grating.fdtd import run_empty_reference, run_fdtd
from grating.filtering import build_density_filter_matrix
from grating.mma_comparison import derivative_component_check, directional_check
from grating.objectives import energy_fractions
from grating.spectral import reflectance_derivative_terms


def check(root, seed):
    rows = [r for r in json.loads((root / "index/short-runs.json").read_text()) if r["seed"] == seed]
    if len(rows) != 5:
        raise ValueError(f"Expected five formulations for seed {seed}")
    report = {}
    for row in rows:
        raw = root / row["raw_result"]
        result = root / row["spectrum_result"]
        cfg = run_config_from_dict(yaml.safe_load((raw / "run.yaml").read_text())["config"])
        ref = run_empty_reference(cfg)
        band = incident_half_power_band(ref)
        metrics = json.loads((result / "summary.json").read_text())["evaluations"]
        group = {}
        for variant in ("pre_threshold", "thresholded"):
            rho = np.load(raw / variant / "density.npz", allow_pickle=False)["density"]
            forward = run_fdtd(cfg, density=rho, reference_refl_monitor=ref.refl_monitor)
            eta = energy_fractions(forward, ref)["eta_r"]
            ac = compute_autocorrelation_terms(cfg, forward, ref, compute_gradient=False).metric
            np.testing.assert_allclose(
                [eta, ac], [metrics[variant]["metrics"][k] for k in ("eta_r", "T_AC")], rtol=1e-10, atol=1e-12
            )
            with np.load(result / variant / "reflectance_frequency.npz") as saved:
                f = saved["frequency_hz"]
                mask = (f >= band[0]) & (f <= band[1])
                bins = np.rint(f[mask] * forward.dt * len(ref.inc_monitor)).astype(int)
                R = abs(np.fft.rfft(forward.e_refl_monitor)[bins] / np.fft.rfft(ref.inc_monitor)[bins]) ** 2
                np.testing.assert_allclose(R, saved["reflectance_f"][mask], rtol=1e-10, atol=1e-12)
            group[variant] = {"eta_r": eta, "T_AC": ac, "minimum_R": float(R.min())}
        design = np.linspace(0.2, 0.8, len(rho))
        identity = build_density_filter_matrix(len(rho), 0)
        if row["arm"] == "derivative":
            coef = json.loads((result / "summary.json").read_text())["method_adapter"]["coefficient"]
            for variant in ("pre_threshold", "thresholded"):
                with np.load(raw / variant / "reflectance_time.npz") as z:
                    dr = reflectance_derivative_terms(
                        z["reflected_signal"], z["incident_signal"], ref.dt, *band, compute_gradient=False
                    ).value
                val = metrics[variant]["metrics"]
                np.testing.assert_allclose(
                    [dr, val["eta_r"] - coef * dr], [val["D_R"], val["objective"]], atol=1e-12, rtol=1e-10
                )
            grad = evaluate(cfg, design, identity, ref, "derivative", coef, 1.0, band, compute_gradient=True)[2]
            checks = [
                directional_check(cfg, design, identity, ref, "derivative", coef, band, grad),
                derivative_component_check(cfg, design, identity, ref, coef, band, grad),
            ]
            if not all(c["passed"] for c in checks):
                raise ValueError("Derivative/combined design-gradient check failed")
            group["directional_checks"] = checks
        if row["arm"] == "park":
            events = json.loads((raw.parent / "source-events.json").read_text())
            group["checked_source_updates"] = []
            for event in (events[0], events[-1]):
                configs = [cfg] + [gaussian_component(cfg, f, 0.025) for f, _ in event["ledger"]]
                components = [ref] + [run_empty_reference(c) for c in configs[1:]]
                samples, info = combined_source(configs, components, event["weights"])
                if info["sha256"] != event["sha256"]:
                    raise ValueError("Synthesized pulse differs from the production source")
                saved_source = raw.parent / "sources" / f"update-{event['iteration']:03d}.npz"
                with np.load(saved_source) as z:
                    np.testing.assert_array_equal(samples[0], z["e"])
                    np.testing.assert_array_equal(samples[1], z["h"])
                    active_ref = run_empty_reference(cfg, source_samples=samples)
                    np.testing.assert_array_equal(active_ref.inc_monitor, z["incident"])
                direction = np.random.default_rng(314159).normal(size=len(rho))
                direction /= np.linalg.norm(direction)
                grad = evaluate_single(cfg, design, identity, active_ref, samples, gradient=True)[2]
                slope = float(grad @ direction)
                errors = []
                for h in (1e-3, 1e-4, 1e-5):
                    scores = [
                        evaluate_single(
                            cfg, design + sign * h * direction, identity, active_ref, samples, gradient=False
                        )[1].objective
                        for sign in (1, -1)
                    ]
                    errors.append(abs((scores[0] - scores[1]) / (2 * h) - slope))
                if sum(e <= 1e-7 + 2e-4 * abs(slope) for e in errors) < 2:
                    raise ValueError("ASW frozen-source design-gradient check failed")
                group["checked_source_updates"].append(
                    {"evaluation": event["iteration"], "sha256": info["sha256"], "gradient_absolute_errors": errors}
                )
        report[row["arm"]] = group
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=84)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    results = check(a.data_dir.resolve(), a.seed)
    a.output.write_text(json.dumps({"seed": a.seed, "results": results}, indent=2) + "\n")
    print("Verified five matched designs, spectra, objective values, two saved ASW pulses and design gradients.")
