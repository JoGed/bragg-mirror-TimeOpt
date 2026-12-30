"""Verify the numerical comparisons in the paper from the extracted dataset."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from analyze_publication import ENSEMBLES, clip_band, fraction_below, measured_fwhm
from scipy.signal import hilbert

SPECTRAL = ["minimum_sampled_R", "fraction_below_0.80", "fraction_below_0.95"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def config(path):
    return yaml.safe_load((path / "run.yaml").read_text(encoding="utf-8"))["config"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def printed(actual, expected, decimals=4):
    """Compare with the precision of the printed value."""
    np.testing.assert_array_equal(np.round(actual, decimals), expected)


def by_seed(table, column, name, variant="pre_threshold"):
    rows = (
        table[(table[column] == name) & (table.variant == variant)].set_index("seed").sort_index()
    )
    np.testing.assert_array_equal(rows.index, np.arange(100))
    require(
        np.isfinite(rows[["eta_r", "T_AC", *SPECTRAL]].to_numpy()).all(),
        f"Incomplete results in {name}, {variant}",
    )
    return rows


def check_original(frame, directory, variant, starts):
    """Tie each original summary row to its own spectrum and filtered initial density."""
    for seed, row in frame.iterrows():
        run = directory / f"seed_{seed}"
        if variant == "pre_threshold":
            raw = starts[seed]
            weights = np.maximum(2.001 - abs(np.arange(-2, 3)), 0)
            filtered = np.convolve(raw, weights, mode="same") / np.convolve(
                np.ones_like(raw), weights, mode="same"
            )
            with np.load(run / "setup_initial.npz", allow_pickle=False) as data:
                np.testing.assert_allclose(data["rho_full"][150:510], filtered, atol=1e-14, rtol=0)
        metrics = read(run / "summary.json")["evaluations"][variant]["metrics"]
        keys = ["eta_r", "T_AC", "M_nd_percent"]
        np.testing.assert_allclose(
            row[keys].to_numpy(dtype=float), [metrics[k] for k in keys], atol=1e-14, rtol=0
        )
        with np.load(run / variant / "reflectance_frequency.npz", allow_pickle=False) as data:
            low, high = measured_fwhm(
                data["incident_monitor_frequency_hz"], data["incident_monitor_fft_power"]
            )
            freq, refl = data["frequency_hz"], data["reflectance_f"]
            f, r = clip_band(freq, refl, low, high, data["trusted_incident_mask"])
            minimum = refl[(freq >= low) & (freq <= high)].min()
        np.testing.assert_allclose(
            [minimum, fraction_below(f, r, 0.8), fraction_below(f, r, 0.95)],
            [row.minimum_sampled_R, row["fraction_below_0.80"], row["fraction_below_0.95"]],
            atol=2e-13,
            rtol=2e-12,
        )


def ensembles(root, publication):
    """Keep the original Fig. 4 controls separate from the five MMA cohorts."""
    scalars = pd.read_csv(root / "output/publication/metrics/scalars.csv")
    spectra = pd.read_csv(root / "output/publication/metrics/spectral_metrics.csv")
    original = spectra[spectra.band == "measured_fwhm"].merge(
        scalars, on=["ensemble", "seed", "variant"], validate="one_to_one"
    )
    mma = pd.read_csv(root / "output/publication/comparison/summary/report/all-outcomes.csv")
    mma = mma[mma.band == "measured_fwhm"].rename(
        columns={
            "sampled_minimum_R": "minimum_sampled_R",
            "fraction_below_0p8": "fraction_below_0.80",
            "fraction_below_0p95": "fraction_below_0.95",
        }
    )
    columns = ["eta_r", *SPECTRAL]
    comparison = read(root / "output/publication/validation/band/verification.json")[
        "archive_vs_current_MMA"
    ]
    with np.load(root / "index/paired-initial-densities.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["seeds"], np.arange(100))
        starts = data["raw_density"]
    require(starts.shape == (100, 360), "Expected all original short-grating starts")
    short_runs = read(root / "index/short-runs.json")
    arms = ["energy", "constraint", "penalty", "derivative", "park"]
    expected = {(arm, seed) for arm in arms for seed in range(100)}
    for row in short_runs:
        arm, seed = row["arm"], row["seed"]
        require((arm, seed) in expected, f"Unexpected or duplicate run {arm}, {seed}")
        expected.remove((arm, seed))
        digest = hashlib.sha256(starts[seed].tobytes()).hexdigest()
        require(digest == row["initial_raw_density_sha256"], f"Different start for {arm}, {seed}")
    require(not expected, f"Missing runs: {sorted(expected)}")
    old, minima = {}, {}
    for arm, median, mean, m_nd, max_changes in [
        (
            "energy",
            [0.8096, 0.4853, 0.3143, 1.0],
            [0.8070, 0.4731, 0.3277, 0.9860],
            0.04,
            [3.58e-5, 4.16e-2],
        ),
        (
            "ac_constraint",
            [0.8093, 0.5265, 0.3244, 1.0],
            [0.8001, 0.5227, 0.3655, 1.0],
            0.30,
            [1.92e-3, 3.92e-2],
        ),
    ]:
        pre = by_seed(original, "ensemble", arm)
        binary = by_seed(original, "ensemble", arm, "thresholded")
        minima[arm] = pre.minimum_sampled_R
        printed(pre[columns].median(), median)
        printed(pre[columns].mean(), mean)
        printed(pre.M_nd_percent.median(), m_nd, 2)
        changes = (binary[["eta_r", "T_AC"]] - pre[["eta_r", "T_AC"]]).abs().max()
        np.testing.assert_array_equal([float(f"{x:.3g}") for x in changes], max_changes)
        best = int(pre.eta_r.idxmax())
        if arm == "energy":
            printed(
                [pre.T_AC.median(), pre.loc[best, "T_AC"], pre.loc[84, "T_AC"]],
                [1.854, 1.371, 8.628],
                3,
            )
        differences = {}
        for variant, frame in [("pre_threshold", pre), ("thresholded", binary)]:
            check_original(frame, publication / ENSEMBLES[arm], variant, starts)
            later = by_seed(mma, "arm", "energy" if arm == "energy" else "constraint", variant)
            delta = (frame[SPECTRAL] - later[SPECTRAL]).abs().max(axis=1)
            differing = delta.index[delta > 1e-12].tolist()
            check = comparison[variant][arm]
            np.testing.assert_array_equal(differing, check["differing_seeds"])
            np.testing.assert_allclose(
                delta.max(), check["worst_spectral_metric_difference"], atol=1e-15, rtol=0
            )
            differences[variant] = {
                "seeds_above_1e-12": differing,
                "max_absolute_difference": delta.max(),
            }
        old[arm] = {
            "median": pre[[*columns, "T_AC", "M_nd_percent"]].median().to_dict(),
            "mean": pre[columns].mean().to_dict(),
            "best_eta_r_seed": best,
            "seed_84_T_AC": pre.loc[84, "T_AC"],
            "T_AC_at_best_eta_r": pre.loc[best, "T_AC"],
            "max_absolute_binarization_change": changes.to_dict(),
            "spectral_differences_from_later_controls": differences,
        }
    improved = int((minima["ac_constraint"] > minima["energy"]).sum())
    require(improved == 59, "Unexpected number of pairs with increased sampled minimum")
    later_stats = {}
    for arm, means in [
        ("energy", [0.8070, 2.2355, 0.4731, 0.3277]),
        ("penalty", [0.8090, 1.1665, 0.5326, 0.3291]),
        ("derivative", [0.7832, 1.0745, 0.6533, 0.4996]),
        ("park", [0.8122, 1.1774, 0.5735, 0.2792]),
    ]:
        frame = by_seed(mma, "arm", arm)
        values = frame[["eta_r", "T_AC", *SPECTRAL[:2]]].mean()
        printed(values, means)
        if arm in ("derivative", "park"):
            printed(frame.T_AC.median(), 1.0564 if arm == "derivative" else 1.1536)
        later_stats["asw" if arm == "park" else arm] = {
            "mean": values.to_dict(),
            "median_T_AC": frame.T_AC.median(),
        }
    return {
        "original": old,
        "original_pairs_with_higher_minimum": improved,
        "later_MMA": later_stats,
    }


def short_settings(publication):
    """Table II and the seed-84 sweep in Fig. 5."""
    reflection = publication / "statistics_reflection/seed_84"
    constrained = publication / "statistics_autocorrelation_constrained/seed_84"
    sweep = publication / "penalty_sweep_seed84"
    alphas = [0, 0.001, 0.01, 0.05, 0.1, 0.15, 0.2, 0.5, 0.8, 1]
    runs = [sweep / ("alpha_" + str(a).replace(".", "p")) for a in alphas]
    for d in [reflection, constrained, *runs]:
        cfg = config(d)
        grid, geom, opt = cfg["grid"], cfg["geometry"], cfg["optimizer"]
        require(cfg["design"]["random_seed"] == 84, f"Unexpected start at {d.name}")
        np.testing.assert_array_equal(
            [grid["n"], grid["t_steps"], geom["slab_i1"] - geom["slab_i0"]], [701, 25000, 360]
        )
        np.testing.assert_equal(grid["dx"], 20e-9)
        printed(grid["cfl"] * grid["dx"] / 299792458 * 1e18, 63.38, 2)
        source = cfg["source"]
        f0 = 299792458 / source["center_wavelength"]
        printed([f0 * 1e-12, f0 * source["fwhm_fraction"] * 1e-12], [300, 105], 0)
        np.testing.assert_equal(source["lobes"], 6)
        np.testing.assert_equal(opt["density_filter_radius_cells"], 2.001)
        np.testing.assert_equal(
            [opt["maxeval"], opt["polish_maxeval"]], [160, 1840 if d in runs else 300]
        )
    eta = []
    for alpha, run in zip(alphas, runs, strict=True):
        np.testing.assert_equal(config(run)["autocorrelation"]["penalty_alpha"], alpha)
        eta.append(read(run / "summary.json")["evaluations"]["pre_threshold"]["metrics"]["eta_r"])
    best = alphas[int(np.argmax(eta))]
    np.testing.assert_equal(best, 0.01)
    return {
        "seed": 84,
        "filter_radius_cells": 2.001,
        "alpha": alphas,
        "eta_r": eta,
        "best_alpha": best,
    }


def sensitivity(root, publication):
    """Three matched starts. The 1% reference is the alpha=0.01 run."""
    base = root / "output/publication/validation/parameters/sensitivity"
    seeds = [29, 92, 95]
    reference = publication / "statistics_reflection/seed_84/pre_threshold/reflectance_time.npz"
    with np.load(reference, allow_pickle=False) as data:
        corr = autocorrelation(data["incident_signal"])
        dt_fs = data["t_fs"][1]
    summary = read(
        root / "output/publication/validation/parameters/analysis/sensitivity-summary.json"
    )
    indexed = {(r["family"], r["value"], r["variant"]): r for r in summary}
    require(len(indexed) == len(summary) == 22, "Incomplete sensitivity summary")
    cutoffs, bounds, weights = [], [], []
    for family, values, output in [
        ("alpha", [0, 0.001, 0.01, 0.05, 0.1], weights),
        ("cutoff", [0.005, 0.01, 0.02], cutoffs),
        ("bound", [0.8, 1, 1.2], bounds),
    ]:
        for value in values:
            name = "alpha_0.01" if family == "cutoff" and value == 0.01 else f"{family}_{value}"
            eta, lags = [], []
            states = {"pre_threshold": [], "thresholded": []}
            for seed in seeds:
                run = (
                    publication / f"comparison/penalty/seed_{seed}"
                    if name == "alpha_0.01"
                    else base / f"{name}_seed_{seed}/result"
                )
                cfg = config(run)
                ac = cfg["autocorrelation"]
                np.testing.assert_equal(cfg["design"]["random_seed"], seed)
                np.testing.assert_equal(ac["constraint"], family == "bound")
                np.testing.assert_equal(ac["lag_threshold"], value if family == "cutoff" else 0.01)
                np.testing.assert_equal(
                    ac["bound"] if family == "bound" else ac["penalty_alpha"],
                    value if family != "cutoff" else 0.01,
                )
                np.testing.assert_equal(
                    cfg["objective"]["mode"], "eta_r" if family == "bound" else "eta_r_t_ac_penalty"
                )
                observations = read(run / "summary.json")["evaluations"]
                for variant, measurements in states.items():
                    metrics = observations[variant]["metrics"]
                    measurements.append([metrics["eta_r"], metrics["T_AC"]])
                saved = observations["pre_threshold"]
                eta.append(saved["metrics"]["eta_r"])
                lags.append(saved["autocorrelation"]["tau_min_fs"])
            summaries = {}
            for variant, measurements in states.items():
                target = indexed[family, value, variant]
                np.testing.assert_array_equal(target["seeds"], seeds)
                summaries[variant] = {}
                for col, key in enumerate(("eta_r", "T_AC")):
                    v = np.asarray(measurements)[:, col]
                    stats = {"min": v.min(), "mean": v.mean(), "max": v.max()}
                    for k, number in stats.items():
                        np.testing.assert_allclose(number, target[key][k], rtol=1e-12, atol=1e-14)
                    summaries[variant][key] = stats
            np.testing.assert_array_equal(lags, [lags[0]] * len(seeds))
            minimum_lag = first_crossing(corr, value if family == "cutoff" else 0.01)
            np.testing.assert_allclose(minimum_lag * dt_fs, lags[0], rtol=1e-12)
            output.append(
                {
                    family: value,
                    "tau_min_fs": lags[0],
                    "eta_r": eta,
                    "mean_eta_r": np.mean(eta),
                    "states": summaries,
                }
            )
    printed([r["mean_eta_r"] for r in bounds], [0.7936, 0.8061, 0.8093])
    printed([r["tau_min_fs"] for r in cutoffs], [10.20, 10.14, 10.08], 2)
    for row in cutoffs:
        row["change_in_mean_eta_r"] = row["mean_eta_r"] - cutoffs[1]["mean_eta_r"]
    printed([r["change_in_mean_eta_r"] * 1e6 for r in cutoffs], [-0.832, 0, 0.902], 3)
    return {"seeds": seeds, "penalty_weights": weights, "penalty": cutoffs, "constraint": bounds}


def gradients(root, publication):
    d = root / "output/publication/validation/gradient/seed-84"
    design = publication / "statistics_autocorrelation_constrained/seed_84"
    table = pd.read_csv(d / "components.csv")
    report = read(d / "summary.json")
    saved = read(design / "summary.json")
    require(len(table) == report["design_cells"] == 360, "Incomplete gradient table")
    with np.load(design / "thresholded/density.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["density"], table.density)
        np.testing.assert_allclose(data["x_nm"] * 1e-3, table.x_um, rtol=1e-14)
    require(table.density.isin([0, 1]).all(), "Expected the binary seed-84 design")
    np.testing.assert_array_equal(table.signed_step, (1 - 2 * table.density) * 1e-3)
    errors = {}
    for name, key, expected in [
        ("eta_r", "objective", 3.3e-5),
        ("T_AC", "autocorrelation", 1.3e-4),
    ]:
        adj, fd = table[name + "_adjoint"].to_numpy(), table[name + "_fd"].to_numpy()
        cell = saved["convergence"]["thresholded_fd_check"][key]
        i = cell["index"]
        np.testing.assert_allclose(
            [adj[i], fd[i]], [cell["adjoint"], cell["finite_difference"]], rtol=1e-7, atol=1e-11
        )
        error = np.linalg.norm(adj - fd) / np.linalg.norm(fd)
        np.testing.assert_allclose(error, report["errors"][name]["relative_l2"], rtol=1e-12)
        np.testing.assert_equal(float(f"{error:.2g}"), expected)
        errors[name] = error
    return {"seed": 84, "cells": len(table), "absolute_step": 0.001, "relative_l2_errors": errors}


def timings(root):
    base = root / "output/publication/validation/timings"
    report = read(base / "report.json")
    seeds = [58, 39, 90, 19, 42, 17, 45, 9, 38, 41]
    np.testing.assert_equal(sorted(report["seeds"]), sorted(seeds))
    starts, means = {}, {}
    for arm, target in [("energy_no_ac", 119.9), ("penalty", 124.1), ("constraint", 184.2)]:
        rows = [r for r in report["rows"] if r["arm"] == arm]
        np.testing.assert_equal(sorted(r["seed"] for r in rows), sorted(seeds))
        jobs = (
            base / "jobs/energy-no-ac"
            if arm == "energy_no_ac"
            else root / "output/publication/comparison" / arm
        )
        for row in rows:
            seed, cost = row["seed"], row["cost"]
            job = jobs / (f"seed-{seed:03d}" if arm == "energy_no_ac" else f"seed_{seed}")
            saved = read(job / "done.json")["result"]
            require(
                saved["scientific_pass"] and saved["cost"] == cost,
                f"Timing receipt differs at {arm}, {seed}",
            )
            start = saved["raw_density_sha256"]
            require(starts.setdefault(seed, start) == start, f"Unmatched timing start {seed}")
            np.testing.assert_equal(cost["calls"]["optimizer"], 460)
            if arm == "energy_no_ac":
                check = read(job / "attempt-0001/matching.json")
                require(
                    check["zero_AC_calls"] and check["final_densities_identical"],
                    "Energy timing check failed",
                )
                np.testing.assert_equal(cost["calls"].get("metric_ac", 0), 0)
                np.testing.assert_equal(max(map(abs, check["max_history_differences"].values())), 0)
        means[arm] = np.mean([r["cost"]["wall_seconds"] for r in rows])
        np.testing.assert_allclose(means[arm], report["summary"][arm]["mean_seconds"], rtol=1e-12)
        printed(means[arm], target, 1)
    costs = [r["cost"] for r in report["rows"] if r["arm"] == "constraint"]
    adjoint = sum(c["seconds"]["adjoint"] for c in costs) / sum(
        c["calls"]["adjoint"] for c in costs
    )
    printed(adjoint, 0.133, 3)
    printed(460 * adjoint, 61, 0)
    displayed = round(round(means["constraint"], 1) - round(means["penalty"], 1), 1)
    np.testing.assert_equal(displayed, 60.1)
    return {
        "seeds": seeds,
        "mean_seconds": means,
        "seconds_per_constraint_adjoint": adjoint,
        "estimated_seconds_for_460_extra_adjoints": 460 * adjoint,
        "constraint_minus_penalty_seconds": means["constraint"] - means["penalty"],
        "difference_of_displayed_means_seconds": displayed,
    }


def long_grating(root):
    """Recalculate the sampled minima and clipped band fractions from saved spectra."""
    jobs = root / "output/publication/long_grating/optimization/jobs/long"
    saved = read(root / "output/publication/long_grating/metrics/long-grating-values.json")
    nominal = saved["nominal_metric_band_hz"]
    measured = saved["plotted_half_power_markers_hz"]
    printed(np.array(measured) * 1e-12, [251.2, 348.4], 1)
    resolution, comparison = [], {}
    levels = ["T1", "T2", "T4", "T8", "h2_T8", "h4_T8"]
    for arm in ["energy", "penalty", "constraint"]:
        with np.load(
            root / "output/publication/long_grating" / arm / "seed_84/thresholded/density.npz",
            allow_pickle=False,
        ) as data:
            density = data["density"]
        require(
            np.isin(density, [0, 1]).all() and len(density) == 1720, "Expected binary long grating"
        )
        for level in levels if arm == "energy" else ["h4_T8"]:
            run = jobs / arm / level / "attempt-0001"
            validation = read(run / "validation.json")
            grid = validation["settings"]["grid"]
            rows = {r["variant"]: r for r in validation["rows"]}
            row = rows["thresholded"]
            with np.load(run / "thresholded.npz", allow_pickle=False) as data:
                frequency, reflectance = data["frequency_hz"], data["reflectance"]
                dt = float(data["dt"])
                np.testing.assert_array_equal(
                    data["density"], np.repeat(density, round(10 / row["dx_nm"]))
                )
            duration = dt * grid["t_steps"]
            np.testing.assert_allclose(
                [grid["dx"] * 1e9, duration * 1e12], [row["dx_nm"], row["duration_ps"]], rtol=1e-12
            )
            np.testing.assert_allclose(np.diff(frequency), 1 / duration, rtol=1e-9)
            nominal_min = reflectance[(frequency >= nominal[0]) & (frequency <= nominal[1])].min()
            np.testing.assert_allclose(nominal_min, row["minimum_sampled_R"], rtol=1e-12)
            if arm == "energy":
                resolution.append([row["dx_nm"], duration * 1e12, nominal_min])
            if level == "h4_T8":
                mask = (frequency >= measured[0]) & (frequency <= measured[1])
                f, r = clip_band(frequency, reflectance, *measured)
                comparison[arm] = {
                    "eta_r": row["eta_r"],
                    "T_AC": row["T_AC"],
                    "minimum_sampled_R": reflectance[mask].min(),
                    "fraction_below_0.95": fraction_below(f, r, 0.95),
                }
                if arm == "constraint":
                    constraint_continuous = rows["pre_threshold"]["T_AC"]
    dx, duration_ps, minima = np.array(resolution).T
    printed(dx, [10, 10, 10, 10, 5, 2.5], 1)
    printed(duration_ps, [6.338, 12.675, 25.351, 50.702, 50.702, 50.702], 3)
    printed(minima, [0.63933, 0.63934, 0.63934, 0.63934, 0.63860, 0.63832], 5)
    printed(list(comparison["energy"].values()), [0.9660, 9.5518, 0.6383, 0.1223])
    printed(list(comparison["penalty"].values()), [0.9761, 1.0599, 0.9442, 0.0090])
    require(
        constraint_continuous > 1 >= comparison["constraint"]["T_AC"],
        "Check refined constraint feasibility",
    )
    return {
        "energy_only_nominal_band_rows_dx_nm_duration_ps_minimum_R": resolution,
        "fine_binary_measured_band": comparison,
        "fine_constraint_before_binarization_T_AC": constraint_continuous,
    }


def autocorrelation(trace):
    """Positive lags of the full linear autocorrelation, normalized at zero."""
    nfft = 1 << (2 * len(trace) - 1).bit_length()
    corr = np.fft.irfft(np.abs(np.fft.rfft(trace, nfft)) ** 2, nfft)[: len(trace)]
    return corr / corr[0]


def first_crossing(corr, threshold):
    """First positive lag below the specified fraction of the zero-lag envelope."""
    envelope = np.abs(hilbert(np.r_[corr[:0:-1], corr]))[len(corr) - 1 :]
    return int(np.flatnonzero(envelope <= threshold * envelope[0])[0])


def selected_radii(run, alpha):
    cfg = read(run / "config.json")
    coarse = read(run / "best.json")
    history = read(run / "checkpoint.json")["history"]
    np.testing.assert_equal([cfg["seed"], cfg["iterations"], cfg["alpha"]], [0, 200, alpha])
    np.testing.assert_equal(
        [coarse["study"]["cells_per_a"], coarse["adjoint"]["steps"]], [24, 2**18]
    )
    np.testing.assert_array_equal([row["iteration"] for row in history], np.arange(200))
    np.testing.assert_array_equal(history[0]["radii"], cfg["initial_radii"])
    scores = [(1 - alpha) * row["eta_r"] - alpha * row["t_ac"] for row in history]
    np.testing.assert_allclose(scores, [row["value"] for row in history], rtol=1e-13)
    i = int(np.argmax(scores))
    radii = np.repeat(np.array(history[i]["radii"])[:, None], 2, axis=1)
    np.testing.assert_array_equal(radii, coarse["radii_over_a"])
    return cfg["initial_radii"], i, radii


def reflector(root):
    """Recover the Appendix C metrics from the transverse average of the electric field."""
    directory = root / "output/publication/photonic_crystal/spectra/data"
    reference = read(directory / "reference.json")
    np.testing.assert_equal(reference["study"]["cells_per_a"], 48)
    np.testing.assert_equal(reference["study"]["frequencies"], [0.26, 0.40])
    array = reference["study"]["array"]
    np.testing.assert_equal([array["n_x"], array["n_y"], array["lattice"]], [5, 2, 1e-6])
    np.testing.assert_equal([array["eps_background"], array["eps_cylinder"]], [1.0, 11.56])
    np.testing.assert_equal(array["boundary"], "periodic")
    with np.load(directory / "reference.npz", allow_pickle=False) as data:
        incident = data["reference_traces"][:, 0, 0]
    np.testing.assert_equal(len(incident), 2**20)
    # The optimization grid has half as many cells per period and twice this time step.
    printed(2 * reference["dt_s"] * 1e18, 88.45, 2)
    frequency = np.fft.rfftfreq(len(incident), reference["dtau"])
    printed(frequency[1] * 1e5, 7.19, 2)
    band = (frequency >= 0.26) & (frequency <= 0.40)
    power = np.abs(np.fft.rfft(incident)) ** 2
    require(np.all(power[band] > 1e-6 * power.max()), "2D band lacks trusted incident support")
    corr = autocorrelation(incident)
    cutoff = first_crossing(corr, 0.01)
    np.testing.assert_equal(cutoff, 462)
    weights = (np.arange(cutoff, len(corr)) / cutoff) ** 2
    normalization = np.sum(weights * corr[cutoff:] ** 2)
    report = {"cutoff_index": cutoff, "frequency_spacing": frequency[1]}
    starts = []
    for arm, alpha in [("energy", 0), ("ac", 0.01)]:
        run = root / f"output/publication/photonic_crystal/optimization/hpc-{arm}/seed-0-{arm}"
        start, selected, radii = selected_radii(run, alpha)
        starts.append(start)
        record = read(directory / f"seed0_{arm}.json")
        np.testing.assert_array_equal(record["radii_over_a"], radii)
        np.testing.assert_equal(record["study"], reference["study"])
        np.testing.assert_equal(record["adjoint"]["steps"], len(incident))
        with np.load(directory / f"seed0_{arm}.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["radii_over_a"], radii)
            np.testing.assert_allclose(data["frequency"], frequency, rtol=1e-13)
            require(np.all(data["trusted"][band]), "Untrusted 2D reflectance bin")
            reflected = data["traces"][:, 0, 0] - incident
            reflectance = np.abs(np.fft.rfft(reflected)[band]) ** 2 / power[band]
            np.testing.assert_allclose(reflectance, data["reflectance"][band], rtol=1e-10)
        eta = np.sum(reflected**2) / np.sum(incident**2)
        ac = np.sum(weights * autocorrelation(reflected)[cutoff:] ** 2) / normalization
        minimum = reflectance.min()
        f_min = frequency[band][np.argmin(reflectance)]
        metrics = record["metrics"]
        np.testing.assert_equal(metrics["cutoff_index"], cutoff)
        np.testing.assert_allclose(
            [eta, ac, minimum, normalization],
            [metrics[k] for k in ("eta_r", "t_ac", "sampled_minimum_R", "reference_ac_tail")],
            rtol=1e-11,
        )
        if arm == "energy":
            printed([eta, minimum], [0.9851, 0.0022])
            printed(ac, 28.92, 2)
            printed(f_min, 0.345, 3)
        else:
            printed(eta, 0.9944)
            printed([minimum, ac], [0.961, 1.019], 3)
        report[arm] = {
            "selected_evaluation_zero_based": selected,
            "eta_r": eta,
            "T_AC": ac,
            "minimum_sampled_R": minimum,
            "frequency_at_minimum": f_min,
        }
    np.testing.assert_array_equal(*starts)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.data_dir.resolve()
    output = args.output_dir.resolve()
    if output.is_relative_to(root):
        parser.error("Choose an output directory outside the dataset")
    publication = root / "output/publication"
    report = {
        "short_grating": ensembles(root, publication),
        "short_settings_and_penalty_sweep": short_settings(publication),
        "sensitivity": sensitivity(root, publication),
        "gradients": gradients(root, publication),
        "timings": timings(root),
        "long_grating": long_grating(root),
        "photonic_crystal": reflector(root),
    }
    output.mkdir(parents=True, exist_ok=True)
    target = output / "evidence.json"
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Verified numerical evidence and wrote {target}")


if __name__ == "__main__":
    main()
