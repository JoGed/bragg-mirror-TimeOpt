"""Verify the saved spectra, endpoint statistics and optional convergence tables."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def full_record_metrics(raw, state, incident, dt, ac, *, asw):
    """Use all 25,000 samples. The ASW archive retains the linear autocorrelations."""
    nt, first = 25000, 160
    np.testing.assert_equal(incident.shape, (nt,))
    np.testing.assert_allclose(ac["tau_min_fs"], dt * first * 1e15, rtol=1e-12)
    w = (np.arange(first, nt) / first) ** 2

    def tail(normalized):
        return 2.0 * np.sum(w * normalized[first:] ** 2)

    def from_trace(signal):
        size = 1 << (2 * nt - 1).bit_length()
        corr = np.fft.irfft(abs(np.fft.rfft(signal, n=size)) ** 2, n=size)[:nt]
        return tail(corr / corr[0])

    reference = from_trace(incident)
    np.testing.assert_allclose(reference, ac["source_tail_norm"], rtol=2e-12)
    if asw:
        with np.load(raw / state / "autocorrelation_terms.npz", allow_pickle=False) as z:
            normalized = z["signal_autocorr_normalized"][nt - 1 :]
            np.testing.assert_equal(normalized.shape, (nt,))
            reflected_tail = tail(normalized)
        # raw tail / normalized tail = (zero-lag energy + epsilon)^2
        reflected_energy = np.sqrt(ac["signal_tail_raw"] / reflected_tail) - 1e-30
    else:
        with np.load(raw / state / "reflectance_time.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(incident, z["incident_signal"])
            reflected = z["reflected_signal"]
        np.testing.assert_equal(reflected.shape, (nt,))
        reflected_tail = from_trace(reflected)
        reflected_energy = dt * np.sum(reflected**2)
    return reflected_energy / (dt * np.sum(incident**2)), reflected_tail / reference


def numerical(root, tables=None):
    sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
    from metrics import fraction_below, measured_fwhm

    cohort = root / "output/publication/comparison/summary/report"
    settings = json.loads((cohort / "settings.json").read_text())
    if settings["time_steps"] != 25000 or settings["reevaluation_multiple"] != 1:
        raise ValueError("Primary report uses another record length")
    lookup = pd.read_csv(cohort / "all-outcomes.csv").set_index(["arm", "seed", "variant", "band"])
    if len(lookup) != 2000 or not lookup.index.is_unique:
        raise ValueError("Incomplete result table")
    index = json.loads((root / "index/short-runs.json").read_text())
    if {r["arm"] for r in index} != {"energy", "constraint", "penalty", "derivative", "park"}:
        raise ValueError("Unexpected method list")
    by_seed = {}
    for r in index:
        by_seed.setdefault(r["seed"], []).append(r["initial_raw_density_sha256"])
    if set(by_seed) != set(range(100)) or any(
        len(h) != 5 or len(set(h)) != 1 for h in by_seed.values()
    ):
        raise ValueError("Starting densities differ across arms")
    endpoints = []
    maxdiff = 0
    metric_diff = np.zeros(2)
    for row in index:
        d = root / row["spectrum_result"]
        if yaml.safe_load((d / "run.yaml").read_text())["config"]["grid"]["t_steps"] != 25000:
            raise ValueError("The saved endpoint uses another record length")
        raw = root / row["raw_result"]
        evaluations = json.loads((raw / "summary.json").read_text())["evaluations"]
        for variant in ["pre_threshold", "thresholded"]:
            with np.load(d / variant / "reflectance_frequency.npz", allow_pickle=False) as z:
                f, r, trusted = (
                    z["frequency_hz"],
                    z["reflectance_f"],
                    z["trusted_incident_mask"].astype(bool),
                )
                half = measured_fwhm(
                    z["incident_monitor_frequency_hz"], z["incident_monitor_fft_power"]
                )
                times = z["incident_monitor_t_s"]
                dt = times[1] - times[0]
                rebuilt = full_record_metrics(
                    raw,
                    variant,
                    z["incident_monitor_signal"],
                    dt,
                    evaluations[variant]["autocorrelation"],
                    asw=row["arm"] == "park",
                )
            ref = evaluations[variant]["metrics"]
            expected = np.array([ref["eta_r"], ref["T_AC"]])
            np.testing.assert_allclose(rebuilt, expected, rtol=2e-12, atol=2e-13)
            metric_diff = np.maximum(metric_diff, np.abs(rebuilt - expected))
            for band in ["nominal", "measured_fwhm"]:
                record = lookup.loc[(row["arm"], row["seed"], variant, band)]
                lo, hi = record.band_lo_hz, record.band_hi_hz
                if band == "measured_fwhm":
                    np.testing.assert_allclose(half, (lo, hi), rtol=5e-15)
                inner = (f >= lo) & (f <= hi)
                if not np.all(trusted[inner]) or (
                    pd.notna(record.reevaluation_multiple) and record.reevaluation_multiple != 1
                ):
                    raise ValueError(
                        "Primary spectrum is missing trusted bins or uses another duration"
                    )
                x = np.r_[lo, f[(f > lo) & (f < hi)], hi]
                y = np.interp(x, f, r)
                found = np.array(
                    [
                        ref["eta_r"],
                        ref["T_AC"],
                        r[inner].min(),
                        fraction_below(x, y, 0.8),
                        fraction_below(x, y, 0.95),
                    ]
                )
                want = record[
                    [
                        "eta_r",
                        "T_AC",
                        "sampled_minimum_R",
                        "fraction_below_0p8",
                        "fraction_below_0p95",
                    ]
                ].to_numpy(dtype=float)
                np.testing.assert_allclose(found, want, rtol=2e-12, atol=2e-13)
                maxdiff = max(maxdiff, float(np.abs(found - want).max()))
                endpoints.append([row["seed"], row["arm"], variant, band, lo, hi, *found])
    if tables:
        tables.mkdir(exist_ok=True, parents=True)
        metrics = [
            "eta_r",
            "T_AC",
            "minimum_sampled_R",
            "fraction_below_0p8",
            "fraction_below_0p95",
        ]
        df = pd.DataFrame(
            endpoints,
            columns=["seed", "arm", "variant", "band", "band_lo_hz", "band_hi_hz", *metrics],
        )
        df.to_csv(tables / "endpoints.csv", index=False)
        groups = df.groupby(["band", "variant", "arm"])[metrics]
        groups.mean().to_csv(tables / "means.csv")
        groups.median().to_csv(tables / "medians.csv")
        histories(root, index, tables)
    return {
        "matched_starts": len(by_seed),
        "methods": 5,
        "results": len(lookup),
        "max_absolute_numeric_difference": maxdiff,
        "max_recomputed_eta_r_difference": float(metric_diff[0]),
        "max_recomputed_T_AC_difference": float(metric_diff[1]),
    }


def histories(root, index, tables):
    """Report only broadband observations, keeping unmeasured ASW updates empty."""
    series = []
    for row in index:
        content = (root / row["history"]).read_bytes()
        if hashlib.sha256(content).hexdigest() != row["history_sha256"]:
            raise ValueError(f"History differs for {row['id']}")
        samples = [json.loads(line) for line in content.splitlines() if line.strip()]
        if [r["iteration"] for r in samples] != list(range(1, 461)):
            raise ValueError(f"Incomplete history for {row['id']}")
        for r in samples:
            i = r["iteration"]
            eta = r.get("broadband_eta_r", r["eta_r"])
            ac = r.get("broadband_T_AC", r["T_AC"])
            measured = row["arm"] != "park" or i <= 50 or i >= 411 or (i - 51) % 20 == 0
            if any((v is not None and np.isfinite(v)) != measured for v in (eta, ac)):
                raise ValueError(f"Broadband measurement schedule differs for {row['id']}, {i}")
            series.append([row["arm"], row["seed"], i, eta, ac, r["cost"]["sweep_equivalents"]])
    df = pd.DataFrame(
        series, columns=["arm", "seed", "evaluation", "eta_r", "T_AC", "sweep_equivalents"]
    )
    df.to_csv(tables / "histories.csv", index=False)
    means = df.groupby(["arm", "evaluation"])[["eta_r", "T_AC", "sweep_equivalents"]].mean()
    means.to_csv(tables / "mean-histories.csv")


def additional_tables(root):
    df = pd.read_csv(root / "output/publication/metrics/spectral_metrics.csv")
    df = df[(df.variant == "pre_threshold") & (df.band == "measured_fwhm")].merge(
        pd.read_csv(root / "output/publication/metrics/scalars.csv"),
        on=["ensemble", "variant", "seed"],
        validate="one_to_one",
    )
    means, medians = {}, {}
    columns = ["eta_r", "minimum_sampled_R", "fraction_below_0.80", "fraction_below_0.95"]
    for name, expected_mean, expected_median in [
        ("energy", [0.8070, 0.4731, 0.3277, 0.9860], [0.8096, 0.4853, 0.3143, 1.0000]),
        ("ac_constraint", [0.8001, 0.5227, 0.3655, 1.0000], [0.8093, 0.5265, 0.3244, 1.0000]),
    ]:
        group = df[df.ensemble == name]
        if len(group) != 100 or group.seed.nunique() != 100:
            raise ValueError("Missing original controls")
        stats = group[columns].agg(["mean", "median"]).to_numpy()
        np.testing.assert_array_equal(np.round(stats, 4), [expected_mean, expected_median])
        means[name], medians[name] = stats.tolist()
    timings = json.loads((root / "output/publication/validation/timings/report.json").read_text())
    times = {}
    for name, target in [("energy_no_ac", 119.9), ("penalty", 124.1), ("constraint", 184.2)]:
        rows = [r for r in timings["rows"] if r["arm"] == name]
        if sorted(r["seed"] for r in rows) != sorted(timings["seeds"]):
            raise ValueError("Timing seeds differ")
        val = np.mean([r["cost"]["wall_seconds"] for r in rows])
        np.testing.assert_allclose(val, timings["summary"][name]["mean_seconds"], atol=1e-10)
        np.testing.assert_equal(round(val, 1), target)
        times[name] = val
    pairs = {}
    for arm, expected, precision in [
        ("seed0_energy", [0.9851, 28.92, 0.0022], [4, 2, 4]),
        ("seed0_ac", [0.9944, 1.019, 0.961], [4, 3, 3]),
    ]:
        m = json.loads(
            (
                root / "output/publication/photonic_crystal/spectra/data" / (arm + ".json")
            ).read_text()
        )["metrics"]
        vals = [m[k] for k in ["eta_r", "t_ac", "sampled_minimum_R"]]
        np.testing.assert_equal(
            [round(v, n) for v, n in zip(vals, precision, strict=True)], expected
        )
        pairs[arm] = vals
    return {
        "original_archive_means": means,
        "original_archive_medians": medians,
        "ten_run_timing_means_seconds": times,
        "fine_2d_example": pairs,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--tables-dir", type=Path, help="Also write endpoint and convergence tables")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    root = a.data_dir.resolve()
    if any(d and d.resolve().is_relative_to(root) for d in (a.output, a.tables_dir)):
        p.error("Choose output paths outside the extracted dataset")
    report = {
        "numerical": numerical(root, a.tables_dir),
        "other_reported_tables": additional_tables(root),
    }
    a.output.parent.mkdir(exist_ok=True, parents=True)
    a.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
