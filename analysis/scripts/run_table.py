"""Export per-design results from the grating and reflector data.

The first 13 columns retain the original run table's layout. Blank entries mean
that a quantity is inapplicable or absent in that evaluation. The 1D spectra
use the measured incident half-power interval in Hz. The 2D spectra use the
specified interval in f*a/c0. Both time-domain metrics use the full record.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml
from metrics import fraction_below, measured_fwhm

STATES = ("pre_threshold", "thresholded")
ARMS = ("energy", "constraint", "penalty", "derivative", "park")
FIELDS = (
    "result_group",
    "case",
    "run_id",
    "seed",
    "alpha",
    "variant",
    "objective",
    "eta_r",
    "eta_t",
    "T_AC",
    "M_nd_percent",
    "source_summary",
    "summary_sha256",
    "T_AC_bound",
    "lag_threshold",
    "kappa",
    "D_R",
    "asw_native_minimum_flag",
    "time_steps",
    "dx_nm",
    "cells_per_a",
    "band",
    "frequency_unit",
    "band_lo",
    "band_hi",
    "minimum_sampled_R",
    "fraction_below_0p8",
    "fraction_below_0p95",
    "source_spectrum",
    "spectrum_sha256",
)


def _spectral(path, long_band=None, reflector=False):
    with np.load(path, allow_pickle=False) as archive:
        f = archive["frequency" if reflector else "frequency_hz"]
        if reflector:
            r, trusted = archive["reflectance"], archive["trusted"]
            low, high = 0.26, 0.40
        elif long_band is not None:
            r = archive["reflectance"]
            trusted = np.isfinite(r)
            low, high = long_band
        else:
            r, trusted = archive["reflectance_f"], archive["trusted_incident_mask"]
            low, high = measured_fwhm(
                archive["incident_monitor_frequency_hz"], archive["incident_monitor_fft_power"]
            )
    if not np.all(np.diff(f) > 0) or not f[0] <= low < high <= f[-1]:
        raise ValueError(f"Invalid frequency range in {path.name}")
    start = np.searchsorted(f, low, side="right") - 1
    stop = np.searchsorted(f, high) + 1
    if not np.all(trusted[start:stop]) or not np.isfinite(r[start:stop]).all():
        raise ValueError(f"Insufficient incident support in {path.name}")
    # The minimum uses native bins. The bandwidth includes the two clipped ends.
    minimum = np.min(r[(f >= low) & (f <= high)])
    x = np.r_[low, f[(f > low) & (f < high)], high]
    y = np.interp(x, f, r)

    return {
        "band": "target_2d" if reflector else "measured_fwhm",
        "frequency_unit": "f*a/c0" if reflector else "Hz",
        "band_lo": low,
        "band_hi": high,
        "minimum_sampled_R": minimum,
        "fraction_below_0p8": fraction_below(x, y, 0.8),
        "fraction_below_0p95": fraction_below(x, y, 0.95),
    }


def write_runs(data: Path, output: Path) -> int:
    """Write all 1,495 endpoint rows, retaining each observation's distribution hashes."""
    data, output = data.resolve(), output.resolve()
    if output.is_relative_to(data):
        raise ValueError("Choose an output path outside the extracted dataset")
    with (data / "index/acquisition-checksums.csv").open(newline="", encoding="utf-8") as f:
        hashes = {row["file"]: row["distribution_sha256"] for row in csv.DictReader(f)}

    def verified(path):
        relative = path.resolve().relative_to(data).as_posix()
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != hashes[relative]:
            raise ValueError(f"Distribution checksum differs for {relative}")
        return relative, digest

    def read(path):
        verified(path)
        return json.loads(path.read_bytes())

    rows = []

    def add(
        group,
        case,
        run_id,
        seed,
        variant,
        summary,
        spectrum,
        metrics,
        *,
        long_band=None,
        reflector=False,
        **settings,
    ):
        source, digest = verified(summary)
        curve, curve_digest = verified(spectrum)
        scalar = {
            k: metrics.get(k)
            for k in ("objective", "eta_r", "eta_t", "T_AC", "M_nd_percent", "D_R")
        }
        if reflector:
            scalar["T_AC"] = metrics["t_ac"]
        if not np.isfinite([scalar["eta_r"], scalar["T_AC"]]).all():
            raise ValueError(f"Missing endpoint in {source}")
        spectral = _spectral(spectrum, long_band, reflector)
        if reflector:
            np.testing.assert_allclose(
                spectral["minimum_sampled_R"], metrics["sampled_minimum_R"], rtol=1e-12
            )
        rows.append(
            {
                "result_group": group,
                "case": case,
                "run_id": run_id,
                "seed": seed,
                "variant": variant,
                **scalar,
                **settings,
                **spectral,
                "source_summary": source,
                "summary_sha256": digest,
                "source_spectrum": curve,
                "spectrum_sha256": curve_digest,
            }
        )

    def one_d(group, case, run, seed, *, spectrum_dir=None, flag=None, run_id=None):
        summary = run / "summary.json"
        report = read(summary)
        verified(run / "run.yaml")
        cfg = yaml.safe_load((run / "run.yaml").read_bytes())["config"]
        if cfg["design"]["random_seed"] != seed:
            raise ValueError(f"Seed does not match {run.name}")
        ac, grid = cfg["autocorrelation"], cfg["grid"]
        alpha = ac["penalty_alpha"] if cfg["objective"]["mode"] == "eta_r_t_ac_penalty" else None
        kappa = report["method_adapter"]["coefficient"] if case == "derivative" else None
        states = ("thresholded",) if case == "fit" else STATES
        for variant in states:
            spectrum = (spectrum_dir or run) / variant / "reflectance_frequency.npz"
            add(
                group,
                case,
                run_id or run.name,
                seed,
                variant,
                summary,
                spectrum,
                report["evaluations"][variant]["metrics"],
                alpha=alpha,
                T_AC_bound=ac["bound"] if ac["constraint"] else None,
                lag_threshold=ac["lag_threshold"],
                kappa=kappa,
                asw_native_minimum_flag=flag,
                time_steps=grid["t_steps"],
                dx_nm=grid["dx"] * 1e9,
            )

    original = data / "output/publication"
    for case in ("reflection", "autocorrelation_constrained"):
        for seed in range(100):
            one_d("ensemble", case, original / f"statistics_{case}/seed_{seed}", seed)
    for alpha in (0, 0.001, 0.01, 0.05, 0.1, 0.15, 0.2, 0.5, 0.8, 1):
        name = "alpha_" + str(alpha).replace(".", "p")
        one_d("penalty_sweep", "penalty", original / "penalty_sweep_seed84" / name, 84)

    index = read(data / "index/short-runs.json")
    records = {(r["arm"], r["seed"]): r for r in index}
    if len(records) != 500 or len(index) != 500:
        raise ValueError("Expected five complete 100-start cohorts")
    for arm in ARMS:
        for seed in range(100):
            row = records[arm, seed]
            # ASW uses the original broadband evaluation of the saved design.
            one_d(
                "comparison",
                "asw" if arm == "park" else arm,
                data / row["raw_result"],
                seed,
                spectrum_dir=data / row["spectrum_result"],
                run_id=row["id"],
                flag=int(not row["scientific_pass"]) if arm == "park" else None,
            )

    # The 1% cutoff control is the same acquisition as alpha=0.01.
    for family, values in [
        ("alpha", [0, 0.001, 0.01, 0.05, 0.1]),
        ("cutoff", [0.005, 0.02]),
        ("bound", [0.8, 1, 1.2]),
    ]:
        for value in values:
            for seed in (29, 92, 95):
                name = f"{family}_{value}_seed_{seed}"
                run = (
                    data / "output/publication/validation/parameters/sensitivity" / name / "result"
                )
                if family == "alpha" and value == 0.01:
                    run = data / f"output/publication/comparison/penalty/seed_{seed}"
                one_d("sensitivity", family, run, seed, run_id=name)

    # Fig. 6 uses fine re-evaluations. Retain the distinct optimization-grid observations too.
    band = read(data / "output/publication/long_grating/metrics/long-grating-values.json")[
        "plotted_half_power_markers_hz"
    ]
    for arm in ("energy", "penalty", "constraint"):
        base = data / "output/publication/long_grating/optimization/jobs/long" / arm
        one_d(
            "long_optimization",
            arm,
            data / "output/publication/long_grating" / arm / "seed_84",
            84,
            run_id=arm,
        )
        fine = base / "h4_T8/attempt-0001"
        summary = fine / "validation.json"
        report = read(summary)
        evaluations = {m["variant"]: m for m in report["rows"]}
        for variant in STATES:
            add(
                "long_refined",
                arm,
                arm,
                84,
                variant,
                summary,
                fine / f"{variant}.npz",
                evaluations[variant],
                long_band=band,
                alpha=0.01 if arm == "penalty" else None,
                T_AC_bound=1 if arm == "constraint" else None,
                lag_threshold=report["settings"]["autocorrelation"]["lag_threshold"],
                time_steps=report["settings"]["grid"]["t_steps"],
                dx_nm=evaluations[variant]["dx_nm"],
            )
    one_d(
        "long_refined",
        "fit",
        data / "output/publication/long_grating/reconstruction/penalty/fit-fine/result",
        84,
        run_id="fit",
    )

    # Fig. 10 compares the two radius designs for seed 0.
    directory = data / "output/publication/photonic_crystal/spectra/data"
    for arm, case in (("energy", "energy"), ("ac", "penalty")):
        seed = 0
        name = f"seed0_{arm}"
        summary = directory / f"{name}.json"
        report = read(summary)
        add(
            "reflector_2d",
            case,
            name,
            seed,
            "radii",
            summary,
            directory / f"{name}.npz",
            report["metrics"],
            reflector=True,
            alpha=0.01 if case == "penalty" else None,
            cells_per_a=report["study"]["cells_per_a"],
            time_steps=report["adjoint"]["steps"],
        )

    if len(rows) != 1495:
        raise ValueError(f"Unexpected number of observations: {len(rows)}")
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(f"Wrote {write_runs(args.data_dir, args.output)} observations to {args.output}")
