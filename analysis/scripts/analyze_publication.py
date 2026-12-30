#!/usr/bin/env python3
"""Analyze archived publication outputs; never import or run an electromagnetic solver."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ENSEMBLES = {
    "energy": "statistics_reflection",
    "ac_constraint": "statistics_autocorrelation_constrained",
}
VARIANTS = ("pre_threshold", "thresholded")
SCALAR_KEYS = ("eta_r", "T_AC", "M_nd_percent")
SPECTRAL_KEYS = ("minimum_sampled_R", "mean_R", "fraction_below_0.80", "fraction_below_0.95")


def clip_band(x, y, lo, hi, valid=None):
    """Piecewise-linear curve including exact band edges; refuse untrusted brackets."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.ndim != 1 or x.shape != y.shape or len(x) < 2 or not np.all(np.diff(x) > 0):
        raise ValueError("Expected equal one-dimensional arrays on a strictly increasing grid")
    if not x[0] <= lo < hi <= x[-1]:
        raise ValueError("Requested band is not covered by the recorded frequency grid")
    valid = np.isfinite(y) if valid is None else np.asarray(valid, bool) & np.isfinite(y)
    first = max(0, np.searchsorted(x, lo, side="right") - 1)
    last = min(len(x) - 1, np.searchsorted(x, hi, side="left"))
    if not np.all(valid[first : last + 1]):
        raise ValueError("Requested band or its interpolation brackets contain untrusted samples")
    inside = (x > lo) & (x < hi)
    xx = np.r_[lo, x[inside], hi]
    yy = np.r_[np.interp(lo, x, y), y[inside], np.interp(hi, x, y)]
    return xx, yy


def fraction_below(x, y, threshold):
    """Exact sub-threshold length for a piecewise-linear curve, divided by bandwidth."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    a, b = y[:-1], y[1:]
    both = (a < threshold) & (b < threshold)
    crossing = (a < threshold) != (b < threshold)
    part = both.astype(float)
    # Fraction on the lower-valued side of each crossing; equality has zero measure.
    part[crossing] = (threshold - np.minimum(a, b)[crossing]) / np.abs(b - a)[crossing]
    return float(np.sum(np.diff(x) * part) / (x[-1] - x[0]))


def measured_fwhm(x, power):
    """Interpolated half-power crossings of the connected lobe containing the maximum."""
    x, power = np.asarray(x, float), np.asarray(power, float)
    if x.shape != power.shape or len(x) < 3 or not np.all(np.diff(x) > 0):
        raise ValueError("Invalid source spectrum grid")
    if not np.all(np.isfinite(power)) or np.max(power) <= 0:
        raise ValueError("Source power must be finite and nonzero")
    peak = int(np.argmax(power))
    half = power[peak] / 2
    left = peak
    while left > 0 and power[left] >= half:
        left -= 1
    right = peak
    while right < len(power) - 1 and power[right] >= half:
        right += 1
    if power[left] >= half or power[right] >= half:
        raise ValueError("Source half-power lobe is truncated")
    lo = x[left] + (half - power[left]) * (x[left + 1] - x[left]) / (power[left + 1] - power[left])
    hi = x[right - 1] + (half - power[right - 1]) * (x[right] - x[right - 1]) / (
        power[right] - power[right - 1]
    )
    return float(lo), float(hi)


def describe(values):
    a = np.asarray(values, float)
    if not len(a) or not np.all(np.isfinite(a)):
        raise ValueError("Statistics require a nonempty finite set")
    return {
        "n": len(a),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "q05": float(np.quantile(a, 0.05)),
        "q10": float(np.quantile(a, 0.10)),
        "q90": float(np.quantile(a, 0.90)),
        "q95": float(np.quantile(a, 0.95)),
        "min": float(a.min()),
        "max": float(a.max()),
    }


def paired_differences(left, right):
    """Align by seed, refusing missing pairs instead of silently dropping observations."""
    if set(left) != set(right) or not left:
        raise ValueError("Paired seed sets must be equal and nonempty")
    seeds = sorted(left)
    return seeds, np.array([right[s] - left[s] for s in seeds], float)


def paired_summary(left, right, indices):
    seeds, d = paired_differences(left, right)
    boot = d[indices].mean(axis=1)
    return {
        "n_pairs": len(seeds),
        "mean_difference": float(d.mean()),
        "median_difference": float(np.median(d)),
        "bootstrap_mean_ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
        "positive_pairs": int(np.count_nonzero(d > 0)),
        "negative_pairs": int(np.count_nonzero(d < 0)),
        "zero_pairs": int(np.count_nonzero(d == 0)),
    }


class Inputs:
    def __init__(self, root):
        self.root = root
        self.files = {}

    def path(self, relative):
        p = self.root / relative
        key = str(p.relative_to(self.root))
        if key not in self.files:
            digest = hashlib.sha256()
            with p.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            self.files[key] = {"sha256": digest.hexdigest(), "size_bytes": p.stat().st_size}
        return p

    def json(self, relative):
        return json.loads(self.path(relative).read_text())

    def config(self, relative):
        return yaml.safe_load(self.path(relative).read_text())

    def npz(self, relative, keys):
        with np.load(self.path(relative), allow_pickle=False) as data:
            return {key: data[key] for key in keys}


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, output, name):
    from scientific_notation import normalize_figure

    normalize_figure(fig)
    fig.tight_layout()
    fig.savefig(
        output / f"{name}.png", dpi=180, metadata={"Software": "publication archive analysis"}
    )
    fig.savefig(output / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def figures(output, spectra, scalar_rows, threshold_rows, auxiliary, large_spectra):
    colors = {"energy": "#0072B2", "ac_constraint": "#D55E00"}
    from scientific_notation import AC_CONSTRAINT, ETA, MAX_ETA, TAC

    labels = {"energy": MAX_ETA, "ac_constraint": AC_CONSTRAINT}
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    for col, variant in enumerate(VARIANTS):
        for row, ensemble in enumerate(ENSEMBLES):
            records = [
                v for (e, vname, _), v in spectra.items() if e == ensemble and vname == variant
            ]
            f = records[0]["f"]
            curves = np.array([v["r"] for v in records])
            for curve in curves:
                axes[row, col].plot(f / 1e12, curve, color=colors[ensemble], lw=0.35, alpha=0.12)
            axes[row, col].plot(f / 1e12, np.median(curves, axis=0), color=colors[ensemble], lw=1.5)
            axes[row, col].set(
                title=f"{labels[ensemble]}: {variant.replace('_', ' ')}",
                ylim=(0, 1.03),
                xlabel="Frequency (THz)",
                ylabel="Recorded reflectance",
            )
    save_figure(fig, output, "ensemble_spectra")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for ensemble in ENSEMBLES:
        rows = [
            r for r in scalar_rows if r["ensemble"] == ensemble and r["variant"] == "pre_threshold"
        ]
        for ax, key in zip(axes, ("eta_r", "T_AC"), strict=True):
            ax.hist(
                [r[key] for r in rows],
                bins=20,
                alpha=0.5,
                label=labels[ensemble],
                color=colors[ensemble],
            )
            ax.set(xlabel={"eta_r": ETA, "T_AC": TAC}[key], ylabel="Design count")
    axes[0].legend(fontsize=8)
    save_figure(fig, output, "scalar_distributions")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for ax, band in zip(axes, ("nominal", "measured_fwhm"), strict=True):
        for ensemble in ENSEMBLES:
            rows = [
                r
                for r in threshold_rows
                if r["ensemble"] == ensemble
                and r["variant"] == "pre_threshold"
                and r["band"] == band
            ]
            thresholds = sorted({r["threshold"] for r in rows})
            values = np.array(
                [[r["bandwidth_fraction"] for r in rows if r["threshold"] == t] for t in thresholds]
            )
            ax.plot(thresholds, values.mean(axis=1), label=labels[ensemble], color=colors[ensemble])
            ax.fill_between(
                thresholds,
                np.quantile(values, 0.1, axis=1),
                np.quantile(values, 0.9, axis=1),
                alpha=0.15,
                color=colors[ensemble],
            )
        ax.set(
            title=band.replace("_", " "),
            xlabel="Reflectance threshold",
            ylabel="Fraction of bandwidth below threshold",
            ylim=(0, 1),
        )
    axes[0].legend(fontsize=8)
    save_figure(fig, output, "threshold_curves")
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    for ensemble in ENSEMBLES:
        record = spectra[ensemble, "pre_threshold", 84]
        ax.plot(record["f"] / 1e12, record["r"], label=labels[ensemble], color=colors[ensemble])
    ax.set(
        xlabel="Frequency (THz)",
        ylabel="Recorded reflectance",
        title="Published example: seed 84",
        ylim=(0, 1.03),
    )
    ax.legend(fontsize=8)
    save_figure(fig, output, "seed84_spectra")
    penalty = [
        r
        for r in auxiliary
        if r["group"] == "penalty_sweep_seed84" and r["variant"] == "pre_threshold"
    ]
    if penalty:
        fig, ax = plt.subplots(figsize=(6, 4))
        penalty.sort(key=lambda r: r["alpha"])
        ax.plot([r["T_AC"] for r in penalty], [r["eta_r"] for r in penalty], "o-")
        for r in penalty:
            ax.annotate(str(r["alpha"]), (r["T_AC"], r["eta_r"]), fontsize=7)
        ax.set(
            xlabel=TAC,
            ylabel=ETA,
            title="Archived penalty sweep, seed 84",
        )
        save_figure(fig, output, "penalty_tradeoff")
    if large_spectra:
        fig, ax = plt.subplots(figsize=(6.5, 3.5))
        for label, (f, r) in large_spectra.items():
            ax.plot(f / 1e12, r, label=label, lw=1.2)
        ax.set(
            xlabel="Frequency (THz)",
            ylabel="Recorded reflectance",
            ylim=(0, 1.03),
            title="Archived long grating and geometric reconstruction",
        )
        ax.legend(fontsize=8)
        save_figure(fig, output, "long_grating_reconstruction")


def check_publication_table(scalar_rows, stats, table_path=None):
    """Read S1's rounded values; best/worst columns select designs by thresholded eta."""
    table = (
        table_path
        if table_path is not None
        else Path(__file__).resolve().parents[1] / "original-table-rows.tex"
    )
    source = table.read_text()
    numeric = []
    for line in source.split("\\end{tabular}", 1)[0].splitlines():
        if line.startswith(" & $"):
            fields = line.split("&")[2:]
            numeric.append([float(x.replace("\\\\", "").strip()) for x in fields])
    if len(numeric) != 6:
        raise ValueError("Unexpected publication Table S1 layout; update the explicit table audit")
    checks = []
    for i, ensemble in enumerate(ENSEMBLES):
        rows = [r for r in scalar_rows if r["ensemble"] == ensemble]
        thresholded = [r for r in rows if r["variant"] == "thresholded"]
        best = max(thresholded, key=lambda r: r["eta_r"])["seed"]
        worst = min(thresholded, key=lambda r: r["eta_r"])["seed"]
        for j, key in enumerate(SCALAR_KEYS):
            expected = numeric[3 * i + j]
            actual = [
                stats[f"{ensemble}/{variant}/scalar/{key}"][stat]
                for stat in ("mean", "median")
                for variant in VARIANTS
            ]
            actual += [
                next(r[key] for r in rows if r["seed"] == seed and r["variant"] == variant)
                for seed in (best, worst)
                for variant in VARIANTS
            ]
            checks.append(
                {
                    "ensemble": ensemble,
                    "metric": key,
                    "reported_values": expected,
                    "recomputed_values": actual,
                    "matches_reported_four_decimal_rounding": bool(
                        np.all(np.abs(np.array(actual) - expected) <= 5.01e-5)
                    ),
                    "best_thresholded_eta_seed": best,
                    "worst_thresholded_eta_seed": worst,
                }
            )
    return {
        "source": str(table_path) if table_path is not None else "original-table-rows.tex",
        "sha256": hashlib.sha256(table.read_bytes()).hexdigest(),
        "column_order": [
            "mean_pre",
            "mean_thresholded",
            "median_pre",
            "median_thresholded",
            "best_pre",
            "best_thresholded",
            "worst_pre",
            "worst_thresholded",
        ],
        "selection_note": "Best/worst columns match designs selected by thresholded eta_r, not independent extrema of each metric or variant.",
        "checks": checks,
    }


def analyze(args):
    root = args.data_root.resolve()
    output = args.output_dir.resolve()
    if output == root or output.is_relative_to(root):
        raise ValueError("Output must be outside the read-only publication input tree")
    output.mkdir(parents=True, exist_ok=True)
    inputs = Inputs(root)
    expected = set(range(100))
    for name in ENSEMBLES.values():
        observed = {
            int(p.name.removeprefix("seed_")) for p in (root / name).glob("seed_*") if p.is_dir()
        }
        if observed != expected:
            raise ValueError(f"{name}: require all 100 seeds 0..99, found {sorted(observed)}")
    cfg0 = inputs.config(Path(ENSEMBLES["energy"]) / "seed_0/run.yaml")
    f0 = float(cfg0["derived"]["source_f0_hz"])
    first = inputs.npz(
        Path(ENSEMBLES["energy"]) / "seed_0/pre_threshold/reflectance_frequency.npz",
        ["incident_monitor_frequency_hz", "incident_monitor_fft_power"],
    )
    source_f = first["incident_monitor_frequency_hz"]
    source_p = first["incident_monitor_fft_power"]
    bands = {
        "nominal": (f0 * (1 - args.nominal_half_fraction), f0 * (1 + args.nominal_half_fraction)),
        "measured_fwhm": measured_fwhm(source_f, source_p),
    }
    scalar_rows, spectral_rows, threshold_rows, spectra = [], [], [], {}
    settings, signal_checks, config_mismatches = {}, [], []
    for ensemble, directory in ENSEMBLES.items():
        for seed in range(100):
            base = Path(directory) / f"seed_{seed}"
            summary = inputs.json(base / "summary.json")
            cfg = inputs.config(base / "run.yaml")
            for key in ("grid", "source", "materials", "geometry"):
                if cfg["config"][key] != cfg0["config"][key]:
                    config_mismatches.append(f"{base}: {key}")
            settings[str(base)] = {
                "config": cfg["config"],
                "derived": cfg.get("derived", {}),
                "git": cfg.get("git", {}),
                "stop_reason": summary.get("convergence", {}).get("stop_reason"),
            }
            for variant in VARIANTS:
                metric = summary["evaluations"][variant]["metrics"]
                scalar_rows.append(
                    {
                        "ensemble": ensemble,
                        "seed": seed,
                        "variant": variant,
                        **{key: metric[key] for key in SCALAR_KEYS},
                    }
                )
                data = inputs.npz(
                    base / variant / "reflectance_frequency.npz",
                    [
                        "frequency_hz",
                        "reflectance_f",
                        "trusted_incident_mask",
                        "incident_monitor_frequency_hz",
                        "incident_monitor_fft_power",
                        "metadata_json",
                    ],
                )
                if not np.array_equal(
                    data["incident_monitor_frequency_hz"], source_f
                ) or not np.allclose(
                    data["incident_monitor_fft_power"], source_p, rtol=1e-12, atol=0
                ):
                    raise ValueError(
                        f"{base}/{variant}: incident source differs; common FWHM is not justified"
                    )
                f, r, trusted = (
                    data["frequency_hz"],
                    data["reflectance_f"],
                    data["trusted_incident_mask"].astype(bool),
                )
                keep = (
                    trusted
                    & (f >= bands["nominal"][0] - 0.025 * f0)
                    & (f <= bands["nominal"][1] + 0.025 * f0)
                )
                spectra[ensemble, variant, seed] = {"f": f[keep], "r": r[keep]}
                for band, (lo, hi) in bands.items():
                    xx, yy = clip_band(f, r, lo, hi, trusted)
                    samples = r[(f >= lo) & (f <= hi) & trusted]
                    if not len(samples):
                        raise ValueError("No recorded in-band spectral samples")
                    spectral_rows.append(
                        {
                            "ensemble": ensemble,
                            "seed": seed,
                            "variant": variant,
                            "band": band,
                            "minimum_sampled_R": float(samples.min()),
                            "mean_R": float(np.trapezoid(yy, xx) / (hi - lo)),
                            "fraction_below_0.80": fraction_below(xx, yy, 0.8),
                            "fraction_below_0.95": fraction_below(xx, yy, 0.95),
                            "frequency_spacing_hz": float(np.median(np.diff(f))),
                            "recorded_in_band_samples": len(samples),
                            "interpolated_edge_min_R": float(min(yy[0], yy[-1])),
                            "minimum_incident_relative_power": float(
                                np.min(np.interp(xx, source_f, source_p / source_p.max()))
                            ),
                        }
                    )
                    for threshold in np.linspace(0, 1, 101):
                        threshold_rows.append(
                            {
                                "ensemble": ensemble,
                                "seed": seed,
                                "variant": variant,
                                "band": band,
                                "threshold": float(threshold),
                                "bandwidth_fraction": fraction_below(xx, yy, threshold),
                            }
                        )
                if seed == 84:
                    trace = inputs.npz(
                        base / variant / "reflectance_time.npz",
                        ["t_fs", "incident_signal", "reflected_signal"],
                    )
                    ratio = np.trapezoid(
                        trace["reflected_signal"] ** 2, trace["t_fs"]
                    ) / np.trapezoid(trace["incident_signal"] ** 2, trace["t_fs"])
                    signal_checks.append(
                        {
                            "run": str(base),
                            "variant": variant,
                            "eta_from_saved_traces": float(ratio),
                            "archived_eta_r": metric["eta_r"],
                            "absolute_difference": float(abs(ratio - metric["eta_r"])),
                        }
                    )
    if config_mismatches:
        raise ValueError(f"Ensemble physical settings differ: {config_mismatches}")
    for seed in range(100):
        initial = [
            inputs.npz(Path(d) / f"seed_{seed}/setup_initial.npz", ["rho_full"])["rho_full"]
            for d in ENSEMBLES.values()
        ]
        if not np.array_equal(*initial):
            raise ValueError(f"Seed {seed}: initial densities are not exactly paired")
    indices = np.random.default_rng(args.bootstrap_seed).integers(
        0, 100, size=(args.bootstrap_samples, 100)
    )
    stats, paired, statistics_rows, paired_rows = {}, {}, [], []
    for variant in VARIANTS:
        for band, rows, keys in [("scalar", scalar_rows, SCALAR_KEYS)] + [
            (b, spectral_rows, SPECTRAL_KEYS) for b in bands
        ]:
            for key in keys:
                maps = {}
                for ensemble in ENSEMBLES:
                    selected = [
                        r
                        for r in rows
                        if r["ensemble"] == ensemble
                        and r["variant"] == variant
                        and (band == "scalar" or r["band"] == band)
                    ]
                    maps[ensemble] = {r["seed"]: r[key] for r in selected}
                    name = f"{ensemble}/{variant}/{band}/{key}"
                    stats[name] = describe(list(maps[ensemble].values()))
                    statistics_rows.append(
                        {
                            "ensemble": ensemble,
                            "variant": variant,
                            "band": band,
                            "metric": key,
                            **stats[name],
                        }
                    )
                name = f"{variant}/{band}/{key}"
                paired[name] = paired_summary(maps["energy"], maps["ac_constraint"], indices)
                p = paired[name]
                paired_rows.append(
                    {
                        "variant": variant,
                        "band": band,
                        "metric": key,
                        **{k: v for k, v in p.items() if k != "bootstrap_mean_ci95"},
                        "ci95_lo": p["bootstrap_mean_ci95"][0],
                        "ci95_hi": p["bootstrap_mean_ci95"][1],
                    }
                )
    binarization = []
    for ensemble in ENSEMBLES:
        for key in SCALAR_KEYS:
            before, after = [
                {
                    r["seed"]: r[key]
                    for r in scalar_rows
                    if r["ensemble"] == ensemble and r["variant"] == v
                }
                for v in VARIANTS
            ]
            _, differences = paired_differences(before, after)
            binarization.append(
                {
                    "ensemble": ensemble,
                    "metric": key,
                    "median_absolute_change": float(np.median(np.abs(differences))),
                    "max_absolute_change": float(np.max(np.abs(differences))),
                }
            )
    auxiliary, inventory, unmatched_long_controls, large_spectra = [], [], [], {}
    for summary_path in sorted(root.rglob("summary.json")):
        rel = summary_path.relative_to(root)
        if rel.parts[0] in ENSEMBLES.values():
            continue
        summary = inputs.json(rel)
        cfg = (
            inputs.config(rel.parent / "run.yaml")
            if (summary_path.parent / "run.yaml").exists()
            else {}
        )
        conf = cfg.get("config", {})
        alpha = conf.get("autocorrelation", {}).get("penalty_alpha")
        entry = {
            "run": str(rel.parent),
            "run_type": summary.get("run_type"),
            "objective": conf.get("objective"),
            "autocorrelation": conf.get("autocorrelation"),
            "grid": conf.get("grid"),
            "geometry": conf.get("geometry"),
            "git": cfg.get("git"),
            "variants": list(summary.get("evaluations", {})),
        }
        inventory.append(entry)
        for variant, ev in summary.get("evaluations", {}).items():
            m = ev["metrics"]
            auxiliary.append(
                {
                    "group": rel.parts[0],
                    "run": str(rel.parent),
                    "variant": variant,
                    "alpha": alpha,
                    **{k: m.get(k) for k in SCALAR_KEYS},
                }
            )
        ac = conf.get("autocorrelation", {})
        mode = conf.get("objective", {}).get("mode")
        energy_only = not ac.get("constraint", False) and (
            mode == "eta_r" or (mode == "eta_r_t_ac_penalty" and alpha == 0)
        )
        if (
            summary.get("run_type") == "optimization"
            and conf.get("grid", {}).get("n", 0) > 1000
            and energy_only
        ):
            unmatched_long_controls.append(str(rel.parent))
        if str(rel.parent) in ("g_fit_seed14", "g_fit_seed14_reconstructed"):
            variant = (
                "thresholded"
                if "thresholded" in summary["evaluations"]
                else next(iter(summary["evaluations"]))
            )
            data = inputs.npz(
                rel.parent / variant / "reflectance_frequency.npz",
                ["frequency_hz", "reflectance_f", "trusted_incident_mask"],
            )
            f, r = data["frequency_hz"], data["reflectance_f"]
            keep = data["trusted_incident_mask"].astype(bool) & (f >= f0 * 0.8) & (f <= f0 * 1.2)
            large_spectra[
                "Optimized parent"
                if str(rel.parent) == "g_fit_seed14"
                else "Geometric reconstruction"
            ] = (f[keep], r[keep])
    # "Absent" is limited to this archive inventory, never a claim about other storage.
    result = {
        "schema_version": 1,
        "evidence_type": "postprocessing of archived outputs; no new FDTD or optimization",
        "settings": {
            "bootstrap_seed": args.bootstrap_seed,
            "bootstrap_samples": args.bootstrap_samples,
            "bootstrap": "paired percentile bootstrap of mean differences; AC constraint minus energy only",
            "nominal_half_fraction": args.nominal_half_fraction,
            "f0_hz": f0,
            "record_duration_s": cfg0["derived"]["simulation_time_s"],
            "recorded_frequency_spacing_hz": float(np.median(np.diff(source_f))),
            "spatial_step_m": cfg0["config"]["grid"]["dx"],
            "analysis_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "band_edges_hz": {k: list(v) for k, v in bands.items()},
            "thresholds": [0.8, 0.95],
            "seed_count": 100,
            "minimum_definition": "minimum of recorded trusted samples inside the band; not a continuous-frequency bound",
            "bandwidth_definition": "piecewise-linear reflectance, exact edge clipping and threshold-crossing lengths",
            "source_band_definition": "connected half-power lobe of measured empty-domain incident-monitor spectrum, interpolated crossings",
            "trusted_support": "archived trusted_incident_mask; all interpolation brackets must be trusted",
            "versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "matplotlib": matplotlib.__version__,
            },
        },
        "statistics": stats,
        "paired": paired,
        "saved_trace_energy_checks": signal_checks,
        "binarization_changes": binarization,
        "publication_table_check": check_publication_table(
            scalar_rows, stats, getattr(args, "table_rows", None)
        ),
        "auxiliary_inventory": inventory,
        "long_energy_only_optimization_candidates": unmatched_long_controls,
        "limitations": [
            "Saved spectra do not establish time or mesh convergence, or resolve features narrower than the finite record.",
            "Bootstrap intervals describe this paired initial-density ensemble; they are not universal performance guarantees.",
            "Fractions integrate a linear model between recorded bins; interpolation does not create spectral resolution.",
            "No directly matched long-grating energy-only control identified in the supplied archive."
            if not unmatched_long_controls
            else "Long control candidates require configuration matching.",
        ],
    }
    write_csv(output / "scalars.csv", scalar_rows)
    write_csv(output / "spectral_metrics.csv", spectral_rows)
    write_csv(output / "threshold_curves.csv", threshold_rows)
    write_csv(output / "statistics.csv", statistics_rows)
    write_csv(output / "paired_statistics.csv", paired_rows)
    write_csv(output / "auxiliary_metrics.csv", auxiliary)
    write_csv(output / "binarization_changes.csv", binarization)
    (output / "summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    (output / "input_manifest.json").write_text(
        json.dumps(
            {"files": inputs.files, "run_settings": settings},
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    )
    if args.plots:
        figures(output, spectra, scalar_rows, threshold_rows, auxiliary, large_spectra)
        dossier(output, result)
    print(
        json.dumps(
            {
                "output": str(output),
                "paired_seeds": 100,
                "band_edges_thz": {k: [v / 1e12 for v in edge] for k, edge in bands.items()},
                "paired_energy_difference": paired["pre_threshold/scalar/eta_r"],
                "paired_measured_fwhm_minimum_difference": paired[
                    "pre_threshold/measured_fwhm/minimum_sampled_R"
                ],
                "paired_nominal_minimum_difference": paired[
                    "pre_threshold/nominal/minimum_sampled_R"
                ],
            },
            indent=2,
        )
    )


def dossier(output, result):
    stats, paired = result["statistics"], result["paired"]
    lines = [
        r"% Generated by scripts/analyze_publication.py; archived-data evidence only.",
        r"\noindent All 100 initial densities are paired and were verified identical between ensembles. The following values reanalyse saved outputs; no new FDTD or optimization was run.",
        r"\begin{center}\small\begin{tabular}{lrrr}\hline",
        r"Pre-threshold metric & $\max\eta_{\mathrm r}$ & +$\mathcal{T}_{\mathrm{AC}}$ constr. & Paired mean difference\\\hline",
    ]
    for band, key, label in [
        ("scalar", "eta_r", r"Mean $\eta_{\mathrm{r}}$"),
        ("scalar", "T_AC", r"Mean $\mathcal{T}_{\mathrm{AC}}$"),
        ("nominal", "minimum_sampled_R", r"Mean sampled $R_{\min}$"),
        ("nominal", "fraction_below_0.80", r"Mean fraction $R<0.8$"),
        ("nominal", "fraction_below_0.95", r"Mean fraction $R<0.95$"),
    ]:
        a, b = [stats[f"{e}/pre_threshold/{band}/{key}"]["mean"] for e in ENSEMBLES]
        d = paired[f"pre_threshold/{band}/{key}"]
        lines.append(f"{label} & {a:.5f} & {b:.5f} & {d['mean_difference']:+.5f} " + r"\\")
    lines.extend([r"\hline\end{tabular}\end{center}"])
    for band in ("nominal", "measured_fwhm"):
        lo, hi = result["settings"]["band_edges_hz"][band]
        d = paired[f"pre_threshold/{band}/minimum_sampled_R"]
        lines.append(
            f"\\noindent {band.replace('_', ' ').capitalize()} band: {lo / 1e12:.3f}--{hi / 1e12:.3f} THz. "
            f"The mean paired change in sampled minimum reflectance is {d['mean_difference']:+.5f}, "
            f"with paired-bootstrap 95\\% interval [{d['bootstrap_mean_ci95'][0]:+.5f}, {d['bootstrap_mean_ci95'][1]:+.5f}].\\par"
        )
    d = paired["pre_threshold/scalar/eta_r"]
    lines.append(
        f"\\noindent The mean reflected-energy difference has bootstrap 95\\% interval [{d['bootstrap_mean_ci95'][0]:+.5f}, {d['bootstrap_mean_ci95'][1]:+.5f}]. "
        r"Similar medians alone do not establish absence of a performance tradeoff.\par"
    )
    lines.append(
        r"\noindent Minimum reflectance is sampled, not a guaranteed continuous-band minimum. Bandwidth fractions use linear interpolation between saved bins and exactly clipped band edges. Neither interpolation nor bootstrap resolves missing narrow resonances or certifies time/grid convergence. Full pre-threshold and thresholded results, both band definitions, threshold curves, paired confidence intervals, and input hashes are retained in the analysis CSV/JSON outputs.\par"
    )
    if not result["long_energy_only_optimization_candidates"]:
        lines.append(
            r"\noindent Archive inventory: a matched energy-only optimization for the long-grating example was not found; periodic/chirped reference evaluations are not that control.\par"
        )
    (output / "dossier-results.tex").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Extracted output/publication directory (read only)",
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Generated files, outside the input tree"
    )
    parser.add_argument(
        "--table-rows",
        type=Path,
        help="Optional numeric rows of original Table S1 for an offline restore",
    )
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument(
        "--nominal-half-fraction",
        type=float,
        default=0.175,
        help="Nominal half-bandwidth / f0; default .175",
    )
    parser.add_argument("--plots", action="store_true", help="Also generate diagnostic plots")
    args = parser.parse_args()
    if args.bootstrap_samples < 1 or not 0 < args.nominal_half_fraction < 1:
        parser.error("Require positive bootstrap samples and a nominal half-fraction in (0, 1)")
    analyze(args)


if __name__ == "__main__":
    main()
