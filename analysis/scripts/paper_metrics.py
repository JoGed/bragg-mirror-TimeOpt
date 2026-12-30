"""Generate the repository tables from the saved designs and the numerical analysis."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from run_table import STATES, write_runs

PRE, BINARY = STATES
ETA, TAC, MND = "eta_r", "T_AC", "M_nd_percent"
SCALARS = (ETA, TAC, MND)
SPECTRAL = (ETA, TAC, "minimum_sampled_R", "fraction_below_0p8", "fraction_below_0p95")
CASES = ("reflection", "autocorrelation_constrained")
LABELS = {
    "reflection": r"$\max\eta_{\mathrm r}$",
    "autocorrelation_constrained": "AC constraint",
    "energy": r"$\max\eta_{\mathrm r}$",
    "constraint": "AC constraint",
    "penalty": "AC penalty",
    "fit": r"$G(x)$ reconstruction",
    "derivative": "Derivative penalty",
    "asw": "ASW",
    ETA: r"$\eta_{\mathrm r}$",
    TAC: r"$\mathcal T_{\mathrm{AC}}$",
    MND: r"$M_{\mathrm{nd}}$ (%)",
    "minimum_sampled_R": r"$R_{\min}$",
    "fraction_below_0p8": r"$F_{R<0.8}$",
    "fraction_below_0p95": r"$F_{R<0.95}$",
}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def summarize(runs, results):
    """Keep the original column names and the selection rule for paired designs."""
    rows = []

    def store(group, case, variant, statistic, metric, value, selection, fmt=".4f", unit="1"):
        if not np.isfinite(value):
            raise ValueError(f"Invalid {metric} for {group}/{case}")
        rows.append(
            {
                "result_group": group,
                "case": case,
                "variant": variant,
                "statistic": statistic,
                "metric": metric,
                "value": float(value),
                "unit": "%" if metric == MND else unit,
                "selection": selection,
                "paper_display": format(value, fmt),
            }
        )

    def cohort(group, case, variant):
        return {
            int(r["seed"]): r
            for r in runs
            if r["result_group"] == group and r["case"] == case and r["variant"] == variant
        }

    for case in CASES:
        paired = {state: cohort("ensemble", case, state) for state in STATES}
        if any(set(c) != set(range(100)) for c in paired.values()):
            raise ValueError("Incomplete paired ensemble")
        ranks = sorted(range(100), key=lambda seed: float(paired[BINARY][seed][ETA]))
        for variant, sample in paired.items():
            for metric in SCALARS:
                x = [float(sample[s][metric]) for s in range(100)]
                for name, func in (("mean", np.mean), ("median", np.median)):
                    store(
                        "ensemble",
                        case,
                        variant,
                        name,
                        metric,
                        func(x),
                        "statistic evaluated independently across all seeds",
                    )
                for name, s in (("best", ranks[-1]), ("worst", ranks[0])):
                    store(
                        "ensemble",
                        case,
                        variant,
                        name,
                        metric,
                        x[s],
                        f"seed {s} selected by thresholded eta_r",
                    )
        for metric in (ETA, TAC):
            changes = [
                abs(float(paired[BINARY][s][metric]) - float(paired[PRE][s][metric]))
                for s in range(100)
            ]
            for name, func in (("median_abs", np.median), ("max_abs", np.max)):
                store(
                    "threshold_change",
                    case,
                    "thresholded_minus_pre_threshold",
                    name,
                    metric,
                    func(changes),
                    "paired absolute within-seed change after thresholding at 0.5",
                    ".2e",
                )

    for group in ("ensemble", "penalty_sweep"):
        for r in runs:
            if r["result_group"] == group and r["variant"] == PRE and r["seed"] == "84":
                sweep = group == "penalty_sweep"
                case = f"alpha={float(r['alpha']):g}" if sweep else r["case"]
                for metric in SCALARS:
                    store(
                        "penalty_sweep" if sweep else "seed84",
                        case,
                        PRE,
                        "value",
                        metric,
                        float(r[metric]),
                        "seed 84 pre-threshold evaluation",
                    )

    evidence = json.loads((results / "evidence/evidence.json").read_text())
    for case, arm in zip(CASES, ("energy", "ac_constraint"), strict=True):
        sample = cohort("ensemble", case, PRE)
        for metric in SPECTRAL[2:]:
            value = np.median([float(r[metric]) for r in sample.values()])
            key = metric.replace("0p8", "0.80").replace("0p95", "0.95")
            ref = evidence["short_grating"]["original"][arm]["median"][key]
            np.testing.assert_allclose(value, ref, rtol=1e-12, atol=1e-14)
            store(
                "original_spectra",
                case,
                PRE,
                "median",
                metric,
                value,
                "100 starts, measured half-power band",
            )

    fit = json.loads((results / "fig6-values/long-grating-values.json").read_text())["values"]
    for case in ("energy", "penalty", "fit"):
        run = cohort("long_refined", case, BINARY)[84]
        for metric, suffix in zip(SPECTRAL, ("Eta", "Tac", "HalfMin", "F80", "F95"), strict=True):
            value = fit[case.title() + suffix]
            np.testing.assert_allclose(value, float(run[metric]), rtol=1e-12, atol=1e-14)
            store(
                "long_grating",
                case,
                BINARY,
                "value",
                metric,
                value,
                "seed 84, 2.5 nm, 6400000 steps, measured half-power band",
            )
    for metric, unit, fmt in (
        ("AOne", "rad/um", ".2f"),
        ("ATwo", "rad/um", ".2f"),
        ("Duty", "1", ".4f"),
        ("Phase", "rad", ".4f"),
    ):
        store(
            "long_grating",
            "fit",
            BINARY,
            "value",
            metric,
            fit[metric],
            "seed 84, linear fit on 10 nm grid",
            fmt,
            unit,
        )

    for stat, func in (("mean", np.mean), ("median", np.median)):
        for row in read_csv(results / f"comparison/{stat}s.csv"):
            if row["band"] != "measured_fwhm" or row["variant"] != PRE:
                continue
            case = "asw" if row["arm"] == "park" else row["arm"]
            sample = cohort("comparison", case, PRE)
            for metric in SPECTRAL:
                value = float(row[metric])
                np.testing.assert_allclose(
                    value,
                    func([float(sample[i][metric]) for i in range(100)]),
                    rtol=1e-12,
                    atol=1e-14,
                )
                store(
                    "comparison",
                    case,
                    PRE,
                    stat,
                    metric,
                    value,
                    "100 starts, 460 MMA updates, measured half-power band",
                )

    for case, arm in (("energy", "energy"), ("penalty", "ac")):
        sample = cohort("reflector_2d", case, "radii")[0]
        for metric in (*SPECTRAL[:3], "frequency_at_minimum"):
            value = evidence["photonic_crystal"][arm][metric]
            if metric in sample:
                np.testing.assert_allclose(value, float(sample[metric]), rtol=1e-12, atol=1e-14)
            store(
                "reflector_2d",
                case,
                "radii",
                "value",
                metric,
                value,
                "seed 0, 48 cells per period, target interval 0.26 to 0.40",
                ".6f" if metric == "frequency_at_minimum" else ".4f",
                "f*a/c0" if metric == "frequency_at_minimum" else "1",
            )

    for family, key in (
        ("penalty_weights", "alpha"),
        ("penalty", "cutoff"),
        ("constraint", "bound"),
    ):
        for record in evidence["sensitivity"][family]:
            case = f"{key}={record[key]:g}"
            store(
                "sensitivity",
                case,
                PRE,
                "value",
                "tau_min",
                record["tau_min_fs"],
                "incident pulse",
                ".3f",
                "fs",
            )
            for variant in STATES:
                for metric in (ETA, TAC):
                    store(
                        "sensitivity",
                        case,
                        variant,
                        "mean",
                        metric,
                        record["states"][variant][metric]["mean"],
                        "seeds 29, 92 and 95",
                    )
    for dx, t, r in evidence["long_grating"][
        "energy_only_nominal_band_rows_dx_nm_duration_ps_minimum_R"
    ]:
        case = f"dx={dx:g}nm,T={t:.3f}ps"
        store(
            "discretization",
            case,
            BINARY,
            "value",
            "minimum_sampled_R",
            r,
            "long grating, seed 84, max eta_r, nominal band",
            ".7f",
        )
    for case, t in evidence["timings"]["mean_seconds"].items():
        store(
            "timing",
            case,
            "optimization",
            "mean",
            "wall_time",
            t,
            "ten matched starts, 460 MMA updates",
            ".1f",
            "s",
        )
    for metric, error in evidence["gradients"]["relative_l2_errors"].items():
        store(
            "gradient",
            "seed84",
            BINARY,
            "relative_L2_error",
            metric,
            error,
            "360 components, one-sided differences, absolute step 0.001",
            ".2e",
        )
    return rows


def tables(rows):
    """Use one set of rounded entries for the Markdown and LaTeX tables."""
    lookup = {
        (r["result_group"], r["case"], r["variant"], r["statistic"], r["metric"]): r[
            "paper_display"
        ]
        for r in rows
    }
    if len(lookup) != len(rows):
        raise ValueError("Duplicate scalar metric")

    def get(group, case, metric, variant=PRE, stat="value"):
        return lookup[group, case, variant, stat, metric]

    def values(group, case, metrics, variant=PRE, stat="value"):
        return [get(group, case, m, variant, stat) for m in metrics]

    def labels(metrics):
        return [LABELS[m] for m in metrics]

    data = {}

    def table(key, title, header, body):
        data[key] = (title, header, list(body))

    table(
        "ensemble",
        "Ensemble statistics (Fig. 4)",
        ["Formulation", "Metric"]
        + [
            f"{stat} ({variant})"
            for stat in ("Mean", "Median", "Best", "Worst")
            for variant in ("pre", "binary")
        ],
        (
            [LABELS[c], LABELS[m]]
            + [
                get("ensemble", c, m, state, stat)
                for stat in ("mean", "median", "best", "worst")
                for state in STATES
            ]
            for c in CASES
            for m in SCALARS
        ),
    )
    table(
        "change",
        "Paired absolute changes on binarization",
        ["Formulation"]
        + [f"{s} change in {LABELS[m]}" for m in (ETA, TAC) for s in ("Median", "Max.")],
        (
            [LABELS[c]]
            + [
                get("threshold_change", c, m, "thresholded_minus_pre_threshold", s)
                for m in (ETA, TAC)
                for s in ("median_abs", "max_abs")
            ]
            for c in CASES
        ),
    )
    table(
        "seed",
        "Seed 84 before binarization (Fig. 4a)",
        ["Formulation", *labels(SCALARS)],
        ([LABELS[c], *values("seed84", c, SCALARS)] for c in CASES),
    )
    alphas = [
        r["case"] for r in rows if r["result_group"] == "penalty_sweep" and r["metric"] == ETA
    ]
    table(
        "sweep",
        "AC penalty before binarization, seed 84 (Fig. 5)",
        [r"$\alpha$", *labels(SCALARS)],
        ([c.split("=")[1], *values("penalty_sweep", c, SCALARS)] for c in alphas),
    )
    table(
        "long",
        "Binarized long grating, seed 84 (Fig. 6)",
        ["Design", *labels(SPECTRAL)],
        (
            [LABELS[c], *values("long_grating", c, SPECTRAL, BINARY)]
            for c in ("energy", "penalty", "fit")
        ),
    )
    table(
        "fit",
        "Linear fit on the 10 nm grid",
        [r"$a_1$ (rad/µm)", r"$a_2$ (rad/µm)", "Duty cycle", "Phase (rad)"],
        [values("long_grating", "fit", ("AOne", "ATwo", "Duty", "Phase"), BINARY)],
    )
    table(
        "original",
        "Medians before binarization for the two ensembles in Fig. 4",
        ["Formulation", *labels(SPECTRAL)],
        (
            [
                LABELS[c],
                *values("ensemble", c, (ETA, TAC), PRE, "median"),
                *values("original_spectra", c, SPECTRAL[2:], PRE, "median"),
            ]
            for c in CASES
        ),
    )
    table(
        "comparison",
        "Five formulations before binarization (Figs. 8 and 9)",
        ["Formulation", "Statistic", *labels(SPECTRAL)],
        (
            [LABELS[c], s.title(), *values("comparison", c, SPECTRAL, PRE, s)]
            for s in ("mean", "median")
            for c in ("energy", "constraint", "penalty", "derivative", "asw")
        ),
    )
    table(
        "crystal",
        "Photonic-crystal reflector, seed 0 (Fig. 10)",
        ["Formulation", *labels(SPECTRAL[:3]), r"$fa/c_0$ at minimum"],
        (
            [
                LABELS[c],
                *values("reflector_2d", c, (*SPECTRAL[:3], "frequency_at_minimum"), "radii"),
            ]
            for c in ("energy", "penalty")
        ),
    )
    cases = [r["case"] for r in rows if r["metric"] == "tau_min"]
    table(
        "sensitivity",
        "Mean values for seeds 29, 92 and 95",
        ["Parameter", "Value", r"$\tau_{\min}$ (fs)"]
        + [f"{LABELS[m]} {v}" for v in ("pre", "binary") for m in (ETA, TAC)],
        (
            [
                {"alpha": r"$\alpha$", "cutoff": "Cutoff", "bound": "AC bound"}[key],
                value,
                get("sensitivity", c, "tau_min"),
            ]
            + [get("sensitivity", c, m, v, "mean") for v in STATES for m in (ETA, TAC)]
            for c in cases
            for key, value in [c.split("=")]
        ),
    )
    table(
        "duration",
        "Long grating, nominal band",
        [r"$\Delta x$ (nm)", "Duration (ps)", LABELS[SPECTRAL[2]]],
        (
            [r["case"].split("nm")[0][3:], r["case"].split("T=")[1][:-2], r["paper_display"]]
            for r in rows
            if r["result_group"] == "discretization"
        ),
    )
    table(
        "timing",
        "Mean run time for ten starts",
        ["Formulation", "Time (s)"],
        (
            [
                LABELS["energy" if c == "energy_no_ac" else c],
                get("timing", c, "wall_time", "optimization", "mean"),
            ]
            for c in ("energy_no_ac", "penalty", "constraint")
        ),
    )
    table(
        "gradient",
        "Gradient check of the binarized AC-constrained grating, seed 84",
        ["Metric", r"Relative $L_2$ error"],
        (
            [LABELS[m], get("gradient", "seed84", m, BINARY, "relative_L2_error")]
            for m in (ETA, TAC)
        ),
    )
    return data


def write_tables(rows, out):
    with (out / "paper_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    def texcell(value):
        if "e-" in value:
            mantissa, power = value.split("e-")
            if mantissa.replace(".", "").isdigit():
                return rf"${mantissa}\times 10^{{-{int(power)}}}$"
        return value.replace("%", r"\%").replace("µ", r"$\mu$")

    tex = Path(__file__).with_name("metric_tables.tex").read_text(encoding="utf-8")
    md = [
        "# Scalar results",
        "",
        "[PDF](paper_metrics.pdf) · [Summary](paper_metrics.csv) · [Individual runs](run_metrics.csv)",
        "",
        (
            "The 1D spectra use the half-maximum interval of the incident power spectrum unless indicated otherwise. "
            "The minimum is the lowest sampled reflectance in this interval. The band fractions use linear interpolation at the crossings. "
            "The reflected energy fraction and the AC metric use the full time record."
        ),
        "",
    ]
    for key, (title, header, body) in tables(rows).items():
        md.extend([f"## {title}", ""])
        lines = []
        for i, row in enumerate([header, ["---"] * len(header), *body]):
            if len(row) != len(header):
                raise ValueError(key)
            md.append("| " + " | ".join(row) + " |")
            if i >= 2:
                if i - 2 in {"ensemble": [3], "comparison": [5], "sensitivity": [5, 8]}.get(
                    key, []
                ):
                    lines.append(r"\midrule")
                if key == "ensemble" and (i - 2) % 3:
                    row = ["", *row[1:]]
                lines.append(" & ".join(map(texcell, row)) + r" \\")
        md.append("")
        marker = f"% rows: {key}\n"
        if tex.count(marker) != 1:
            raise ValueError(marker)
        tex = tex.replace(marker, "\n".join(lines) + "\n")
        if key in NOTES:
            md.extend([NOTES[key], ""])
    md.extend(
        [
            "## Data and calculation",
            "",
            (
                "In `run_metrics.csv`, each row gives one design state. The file includes both states where available. "
                "Blank cells indicate quantities that were not recorded or do not apply. The source paths are relative to the data directory. "
                "The two fixed 2D reference designs have no seed. The ASW flags identify the 22 starts for which the sampled minimum depends on the record length."
            ),
            "",
            "See the [analysis instructions](../analysis/README.md) to regenerate these tables.",
        ]
    )
    (out / "paper_metrics.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out / "paper_metrics.tex").write_text(tex, encoding="utf-8")


NOTES = {
    "ensemble": "Pre and binary denote the designs before and after binarization at 0.5. "
    "We rank the designs by the binarized reflected energy fraction and report both states of the selected designs. "
    "For the AC constraint, both best columns use seed 65. Ranking by the continuous values gives seed 79. Means and medians are taken separately for each quantity.",
    "sweep": "The weight sweep uses 2,000 MMA updates per run. At zero weight, the values round to those for seed 84 in Fig. 4 after 460 updates. For $\\alpha\\geq 0.2$, the last iterates oscillate and the terminal values can depend on rounding.",
    "long": "The two designs in Fig. 6 start from the same grating previously optimized for reflected energy. The separate AC-constrained control is included in the run table. The binary designs and the reconstruction are evaluated at 2.5 nm with 6,400,000 time steps.",
    "comparison": "These are separate runs with the same 100 starting densities and 460 MMA updates. ASW denotes adaptive spectral weighting. The AC metric is evaluated with the original broadband pulse.",
    "crystal": "The minimum is sampled over $0.26\\leq fa/c_0\\leq 0.40$ at 48 cells per period.",
    "sensitivity": "The cutoff refers to the Hilbert envelope of the incident autocorrelation, normalized by its zero-lag value. It is 0.01 in the weight and bound studies. The cutoff study uses $\\alpha=0.01$, so one set of three runs is shared.",
    "duration": "The same binarized grating optimized for reflected energy is evaluated over the nominal interval from 247.329 to 352.256 THz.",
    "timing": "All three methods use 460 MMA updates. The run without an AC term omits AC diagnostics. The times depend on the hardware and implementation.",
    "gradient": "For all 360 components, the one-sided step is +0.001 at zero density and −0.001 at unit density.",
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    runs = output / "run_metrics.csv"
    write_runs(args.data_dir, runs)
    write_tables(summarize(read_csv(runs), output.parent), output)
