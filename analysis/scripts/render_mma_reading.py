#!/usr/bin/env python3
"""Present the complete common-MMA cohort; all inputs are saved analysis files."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from paper_plot_style import add_paired_violin, apply_paper_style


def render_paired_changes(part, baseline, statistics, methods, output, *, height=4.65):
    """Plot matched-seed differences for the chosen alternatives to the baseline."""
    fig, axes = plt.subplots(3, 1, figsize=(3.48, height), sharex=True)
    metrics = ["eta_r", "sampled_minimum_R", "fraction_below_0p8"]
    records = []
    for x, (arm, label, color) in enumerate(methods):
        alternative = part[part.arm == arm].set_index("seed").loc[baseline.index]
        for ax, metric in zip(axes, metrics):
            delta = (alternative[metric] - baseline[metric]).to_numpy()
            saved = statistics[arm, metric]
            mean = float(delta.mean())
            assert saved["n"] == len(delta) == 100
            assert np.isclose(mean, saved["mean"], rtol=0, atol=1e-14)
            add_paired_violin(ax, delta, x, color)
            ax.scatter(
                np.full(len(delta), x),
                delta,
                s=10,
                color=color,
                alpha=0.35,
                linewidths=0,
                rasterized=False,
                zorder=2,
            )
            low, high = saved["ci95"]
            ax.errorbar(
                x,
                mean,
                yerr=[[mean - low], [high - mean]],
                fmt="none",
                color=color,
                elinewidth=0.65,
                capsize=2,
                capthick=0.65,
            )
            records.append({"arm": arm, "metric": metric, "mean": mean, "ci95": saved["ci95"]})
    for ax, label in zip(
        axes, [r"$\Delta\eta_{\rm r}$", r"$\Delta R_{\min}$", r"$\Delta F_{R<0.8}$"]
    ):
        ax.axhline(0, color=".55", lw=0.8)
        ax.grid(axis="y", alpha=0.15)
        ax.set_ylabel(label)
    axes[-1].set_xticks(range(len(methods)), [label for _, label, _ in methods])
    axes[-1].set_xlim(-0.5, len(methods) - 0.5)
    axes[0].set_title(r"Paired difference from $\max\eta_{\rm r}$ (zero line)", fontsize=8.5)
    fig.tight_layout(pad=0.6, h_pad=0.7)
    for extension in ["pdf", "svg", "png"]:
        fig.savefig(output.with_suffix(f".{extension}"), dpi=220)
    plt.close(fig)
    return records


def plot_progress_panel(axes, curves, labels, colors, seed, *, mark_asw_switches=False):
    """Connect the recorded broadband values for the cohort or one start."""
    evaluations = np.arange(1, 461)
    adaptive_start, final_broadband_start = 51, 411
    for (arm, (eta, ac, _)), label, color in zip(curves.items(), labels, colors):
        for ax, values in zip(axes, (eta, ac)):
            measured = np.isfinite(values).all(axis=0)
            assert np.array_equal(np.isfinite(values), np.broadcast_to(measured, values.shape))
            recorded = evaluations[measured]
            shown = values[:, measured].mean(axis=0) if seed is None else values[seed, measured]
            if arm == "park":
                expected = np.r_[
                    np.arange(1, adaptive_start),
                    np.arange(adaptive_start, final_broadband_start, 20),
                    np.arange(final_broadband_start, 461),
                ]
                assert np.array_equal(recorded, expected)
                if mark_asw_switches:
                    for phase_start in (adaptive_start, final_broadband_start):
                        ax.axvline(phase_start - 1, color=color, ls=":", lw=0.85, alpha=0.8)
            else:
                assert np.array_equal(recorded, evaluations)
            ax.plot(
                recorded,
                shown,
                lw=0.72,
                color=color,
                label=label.replace("\n", " "),
                zorder=4 if arm == "park" else 2,
            )
    for ax in axes:
        ax.axvline(
            160,
            color=".5",
            ls="--" if mark_asw_switches else ":",
            lw=0.75 if mark_asw_switches else 0.65,
        )
        ax.set_xlim(0, 460)
        ax.grid(alpha=0.15)
    axes[0].set(ylabel=r"$\eta_{\rm r}$", ylim=(0, 0.85), yticks=[0, 0.4, 0.8])
    axes[0].tick_params(labelbottom=False)
    axes[1].set(ylabel=r"$\mathcal{T}_{\rm AC}$", yscale="log", xlabel="MMA evaluation")


def render_progress(
    curves,
    labels,
    colors,
    output,
    *,
    seeds=(None,),
    mark_asw_switches=False,
    height=None,
    shared_legend=None,
):
    paired = len(seeds) == 2
    fig = plt.figure(figsize=(3.48, height if height is not None else (5.15 if paired else 3.15)))
    blocks = fig.add_gridspec(
        len(seeds),
        1,
        left=0.17,
        right=0.99,
        bottom=0.09 if paired else 0.16,
        top=0.93 if shared_legend else (0.80 if paired else 0.72),
        hspace=0.45,
    )
    first_axes = None
    for i, (block, seed) in enumerate(zip(blocks, seeds)):
        rows = block.subgridspec(2, 1, hspace=0.12)
        eta_axis = fig.add_subplot(rows[0], sharey=None if first_axes is None else first_axes[0])
        ac_axis = fig.add_subplot(
            rows[1], sharex=eta_axis, sharey=None if first_axes is None else first_axes[1]
        )
        axes = (eta_axis, ac_axis)
        plot_progress_panel(axes, curves, labels, colors, seed, mark_asw_switches=mark_asw_switches)
        if first_axes is None:
            first_axes = axes
        if paired:
            title = "(a) Mean over 100 starts" if i == 0 else f"(b) Matched histories, seed {seed}"
            eta_axis.set_title(title, loc="left", pad=4)
    handles, legend_labels = first_axes[0].get_legend_handles_labels()
    if shared_legend is None:
        fig.legend(
            handles,
            legend_labels,
            ncol=2,
            fontsize=8,
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.56, 0.99),
        )
    else:
        legend = plt.figure(figsize=(6.96, 0.25))
        legend.legend(
            handles,
            legend_labels,
            ncol=len(handles),
            fontsize=8.5,
            frameon=False,
            loc="center",
            handlelength=1.8,
            handletextpad=0.5,
            columnspacing=1.6,
        )
        legend.savefig(shared_legend)
        plt.close(legend)
    for extension in ["pdf", "svg", "png"]:
        fig.savefig(output.with_suffix(f".{extension}"), dpi=220)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument(
        "--dataset-root", type=Path, required=True, help="Root of the extracted revision dataset"
    )
    a = p.parse_args()
    source, out = a.input_dir.resolve(), a.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    paths = [
        source / n
        for n in [
            "all-outcomes.csv",
            "coverage.json",
            "settings.json",
            "paired-differences.json",
            "convergence-summary.json",
        ]
    ]
    coverage = json.loads(paths[1].read_text())
    assert coverage["completed"] == coverage["expected"] == 500 and not coverage["missing"]
    settings = json.loads(paths[2].read_text())
    assert not settings["partial"]
    display_band = settings.get("display_band", "nominal")
    values = pd.read_csv(paths[0])
    paired = json.loads(paths[3].read_text())
    arms = ["energy", "constraint", "penalty", "derivative", "park"]
    labels = [r"$\max\eta_{\rm r}$", r"+$\TAC$ constr.", r"+$\TAC$ pen.", r"+$D_R$ pen.", "ASW"]
    plot_labels = [
        r"$\max\eta_{\rm r}$",
        "$\\mathcal{T}_{\\rm AC}$\nconstraint",
        "$\\mathcal{T}_{\\rm AC}$\npenalty",
        "$R'$\npenalty",
        "ASW",
    ]
    colors = [".25", "#2a788e", "#9c355b", "#D55E00", "#7B3294"]
    for (_, _, _), group in values.groupby(["arm", "variant", "band"]):
        assert set(group.seed) == set(range(100)) and len(group) == 100

    def table(name, spec, header, rows):
        (out / name).write_text(
            "\n".join(
                [
                    r"\begin{tabular}{@{}" + spec + r"@{}}\toprule",
                    header + r"\\\midrule",
                    *[" & ".join(r) + r"\\" for r in rows],
                    r"\bottomrule\end{tabular}",
                ]
            )
            + "\n"
        )

    summary = {}
    for variant, suffix in [("pre_threshold", "before"), ("thresholded", "binary")]:
        part = values[(values.variant == variant) & (values.band == display_band)]
        means = part.groupby("arm").mean(numeric_only=True)
        summary[variant] = means.to_dict("index")
        table(
            f"mma-performance-{suffix}.tex",
            "lrrrrr",
            r"MMA objective & $\eta_{\rm r}$ & $\TAC$ & $R_{\min}$ & $F_{<.8}$ & $F_{<.95}$",
            [
                [
                    label,
                    *[
                        f"{means.loc[arm, k]:.3f}"
                        for k in [
                            "eta_r",
                            "T_AC",
                            "sampled_minimum_R",
                            "fraction_below_0p8",
                            "fraction_below_0p95",
                        ]
                    ],
                ]
                for arm, label in zip(arms, labels)
            ],
        )
    means = pd.DataFrame(summary["pre_threshold"]).T
    table(
        "mma-cost.tex",
        "lrrrr",
        r"MMA objective & RMSD & All sweeps & Alg. & Time (s)",
        [
            [
                label,
                f"{means.loc[arm, 'RMS_smoothing_0.05']:.4f}",
                f"{means.loc[arm, 'field_sweeps']:.1f}",
                f"{means.loc[arm, 'algorithmic_field_sweeps']:.1f}",
                f"{means.loc[arm, 'wall_seconds']:.1f}",
            ]
            for arm, label in zip(arms, labels)
        ],
    )
    ends = pd.DataFrame(json.loads(paths[4].read_text()))
    assert len(ends) == 500 and set(ends.termination) == {"maxeval"}
    table(
        "mma-endpoints.tex",
        "lrrr",
        r"Objective & Median span & Max. span & Max. move",
        [
            [
                label,
                f"{g.eta_range.median():.1e}",
                f"{g.eta_range.max():.1e}",
                f"{g.max_density_movement.max():.1e}",
            ]
            for arm, label in zip(arms, labels)
            for g in [ends[ends.arm == arm]]
        ],
    )
    (out / "mma-endpoint-audit.json").write_text(
        json.dumps(
            {
                "outcomes": 500,
                "termination": "maxeval",
                "window": 50,
                "constraint_largest_move_seed": int(
                    ends[ends.arm == "constraint"].sort_values("max_density_movement").iloc[-1].seed
                ),
                "constraint_before_binarization_max_T_AC": float(
                    values[
                        (values.arm == "constraint")
                        & (values.variant == "pre_threshold")
                        & (values.band == "nominal")
                    ].T_AC.max()
                ),
                "stationarity_certified": False,
            },
            indent=2,
        )
        + "\n"
    )
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.5,
            "axes.labelsize": 9,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    apply_paper_style()
    part = values[(values.variant == "pre_threshold") & (values.band == display_band)]
    base = part[part.arm == "energy"].set_index("seed").loc[range(100)]
    paired_statistics = {
        (r["arm"], r["metric"]): r
        for r in paired
        if r["variant"] == "pre_threshold" and r["band"] == display_band and r["cohort"] == "all"
    }
    paired_labels = [
        "AC constraint\n" + r"($\mathcal{T}_{\mathrm{AC}}\leq1$)",
        "AC penalty\n" + r"($\alpha=0.01$)",
        r"$D_R$ penalty",
        "ASW",
    ]
    methods = list(zip(arms[1:], paired_labels, colors[1:], strict=True))
    all_deltas = render_paired_changes(part, base, paired_statistics, methods, out / "mma-paired")
    supplement_deltas = render_paired_changes(
        part, base, paired_statistics, methods, out / "mma-paired-supplement", height=3.75
    )
    # A clean, original-notation scatter for the optional compact appendix.
    fig, ax = plt.subplots(figsize=(3.48, 2.8))
    for arm, label, color in zip(arms, plot_labels, colors):
        group = part[part.arm == arm]
        ax.scatter(
            group.T_AC,
            group.eta_r,
            s=10,
            marker="s" if arm == "constraint" else "o",
            color=color,
            alpha=0.65,
            label=label.replace("\n", " "),
        )
    ax.set(
        xscale="log",
        xlim=(0.85, 12),
        ylim=(0.71, 0.825),
        xlabel=r"$\mathcal{T}_{\rm AC}$ (common broadband pulse)",
        ylabel=r"$\eta_{\rm r}$",
    )
    ax.axvline(1, color=".5", ls=":", lw=0.7)
    ax.grid(alpha=0.15)
    ax.legend(ncol=2, fontsize=7.2, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    fig.subplots_adjust(left=0.16, right=0.99, bottom=0.18, top=0.73)
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(out / f"mma-tradeoff.{ext}", dpi=220)
    plt.close(fig)
    # Reuse the verified report's receipt resolution, without invoking its solver.
    index_path = source / "history-index.json"
    history_index = json.loads(index_path.read_text())
    if a.dataset_root:
        for row in json.loads((a.dataset_root / "index/short-runs.json").read_text()):
            record = history_index[row["id"]]
            if row["history_sha256"] != record["sha256"]:
                raise ValueError(f"History checksum differs from its original index: {row['id']}")
            record["path"] = str((a.dataset_root / row["history"]).resolve())
    history_inputs = {}
    curves = {}
    for arm in arms:
        eta, ac, sweeps = [], [], []
        for seed in range(100):
            job = f"paper/{arm}/seed-{seed:03d}"
            record = history_index[job]
            path = Path(record["path"])
            content = path.read_bytes()
            history_inputs[str(path)] = hashlib.sha256(content).hexdigest()
            if history_inputs[str(path)] != record["sha256"]:
                raise ValueError(f"Recorded history differs from its input checksum: {job}")
            history = [json.loads(line) for line in content.splitlines() if line.strip()]
            assert [row["iteration"] for row in history] == list(range(1, 461))
            eta.append([r.get("broadband_eta_r", r["eta_r"]) for r in history])
            ac.append([r.get("broadband_T_AC", r["T_AC"]) for r in history])
            sweeps.append([r["cost"]["sweep_equivalents"] for r in history])
        curves[arm] = tuple(np.asarray(v, dtype=float) for v in [eta, ac, sweeps])
    progress_summary = {}
    for arm, (eta, _, work) in curves.items():
        assert np.all(np.diff(work, axis=1) >= 0)
        progress_summary[arm] = {
            "first_record_mean_runs": float(work[:, 0].mean()),
            "first_record_run_range": [float(work[:, 0].min()), float(work[:, 0].max())],
            "first_record_mean_eta_r": float(eta[:, 0].mean()),
            "last_record_mean_runs": float(work[:, -1].mean()),
        }
    assert np.array_equal(base.sort_index().index, np.arange(100))
    median_eta = float(base.eta_r.median())
    # Select using only the energy baseline, before looking at any penalty result.
    selected_seed = min(
        base.index, key=lambda seed: (abs(base.at[seed, "eta_r"] - median_eta), seed)
    )
    render_progress(curves, plot_labels, colors, out / "mma-progress")
    render_progress(
        curves, plot_labels, colors, out / "mma-progress-supplement", mark_asw_switches=True
    )
    render_progress(
        curves, plot_labels, colors, out / "mma-progress-representative", seeds=(selected_seed,)
    )
    render_progress(
        curves, plot_labels, colors, out / "mma-progress-comparison", seeds=(None, selected_seed)
    )
    article_example_seed = 84  # Initial density used in main article Fig. 4(a).
    shared_legend = out / "mma-supplement-legend.pdf"
    render_progress(
        curves,
        [plot_labels[0], *paired_labels],
        colors,
        out / "mma-progress-supplement-seed-084",
        seeds=(None, article_example_seed),
        mark_asw_switches=True,
        height=3.75,
        shared_legend=shared_legend,
    )
    # Cost is a separate optional response/dossier figure, not a third main panel.
    fig, ax = plt.subplots(figsize=(3.48, 2.65))
    for arm, label, color in zip(arms, plot_labels, colors):
        eta, _, work = curves[arm]
        measured = np.isfinite(eta).all(axis=0)
        ax.plot(
            work[:, measured].mean(axis=0),
            eta[:, measured].mean(axis=0),
            color=color,
            lw=0.65,
            label=label.replace("\n", " "),
        )
    ax.set(
        ylabel=r"$\eta_{\rm r}$",
        ylim=(0, 0.85),
        xlabel="Cumulative FDTD runs\n(mean over 100 starts)",
    )
    ax.set_yticks([0, 0.4, 0.8])
    ax.set_xlim(left=0)
    ax.grid(alpha=0.15)
    ax.legend(ncol=2, fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.03))
    fig.subplots_adjust(left=0.17, right=0.99, bottom=0.25, top=0.66)
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(out / f"mma-progress-cost.{ext}", dpi=220)
    plt.close(fig)
    (out / "mma-reading-manifest.json").write_text(
        json.dumps(
            {
                "settings": {
                    "simulations_started": 0,
                    "input_dir": str(source),
                    "output_dir": str(out),
                    "main_state": "pre_threshold",
                    "band": display_band,
                    "seed_points": "aligned, no jitter; area10, alpha.35",
                    "all_five_methods_all_100_starts": True,
                    "violin": {
                        "bandwidth": "scott",
                        "points": 160,
                        "support": "observed extrema",
                        "width": 0.5,
                        "source_routine": "paper_plots-05ba88c.py:_draw_metric_violin",
                        "median": "dashed",
                        "mean": "solid line with thin paired CI",
                    },
                },
                "input_sha256": {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
                "history_input_sha256": history_inputs,
                "progress": {
                    "aggregation": "arithmetic mean in linear units at each recorded evaluation index; all 100 starts",
                    "curves": "solid lines connect recorded original-pulse values; ASW is recorded every 20th adaptive evaluation starting at 51 and on all initial/final 50 evaluations; no values imputed",
                    "representative": {
                        "seed": int(selected_seed),
                        "criterion": "terminal pre-binarization energy-only eta_r closest to its cohort median; tie: smaller seed",
                        "baseline_median_eta_r": median_eta,
                        "baseline_selected_eta_r": float(base.at[selected_seed, "eta_r"]),
                    },
                    "supplement_example": {
                        "seed": article_example_seed,
                        "criterion": "same initial density as main article Fig. 4(a)",
                        "shared_legend": shared_legend.name,
                    },
                    "main_figure": "two panels versus evaluation; separate optional cost figure",
                    "run_unit": "one full forward, reference or adjoint time integration",
                    "includes": "all recorded work through each history row, including numerical checks and diagnostics",
                    "first_record_is_not_zero_cost": True,
                    "record_summary": progress_summary,
                },
                "means": summary,
                "paired": all_deltas,
                "paired_supplement": supplement_deltas,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            {"outcome_rows": len(values), "five_complete_arms": True, "simulations_started": 0}
        )
    )


if __name__ == "__main__":
    main()
