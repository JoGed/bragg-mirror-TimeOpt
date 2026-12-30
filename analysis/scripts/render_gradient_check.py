#!/usr/bin/env python3
"""Compare the adjoint sensitivities with finite differences."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from paper_plot_style import ARTICLE_COLUMN_WIDTH_PT, apply_paper_style


def render_components(input_dir, output_dir):
    data = pd.read_csv(input_dir / "components.csv")
    report = json.loads((input_dir / "summary.json").read_text())
    if len(data) != report["design_cells"] or not data.x_um.is_monotonic_increasing:
        raise ValueError("Expected gradients at every saved cell center")

    apply_paper_style()
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(ARTICLE_COLUMN_WIDTH_PT / 72, 2.15))
    for ax, quantity, scale, label in zip(
        axes,
        ("eta_r", "T_AC"),
        (1e3, 1e2),
        (
            r"$10^3\,\partial\eta_{\mathrm{r}}/\partial\rho$",
            r"$10^2\,\partial\mathcal{T}_{\mathrm{AC}}/\partial\rho$",
        ),
        strict=True,
    ):
        ax.plot(
            data.x_um, scale * data[f"{quantity}_adjoint"], color=".22", lw=0.55, label="Adjoint"
        )
        ax.plot(
            data.x_um,
            scale * data[f"{quantity}_fd"],
            ls="none",
            marker="o",
            ms=1.6,
            mfc="none",
            mec="#2a788e",
            mew=0.38,
            label="Finite difference",
        )
        ax.set_ylabel(label)
        ax.set_xlim(0, len(data) * report["dx_nm"] / 1000)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.grid(axis="y", color=".88", linewidth=0.5)
        ax.set_axisbelow(True)
    axes[-1].set_xlabel(r"$x$ ($\mu$m)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.55, 1),
        ncol=2,
        frameon=False,
        borderaxespad=0.2,
    )
    fig.subplots_adjust(left=0.16, right=0.98, bottom=0.18, top=0.87, hspace=0.14)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "design-gradient-comparison.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input-csv", type=Path, help="Archived single-cell checks")
    source.add_argument("--components-dir", type=Path, help="Results of one all-cell check")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.components_dir is not None:
        render_components(args.components_dir, args.output_dir)
        return

    data = pd.read_csv(args.input_csv)
    if not (
        len(data) == 300
        and data["index"].eq(180).all()
        and data["step"].eq(0.001).all()
        and data["density_space"].eq("physical").all()
        and data["density_value"].isin([0, 1]).all()
    ):
        raise ValueError("Expected the 300 archived one-sided checks at physical density index 180")

    eta = r"$\eta_{\mathrm{r}}$"
    tac = r"$\mathcal{T}_{\mathrm{AC}}$"
    constrained = "statistics_autocorrelation_constrained"
    groups = [
        ("statistics_reflection", "objective", eta + "\n" + r"$\max\eta_{\mathrm{r}}$ only", ".25"),
        (constrained, "objective", eta + "\nAC constraint", "#2a788e"),
        (constrained, "autocorrelation", tac + "\nAC constraint", "#009e73"),
    ]
    style = apply_paper_style()
    fig, ax = plt.subplots(figsize=(ARTICLE_COLUMN_WIDTH_PT / 72, 1.85))
    rng = np.random.default_rng(0)
    stats = []
    for position, (ensemble, quantity, _, color) in enumerate(groups):
        rows = data.loc[(data.ensemble == ensemble) & (data.quantity == quantity)].sort_values(
            "seed"
        )
        if rows.seed.tolist() != list(range(100)):
            raise ValueError(f"Expected each seed once for {ensemble}, {quantity}")
        ratio = rows.adjoint.to_numpy() / rows.finite_difference.to_numpy()
        difference = np.abs(ratio - 1)
        if not (np.allclose(ratio, rows.ratio, rtol=1e-12, atol=0) and np.all(difference > 0)):
            raise ValueError(f"Invalid archived ratios for {ensemble}, {quantity}")
        positions = position + rng.uniform(-0.19, 0.19, len(rows))
        ax.scatter(positions, difference, s=8, color=color, alpha=0.6, linewidths=0)
        stats.append(
            {
                "ensemble": ensemble,
                "quantity": quantity,
                "n": len(rows),
                "min_relative_difference": float(difference.min()),
                "max_relative_difference": float(difference.max()),
            }
        )

    ax.set(yscale="log", xlim=(-0.5, 2.5), ylabel="Relative difference")
    ax.set_xticks(range(len(groups)), [group[2] for group in groups])
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=".88", linewidth=0.5)
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.16, right=0.98, bottom=0.24, top=0.98)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_dir / "archived-gradient-checks.pdf")
    plt.close(fig)

    manifest = {
        "input_csv": str(args.input_csv.resolve()),
        "input_sha256": hashlib.sha256(args.input_csv.read_bytes()).hexdigest(),
        "density_index_zero_based": 180,
        "absolute_step": 0.001,
        "design_state": "binarized",
        "plotted_value": "abs(adjoint / finite_difference - 1)",
        "horizontal_jitter_seed": 0,
        "groups": stats,
        "style": style,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
