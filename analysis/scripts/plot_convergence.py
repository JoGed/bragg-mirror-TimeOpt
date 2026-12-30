"""Convergence of the two designs compared in each of Figs. 6 and 10."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from paper_plot_style import apply_paper_style


def history(root, arm, grating):
    if grating:
        path = root / "output/publication/long_grating" / arm
        path = path / "seed_84/optimization_history.npz"
        with np.load(path, allow_pickle=False) as data:
            x = np.arange(1, 651)
            np.testing.assert_array_equal(data["iteration"], x)
            np.testing.assert_array_equal(data["filter_radius_cells"], np.where(x <= 250, 2, 0))
            return x, data["eta_r"], data["T_AC"], data["objective"]

    method = "ac" if arm == "penalty" else "energy"
    path = (
        root
        / f"output/publication/photonic_crystal/optimization/hpc-{method}/seed-0-{method}/checkpoint.json"
    )
    rows = json.loads(path.read_text())["history"]
    x, eta, tac, objective = (
        np.array([r[k] for r in rows]) for k in ("iteration", "eta_r", "t_ac", "value")
    )
    np.testing.assert_array_equal(x, np.arange(200))
    return x + 1, eta, tac, objective


def plot(root, output, grating):
    title = (
        "Long grating, seed 84, before binarization"
        if grating
        else "Photonic-crystal reflector, seed 0"
    )
    fig, axes = plt.subplots(2, 1, figsize=(5.4, 3.5), sharex=True)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.8, bottom=0.14, hspace=0.1)
    for arm, color, label in [
        ("energy", "#565656", r"$\max\,\eta_{\mathrm{r}}$ only"),
        ("penalty", "#9c355b", r"AC penalty ($\alpha=0.01$)"),
    ]:
        x, eta, tac, objective = history(root, arm, grating)
        np.testing.assert_allclose(
            objective, eta if arm == "energy" else 0.99 * eta - 0.01 * tac, rtol=1e-12
        )
        for ax, y in zip(axes, (eta, tac), strict=True):
            ax.plot(x, y, color=color, lw=1, label=label)
    a, b = axes
    for ax in axes:
        ax.grid(axis="y", color=".89", lw=0.48)
        ax.set_axisbelow(True)
        if grating:
            ax.axvline(250.5, color=".38", ls=(0, (4, 3)), lw=0.8)
    a.set_ylabel(r"$\eta_{\mathrm{r}}$")
    b.set_ylabel(r"$\mathcal{T}_{\mathrm{AC}}$")
    b.set_yscale("log")
    b.yaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 30]))
    b.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    b.yaxis.set_minor_locator(NullLocator())
    b.set_xlim(0, 650 if grating else 200)
    b.set_xticks([0, 100, 200, 250, 300, 400, 500, 600, 650] if grating else np.arange(0, 201, 25))
    b.set_xlabel("MMA evaluation (filter removed after 250)" if grating else "Design evaluation")
    fig.align_ylabels(axes)
    fig.suptitle(title, fontsize=11, y=0.98)
    fig.legend(
        *a.get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        ncol=2,
        frameon=False,
    )
    name = "long-grating" if grating else "photonic-crystal"
    fig.savefig(
        output / f"{name}.pdf", metadata={"Title": title, "CreationDate": None, "ModDate": None}
    )
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    apply_paper_style()
    for grating in (True, False):
        plot(args.data_dir, args.output_dir, grating)
