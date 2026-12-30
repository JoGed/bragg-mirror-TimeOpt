"""Generate convergence plots for the long gratings, short sensitivity runs and reflector."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from paper_plot_style import apply_paper_style
from PIL import Image

COLORS = {"energy": "#566573", "constraint": "#2a788e", "penalty": "#9c355b"}
ENERGY = r"$\max\,\eta_{\mathrm{r}}$ only"
PENALTY = r"AC penalty ($\alpha=0.01$)"


def render(path, title, arm, eta, ac, *, cutoff=None, selected=None):
    n = len(eta)
    x = np.arange(1, n + 1)
    fig = Figure(figsize=(6, 3.75), dpi=176)
    canvas = FigureCanvasAgg(fig)
    axes = [fig.add_axes((0.115, y, 0.855, 0.326)) for y in (0.532, 0.16)]
    top, bottom = axes
    if n == 460:
        top.set_ylim(0, 0.88)
        top.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
        limits = (0.30, 40)
        ticks = [0.4, 1, 2, 5, 10, 20]
        xticks = [0, 100, 160, 200, 300, 400, 460]
    elif n == 650:
        top.set_ylim(0.88, 0.985)
        top.set_yticks([0.89, 0.91, 0.93, 0.95, 0.97])
        limits = (0.8, 24)
        ticks = [1, 2, 5, 10, 20]
        xticks = [0, 100, 200, 250, 300, 400, 500, 600, 650]
    else:
        top.set_ylim(0.92, 1.0)
        top.set_yticks([0.92, 0.94, 0.96, 0.98, 1.0])
        limits = (0.72, 39)
        ticks = [1, 2, 5, 10, 20]
        xticks = [1, 50, 100, 150, 200]
    top.set_ylabel(r"$\eta_{\mathrm{r}}$")
    top.tick_params(labelbottom=False)
    bottom.set_yscale("log")
    bottom.set_ylim(*limits)
    bottom.yaxis.set_major_locator(FixedLocator(ticks))
    bottom.yaxis.set_minor_locator(NullLocator())
    bottom.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    bottom.set_ylabel(r"$\mathcal{T}_{\mathrm{AC}}$")
    bottom.set_xlabel("MMA evaluation" if cutoff else "Optimization evaluation")
    for ax, y in zip(axes, (eta, ac), strict=True):
        low, high = ax.get_ylim()
        if not low < y.min() <= y.max() < high:
            raise ValueError(f"Outside display limits at {path}")
        ax.set_xticks(xticks)
        ax.set_xlim(-2, n + 3)
        ax.yaxis.set_label_coords(-0.075, 0.5)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=".9", linewidth=0.5)
        if cutoff:
            ax.axvline(cutoff + 0.5, color=".45", linestyle="--", linewidth=0.8, zorder=1)
        ax.plot(x, y, color=COLORS[arm], linewidth=1.1)
        if selected is not None:
            ax.plot(x[selected], y[selected], marker="o", color=COLORS[arm], markersize=3.0)
    if cutoff:
        note = f"Broadband diagnostics. The dashed line marks filter removal after evaluation {cutoff}."
    else:
        note = f"Optimization grid (24 cells per period). Dots mark the selected design at evaluation {selected + 1}."
    fig.text(0.54, 0.967, title, ha="center", va="center", fontsize=11)
    fig.text(0.54, 0.905, note, ha="center", va="center", fontsize=8.5)
    canvas.draw()
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB").save(path, compress_level=2)
    with Image.open(path) as image:
        if image.size != canvas.get_width_height() or image.format != "PNG":
            raise ValueError(f"Unexpected output at {path}")
        image.verify()


def grating(base, output, folder, long=False):
    cfg = yaml.safe_load((folder / "run.yaml").read_bytes())["config"]
    ac = cfg["autocorrelation"]
    arm = (
        "constraint"
        if ac["constraint"]
        else ("penalty" if cfg["objective"]["mode"] == "eta_r_t_ac_penalty" else "energy")
    )
    seed = cfg["design"]["random_seed"]
    if arm == "constraint":
        label = rf"AC constraint ($\mathcal{{T}}_{{\mathrm{{AC}}}}\leq {ac['bound']:g}$)"
    elif arm == "penalty":
        label = rf"AC penalty ($\alpha={ac['penalty_alpha']:g}$)"
        if not long:
            label += f", cutoff {100 * ac['lag_threshold']:g}%"
    else:
        label = ENERGY
    n, cutoff = (650, 250) if long else (460, 160)
    with np.load(folder / "optimization_history.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["iteration"], np.arange(1, n + 1))
        np.testing.assert_array_equal(data["filter_radius_cells"] > 0, np.arange(n) < cutoff)
        eta, tac = data["eta_r"], data["T_AC"]
        alpha = ac["penalty_alpha"] if arm == "penalty" else 0
        np.testing.assert_allclose(data["objective"], (1 - alpha) * eta - alpha * tac, rtol=1e-12)
    name = "Long grating" if long else "Short grating"
    dest = output / folder.relative_to(base) / "optimization_history.png"
    render(dest, f"{name}, {label}, seed {seed}", arm, eta, tac, cutoff=cutoff)
    return eta[0], tac[0]


def reflector(base, output, arm):
    folder = base / f"output/publication/photonic_crystal/optimization/hpc-{arm}/seed-0-{arm}"
    history = json.loads((folder / "checkpoint.json").read_bytes())["history"]
    config = json.loads((folder / "config.json").read_bytes())
    best = json.loads((folder / "best.json").read_bytes())
    np.testing.assert_array_equal([row["iteration"] for row in history], np.arange(200))
    np.testing.assert_array_equal(history[0]["radii"], config["initial_radii"])
    eta = np.array([row["eta_r"] for row in history])
    tac = np.array([row["t_ac"] for row in history])
    alpha = 0.01 if arm == "ac" else 0
    np.testing.assert_equal([config["alpha"], best["study"]["cells_per_a"]], [alpha, 24])
    scores = (1 - alpha) * eta - alpha * tac
    np.testing.assert_allclose(scores, [row["value"] for row in history], rtol=1e-13)
    selected = int(np.argmax(scores))
    radii = np.repeat(np.array(history[selected]["radii"])[:, None], 2, axis=1)
    np.testing.assert_array_equal(radii, best["radii_over_a"])
    label = PENALTY if alpha else ENERGY
    dest = output / folder.relative_to(base) / "optimization_history.png"
    render(
        dest,
        f"Photonic-crystal reflector, {label}, seed 0",
        "penalty" if alpha else "energy",
        eta,
        tac,
        selected=selected,
    )
    return config["initial_radii"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    base, output = args.data_dir.resolve(), args.output_dir.resolve()
    if output.is_relative_to(base):
        parser.error("Choose an output directory outside the dataset")
    print(apply_paper_style()["text_font"])
    long = base / "output/publication/long_grating"
    seed = json.loads((long / "initial/selection.json").read_bytes())["selected_seed"]
    with np.load(long / f"initial/seed{seed}.npz", allow_pickle=False) as z:
        density = np.repeat(z["density"], 2)
    first = []
    for arm in COLORS:
        run = long / f"{arm}/seed_84"
        with np.load(run / "imported-density.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(z["density"], density)
        first.append(grating(base, output, run, long=True))
    np.testing.assert_array_equal(first, [first[0]] * 3)
    print("Three matched long starts", first[0])
    np.testing.assert_array_equal(reflector(base, output, "ac"), reflector(base, output, "energy"))
    print("Two matched reflector starts")
    sensitivity = base / "output/publication/validation/parameters/sensitivity"
    folders = sorted(sensitivity.glob("*_seed_*/result"))
    if len(folders) != 27:
        raise ValueError("Expected 27 additional sensitivity runs")
    for folder in folders:
        grating(base, output, folder)
    print("27 additional sensitivity histories verified")


if __name__ == "__main__":
    main()
