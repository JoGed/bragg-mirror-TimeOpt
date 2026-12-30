"""Render the 500 short-grating MMA histories using the archived broadband diagnostics."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from paper_plot_style import apply_paper_style
from PIL import Image

METHODS = {
    "energy": (r"$\max\,\eta_{\mathrm{r}}$ only", "#566573"),
    "constraint": (r"AC constraint ($\mathcal{T}_{\mathrm{AC}}\leq 1$)", "#2a788e"),
    "penalty": (r"AC penalty ($\alpha=0.01$)", "#9c355b"),
    "derivative": (r"Reflectance-derivative penalty ($\kappa\approx 0.074$)", "#c75000"),
    "park": ("Adaptive spectral weighting (ASW)", "#7b3294"),
}
EVALUATIONS = np.arange(1, 461)
ASW_SAMPLES = np.r_[1:51, 51:411:20, 411:461]


def relative_path(value):
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Expected a relative dataset path: {value}")
    return path


def broadband(data, row):
    content = (data / relative_path(row["history"])).read_bytes()
    if hashlib.sha256(content).hexdigest() != row["history_sha256"]:
        raise ValueError(f"History checksum mismatch: {row['id']}")
    history = [json.loads(line) for line in content.splitlines() if line.strip()]
    np.testing.assert_array_equal([r["iteration"] for r in history], EVALUATIONS)
    sampled = ASW_SAMPLES if row["arm"] == "park" else EVALUATIONS
    curves = []
    for key in ("eta_r", "T_AC"):
        values = np.asarray([r.get("broadband_" + key, r[key]) for r in history], dtype=float)
        np.testing.assert_array_equal(EVALUATIONS[np.isfinite(values)], sampled)
        curves.append(values[sampled - 1])
    return sampled, curves


def make_axes():
    apply_paper_style()
    fig = Figure(figsize=(6, 3.75), dpi=176)
    canvas = FigureCanvasAgg(fig)
    axes = [fig.add_axes((0.115, y, 0.855, 0.326)) for y in (0.532, 0.16)]
    top, bottom = axes
    top.set_ylim(0, 0.88)
    top.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    top.set_ylabel(r"$\eta_{\mathrm{r}}$")
    top.tick_params(labelbottom=False)
    bottom.set_yscale("log")
    bottom.set_ylim(0.5, 85)
    bottom.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10, 20, 50]))
    bottom.yaxis.set_minor_locator(NullLocator())
    bottom.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    bottom.set_ylabel(r"$\mathcal{T}_{\mathrm{AC}}$")
    bottom.set_xlabel("MMA evaluation")
    lines, dots = [], []
    for ax in axes:
        ax.set_xticks([0, 100, 160, 200, 300, 400, 460])
        ax.set_xlim(-2, 463)
        ax.yaxis.set_label_coords(-0.075, 0.5)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=".9", linewidth=0.5)
        ax.axvline(160.5, color=".45", linestyle="--", linewidth=0.8, zorder=1)
        lines.append(ax.plot([], [], linewidth=1.1)[0])
        dots.append(ax.plot([], [], linestyle="none", marker="o", markersize=2.8)[0])
    title = fig.text(0.54, 0.967, "", ha="center", va="center", fontsize=11)
    subtitle = fig.text(0.54, 0.905, "", ha="center", va="center", fontsize=8.5)
    return canvas, axes, lines, dots, title, subtitle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.resolve().is_relative_to(args.data_dir.resolve()):
        parser.error("Choose an output directory outside the dataset")
    rows = json.loads((args.data_dir / "index/short-runs.json").read_text(encoding="utf-8"))
    expected = {(arm, seed) for arm in METHODS for seed in range(100)}
    if len(rows) != len(expected) or {(r["arm"], r["seed"]) for r in rows} != expected:
        raise ValueError("Expected five methods with seeds 0 through 99")
    destinations = [relative_path(r["raw_result"]) for r in rows]
    if len(set(destinations)) != len(rows):
        raise ValueError("Run output directories must be distinct")
    canvas, axes, lines, dots, title, subtitle = make_axes()
    for i, (row, dest) in enumerate(zip(rows, destinations, strict=True), 1):
        arm, seed = row["arm"], row["seed"]
        if row["id"] != f"paper/{arm}/seed-{seed:03d}":
            raise ValueError(f"Unexpected run record: {row['id']}")
        # Keep all ASW starts, including those flagged in the native minimum check.
        if not row["scientific_pass"] and arm != "park":
            raise ValueError(f"Unexpected validation flag: {row['id']}")
        x, curves = broadband(args.data_dir, row)
        name, color = METHODS[arm]
        flag = "" if row["scientific_pass"] else " (native minimum flagged)"
        title.set_text(f"{name}, seed {seed}{flag}")
        note = "Broadband diagnostics. Dashed line: filter removed after evaluation 160."
        if arm == "park":
            note = "Dots mark broadband rescans. Dashed line: filter removed after evaluation 160."
        subtitle.set_text(note)
        for ax, line, dot, y in zip(axes, lines, dots, curves, strict=True):
            low, high = ax.get_ylim()
            if not (low < y.min() and y.max() < high):
                raise ValueError(f"Curve outside display limits: {row['id']}")
            line.set_data(x, y)
            line.set_color(color)
            rescan = (x > 50) & (x <= 410) & (arm == "park")
            dot.set_data(x[rescan], y[rescan])
            dot.set_color(color)
        canvas.draw()
        output = args.output_dir / dest / "optimization_history.png"
        output.parent.mkdir(exist_ok=True, parents=True)
        Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB").save(
            output, compress_level=2
        )
        with Image.open(output) as image:
            if image.size != canvas.get_width_height() or image.format != "PNG":
                raise ValueError(f"Unexpected output: {output}")
            image.verify()
        if i % 100 == 0:
            print(f"Verified {i} of {len(rows)} histories and images", flush=True)


if __name__ == "__main__":
    main()
