#!/usr/bin/env python3
"""Draw the supplementary method sketch; no numerical inputs or simulations."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, PathPatch
from matplotlib.path import Path as PlotPath
from paper_plot_style import apply_paper_style


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    style = apply_paper_style()
    box_contents = [
        (
            0.13,
            ".4",
            "#f5f5f5",
            [
                (r"At each design update: forward FDTD", 8.5),
                (r"Record the reflected field $E_{\rm r}(t)$", 8.3),
            ],
        ),
        (
            0.17,
            "#2a788e",
            "#f0f7f8",
            [
                (r"$\mathcal{T}_{\rm AC}$ from the full reflected record", 8.3),
                (
                    r"$\max\,[(1-\alpha)\eta_{\rm r}-\alpha\mathcal{T}_{\rm AC}]$  or  $\max\,\eta_{\rm r},\ \mathcal{T}_{\rm AC}\leq1$",
                    8.0,
                ),
            ],
        ),
        (
            0.16,
            "#D55E00",
            "#fff6ee",
            [
                (r"Maximize $\eta_{\rm r}-\kappa D_R$", 8.3),
                # The integral glyph avoids MathText's oversized display-style \int.
                (r"$D_R=(f_h-f_l)∫_{f_l}^{f_h}|\mathrm{d}R/\mathrm{d}f|^2\,\mathrm{d}f$", 8.3),
            ],
        ),
        (0.365, "#7B3294", "#f6f0f8", []),
        (
            0.085,
            ".4",
            "#f5f5f5",
            [
                (
                    r"$\delta J/\delta E_{\rm r}(t)$ $\rightarrow$ time-reverse $\rightarrow$ adjoint FDTD",
                    8.2,
                )
            ],
        ),
    ]
    # Grow the canvas with the stack, keeping each box and its contents the same size.
    box_gap = 0.031
    bottom = 0.005
    boxes = []
    for height, edge, fill, lines in reversed(box_contents):
        boxes.append((bottom, height, edge, fill, lines))
        bottom += height + box_gap
    boxes.reverse()
    extent = boxes[0][0] + boxes[0][1] + 0.005
    size_inches = (3.48, 2.55 * extent)
    fig, ax = plt.subplots(figsize=size_inches)
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.015, top=0.985)
    ax.set(xlim=(0, 1), ylim=(0, extent))
    ax.axis("off")
    method_names = {"#2a788e": "AC", "#D55E00": "Derivative\npenalty", "#7B3294": "ASW"}
    content_left = 0.305
    ac_top = boxes[1][0] + boxes[1][1]
    asw_bottom = boxes[-2][0]
    ax.plot(
        [0.069, 0.048, 0.048, 0.069], [ac_top, ac_top, asw_bottom, asw_bottom], color=".45", lw=0.65
    )
    ax.text(
        0.018,
        (ac_top + asw_bottom) / 2,
        "Methods",
        rotation=90,
        ha="center",
        va="center",
        fontsize=8.2,
        color=".3",
    )
    for y, h, color, face, lines in boxes:
        is_choice = color not in (".4",)
        left = 0.085 if is_choice else 0.006
        ax.add_patch(
            FancyBboxPatch(
                (left, y),
                0.994 - left,
                h,
                boxstyle="round,pad=.002,rounding_size=.012",
                lw=0.7,
                edgecolor=color,
                facecolor=face,
            )
        )
        if is_choice:
            ax.text(
                0.185,
                y + h / 2,
                method_names[color],
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                linespacing=1.1,
            )
        for i, (label, size) in enumerate(lines):
            offset = (len(lines) - 1) / 2 - i
            separation = 0.055 if not is_choice else (0.080 if color == "#D55E00" else 0.070)
            formula_shift = (0.006 if i == 1 else 0) + 0.006 if color == "#D55E00" else 0
            text_x = content_left if is_choice else (left + 0.994) / 2
            ax.text(
                text_x,
                y + h / 2 + offset * separation + formula_shift,
                label,
                ha="left" if is_choice else "center",
                va="center",
                fontsize=size,
            )
    # One symbol per design update; original50 / adapted360 / original50.
    pieces = [(r"$B,\ldots,B$", "50"), (r"$W,\ldots,W$", "360"), (r"$B,\ldots,B$", "50")]
    cursor = content_left
    for label, count in pieces:
        first = ax.text(cursor, asw_bottom + 0.325, label, ha="left", va="center", fontsize=8.5)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bounds = first.get_window_extent(renderer)
        w = bounds.width / ax.bbox.width
        x0 = cursor
        x1 = x0 + w
        mid = (x0 + x1) / 2
        dx = w * 0.08
        dy = 0.007
        y0 = ax.transData.inverted().transform((0, bounds.y0))[1] - 0.007
        vertices = [
            (x0, y0),
            (x0, y0 - dy),
            (x0, y0 - dy),
            (x0 + dx, y0 - dy),
            (mid - dx, y0 - dy),
            (mid, y0 - dy),
            (mid, y0 - 2 * dy),
            (mid, y0 - dy),
            (mid + dx, y0 - dy),
            (x1 - dx, y0 - dy),
            (x1, y0 - dy),
            (x1, y0 - dy),
            (x1, y0),
        ]
        ax.add_patch(
            PathPatch(
                PlotPath(vertices, [PlotPath.MOVETO] + [PlotPath.CURVE4] * 12),
                fill=False,
                lw=0.55,
                color=".2",
            )
        )
        ax.text(mid, y0 - 2 * dy - 0.031, count, ha="center", va="center", fontsize=8)
        cursor = x1 + 0.065
    ax.text(
        content_left,
        asw_bottom + 0.167,
        r"$B$: original broadband pulse",
        ha="left",
        va="baseline",
        fontsize=8.2,
    )
    ax.text(
        content_left,
        asw_bottom + 0.107,
        r"$W$: one pulse with adapted power spectrum",
        ha="left",
        va="baseline",
        fontsize=8.2,
    )
    ax.text(
        content_left,
        asw_bottom + 0.047,
        r"Rescan every 20; maximize current-pulse $\eta_{\rm r}$",
        ha="left",
        va="baseline",
        fontsize=8.0,
    )
    # Check the actual rendered glyph bounds, not just their anchor positions.
    fig.canvas.draw()
    bounds_checks = []
    padding_px = 0.5 * fig.dpi / 72
    for text_artist in ax.texts:
        tx, ty = text_artist.get_position()
        for y, h, color, face, lines in boxes:
            left = 0.085 if color != ".4" else 0.006
            if left <= tx <= 0.994 and y <= ty <= y + h:
                bounds = text_artist.get_window_extent(fig.canvas.get_renderer())
                low = ax.transData.transform((left, y))
                high = ax.transData.transform((0.994, y + h))
                clearance = min(
                    bounds.x0 - low[0], bounds.y0 - low[1], high[0] - bounds.x1, high[1] - bounds.y1
                )
                bounds_checks.append(
                    {
                        "text": text_artist.get_text(),
                        "clearance_pt": float(clearance * 72 / fig.dpi),
                        "passed": bool(clearance >= padding_px),
                    }
                )
                break
    failed = [check for check in bounds_checks if not check["passed"]]
    if failed:
        raise RuntimeError(f"Schematic text crosses a box or its padding: {failed}")
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(out / f"methods-overview.{ext}", dpi=250)
    plt.close(fig)
    (out / "methods-overview.json").write_text(
        json.dumps(
            {
                "simulations_started": 0,
                "kind": "schematic, not measured data",
                "size_inches": size_inches,
                "style": style,
                "output_dir": str(out),
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "paths": "three alternative choices; shared baseline and adjoint",
                "boxes": boxes,
                "method_labels": method_names,
                "asw_sequence": "B50 / W360 / B50; one weighted pulse, rescan every20 adaptive updates",
                "text_bounds_checks": bounds_checks,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
