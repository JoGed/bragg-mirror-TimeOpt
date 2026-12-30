#!/usr/bin/env python3
"""Derivative and single-pulse ASW: original Fig.4 panel geometry, all100 at T."""

import argparse
import json
import shutil
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from paper_plot_style import add_paired_violin, apply_paper_style
from render_article_derivative_appendix import (
    AC_COLOR,
    BEST_COLOR,
    ETA_COLOR,
    MetricLegendHandler,
    MetricLegendKey,
)
from render_ensemble_comparison import common_spectral_limits, load_data, sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--article-dir", type=Path)
    p.add_argument(
        "--layout-geometry",
        type=Path,
        required=True,
        help="Measured original vector edges for a portable dataset restore",
    )
    p.add_argument("--dataset-root", type=Path, help="Extracted dataset")
    a = p.parse_args()
    out = a.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    style = apply_paper_style()
    data, ref, _cfg, settings = load_data(
        a.input_dir.resolve(),
        out,
        ["energy", "constraint", "derivative", "park"],
        dataset_root=a.dataset_root,
    )
    assert (
        settings["asw_protocol"] == "single_power_memory" and settings["reevaluation_multiple"] == 1
    )
    xlim = common_spectral_limits(data)
    source_rows = json.loads((out / "source-index.json").read_text())
    coefficients = {
        json.loads((Path(row["result"]) / "summary.json").read_text())["method_adapter"][
            "coefficient"
        ]
        for row in source_rows
        if row["arm"] == "derivative"
    }
    assert len(coefficients) == 1
    coefficient = coefficients.pop()
    measured = json.loads(a.layout_geometry.read_text())
    edges = measured["edges_pt"]
    reference_hash = measured["pdf_sha256"]
    boxes = [
        {
            "spectra": (27.594, 20.21101, 131.30099, 76.11760),
            "quantile": (27.594, 87.88284, 131.30099, 143.78545),
            "eta": (38.129, 201.30441, 78.902, 270.44504),
            "ac": (90.527, 201.30441, 131.30099, 270.44504),
        },
        {
            "spectra": (142.895, 20.21101, 246.598, 76.11760),
            "quantile": (142.895, 87.88284, 246.598, 143.78545),
            "eta": (153.430, 201.30441, 194.203, 270.44504),
            "ac": (205.824, 201.30441, 246.598, 270.44504),
        },
    ]
    for group in boxes:
        for x0, y0, x1, y1 in group.values():
            for e in [(x0, y0, x1, y0), (x0, y1, x1, y1), (x0, y0, x0, y1), (x1, y0, x1, y1)]:
                assert any(np.allclose(e, edge, rtol=0, atol=0.001) for edge in edges), e
    # Keep the measured panel edges and reserve space for taller tick labels.
    width, height = (249.0, 292.0) if style["text_font"] == "Times New Roman" else (255.0, 302.0)
    tac_upper = 1.05 * max(
        r["T_AC"] for arm in ["energy", "constraint"] for r in data["pre_threshold"][arm]
    )
    reports = {}
    arrays = {
        "frequency_hz": data["pre_threshold"]["derivative"][0]["f"],
        "incident_frequency_hz": ref[1],
        "incident_power": ref[2],
    }
    for variant in ["pre_threshold", "thresholded"]:
        fig = plt.figure(figsize=(width / 72, height / 72))
        axes = []
        reports[variant] = {}

        def text(x, y, value, fig=fig, **kw):
            return fig.text(x / width, 1 - y / height, value, **kw)

        for col, (arm, color, title) in enumerate(
            [
                ("derivative", "#D55E00", r"$\max\,(\eta_{\mathrm{r}}-\kappa D_R)$"),
                ("park", "#7B3294", r"$\max\,\eta_{\mathrm{r}}$ (ASW)"),
            ]
        ):
            rows = data[variant][arm]
            f = rows[0]["f"] / 1e12
            R = np.array([r["R"] for r in rows])
            eta = np.array([r["eta_r"] for r in rows])
            ac = np.array([r["T_AC"] for r in rows])
            best = int(np.argmax(eta))
            assert [r["seed"] for r in rows] == list(range(100))
            reports[variant][arm] = {
                "best_eta_seed": best,
                **{
                    k: {
                        "mean": float(np.mean([r[k] for r in rows])),
                        "median": float(np.median([r[k] for r in rows])),
                        "min": float(min(r[k] for r in rows)),
                        "max": float(max(r[k] for r in rows)),
                    }
                    for k in ["eta_r", "T_AC", "Rmin", "F_below_08"]
                },
            }
            for k, v in [("R", R), ("eta_r", eta), ("T_AC", ac), ("seed", np.arange(100))]:
                arrays[f"{variant}_{arm}_{k}"] = v
            group = boxes[col]

            def panel(name, group=group, fig=fig, axes=axes, arm=arm):
                x0, y0, x1, y1 = group[name]
                ax = fig.add_axes(
                    [x0 / width, (height - y1) / height, (x1 - x0) / width, (y1 - y0) / height]
                )
                axes.append(ax)
                ax.set_gid(f"{arm}-{name}")
                return ax

            text(
                (group["spectra"][0] + group["spectra"][2]) / 2,
                7.8,
                title,
                fontsize=8,
                ha="center",
                va="center",
                bbox={"boxstyle": "round,pad=.25", "fc": "white", "ec": color, "lw": 0.8},
            )
            for j, name in enumerate(["spectra", "quantile"]):
                ax = panel(name)
                for mark in [ref[3][0] / 1e12, 299.792458, ref[3][1] / 1e12]:
                    ax.axvline(mark, c=".6", ls="-.", lw=0.55, zorder=0)
                if j == 0:
                    for k in np.argsort(eta):
                        ax.plot(f, R[k], c=color, alpha=0.22, lw=0.35)
                    (line,) = ax.plot(f, R[best], c=BEST_COLOR, lw=1.3, zorder=3)
                    line.set_path_effects(
                        [effects.Stroke(linewidth=1.65, foreground="#151515"), effects.Normal()]
                    )
                    handles = [
                        Line2D([], [], color=color, lw=0.45, label="Opt. spectra"),
                        Line2D([], [], color=BEST_COLOR, lw=1.3, label="best"),
                    ]
                else:
                    lo, med, hi = np.quantile(R, [0.25, 0.5, 0.75], axis=0)
                    patch = ax.fill_between(
                        f, lo, hi, color=color, alpha=0.28, lw=0, label=r"$Q_{25}$-$Q_{75}$"
                    )
                    (line,) = ax.plot(f, med, c=color, lw=0.8, label=r"median ($Q_{50}$)")
                    handles = [line, patch]
                ax.plot(ref[1] / 1e12, ref[2], c="#d40300", ls="--", lw=0.65, zorder=4)
                ax.set(xlim=xlim, ylim=(0, 1.05), xticks=[250, 300, 350], yticks=[0, 0.5, 1])
                ax.tick_params(
                    labelsize=8, pad=2, width=0.8, length=3, labelbottom=j == 1, labelleft=col == 0
                )
                if col == 0:
                    ax.set_ylabel(r"$R(f)$", fontsize=9, labelpad=1.5)
                if j == 1:
                    ax.set_xlabel("frequency (THz)", fontsize=9, labelpad=1.5)
                ax.grid(color="#d7d0c8", alpha=0.45, lw=0.55)
                ax.legend(
                    handles=handles,
                    loc="lower center",
                    fontsize=8,
                    frameon=True,
                    framealpha=0.92,
                    edgecolor=".8",
                    handlelength=1.4,
                    handletextpad=0.35,
                    borderpad=0.25,
                    labelspacing=0.2,
                    borderaxespad=0.25,
                )
            for name, vals, color, limits, ticks in [
                ("eta", eta, ETA_COLOR, (0.65, 0.85), [0.65, 0.70, 0.75, 0.80, 0.85]),
                ("ac", ac, AC_COLOR, (0, tac_upper), [0, 2, 4, 6, 8, 10]),
            ]:
                assert np.all((vals >= limits[0]) & (vals <= limits[1]))
                ax = panel(name)
                add_paired_violin(ax, vals, 1, color)
                ax.scatter(np.ones(100), vals, s=10, c=color, alpha=0.35, lw=0, zorder=2)
                ax.scatter([1], [vals[best]], s=24, fc=BEST_COLOR, ec="#151515", lw=0.5, zorder=5)
                ax.set(
                    xlim=(0.7, 1.3),
                    ylim=limits,
                    yticks=ticks,
                    xticks=[1],
                    xticklabels=["seeds\n$n=100$"],
                )
                ax.tick_params(axis="y", labelsize=5, pad=2, width=0.8, length=3)
                ax.tick_params(axis="x", labelsize=8, pad=2, width=0.8, length=3)
                ax.grid(axis="y", color="#d7d0c8", alpha=0.45, lw=0.55)
                if name == "eta":
                    ax.text(0.77, 0.70, r"$\eta_{\mathrm{r}}$", fontsize=9, va="center")
                else:
                    ax.text(
                        1, 6, r"$\mathcal{T}_{\mathrm{AC}}$", fontsize=10, ha="center", va="center"
                    )
                    ax.axhline(1, c=".5", ls="--", lw=0.6, zorder=0)
            handles = [
                MetricLegendKey("seeds"),
                MetricLegendKey("mean"),
                Line2D(
                    [],
                    [],
                    ls="none",
                    marker="o",
                    mfc=BEST_COLOR,
                    mec="#151515",
                    mew=0.5,
                    markersize=4,
                ),
                MetricLegendKey("median"),
            ]
            fig.legend(
                handles=handles,
                labels=["seeds", "mean", "best", "median"],
                handler_map={MetricLegendKey: MetricLegendHandler()},
                loc="center",
                mode="expand",
                bbox_to_anchor=(
                    group["eta"][0] / width,
                    (height - 194) / height,
                    (group["ac"][2] - group["eta"][0]) / width,
                    25 / height,
                ),
                ncol=2,
                fontsize=8,
                frameon=True,
                framealpha=0.92,
                edgecolor=".8",
                borderaxespad=0,
                borderpad=0.35,
                handlelength=1.2,
                columnspacing=0.55,
                handletextpad=0.35,
                labelspacing=0.3,
            )
        text(2, 3, "(a)", fontsize=9, fontweight="bold", va="top")
        text(2, 169, "(b)", fontsize=9, fontweight="bold", va="top")
        text(
            9,
            235.87,
            "Time metrics",
            fontsize=10.5054,
            fontfamily="cmr10",
            rotation=90,
            ha="center",
            va="center",
        )
        for ax in axes:
            for spine in ax.spines.values():
                spine.set_linewidth(0.8015569)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for artist in [*axes, *fig.texts, *fig.legends]:
            b = artist.get_tightbbox(renderer)
            assert (
                b.x0 >= -1 and b.y0 >= -1 and b.x1 <= fig.bbox.x1 + 1 and b.y1 <= fig.bbox.y1 + 1
            ), b
        for ext in ["pdf", "svg", "png"]:
            fig.savefig(out / f"methods-{variant}.{ext}", dpi=300)
        plt.close(fig)
    np.savez_compressed(out / "plot-data.npz", **arrays)
    d = reports["pre_threshold"]["derivative"]
    s = reports["pre_threshold"]["park"]
    macros = {
        "DerivativeKappa": f"{coefficient:.7f}",
        "DerivativeBandLo": f"{ref[3][0] / 1e12:.3f}",
        "DerivativeBandHi": f"{ref[3][1] / 1e12:.3f}",
        "DerivativeTacMean": f"{d['T_AC']['mean']:.4f}",
        "DerivativeTacMedian": f"{d['T_AC']['median']:.4f}",
        "DerivativeTacMin": f"{d['T_AC']['min']:.3f}",
        "DerivativeTacMax": f"{d['T_AC']['max']:.3f}",
        "ASWTacMean": f"{s['T_AC']['mean']:.4f}",
        "ASWTacMedian": f"{s['T_AC']['median']:.4f}",
        "ASWEtaMean": f"{s['eta_r']['mean']:.4f}",
        "DerivativeBestSeed": str(d["best_eta_seed"]),
        "ASWBestSeed": str(s["best_eta_seed"]),
        "DerivativeFigureWidth": "1.0",
    }
    (out / "derivative-values.tex").write_text(
        "% Generated: original-duration T, full100 cohorts.\n"
        + "\n".join("\\newcommand{\\" + k + "}{" + v + "}" for k, v in macros.items())
        + "\n"
    )
    (out / "report.json").write_text(
        json.dumps(
            {
                "summary": reports,
                "style": style,
                "settings": settings,
                "original_figure_sha256": reference_hash,
                "script_sha256": sha(Path(__file__)),
                "axes_pdf_points": boxes,
                "canvas_pdf_points": [width, height],
                "original_canvas_pdf_points": [247, 288],
                "tac_limits": [0, tac_upper],
                "frequency_limits_thz": list(xlim),
                "note": "Original panel geometry retained. Native T; all100; yellow highest eta separately per method. ASW purple; AC diagnostic green.",
            },
            indent=2,
        )
        + "\n"
    )
    if a.article_dir:
        shutil.copy2(
            out / "methods-pre_threshold.pdf", a.article_dir / "images/derivative-demonstration.pdf"
        )
        shutil.copy2(out / "derivative-values.tex", a.article_dir / "derivative-values.tex")
    print(json.dumps(reports["pre_threshold"], indent=2))


if __name__ == "__main__":
    main()
