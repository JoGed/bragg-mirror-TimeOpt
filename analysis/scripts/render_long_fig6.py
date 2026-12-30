#!/usr/bin/env python3
"""Recreate Fig. 6's layout from saved binary geometries and spectra, without FDTD."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from paper_plot_style import (
    AC_PENALTY_SPECTRUM,
    ARTICLE_COLUMN_WIDTH_PT,
    ARTICLE_SPECTRUM_HEIGHT_PT,
    ARTICLE_SPECTRUM_X_PT,
    ENERGY_ONLY_SPECTRUM,
    INCIDENT_SPECTRUM,
    SPECTRAL_LINEWIDTH,
    apply_paper_style,
)
from scientific_notation import MAX_ETA, TAC


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def render(
    parent,
    reconstructed,
    energy,
    output,
    solver_source,
    label,
    geometry_run=None,
    initial_validation=None,
    font_dir=None,
    show_initial=False,
    panel_labels="centered",
    article_penalty_style=False,
):
    sys.path.insert(0, str(solver_source / "src"))
    from grating.reconstruction import fit_and_reconstruct
    from grating.resample import resample_density

    output.mkdir(parents=True, exist_ok=True)
    inputs = []

    def load(run, name):
        # Fixed-design validation stores a compact native frequency window.
        # Read that saved result directly; never substitute an earlier control.
        if name == "reflectance_frequency" and (run / "validation.json").is_file():
            p = run / "thresholded.npz"
            inputs.append(p)
            with np.load(p, allow_pickle=False) as d:
                return {
                    "frequency_hz": d["frequency_hz"].copy(),
                    "reflectance_f": d["reflectance"].copy(),
                }
        p = run / "thresholded" / f"{name}.npz"
        inputs.append(p)
        with np.load(p, allow_pickle=False) as d:
            return {k: d[k].copy() for k in d.files}

    d = load(geometry_run or parent, "density")
    x, rho = d["x_nm"], d["density"]
    local, model, filling, fit = fit_and_reconstruct(x, rho, phase_samples=2048)
    if reconstructed is not None:
        saved_fit = load(reconstructed, "density")["density"]
        expected_fit = resample_density(fit["density"], len(saved_fit), method="nearest")
        if not np.array_equal(saved_fit, expected_fit):
            raise ValueError(
                "The evaluated reconstruction differs from the geometry shown; refusing plot."
            )
    np.savez_compressed(output / "reconstructed_design.npz", density=fit["density"], x_nm=x)
    params = {
        "G_fit": model.to_metadata(),
        "filling": filling.to_metadata(),
        "pixel_mismatch_fraction": float(fit["pixel_mismatch_fraction"]),
        "phase_offset_rad": float(fit["phase_offset_rad"]),
        "local_G_rms_residual": float(
            np.sqrt(
                np.mean(
                    (
                        local["G_local_rad_per_um"]
                        - np.interp(local["x_local_nm"], x, fit["G_fit_rad_per_um"])
                    )
                    ** 2
                )
            )
        ),
    }
    np.savez_compressed(
        output / "fit-data.npz",
        x_nm=x,
        rho_original=rho,
        G_local=local["G_local_rad_per_um"],
        x_local_nm=local["x_local_nm"],
        rho_reconstructed=fit["density"],
        G_fit=fit["G_fit_rad_per_um"],
    )
    style_metadata = apply_paper_style(font_dir=font_dir)
    # Measured vector spine coordinates from supplied g-fit.pdf (252 x 247 pt).
    # Preserve physical axes sizes; reserve 12 pt between groups and 14 pt below
    # for the reviewer's centered panel letters. Never mirror physical geometry.
    width_pt, height_pt = ARTICLE_COLUMN_WIDTH_PT, 273.0
    left_pt, right_pt = ARTICLE_SPECTRUM_X_PT
    fig = plt.figure(figsize=(width_pt / 72, height_pt / 72))
    axes = []
    for top, bottom in [
        (12.3634, 30.0353),
        (41.3400, 96.4649),
        (107.7736, 125.4455),
        (234.1013 - ARTICLE_SPECTRUM_HEIGHT_PT, 234.1013),
    ]:
        axes.append(
            fig.add_axes(
                [
                    left_pt / width_pt,
                    (height_pt - bottom) / height_pt,
                    (right_pt - left_pt) / width_pt,
                    (bottom - top) / height_pt,
                ]
            )
        )
    length = model.length_nm / 1000
    for ax, values, text in [
        (axes[0], rho, "TopOpt"),
        (axes[2], fit["density"], "fit-reconstructed"),
    ]:
        ax.imshow(
            values[None, :],
            extent=(0, length, 0, 1),
            aspect="auto",
            cmap="gray_r",
            vmin=0,
            vmax=1,
            interpolation="nearest",
        )
        ax.set(yticks=[], xlim=(0, length))
        ax.tick_params(direction="out", labelbottom=False)
        # Original Fig. 6 uses a separate grayscale key rather than a rho axis.
        bar = fig.add_axes([0.087, ax.get_position().y0, 0.020, ax.get_position().height])
        bar.imshow(
            np.linspace(0, 1, 64)[:, None],
            origin="lower",
            cmap="gray_r",
            aspect="auto",
            extent=[0, 1, 0, 1],
        )
        bar.set(xticks=[], yticks=[0, 1], ylabel=r"$\rho$")
        bar.tick_params(axis="y", length=0, pad=1, labelsize=8)
        bar.yaxis.labelpad = 1
        ax.text(
            0.98,
            0.5,
            text,
            transform=ax.transAxes,
            ha="right",
            va="center",
            bbox={
                "boxstyle": "round,pad=.2",
                "facecolor": "white",
                "alpha": 0.95,
                "edgecolor": ".3" if text == "TopOpt" else "#2a788e",
                "linewidth": 0.8,
            },
        )
    axes[0].tick_params(labelbottom=False)
    g = axes[1]
    g.plot(
        np.asarray(local["x_local_nm"]) / 1000,
        local["G_local_rad_per_um"],
        "o",
        ms=2.4,
        mfc="white",
        mew=0.5,
        c="#566573",
        label=r"(1) local $G(x_i)$",
    )
    g.plot(
        x / 1000, fit["G_fit_rad_per_um"], c="#2a788e", alpha=0.6, lw=1.1, label="(2) linear fit"
    )
    g.set(xlim=(0, length), ylabel=r"$G(x_i)$ (rad/$\mu$m)")
    g.yaxis.labelpad = 2
    g.tick_params(direction="out", pad=2)
    g.tick_params(labelbottom=False)
    cfg_path = parent / "run.yaml"
    inputs.append(cfg_path)
    cfg = yaml.safe_load(cfg_path.read_text())["config"]
    for run in [reconstructed, energy]:
        if run is None:
            continue
        if (run / "validation.json").is_file():
            path = run / "validation.json"
            other = json.loads(path.read_text())["settings"]
        else:
            path = run / "run.yaml"
            other = yaml.safe_load(path.read_text())["config"]
        inputs.append(path)
        for key in ["grid", "geometry", "source", "materials"]:
            if other[key] != cfg[key]:
                raise ValueError(
                    f"Unmatched {key} between parent and {run}; use a common evaluation setup."
                )
    fc = 299792458 / cfg["source"]["center_wavelength"]
    nominal_bounds = fc * (1 + np.array([-1, 1]) * cfg["source"]["fwhm_fraction"] / 2)
    spectrum = load(parent, "reflectance_frequency")
    source_f = spectrum["incident_monitor_frequency_hz"]
    source_p = spectrum["incident_monitor_fft_power"] / spectrum["incident_monitor_fft_power"].max()
    above = np.flatnonzero(source_p >= 0.5)
    lo, hi = int(above[0]), int(above[-1])
    assert lo > 0 and hi + 1 < len(source_f)
    bounds = np.array(
        [
            np.interp(0.5, source_p[lo - 1 : lo + 1], source_f[lo - 1 : lo + 1]),
            np.interp(0.5, source_p[hi : hi + 2][::-1], source_f[hi : hi + 2][::-1]),
        ]
    )
    neff = (
        np.sqrt(cfg["materials"]["eps_background"]) + np.sqrt(cfg["materials"]["eps_design"])
    ) / 2
    g_bounds = 4 * np.pi * neff * bounds / 299792458 * 1e-6
    for value, name, xpos, align in zip(
        g_bounds, [r"$G_{\mathrm{lo}}$", r"$G_{\mathrm{hi}}$"], [0.93, 0.64], ["right", "left"]
    ):
        g.axhline(value, c=".4", ls=":", lw=0.9)
        g.text(xpos * length, value + 0.14, name, color=".4", ha=align, va="bottom", fontsize=8)
    g.set_yticks([12, 14, 16, 18])
    g.legend(frameon=True, framealpha=0.92, loc="upper left", borderpad=0.25, handlelength=1.7)
    axes[2].tick_params(labelbottom=True, direction="out", pad=2)
    axes[2].set_xlabel(r"$x$ ($\mu$m)", labelpad=1)
    ax = axes[3]
    if initial_validation is not None:
        settings_path = initial_validation / "validation.json"
        inputs.append(settings_path)
        initial_settings = json.loads(settings_path.read_text())["settings"]
        for key in ["grid", "geometry", "source", "materials"]:
            if initial_settings[key] != cfg[key]:
                raise ValueError(f"Initial spectrum has unmatched {key}")
        initial_path = initial_validation / "thresholded.npz"
        inputs.append(initial_path)
        with np.load(initial_path) as z:
            shown_initial = (z["frequency_hz"] >= 240e12) & (z["frequency_hz"] <= 360e12)
            ax.plot(
                z["frequency_hz"][shown_initial] / 1e12,
                z["reflectance"][shown_initial],
                color=".75",
                ls=":",
                lw=0.7,
                label="shared initial",
                visible=show_initial,
            )
    if article_penalty_style:
        choices = [
            (parent, f"TopOpt ({TAC} pen.)", AC_PENALTY_SPECTRUM),
            (reconstructed, "fit-reconstructed", {"color": ".24", "ls": (0, (5, 2)), "lw": 0.85}),
            (energy, f"{MAX_ETA} only", ENERGY_ONLY_SPECTRUM),
        ]
        incident_style = INCIDENT_SPECTRUM
    else:
        choices = [
            (energy, r"$\max\eta_{\mathrm{r}}$", {"color": ".55", "ls": "-", "lw": 0.60}),
            (parent, "(1) TopOpt", {"color": "#151515", "ls": "-", "lw": SPECTRAL_LINEWIDTH}),
            (
                reconstructed,
                "(2) fit-reconstructed",
                {"color": "#2a788e", "ls": ":", "lw": SPECTRAL_LINEWIDTH},
            ),
        ]
        incident_style = {"color": "#D40300", "ls": "--", "lw": 0.9}
    for run, name, line_style in choices:
        if run is None:
            continue
        z = spectrum if run == parent else load(run, "reflectance_frequency")
        shown = (z["frequency_hz"] >= 240e12) & (z["frequency_hz"] <= 360e12)
        ax.plot(
            z["frequency_hz"][shown] / 1e12,
            z["reflectance_f"][shown],
            label=name,
            **line_style,
        )
    f = spectrum["incident_monitor_frequency_hz"] / 1e12
    power = spectrum["incident_monitor_fft_power"]
    shown = (f >= 240) & (f <= 360)
    ax.plot(f[shown], (power / power.max())[shown], label="inc. spectrum", **incident_style)
    for val, name, y in zip(
        [*bounds / 1e12, fc / 1e12],
        [r"$f_{\mathrm{lo}}$", r"$f_{\mathrm{hi}}$", r"$f_0$"],
        [0.66, 0.66, 0.70],
    ):
        ax.axvline(val, c=".4", ls="--" if name == r"$f_0$" else ":", lw=0.7, zorder=0)
        ax.text(
            val + (5 if name == r"$f_{\mathrm{lo}}$" else 1.3),
            y,
            name,
            color=".4",
            ha="left",
            fontsize=8,
        )
    ax.set(
        xlim=(242.2, 357.4),
        ylim=(0, 1.05),
        yticks=[0, 0.5, 1],
        xlabel="frequency (THz)",
        ylabel=r"$R(f)$",
    )
    ax.grid(alpha=0.16)
    pairs = [
        (line, line.get_label())
        for line in ax.lines
        if line.get_visible() and not line.get_label().startswith("_")
    ]
    handles, texts = map(list, zip(*pairs))
    preferred = (
        [name for _, name, _ in choices]
        if article_penalty_style
        else ["(1) TopOpt", "(2) fit-reconstructed", "inc. spectrum"]
    )
    order = [texts.index(t) for t in preferred if t in texts]
    order += [i for i in range(len(texts)) if i not in order]
    ax.legend(
        [handles[i] for i in order],
        [texts[i] for i in order],
        frameon=True,
        fancybox=False,
        framealpha=0.92,
        loc="lower center",
        ncol=2 if energy else 1,
        borderpad=0.25,
        columnspacing=0.8,
        handlelength=1.8,
    )
    if panel_labels == "upper-left":
        fig.text(
            0.018, 1 - 5.5 / height_pt, "(a)", ha="left", va="center", fontsize=9, fontweight="bold"
        )
        fig.text(
            0.018,
            1 - 162.5 / height_pt,
            "(b)",
            ha="left",
            va="center",
            fontsize=9,
            fontweight="bold",
        )
    else:
        fig.text(0.565, 1 - 157 / height_pt, "(a)", ha="center", va="center", fontsize=9)
        fig.text(0.565, 1 - 268 / height_pt, "(b)", ha="center", va="center", fontsize=9)
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(output / f"fig6-reconstruction.{ext}", dpi=240)
    plt.close(fig)
    if energy is not None:
        e = load(energy, "reflectance_frequency")
        shown_e = (e["frequency_hz"] >= 240e12) & (e["frequency_hz"] <= 360e12)
        fig, ax = plt.subplots(figsize=(3.48, 2.4))
        fig.subplots_adjust(left=0.17, right=0.98, bottom=0.23, top=0.90)
        ax.plot(
            e["frequency_hz"][shown_e] / 1e12,
            e["reflectance_f"][shown_e],
            c=".2",
            lw=1,
            label=r"$\max\eta_{\mathrm{r}}$",
        )
        ax.plot(
            f[shown], (power / power.max())[shown], c="red", ls="--", lw=0.8, label="Inc. spectrum"
        )
        for val in [*bounds / 1e12, fc / 1e12]:
            ax.axvline(val, c=".6", ls=":", lw=0.6, zorder=0)
        ax.set(
            xlim=(242.2, 357.4),
            ylim=(0, 1.05),
            yticks=[0, 0.5, 1],
            xlabel="Frequency (THz)",
            ylabel=r"Reflectance $R$",
        )
        ax.grid(alpha=0.16)
        ax.legend(frameon=False, fontsize=8, loc="lower center")
        for ext in ["pdf", "svg", "png"]:
            fig.savefig(output / f"energy-control.{ext}", dpi=240)
        plt.close(fig)
    params.update(
        {
            "input_sha256": {str(p): digest(p) for p in inputs},
            "simulation_performed": False,
            "spectral_fit_evaluated": reconstructed is not None,
            "article_penalty_style": article_penalty_style,
            "shared_initial_spectrum_included": initial_validation is not None and show_initial,
            "shared_initial_setup_verified": initial_validation is not None,
            "nominal_band_hz": nominal_bounds.tolist(),
            "plotted_source_half_power_edges_hz": bounds.tolist(),
            "source_script_sha256": digest(Path(__file__)),
            "geometry_algorithm_sha256": digest(solver_source / "src/grating/reconstruction.py"),
            "style": {
                **style_metadata,
                "original_axes_measured_pt": True,
                "historical_style_source": "paper_plots.py (05ba88c)",
                "supplied_figure": "g-fit.pdf",
                "panel_labels": panel_labels,
                "mirrored": False,
            },
        }
    )
    (output / "fit-summary.json").write_text(json.dumps(params, indent=2) + "\n")
    return params


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent-run", type=Path, required=True)
    p.add_argument("--reconstructed-run", type=Path)
    p.add_argument(
        "--energy-run",
        type=Path,
        help="Saved result directory, or fixed-design validation directory with validation.json and thresholded.npz.",
    )
    p.add_argument(
        "--initial-validation-dir",
        type=Path,
        help="Saved common-grid initial-design validation; no additional field solve.",
    )
    p.add_argument(
        "--geometry-run",
        type=Path,
        help="Fit on this fixed optimization grid; spectra still use --parent-run.",
    )
    p.add_argument("--solver-source", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--label", default=r"$+\mathcal{T}_{\mathrm{AC}}$ penalty")
    p.add_argument(
        "--font-dir",
        type=Path,
        help="Directory containing licensed Times font files; fonts are registered only for this rendering process.",
    )
    p.add_argument(
        "--show-initial",
        action="store_true",
        help="Optional additional curve; absent from the original Figure 6 and hidden by default.",
    )
    p.add_argument(
        "--panel-labels",
        choices=["centered", "upper-left"],
        default="centered",
        help="Panel-letter placement; upper-left uses bold labels matching the article.",
    )
    p.add_argument(
        "--article-penalty-style",
        action="store_true",
        help="Emphasize the AC-penalized parent in the article's Fig. 6 comparison.",
    )
    a = p.parse_args()
    print(
        json.dumps(
            render(
                a.parent_run,
                a.reconstructed_run,
                a.energy_run,
                a.output_dir,
                a.solver_source,
                a.label,
                a.geometry_run,
                a.initial_validation_dir,
                a.font_dir,
                a.show_initial,
                a.panel_labels,
                a.article_penalty_style,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
