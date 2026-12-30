#!/usr/bin/env python3
"""Assemble concise reading assets from saved results; never call a field solver."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from paper_plot_style import apply_paper_style


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--long-dir", type=Path, help="Saved long campaign; defaults to filtered study"
    )
    parser.add_argument(
        "--long-assets-dir",
        type=Path,
        help="Directory containing the long-grating spectra and metrics",
    )
    args = parser.parse_args()
    root, out = args.workspace_root.resolve(), args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    inputs = {}

    def track(path):
        path = Path(path)
        path = root / path
        inputs[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    def csv(path):
        return pd.read_csv(track(root / path))

    def table(name, columns, header, rows):
        text = [r"\begin{tabular}{@{}" + columns + r"@{}}\toprule", header + r"\\\midrule"]
        text.extend(" & ".join(row) + r"\\" for row in rows)
        text.append(r"\bottomrule\end{tabular}")
        (out / name).write_text("\n".join(text) + "\n")

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.5,
            "axes.labelsize": 9,
            "legend.fontsize": 7.5,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    apply_paper_style()
    campaign = (args.long_dir or root / "output/publication/long_grating/optimization").resolve()
    long_root = (args.long_assets_dir or campaign.parent / "metrics/long-assets").resolve()
    manifest = json.loads(track(long_root / "manifest.json").read_text())
    assert manifest["all_final_validation_checks_pass"]
    metrics = csv(long_root / "metrics.csv")
    labels = {
        "initial": "Initial",
        "energy": r"$\max\eta_{\rm r}$",
        "penalty": r"+$\mathcal{T}_{\rm AC}$ pen.",
        "constraint": r"+$\mathcal{T}_{\rm AC}\leq1$ constr.",
    }
    colors = {"initial": ".65", "energy": ".2", "penalty": "#2a788e", "constraint": "#762a83"}
    spectra = {}
    for arm in labels:
        path = next(
            Path(p)
            for p in manifest["input_sha256"]
            if f"/{arm}/h4_T8/" in p and p.endswith("/thresholded.npz")
        )
        with np.load(track(path), allow_pickle=False) as data:
            f, r = data["frequency_hz"], data["reflectance"]
        mask = (f >= 242.2e12) & (f <= 357.4e12)
        spectra[arm] = (f[mask] / 1e12, r[mask])
        selected = (f >= manifest["nominal_band_hz"][0]) & (f <= manifest["nominal_band_hz"][1])
        expected = metrics[(metrics.arm == arm) & (metrics.variant == "thresholded")].iloc[0]
        assert np.isclose(r[selected].min(), expected.minimum_sampled_R, rtol=0, atol=1e-12)
    path = next(Path(p) for p in manifest["input_sha256"] if p.endswith("/reference.npz"))
    with np.load(track(path), allow_pickle=False) as data:
        signal, dt = data["incident_signal"], float(data["dt"])
    f = np.fft.rfftfreq(len(signal), dt)
    p = abs(np.fft.rfft(signal)) ** 2
    p /= p.max()
    source_mask = (f >= 242.2e12) & (f <= 357.4e12)
    fig, ax = plt.subplots(figsize=(3.48, 2.65))
    for arm, label in labels.items():
        ax.plot(
            *spectra[arm],
            color=colors[arm],
            ls=":" if arm == "initial" else "-",
            lw=0.75 if arm != "initial" else 0.6,
            label=label,
        )
    ax.plot(f[source_mask] / 1e12, p[source_mask], "--", color="red", lw=0.8, label="Inc. spectrum")
    for x in [*manifest["nominal_band_hz"], 299.792458e12]:
        ax.axvline(x / 1e12, color=".7", ls=":", lw=0.65, zorder=0)
    ax.set(
        xlim=(242.2, 357.4),
        ylim=(0, 1.05),
        yticks=[0, 0.5, 1],
        xlabel="Frequency (THz)",
        ylabel=r"Reflectance $R$",
    )
    ax.grid(alpha=0.15)
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.subplots_adjust(left=0.15, right=0.99, bottom=0.19, top=0.72)
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(out / f"long-binary.{ext}", dpi=220)
    plt.close(fig)
    rows = []
    for arm, label in labels.items():
        r = metrics[(metrics.arm == arm) & (metrics.variant == "thresholded")].iloc[0]
        rows.append([label, f"{r.eta_r:.5f}", f"{r.minimum_sampled_R:.5f}", f"{r.T_AC:.5f}"])
    table(
        "long-binary-metrics.tex",
        "lrrr",
        r"Binarized design & $\eta_{\rm r}$ & $R_{\min}$ & $\TAC$",
        rows,
    )
    resolution_rows = []
    for arm in labels:
        for level in ["T1", "T2", "T4", "T8", "h2_T8", "h4_T8", "boundary_T8"]:
            receipt = json.loads(track(campaign / f"jobs/long/{arm}/{level}/done.json").read_text())
            assert receipt["scientific_pass"]
            path = campaign / receipt["attempt"] / "validation.json"
            record = json.loads(track(path).read_text())
            assert inputs[str(path)] == receipt["files"][str(path.relative_to(campaign))]
            resolution_rows.extend({"arm": arm, "level": level, **row} for row in record["rows"])
    resolution = pd.DataFrame(resolution_rows)
    resolution.to_csv(out / "long-resolution-scalars.csv", index=False)
    rows = []
    for level, title in [
        ("T4", "10 nm, $4T$"),
        ("T8", "10 nm, $8T$"),
        ("h2_T8", "5 nm, $8T$"),
        ("h4_T8", "2.5 nm, $8T$"),
    ]:
        part = resolution[
            (resolution.level == level) & (resolution.variant == "thresholded")
        ].set_index("arm")
        rows.append(
            [
                title,
                *[
                    f"{part.loc[arm, 'minimum_sampled_R']:.5f}"
                    for arm in ["energy", "penalty", "constraint"]
                ],
            ]
        )
    table(
        "long-resolution.tex",
        "lrrr",
        r"FDTD reevaluation & $\max\eta_{\rm r}$ & Penalty & Constraint",
        rows,
    )
    # Actual fixed-grid time refinements of the NEW 650-update energy output.
    # Native samples only: no interpolation or zero padding is used.
    time_spectra = {}
    for level in ["T1", "T2", "T4", "T8"]:
        candidates = list((campaign / "jobs/long/energy" / level).glob("attempt-*/thresholded.npz"))
        assert len(candidates) == 1, f"Ambiguous saved duration artifact: {level}"
        with np.load(track(candidates[0]), allow_pickle=False) as data:
            time_spectra[level] = (data["frequency_hz"] / 1e12, data["reflectance"])
    f8, r8 = time_spectra["T8"]
    band = (f8 >= manifest["nominal_band_hz"][0] / 1e12) & (
        f8 <= manifest["nominal_band_hz"][1] / 1e12
    )
    center = float(f8[band][np.argmin(r8[band])])
    fig, axes = plt.subplots(2, 1, figsize=(3.48, 3.6))
    duration_checks = []
    # Draw the widest, lightest strokes first so coincident curves retain visible edges.
    duration_styles = (
        ("T1", "$T$", "#c0dbdf", (1.90, 4.0), 0.70),
        ("T2", "$2T$", "#8dbcc4", (1.46, 3.0), 0.83),
        ("T4", "$4T$", "#448995", (1.02, 2.0), 0.92),
        ("T8", "$8T$", "#194552", (0.60, 0.95), 1.0),
    )
    panel_limits = ((242.2, 357.4), (center - 1.0, center + 1.0))
    for level, label, color, widths, opacity in duration_styles:
        ft, rt = time_spectra[level]
        for ax, limits, width in zip(axes, panel_limits, widths):
            select = (ft >= limits[0]) & (ft <= limits[1])
            ax.plot(
                ft[select], rt[select], color=color, ls="-", lw=width, alpha=opacity, label=label
            )
            ax.set_xlim(*limits)
        # Stored arrays are source-masked, so their first retained FFT bin differs.
        # Match integer bin offsets, then require frequency equality explicitly.
        indices = np.rint((ft - f8[0]) / (f8[1] - f8[0])).astype(int)
        assert indices.min() >= 0 and indices.max() < len(f8)
        assert np.allclose(ft, f8[indices], rtol=1e-12, atol=1e-10)
        shared = (ft >= manifest["nominal_band_hz"][0] / 1e12) & (
            ft <= manifest["nominal_band_hz"][1] / 1e12
        )
        duration_checks.append(
            {
                "level": level,
                "maximum_common_bin_difference_from_T8": float(
                    np.max(abs(rt[shared] - r8[indices][shared]))
                ),
            }
        )
    f1, r1 = time_spectra["T1"]
    detail_samples = (f1 >= center - 1.0) & (f1 <= center + 1.0)
    axes[1].plot(
        f1[detail_samples],
        r1[detail_samples],
        ls="none",
        marker="o",
        ms=2.3,
        mew=0.45,
        mfc="none",
        mec="#557d87",
        zorder=4,
    )
    axes[0].plot(
        f[source_mask] / 1e12, p[source_mask], color="red", ls="--", lw=0.75, label="Inc. spectrum"
    )
    for x in [*manifest["nominal_band_hz"], 299.792458e12]:
        axes[0].axvline(x / 1e12, color=".7", ls=":", lw=0.6, zorder=0)
    axes[0].set(ylim=(0, 1.05), yticks=[0, 0.5, 1])
    axes[0].legend(
        ncol=5,
        fontsize=7.5,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        handlelength=1.5,
        handletextpad=0.45,
        columnspacing=0.85,
        frameon=False,
    )
    axes[0].text(
        0.97,
        0.10,
        r"(a) $\max\eta_{\rm r}$, binarized",
        transform=axes[0].transAxes,
        ha="right",
        fontsize=8,
    )
    axes[1].set_title("(b) Deepest dip; native samples", fontsize=8.5)
    from matplotlib.ticker import MaxNLocator

    axes[1].xaxis.set_major_locator(MaxNLocator(4))
    axes[1].set_ylim(0.6, 1.01)
    for ax in axes:
        ax.set(xlabel="Frequency (THz)", ylabel=r"Reflectance $R$")
        ax.grid(alpha=0.15)
    fig.subplots_adjust(left=0.16, right=0.99, bottom=0.13, top=0.84, hspace=0.78)
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(out / f"long-duration-overlay.{ext}", dpi=220)
    plt.close(fig)
    (out / "duration-overlay-checks.json").write_text(
        json.dumps(
            {
                "design": "new 650-update energy-only output, binarized",
                "mesh_nm": 10,
                "T_ps": 6.3377178085428545,
                "deepest_dip_THz": center,
                "checks": duration_checks,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
