"""Plot the broadband design scan and the incident powers for one archived ASW update."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch
from paper_plot_style import INCIDENT_SPECTRUM, apply_paper_style


def render(data_dir, out):
    source = data_dir / "scan-and-pulse.npz"
    style = apply_paper_style()
    purple = "#7B3294"
    gaussian_edge = "#9F77AC"
    # Keep the pale lilac on white while allowing the broadband dashes to show through.
    gaussian_fill = to_rgba("#BB95CA", alpha=0.34)
    with np.load(source, allow_pickle=False) as z:
        frequency = z["frequency_hz"] / 1e12
        centers = z["centers_hz"] / 1e12
        low, mid, high = z["band_divisions_hz"] / 1e12
        xlim = z["xlim_hz"] / 1e12
        r = z["reflectance"]
        pb, pw, gaussians = z["broadband_power"], z["adapted_power"], z["gaussian_terms"]

    fig, (scan, power) = plt.subplots(2, 1, sharex=True, figsize=(3.48, 2.25))
    fig.subplots_adjust(left=0.145, right=0.987, bottom=0.18, top=0.886, hspace=0.56)
    for ax, letter, title in [(scan, "(a)", "Broadband scan"), (power, "(b)", "Incident spectra")]:
        ax.set_xlim(*xlim)
        ax.axvspan(xlim[0], low, color=".95", lw=0, zorder=-1)
        ax.axvspan(high, xlim[1], color=".95", lw=0, zorder=-1)
        ax.text(
            0, 1.04, letter, transform=ax.transAxes, va="bottom", fontweight="bold", fontsize=8.3
        )
        ax.text(0.087, 1.04, title, transform=ax.transAxes, va="bottom", fontsize=8.3)
    for edge in (low, mid, high):
        scan.axvline(edge, color=".68", ls=":", lw=0.55, zorder=0)
    scan.plot(frequency, r, color=".16", lw=0.85)
    dips = np.interp(centers, frequency, r)
    scan.plot(
        centers,
        dips,
        "o",
        markersize=6.0,
        markerfacecolor="none",
        markeredgecolor=purple,
        markeredgewidth=1.0,
        label="Identified minima",
        zorder=3,
    )
    # Leave room for the open circle around the near-zero minimum.
    scan.set(ylabel=r"$R(f)$", ylim=(-0.09, 1.05), yticks=[0, 0.5, 1])
    scan.tick_params(labelbottom=False)
    scan.legend(
        loc="lower right",
        bbox_to_anchor=(0.91, 0.06),
        frameon=False,
        fontsize=7.4,
        handlelength=1.05,
        handletextpad=0.4,
        borderaxespad=0,
        borderpad=0.12,
    )

    broadband_style = {**INCIDENT_SPECTRUM, "linewidth": 0.68, "alpha": 0.67, "zorder": 0}
    (broad_line,) = power.plot(frequency, pb, label=r"Broadband $B$", **broadband_style)
    for component in gaussians:
        power.fill_between(frequency, 0, component, color=gaussian_fill, lw=0, zorder=1)
        power.plot(frequency, component, color=gaussian_edge, lw=0.57, zorder=2)
    (adapted_line,) = power.plot(
        frequency, pw, label=r"Adapted $W$", color=purple, lw=1.05, zorder=4
    )
    terms = Patch(facecolor=gaussian_fill, edgecolor=gaussian_edge, lw=0.55, label="Gaussian terms")
    power.legend(
        handles=[broad_line, adapted_line, terms],
        loc="upper right",
        bbox_to_anchor=(0.91, 1.0),
        borderaxespad=0.24,
        borderpad=0.12,
        handlelength=1.35,
        handletextpad=0.45,
        fontsize=7.4,
        labelspacing=0.16,
        frameon=True,
        facecolor="white",
        edgecolor="none",
    )
    power.set(
        ylabel="Relative power",
        xlabel="frequency (THz)",
        yticks=[0, 1, 2, 3, 4],
        ylim=(0, max(4.08, pw.max() * 1.10)),
        xticks=[260, 280, 300, 320, 340],
    )
    power.yaxis.set_label_coords(-0.105, 0.5)
    scan.yaxis.set_label_coords(-0.105, 0.5)
    power.xaxis.labelpad = 1.5
    for ax in (scan, power):
        ax.tick_params(length=2.7, width=0.65, pad=2.0)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "asw-pulse-example.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(out / "asw-pulse-example.png", dpi=240)
    plt.close(fig)
    (out / "figure-settings.json").write_text(
        json.dumps(
            {
                "data_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "renderer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "source_limits_thz": xlim.tolist(),
                "figure_inches": [3.48, 2.25],
                "power_normalization": "Each curve divided by the original B peak source power",
                "broadband_reference_style": broadband_style,
                "gaussian_fill_rgba": gaussian_fill,
                "unshaded_target_band_thz": [low, high],
                "style": style,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    render(args.input_dir, args.output_dir)
