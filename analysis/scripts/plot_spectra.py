"""Plot the two saved reflectance spectra of each of the 500 short gratings.

Use native frequency samples within the trusted incident-power support.
The broadband evaluation of each ASW endpoint is indexed separately from
the optimization. Each PNG follows the corresponding raw design directory.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
import yaml
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

METHODS = {
    "energy": "Reflected energy",
    "constraint": "AC constraint",
    "penalty": "AC penalty",
    "derivative": "Derivative penalty",
    "park": "Adaptive spectral weighting",
}
STATES = {"pre_threshold": "Before binarization", "thresholded": "Binarized"}


def verified(base, row, name):
    path = (base / row["spectrum_result"] / name).resolve()
    path.relative_to(base)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != row["spectrum_files_sha256"][name]:
            raise ValueError(f"Spectrum input checksum mismatch at {path}")
    return path


def spectrum(path):
    with np.load(path, allow_pickle=False) as data:
        f = data["frequency_hz"]
        trusted = data["trusted_incident_mask"].astype(bool)
        r = data["reflectance_f"][trusted]
        incident_f = data["incident_monitor_frequency_hz"]
        power = data["incident_monitor_fft_power"]
    if not np.all(np.diff(np.flatnonzero(trusted)) == 1) or not np.isfinite(r).all():
        raise ValueError(f"Incomplete trusted spectrum at {path}")
    index = np.searchsorted(incident_f, f[trusted])
    np.testing.assert_array_equal(incident_f[index], f[trusted])
    return f[trusted] * 1e-12, r, power[index] / power.max()


class SpectrumPlot:
    """Reuse the common frequency grid and broadband reference for every design."""

    def __init__(self, frequency, power, center, edges):
        self.frequency = frequency
        self.power = power
        fig = Figure(figsize=(5.4, 4.35), dpi=140)
        self.canvas = FigureCanvasAgg(fig)
        ax = fig.add_axes((0.135, 0.225, 0.73, 0.625))
        incident = ax.twinx()
        ax.set_xlim(frequency[0], frequency[-1])
        ax.set_ylim(0, 1.05)
        incident.set_ylim(0, 1.05)
        ax.set_xticks([260, 280, 300, 320, 340])
        ax.set_xlabel("Frequency (THz)")
        ax.set_ylabel(
            r"$R(f)=|\hat E_{\mathrm{r}}(f)|^2/|\hat E_{\mathrm{inc}}(f)|^2$", color="tab:blue"
        )
        incident.set_ylabel("Normalized incident power", color="tab:red")
        ax.grid(True, alpha=0.3)
        fig.text(0.5, 0.95, "Reflectance", ha="center", va="center", fontsize=13)
        self.caption = fig.text(0.5, 0.892, "", ha="center", va="center", fontsize=9.5)
        (self.line,) = ax.plot([], [], color="tab:blue", linewidth=1.5, label=r"$R(f)$")
        mid = ax.axvline(center, linestyle="--", linewidth=1.1, color="k", label=r"$f_0$")
        edge = ax.axvline(
            edges[0], linestyle="-.", linewidth=1, color="k", label="Half-power limits"
        )
        ax.axvline(edges[1], linestyle="-.", linewidth=1, color="k")
        (source,) = incident.plot(
            frequency, power, color="tab:red", linestyle="--", linewidth=1.2, label="Incident power"
        )
        fig.legend(
            handles=[self.line, source, mid, edge],
            ncol=4,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.012),
            columnspacing=1.2,
            fontsize=8.5,
            frameon=False,
        )
        self.ax = ax
        self.fig = fig
        self.canvas.draw()
        self.background = self.canvas.copy_from_bbox(fig.bbox)

    def save(self, path, f, r, power, label, eta):
        np.testing.assert_array_equal(f, self.frequency)
        np.testing.assert_allclose(power, self.power, rtol=1e-12, atol=1e-14)
        if r.min() < 0 or r.max() > 1.05 or not np.isfinite(eta):
            raise ValueError(f"Value outside plotting limits for {path}")
        self.canvas.restore_region(self.background)
        self.line.set_data(f, r)
        self.caption.set_text(rf"{label}  ·  $\eta_{{\mathrm{{r}}}}={eta:.3f}$")
        self.ax.draw_artist(self.line)
        self.fig.draw_artist(self.caption)
        pixels = np.asarray(self.canvas.buffer_rgba())
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pixels).save(path, compress_level=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    mpl.rcParams["text.usetex"] = False
    base, out = args.data_dir.resolve(), args.output_dir.resolve()
    if out.is_relative_to(base):
        parser.error("Choose an output directory outside the dataset")
    rows = json.loads((base / "index/short-runs.json").read_bytes())
    expected = {(arm, seed) for arm in METHODS for seed in range(100)}
    if len(rows) != len(expected) or {(r["arm"], r["seed"]) for r in rows} != expected:
        raise ValueError("Expected five complete 100-start ensembles")
    band = json.loads((base / "output/publication/validation/band/verification.json").read_bytes())
    edges = np.asarray(band["short_target_band_hz"]) * 1e-12
    first = yaml.safe_load(verified(base, rows[0], "run.yaml").read_bytes())
    center = first["derived"]["source_f0_hz"] * 1e-12
    plot = None
    targets = set()
    for row in rows:
        report = json.loads(verified(base, row, "summary.json").read_bytes())
        for state, description in STATES.items():
            src = verified(base, row, f"{state}/reflectance_frequency.npz")
            target = (out / row["raw_result"] / state / "reflectance_frequency.png").resolve()
            target.relative_to(out)
            if target in targets:
                raise ValueError(f"Duplicate target {target}")
            targets.add(target)
            f, r, power = spectrum(src)
            if plot is None:
                plot = SpectrumPlot(f, power, center, edges)
            metrics = report["evaluations"][state]["metrics"]
            label = f"{METHODS[row['arm']]}  ·  Seed {row['seed']}  ·  {description}"
            plot.save(target, f, r, power, label, metrics["eta_r"])
        if len(targets) % 100 == 0:
            print(f"Wrote {len(targets)} spectra", flush=True)


if __name__ == "__main__":
    main()
