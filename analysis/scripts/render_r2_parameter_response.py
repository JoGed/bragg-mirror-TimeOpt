#!/usr/bin/env python3
"""Plot the completed filtered long-grating controls for response R2-2.

Reads saved native FDTD spectra only; performs no simulation or optimization.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from paper_plot_style import apply_paper_style


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root, out = args.input_dir.resolve(), args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    inputs, rows, starts, configs, spectra = {}, {}, [], [], {}

    def track(path):
        inputs[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    for arm in ["energy", "penalty", "constraint"]:
        receipt_path = root / "jobs/long" / arm / "optimization/done.json"
        receipt = json.loads(track(receipt_path).read_text())
        assert receipt["scientific_pass"]
        attempt = root / receipt["attempt"]
        with np.load(track(attempt / "imported-density.npz")) as data:
            starts.append(data["density"].copy())
        cfg = yaml.safe_load(track(attempt / "run/result/run.yaml").read_text())["config"]
        configs.append(cfg)
        assert cfg["optimizer"]["maxeval"] == 250
        assert cfg["optimizer"]["polish_maxeval"] == 400
        assert cfg["optimizer"]["density_filter_radius_cells"] == 2
        fine_path = root / "jobs/long" / arm / "h4_T8/done.json"
        fine = json.loads(track(fine_path).read_text())
        assert fine["scientific_pass"]
        rows[arm] = next(r for r in fine["result"]["rows"] if r["variant"] == "thresholded")
        assert rows[arm]["dx_nm"] == 2.5
        attempt = root / fine["attempt"]
        spectrum_path = attempt / "thresholded.npz"
        relative = str(spectrum_path.relative_to(root))
        track(spectrum_path)
        assert inputs[str(spectrum_path)] == fine["files"][relative]
        with np.load(spectrum_path) as data:
            spectra[arm] = (data["frequency_hz"], data["reflectance"])
        if arm == "penalty":
            ref_path = track(attempt / "reference.npz")
            assert inputs[str(ref_path)] == fine["files"][str(ref_path.relative_to(root))]
            with np.load(ref_path) as data:
                signal, dt = data["incident_signal"], float(data["dt"])

    assert all(np.array_equal(starts[0], s) for s in starts[1:])
    for cfg in configs[1:]:
        assert all(
            cfg[k] == configs[0][k]
            for k in ["grid", "geometry", "materials", "source", "optimizer"]
        )
    assert configs[0]["objective"]["mode"] == "eta_r"
    assert configs[1]["objective"]["mode"] == "eta_r_t_ac_penalty"
    assert configs[1]["autocorrelation"]["penalty_alpha"] == 0.01
    assert configs[2]["objective"]["mode"] == "eta_r"
    assert configs[2]["autocorrelation"]["constraint"]
    assert configs[2]["autocorrelation"]["bound"] == 1
    assert not configs[0]["autocorrelation"]["constraint"]
    assert not configs[1]["autocorrelation"]["constraint"]

    frequency = np.fft.rfftfreq(len(signal), dt)
    power = abs(np.fft.rfft(signal)) ** 2
    power /= power.max()
    indices = np.flatnonzero(power >= 0.5)
    lo, hi = int(indices[0]), int(indices[-1])
    edges = [
        np.interp(0.5, power[lo - 1 : lo + 1], frequency[lo - 1 : lo + 1]),
        np.interp(0.5, power[hi : hi + 2][::-1], frequency[hi : hi + 2][::-1]),
    ]
    apply_paper_style()
    fig, ax = plt.subplots(figsize=(3.48, 2.45))
    labels = {
        "energy": r"$\max\eta_{\mathrm{r}}$",
        "penalty": r"+$\mathcal{T}_{\mathrm{AC}}$ pen. ($\alpha=0.01$)",
        "constraint": r"+$\mathcal{T}_{\mathrm{AC}}\leq1$ constr.",
    }
    colors = {"energy": ".2", "penalty": "#0072B2", "constraint": "#762a83"}
    for arm, label in labels.items():
        f, reflectance = spectra[arm]
        mask = (f >= 242.2e12) & (f <= 357.4e12)
        ax.plot(f[mask] / 1e12, reflectance[mask], lw=0.65, color=colors[arm], label=label)
    show = (frequency >= 242.2e12) & (frequency <= 357.4e12)
    ax.plot(frequency[show] / 1e12, power[show], "--", color="red", lw=0.65, label="Inc. spectrum")
    for f in [*edges, 299.792458e12]:
        ax.axvline(f / 1e12, color=".7", linestyle=":", lw=0.55, zorder=0)
    ax.set(
        xlim=(242.2, 357.4),
        ylim=(0, 1.05),
        yticks=[0, 0.5, 1],
        xlabel="Frequency (THz)",
        ylabel=r"Reflectance $R$",
    )
    ax.grid(alpha=0.15)
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.015), frameon=False, fontsize=8)
    fig.subplots_adjust(left=0.16, right=0.99, bottom=0.21, top=0.75)
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(out / f"long-constraint-comparison.{ext}", dpi=250)
    plt.close(fig)
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "simulation_or_optimization_started": False,
                "input_dir": str(root),
                "output_dir": str(out),
                "input_sha256": inputs,
                "variant": "thresholded",
                "optimization_updates": [250, 400],
                "filter_radius_cells": 2,
                "shared_initial_density_verified": True,
                "half_maximum_source_edges_hz": list(map(float, edges)),
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps({"output_dir": str(out), "shared_initial_density_verified": True, "rows": rows})
    )


if __name__ == "__main__":
    main()
