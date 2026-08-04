#!/usr/bin/env python
"""Compact scientific plots derived from canonical result artifacts.

These plots preserve data and metric content. Final journal typography or
manual vector-layout refinements are intentionally outside this repository.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _csv(text: str, cast=str) -> list:
    return [cast(value.strip()) for value in text.split(",") if value.strip()]


def _save(figure, output: Path) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output, dpi=200)
    _plt().close(figure)
    return output


def _density(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return np.asarray(data["x_nm"], float) * 1e-3, np.asarray(data["density"], float)


def _reflectance(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return (
            np.asarray(data["frequency_hz"], float) / 1e12,
            np.asarray(data["reflectance_f"], float),
            np.asarray(data["incident_monitor_frequency_hz"], float) / 1e12,
            np.asarray(data["incident_monitor_fft_power"], float),
        )


def _metrics(run_dir: Path, variant: str = "pre_threshold") -> dict:
    with (run_dir / "summary.json").open(encoding="utf-8") as handle:
        return json.load(handle)["evaluations"][variant]["metrics"]


def gaussian_ac_demo(args) -> Path:
    plt = _plt()
    f = np.linspace(-4.0, 4.0, 1601)
    broad = np.exp(-0.5 * (f / 1.25) ** 2)
    dip = 0.48 * np.exp(-0.5 * ((f - 0.55) / 0.16) ** 2)
    modified = broad - dip
    ac_broad = np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(broad))).real
    ac_modified = np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(modified))).real
    ac_broad /= np.max(np.abs(ac_broad))
    ac_modified /= np.max(np.abs(ac_modified))
    tau = np.arange(len(f)) - len(f) // 2
    threshold = np.flatnonzero(np.abs(ac_broad[len(f) // 2 :]) <= 0.01)
    tau_min = int(threshold[0]) if threshold.size else 1
    figure, axes = plt.subplots(2, 1, figsize=(6.5, 5.0))
    axes[0].plot(f, broad, label=r"$S_0$")
    axes[0].plot(f, modified, label=r"$S_0-S_d$")
    axes[0].set_ylabel("spectral density")
    axes[0].legend()
    axes[1].axvspan(-tau[-1], -tau_min, alpha=0.12, color="gold")
    axes[1].axvspan(tau_min, tau[-1], alpha=0.12, color="gold")
    axes[1].plot(tau, ac_broad, label=r"$c_0$")
    axes[1].plot(tau, ac_modified, label=r"$c$")
    axes[1].set_xlabel("lag (samples)")
    axes[1].set_ylabel("normalized autocorrelation")
    axes[1].legend()
    return _save(figure, args.output)


def density_reflectance_comparison(args) -> Path:
    plt = _plt()
    labels = _csv(args.labels)
    colors = _csv(args.colors)
    if len(args.density_npzs) != len(args.reflectance_npzs):
        raise ValueError("Density and reflectance artifact counts must match.")
    figure, axes = plt.subplots(2, 1, figsize=(7.0, 5.0))
    for index, (density_path, reflectance_path) in enumerate(
        zip(args.density_npzs, args.reflectance_npzs, strict=True)
    ):
        label = labels[index] if index < len(labels) else f"design {index + 1}"
        color = colors[index] if index < len(colors) else None
        x_um, rho = _density(density_path)
        frequency, reflectance, incident_frequency, incident_power = _reflectance(reflectance_path)
        axes[0].step(x_um, rho, where="mid", label=label, color=color)
        axes[1].plot(frequency, reflectance, label=label, color=color)
        if index == 0 and incident_power.size and np.max(incident_power) > 0:
            axes[1].plot(
                incident_frequency,
                incident_power / np.max(incident_power),
                "--",
                color=args.incident_color,
                label="incident power",
            )
    axes[0].set_ylabel(r"density $\rho$")
    axes[0].set_xlabel(r"design-local $x$ ($\mu$m)")
    axes[1].set_xlabel("frequency (THz)")
    axes[1].set_ylabel(r"reflectance $R(f)$")
    for axis in axes:
        axis.grid(True, alpha=0.3)
        axis.legend()
    return _save(figure, args.output)


def alpha_sweep_combined(args) -> Path:
    plt = _plt()
    alphas = _csv(args.pareto_alphas, float)
    points = []
    for alpha in alphas:
        tag = f"{alpha:g}".replace(".", "p")
        run = args.sweep_root / f"alpha_{tag}"
        if (run / "summary.json").exists():
            metric = _metrics(run)
            points.append((alpha, metric["eta_r"], metric["T_AC"], metric["M_nd_percent"]))
    if not points:
        raise FileNotFoundError(f"No canonical alpha-run summaries found below {args.sweep_root}.")
    values = np.asarray(points)
    figure, axes = plt.subplots(2, 2, figsize=(8.0, 6.0))
    scatter = axes[0, 0].scatter(values[:, 2], values[:, 1], c=values[:, 0], cmap=args.cmap)
    axes[0, 0].set_xlabel(r"$\mathcal{T}_{AC}$")
    axes[0, 0].set_ylabel(r"$\eta_r$")
    figure.colorbar(scatter, ax=axes[0, 0], label=r"$\alpha$")
    axes[0, 1].plot(values[:, 0], values[:, 3], "o-")
    axes[0, 1].set_xlabel(r"$\alpha$")
    axes[0, 1].set_ylabel(r"$M_{nd}$ (%)")
    for index, path in enumerate(args.density_npzs[:3]):
        x_um, rho = _density(path)
        axes[1, 0].step(x_um, rho + 1.15 * index, where="mid", label=f"alpha={args.alphas[index]}")
    for index, path in enumerate(args.reflectance_npzs[:3]):
        frequency, reflectance, _, _ = _reflectance(path)
        axes[1, 1].plot(frequency, reflectance, label=f"alpha={args.alphas[index]}")
    axes[1, 0].set_xlabel(r"design-local $x$ ($\mu$m)")
    axes[1, 0].set_ylabel("offset density")
    axes[1, 1].set_xlabel("frequency (THz)")
    axes[1, 1].set_ylabel(r"$R(f)$")
    for axis in axes.ravel():
        axis.grid(True, alpha=0.3)
        if axis.lines:
            axis.legend(fontsize=8)
    return _save(figure, args.output)


def fit_diagnostics(args) -> Path:
    plt = _plt()
    with np.load(args.fit_npz, allow_pickle=False) as data:
        x_um = np.asarray(data["x_nm"], float) * 1e-3
        density = np.asarray(data["density"], float)
        g_fit = np.asarray(data["G_fit_rad_per_um"], float)
        a1 = float(data["a1_rad_per_um"])
        a2 = float(data["a2_rad_per_um"])
    figure, axes = plt.subplots(2, 1, figsize=(7.0, 4.5), sharex=True)
    axes[0].step(x_um, density, where="mid")
    axes[0].set_ylabel(r"reconstructed $\rho$")
    axes[1].plot(x_um, g_fit, label=rf"$a_1={a1:.3g}$, $a_2={a2:.3g}$")
    axes[1].set_xlabel(r"design-local $x$ ($\mu$m)")
    axes[1].set_ylabel(r"$G_\mathrm{fit}$ (rad/$\mu$m)")
    axes[1].legend()
    return _save(figure, args.output)


def statistics_comparison(args) -> Path:
    plt = _plt()
    labels = _csv(args.col_labels)
    figure, axes = plt.subplots(2, len(args.analysis_dirs), figsize=(4.0 * len(args.analysis_dirs), 5.0), squeeze=False)
    for column, directory in enumerate(args.analysis_dirs):
        with (directory / "statistics_summary.json").open(encoding="utf-8") as handle:
            summary = json.load(handle)
        seeds = summary["seeds"]
        eta = [row["eta_r"] for row in seeds]
        t_ac = [row["T_AC"] for row in seeds]
        axes[0, column].violinplot([eta], showmedians=True)
        axes[1, column].violinplot([t_ac], showmedians=True)
        axes[0, column].set_title(labels[column] if column < len(labels) else directory.name)
        axes[0, column].set_ylabel(r"$\eta_r$")
        axes[1, column].set_ylabel(r"$\mathcal{T}_{AC}$")
        axes[1, column].set_xticks([])
        for axis in axes[:, column]:
            axis.grid(True, axis="y", alpha=0.3)
    return _save(figure, args.output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gaussian = sub.add_parser("gaussian-ac-demo")
    gaussian.add_argument("--output", type=Path, required=True)
    gaussian.set_defaults(handler=gaussian_ac_demo)

    comparison = sub.add_parser("density-reflectance-comparison")
    comparison.add_argument("density_npzs", nargs="+", type=Path)
    comparison.add_argument("--reflectance-npzs", nargs="+", type=Path, required=True)
    comparison.add_argument("--labels", default="")
    comparison.add_argument("--colors", default="")
    comparison.add_argument("--incident-color", default="tab:red")
    comparison.add_argument("--output", type=Path, required=True)
    comparison.set_defaults(handler=density_reflectance_comparison)

    sweep = sub.add_parser("alpha-sweep-combined")
    sweep.add_argument("--sweep-root", type=Path, required=True)
    sweep.add_argument("--pareto-alphas", required=True)
    sweep.add_argument("--density-npzs", nargs="+", type=Path, required=True)
    sweep.add_argument("--reflectance-npzs", nargs="+", type=Path, required=True)
    sweep.add_argument("--alphas", required=True)
    sweep.add_argument("--cmap", default="viridis")
    sweep.add_argument("--output", type=Path, required=True)
    sweep.set_defaults(handler=alpha_sweep_combined)

    fit = sub.add_parser("fit-diagnostics")
    fit.add_argument("fit_npz", type=Path)
    fit.add_argument("--output", type=Path, required=True)
    fit.set_defaults(handler=fit_diagnostics)

    statistics = sub.add_parser("statistics-comparison-grid-single-column")
    statistics.add_argument("analysis_dirs", nargs="+", type=Path)
    statistics.add_argument("--col-labels", default="")
    statistics.add_argument("--output", type=Path, required=True)
    statistics.set_defaults(handler=statistics_comparison)
    return parser


def main() -> None:
    parser = build_parser()
    args, ignored = parser.parse_known_args()
    if ignored:
        print(f"Ignoring unsupported presentation-only options: {' '.join(ignored)}")
    output = args.handler(args)
    print(f"Saved plot to {output}")


if __name__ == "__main__":
    main()
