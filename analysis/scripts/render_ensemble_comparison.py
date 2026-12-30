#!/usr/bin/env python3
"""Extend original Fig. 4(b.1,b.2) using verified saved common-MMA spectra only."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from metrics import measured_fwhm
from paper_plot_style import add_paired_violin, apply_paper_style

ARMS = ["energy", "penalty", "derivative", "park"]
COLORS = {
    "energy": "#404040",
    "penalty": "#9c355b",
    "constraint": "#007DA8",
    "derivative": "#D55E00",
    "park": "#7B3294",
}
LABELS = {
    "energy": r"$\max\,\eta_{\mathrm{r}}$",
    "penalty": r"AC penalty ($\alpha=0.01$)",
    "constraint": r"$\max\,\eta_{\mathrm{r}}$, $\mathcal{T}_{\mathrm{AC}}\leq1$",
    "derivative": r"$\max\,(\eta_{\mathrm{r}}-\kappa D_R)$",
    "park": "Adaptive weighting (ASW)",
}
GOLD = "#F5CD3C"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def common_spectral_limits(data):
    """Use the common saved, trusted support; never extrapolate curve ends.

    This follows the original paper's source-defined plotting range, rather
    than the wider 235--360 THz loader window. No metric band is changed.
    """
    rows = [r for arms in data.values() for group in arms.values() for r in group]
    f = rows[0]["f"]
    assert all(np.array_equal(r["f"], f) for r in rows)
    valid = np.logical_and.reduce([np.isfinite(r["R"]) for r in rows])
    indices = np.flatnonzero(valid)
    assert len(indices) > 1 and np.all(np.diff(indices) == 1)
    return tuple(f[indices[[0, -1]]] / 1e12)


def load_data(report, out, arms=ARMS, *, dataset_root):
    coverage = read(report / "coverage.json")
    settings = read(report / "settings.json")
    assert coverage["completed"] == coverage["expected"] == 500 and not coverage["missing"]
    assert settings["display_band"] == "measured_fwhm" and not settings["partial"]
    values = pd.read_csv(report / "all-outcomes.csv")
    inputs = {
        str(p): sha(p)
        for p in [
            report / "coverage.json",
            report / "settings.json",
            report / "all-outcomes.csv",
            Path(__file__),
        ]
    }
    source_index = {r["id"]: r for r in coverage["source_outcomes"]}
    portable = {r["id"]: r for r in read(dataset_root / "index/short-runs.json")}
    data = {v: {a: [] for a in arms} for v in ["pre_threshold", "thresholded"]}
    hashes = {}
    config0 = None
    sources = []
    reference = None
    derivative_coefficients = set()
    for arm in arms:
        for seed in range(100):
            rec = source_index[f"paper/{arm}/seed-{seed:03d}"]
            relocated = portable[rec["id"]]
            receipt_path = dataset_root / relocated["receipt"]
            assert sha(receipt_path) == rec["receipt_sha256"]
            receipt = read(receipt_path)
            single_asw = rec.get("asw_protocol") == "single_power_memory"
            if not single_asw:
                assert receipt["scientific_pass"]
            else:
                assert arm == "park" and settings["asw_protocol"] == "single_power_memory"
                assert receipt["scientific_pass"] == rec["scientific_pass"]
            result = dataset_root / relocated["spectrum_result"]
            inputs[str(receipt_path)] = sha(receipt_path)

            def verified(path, *, entry=relocated, base=result):
                expected = entry["spectrum_files_sha256"][str(path.relative_to(base))]
                digest = sha(path)
                if digest != expected:
                    raise ValueError(f"Changed archived spectrum input: {path}")
                inputs[str(path)] = digest
                return path

            summary = read(verified(result / "summary.json"))
            config = yaml.safe_load(verified(result / "run.yaml").read_text())["config"]
            # Earlier saved configs predate the optional waveform key; the legacy
            # source is Hann-sinc. Its saved incident spectrum is also checked below.
            config["source"].setdefault("waveform", "hann_sinc")
            if config0 is None:
                config0 = config
            for key in ["grid", "source", "geometry", "materials"]:
                assert config[key] == config0[key], (arm, seed, key)
            assert (
                config["optimizer"]["maxeval"] == 160
                and config["optimizer"]["polish_maxeval"] == 300
            )
            assert (
                config["optimizer"]["density_filter_radius_cells"]
                == config0["optimizer"]["density_filter_radius_cells"]
            )
            assert config["optimizer"]["move_limit"] == config0["optimizer"]["move_limit"]
            h = receipt["result"]["raw_density_sha256"]
            if seed in hashes:
                assert hashes[seed] == h
            hashes[seed] = h
            if arm == "penalty":
                assert config["objective"]["mode"] == "eta_r_t_ac_penalty"
                assert config["autocorrelation"]["penalty_alpha"] == 0.01
                assert not config["autocorrelation"]["constraint"]
            if arm == "constraint":
                assert config["objective"]["mode"] == "eta_r"
                assert config["autocorrelation"]["constraint"]
                assert config["autocorrelation"]["bound"] == 1.0
            if arm in ["derivative", "park"] and not single_asw:
                assert summary["method_adapter"]["comparison_band_policy"] == "incident_fwhm"
            if arm == "derivative":
                derivative_coefficients.add(summary["method_adapter"]["coefficient"])
            sources.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "result": str(result),
                    "receipt": str(receipt_path),
                    "raw_density_sha256": h,
                }
            )
            for variant in data:
                p = verified(result / variant / "reflectance_frequency.npz")
                with np.load(p, allow_pickle=False) as z:
                    f = z["frequency_hz"]
                    r = z["reflectance_f"]
                    valid = z["trusted_incident_mask"].astype(bool)
                    incf = z["incident_monitor_frequency_hz"]
                    power = z["incident_monitor_fft_power_normalized"]
                band = measured_fwhm(incf, power)
                if reference is None:
                    reference = (f.copy(), incf.copy(), power.copy(), band)
                assert np.array_equal(f, reference[0]) and np.array_equal(incf, reference[1])
                assert np.allclose(power, reference[2], rtol=0, atol=1e-14)
                keep = (f >= 235e12) & (f <= 360e12)
                target = (f >= band[0]) & (f <= band[1])
                assert np.all(valid[target]) and np.isfinite(r[target]).all()
                displayed = np.where(valid & np.isfinite(r), r, np.nan)
                row = values[
                    (values.arm == arm)
                    & (values.seed == seed)
                    & (values.variant == variant)
                    & (values.band == "measured_fwhm")
                ]
                assert len(row) == 1
                row = row.iloc[0]
                metrics = summary["evaluations"][variant]["metrics"]
                for key in ["eta_r", "T_AC"]:
                    assert np.isclose(row[key], metrics[key], rtol=0, atol=1e-12)
                mask = (f >= band[0]) & (f <= band[1])
                rmin = float(r[mask].min())
                assert np.isclose(rmin, row.sampled_minimum_R, rtol=0, atol=1e-12)
                data[variant][arm].append(
                    {
                        "seed": seed,
                        "f": f[keep],
                        "R": displayed[keep],
                        "eta_r": float(row.eta_r),
                        "T_AC": float(row.T_AC),
                        "Rmin": rmin,
                        "F_below_08": float(row.fraction_below_0p8),
                        "minimum_frequency_hz": float(row.minimum_frequency_hz),
                    }
                )
    (out / "input-hashes.json").write_text(json.dumps(inputs, indent=2) + "\n")
    (out / "source-index.json").write_text(json.dumps(sources, indent=2) + "\n")
    if "derivative" in arms:
        assert len(derivative_coefficients) == 1
        settings["derivative_coefficient"] = derivative_coefficients.pop()
    return data, reference, config0, settings


def draw(data, ref, out, variant, xlim, labels, *, compact=False):
    height, spectral_rows, spectral_height, metric_bottom, metric_height = (
        (4.15, (0.658, 0.425), 0.185, 0.075, 0.176)
        if compact
        else (4.95, (0.655, 0.405), 0.19, 0.065, 0.205)
    )
    fig = plt.figure(figsize=(7.16, height))
    left, right, gap = 0.065, 0.99, 0.045
    width = (right - left - 3 * gap) / 4
    _ref_f, incf, power, band = ref
    best = {}
    stats = {}
    for j, arm in enumerate(data):
        rows = data[arm]
        f = rows[0]["f"] / 1e12
        curves = np.array([r["R"] for r in rows])
        eta = np.array([r["eta_r"] for r in rows])
        ac = np.array([r["T_AC"] for r in rows])
        k = int(np.argmax(eta))
        best[arm] = rows[k]["seed"]
        color = COLORS[arm]
        x = left + j * (width + gap)
        fig.text(
            x + width / 2,
            0.886,
            labels[arm],
            ha="center",
            va="center",
            fontsize=8,
            bbox={"boxstyle": "round,pad=.27", "fc": "white", "ec": color, "lw": 0.7},
        )
        for rowno, y in enumerate(spectral_rows):
            ax = fig.add_axes([x, y, width, spectral_height])
            for bound in [band[0] / 1e12, 299.792458, band[1] / 1e12]:
                ax.axvline(bound, color=".65", ls=":", lw=0.55, zorder=0)
            if rowno == 0:
                for i in np.argsort(eta):
                    ax.plot(f, curves[i], color=color, lw=0.35, alpha=0.22, zorder=1)
                (line,) = ax.plot(f, curves[k], color=GOLD, lw=0.85, zorder=3)
                line.set_path_effects(
                    [effects.Stroke(linewidth=1.2, foreground="#333333"), effects.Normal()]
                )
            else:
                q25, q50, q75 = np.quantile(curves, [0.25, 0.5, 0.75], axis=0)
                ax.fill_between(f, q25, q75, color=color, alpha=0.26, lw=0)
                ax.plot(f, q50, color=color, lw=0.75)
            ax.plot(incf / 1e12, power, color="#d40300", ls="--", lw=0.65, zorder=4)
            ax.set(xlim=xlim, ylim=(0, 1.05), xticks=[250, 300, 350], yticks=[0, 0.5, 1])
            ax.grid(alpha=0.14, lw=0.45)
            if j == 0:
                ax.set_ylabel(r"$R(f)$", labelpad=1.5)
            else:
                ax.tick_params(labelleft=False)
            if rowno == 0:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("Frequency (THz)", labelpad=1.5, fontsize=8.5)
        # Same metrics/colors and central seed alignment as the original b.2.
        for m, (key, vals, mc, ylim, ticks) in enumerate(
            [
                ("eta", eta, "#87949b", (0.65, 0.85), [0.65, 0.75, 0.85]),
                ("ac", ac, "#39b37d", (0, 14), [0, 5, 10]),
            ]
        ):
            vw = (width - 0.050) / 2
            vx = x + m * (vw + 0.050)
            ax = fig.add_axes([vx, metric_bottom, vw, metric_height])
            add_paired_violin(ax, vals, 1, mc)
            ax.scatter(np.ones(100), vals, s=10, color=mc, alpha=0.35, lw=0, zorder=2)
            ax.scatter(
                [1], [vals[k]], s=24, color=GOLD, edgecolor="#333333", linewidth=0.5, zorder=5
            )
            ax.set(
                xlim=(0.68, 1.32),
                ylim=ylim,
                yticks=ticks,
                xticks=[1],
                xticklabels=["seeds\n$n=100$"],
            )
            ax.set_title(
                r"$\eta_{\mathrm{r}}$" if key == "eta" else r"$\mathcal{T}_{\mathrm{AC}}$",
                fontsize=9,
                pad=3,
            )
            ax.tick_params(axis="both", labelsize=7.5, pad=2)
            ax.grid(axis="y", alpha=0.2, lw=0.45)
        stats[arm] = {
            key: {
                "mean": float(np.mean([r[key] for r in rows])),
                "median": float(np.median([r[key] for r in rows])),
                "min": float(min(r[key] for r in rows)),
                "max": float(max(r[key] for r in rows)),
            }
            for key in ["eta_r", "T_AC", "Rmin", "F_below_08"]
        }
        stats[arm]["best_eta_seed"] = int(best[arm])
        stats[arm]["best_eta_Rmin"] = rows[k]["Rmin"]
    spectral_handles = [
        Line2D([], [], color=".4", lw=0.45, alpha=0.5, label="Opt. spectra"),
        Line2D([], [], color=GOLD, lw=1, label=r"best ($\eta_{\mathrm{r}}$)"),
        Line2D([], [], color=".2", lw=0.75, label=r"median ($Q_{50}$)"),
        Patch(fc=".5", alpha=0.28, label=r"$Q_{25}$–$Q_{75}$"),
        Line2D([], [], color="#d40300", ls="--", lw=0.65, label="inc. spectrum"),
    ]
    fig.legend(
        handles=spectral_handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.965),
        ncol=5,
        fontsize=8,
        frameon=False,
        handlelength=1.7,
        columnspacing=1.2,
    )
    handles = [
        Line2D(
            [], [], marker="o", ls="none", color="#39b37d", alpha=0.5, label="seeds", markersize=4
        ),
        Line2D(
            [],
            [],
            marker="o",
            ls="none",
            mfc=GOLD,
            mec="#333333",
            color=GOLD,
            label=r"best ($\eta_{\mathrm{r}}$)",
            markersize=4,
        ),
        Line2D([], [], color="#39b37d", lw=1, label="mean"),
        Line2D([], [], color="#39b37d", lw=0.8, ls="--", label="median"),
    ]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.52, 0.317),
        ncol=4,
        fontsize=8,
        frameon=False,
        handlelength=1.8,
        columnspacing=1.8,
    )
    if variant == "thresholded":
        fig.text(0.5, 0.997, "Binarized designs", ha="center", va="top", fontsize=8, color=".35")
    fig.text(0.009, 0.855, "(b.1)", ha="left", va="bottom", fontsize=9, fontweight="bold")
    fig.text(0.009, 0.283, "(b.2)", ha="left", va="bottom", fontsize=9, fontweight="bold")
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(out / f"ensemble-{variant}.{ext}", dpi=240)
    plt.close(fig)
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--ac-arm", choices=["penalty", "constraint"], default="penalty")
    p.add_argument(
        "--compact",
        action="store_true",
        help="Use a shorter canvas for the supplementary figure page.",
    )
    p.add_argument(
        "--dataset-root", type=Path, required=True, help="Root of the extracted revision dataset"
    )
    a = p.parse_args()
    out = a.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    selected_arms = ["energy", a.ac_arm, "derivative", "park"]
    style = apply_paper_style()
    data, ref, config, settings = load_data(
        a.input_dir.resolve(), out, selected_arms, dataset_root=a.dataset_root
    )
    coefficient = settings["derivative_coefficient"]
    labels = dict(LABELS, derivative=rf"Derivative penalty ($\kappa={coefficient:.3f}$)")
    xlim = common_spectral_limits(data)
    summaries = {v: draw(data[v], ref, out, v, xlim, labels, compact=a.compact) for v in data}
    arrays = {
        "frequency_hz": data["pre_threshold"]["energy"][0]["f"],
        "incident_frequency_hz": ref[1],
        "incident_power_normalized": ref[2],
    }
    for variant, arms in data.items():
        for arm, group in arms.items():
            for key in ["R", "eta_r", "T_AC", "seed"]:
                arrays[f"{variant}_{arm}_{key}"] = np.asarray([r[key] for r in group])
    np.savez_compressed(out / "plot-data.npz", **arrays)
    rows = []
    for variant, arms in data.items():
        energy = {r["seed"]: r for r in arms["energy"]}
        for arm, ds in arms.items():
            for r in ds:
                rows.append(
                    dict(
                        variant=variant,
                        arm=arm,
                        **{k: v for k, v in r.items() if k not in ["f", "R"]},
                        delta_Rmin=r["Rmin"] - energy[r["seed"]]["Rmin"],
                    )
                )
    pd.DataFrame(rows).to_csv(out / "per-design.csv", index=False)
    report = {
        "summary": summaries,
        "band_hz": list(ref[3]),
        "variants": list(data),
        "arms": selected_arms,
        "style": style,
        "settings": {
            "input_dir": str(a.input_dir.resolve()),
            "output_dir": str(out),
            "spectrum_quantity": "raw reflectance R(f), not source weighted power",
            "compact_layout": a.compact,
            "frequency_limits_thz": list(xlim),
            "band": "measured original incident-power FWHM",
            "sampling": "saved native FFT bins; no zero padding or smoothing added; untrusted outside-band samples omitted",
            "best": "highest common-broadband eta_r within each arm and variant",
            "ac_arm": a.ac_arm,
            "alpha": 0.01 if a.ac_arm == "penalty" else None,
            "derivative_coefficient": coefficient,
            "constraint_bound": 1.0 if a.ac_arm == "constraint" else None,
            "optimizer": "original MMA 160 filtered + 300 polishing",
            "common_initial_seeds": list(range(100)),
            "ASW": (
                "single synthesized power-weighted pulse; B50/adaptive360/B50; scans every20; Gaussian power FWHM .025 f_center"
                if settings.get("asw_protocol") == "single_power_memory"
                else "single Gaussian; B50 then G,B,G,B; power FWHM .1 f_center; measured-FWHM argmin"
            ),
            "source_settings": config["source"],
            "grid": config["grid"],
        },
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        r"\begin{tabular}{@{}lrrrr@{}}\toprule",
        r"Formulation & $\eta_{\mathrm{r}}$ & $\TAC$ & $R_{\min}$ & $F_{R<0.8}$\\\midrule",
    ]
    table_labels = {
        "energy": r"$\max\eta_{\mathrm{r}}$",
        "penalty": r"AC penalty ($\alpha=0.01$)",
        "constraint": "AC constraint",
        "derivative": r"$R^\prime$ penalty",
        "park": "ASW",
    }
    table_metrics = ("eta_r", "T_AC", "Rmin", "F_below_08")
    for arm in selected_arms:
        stats = summaries["pre_threshold"][arm]
        means = [f"{stats[key]['mean']:.4f}" for key in table_metrics]
        lines.append(" & ".join([table_labels[arm], *means]) + r"\\")
    lines.append(r"\bottomrule\end{tabular}")
    (out / "mean-table.tex").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "output_dir": str(out),
                "figures": ["ensemble-pre_threshold.pdf", "ensemble-thresholded.pdf"],
                "validated_designs": 800,
                "best_seeds": {
                    k: v["best_eta_seed"] for k, v in summaries["pre_threshold"].items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
