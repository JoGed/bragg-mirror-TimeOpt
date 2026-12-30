#!/usr/bin/env python3
"""Render article Fig. 10 from a validated optimized pair and its saved spectra."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from paper_plot_style import (
    AC_PENALTY_SPECTRUM,
    ARTICLE_COLUMN_WIDTH_PT,
    ARTICLE_SPECTRUM_HEIGHT_PT,
    ARTICLE_SPECTRUM_X_PT,
    ENERGY_ONLY_SPECTRUM,
    INCIDENT_SPECTRUM,
    apply_paper_style,
)
from plot_inputs import Inputs
from render_plot_appendix import plot_fields, save, selected_npz, source_axes
from scientific_notation import AC_PENALTY, MAX_ETA

DESIGNS = ("seed0_energy", "seed0_ac")


def read_spectra(inp, comparison):
    spectra = {
        name: selected_npz(
            inp,
            comparison / "data" / f"{name}.npz",
            ["frequency", "reflectance", "trusted", "incident_power", "radii_over_a"],
        )
        for name in DESIGNS
    }
    for key in ("frequency", "incident_power"):
        np.testing.assert_array_equal(spectra[DESIGNS[0]][key], spectra[DESIGNS[1]][key])
    return spectra


def render_spectra(spectra, out, style, text_font):
    width, height, bottom = ARTICLE_COLUMN_WIDTH_PT, 115.0, 27.0
    # Leave room for the legend and tick labels without changing the axes.
    if text_font != "Times New Roman":
        width, height, bottom = width + 6, height + 8, bottom + 4
    left, right = ARTICLE_SPECTRUM_X_PT
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes(
        [left / width, bottom / height, (right - left) / width, ARTICLE_SPECTRUM_HEIGHT_PT / height]
    )
    reference = spectra[DESIGNS[0]]
    source_axes(ax, reference, style["two_d_frequency_limits"], style, draw_source=False)
    ax.set_ylabel(r"$R(f)$")
    ticks = ax.get_xticklabels()
    ticks[0].set_ha("left")
    ticks[-1].set_ha("right")
    f = reference["frequency"]
    lo, hi = ax.get_xlim()
    displayed = (f >= lo - 0.001) & (f <= hi + 0.001)
    for name, label, stem in zip(
        DESIGNS,
        (f"{MAX_ETA} only", AC_PENALTY),
        (ENERGY_ONLY_SPECTRUM, AC_PENALTY_SPECTRUM),
        strict=True,
    ):
        d = spectra[name]
        reflectance = np.where(d["trusted"][displayed], d["reflectance"][displayed], np.nan)
        ax.plot(f[displayed], reflectance, label=label, **stem)
    incident = reference["incident_power"]
    ax.plot(
        f[displayed],
        incident[displayed] / incident.max(),
        label="inc. spectrum",
        **INCIDENT_SPECTRUM,
    )
    legend = ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=3,
        borderaxespad=0,
        handlelength=1.6,
        handletextpad=0.45,
        columnspacing=0.85,
    )
    fig.text(
        0.018,
        (bottom + ARTICLE_SPECTRUM_HEIGHT_PT + 7.8) / height,
        "(c)",
        ha="left",
        va="center",
        fontsize=9,
        fontweight="bold",
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    if legend.get_window_extent(renderer).overlaps(ax.bbox):
        raise ValueError("spectrum legend overlaps the axes")
    bounds = ax.get_tightbbox(renderer)
    if not fig.bbox.fully_contains(bounds.x0, bounds.y0) or not fig.bbox.fully_contains(
        bounds.x1, bounds.y1
    ):
        raise ValueError(f"spectrum bounds {bounds.extents} leave the canvas {fig.bbox.extents}")
    save(fig, out, "two-d-focused")


def verify_fields(inp, comparison, fields_dir, spectra, dataset_root=None):
    validation = inp.json(fields_dir / "validation.json")
    if not validation["passed"] or validation["frequency_selection_design"] != DESIGNS[0]:
        raise ValueError("expected validated fields at the energy-only minimum")
    for source, sha in validation["input_sha256"].items():
        p = Path(source)
        if dataset_root is not None:
            p = dataset_root / p
        p = inp.path(p)
        if inp.hashes[str(p)] != sha:
            raise ValueError(f"field simulation input changed: {p}")

    metadata = inp.json(comparison / "data/seed0_energy.json")
    energy = spectra[DESIGNS[0]]
    f = energy["frequency"]
    lo, hi = metadata["study"]["frequencies"]
    band = np.flatnonzero((f >= lo) & (f <= hi) & energy["trusted"])
    i = int(band[np.argmin(energy["reflectance"][band])])
    common = inp.npz(fields_dir / "common.npz")
    if int(common["native_fft_index"]) != i or float(common["frequency"]) != f[i]:
        raise ValueError("fields and native spectrum select different frequencies")
    with np.load(inp.path(comparison / "data/reference.npz"), allow_pickle=False) as ref:
        incident = np.fft.rfft(ref["reference_traces"][:, 0, 0])[i]
    incident *= np.exp(-1j * np.pi * f[i] * float(common["dtau"]))
    np.testing.assert_allclose(abs(incident), float(common["incident_modal_amplitude"]), rtol=1e-12)
    reflectances = {}
    for name, spectrum in spectra.items():
        field = selected_npz(inp, fields_dir / f"{name}.npz", ["modal_dft", "radii_over_a"])
        np.testing.assert_array_equal(field["radii_over_a"], spectrum["radii_over_a"])
        reflectance = float(abs(field["modal_dft"][0, 0] / incident - 1) ** 2)
        np.testing.assert_allclose(reflectance, spectrum["reflectance"][i], rtol=0, atol=1e-7)
        reflectances[name] = reflectance
    return {
        "index": i,
        "frequency": float(f[i]),
        "reflectance_at_capture": reflectances,
        "validation": validation,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--fields-dir", type=Path, required=True)
    parser.add_argument("--style", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        help="Relocate acquisition inputs into the extracted data directory",
    )
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    inp = Inputs()
    style = inp.json(args.style)
    style["column_width_inches"] = ARTICLE_COLUMN_WIDTH_PT / 72
    typography = apply_paper_style()
    spectra = read_spectra(inp, args.comparison)
    check = verify_fields(inp, args.comparison, args.fields_dir, spectra, args.dataset_root)
    fields = plot_fields(inp, args.comparison, out, style, energy_minimum_dir=args.fields_dir)
    render_spectra(spectra, out, style, typography["text_font"])
    record = {
        "simulations_started": 0,
        "cases": list(DESIGNS),
        "spectrum_axes_points": [
            ARTICLE_SPECTRUM_X_PT[1] - ARTICLE_SPECTRUM_X_PT[0],
            ARTICLE_SPECTRUM_HEIGHT_PT,
        ],
        "spectrum_styles": [ENERGY_ONLY_SPECTRUM, AC_PENALTY_SPECTRUM, INCIDENT_SPECTRUM],
        "field_frequency": check,
        "field_figure": fields,
        "typography": typography,
        "settings": style,
        "input_sha256": inp.hashes,
    }
    (out / "manifest.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
