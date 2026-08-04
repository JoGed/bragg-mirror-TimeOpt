from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scripts import result_plots


def test_gaussian_demo_writes_figure(tmp_path) -> None:
    output = tmp_path / "gaussian.pdf"
    args = result_plots.build_parser().parse_args(["gaussian-ac-demo", "--output", str(output)])
    assert args.handler(args) == output
    assert output.exists()


def test_density_reflectance_comparison_reads_canonical_artifacts(tmp_path) -> None:
    density_paths = []
    reflectance_paths = []
    for index in range(2):
        density = tmp_path / f"density_{index}.npz"
        reflectance = tmp_path / f"reflectance_{index}.npz"
        np.savez_compressed(density, density=np.array([0.0, 1.0]), x_nm=np.array([5.0, 15.0]))
        np.savez_compressed(
            reflectance,
            frequency_hz=np.array([1e12, 2e12]),
            reflectance_f=np.array([0.7, 0.8 + 0.05 * index]),
            incident_monitor_frequency_hz=np.array([0.0, 1e12, 2e12]),
            incident_monitor_fft_power=np.array([0.0, 1.0, 0.5]),
        )
        density_paths.append(density)
        reflectance_paths.append(reflectance)
    output = tmp_path / "comparison.png"
    args = result_plots.build_parser().parse_args(
        [
            "density-reflectance-comparison",
            *map(str, density_paths),
            "--reflectance-npzs",
            *map(str, reflectance_paths),
            "--labels",
            "unconstrained,constrained",
            "--output",
            str(output),
        ]
    )
    args.handler(args)
    assert output.exists()


def test_statistics_comparison_reads_analysis_summary(tmp_path) -> None:
    directories: list[Path] = []
    for index in range(2):
        directory = tmp_path / f"analysis_{index}"
        directory.mkdir()
        (directory / "statistics_summary.json").write_text(
            json.dumps(
                {"seeds": [{"eta_r": 0.8 + 0.001 * seed, "T_AC": 1.0 + index + 0.01 * seed} for seed in range(4)]}
            ),
            encoding="utf-8",
        )
        directories.append(directory)
    output = tmp_path / "statistics.pdf"
    args = result_plots.build_parser().parse_args(
        [
            "statistics-comparison-grid-single-column",
            *map(str, directories),
            "--col-labels",
            "unconstrained,constrained",
            "--output",
            str(output),
        ]
    )
    args.handler(args)
    assert output.exists()
