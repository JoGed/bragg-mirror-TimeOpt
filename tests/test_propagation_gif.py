from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from grating.artifacts import VARIANT_THRESHOLDED
from grating.config import GeometryConfig, GridConfig, RunConfig
from grating.io import write_yaml
from propagation_gif import (
    _field_image,
    active_frame_indices,
    extended_config,
    parse_args,
    run_propagation_gif,
    snapshot_index,
)


def tiny_source_run(tmp_path: Path) -> Path:
    run_dir = tmp_path / "source_run"
    thresholded_dir = run_dir / VARIANT_THRESHOLDED
    thresholded_dir.mkdir(parents=True)
    config = RunConfig(
        grid=GridConfig(n=72, dx=20e-9, t_steps=96),
        geometry=GeometryConfig(slab_i0=24, slab_i1=44, src_pos=10, refl_mon_pos=7, inc_mon_pos=16, trans_mon_pos=58),
    )
    write_yaml(run_dir / "run.yaml", {"config": config.to_dict()})
    density = (np.arange(config.geometry.slab_i1 - config.geometry.slab_i0) % 2).astype(float)
    x_nm = (np.arange(density.size, dtype=np.float64) + 0.5) * config.grid.dx * 1e9
    np.savez_compressed(
        thresholded_dir / "density.npz",
        density=density,
        x_nm=x_nm,
        variant=np.asarray(VARIANT_THRESHOLDED),
    )
    return run_dir


def test_parse_args_uses_documented_rendering_defaults() -> None:
    args = parse_args(["run"])

    assert args.run_dir == Path("run")
    assert args.variant == "thresholded"
    assert args.frames == 220
    assert args.fps == 8
    assert args.active_threshold == 0.05
    assert args.min_rendered_frames == 0
    assert args.field_mode == "signed"
    assert args.cmap == "propagation"
    assert args.field_alpha_gamma == 0.85
    assert args.field_alpha_cutoff == 0.03
    assert args.field_interpolation == "bilinear"
    assert args.dpi == 150
    assert args.width_in == 8.4
    assert args.height_in == 0.9
    assert args.layout == "field"
    assert args.spectrum_height_in == 1.45
    assert args.left_pad_designs == 1.0
    assert args.right_pad_designs is None
    assert args.source_left_fraction == 0.5
    assert args.source_line is True


def test_extended_config_uses_design_length_left_gap() -> None:
    base = RunConfig(
        grid=GridConfig(n=72, t_steps=101),
        geometry=GeometryConfig(slab_i0=24, slab_i1=44, src_pos=10, refl_mon_pos=7, inc_mon_pos=16, trans_mon_pos=58),
    )
    density = np.ones(20)

    config = extended_config(base, density, frames=10, output_dir="out")

    assert config.geometry.slab_i0 == 20
    assert config.geometry.slab_i1 == 40
    assert config.grid.n == 60
    assert config.geometry.refl_mon_pos < config.geometry.src_pos < config.geometry.inc_mon_pos
    assert config.geometry.inc_mon_pos < config.geometry.slab_i0
    assert config.geometry.trans_mon_pos > config.geometry.slab_i1
    assert config.grid.store_every == 11


def test_extended_config_can_place_source_near_left_boundary() -> None:
    base = RunConfig(
        grid=GridConfig(n=72, t_steps=101),
        geometry=GeometryConfig(slab_i0=24, slab_i1=44, src_pos=10, refl_mon_pos=7, inc_mon_pos=16, trans_mon_pos=58),
    )
    density = np.ones(20)

    config = extended_config(base, density, frames=10, source_left_fraction=0.05, output_dir="out")

    assert config.geometry.src_pos == 2
    assert config.geometry.refl_mon_pos < config.geometry.src_pos < config.geometry.inc_mon_pos
    assert config.geometry.inc_mon_pos < config.geometry.slab_i0


def test_active_frame_indices_skips_quiet_lead_and_tail() -> None:
    frames = np.zeros((20, 5), dtype=float)
    frames[7:12, 2] = 1.0
    t_saved_fs = np.arange(20, dtype=float)

    selected = active_frame_indices(frames, t_saved_fs, time_window="auto", min_rendered_frames=0)

    assert selected[0] < 7
    assert selected[-1] > 11
    assert selected[0] > 0
    assert selected[-1] < 19


def test_active_frame_indices_can_expand_short_auto_window() -> None:
    frames = np.zeros((20, 5), dtype=float)
    frames[9:11, 2] = 1.0
    t_saved_fs = np.arange(20, dtype=float)

    selected = active_frame_indices(frames, t_saved_fs, time_window="auto", min_rendered_frames=12)

    assert len(selected) == 12
    assert 9 in selected
    assert 10 in selected


def test_field_image_is_vertically_uniform_1d_extrusion() -> None:
    frame = np.array([-1.0, 0.0, 0.5, 1.0])

    image = _field_image(frame, rows=6)

    assert image.shape == (6, 4)
    for row in image:
        np.testing.assert_allclose(row, frame)


def test_default_snapshot_uses_peak_selected_field() -> None:
    args = parse_args(["run"])
    result = type(
        "FakeResult",
        (),
        {
            "frames": np.asarray(
                [
                    [0.0, 0.1],
                    [0.0, 0.4],
                    [0.0, 1.0],
                    [0.0, 0.3],
                ],
                dtype=float,
            ),
            "t_saved_fs": np.arange(4, dtype=float),
        },
    )()

    assert snapshot_index(result, np.array([0, 1, 2, 3]), args) == 2


def test_snapshot_only_tiny_run_writes_artifacts(tmp_path) -> None:
    run_dir = tiny_source_run(tmp_path)
    out_dir = tmp_path / "gif_out"
    args = parse_args(
        [
            str(run_dir),
            "--output-dir",
            str(out_dir),
            "--frames",
            "8",
            "--snapshot-only",
            "--dpi",
            "40",
            "--width-in",
            "3.0",
            "--height-in",
            "1.2",
            "--time-window",
            "full",
        ]
    )

    metadata = run_propagation_gif(args)

    assert metadata["gif_path"] is None
    assert (out_dir / "snapshot.png").exists()
    assert (out_dir / "reflectance_frequency.png").exists()
    assert (out_dir / "reflectance_frequency.npz").exists()
    assert (out_dir / "imported_density.npz").exists()
    with (out_dir / "propagation_metadata.json").open("r", encoding="utf-8") as handle:
        saved = json.load(handle)
    assert saved["rendering"]["rendered_frames"] == 1
    assert saved["extended_geometry"]["slab_i0"] == 20
