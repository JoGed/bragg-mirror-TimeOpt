#!/usr/bin/env python
"""Render a standalone field-propagation GIF from a saved TopOpt run."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from grating.artifacts import VARIANT_THRESHOLDED, VARIANTS, density_path
from grating.config import GeometryConfig, OutputConfig, RunConfig
from grating.fdtd import FDTDResult, run_empty_reference, run_fdtd
from grating.grid import time_step
from grating.io import save_plot_data, write_json
from grating.objectives import energy_fractions, reflectance_spectrum
from grating.rerun import load_config_from_run_dir, load_variant_density, write_imported_density_npz
from grating.resample import resample_density, scaled_config
from grating.source import fwhm_bounds, signal_spectrum, source_parameters

DEFAULT_FRAMES = 220
DEFAULT_FPS = 8
DEFAULT_MIN_RENDERED_FRAMES = 0
DEFAULT_ACTIVE_THRESHOLD = 0.05
DEFAULT_DPI = 150
DEFAULT_WIDTH_IN = 8.4
DEFAULT_HEIGHT_IN = 0.9
DEFAULT_LEFT_PAD_DESIGNS = 1.0
DEFAULT_RIGHT_PAD_DESIGNS: float | None = None
DEFAULT_SOURCE_LEFT_FRACTION = 0.5
DEFAULT_SHOW_SOURCE_LINE = True
DEFAULT_FIELD_PERCENTILE = 98.5
DEFAULT_FIELD_CMAP = "propagation"
DEFAULT_FIELD_MODE = "signed"
DEFAULT_FIELD_ALPHA_GAMMA = 0.85
DEFAULT_FIELD_ALPHA_CUTOFF = 0.03
DEFAULT_DENSITY_ALPHA_MAX = 1.0
DEFAULT_FIELD_INTERPOLATION = "bilinear"
DEFAULT_BOUNDARY_TRIM_FRACTION = 0.08
DEFAULT_BOUNDARY_TRIM_CELLS = 200
DEFAULT_LAYOUT = "field"
DEFAULT_SPECTRUM_HEIGHT_IN = 1.45


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Saved TopOpt run root containing run.yaml and variants.")
    parser.add_argument("--variant", choices=VARIANTS, default=VARIANT_THRESHOLDED)
    parser.add_argument("--target-dx-nm", type=float, default=None, help="Optional rerun grid spacing in nm.")
    parser.add_argument("--t-steps", type=int, default=None, help="Optional explicit FDTD time-step count.")
    parser.add_argument(
        "--frames", type=int, default=DEFAULT_FRAMES, help="Approximate number of saved/rendered frames."
    )
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS, help="GIF playback frames per second.")
    parser.add_argument(
        "--active-threshold",
        type=float,
        default=DEFAULT_ACTIVE_THRESHOLD,
        help="Auto-window threshold as a fraction of peak frame |E|.",
    )
    parser.add_argument(
        "--min-rendered-frames",
        type=int,
        default=DEFAULT_MIN_RENDERED_FRAMES,
        help="Minimum auto-window frame count. Use 0 to keep only physically active frames.",
    )
    parser.add_argument(
        "--boundary-trim-fraction",
        type=float,
        default=DEFAULT_BOUNDARY_TRIM_FRACTION,
        help="In auto mode, stop before the right boundary strip exceeds this fraction of peak |E|. Use 0 to disable.",
    )
    parser.add_argument(
        "--boundary-trim-cells",
        type=int,
        default=DEFAULT_BOUNDARY_TRIM_CELLS,
        help="Number of cells at the right edge used by --boundary-trim-fraction.",
    )
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI, help="Rendered figure DPI.")
    parser.add_argument("--width-in", type=float, default=DEFAULT_WIDTH_IN, help="Figure width in inches.")
    parser.add_argument("--height-in", type=float, default=DEFAULT_HEIGHT_IN, help="Figure height in inches.")
    parser.add_argument(
        "--layout",
        choices=("field", "spectrum-below"),
        default=DEFAULT_LAYOUT,
        help="GIF layout: field only, or field with a dark reflectance spectrum panel below.",
    )
    parser.add_argument(
        "--spectrum-height-in",
        type=float,
        default=DEFAULT_SPECTRUM_HEIGHT_IN,
        help="Height of the reflectance panel for --layout spectrum-below.",
    )
    parser.add_argument(
        "--left-pad-designs",
        type=float,
        default=DEFAULT_LEFT_PAD_DESIGNS,
        help="Left background gap in design-length units.",
    )
    parser.add_argument(
        "--right-pad-designs",
        type=float,
        default=DEFAULT_RIGHT_PAD_DESIGNS,
        help="Right background gap in design-length units. Defaults to --left-pad-designs for a symmetric domain.",
    )
    parser.add_argument(
        "--source-left-fraction",
        type=float,
        default=DEFAULT_SOURCE_LEFT_FRACTION,
        help="Source position as a fraction of the left gap. 0 is near the left boundary, 0.5 is centered.",
    )
    parser.add_argument(
        "--source-line",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_SHOW_SOURCE_LINE,
        help="Draw the source plane marker in the propagation panel.",
    )
    parser.add_argument(
        "--time-window",
        default="auto",
        help="Frame window: auto, full, or START_FS:STOP_FS.",
    )
    parser.add_argument(
        "--field-percentile",
        type=float,
        default=DEFAULT_FIELD_PERCENTILE,
        help="Percentile of |E| used for the symmetric field color scale.",
    )
    parser.add_argument(
        "--field-mode",
        choices=("signed", "abs"),
        default=DEFAULT_FIELD_MODE,
        help="Render signed E(x,t), or abs(E) with a sequential colormap.",
    )
    parser.add_argument(
        "--cmap",
        default=DEFAULT_FIELD_CMAP,
        help="Electric-field colormap. Try 'propagation' for signed fields, or 'inferno'/'plasma' for abs fields.",
    )
    parser.add_argument(
        "--field-alpha-gamma",
        type=float,
        default=DEFAULT_FIELD_ALPHA_GAMMA,
        help="Alpha exponent after cutoff. Larger values fade weak fields faster.",
    )
    parser.add_argument(
        "--field-alpha-cutoff",
        type=float,
        default=DEFAULT_FIELD_ALPHA_CUTOFF,
        help="Normalized |E| below this value is transparent.",
    )
    parser.add_argument(
        "--density-alpha-max",
        type=float,
        default=DEFAULT_DENSITY_ALPHA_MAX,
        help="Opacity of the density overlay at density == 1. Lower values make the material more see-through.",
    )
    parser.add_argument(
        "--field-interpolation",
        choices=("nearest", "bilinear", "bicubic"),
        default=DEFAULT_FIELD_INTERPOLATION,
        help="Image interpolation for the rendered field layer.",
    )
    parser.add_argument(
        "--dither",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Pillow GIF dithering when quantizing frames.",
    )
    parser.add_argument("--snapshot-only", action="store_true", help="Write only snapshot.png and analysis artifacts.")
    parser.add_argument("--snapshot-index", type=int, default=None, help="Saved-frame index to use for snapshot.png.")
    parser.add_argument(
        "--snapshot-time-fs", type=float, default=None, help="Nearest saved-frame time for snapshot.png."
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for the GIF artifacts.")
    return parser.parse_args(argv)


def _dx_tag(dx_m: float) -> str:
    return f"{dx_m * 1e9:g}".replace(".", "p")


def default_output_dir(run_dir: Path, variant: str, dx_m: float) -> Path:
    """Return the default standalone analysis directory."""
    return run_dir / "analysis" / f"propagation_gif_{variant}_{_dx_tag(dx_m)}nm"


def _frame_stride(t_steps: int, frames: int) -> int:
    if frames < 1:
        raise ValueError("frames must be at least 1.")
    return max(1, int(np.ceil(int(t_steps) / float(frames))))


def prepare_density_and_base_config(args: argparse.Namespace) -> tuple[RunConfig, np.ndarray, dict[str, Any]]:
    """Load, optionally rescale, and resample the saved density."""
    source_config = load_config_from_run_dir(args.run_dir)
    target_dx = source_config.grid.dx if args.target_dx_nm is None else float(args.target_dx_nm) * 1e-9
    base = scaled_config(source_config, target_dx, t_steps=args.t_steps)
    source_density = load_variant_density(args.run_dir, args.variant)
    density_len = int(base.geometry.slab_i1 - base.geometry.slab_i0)
    resample_method = "nearest" if args.variant == VARIANT_THRESHOLDED else "linear"
    density = resample_density(source_density, density_len, method=resample_method)
    provenance = {
        "source_run_dir": str(args.run_dir),
        "source_variant": args.variant,
        "source_density_npz": str(density_path(args.run_dir, args.variant)),
        "source_dx_m": float(source_config.grid.dx),
        "target_dx_m": float(target_dx),
        "source_design_length": int(source_density.size),
        "target_design_length": int(density.size),
        "source_t_steps": int(source_config.grid.t_steps),
        "target_t_steps": int(base.grid.t_steps),
        "resample_method": resample_method,
    }
    return base, density, provenance


def load_source_variant_metrics(run_dir: Path, variant: str) -> dict[str, float]:
    """Load scalar metrics saved by the source run for the selected variant."""
    path = Path(run_dir) / "summary.json"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)
    metrics = summary.get("evaluations", {}).get(variant, {})
    if not isinstance(metrics, dict):
        return {}
    loaded: dict[str, float] = {}
    for key in ("T_AC", "eta_r"):
        value = metrics.get(key)
        if isinstance(value, int | float) and np.isfinite(float(value)):
            loaded[key] = float(value)
    return loaded


def extended_config(
    base: RunConfig,
    density: np.ndarray,
    *,
    frames: int,
    left_pad_designs: float = DEFAULT_LEFT_PAD_DESIGNS,
    right_pad_designs: float | None = DEFAULT_RIGHT_PAD_DESIGNS,
    source_left_fraction: float = DEFAULT_SOURCE_LEFT_FRACTION,
    output_dir: str | Path = "output/propagation_gif",
) -> RunConfig:
    """Return a rerun config with an extended left visualization gap."""
    density_len = int(np.asarray(density).size)
    if density_len < 1:
        raise ValueError("density must contain at least one cell.")
    if left_pad_designs <= 0.0:
        raise ValueError("left_pad_designs must be positive.")
    if right_pad_designs is not None and right_pad_designs < 0.0:
        raise ValueError("right_pad_designs must be non-negative when set.")
    if not 0.0 <= source_left_fraction < 1.0:
        raise ValueError("source_left_fraction must be in [0, 1).")

    left_gap = max(4, int(np.ceil(left_pad_designs * density_len)))
    right_gap = left_gap if right_pad_designs is None else max(3, int(np.ceil(right_pad_designs * density_len)))
    n = max(4, left_gap + density_len + right_gap)
    slab_i0 = left_gap
    slab_i1 = slab_i0 + density_len
    src_pos = int(round(source_left_fraction * left_gap))
    src_pos = min(max(2, src_pos), max(2, slab_i0 - 3))
    refl_mon_pos = max(1, src_pos // 2)
    inc_mon_pos = min(slab_i0 - 2, src_pos + max(2, (slab_i0 - src_pos) // 2))
    trans_mon_pos = min(n - 2, slab_i1 + max(1, right_gap // 2))
    if not (refl_mon_pos < src_pos < inc_mon_pos < slab_i0 < slab_i1 < trans_mon_pos < n):
        raise ValueError("extended geometry could not place source and monitors in a valid order.")

    store_every = _frame_stride(base.grid.t_steps, frames)
    cfg = replace(
        base,
        run_type="reference",
        grid=replace(base.grid, n=n, store_every=store_every),
        geometry=GeometryConfig(
            slab_i0=slab_i0,
            slab_i1=slab_i1,
            src_pos=src_pos,
            refl_mon_pos=refl_mon_pos,
            inc_mon_pos=inc_mon_pos,
            trans_mon_pos=trans_mon_pos,
        ),
        outputs=OutputConfig(
            output_dir=str(output_dir),
            save_plots=False,
            save_plot_data=True,
            save_metrics_csv=False,
            plot_source=False,
            plot_reflectance_time=False,
            plot_reflectance_frequency=False,
            plot_density=False,
            plot_optimization_history=False,
        ),
    )
    cfg.validate()
    return cfg


def active_frame_indices(
    frames: np.ndarray,
    t_saved_fs: np.ndarray,
    *,
    time_window: str = "auto",
    threshold_fraction: float = DEFAULT_ACTIVE_THRESHOLD,
    min_rendered_frames: int = DEFAULT_MIN_RENDERED_FRAMES,
) -> np.ndarray:
    """Return saved-frame indices selected for rendering."""
    n_frames = int(len(frames))
    if n_frames == 0:
        raise ValueError("No field frames were stored; increase --frames or set grid.store_every > 0.")
    if time_window == "full":
        return np.arange(n_frames, dtype=int)
    if threshold_fraction < 0.0:
        raise ValueError("threshold_fraction must be non-negative.")
    if time_window != "auto":
        try:
            start_text, stop_text = time_window.split(":", 1)
            start_fs = float(start_text)
            stop_fs = float(stop_text)
        except ValueError as exc:
            raise ValueError("time_window must be 'auto', 'full', or START_FS:STOP_FS.") from exc
        if stop_fs <= start_fs:
            raise ValueError("time-window stop must be greater than start.")
        selected = np.flatnonzero((t_saved_fs >= start_fs) & (t_saved_fs <= stop_fs))
        if len(selected) == 0:
            raise ValueError("Requested time window contains no saved frames.")
        return selected.astype(int)

    envelope = np.max(np.abs(np.asarray(frames, dtype=np.float64)), axis=1)
    peak = float(np.max(envelope)) if len(envelope) else 0.0
    if peak <= 0.0:
        return np.arange(n_frames, dtype=int)
    active = np.flatnonzero(envelope >= threshold_fraction * peak)
    if len(active) == 0:
        return np.arange(n_frames, dtype=int)
    pad = max(2, int(np.ceil(0.12 * len(active))))
    start = max(0, int(active[0]) - pad)
    stop = min(n_frames, int(active[-1]) + pad + 1)
    if min_rendered_frames > 0 and stop - start < min_rendered_frames:
        target = min(n_frames, int(min_rendered_frames))
        center = 0.5 * (start + stop - 1)
        start = max(0, int(round(center - 0.5 * (target - 1))))
        stop = start + target
        if stop > n_frames:
            stop = n_frames
            start = max(0, stop - target)
    return np.arange(start, stop, dtype=int)


def trim_right_boundary_frames(
    frames: np.ndarray,
    selected: np.ndarray,
    *,
    trim_fraction: float = DEFAULT_BOUNDARY_TRIM_FRACTION,
    boundary_cells: int = DEFAULT_BOUNDARY_TRIM_CELLS,
) -> np.ndarray:
    """Trim selected frames before the right boundary strip becomes visually active."""
    selected = np.asarray(selected, dtype=int)
    if len(selected) == 0 or trim_fraction <= 0.0:
        return selected
    if not 0.0 < trim_fraction < 1.0:
        raise ValueError("boundary trim fraction must be in (0, 1), or 0 to disable.")
    if boundary_cells < 1:
        raise ValueError("boundary trim cells must be positive.")
    field = np.abs(np.asarray(frames, dtype=np.float64))
    selected_field = field[selected]
    peak = float(np.max(selected_field)) if selected_field.size else 0.0
    if peak <= 0.0:
        return selected
    cells = min(int(boundary_cells), field.shape[1])
    boundary_max = np.max(selected_field[:, -cells:], axis=1)
    active_boundary = np.flatnonzero(boundary_max >= float(trim_fraction) * peak)
    if len(active_boundary) == 0:
        return selected
    first = int(active_boundary[0])
    return selected[: max(1, first)]


def snapshot_index(result: FDTDResult, selected: np.ndarray, args: argparse.Namespace) -> int:
    """Return the selected frame index used for the preview snapshot."""
    if args.snapshot_index is not None:
        index = int(args.snapshot_index)
        if not 0 <= index < len(result.frames):
            raise ValueError("--snapshot-index is outside the saved frame range.")
        return index
    if args.snapshot_time_fs is not None:
        return int(np.argmin(np.abs(result.t_saved_fs - float(args.snapshot_time_fs))))
    selected = np.asarray(selected, dtype=int)
    envelope = np.max(np.abs(np.asarray(result.frames, dtype=np.float64)[selected]), axis=1)
    return int(selected[int(np.argmax(envelope))])


def field_scale(frames: np.ndarray, selected: np.ndarray, percentile: float) -> float:
    """Return a robust symmetric color limit for selected electric-field frames."""
    if not 0.0 < percentile <= 100.0:
        raise ValueError("field_percentile must be in (0, 100].")
    values = np.abs(np.asarray(frames, dtype=np.float64)[selected])
    scale = float(np.nanpercentile(values, percentile))
    if not np.isfinite(scale) or scale <= 0.0:
        scale = float(np.nanmax(values)) if values.size else 1.0
    return max(scale, 1e-12)


def _alpha_profile(position: np.ndarray, *, gamma: float, cutoff: float) -> np.ndarray:
    if gamma <= 0.0:
        raise ValueError("field_alpha_gamma must be positive.")
    if not 0.0 <= cutoff < 1.0:
        raise ValueError("field_alpha_cutoff must be in [0, 1).")
    magnitude = np.asarray(position, dtype=np.float64)
    alpha = np.clip((magnitude - cutoff) / max(1.0 - cutoff, 1e-12), 0.0, 1.0)
    return alpha**gamma


def _transparent_field_cmap(name: str, *, field_mode: str, alpha_gamma: float, alpha_cutoff: float):
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    if name == DEFAULT_FIELD_CMAP:
        base = mcolors.LinearSegmentedColormap.from_list(
            "propagation_field",
            [
                (0.0, "#0b3c8c"),
                (0.18, "#1d6fc1"),
                (0.50, "#f8fafc"),
                (0.82, "#f05a3a"),
                (1.0, "#b91c1c"),
            ],
        )
    else:
        base = plt.get_cmap(name)
    colors = base(np.linspace(0.0, 1.0, 256))
    if field_mode == "signed":
        position = np.abs(np.linspace(-1.0, 1.0, 256))
        alpha = _alpha_profile(position, gamma=alpha_gamma, cutoff=alpha_cutoff)
    elif field_mode == "abs":
        position = np.linspace(0.0, 1.0, 256)
        alpha = _alpha_profile(position, gamma=alpha_gamma, cutoff=alpha_cutoff)
    else:
        raise ValueError("field_mode must be 'signed' or 'abs'.")
    colors[:, 3] = alpha
    if field_mode == "signed":
        colors[124:132, 3] = 0.0
    return mcolors.ListedColormap(colors, name=f"{name}_transparent_zero")


def _field_image(frame: np.ndarray, rows: int = 96) -> np.ndarray:
    """Return a vertically uniform extrusion of the 1D electric field."""
    return np.tile(np.asarray(frame, dtype=np.float64)[np.newaxis, :], (rows, 1))


def reflectance_context(config: RunConfig, result: FDTDResult, reference: FDTDResult) -> dict[str, Any]:
    """Return compact reflectance arrays and plot ranges for rendering."""
    spectrum = reflectance_spectrum(result, reference)
    inc = signal_spectrum(reference.inc_monitor, reference.dt)
    f_hz = np.asarray(spectrum["frequency"], dtype=np.float64)
    r_f = np.asarray(spectrum["reflectance_f"], dtype=np.float64)
    inc_f = np.asarray(inc["frequency"], dtype=np.float64)
    inc_power = np.asarray(inc["power"], dtype=np.float64)
    f_lo, f_hi, _ = fwhm_bounds(inc_f, inc_power)
    positive = inc_f > 0.0
    power_scale = float(np.max(inc_power[positive])) if np.any(positive) else 0.0
    inc_norm = inc_power / power_scale if power_scale > 0.0 else inc_power
    trusted = positive & (inc_power >= 0.05 * max(power_scale, 1e-30))
    if np.any(trusted):
        fmin = float(inc_f[trusted][0])
        fmax = float(inc_f[trusted][-1])
    else:
        params = source_parameters(config.source, time_step(config.grid))
        fmin = 0.8 * params.f0
        fmax = 1.2 * params.f0
    metrics = energy_fractions(result, reference)
    return {
        "frequency_hz": f_hz,
        "reflectance_f": r_f,
        "incident_frequency_hz": inc_f,
        "incident_power": inc_power,
        "incident_power_normalized": inc_norm,
        "trusted_incident_mask_full": trusted,
        "trusted_incident_mask": trusted[positive],
        "fplot_min": fmin,
        "fplot_max": fmax,
        "fhm_lo": f_lo,
        "fhm_hi": f_hi,
        "eta_r": float(metrics["eta_r"]),
        "eta_t": float(metrics["eta_t"]),
    }


def draw_reflectance_panel(ax: Any, context: dict[str, Any]) -> None:
    """Draw a dark, compact reflectance panel suitable for a README GIF."""
    f_hz = np.asarray(context["frequency_hz"], dtype=np.float64)
    r_f = np.asarray(context["reflectance_f"], dtype=np.float64)
    inc_f = np.asarray(context["incident_frequency_hz"], dtype=np.float64)
    inc_norm = np.asarray(context["incident_power_normalized"], dtype=np.float64)
    fmin = float(context["fplot_min"])
    fmax = float(context["fplot_max"])
    visible_r = (f_hz >= fmin) & (f_hz <= fmax)
    visible_inc = (inc_f > 0.0) & (inc_f >= fmin) & (inc_f <= fmax)

    ax.set_facecolor("#05070a")
    ax.fill_between(
        inc_f[visible_inc] / 1e12,
        0.96 * inc_norm[visible_inc],
        0.0,
        color="#ff8c1a",
        alpha=0.09,
        linewidth=0,
        label="source spectrum",
        zorder=1,
    )
    ax.plot(
        inc_f[visible_inc] / 1e12,
        0.96 * inc_norm[visible_inc],
        color="#ffb000",
        alpha=0.42,
        linewidth=0.8,
        zorder=2,
    )
    ax.plot(
        f_hz[visible_r] / 1e12,
        r_f[visible_r],
        color="#f8fafc",
        linewidth=2.35,
        label="TopOpt reflectance",
        zorder=3,
    )
    f_lo = float(context["fhm_lo"])
    f_hi = float(context["fhm_hi"])
    if np.isfinite(f_lo):
        ax.axvline(f_lo / 1e12, color="#94a3b8", linestyle="--", linewidth=0.8, alpha=0.55, zorder=2)
    if np.isfinite(f_hi):
        ax.axvline(f_hi / 1e12, color="#94a3b8", linestyle="--", linewidth=0.8, alpha=0.55, zorder=2)
    ax.set_xlim(fmin / 1e12, fmax / 1e12)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("frequency (THz)", color="#cbd5e1", fontsize=8, labelpad=2)
    ax.set_ylabel("reflectance", color="#cbd5e1", fontsize=8, labelpad=4)
    ax.tick_params(axis="both", colors="#94a3b8", labelsize=7, length=2.0, width=0.6, pad=1)
    ax.grid(True, color="#334155", alpha=0.24, linewidth=0.55)
    for spine in ax.spines.values():
        spine.set_color("#1e293b")
        spine.set_linewidth(0.7)
    legend = ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.42, 0.08),
        frameon=True,
        facecolor="#05070a",
        edgecolor="none",
        framealpha=0.70,
        fontsize=7.5,
        labelcolor="#dbeafe",
        handlelength=1.7,
        borderaxespad=0.0,
    )
    for text in legend.get_texts():
        text.set_color("#dbeafe")
    metric_lines = [rf"$\eta_{{\mathrm{{r}}}}$ = {float(context['eta_r']):.3f}"]
    if context.get("T_AC") is not None:
        metric_lines.append(rf"$\mathcal{{T}}_{{AC}}$ = {float(context['T_AC']):.3f}")
    ax.text(
        0.66,
        0.095,
        "\n".join(metric_lines),
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        color="#f8fafc",
        fontsize=8.5,
        bbox={"facecolor": "#05070a", "edgecolor": "none", "alpha": 0.70, "pad": 2.0},
    )


def render_frame_array(
    config: RunConfig,
    density: np.ndarray,
    frame: np.ndarray,
    t_fs: float,
    *,
    vlim: float,
    cmap: str,
    field_mode: str,
    field_alpha_gamma: float,
    field_alpha_cutoff: float,
    field_interpolation: str,
    density_alpha_max: float = DEFAULT_DENSITY_ALPHA_MAX,
    width_in: float,
    height_in: float,
    layout: str,
    spectrum_height_in: float,
    source_line: bool,
    reflectance_data: dict[str, Any] | None,
    dpi: int,
) -> np.ndarray:
    """Render one GIF frame to an RGB array."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x_um = np.arange(config.grid.n, dtype=np.float64) * config.grid.dx * 1e6
    extent = [float(x_um[0]), float(x_um[-1]), -1.0, 1.0]
    rho_full = np.zeros(config.grid.n, dtype=np.float64)
    rho_full[config.geometry.slab_i0 : config.geometry.slab_i1] = np.asarray(density, dtype=np.float64)
    field_cmap = _transparent_field_cmap(
        cmap,
        field_mode=field_mode,
        alpha_gamma=field_alpha_gamma,
        alpha_cutoff=field_alpha_cutoff,
    )
    field = np.asarray(frame, dtype=np.float64)
    if field_mode == "signed":
        field_plot = field
        vmin = -vlim
        vmax = vlim
    elif field_mode == "abs":
        field_plot = np.abs(field)
        vmin = 0.0
        vmax = vlim
    else:
        raise ValueError("field_mode must be 'signed' or 'abs'.")

    if layout == "field":
        fig, ax = plt.subplots(figsize=(width_in, height_in), dpi=dpi)
        ax_spec = None
    elif layout == "spectrum-below":
        if reflectance_data is None:
            raise ValueError("reflectance_data is required for layout='spectrum-below'.")
        if spectrum_height_in <= 0.0:
            raise ValueError("spectrum_height_in must be positive.")
        fig, (ax, ax_spec) = plt.subplots(
            2,
            1,
            figsize=(width_in, height_in + spectrum_height_in),
            dpi=dpi,
            gridspec_kw={"height_ratios": [height_in, spectrum_height_in]},
        )
    else:
        raise ValueError("layout must be 'field' or 'spectrum-below'.")
    fig.patch.set_facecolor("black")
    ax.set_facecolor("black")
    ax.imshow(
        _field_image(field_plot),
        cmap=field_cmap,
        vmin=vmin,
        vmax=vmax,
        extent=extent,
        aspect="auto",
        interpolation=field_interpolation,
        zorder=3,
    )
    material_luminance = np.clip(rho_full, 0.0, 1.0)
    ax.imshow(
        material_luminance[np.newaxis, :],
        cmap="gray",
        vmin=0.0,
        vmax=1.0,
        alpha=(material_luminance * density_alpha_max)[np.newaxis, :],
        extent=extent,
        aspect="auto",
        interpolation="nearest",
        zorder=2,
    )
    if source_line:
        src_x = x_um[config.geometry.src_pos]
        ax.axvline(src_x, color="#f3d36b", linewidth=0.85, alpha=0.78, zorder=4)
    ax.text(
        0.985,
        0.88,
        f"{t_fs:,.0f} fs",
        transform=ax.transAxes,
        ha="right",
        va="center",
        color="#d8dde7",
        fontsize=9,
        alpha=0.88,
    )
    ax.set_xlim(float(x_um[0]), float(x_um[-1]))
    ax.set_ylim(-1.0, 1.0)
    ax.set_yticks([])
    ax.set_xlabel(r"x ($\mu$m)", color="#b8beca", fontsize=8, labelpad=1)
    ax.tick_params(axis="x", colors="#9ca3af", labelsize=7, length=2.0, width=0.6, pad=1)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if ax_spec is None:
        fig.subplots_adjust(left=0.012, right=0.998, bottom=0.34, top=0.98)
    else:
        draw_reflectance_panel(ax_spec, reflectance_data)
        fig.subplots_adjust(left=0.115, right=0.992, bottom=0.16, top=0.985, hspace=0.38)
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    rgb = rgba[:, :, :3].copy()
    plt.close(fig)
    return rgb


def save_snapshot(path: Path, image: np.ndarray) -> None:
    """Save a PNG snapshot."""
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path)


def save_gif(path: Path, images: list[np.ndarray], *, fps: int, dither: bool) -> None:
    """Save RGB arrays as an animated GIF."""
    from PIL import Image

    if fps < 1:
        raise ValueError("fps must be at least 1.")
    if not images:
        raise ValueError("No images supplied for GIF writing.")
    path.parent.mkdir(parents=True, exist_ok=True)
    dither_mode = Image.Dither.FLOYDSTEINBERG if dither else Image.Dither.NONE
    pil_images = [
        Image.fromarray(image).convert("P", palette=Image.Palette.ADAPTIVE, dither=dither_mode) for image in images
    ]
    duration_ms = int(round(1000.0 / float(fps)))
    pil_images[0].save(
        path,
        save_all=True,
        append_images=pil_images[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
        disposal=2,
    )


def plot_reflectance_artifacts(config: RunConfig, result: FDTDResult, reference: FDTDResult, output_dir: Path) -> Path:
    """Save a standalone reflectance verification PNG/NPZ."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    context = reflectance_context(config, result, reference)
    f_hz = np.asarray(context["frequency_hz"], dtype=np.float64)
    r_f = np.asarray(context["reflectance_f"], dtype=np.float64)
    inc_f = np.asarray(context["incident_frequency_hz"], dtype=np.float64)
    inc_power = np.asarray(context["incident_power"], dtype=np.float64)
    inc_norm = np.asarray(context["incident_power_normalized"], dtype=np.float64)
    fmin = float(context["fplot_min"])
    fmax = float(context["fplot_max"])
    f_lo = float(context["fhm_lo"])
    f_hi = float(context["fhm_hi"])
    visible_r = (f_hz >= fmin) & (f_hz <= fmax)

    path = output_dir / "reflectance_frequency.png"
    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=180)
    ax_s = ax.twinx()
    ax.plot(f_hz[visible_r] / 1e12, r_f[visible_r], color="#2563eb", linewidth=1.5, label="design")
    visible_inc = (inc_f > 0.0) & (inc_f >= fmin) & (inc_f <= fmax)
    ax_s.plot(inc_f[visible_inc] / 1e12, inc_norm[visible_inc], color="#ef4444", linewidth=1.0, alpha=0.85)
    if np.isfinite(f_lo):
        ax.axvline(f_lo / 1e12, color="0.2", linestyle="--", linewidth=0.9)
    if np.isfinite(f_hi):
        ax.axvline(f_hi / 1e12, color="0.2", linestyle="--", linewidth=0.9)
    ax.set_xlim(fmin / 1e12, fmax / 1e12)
    ax.set_ylim(0.0, 1.05)
    ax_s.set_ylim(0.0, 1.05)
    ax.set_xlabel("frequency (THz)")
    ax.set_ylabel("reflectance")
    ax_s.set_ylabel("incident power, normalized", color="#ef4444")
    ax.set_title(rf"Reflectance verification, $\eta_{{\mathrm{{r}}}}$ = {context['eta_r']:.4f}")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)

    trusted_pos = np.asarray(context["trusted_incident_mask"], dtype=bool)
    save_plot_data(
        path,
        {
            "plot_kind": "propagation_gif_reflectance_frequency",
            "fplot_min": fmin,
            "fplot_max": fmax,
            "fhm_lo": f_lo,
            "fhm_hi": f_hi,
            "eta_r": context["eta_r"],
            "eta_t": context["eta_t"],
        },
        {
            "frequency_hz": f_hz,
            "frequency_thz": f_hz / 1e12,
            "reflectance_f": r_f,
            "reflectance_f_trusted": np.where(trusted_pos, r_f, np.nan),
            "trusted_incident_mask": trusted_pos.astype(np.int8),
            "incident_monitor_frequency_hz": inc_f,
            "incident_monitor_fft_power": inc_power,
            "incident_monitor_fft_power_normalized": inc_norm,
            "design_eta_r": np.asarray(context["eta_r"]),
            "design_eta_t": np.asarray(context["eta_t"]),
        },
    )
    return path


def run_propagation_gif(args: argparse.Namespace) -> dict[str, Any]:
    """Run the standalone propagation rendering workflow."""
    args.run_dir = Path(args.run_dir)
    base, density, provenance = prepare_density_and_base_config(args)
    source_metrics = load_source_variant_metrics(args.run_dir, args.variant)
    output_dir = args.output_dir or default_output_dir(args.run_dir, args.variant, base.grid.dx)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = extended_config(
        base,
        density,
        frames=args.frames,
        left_pad_designs=args.left_pad_designs,
        right_pad_designs=args.right_pad_designs,
        source_left_fraction=args.source_left_fraction,
        output_dir=output_dir,
    )
    imported_npz = write_imported_density_npz(config, output_dir, density, provenance=provenance)

    reference = run_empty_reference(config)
    result = run_fdtd(config, density=density, reference_refl_monitor=reference.refl_monitor)
    selected = active_frame_indices(
        result.frames,
        result.t_saved_fs,
        time_window=args.time_window,
        threshold_fraction=args.active_threshold,
        min_rendered_frames=args.min_rendered_frames,
    )
    if args.time_window == "auto":
        selected = trim_right_boundary_frames(
            result.frames,
            selected,
            trim_fraction=args.boundary_trim_fraction,
            boundary_cells=args.boundary_trim_cells,
        )
    vlim = field_scale(result.frames, selected, args.field_percentile)
    snap_index = snapshot_index(result, selected, args)
    refl_context = reflectance_context(config, result, reference)
    refl_context.update(source_metrics)
    snapshot = render_frame_array(
        config,
        density,
        result.frames[snap_index],
        float(result.t_saved_fs[snap_index]),
        vlim=vlim,
        cmap=args.cmap,
        field_mode=args.field_mode,
        field_alpha_gamma=args.field_alpha_gamma,
        field_alpha_cutoff=args.field_alpha_cutoff,
        density_alpha_max=args.density_alpha_max,
        field_interpolation=args.field_interpolation,
        width_in=args.width_in,
        height_in=args.height_in,
        layout=args.layout,
        spectrum_height_in=args.spectrum_height_in,
        source_line=args.source_line,
        reflectance_data=refl_context,
        dpi=args.dpi,
    )
    snapshot_path = output_dir / "snapshot.png"
    save_snapshot(snapshot_path, snapshot)

    gif_path = output_dir / "propagation.gif"
    if not args.snapshot_only:
        images = [
            render_frame_array(
                config,
                density,
                result.frames[index],
                float(result.t_saved_fs[index]),
                vlim=vlim,
                cmap=args.cmap,
                field_mode=args.field_mode,
                field_alpha_gamma=args.field_alpha_gamma,
                field_alpha_cutoff=args.field_alpha_cutoff,
                density_alpha_max=args.density_alpha_max,
                field_interpolation=args.field_interpolation,
                width_in=args.width_in,
                height_in=args.height_in,
                layout=args.layout,
                spectrum_height_in=args.spectrum_height_in,
                source_line=args.source_line,
                reflectance_data=refl_context,
                dpi=args.dpi,
            )
            for index in selected
        ]
        save_gif(gif_path, images, fps=args.fps, dither=args.dither)

    reflectance_path = plot_reflectance_artifacts(config, result, reference, output_dir)
    metadata = {
        "output_dir": str(output_dir),
        "gif_path": None if args.snapshot_only else str(gif_path),
        "snapshot_path": str(snapshot_path),
        "reflectance_frequency_png": str(reflectance_path),
        "reflectance_frequency_npz": str(reflectance_path.with_suffix(".npz")),
        "imported_density_npz": str(imported_npz),
        "provenance": provenance,
        "rendering": {
            "frames_requested": int(args.frames),
            "saved_frames": int(len(result.frames)),
            "rendered_frames": int(1 if args.snapshot_only else len(selected)),
            "selected_frame_start": int(selected[0]),
            "selected_frame_stop": int(selected[-1]),
            "snapshot_index": int(snap_index),
            "snapshot_time_fs": float(result.t_saved_fs[snap_index]),
            "time_window": str(args.time_window),
            "fps": int(args.fps),
            "active_threshold": float(args.active_threshold),
            "min_rendered_frames": int(args.min_rendered_frames),
            "boundary_trim_fraction": float(args.boundary_trim_fraction),
            "boundary_trim_cells": int(args.boundary_trim_cells),
            "dpi": int(args.dpi),
            "width_in": float(args.width_in),
            "height_in": float(args.height_in),
            "layout": str(args.layout),
            "spectrum_height_in": float(args.spectrum_height_in),
            "source_left_fraction": float(args.source_left_fraction),
            "source_line": bool(args.source_line),
            "field_mode": str(args.field_mode),
            "field_percentile": float(args.field_percentile),
            "field_vlim": float(vlim),
            "cmap": str(args.cmap),
            "field_alpha_gamma": float(args.field_alpha_gamma),
            "field_alpha_cutoff": float(args.field_alpha_cutoff),
            "density_alpha_max": float(args.density_alpha_max),
            "field_interpolation": str(args.field_interpolation),
            "dither": bool(args.dither),
        },
        "extended_geometry": {
            "n": int(config.grid.n),
            "dx_m": float(config.grid.dx),
            "t_steps": int(config.grid.t_steps),
            "store_every": int(config.grid.store_every),
            "slab_i0": int(config.geometry.slab_i0),
            "slab_i1": int(config.geometry.slab_i1),
            "src_pos": int(config.geometry.src_pos),
            "refl_mon_pos": int(config.geometry.refl_mon_pos),
            "inc_mon_pos": int(config.geometry.inc_mon_pos),
            "trans_mon_pos": int(config.geometry.trans_mon_pos),
        },
    }
    write_json(output_dir / "propagation_metadata.json", metadata)
    return metadata


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    args = parse_args(argv)
    metadata = run_propagation_gif(args)
    print(f"Saved propagation artifacts to {metadata['output_dir']}")
    print(f"Snapshot: {metadata['snapshot_path']}")
    if metadata["gif_path"] is not None:
        print(f"GIF: {metadata['gif_path']}")
    print(f"Reflectance: {metadata['reflectance_frequency_png']}")


if __name__ == "__main__":
    main()
