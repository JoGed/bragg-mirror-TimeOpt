"""Typed configuration objects and YAML loading."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml


def _section(data: dict[str, Any], name: str) -> dict[str, Any]:
    value = data.get(name, {})
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TypeError(f"Config section {name!r} must be a mapping.")
    return value


@dataclass(frozen=True)
class GridConfig:
    """Spatial and temporal discretization."""

    n: int = 701
    dx: float = 20e-9
    cfl: float = 0.95
    t_steps: int = 25000
    store_every: int = 0

    def validate(self) -> None:
        """Validate grid settings."""
        if self.n < 4:
            raise ValueError("grid.n must be at least 4.")
        if self.dx <= 0.0:
            raise ValueError("grid.dx must be positive.")
        if not 0.0 < self.cfl < 1.0:
            raise ValueError("grid.cfl must be in (0, 1).")
        if self.t_steps < 2:
            raise ValueError("grid.t_steps must be at least 2.")
        if self.store_every < 0:
            raise ValueError("grid.store_every must be non-negative; use 0 to disable stored field frames.")


@dataclass(frozen=True)
class MaterialConfig:
    """Relative permittivities for background and design material."""

    eps_background: float = 1.0
    eps_design: float = 1.5

    def validate(self) -> None:
        """Validate material settings."""
        if self.eps_background <= 0.0 or self.eps_design <= 0.0:
            raise ValueError("Relative permittivities must be positive.")


@dataclass(frozen=True)
class GeometryConfig:
    """Grid indices for the design region, source, and monitors."""

    slab_i0: int = 150
    slab_i1: int = 510
    src_pos: int = 70
    refl_mon_pos: int = 40
    inc_mon_pos: int = 100
    trans_mon_pos: int = 560

    def validate(self, grid: GridConfig) -> None:
        """Validate geometric indices against the grid."""
        if not 0 <= self.slab_i0 < self.slab_i1 <= grid.n:
            raise ValueError("Require 0 <= slab_i0 < slab_i1 <= grid.n.")
        for name, value in (
            ("src_pos", self.src_pos),
            ("refl_mon_pos", self.refl_mon_pos),
            ("inc_mon_pos", self.inc_mon_pos),
            ("trans_mon_pos", self.trans_mon_pos),
        ):
            if not 1 <= value < grid.n - 1:
                raise ValueError(f"geometry.{name} must be an interior grid index.")


@dataclass(frozen=True)
class SourceConfig:
    """Broadband sinc source parameters."""

    center_wavelength: float = 1000e-9
    fwhm_fraction: float = 0.35
    lobes: int = 6
    delay: float = 0.0
    waveform: str = "hann_sinc"

    def validate(self) -> None:
        """Validate source settings."""
        if self.center_wavelength <= 0.0:
            raise ValueError("source.center_wavelength must be positive.")
        if self.fwhm_fraction <= 0.0:
            raise ValueError("source.fwhm_fraction must be positive.")
        if self.lobes < 1:
            raise ValueError("source.lobes must be at least 1.")
        if self.delay < 0.0:
            raise ValueError("source.delay must be non-negative.")
        if self.waveform not in {"hann_sinc", "gaussian"}:
            raise ValueError("source.waveform must be 'hann_sinc' or 'gaussian'.")


@dataclass(frozen=True)
class DesignConfig:
    """Initial or fixed density design settings."""

    kind: str = "uniform"
    value: float = 0.5
    random_seed: int = 42
    random_low: float = 0.0
    random_high: float = 1.0
    imported_npz: str | None = None

    def validate(self) -> None:
        """Validate density initialization settings."""
        allowed = {"uniform", "random", "periodic", "chirped_g", "imported"}
        if self.kind not in allowed:
            raise ValueError(f"design.kind must be one of {sorted(allowed)}, got {self.kind!r}.")
        if not 0.0 <= self.value <= 1.0:
            raise ValueError("design.value must be in [0, 1].")
        if not 0.0 <= self.random_low <= self.random_high <= 1.0:
            raise ValueError("Require 0 <= random_low <= random_high <= 1.")
        if self.kind == "imported" and not self.imported_npz:
            raise ValueError("design.imported_npz is required when design.kind='imported'.")


@dataclass(frozen=True)
class ObjectiveConfig:
    """Time-domain reflection objective settings."""

    mode: str = "eta_r"

    def validate(self) -> None:
        """Validate objective settings."""
        allowed = {"eta_r", "eta_r_t_ac_penalty"}
        if self.mode not in allowed:
            raise ValueError(f"objective.mode must be one of {sorted(allowed)}, got {self.mode!r}.")


@dataclass(frozen=True)
class AutocorrelationConfig:
    """Autocorrelation constraint and soft-penalty settings."""

    enabled: bool = False
    # Preserve historical AC reporting even when AC is not optimized. Disable
    # both this and enabled for a deliberately AC-free energy timing run.
    diagnostics: bool = True
    constraint: bool = False
    # Bound is the MMA inequality threshold for ``metric <= bound``.  The
    # linear penalty objective uses the source-normalized metric directly and
    # does not treat this as a tunable penalty scale.
    bound: float = 1.0
    tau_min: float | None = None
    tau_min_fs: float | None = None
    lag_threshold: float = 1e-2
    eps: float = 1e-30
    penalty_alpha: float = 0.01

    def tau_min_s(self) -> float | None:
        """Return the configured lag cutoff in seconds, if explicit."""
        if self.tau_min is not None:
            return float(self.tau_min)
        if self.tau_min_fs is not None:
            return float(self.tau_min_fs) * 1e-15
        return None

    def validate(self) -> None:
        """Validate autocorrelation settings."""
        if self.bound <= 0.0:
            raise ValueError("autocorrelation.bound must be positive.")
        if self.tau_min is not None and self.tau_min < 0.0:
            raise ValueError("autocorrelation.tau_min must be non-negative.")
        if self.tau_min_fs is not None and self.tau_min_fs < 0.0:
            raise ValueError("autocorrelation.tau_min_fs must be non-negative.")
        if self.lag_threshold < 0.0:
            raise ValueError("autocorrelation.lag_threshold must be non-negative.")
        if self.constraint and not self.enabled:
            raise ValueError("autocorrelation.constraint requires autocorrelation.enabled=true.")
        if self.eps <= 0.0:
            raise ValueError("autocorrelation.eps must be positive.")
        if not 0.0 <= self.penalty_alpha <= 1.0:
            raise ValueError("autocorrelation.penalty_alpha must be in [0, 1].")


@dataclass(frozen=True)
class OptimizerConfig:
    """mmapy MMA and finite-difference check settings."""

    move_limit: float = 0.2
    maxeval: int = 160
    density_filter_radius_cells: float = 2.001
    polish_maxeval: int = 300
    polish_start_from_filtered_physical: bool = True
    do_fd_check: bool = True
    fd_check_final: bool = True
    fd_h: float = 1e-3
    fd_check_every_eval: bool = False

    def validate(self) -> None:
        """Validate optimizer settings."""
        if not 0.0 < self.move_limit <= 1.0:
            raise ValueError("optimizer.move_limit must be in (0, 1].")
        if self.maxeval < 1:
            raise ValueError("optimizer.maxeval must be at least 1.")
        if self.density_filter_radius_cells < 0.0:
            raise ValueError("optimizer.density_filter_radius_cells must be non-negative.")
        if self.polish_maxeval < 0:
            raise ValueError("optimizer.polish_maxeval must be non-negative.")
        if self.fd_h <= 0.0:
            raise ValueError("optimizer.fd_h must be positive.")


@dataclass(frozen=True)
class OutputConfig:
    """Output paths and optional artifact switches."""

    output_dir: str = "output/run"
    save_plots: bool = True
    save_plot_data: bool = True
    save_metrics_csv: bool = True
    plot_format: str = "png"
    plot_source: bool = True
    plot_reflectance_time: bool = True
    plot_reflectance_frequency: bool = True
    plot_density: bool = False
    plot_optimization_history: bool = True
    evaluate_thresholded: bool = True

    def validate(self) -> None:
        """Validate output settings."""
        if self.plot_format not in {"png", "pdf"}:
            raise ValueError("outputs.plot_format must be 'png' or 'pdf'.")


@dataclass(frozen=True)
class RunConfig:
    """Complete configuration for one reference or optimization run."""

    run_type: str = "reference"
    grid: GridConfig = field(default_factory=GridConfig)
    materials: MaterialConfig = field(default_factory=MaterialConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    source: SourceConfig = field(default_factory=SourceConfig)
    design: DesignConfig = field(default_factory=DesignConfig)
    objective: ObjectiveConfig = field(default_factory=ObjectiveConfig)
    autocorrelation: AutocorrelationConfig = field(default_factory=AutocorrelationConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    outputs: OutputConfig = field(default_factory=OutputConfig)

    def validate(self) -> None:
        """Validate all sections and cross-section constraints."""
        if self.run_type not in {"reference", "optimization"}:
            raise ValueError("run_type must be 'reference' or 'optimization'.")
        self.grid.validate()
        self.materials.validate()
        self.geometry.validate(self.grid)
        self.source.validate()
        self.design.validate()
        self.objective.validate()
        self.autocorrelation.validate()
        self.optimizer.validate()
        self.outputs.validate()
        if self.objective.mode == "eta_r_t_ac_penalty" and not self.autocorrelation.enabled:
            raise ValueError("objective.mode='eta_r_t_ac_penalty' requires autocorrelation.enabled=true.")

    def to_dict(self) -> dict[str, Any]:
        """Convert the configuration to nested plain Python data."""
        return asdict(self)

    def with_updates(self, run_type: str | None, output_dir: str | None) -> RunConfig:
        """Return a copy with common command-line overrides applied."""
        cfg = self
        if run_type is not None:
            cfg = replace(cfg, run_type=run_type)
        if output_dir is not None:
            cfg = replace(cfg, outputs=replace(cfg.outputs, output_dir=output_dir))
        cfg.validate()
        return cfg


def run_config_from_dict(data: dict[str, Any]) -> RunConfig:
    """Build a validated :class:`RunConfig` from nested mappings."""
    cfg = RunConfig(
        run_type=str(data.get("run_type", "reference")),
        grid=GridConfig(**_section(data, "grid")),
        materials=MaterialConfig(**_section(data, "materials")),
        geometry=GeometryConfig(**_section(data, "geometry")),
        source=SourceConfig(**_section(data, "source")),
        design=DesignConfig(**_section(data, "design")),
        objective=ObjectiveConfig(**_section(data, "objective")),
        autocorrelation=AutocorrelationConfig(**_section(data, "autocorrelation")),
        optimizer=OptimizerConfig(**_section(data, "optimizer")),
        outputs=OutputConfig(**_section(data, "outputs")),
    )
    cfg.validate()
    return cfg


def load_config(path: str | Path) -> RunConfig:
    """Load a run configuration from YAML."""
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise TypeError("Top-level YAML configuration must be a mapping.")
    return run_config_from_dict(data)


def dump_config(config: RunConfig, path: str | Path) -> None:
    """Write a run configuration as YAML."""
    with Path(path).open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config.to_dict(), handle, sort_keys=True)
