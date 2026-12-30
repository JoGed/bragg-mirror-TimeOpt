"""Cost-bounded opt-in MMA source policy; one optimized source per update."""

import json
import math
from pathlib import Path

import numpy as np

from grating import telemetry
from grating.asw_single_source import combined_source, evaluate_single
from grating.comparison import gaussian_component, incident_half_power_band, minimum_frequency
from grating.constraints import compute_autocorrelation_terms
from grating.fdtd import run_empty_reference
from grating.filtering import max_density_change
from grating.optimize import _MMAStageEvaluator, _record_row


def update_targets(ledger, candidates, *, band, width_fraction):
    """Return (center, count) pairs without mutating the input.

    Merge into the nearest resident center within half its power FWHM.
    Ties use insertion order. A new center is retained otherwise. Band edges
    are allowed. No entry is dropped and no source center is averaged.
    """
    if not 0 < width_fraction < 1 or not band[0] < band[1]:
        raise ValueError("Invalid cumulative-target settings")
    if any(not math.isfinite(f) or not band[0] <= f <= band[1] for f in [p[0] for p in ledger] + list(candidates)):
        raise ValueError("All targets must be finite and inside the fixed band")
    if any(not isinstance(count, int) or count <= 0 for _, count in ledger):
        raise ValueError("Counts must be positive integers")
    result = list(ledger)
    for frequency in sorted(candidates):
        near = [
            (abs(frequency - center), i)
            for i, (center, _) in enumerate(result)
            if abs(frequency - center) <= 0.5 * width_fraction * center
        ]
        if near:
            index = min(near)[1]
            center, count = result[index]
            result[index] = (center, count + 1)
        else:
            result.append((frequency, 1))
    return result


class SingleSourcePolicy:
    def __init__(self, output_dir, *, total=460, block=20, width=0.025):
        if total <= 100 or block <= 0 or not 0 < width < 1:
            raise ValueError("ASW requires an adaptive interval and a positive refresh interval and width")
        self.total, self.block, self.gaussian_width = total, block, width
        self.band = None
        self.cache = {}
        self.gradient_checks = []
        self.verification_sweeps = 0
        self.output_dir = Path(output_dir)
        (self.output_dir / "sources").mkdir()
        self.ledger = []
        self.events = []
        self.samples = None
        self.active_reference = None
        self.last_epoch = None
        self.source_info = None
        self.before_final_broadband = None

    def reference(self, active, nominal, broadband_reference):
        """At most two new components per refresh; normalize each only once.

        The old generic 16-entry LRU could re-simulate old empty references
        if a later seed acquired more than 16 targets. This cache has an explicit
        protocol-derived bound, independent of optimization trajectory.
        """
        if active.source == nominal.source:
            return broadband_reference
        if active.source not in self.cache:
            maximum = 2 * ((self.total - 100 + self.block - 1) // self.block)
            if len(self.cache) >= maximum:
                raise ValueError("Exceeded declared source-admission bound")
            self.cache[active.source] = run_empty_reference(active)
        return self.cache[active.source]

    def __call__(self, *args, **kwargs):
        return SingleSourceEvaluator(*args, policy=self, **kwargs)


class SingleSourceEvaluator(_MMAStageEvaluator):
    def __init__(self, *args, policy, **kwargs):
        super().__init__(*args, **kwargs)
        self.policy = policy
        self.source_index = None
        self.band = incident_half_power_band(self.reference)
        if policy.band is not None and policy.band != self.band:
            raise ValueError("Band changed")
        policy.band = self.band

    def evaluate(self, raw_density, *, compute_gradient):
        raw = np.clip(np.asarray(raw_density, dtype=float).ravel(), 0, 1)
        index = self.iteration_offset + len(self.rows)
        p = self.policy
        if (
            getattr(self, "cache_index", None) == index
            and self._cache is not None
            and np.array_equal(raw, self._cache_raw)
            and (self._cache_has_gradient or not compute_gradient)
        ):
            return self._cache
        adaptive = 50 <= index < p.total - 50
        scan = None
        if self.source_index != index:
            if adaptive:
                epoch = (index - 50) // p.block
                if epoch != p.last_epoch:
                    with telemetry.measure("broadband_scan"):
                        scan = evaluate_single(
                            self.config, raw, self.filter_matrix, self.reference, None, gradient=False
                        )
                    edges = np.linspace(*self.band, 3)
                    centers = [
                        minimum_frequency(scan[0], self.reference, (lo, hi))
                        for lo, hi in zip(edges[:-1], edges[1:], strict=True)
                    ]
                    p.ledger = update_targets(p.ledger, centers, band=self.band, width_fraction=p.gaussian_width)
                    count = sum(m for _, m in p.ledger)
                    configs = [self.config] + [
                        gaussian_component(self.config, f, p.gaussian_width) for f, _ in p.ledger
                    ]
                    # Component EMPTY references only on admission/cache miss;
                    # never a component design solve or component adjoint.
                    refs = [p.reference(c, self.config, self.reference) for c in configs]
                    weights = [0.5] + [0.5 * m / count for _, m in p.ledger]
                    p.samples, p.source_info = combined_source(configs, refs, weights)
                    if p.source_info["omitted_source_energy_fraction"] > 1e-6:
                        raise ValueError("Synthesized source exceeds declared omitted-energy tolerance")
                    p.active_reference = run_empty_reference(self.config, source_samples=p.samples)
                    frequency = np.fft.rfftfreq(self.config.grid.t_steps, self.reference.dt)
                    mask = (frequency >= self.band[0]) & (frequency <= self.band[1])
                    source_power = abs(np.fft.rfft(p.active_reference.inc_monitor)) ** 2
                    baseline_power = abs(np.fft.rfft(self.reference.inc_monitor)) ** 2
                    p.source_info["min_power_ratio_to_half_broadband"] = float(
                        np.min(source_power[mask] / (0.5 * baseline_power[mask]))
                    )
                    p.last_epoch = epoch
                    event = dict(iteration=index + 1, candidates_hz=centers, ledger=list(p.ledger), **p.source_info)
                    p.events.append(event)
                    np.savez_compressed(
                        p.output_dir / "sources" / f"update-{index + 1:03d}.npz",
                        e=p.samples[0],
                        h=p.samples[1],
                        incident=p.active_reference.inc_monitor,
                    )
                    (p.output_dir / "source-events.json").write_text(json.dumps(p.events, indent=2) + "\n")
                self.samples, self.active_reference = p.samples, p.active_reference
                self.source_key = p.source_info["sha256"]
            else:
                self.samples, self.active_reference = None, self.reference
                self.source_key = "original_broadband"
            self.source_index = index
        active = evaluate_single(
            self.config, raw, self.filter_matrix, self.active_reference, self.samples, gradient=compute_gradient
        )
        if not adaptive:
            scan = active
        ac = (
            None
            if scan is None
            else compute_autocorrelation_terms(self.config, scan[0], self.reference, compute_gradient=False)
        )
        data = dict(
            raw_density=raw,
            physical_density=active[3],
            forward=active[0],
            terms=active[1],
            objective_grad_raw=active[2],
            constraint_grad_raw=None,
            ac_terms=None,
            penalty=None,
            index=index,
            scan=scan,
            broadband_ac=ac,
            source_sha256=self.source_key,
        )
        self._cache_raw, self._cache_has_gradient, self._cache = raw.copy(), compute_gradient, data
        self.cache_index = index
        return data

    def check_gradient(self, data):
        raw = data["raw_density"]
        direction = np.random.default_rng(314159).normal(size=len(raw)) * raw * (1 - raw)
        norm = np.linalg.norm(direction)
        if norm < 1e-14:
            return dict(passed=None, status="no_interior_direction")
        direction /= norm
        mask = abs(direction) > 1e-15
        admissible = np.min(np.minimum(raw[mask], 1 - raw[mask]) / abs(direction[mask]))
        slope = float(data["objective_grad_raw"] @ direction)
        rows = []
        for base in [1e-3, 1e-4, 1e-5]:
            h = min(base, 0.25 * admissible)
            values = [
                evaluate_single(
                    self.config,
                    raw + sign * h * direction,
                    self.filter_matrix,
                    self.active_reference,
                    self.samples,
                    gradient=False,
                )[1].objective
                for sign in [1, -1]
            ]
            fd = (values[0] - values[1]) / (2 * h)
            rows.append(
                dict(
                    h=float(h),
                    fd=fd,
                    adjoint=slope,
                    passed=bool(abs(fd - slope) <= 1e-7 + 2e-4 * max(abs(slope), abs(fd))),
                )
            )
        return dict(passed=sum(r["passed"] for r in rows) >= 2, status="checked", rows=rows)

    def record(self, raw_density, data=None):
        data = self.evaluate(raw_density, compute_gradient=True) if data is None else data
        p = self.policy
        i = data["index"]
        rho = data["physical_density"]
        grad = data["objective_grad_raw"]
        if not self.rows or i in (50, p.total - 50 - p.block, p.total - 50):
            before = telemetry.snapshot()["sweep_equivalents"]
            with telemetry.measure("gradient_check"):
                check = self.check_gradient(data)
            p.verification_sweeps += telemetry.snapshot()["sweep_equivalents"] - before
            p.gradient_checks.append(dict(iteration=i + 1, source_sha256=self.source_key, **check))
            if check["passed"] is False:
                raise ValueError("Single-source frozen gradient failed")
        row = _record_row(i + 1, data["terms"], rho, grad, None, None, None, None)
        scan = data["scan"]
        ac = data["broadband_ac"]
        row.update(
            stage=self.stage.label,
            stage_label=self.stage.label,
            stage_index=self.stage.stage_index,
            filter_radius_cells=self.stage.filter_radius_cells,
            move_limit=self.config.optimizer.move_limit,
            density_change=max_density_change(self.previous_physical_density, rho),
            source_sha256=self.source_key,
            pulse="single_adapted" if self.samples is not None else "broadband",
            broadband_eta_r=None if scan is None else scan[1].eta_r,
            broadband_T_AC=None if ac is None else ac.metric,
            broadband_scan_measured=scan is not None,
            component_count=1 if self.samples is None else len(p.ledger) + 1,
            optimized_source_count=1,
            verification_sweeps=p.verification_sweeps,
        )
        signal = data["forward"].e_refl_monitor
        row["active_reflected_tail_fraction"] = float(
            np.sum(signal[-len(signal) // 10 :] ** 2) / max(np.sum(signal * signal), 1e-300)
        )
        if i == p.total - 50:
            p.before_final_broadband = dict(
                raw_density=np.array(raw_density, copy=True), density=rho.copy(), completed_updates=i
            )
        self.previous_physical_density = rho.copy()
        self.last_physical_density = rho.copy()
        self.rows.append(row)
        telemetry.progress(row, np.asarray(raw_density), rho)
        return row

    def record_optimizer_state(self, before, after, low, upp):
        telemetry.record_optimizer_state(
            dict(
                iteration=self.iteration_offset + len(self.rows),
                asymptote_width_min=float(np.min(np.asarray(upp) - low)),
                actual_step_inf=float(np.max(abs(np.asarray(after) - before))),
            )
        )
