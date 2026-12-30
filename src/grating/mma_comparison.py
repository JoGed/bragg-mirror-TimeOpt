"""Opt-in objectives for the unchanged mmapy stage/update equations.

The factory supplies only value, trace adjoint and diagnostic recording. MMA
asymptotes persist across source changes and reset at the original filter switch.
The source is immutable during each value/gradient/FD evaluation. No monkeypatch.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np

from grating import telemetry
from grating.comparison import evaluate, incident_half_power_band, minimum_frequency
from grating.constants import C0
from grating.filtering import max_density_change
from grating.objectives import ObjectiveTerms
from grating.optimize import _MMAStageEvaluator, _record_row
from grating.spectral import reflectance_derivative_terms


def directional_check(config, raw, matrix, reference, arm, strength, band, gradient, *, quantity="objective"):
    """Frozen-source central-difference sweep in an admissible interior direction."""
    direction = np.random.default_rng(314159).normal(size=len(raw)) * raw * (1 - raw)
    norm = np.linalg.norm(direction)
    if norm < 1e-14:
        return {"status": "no_interior_direction", "passed": None, "rows": []}
    direction /= norm
    moving = np.abs(direction) > 1e-15
    admissible = np.min(np.minimum(raw[moving], 1 - raw[moving]) / np.abs(direction[moving]))
    slope = float(gradient @ direction)
    rows = []
    for step in [1e-3, 1e-4, 1e-5]:
        h = min(step, 0.25 * admissible)
        terms = [
            evaluate(
                config, raw + sign * h * direction, matrix, reference, arm, strength, 1.0, band, compute_gradient=False
            )[1]
            for sign in [1, -1]
        ]
        values = [t.derivative if quantity == "D_R" else t.objective for t in terms]
        fd = (values[0] - values[1]) / (2 * h)
        error = abs(fd - slope)
        rows.append(
            {
                "step": float(h),
                "adjoint": slope,
                "fd": fd,
                "absolute_error": error,
                "passed": bool(error <= 1e-7 + 2e-4 * max(abs(slope), abs(fd))),
            }
        )
    return {"status": "checked", "quantity": quantity, "passed": sum(r["passed"] for r in rows) >= 2, "rows": rows}


def derivative_component_check(config, raw, matrix, reference, strength, band, total_gradient):
    """Check D_R itself, so a large energy slope cannot mask a penalty error."""
    _, _, energy_gradient, _ = evaluate(config, raw, matrix, reference, "energy", 0, 1, band, compute_gradient=True)
    dr_gradient = (energy_gradient - total_gradient) / strength
    result = directional_check(
        config, raw, matrix, reference, "derivative", strength, band, dr_gradient, quantity="D_R"
    )
    result["weighted_penalty_gradient_norm_fraction"] = float(
        np.linalg.norm(strength * dr_gradient) / max(np.linalg.norm(total_gradient), 1e-30)
    )
    return result


class DerivativePenalty:
    """Derivative penalty on the measured half-power band, shared across MMA stages."""

    def __init__(self, strength):
        if not np.isfinite(strength) or strength < 0:
            raise ValueError("The derivative coefficient must be finite and nonnegative")
        self.strength = strength
        self.band = None
        self.gradient_checks = []
        self.verification_sweeps = 0

    def endpoint_metrics(self, forward, reference, metrics):
        """Evaluate the derivative objective on the same terminal fields used for reporting."""
        dr = reflectance_derivative_terms(
            forward.e_refl_monitor, reference.inc_monitor, reference.dt, *self.band, compute_gradient=False
        ).value
        return {"D_R": dr, "objective": metrics["eta_r"] - self.strength * dr}

    def __call__(self, *args, **kwargs):
        return MethodEvaluator(*args, policy=self, **kwargs)


class MethodEvaluator(_MMAStageEvaluator):
    def __init__(self, *args, policy, **kwargs):
        super().__init__(*args, **kwargs)
        self.policy = policy
        band = incident_half_power_band(self.reference)
        if policy.band is not None and policy.band != band:
            raise ValueError("Broadband comparison band changed across MMA stages")
        self.band = policy.band = band

    def evaluate(self, raw_density, *, compute_gradient):
        raw = np.clip(np.asarray(raw_density, dtype=float).ravel(), 0, 1)
        index = self.iteration_offset + len(self.rows)
        active = self.config
        source_key = hashlib.sha256(json.dumps(asdict(active.source), sort_keys=True).encode()).hexdigest()
        key = (index, source_key)
        if (
            getattr(self, "_method_key", None) == key
            and self._cache is not None
            and np.array_equal(raw, self._cache_raw)
            and (self._cache_has_gradient or not compute_gradient)
        ):
            return self._cache
        reference = self.reference
        forward, terms, gradient, physical = evaluate(
            active,
            raw,
            self.filter_matrix,
            reference,
            "derivative",
            self.policy.strength,
            1.0,
            self.band,
            compute_gradient=compute_gradient,
        )
        ac = (
            None
            if terms.t_ac is None
            else SimpleNamespace(
                metric=terms.t_ac,
                bound=self.config.autocorrelation.bound,
                constraint_value=terms.t_ac - self.config.autocorrelation.bound,
            )
        )
        data = dict(
            raw_density=raw,
            physical_density=physical,
            forward=forward,
            terms=ObjectiveTerms(terms.objective, terms.eta_r, terms.eta_t, terms.eta_r + terms.eta_t, 1.0),
            objective_grad_raw=np.zeros_like(raw) if gradient is None else gradient,
            constraint_grad_raw=None,
            ac_terms=ac,
            penalty=None,
            comparison_terms=terms,
            active_config=active,
            active_reference=reference,
            source_sha256=source_key,
        )
        self._cache_raw, self._cache_has_gradient, self._cache = raw.copy(), compute_gradient, data
        self._method_key = key
        return data

    def record(self, raw_density, data=None):
        data = self.evaluate(raw_density, compute_gradient=True) if data is None else data
        raw, physical = data["raw_density"], data["physical_density"]
        active = data["active_config"]
        gradient = data["objective_grad_raw"]
        if not self.rows and self.config.optimizer.do_fd_check:
            before = telemetry.snapshot()["sweep_equivalents"]
            with telemetry.measure("gradient_check"):
                check = directional_check(
                    active,
                    raw,
                    self.filter_matrix,
                    data["active_reference"],
                    "derivative",
                    self.policy.strength,
                    self.band,
                    gradient,
                )
                if self.policy.strength > 0:
                    component = derivative_component_check(
                        active,
                        raw,
                        self.filter_matrix,
                        data["active_reference"],
                        self.policy.strength,
                        self.band,
                        gradient,
                    )
                    check["D_R_component"] = component
                    if component["passed"] is False:
                        check["passed"] = False
            used = telemetry.snapshot()["sweep_equivalents"] - before
            self.policy.verification_sweeps += used
            check["verification_sweeps"] = used
            self.policy.gradient_checks.append(dict(stage=self.stage.label, source=asdict(active.source), **check))
            if check["passed"] is False:
                raise ValueError("MMA comparator frozen-source gradient failed its declared FD sweep")
        iteration = self.iteration_offset + len(self.rows) + 1
        row = _record_row(iteration, data["terms"], physical, gradient, data["ac_terms"], None, None, None)
        broad_terms = data["comparison_terms"]
        minimum_hz = minimum_frequency(data["forward"], self.reference, self.band)
        row.update(
            stage=self.stage.label,
            stage_label=self.stage.label,
            stage_index=self.stage.stage_index,
            filter_radius_cells=self.stage.filter_radius_cells,
            move_limit=self.config.optimizer.move_limit,
            density_change=max_density_change(self.previous_physical_density, physical),
            projected_gradient_inf=float(np.max(np.abs(np.clip(raw + gradient, 0, 1) - raw))),
            pulse=active.source.waveform,
            pulse_center_hz=C0 / active.source.center_wavelength,
            pulse_fwhm_fraction=active.source.fwhm_fraction,
            comparison_band_policy="incident_fwhm",
            comparison_band_hz=self.band,
            source_sha256=data["source_sha256"],
            broadband_eta_r=broad_terms.eta_r,
            broadband_T_AC=broad_terms.t_ac,
            broadband_D_R=broad_terms.derivative,
            broadband_minimum=broad_terms.min_reflectance,
            broadband_minimum_frequency_hz=minimum_hz,
            D_R=data["comparison_terms"].derivative,
            verification_sweeps=self.policy.verification_sweeps,
        )
        self.previous_physical_density = physical.copy()
        self.last_physical_density = physical.copy()
        self.rows.append(row)
        telemetry.progress(row, raw, physical)
        return row

    def record_optimizer_state(self, before, after, low, upp):
        widths = np.asarray(upp) - np.asarray(low)
        telemetry.record_optimizer_state(
            {
                "iteration": self.iteration_offset + len(self.rows),
                "asymptote_width_min": float(np.min(widths)),
                "asymptote_width_median": float(np.median(widths)),
                "actual_step_inf": float(np.max(np.abs(np.asarray(after) - np.asarray(before)))),
            }
        )
