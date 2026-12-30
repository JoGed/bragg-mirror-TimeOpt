#!/usr/bin/env python3
"""Run one Bragg-grating MMA optimization using the settings of the TAP revision."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml

from grating import telemetry
from grating.asw_single_policy import SingleSourcePolicy
from grating.config import load_config
from grating.io import git_metadata
from grating.mma_comparison import DerivativePenalty
from grating.workflows import run_optimization

ROOT = Path(__file__).resolve().parents[1]
PAPER_KAPPA = 0.07376433445515625


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["energy", "constraint", "penalty", "derivative", "asw"], required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/statistics_reflection.yaml")
    parser.add_argument("--output-dir", type=Path, required=True, help="New output directory for this run")
    parser.add_argument("--seed", type=int, help="Random initialization seed; defaults to the YAML file")
    parser.add_argument("--initial-density", type=Path, help="NPZ containing the physical starting geometry")
    parser.add_argument("--alpha", type=float, help="AC penalty weight (default 0.01)")
    parser.add_argument("--bound", type=float, help="Upper bound on T_AC in the constrained optimization")
    parser.add_argument("--lag-threshold", type=float, help="Fraction of the reference envelope peak, e.g. 0.01")
    parser.add_argument("--kappa", type=float, help="Derivative weight (default is the published calibration)")
    parser.add_argument("--no-ac-diagnostics", action="store_true", help="Energy/derivative-only timing")
    parser.add_argument(
        "--deadline-utc", type=datetime.fromisoformat, help="Optional ISO timestamp with time-zone offset"
    )
    args = parser.parse_args(argv)
    if args.no_ac_diagnostics and args.method not in {"energy", "derivative"}:
        parser.error("Only the energy and derivative formulations can omit the AC diagnostic")
    if args.alpha is not None and (args.method != "penalty" or not 0 <= args.alpha <= 1):
        parser.error("--alpha applies to the AC penalty and must be in [0, 1]")
    if args.bound is not None and (args.method != "constraint" or not np.isfinite(args.bound) or args.bound <= 0):
        parser.error("--bound requires the constraint method and a finite positive value")
    if args.lag_threshold is not None and (args.no_ac_diagnostics or not 0 < args.lag_threshold < 1):
        parser.error("--lag-threshold needs AC enabled and a fraction strictly between 0 and 1")
    if args.kappa is not None and (args.method != "derivative" or not np.isfinite(args.kappa) or args.kappa < 0):
        parser.error("--kappa applies to the derivative penalty and must be finite and nonnegative")
    if args.deadline_utc and (args.deadline_utc.tzinfo is None or args.deadline_utc <= datetime.now(UTC)):
        parser.error("The deadline must be in the future and include its UTC offset")
    cfg = load_config(args.config)
    if args.lag_threshold is not None and cfg.autocorrelation.tau_min_s() is not None:
        parser.error("--lag-threshold conflicts with an explicit reference delay in the configuration")
    out = args.output_dir.resolve()
    design = cfg.design
    if args.seed is not None:
        design = replace(design, random_seed=args.seed)
    if args.initial_density:
        if not args.initial_density.is_file():
            parser.error("The requested initial density is missing")
        design = replace(design, kind="imported", imported_npz=str(args.initial_density.resolve()))
    if design.kind == "imported" and not Path(design.imported_npz or "").is_file():
        parser.error("Supply --initial-density for this imported-design configuration")
    adaptive = args.method == "asw"
    derivative = args.method == "derivative"
    cfg = replace(
        cfg,
        design=design,
        objective=replace(cfg.objective, mode="eta_r_t_ac_penalty" if args.method == "penalty" else "eta_r"),
        autocorrelation=replace(
            cfg.autocorrelation,
            enabled=not args.no_ac_diagnostics,
            diagnostics=not args.no_ac_diagnostics,
            constraint=args.method == "constraint",
            bound=cfg.autocorrelation.bound if args.bound is None else args.bound,
            lag_threshold=cfg.autocorrelation.lag_threshold if args.lag_threshold is None else args.lag_threshold,
            penalty_alpha=args.alpha if args.alpha is not None else 0.01,
        ),
        optimizer=replace(cfg.optimizer, fd_check_final=False) if adaptive or derivative else cfg.optimizer,
        outputs=replace(
            cfg.outputs,
            output_dir=str(out / "result"),
            plot_optimization_history=False,
        ),
    )
    cfg.validate()
    total = cfg.optimizer.maxeval + cfg.optimizer.polish_maxeval
    if adaptive and total <= 100:
        parser.error("ASW requires more than the 50 initial and final broadband evaluations")
    out.mkdir(parents=True, exist_ok=False)
    policy = None
    version = git_metadata()
    method = {
        "method": args.method,
        "optimizer": "MMA",
        "evaluations": total,
        "code_commit": version["commit"],
        "working_tree_modified": version["working_tree_modified"],
    }
    if derivative:
        policy = DerivativePenalty(PAPER_KAPPA if args.kappa is None else args.kappa)
        method.update(coefficient=policy.strength, comparison_band_policy="incident_fwhm")
    if adaptive:
        policy = SingleSourcePolicy(out, total=total)
        method.update(
            source="single weighted-power pulse",
            initial_B=50,
            final_B=50,
            refresh_evaluations=policy.block,
            gaussian_power_fwhm_fraction=policy.gaussian_width,
        )
    telemetry.configure(out, args.deadline_utc.timestamp() if args.deadline_utc else None)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=True))
    write_json(out / "method.json", method)
    status = {"status": "running"}
    write_json(out / "status.json", status)
    try:
        label = "eta_r - kappa D_R" if derivative else "active-pulse eta_r (ASW)" if adaptive else None
        summary = run_optimization(
            cfg,
            evaluator_factory=policy,
            endpoint_metrics=policy.endpoint_metrics if derivative else None,
            objective_label=label,
        )
        if policy:
            method["comparison_band_hz"] = list(policy.band)
            summary["method_adapter"] = method
            write_json(out / "result/summary.json", summary)
        status["status"] = "complete"
    except BaseException as exc:
        status.update(
            status="interrupted" if isinstance(exc, (TimeoutError, KeyboardInterrupt)) else "failed",
            error=f"{type(exc).__name__}: {exc}",
        )
        raise
    finally:
        if policy:
            write_json(out / "gradient-checks.json", policy.gradient_checks)
        if adaptive and policy.before_final_broadband is not None:
            np.savez_compressed(out / "before-final-broadband.npz", **policy.before_final_broadband)
        write_json(out / "method.json", method)
        status["cost"] = telemetry.snapshot()
        write_json(out / "status.json", status)


if __name__ == "__main__":
    main()
