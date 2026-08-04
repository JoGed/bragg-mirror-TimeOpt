#!/usr/bin/env python
"""Run a density optimization."""

from __future__ import annotations

import argparse
from dataclasses import replace

from grating.config import load_config
from grating.workflows import run_optimization


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="YAML run configuration.")
    parser.add_argument("--output-dir", default=None, help="Optional output directory override.")
    parser.add_argument("--random-seed", type=int, default=None, help="Override design.random_seed.")
    parser.add_argument(
        "--initial-density",
        choices=("config", "random", "uniform"),
        default="config",
        help="Override the initial density kind. Use 'uniform' with --initial-value for a homogeneous start.",
    )
    parser.add_argument("--initial-value", type=float, default=None, help="Uniform initial density value in [0, 1].")
    parser.add_argument("--penalty-alpha", type=float, default=None, help="Override autocorrelation.penalty_alpha.")
    parser.add_argument(
        "--move-limit",
        type=float,
        default=None,
        help="Override the MMA move limit.",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress per-iteration console metrics.")
    return parser.parse_args()


def main() -> None:
    """Run the configured optimization."""
    args = parse_args()
    config = load_config(args.config).with_updates(run_type="optimization", output_dir=args.output_dir)
    if args.initial_density != "config":
        config = replace(config, design=replace(config.design, kind=args.initial_density))
    if args.random_seed is not None:
        config = replace(config, design=replace(config.design, random_seed=int(args.random_seed)))
    if args.initial_value is not None:
        config = replace(config, design=replace(config.design, value=float(args.initial_value)))
    if args.penalty_alpha is not None:
        config = replace(
            config, autocorrelation=replace(config.autocorrelation, penalty_alpha=float(args.penalty_alpha))
        )
    if args.move_limit is not None:
        config = replace(
            config,
            optimizer=replace(config.optimizer, move_limit=float(args.move_limit)),
        )
    config.validate()
    summary = run_optimization(config, verbose=not args.quiet)
    print(f"Saved optimization run to {summary['output_dir']}")


if __name__ == "__main__":
    main()
