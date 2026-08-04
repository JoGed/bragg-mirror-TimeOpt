#!/usr/bin/env python
"""Run a sequential seed sweep for optimization statistics."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from grating.config import RunConfig, load_config
from grating.workflows import run_optimization


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Base optimization YAML config.")
    parser.add_argument("--output-root", required=True, help="Directory that will contain seed_<n> run folders.")
    parser.add_argument("--start-seed", type=int, default=0, help="First random seed.")
    parser.add_argument("--num-seeds", type=int, default=100, help="Number of sequential seeds to run.")
    parser.add_argument("--penalty-alpha", type=float, default=None, help="Override autocorrelation.penalty_alpha.")
    parser.add_argument(
        "--move-limit",
        type=float,
        default=None,
        help="Override the MMA move limit.",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress per-iteration optimizer rows.")
    return parser.parse_args()


def config_for_seed(base: RunConfig, output_root: Path, seed: int) -> RunConfig:
    """Return a run config with the requested seed and output directory."""
    config = replace(base, run_type="optimization")
    config = replace(config, design=replace(config.design, kind="random", random_seed=int(seed)))
    config = replace(config, outputs=replace(config.outputs, output_dir=str(output_root / f"seed_{seed}")))
    config.validate()
    return config


def main() -> None:
    """Run the configured seed sweep."""
    args = parse_args()
    if args.num_seeds < 1:
        raise SystemExit("--num-seeds must be at least 1.")
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    base = load_config(args.config)
    if args.penalty_alpha is not None:
        base = replace(base, autocorrelation=replace(base.autocorrelation, penalty_alpha=float(args.penalty_alpha)))
        base.validate()
    if args.move_limit is not None:
        base = replace(
            base,
            optimizer=replace(base.optimizer, move_limit=float(args.move_limit)),
        )
        base.validate()
    for seed in range(int(args.start_seed), int(args.start_seed) + int(args.num_seeds)):
        config = config_for_seed(base, output_root, seed)
        print(f"\n=== seed {seed} -> {config.outputs.output_dir} ===")
        run_optimization(config, verbose=not args.quiet)


if __name__ == "__main__":
    main()
