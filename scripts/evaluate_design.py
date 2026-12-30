#!/usr/bin/env python
"""Rerun a saved design or evaluate its geometric G-fit reconstruction."""

from __future__ import annotations

import argparse
from pathlib import Path

from grating.artifacts import VARIANT_THRESHOLDED, VARIANTS
from grating.rerun import evaluate_reconstructed_design, run_rescaled_design_reference


def _common_arguments(parser: argparse.ArgumentParser, *, default_dx_nm: float | None) -> None:
    parser.add_argument("run_dir", type=Path, help="Optimization run containing run.yaml and density artifacts.")
    parser.add_argument("--variant", choices=VARIANTS, default=VARIANT_THRESHOLDED)
    parser.add_argument("--target-dx-nm", type=float, default=default_dx_nm)
    parser.add_argument("--output-dir", type=Path, default=None, help="Parent rerun output directory.")
    parser.add_argument("--t-steps", type=int, default=None)
    parser.add_argument("--resample", choices=("nearest", "linear"), default="nearest")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the explicit rerun or reconstruction workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    rerun = commands.add_parser("rerun", help="Rerun one saved density, optionally at another resolution.")
    _common_arguments(rerun, default_dx_nm=None)
    reconstruct = commands.add_parser(
        "reconstruct",
        help="Rerun the parent, fit/reconstruct G(x), rerun the reconstruction, and compare.",
    )
    _common_arguments(reconstruct, default_dx_nm=5.0)
    reconstruct.add_argument("--reconstructed-output-dir", type=Path, default=None)
    reconstruct.add_argument("--phase-samples", type=int, default=2048)
    reconstruct.add_argument(
        "--fit-grid",
        choices=("source", "target"),
        default="target",
        help="Fit on the binary optimization grid before refinement (source, Fig. 6) or on the rerun grid (target).",
    )
    reconstruct.add_argument("--reuse-parent-rerun", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Execute the selected saved-design evaluation workflow."""
    args = parse_args(argv)
    target_dx = None if args.target_dx_nm is None else float(args.target_dx_nm) * 1e-9
    if args.command == "rerun":
        summary = run_rescaled_design_reference(
            args.run_dir,
            output_dir=args.output_dir,
            variant=args.variant,
            target_dx=target_dx,
            t_steps=args.t_steps,
            resample_method=args.resample,
        )
        metadata = summary["rerun_rescale"]
        print(
            f"Saved rerun to {summary['output_dir']} "
            f"(dx {metadata['source_dx_m'] * 1e9:g} nm -> {metadata['target_dx_m'] * 1e9:g} nm)"
        )
        return

    result = evaluate_reconstructed_design(
        args.run_dir,
        variant=args.variant,
        target_dx=float(target_dx),
        parent_output_dir=args.output_dir,
        reconstructed_output_dir=args.reconstructed_output_dir,
        t_steps=args.t_steps,
        resample_method=args.resample,
        phase_samples=args.phase_samples,
        fit_grid=args.fit_grid,
        reuse_parent_rerun=args.reuse_parent_rerun,
    )
    print(f"Saved parent rerun to {result['parent_rerun_dir']}")
    print(f"Saved reconstructed design to {result['reconstructed_density_npz']}")
    print(f"Saved reconstructed rerun to {result['reconstructed_run_dir']}")
    print(f"Saved comparison to {result['comparison']}")


if __name__ == "__main__":
    main()
