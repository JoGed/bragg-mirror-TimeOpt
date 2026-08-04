#!/usr/bin/env python
"""Run a periodic or chirped reference simulation."""

from __future__ import annotations

import argparse

from grating.config import load_config
from grating.workflows import run_reference


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="YAML reference configuration.")
    parser.add_argument("--output-dir", default=None, help="Optional output directory override.")
    return parser.parse_args()


def main() -> None:
    """Run the configured reference case."""
    args = parse_args()
    config = load_config(args.config).with_updates(run_type="reference", output_dir=args.output_dir)
    summary = run_reference(config)
    print(f"Saved reference run to {summary['output_dir']}")


if __name__ == "__main__":
    main()
