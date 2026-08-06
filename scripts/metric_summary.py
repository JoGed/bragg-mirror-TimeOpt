#!/usr/bin/env python
"""Summarize canonical runs and generate the paper's scalar supplement."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from rich.console import Console
from rich.table import Table

from grating.results import discover_seed_dirs, read_run_summary, run_root

CONSOLE = Console(width=140)
METRICS = ("eta_r", "T_AC", "M_nd_percent")
VARIANTS = ("pre_threshold", "thresholded")
SUPPLEMENT_ALPHAS = (0.0, 0.001, 0.01, 0.05, 0.1, 0.15, 0.2, 0.5, 0.8, 1.0)
SUPPLEMENT_RUN_DIRS = {
    "reflection_dir": "statistics_reflection",
    "constrained_dir": "statistics_autocorrelation_constrained",
    "penalty_dir": "penalty_sweep_seed84",
    "g_optimization_dir": "g_fit_seed14",
    "g_parent_dir": "g_fit_seed14_rerun",
    "g_reconstruction_dir": "g_fit_seed14_reconstructed",
}
RUN_COLUMNS = (
    "result_group",
    "case",
    "run_id",
    "seed",
    "alpha",
    "variant",
    "objective",
    "eta_r",
    "eta_t",
    "T_AC",
    "M_nd_percent",
    "source_summary",
    "summary_sha256",
)
SUPPLEMENT_COLUMNS = (
    "result_group",
    "case",
    "variant",
    "statistic",
    "metric",
    "value",
    "unit",
    "selection",
    "paper_display",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _finite(value: Any) -> float | None:
    if not isinstance(value, int | float):
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def load_metrics(run_dir: str | Path) -> dict[str, Any]:
    """Load both canonical evaluated variants and their source provenance."""
    summary_path, summary = read_run_summary(run_dir)
    evaluations = summary["evaluations"]
    result: dict[str, Any] = {
        "run_dir": str(run_root(run_dir)),
        "summary_path": str(summary_path),
        "summary_sha256": _sha256(summary_path),
    }
    for variant in VARIANTS:
        metrics = evaluations.get(variant, {}).get("metrics", {})
        result[variant] = {name: _finite(metrics.get(name)) for name in ("objective", "eta_r", "eta_t", *METRICS[1:])}
    return result


def _metric_values(records: list[dict[str, Any]], variant: str, metric: str) -> np.ndarray:
    values = [record[variant].get(metric) for record in records]
    return np.asarray([value for value in values if value is not None], dtype=np.float64)


def paired_change_summary(records: list[dict[str, Any]]) -> dict[str, dict[str, float | int | None]]:
    """Return paired absolute thresholding changes for eta_r and T_AC."""
    result: dict[str, dict[str, float | int | None]] = {}
    for metric in ("eta_r", "T_AC"):
        differences = np.asarray(
            [
                record["thresholded"][metric] - record["pre_threshold"][metric]
                for record in records
                if record["thresholded"].get(metric) is not None and record["pre_threshold"].get(metric) is not None
            ],
            dtype=np.float64,
        )
        absolute = np.abs(differences[np.isfinite(differences)])
        result[metric] = {
            "n": int(absolute.size),
            "median_abs": None if absolute.size == 0 else float(np.median(absolute)),
            "mean_abs": None if absolute.size == 0 else float(np.mean(absolute)),
            "max_abs": None if absolute.size == 0 else float(np.max(absolute)),
        }
    return result


def summarize_statistics_dir(statistics_dir: str | Path) -> dict[str, Any]:
    """Summarize one complete ``seed_<n>`` ensemble."""
    records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for seed, path in discover_seed_dirs(statistics_dir):
        try:
            record = load_metrics(path)
            record["seed"] = seed
            records.append(record)
        except (FileNotFoundError, TypeError, ValueError, KeyError) as exc:
            failures.append({"seed": seed, "path": str(path), "error": str(exc)})
    if not records:
        raise RuntimeError(f"No valid seed runs found in {statistics_dir}.")
    thresholded_eta = np.asarray([record["thresholded"]["eta_r"] for record in records], dtype=np.float64)
    best_index = int(np.nanargmax(thresholded_eta))
    worst_index = int(np.nanargmin(thresholded_eta))
    return {
        "statistics_dir": str(statistics_dir),
        "records": records,
        "best": records[best_index],
        "worst": records[worst_index],
        "paired_change": paired_change_summary(records),
        "failures": failures,
    }


def _read_alpha(run_dir: Path) -> float:
    path = run_dir / "run.yaml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return float(payload["config"]["autocorrelation"]["penalty_alpha"])


def discover_penalty_runs(penalty_dir: str | Path) -> list[tuple[float, Path]]:
    """Return penalty runs sorted by their resolved alpha value."""
    result: list[tuple[float, Path]] = []
    for path in Path(penalty_dir).iterdir():
        if path.is_dir() and (path / "summary.json").exists() and (path / "run.yaml").exists():
            result.append((_read_alpha(path), path))
    if not result:
        raise RuntimeError(f"No canonical penalty runs found in {penalty_dir}.")
    return sorted(result, key=lambda item: item[0])


def _run_rows_for_record(
    record: dict[str, Any],
    *,
    result_group: str,
    case: str,
    run_id: str,
    seed: int | None = None,
    alpha: float | None = None,
    variants: tuple[str, ...] = VARIANTS,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for variant in variants:
        metrics = record[variant]
        if all(metrics.get(metric) is None for metric in ("eta_r", "T_AC", "M_nd_percent")):
            continue
        rows.append(
            {
                "result_group": result_group,
                "case": case,
                "run_id": run_id,
                "seed": "" if seed is None else seed,
                "alpha": "" if alpha is None else f"{alpha:.12g}",
                "variant": variant,
                "objective": metrics.get("objective"),
                "eta_r": metrics.get("eta_r"),
                "eta_t": metrics.get("eta_t"),
                "T_AC": metrics.get("T_AC"),
                "M_nd_percent": metrics.get("M_nd_percent"),
                "source_summary": Path(record["summary_path"]).as_posix(),
                "summary_sha256": record["summary_sha256"],
            }
        )
    return rows


def _display_value(result_group: str, value: float) -> str:
    return f"{value:.2e}" if result_group == "threshold_change" else f"{value:.4f}"


def _supplement_row(
    result_group: str,
    case: str,
    variant: str,
    statistic: str,
    metric: str,
    value: float,
    *,
    selection: str,
) -> dict[str, Any]:
    unit = "%" if metric == "M_nd_percent" else "1"
    return {
        "result_group": result_group,
        "case": case,
        "variant": variant,
        "statistic": statistic,
        "metric": metric,
        "value": float(value),
        "unit": unit,
        "selection": selection,
        "paper_display": _display_value(result_group, float(value)),
    }


def _ensemble_supplement_rows(case: str, summary: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    records = summary["records"]
    for variant in VARIANTS:
        for metric in METRICS:
            values = _metric_values(records, variant, metric)
            for statistic, value in (("mean", np.mean(values)), ("median", np.median(values))):
                rows.append(
                    _supplement_row(
                        "ensemble",
                        case,
                        variant,
                        statistic,
                        metric,
                        float(value),
                        selection="statistic evaluated independently across all seeds",
                    )
                )
            for statistic in ("best", "worst"):
                selected = summary[statistic]
                rows.append(
                    _supplement_row(
                        "ensemble",
                        case,
                        variant,
                        statistic,
                        metric,
                        float(selected[variant][metric]),
                        selection=f"seed {selected['seed']} selected by thresholded eta_r",
                    )
                )
    for metric, statistics in summary["paired_change"].items():
        for statistic in ("median_abs", "max_abs"):
            rows.append(
                _supplement_row(
                    "threshold_change",
                    case,
                    "thresholded_minus_pre_threshold",
                    statistic,
                    metric,
                    float(statistics[statistic]),
                    selection="paired absolute within-seed change after thresholding at 0.5",
                )
            )
    return rows


def collect_supplement_metrics(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract all scalar rows used by the paper and its supplement."""
    ensemble_inputs = (
        ("reflection", Path(args.reflection_dir)),
        ("autocorrelation_constrained", Path(args.constrained_dir)),
    )
    run_rows: list[dict[str, Any]] = []
    supplement_rows: list[dict[str, Any]] = []
    ensemble_summaries: dict[str, dict[str, Any]] = {}
    for case, path in ensemble_inputs:
        summary = summarize_statistics_dir(path)
        if len(summary["records"]) != 100:
            raise RuntimeError(
                f"{path} contains {len(summary['records'])} valid seeds; the paper requires exactly 100."
            )
        ensemble_summaries[case] = summary
        supplement_rows.extend(_ensemble_supplement_rows(case, summary))
        for record in summary["records"]:
            run_rows.extend(
                _run_rows_for_record(
                    record,
                    result_group="ensemble",
                    case=case,
                    run_id=f"seed_{record['seed']}",
                    seed=int(record["seed"]),
                )
            )

    for case, summary in ensemble_summaries.items():
        seed84 = next(record for record in summary["records"] if record["seed"] == 84)
        for metric in METRICS:
            supplement_rows.append(
                _supplement_row(
                    "seed84",
                    case,
                    "pre_threshold",
                    "value",
                    metric,
                    float(seed84["pre_threshold"][metric]),
                    selection="seed 84 pre-threshold evaluation",
                )
            )

    for alpha, path in discover_penalty_runs(args.penalty_dir):
        record = load_metrics(path)
        if not any(np.isclose(alpha, expected, rtol=0.0, atol=1e-12) for expected in SUPPLEMENT_ALPHAS):
            continue
        run_rows.extend(
            _run_rows_for_record(
                record,
                result_group="penalty_sweep",
                case="penalty",
                run_id=path.name,
                seed=84,
                alpha=alpha,
                variants=("pre_threshold",),
            )
        )
        for metric in METRICS:
            supplement_rows.append(
                _supplement_row(
                    "penalty_sweep",
                    f"alpha={alpha:g}",
                    "pre_threshold",
                    "value",
                    metric,
                    float(record["pre_threshold"][metric]),
                    selection="seed 84 pre-threshold evaluation",
                )
            )

    optimization_path = Path(args.g_optimization_dir)
    optimization_record = load_metrics(optimization_path)
    run_rows.extend(
        _run_rows_for_record(
            optimization_record,
            result_group="g_fit",
            case="optimized_parent_optimization",
            run_id=optimization_path.name,
            seed=14,
            alpha=0.01,
        )
    )

    for case, path in (
        ("optimized_parent", Path(args.g_parent_dir)),
        ("G_reconstruction", Path(args.g_reconstruction_dir)),
    ):
        record = load_metrics(path)
        run_rows.extend(
            _run_rows_for_record(record, result_group="g_fit", case=case, run_id=path.name, seed=14, alpha=0.01)
        )
        for metric in ("eta_r", "T_AC"):
            supplement_rows.append(
                _supplement_row(
                    "g_fit",
                    case,
                    "thresholded",
                    "value",
                    metric,
                    float(record["thresholded"][metric]),
                    selection="thresholded FDTD evaluation",
                )
            )
    return run_rows, supplement_rows


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows({column: row.get(column, "") for column in columns} for row in rows)


def _markdown_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


def render_supplement_markdown(supplement_rows: list[dict[str, Any]]) -> str:
    """Render the human-readable supplement from the same rows written to CSV."""
    lookup = {
        (row["result_group"], row["case"], row["variant"], row["statistic"], row["metric"]): row["paper_display"]
        for row in supplement_rows
    }

    def value(group: str, case: str, variant: str, statistic: str, metric: str) -> str:
        return lookup[(group, case, variant, statistic, metric)]

    lines = [
        "# Scalar results supplement",
        "",
        "These tables are generated from normalized `summary.json` artifacts by",
        "`scripts/metric_summary.py supplement`. `paper_metrics.csv` is the normalized",
        "machine-readable form, `paper_metrics.pdf` provides a nicely readable PDF,",
        "and `run_metrics.csv` contains every contributing run.",
        "This checked snapshot was regenerated from the canonical DTU publication reruns;",
        "their source paths and summary hashes are recorded in `run_metrics.csv`.",
        "",
        "## Ensemble statistics",
        "",
    ]
    ensemble_rows: list[list[str]] = []
    labels = {"reflection": "max eta_r", "autocorrelation_constrained": "max eta_r + T_AC constraint"}
    for case in labels:
        for metric in METRICS:
            ensemble_rows.append(
                [
                    labels[case],
                    metric,
                    *[
                        value("ensemble", case, variant, statistic, metric)
                        for statistic in ("mean", "median", "best", "worst")
                        for variant in VARIANTS
                    ],
                ]
            )
    lines.extend(
        _markdown_table(
            [
                "Ensemble",
                "Metric",
                "Mean pre",
                "Mean thresholded",
                "Median pre",
                "Median thresholded",
                "Best pre",
                "Best thresholded",
                "Worst pre",
                "Worst thresholded",
            ],
            ensemble_rows,
        )
    )
    lines.extend(["", "## Paired thresholding changes", ""])
    paired_rows = [
        [
            labels[case],
            metric,
            value("threshold_change", case, "thresholded_minus_pre_threshold", "median_abs", metric),
            value("threshold_change", case, "thresholded_minus_pre_threshold", "max_abs", metric),
        ]
        for case in labels
        for metric in ("eta_r", "T_AC")
    ]
    lines.extend(
        _markdown_table(["Ensemble", "Metric", "Median absolute change", "Maximum absolute change"], paired_rows)
    )
    lines.extend(["", "## Seed 84 comparison", ""])
    seed_rows = [
        [labels[case], *(value("seed84", case, "pre_threshold", "value", metric) for metric in METRICS)]
        for case in labels
    ]
    lines.extend(_markdown_table(["Optimization", "eta_r", "T_AC", "M_nd (%)"], seed_rows))
    lines.extend(["", "## Penalty sweep, seed 84", ""])
    penalty_cases = [
        row["case"] for row in supplement_rows if row["result_group"] == "penalty_sweep" and row["metric"] == "eta_r"
    ]
    penalty_rows = [
        [
            case.removeprefix("alpha="),
            *(value("penalty_sweep", case, "pre_threshold", "value", metric) for metric in METRICS),
        ]
        for case in penalty_cases
    ]
    lines.extend(_markdown_table(["alpha", "eta_r", "T_AC", "M_nd (%)"], penalty_rows))
    lines.extend(["", "## G-fit reconstruction", ""])
    g_rows = [
        [
            case,
            value("g_fit", case, "thresholded", "value", "eta_r"),
            value("g_fit", case, "thresholded", "value", "T_AC"),
        ]
        for case in ("optimized_parent", "G_reconstruction")
    ]
    lines.extend(_markdown_table(["Design", "eta_r", "T_AC"], g_rows))
    lines.extend(
        [
            "",
            "## Selection rules",
            "",
            "- Ensemble means and medians are evaluated independently for each metric and variant.",
            "- Best and worst runs are selected by thresholded `eta_r`; both variants come from that same run.",
            "- Thresholding changes are paired within each seed and use absolute differences.",
            "- Seed 84 and penalty-sweep tables use a fresh forward evaluation of the saved pre-threshold density.",
            "- The penalty sweep has no thresholded comparison; all runs reached the 2000-iteration limit, and the",
            "  alpha >= 0.2 tail retains a persistent MMA oscillation rather than satisfying a convergence criterion.",
            "  Exact terminal values in this oscillating tail can depend on floating-point summation order across",
            "  platforms, so independent reruns should reproduce the trade-off rather than each endpoint exactly.",
            "- `M_nd_percent` is a pointwise functional of density and reflects small density differences more",
            "  directly than the integrated `eta_r` and `T_AC` responses; it should be interpreted at low precision.",
            "- The G-fit table uses thresholded parent and reconstructed FDTD evaluations.",
            "",
        ]
    )
    return "\n".join(lines)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def check_supplement_rows(actual: list[dict[str, Any]], expected_path: Path) -> list[str]:
    """Return differences at the precision displayed by the scalar supplement."""
    expected = _read_csv(expected_path)
    key_fields = ("result_group", "case", "variant", "statistic", "metric")
    expected_by_key = {tuple(row[field] for field in key_fields): row for row in expected}
    actual_by_key = {tuple(str(row[field]) for field in key_fields): row for row in actual}
    differences: list[str] = []
    for key in sorted(expected_by_key.keys() | actual_by_key.keys()):
        if key not in expected_by_key:
            differences.append(f"unexpected row: {key}")
            continue
        if key not in actual_by_key:
            differences.append(f"missing row: {key}")
            continue
        expected_row = expected_by_key[key]
        actual_row = actual_by_key[key]
        if actual_row["paper_display"] != expected_row["paper_display"]:
            delta = float(actual_row["value"]) - float(expected_row["value"])
            differences.append(
                f"{key}: expected {expected_row['paper_display']}, got {actual_row['paper_display']} "
                f"(full-precision delta {delta:+.6e})"
            )
    return differences


def check_reproduction_rows(actual: list[dict[str, Any]], expected_path: Path) -> tuple[list[str], list[str]]:
    """Separate stable-result failures from documented penalty advisories.

    Penalty runs with alpha >= 0.2 terminate inside a persistent MMA cycle, so
    their exact endpoint is sensitive to floating-point summation order.  The
    density-derived ``M_nd_percent`` is also intentionally treated at low
    precision throughout the penalty sweep.  Differences in those rows remain
    visible but do not make an otherwise valid cross-platform rerun fail.
    """
    expected = _read_csv(expected_path)
    key_fields = ("result_group", "case", "variant", "statistic", "metric")
    expected_by_key = {tuple(row[field] for field in key_fields): row for row in expected}
    actual_by_key = {tuple(str(row[field]) for field in key_fields): row for row in actual}
    failures: list[str] = []
    advisories: list[str] = []
    for key in sorted(expected_by_key.keys() | actual_by_key.keys()):
        if key not in expected_by_key:
            failures.append(f"unexpected row: {key}")
            continue
        if key not in actual_by_key:
            failures.append(f"missing row: {key}")
            continue
        expected_row = expected_by_key[key]
        actual_row = actual_by_key[key]
        if actual_row["paper_display"] == expected_row["paper_display"]:
            continue
        delta = float(actual_row["value"]) - float(expected_row["value"])
        difference = (
            f"{key}: expected {expected_row['paper_display']}, got {actual_row['paper_display']} "
            f"(full-precision delta {delta:+.6e})"
        )
        alpha = (
            float(actual_row["case"].removeprefix("alpha=")) if actual_row["result_group"] == "penalty_sweep" else None
        )
        if alpha is not None and (alpha >= 0.2 or actual_row["metric"] == "M_nd_percent"):
            advisories.append(difference)
        else:
            failures.append(difference)
    return failures, advisories


def _print_run_summary(path: Path) -> None:
    if discover_seed_dirs(path):
        summary = summarize_statistics_dir(path)
        table = Table(title=f"{path} (n={len(summary['records'])})")
        table.add_column("variant")
        table.add_column("metric")
        table.add_column("mean", justify="right")
        table.add_column("median", justify="right")
        for variant in VARIANTS:
            for metric in METRICS:
                values = _metric_values(summary["records"], variant, metric)
                table.add_row(variant, metric, f"{np.mean(values):.6f}", f"{np.median(values):.6f}")
        CONSOLE.print(table)
        return
    record = load_metrics(path)
    table = Table(title=str(path))
    table.add_column("metric")
    table.add_column("pre-threshold", justify="right")
    table.add_column("thresholded", justify="right")
    for metric in METRICS:
        table.add_row(
            metric,
            "n/a" if record["pre_threshold"][metric] is None else f"{record['pre_threshold'][metric]:.6f}",
            "n/a" if record["thresholded"][metric] is None else f"{record['thresholded'][metric]:.6f}",
        )
    CONSOLE.print(table)


def resolve_run_dirs(args: argparse.Namespace) -> argparse.Namespace:
    """Fill unset run directories from ``--root`` without overriding explicit paths."""
    for attribute, name in SUPPLEMENT_RUN_DIRS.items():
        if getattr(args, attribute) is None:
            setattr(args, attribute, args.root / name)
    return args


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    runs = commands.add_parser("runs", help="Print metrics for runs or seed ensembles.")
    runs.add_argument("run_dirs", nargs="+", type=Path)
    supplement = commands.add_parser("supplement", help="Generate or verify the complete scalar supplement.")
    supplement.add_argument(
        "--root",
        type=Path,
        default=Path("output"),
        help=(
            "Directory holding the canonical run trees. Use the default when reproducing the runs "
            "documented in REPRODUCING.md, or --root output/publication for the archived canonical data."
        ),
    )
    supplement.add_argument("--reflection-dir", type=Path, default=None)
    supplement.add_argument("--constrained-dir", type=Path, default=None)
    supplement.add_argument("--penalty-dir", type=Path, default=None)
    supplement.add_argument("--g-optimization-dir", type=Path, default=None)
    supplement.add_argument("--g-parent-dir", type=Path, default=None)
    supplement.add_argument("--g-reconstruction-dir", type=Path, default=None)
    supplement.add_argument("--output-dir", type=Path, default=Path("supplement"))
    supplement.add_argument(
        "--check", action="store_true", help="Verify against output-dir/paper_metrics.csv without writing."
    )
    supplement.add_argument(
        "--check-reproduction",
        action="store_true",
        help="Check stable rerun values while reporting cycle-sensitive penalty endpoints as advisories.",
    )
    args = parser.parse_args(argv)
    if args.command == "supplement" and args.check and args.check_reproduction:
        parser.error("--check and --check-reproduction are mutually exclusive")
    return args if args.command != "supplement" else resolve_run_dirs(args)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.command == "runs":
        for path in args.run_dirs:
            _print_run_summary(path)
        return
    run_rows, supplement_rows = collect_supplement_metrics(args)
    if args.check_reproduction:
        failures, advisories = check_reproduction_rows(supplement_rows, args.output_dir / "paper_metrics.csv")
        for advisory in advisories:
            CONSOLE.print(f"[yellow]advisory: {advisory}[/yellow]")
        if failures:
            for failure in failures:
                CONSOLE.print(f"[red]{failure}[/red]")
            raise SystemExit(f"Reproduction verification failed with {len(failures)} stable-result difference(s).")
        CONSOLE.print(
            "[green]Stable results match the checked scalar supplement at displayed precision; "
            f"reported {len(advisories)} cycle-sensitive or low-precision penalty difference(s).[/green]"
        )
        return
    if args.check:
        differences = check_supplement_rows(supplement_rows, args.output_dir / "paper_metrics.csv")
        if differences:
            for difference in differences:
                CONSOLE.print(f"[red]{difference}[/red]")
            raise SystemExit(f"Scalar supplement verification failed with {len(differences)} difference(s).")
        CONSOLE.print(
            "[green]All extracted values match the checked-in scalar supplement at displayed precision.[/green]"
        )
        return
    _write_csv(args.output_dir / "run_metrics.csv", RUN_COLUMNS, run_rows)
    _write_csv(args.output_dir / "paper_metrics.csv", SUPPLEMENT_COLUMNS, supplement_rows)
    (args.output_dir / "paper_metrics.md").write_text(render_supplement_markdown(supplement_rows), encoding="utf-8")
    CONSOLE.print(f"[green]Saved scalar supplement to {args.output_dir.resolve()}[/green]")


if __name__ == "__main__":
    main()
