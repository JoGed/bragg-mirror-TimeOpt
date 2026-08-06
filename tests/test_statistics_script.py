from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

import pytest
from scripts.metric_summary import (
    SUPPLEMENT_COLUMNS,
    SUPPLEMENT_RUN_DIRS,
    _write_csv,
    check_reproduction_rows,
    check_supplement_rows,
    collect_supplement_metrics,
    load_metrics,
    paired_change_summary,
    parse_args,
    render_supplement_markdown,
    summarize_statistics_dir,
)
from scripts.run_statistics import config_for_seed

from grating.config import RunConfig


def test_supplement_root_resolves_every_documented_run_directory() -> None:
    default = parse_args(["supplement"])
    archived = parse_args(["supplement", "--root", "output/publication"])
    for attribute, name in SUPPLEMENT_RUN_DIRS.items():
        assert getattr(default, attribute) == Path("output") / name
        assert getattr(archived, attribute) == Path("output/publication") / name
    explicit = parse_args(["supplement", "--root", "output/publication", "--penalty-dir", "elsewhere"])
    assert explicit.penalty_dir == Path("elsewhere")
    assert explicit.reflection_dir == Path("output/publication/statistics_reflection")


def test_config_for_seed_overrides_seed_and_output() -> None:
    config = config_for_seed(RunConfig(), Path("output/statistics"), seed=7)
    assert config.run_type == "optimization"
    assert config.design.random_seed == 7
    assert Path(config.outputs.output_dir) == Path("output/statistics/seed_7")


def _write_run(
    run_dir: Path,
    *,
    pre_eta_r: float,
    thresholded_eta_r: float,
    pre_t_ac: float = 1.0,
    thresholded_t_ac: float = 1.01,
    pre_mnd: float = 0.3,
    alpha: float | None = None,
    thresholded_only: bool = False,
    include_thresholded: bool = True,
) -> None:
    evaluations = {}
    if include_thresholded:
        evaluations["thresholded"] = {
            "metrics": {
                "objective": thresholded_eta_r,
                "eta_r": thresholded_eta_r,
                "eta_t": 1.0 - thresholded_eta_r,
                "T_AC": thresholded_t_ac,
                "M_nd_percent": 0.0,
            }
        }
    if not thresholded_only:
        evaluations["pre_threshold"] = {
            "metrics": {
                "objective": pre_eta_r,
                "eta_r": pre_eta_r,
                "eta_t": 1.0 - pre_eta_r,
                "T_AC": pre_t_ac,
                "M_nd_percent": pre_mnd,
            }
        }
    run_dir.mkdir(parents=True)
    (run_dir / "summary.json").write_text(
        json.dumps({"schema_version": 1, "evaluations": evaluations}),
        encoding="utf-8",
    )
    if alpha is not None:
        (run_dir / "run.yaml").write_text(
            f"config:\n  autocorrelation:\n    penalty_alpha: {alpha}\n",
            encoding="utf-8",
        )


def test_metric_loader_and_paired_changes_use_canonical_schema(tmp_path) -> None:
    _write_run(tmp_path / "run", pre_eta_r=0.80, thresholded_eta_r=0.81)
    record = load_metrics(tmp_path / "run")
    assert record["pre_threshold"]["T_AC"] == 1.0
    assert record["thresholded"]["eta_r"] == 0.81
    assert len(record["summary_sha256"]) == 64
    paired = paired_change_summary([record])
    assert paired["eta_r"]["max_abs"] == pytest.approx(0.01)


def test_ensemble_best_and_worst_are_selected_by_thresholded_eta_r(tmp_path) -> None:
    root = tmp_path / "ensemble"
    _write_run(root / "seed_0", pre_eta_r=0.99, thresholded_eta_r=0.20)
    _write_run(root / "seed_1", pre_eta_r=0.10, thresholded_eta_r=0.90)
    summary = summarize_statistics_dir(root)
    assert summary["best"]["seed"] == 1
    assert summary["best"]["pre_threshold"]["eta_r"] == 0.10
    assert summary["worst"]["seed"] == 0


def _supplement_fixture(tmp_path: Path) -> argparse.Namespace:
    reflection = tmp_path / "reflection"
    constrained = tmp_path / "constrained"
    for seed in range(100):
        _write_run(
            reflection / f"seed_{seed}",
            pre_eta_r=0.70 + seed * 1e-3,
            thresholded_eta_r=0.705 + seed * 1e-3,
            pre_t_ac=1.5 + seed * 1e-2,
        )
        _write_run(
            constrained / f"seed_{seed}",
            pre_eta_r=0.69 + seed * 1e-3,
            thresholded_eta_r=0.695 + seed * 1e-3,
            pre_t_ac=1.0,
        )
    penalty = tmp_path / "penalty"
    for alpha in (0.0, 0.001, 0.01, 0.05, 0.1, 0.15, 0.2, 0.5, 0.8, 1.0):
        tag = f"{alpha:g}".replace(".", "p")
        _write_run(
            penalty / f"alpha_{tag}",
            pre_eta_r=0.8 - 0.2 * alpha,
            thresholded_eta_r=0.805 - 0.2 * alpha,
            pre_t_ac=1.0 - 0.5 * alpha,
            alpha=alpha,
            include_thresholded=False,
        )
    parent = tmp_path / "g_parent"
    reconstruction = tmp_path / "g_reconstruction"
    _write_run(parent, pre_eta_r=0.97, thresholded_eta_r=0.978, thresholded_t_ac=1.047)
    _write_run(
        reconstruction,
        pre_eta_r=0.0,
        thresholded_eta_r=0.973,
        thresholded_t_ac=1.043,
        thresholded_only=True,
    )
    return argparse.Namespace(
        reflection_dir=reflection,
        constrained_dir=constrained,
        penalty_dir=penalty,
        g_optimization_dir=parent,
        g_parent_dir=parent,
        g_reconstruction_dir=reconstruction,
    )


def test_supplement_generation_and_check_are_deterministic(tmp_path) -> None:
    args = _supplement_fixture(tmp_path)
    run_rows, supplement_rows = collect_supplement_metrics(args)
    assert len(run_rows) == 415  # 200 paired ensembles, 10 pre-threshold penalties, and five G provenance rows
    assert {row["variant"] for row in run_rows if row["result_group"] == "penalty_sweep"} == {"pre_threshold"}
    assert len(supplement_rows) == 96
    assert "Seed 84 comparison" in render_supplement_markdown(supplement_rows)

    expected = tmp_path / "paper_metrics.csv"
    _write_csv(expected, SUPPLEMENT_COLUMNS, supplement_rows)
    assert check_supplement_rows(supplement_rows, expected) == []

    rows = list(csv.DictReader(expected.open(encoding="utf-8", newline="")))
    rows[0]["paper_display"] = "9.9999"
    with expected.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUPPLEMENT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    differences = check_supplement_rows(supplement_rows, expected)
    assert len(differences) == 1
    assert "expected 9.9999" in differences[0]


def test_reproduction_check_reports_cycle_sensitive_penalty_differences(tmp_path) -> None:
    args = _supplement_fixture(tmp_path)
    _, supplement_rows = collect_supplement_metrics(args)
    expected = tmp_path / "paper_metrics.csv"
    _write_csv(expected, SUPPLEMENT_COLUMNS, supplement_rows)

    actual = copy.deepcopy(supplement_rows)
    cycling = next(
        row
        for row in actual
        if row["result_group"] == "penalty_sweep" and row["case"] == "alpha=0.5" and row["metric"] == "eta_r"
    )
    cycling["value"] = 0.1234
    cycling["paper_display"] = "0.1234"
    failures, advisories = check_reproduction_rows(actual, expected)
    assert failures == []
    assert len(advisories) == 1
    assert "alpha=0.5" in advisories[0]

    stable = next(
        row
        for row in actual
        if row["result_group"] == "penalty_sweep" and row["case"] == "alpha=0.1" and row["metric"] == "eta_r"
    )
    stable["value"] = 0.2345
    stable["paper_display"] = "0.2345"
    failures, advisories = check_reproduction_rows(actual, expected)
    assert len(failures) == 1
    assert "alpha=0.1" in failures[0]
    assert len(advisories) == 1


def test_checked_supplement_markdown_is_generated_from_csv() -> None:
    with Path("supplement/paper_metrics.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    normalized = [
        {
            **row,
            "value": float(row["value"]),
        }
        for row in rows
    ]
    expected = render_supplement_markdown(normalized)
    assert Path("supplement/paper_metrics.md").read_text(encoding="utf-8") == expected
    assert len(rows) == 96
