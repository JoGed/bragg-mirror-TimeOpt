from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

import pytest
from scripts.metric_summary import (
    REFERENCE_DIR,
    SUPPLEMENT_COLUMNS,
    SUPPLEMENT_GROUPS,
    SUPPLEMENT_RUN_DIRS,
    _display_value,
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
    assert len(SUPPLEMENT_RUN_DIRS) == 3
    assert default.output_dir == Path("output/ensemble-sweep")
    for flag in ("--check", "--check-reproduction"):
        assert parse_args(["supplement", flag]).output_dir == REFERENCE_DIR
    with pytest.raises(SystemExit):
        parse_args(["supplement", "--output-dir", str(REFERENCE_DIR)])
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
        )
    return argparse.Namespace(
        root=tmp_path,
        reflection_dir=reflection,
        constrained_dir=constrained,
        penalty_dir=penalty,
    )


def test_supplement_generation_and_check_are_deterministic(tmp_path) -> None:
    args = _supplement_fixture(tmp_path)
    run_rows, supplement_rows = collect_supplement_metrics(args)
    assert len(run_rows) == 420
    assert all(not Path(row["source_summary"]).is_absolute() for row in run_rows)
    penalty = [row for row in run_rows if row["result_group"] == "penalty_sweep"]
    assert len(penalty) == 20
    assert {row["variant"] for row in penalty} == {"pre_threshold", "thresholded"}
    assert len(supplement_rows) == 92
    assert {row["result_group"] for row in supplement_rows} == SUPPLEMENT_GROUPS
    assert {row["variant"] for row in supplement_rows if row["result_group"] == "penalty_sweep"} == {"pre_threshold"}
    assert "Seed 84 comparison" in render_supplement_markdown(supplement_rows)

    expected = tmp_path / "paper_metrics.csv"
    other = [dict(supplement_rows[0], result_group="comparison", case=f"case_{n}") for n in range(120)]
    rows = other + copy.deepcopy(supplement_rows)
    _write_csv(expected, SUPPLEMENT_COLUMNS, rows)
    assert check_supplement_rows(supplement_rows, expected) == []
    assert check_reproduction_rows(supplement_rows, expected) == ([], [])

    rows = list(reversed(rows))
    rows[0]["paper_display"] = "9.9999"
    _write_csv(expected, SUPPLEMENT_COLUMNS, rows)
    differences = check_supplement_rows(supplement_rows, expected)
    assert len(differences) == 1
    assert "expected 9.9999" in differences[0]


@pytest.mark.parametrize("defect", ["missing", "extra", "duplicate"])
def test_subset_checks_reject_incomplete_or_ambiguous_reference(tmp_path, defect) -> None:
    _, actual = collect_supplement_metrics(_supplement_fixture(tmp_path))
    rows = actual.copy()
    if defect == "missing":
        rows.pop()
    elif defect == "extra":
        rows.append(dict(rows[0], case="unrecognized"))
    else:
        rows.append(rows[0])
    expected = tmp_path / "paper_metrics.csv"
    _write_csv(expected, SUPPLEMENT_COLUMNS, rows)
    assert len(check_supplement_rows(actual, expected)) == 1
    failures, advisories = check_reproduction_rows(actual, expected)
    assert len(failures) == 1
    assert advisories == []


def test_sweep_uses_all_coefficients_and_all_available_states(tmp_path) -> None:
    args = _supplement_fixture(tmp_path)
    run = args.penalty_dir / "alpha_1"
    run.rename(tmp_path / "excluded")
    with pytest.raises(ValueError, match="exactly one run"):
        collect_supplement_metrics(args)
    _write_run(run, pre_eta_r=0.70, thresholded_eta_r=0.71, alpha=1, include_thresholded=False)
    runs, rows = collect_supplement_metrics(args)
    assert len(rows) == 92
    assert len(runs) == 419
    assert [r["variant"] for r in runs if r["run_id"] == "alpha_1"] == ["pre_threshold"]
    run.rename(tmp_path / "continuous")
    _write_run(run, pre_eta_r=0.70, thresholded_eta_r=float("nan"), alpha=1)
    with pytest.raises(ValueError, match="thresholded metrics"):
        collect_supplement_metrics(args)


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
    assert check_supplement_rows(actual, expected) == advisories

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


def test_checked_reference_contains_complete_renderable_subset() -> None:
    with (REFERENCE_DIR / "paper_metrics.csv").open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["result_group"] in SUPPLEMENT_GROUPS]
    assert len(rows) == 92
    assert check_supplement_rows(rows, REFERENCE_DIR / "paper_metrics.csv") == []
    markdown = render_supplement_markdown(rows)
    for row in rows:
        assert row["paper_display"] == _display_value(row["result_group"], float(row["value"]))
        assert row["paper_display"] in markdown


def test_repository_tables_cover_the_saved_designs() -> None:
    with (REFERENCE_DIR / "paper_metrics.csv").open(newline="", encoding="utf-8") as f:
        summary = list(csv.DictReader(f))
    with (REFERENCE_DIR / "run_metrics.csv").open(newline="", encoding="utf-8") as f:
        runs = list(csv.DictReader(f))
    assert len(runs) == 1495
    assert sorted((r["case"], r["seed"]) for r in runs if r["result_group"] == "reflector_2d") == [
        ("energy", "0"),
        ("penalty", "0"),
    ]
    assert len(summary) == 241
    markdown = (REFERENCE_DIR / "paper_metrics.md").read_text(encoding="utf-8")
    assert all(row["paper_display"] in markdown for row in summary)
    for row in runs:
        assert all(not Path(row[key]).is_absolute() for key in ("source_summary", "source_spectrum"))
    for arm in ("energy", "constraint", "penalty", "derivative", "asw"):
        comparison = [r for r in runs if r["result_group"] == "comparison" and r["case"] == arm]
        assert sorted((r["variant"], int(r["seed"])) for r in comparison) == [
            (variant, seed) for variant in ("pre_threshold", "thresholded") for seed in range(100)
        ]
        for row in summary:
            if row["result_group"] == "comparison" and row["case"] == arm:
                values = sorted(float(r[row["metric"]]) for r in comparison if r["variant"] == "pre_threshold")
                expected = sum(values) / 100 if row["statistic"] == "mean" else (values[49] + values[50]) / 2
                assert float(row["value"]) == pytest.approx(expected, rel=1e-12, abs=1e-14)


def test_repository_long_grating_is_the_binary_design_and_source_grid_fit() -> None:
    with (REFERENCE_DIR / "run_metrics.csv").open(newline="", encoding="utf-8") as f:
        long_runs = [row for row in csv.DictReader(f) if row["result_group"].startswith("long_")]
    assert len(long_runs) == 13
    assert {row["seed"] for row in long_runs} == {"84"}
    endpoints = {
        r["case"]: r for r in long_runs if r["variant"] == "thresholded" and r["result_group"] == "long_refined"
    }
    with (REFERENCE_DIR / "paper_metrics.csv").open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["result_group"] == "long_grating"]
    assert {r["case"]: r["paper_display"] for r in rows if r["metric"] == "eta_r"} == {
        "energy": "0.9660",
        "penalty": "0.9761",
        "fit": "0.9711",
    }
    for row in rows:
        run = endpoints[row["case"]]
        assert float(run["dx_nm"]) == pytest.approx(2.5)
        assert int(run["time_steps"]) == 6400000
        if row["metric"] in run:
            assert float(row["value"]) == pytest.approx(float(run[row["metric"]]), rel=1e-12, abs=1e-14)
