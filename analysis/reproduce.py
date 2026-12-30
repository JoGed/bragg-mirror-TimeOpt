"""Rebuild numerical results from the data. Add --plots to draw the figures as well."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


DATA_GROUPS = {
    "original-analysis",
    "original-values",
    "comparison",
    "evidence",
    "fig6-values",
    "metrics",
}


def commands(root):
    yield (
        "original-analysis",
        "analyze_publication",
        [
            "--data-root",
            root / "bragg-gratings/short",
            "--table-rows",
            HERE / "original-table-rows.tex",
        ],
    )
    yield "original-values", "original_figures", ["--data-dir", root, "--verify-only"]
    yield "comparison", "verify_results", ["--data-dir", root]
    yield "fig2-5", "original_figures", ["--data-dir", root]
    yield (
        "fig7",
        "render_article_asw_scan",
        ["--input-dir", root / "bragg-gratings/comparison/pulse"],
    )
    yield (
        "response-gradient",
        "render_r1_gradient_response",
        ["--components-dir", root / "bragg-gratings/validation/gradient/seed-84"],
    )
    yield "evidence", "evidence", ["--data-dir", root]
    cohort = root / "bragg-gratings/comparison/summary/report"
    long = root / "bragg-gratings/long/optimization"
    jobs = long / "jobs/long"
    fit = root / "bragg-gratings/long/reconstruction/penalty"
    yield (
        "fig6",
        "render_long_fig6",
        [
            "--parent-run",
            fit / "parent-fine/result",
            "--reconstructed-run",
            fit / "fit-fine/result",
            "--energy-run",
            jobs / "energy/h4_T8/attempt-0001",
            "--geometry-run",
            jobs / "penalty/optimization/attempt-0001/run/result",
            "--initial-validation-dir",
            jobs / "initial/h4_T8/attempt-0001",
            "--solver-source",
            HERE.parent,
            "--panel-labels",
            "upper-left",
            "--article-penalty-style",
        ],
    )
    yield (
        "fig6-values",
        "prepare_article_long_grating",
        ["--data-dir", root, "--long-dir", long, "--fit-dir", fit],
    )
    yield (
        "fig9",
        "render_article_methods_appendix",
        [
            "--input-dir",
            cohort,
            "--dataset-root",
            root,
            "--layout-geometry",
            root / "index/panel-layout.json",
        ],
    )
    yield "fig8", "render_methods_overview", []
    yield (
        "fig10",
        "render_article_2d",
        [
            "--comparison",
            root / "photonic-crystal/spectra",
            "--fields-dir",
            root / "photonic-crystal/fields/energy-dip-fields",
            "--style",
            root / "index/plot-style.json",
            "--dataset-root",
            root,
        ],
    )
    yield (
        "supplement-ensemble",
        "render_ensemble_comparison",
        ["--input-dir", cohort, "--dataset-root", root, "--ac-arm", "penalty", "--compact"],
    )
    yield (
        "supplement-histories",
        "render_mma_reading",
        ["--input-dir", cohort, "--dataset-root", root],
    )
    yield "response-constraint", "render_r2_parameter_response", ["--input-dir", long]
    yield (
        "response-duration",
        "render_reading_summary",
        [
            "--workspace-root",
            root,
            "--long-dir",
            long,
            "--long-assets-dir",
            root / "bragg-gratings/long/metrics/long-assets",
        ],
    )

    yield "metrics", "paper_metrics", ["--data-dir", root]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so all consistency checks are active.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--plots", action="store_true", help="Include optional figure scripts")
    p.add_argument("--only", nargs="+", help="Optional group names, e.g. fig6 fig9")
    a = p.parse_args()
    root, out = a.data_dir.resolve(), a.output_dir.resolve()
    if out == root or out.is_relative_to(root):
        p.error("Choose an output directory outside the extracted dataset")
    if not (root / "index/short-runs.json").is_file():
        p.error("Expected the extracted dataset root, containing index/short-runs.json")
    out.mkdir(parents=True, exist_ok=True)
    groups = list(commands(root))
    if a.only and set(a.only) - {n for n, _, _ in groups}:
        p.error("Unknown figure group")
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        MPLBACKEND="Agg",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    selected = (
        set(a.only) if a.only else ({name for name, _, _ in groups} if a.plots else DATA_GROUPS)
    )
    if "metrics" in selected:
        selected.update({"comparison", "fig6-values", "evidence"})
    for name, script, args in groups:
        if name not in selected:
            continue
        print(f"Rebuilding {name}", flush=True)
        dest = out / name
        dest.mkdir(exist_ok=True)
        if name == "fig6-values":
            args = [*args, "--article-dir", dest]
            if "fig6" in selected:
                (dest / "images").mkdir(exist_ok=True)
                args.extend(["--figure-dir", out / "fig6"])
        if name == "original-analysis" and a.plots:
            args.append("--plots")
        if name == "comparison":
            path = HERE / "verify_results.py"
            args.extend(["--tables-dir", dest, "--output", dest / "checks.json"])
        else:
            path = HERE / "scripts" / (script + ".py")
            args.extend(["--output-dir", dest])
        subprocess.run([sys.executable, path, *args], check=True, env=env, cwd=HERE)
