# Reproducing the article results

## Environment

Clone the repository and install the exact locked runtime dependencies:

```bash
git clone https://github.com/JoGed/grating-time-opt.git
cd grating-time-opt
uv sync --frozen
```

To run the test and style checks, install the development tools as well:

```bash
uv sync --extra dev --frozen
```

Every simulation or optimization writes `run.yaml` beside its results. This
file records the resolved numerical configuration, Python and platform
information, and the Git commit.

## Reference simulations (periodic & linear-chirped)

```bash
uv run python scripts/run_reference.py --config configs/reference_periodic.yaml
uv run python scripts/run_reference.py --config configs/reference_chirped.yaml
uv run python scripts/run_reference.py --config configs/reference_large_periodic.yaml
uv run python scripts/run_reference.py --config configs/reference_large_chirped.yaml
```


## 100-seed ensembles (with and without $\mathcal{T}_{\mathrm{AC}}$-constraint)

```bash
uv run python scripts/run_statistics.py \
  --config configs/statistics_reflection.yaml \
  --output-root output/statistics_reflection \
  --start-seed 0 --num-seeds 100

uv run python scripts/run_statistics.py \
  --config configs/statistics_autocorrelation_constrained.yaml \
  --output-root output/statistics_autocorrelation_constrained \
  --start-seed 0 --num-seeds 100
```

## Penalty sweep

Run `configs/penalty_sweep_seed84.yaml` for
`0, 0.001, 0.01, 0.05, 0.1, 0.15, 0.2, 0.5, 0.8, 1`, assigning a distinct
output directory to each value. For example:

```bash
uv run python scripts/run_optimization.py \
  --config configs/penalty_sweep_seed84.yaml \
  --penalty-alpha 0.01 \
  --output-dir output/penalty_sweep_seed84/alpha_0p01
```

## G fit, reconstruction, and rerun

```bash
uv run python scripts/run_optimization.py --config configs/g_fit_seed14.yaml

uv run python scripts/evaluate_design.py reconstruct output/g_fit_seed14 \
  --target-dx-nm 5 \
  --output-dir output/g_fit_seed14_rerun \
  --reconstructed-output-dir output/g_fit_seed14_reconstructed
```

The second command reruns the thresholded parent, extracts geometric local
periods, fits the paper's linear `G(x)` model, reconstructs its binary grating,
runs that reconstruction, and saves a direct comparison. To rerun a density
without reconstruction, use:

```bash
uv run python scripts/evaluate_design.py rerun <run-directory> \
  --target-dx-nm 5 --output-dir <rerun-directory>
```

## Generate and verify the scalar supplement

After all runs above have completed in their documented output directories:

```bash
uv run python scripts/metric_summary.py supplement
```

This deterministically writes:

- `supplement/run_metrics.csv`: every contributing scalar run result;
- `supplement/paper_metrics.csv`: the normalized values used in the paper
  tables;
- `supplement/paper_metrics.md`: the same paper values as readable tables.

To independently extract the metrics again and compare them with the checked
supplement at the displayed paper precision, run:

```bash
uv run python scripts/metric_summary.py supplement --check
```

Both commands read the run trees under `--root`, which defaults to `output` and
therefore matches the directories written by the commands above. The archived
canonical runs are distributed under `output/publication`, so verify them with:

```bash
uv run python scripts/metric_summary.py supplement --check --root output/publication
```

The command exits with an error and lists every differing value if a rerun does
not reproduce the checked table. For exploratory summaries of arbitrary runs:

```bash
uv run python scripts/metric_summary.py runs <run-or-ensemble-directory> [...]
```

To regenerate the README animation from a canonical run:

```bash
uv run python scripts/propagation_gif.py <run-directory> \
  --variant thresholded --output-dir output/propagation_gif
```

Copy the resulting `propagation.gif` to `supplement/propagation.gif` only after
checking the rendered field, time window, and reported metrics.


## Archived canonical data

The 219 runs behind the published tables are distributed under
`output/publication`, using the directory names listed above. Each run holds
`run.yaml` (resolved configuration, Git commit, platform), `summary.json`
(scalar results), and the evaluated designs with their spectra.

Scalar results live under `summary.json` at `evaluations.<variant>.metrics`,
where `<variant>` is `pre_threshold` or `thresholded`. Both are independent
forward FDTD evaluations of the saved density in the matching subdirectory.
The two ensembles store both variants for paired comparison, reference runs
store only `thresholded`, and the penalty sweep is reported pre-threshold only.
`metrics.csv` is the optimizer iteration history; its final row is the last
density evaluated inside MMA, which is not the terminal saved design, so it is
not the source of any published number.


## Verify the complete repository

Run the complete test suite with one command:

```bash
uv run pytest
```

This runs all numerical, workflow, schema, plotting, supplement, and
repository-consistency tests. It also regenerates the checked PNG validation
figures in `tests/output/`, including the independent transfer-matrix check,
20/10 nm resolution rerun, source-injection comparison, and analytical chirp
fit/reconstruction checks. Other plotting tests use isolated temporary
directories. The same complete suite runs in continuous integration. The
additional repository checks are:

```bash
uv run ruff check .
uv run ruff format --check .
uv lock --check
```
