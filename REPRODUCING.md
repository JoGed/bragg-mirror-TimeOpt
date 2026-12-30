# Reproducing the article results

## Environment

Clone the repository and install the locked runtime dependencies.

```bash
git clone https://github.com/JoGed/ac-inverse-design.git
cd ac-inverse-design
uv sync --frozen --python 3.14.5
```

To run the test and style checks, install the development tools as well.

```bash
uv sync --extra dev --frozen
```

Every simulation or optimization writes `run.yaml` beside its results. This
file records the resolved numerical configuration, Python and platform
information, and the Git commit.

## Simulation and optimization data

Download `ac-inverse-design-data-v2.zip` from
[Zenodo](https://doi.org/10.5281/zenodo.21808738) and extract
it into a separate directory. Set `DATA` to the path of this directory.

```bash
export DATA=/absolute/path/to/extracted-data
(cd "$DATA" && sha256sum --quiet -c SHA256SUMS)
```

The results can be evaluated directly from the downloaded data without
repeating the simulations. The analysis scripts use a separate Python
environment.

```bash
cd analysis
uv sync --frozen --python 3.12
uv run --no-sync python reproduce.py --data-dir "$DATA" --output-dir ../output/paper
cd ..
```

The tables are written to `output/paper/`. See
[`analysis/README.md`](analysis/README.md) for the individual files.
The 2D example is evaluated from the saved fields and spectra. The FDTD
solver in this repo is for the 1D gratings.

The following commands describe how to rerun the individual examples.
For the additional optimizations we used Python 3.14.5 and one thread per
run (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`).

## Reference simulations (periodic & linear-chirped)

```bash
uv run --no-sync python scripts/run_reference.py --config configs/reference_periodic.yaml
uv run --no-sync python scripts/run_reference.py --config configs/reference_chirped.yaml
uv run --no-sync python scripts/run_reference.py --config configs/reference_large_periodic.yaml
uv run --no-sync python scripts/run_reference.py --config configs/reference_large_chirped.yaml
```


## 100-seed ensembles (with and without $\mathcal{T}_{\mathrm{AC}}$-constraint)

```bash
uv run --no-sync python scripts/run_statistics.py \
  --config configs/statistics_reflection.yaml \
  --output-root output/statistics_reflection \
  --start-seed 0 --num-seeds 100

uv run --no-sync python scripts/run_statistics.py \
  --config configs/statistics_autocorrelation_constrained.yaml \
  --output-root output/statistics_autocorrelation_constrained \
  --start-seed 0 --num-seeds 100
```

## Penalty sweep

Run `configs/penalty_sweep_seed84.yaml` for
`0, 0.001, 0.01, 0.05, 0.1, 0.15, 0.2, 0.5, 0.8, 1`, assigning a distinct
output directory to each value. For $\alpha=0.01$, run

```bash
uv run --no-sync python scripts/run_optimization.py \
  --config configs/penalty_sweep_seed84.yaml \
  --penalty-alpha 0.01 \
  --output-dir output/penalty_sweep_seed84/alpha_0p01
```

## G fit, reconstruction, and rerun (original seed-14 example)

For the long grating in Fig. 6, see [the seed-84 example](#long-grating-and-reconstruction-fig-6) below.

```bash
uv run --no-sync python scripts/run_optimization.py --config configs/g_fit_seed14.yaml

uv run --no-sync python scripts/evaluate_design.py reconstruct output/g_fit_seed14 \
  --target-dx-nm 5 \
  --output-dir output/g_fit_seed14_rerun \
  --reconstructed-output-dir output/g_fit_seed14_reconstructed
```

The second command reruns the thresholded parent, extracts geometric local
periods, fits the paper's linear `G(x)` model, reconstructs its binary grating,
runs that reconstruction, and saves a direct comparison. To rerun a density
without reconstruction, use the following command.

```bash
uv run --no-sync python scripts/evaluate_design.py rerun output/g_fit_seed14 \
  --target-dx-nm 5 --output-dir output/g_fit_seed14_forward
```

## AC penalty, reflectance-derivative penalty and adaptive spectral weighting

The following example runs the five optimizations for the same initial
density (seed 84). To reproduce the complete ensembles, repeat the commands
for seeds 0 to 99.

```bash
for method in energy constraint penalty derivative asw; do
  uv run --no-sync python scripts/run_revision_mma.py --method "$method" \
    --seed 84 --output-dir "output/comparison/$method-084" || break
done
```

All five runs use the same initial densities, a move limit of 0.2 and
160 MMA iterations with density filtering followed by 300 iterations
without filtering. The filter radius is 2.001 cells. The final MMA update
is applied after the last entry in the iteration history. The results before
and after binarization are stored in `result/summary.json`.

`energy` maximizes the reflected energy fraction $\eta_{\mathrm r}$.
`constraint` adds the constraint $\mathcal T_{\mathrm{AC}}\leq 1$ before
binarization. The two penalty formulations maximize
$(1-\alpha)\eta_{\mathrm r}-\alpha\mathcal T_{\mathrm{AC}}$ with
$\alpha=0.01$ and $\eta_{\mathrm r}-\kappa D_R$ with
$\kappa=0.07376433445515625$, respectively.

For the derivative penalty we used the initial densities for seeds 29, 92
and 95. The median initial $D_R$ was 0.040670061245164466. To repeat the
calibration, divide each of `0.0001, 0.0003, 0.001, 0.003, 0.01` by this
median and pass the result as `--kappa` to `--method derivative`. We chose
the coefficient giving the mean reduction in $\eta_{\mathrm r}$ closest to
0.01 relative to the three corresponding `energy` runs.

For adaptive spectral weighting (`asw`) we use the original broadband
pulse for iterations 1–50 and 411–460. For iterations 51–410, we adapt
the pulse every 20 iterations. A broadband simulation identifies the
reflectance minimum in each half of the incident-power half-maximum
interval. The Gaussian power spectra have a full width at half maximum
of 0.025 times their respective center frequencies. Half of the power
weight is assigned to the original pulse and the other half to the
selected frequencies according to how often they were selected.
One adapted pulse is used per iteration. The additional broadband scans
and reference simulations contribute to the computational cost.

The derivative penalty and the frequency selection use the measured
half-maximum interval. The reported $\eta_{\mathrm r}$ and
$\mathcal T_{\mathrm{AC}}$ are evaluated using the full time signals
for the original broadband pulse.

## Sensitivity and computation time

For seeds 29, 92 and 95, repeat the penalty optimization with `--alpha`
set to 0, 0.001, 0.01, 0.05 and 0.1. At $\alpha=0.01$, vary
`--lag-threshold` between 0.005, 0.01 and 0.02. For the constrained
optimization set `--bound` to 0.8, 1 and 1.2.

```bash
uv run --no-sync python scripts/run_revision_mma.py --method penalty \
  --seed 95 --alpha 0.01 --lag-threshold 0.005 --output-dir output/cutoff-005-095
```

For the timing comparison use `--method energy --no-ac-diagnostics`,
`--method penalty` and `--method constraint` for seeds 58, 39, 90, 19, 42,
17, 45, 9, 38 and 41. The run times and call counts are stored in
`status.json`. The measured times depend on the hardware and implementation.

## Long grating and reconstruction (Fig. 6)

The long grating uses a previously optimized starting density for seed 84.
The two optimizations use a 10 nm mesh, 800,000 time steps and a move
limit of 0.1. We used 250 iterations with a 20 nm filter radius followed
by 400 iterations without filtering. These runs require considerably
more memory and time than the short-grating examples.

```bash
LONG="$DATA/results/overnight/long-filtered/jobs/long"
for method in energy penalty; do
  uv run --no-sync python scripts/run_revision_mma.py --method "$method" \
    --config examples/tap-long.yaml \
    --initial-density "$LONG/penalty/optimization/attempt-0001/imported-density.npz" \
    --output-dir "output/long-$method" || break
done
```

To repeat only the final evaluations, use the saved designs as shown below.
For a fresh optimization, set `ENERGY` and `PENALTY` to
`output/long-energy/result` and `output/long-penalty/result`, respectively.

```bash
LONG="$DATA/results/overnight/long-filtered/jobs/long"
ENERGY="$LONG/energy/optimization/attempt-0001/run/result"
PENALTY="$LONG/penalty/optimization/attempt-0001/run/result"
uv run --no-sync python scripts/evaluate_design.py rerun "$ENERGY" \
  --variant thresholded --target-dx-nm 2.5 --t-steps 6400000 \
  --output-dir output/long-energy-fine
uv run --no-sync python scripts/evaluate_design.py reconstruct "$PENALTY" \
  --variant thresholded --fit-grid source --phase-samples 2048 \
  --target-dx-nm 2.5 --t-steps 6400000 \
  --output-dir output/long-parent-fine \
  --reconstructed-output-dir output/long-fit-fine
```

The option `--fit-grid source` fits the linear grating vector, duty cycle
and phase on the original 10 nm grid. The binary grating is then refined
to 2.5 nm. Fitting after refinement changes the reconstruction. The
optimization and final evaluation use 25.35 and 50.70 ps, respectively.

For the constrained example use `--method constraint` and rerun its
binarized design as for `energy`. For the time and space discretization
study repeat the `energy` rerun at 10 nm with 200,000, 400,000, 800,000 and
1,600,000 time steps and at 5 nm with 3,200,000 steps. Assign a separate
output directory to each run.

## Generate and verify the original scalar supplement

After completing the original ensembles, penalty sweep and seed-14 example,
the scalar supplement can be generated with

```bash
uv run --no-sync python scripts/metric_summary.py supplement --output-dir output/summary
```

This writes `run_metrics.csv`, `paper_metrics.csv` and `paper_metrics.md`
to `output/summary/`. To compare a fresh rerun with the checked supplement,
run

```bash
uv run --no-sync python scripts/metric_summary.py supplement --check-reproduction
```

This requires the stable results to match at displayed precision. It also
reports, without treating them as failures, two kinds of penalty-sweep
difference. For `alpha >= 0.2`, the runs reach the fixed 2000-iteration limit
inside a persistent MMA oscillation rather than at a converged point, so their
exact endpoints can depend on floating-point summation order across platforms.
At every penalty weight, `M_nd_percent` is a pointwise functional of density and
therefore reflects small density differences more directly than the integrated
`eta_r` and `T_AC` responses.

Both commands read the run trees under `--root`, which defaults to `output`.
To verify the downloaded results against the checked supplement, run

```bash
uv run --no-sync python scripts/metric_summary.py supplement --check --root "$DATA/original/output/publication"
```

The strict comparison includes the cycle-sensitive penalty endpoints.
The original runs recorded a modified working tree. The uncommitted changes
are unknown. The archived results can still be checked directly.

## Checking the results

The following commands check the derivative coefficient, the adapted
pulses and the reconstructed geometry using the downloaded data.

```bash
uv run --no-sync python scripts/check_derivative_calibration.py --data-dir "$DATA"
uv run --no-sync python scripts/check_asw_history.py --data-dir "$DATA" --output output/asw-history.json
GRATING_DATA="$DATA" uv run --no-sync pytest -q tests/test_revision_replay.py
```

To evaluate all five designs for seed 84 before and after binarization
and compare the results with the stored values, run

```bash
uv run --no-sync python scripts/check_revision_results.py \
  --data-dir "$DATA" --seed 84 --output output/check-084.json
```

The first adapted pulse in Fig. 7 can be reproduced by repeating the
first 50 iterations and evaluating the broadband response at iteration 51.

```bash
uv run --no-sync python scripts/prepare_article_asw_scan.py \
  --run-dir "$DATA/results/overnight/asw-single100/jobs/asw/seed-084/attempt-0001/run" \
  --reference "$DATA/results/article-asw-pulse-2026-11-22/scan-and-pulse.npz" \
  --output-dir output/scan-084
```

The following command compares the adjoint sensitivities with one-sided
finite differences for all 360 design variables of the binarized,
AC-constrained grating in Fig. 4(a). Each density is perturbed by 0.001
towards the interior of the interval $[0,1]$.

```bash
uv run --no-sync python scripts/check_grating_gradient_components.py \
  --input-dir "$DATA/original/output/publication/statistics_autocorrelation_constrained/seed_84" \
  --reference "$DATA/results/author-response/assets/r1-4/all-components/seed-84/components.csv" \
  --output-dir output/gradient-084
```

## Verify scientific reliability

The complete test suite can be run with

```bash
uv run --no-sync pytest
```

This includes the independent transfer-matrix check, 20/10 nm resolution
rerun, source-injection comparison and analytical chirp fit and reconstruction
checks. The tests write the validation figures to temporary directories.
See [`tests/output/README.md`](tests/output/README.md) for the checked figures.

The following commands run the shorter set of tests used in continuous
integration and check the formatting and dependencies.

```bash
uv run --no-sync pytest tests/test_config_design_source.py tests/test_local_period_reconstruction.py \
  tests/test_mma_filter.py tests/test_statistics_script.py tests/test_revision_replay.py
uv run --no-sync ruff check src scripts tests
uv run --no-sync ruff format --check src scripts tests
uv lock --check
```
