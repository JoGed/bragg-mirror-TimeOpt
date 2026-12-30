# Reproducing the article results

To evaluate the saved 1D and 2D results, follow the [analysis instructions](analysis/README.md).

## Running the 1D simulations

[Download or clone the code](README.md#installation) and install `uv`.
Run the commands below from the project folder (Linux or WSL). Set `DATA`
to the extracted [Zenodo](https://doi.org/10.5281/zenodo.21808738) folder containing `SHA256SUMS`.

```bash
export DATA=/absolute/path/to/extracted-data
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
uv sync --frozen --python 3.14.5 --extra dev
```

Use a separate output directory for each run. The settings are saved in `run.yaml`.

## Reference gratings

```bash
for grating in periodic chirped large_periodic large_chirped; do
  uv run --no-sync python scripts/run_reference.py --config "configs/reference_$grating.yaml" || break
done
```

## Short gratings (Figs. 3–5)

Figs. 3, 4(a) and 5 use the same initial density (seed 84).
To reproduce the two 100-seed ensembles and the penalty sweep, run

```bash
for ensemble in reflection autocorrelation_constrained; do
  uv run --no-sync python scripts/run_statistics.py \
    --config "configs/statistics_$ensemble.yaml" --output-root "output/statistics_$ensemble" \
    --start-seed 0 --num-seeds 100 || break
done

for alpha in 0 0.001 0.01 0.05 0.1 0.15 0.2 0.5 0.8 1; do
  uv run --no-sync python scripts/run_optimization.py \
    --config configs/penalty_sweep_seed84.yaml --penalty-alpha "$alpha" \
    --output-dir "output/penalty_sweep_seed84/alpha_${alpha/./p}" || break
done
```

Fig. 5 uses the designs before binarization. Set `evaluate_thresholded: true`
in the YAML file to evaluate both states. For $\alpha\geq0.2$, the last
iterates oscillate and the terminal values can differ across platforms.

Use the first command for the saved data and the second for a fresh run in `output/`.

```bash
uv run --no-sync python scripts/metric_summary.py supplement --check --root "$DATA/bragg-gratings/short"
uv run --no-sync python scripts/metric_summary.py supplement --check-reproduction
```

The original runs used a modified working tree. The exact source is unknown.

## Long grating (Fig. 6)

Both optimizations use the same starting density, a 10 nm mesh and 800,000
time steps. These runs require substantially more memory than the short gratings.

```bash
LONG="$DATA/bragg-gratings/long/optimization/jobs/long"
for method in energy penalty; do
  uv run --no-sync python scripts/run_revision_mma.py --method "$method" \
    --config examples/tap-long.yaml \
    --initial-density "$LONG/penalty/optimization/attempt-0001/imported-density.npz" \
    --output-dir "output/long-$method" || break
done
```

Fit the saved design on the 10 nm mesh before refinement to 2.5 nm.

```bash
LONG="$DATA/bragg-gratings/long/optimization/jobs/long"
ENERGY="$LONG/energy/optimization/attempt-0001/run/result"
PENALTY="$LONG/penalty/optimization/attempt-0001/run/result"
uv run --no-sync python scripts/evaluate_design.py rerun "$ENERGY" \
  --variant thresholded --target-dx-nm 2.5 --t-steps 6400000 \
  --output-dir output/long-energy-fine
uv run --no-sync python scripts/evaluate_design.py reconstruct "$PENALTY" \
  --variant thresholded --fit-grid source --phase-samples 2048 \
  --target-dx-nm 2.5 --t-steps 6400000 --output-dir output/long-parent-fine \
  --reconstructed-output-dir output/long-fit-fine
```

For fresh runs, set `ENERGY=output/long-energy/result` and
`PENALTY=output/long-penalty/result`. Use `--method constraint` for the
constrained example. For [Table S11](supplement/paper_metrics.pdf#page=2), repeat the `energy` evaluation at
10 nm with 200,000, 400,000, 800,000 and 1,600,000 steps and at 5 nm
with 3,200,000 steps.

## Comparison of the five formulations (Figs. 7–9)

Repeat the following example for seeds 0–99. Each run uses 160 filtered
and 300 unfiltered MMA updates.

```bash
seed=84
for method in energy constraint penalty derivative asw; do
  uv run --no-sync python scripts/run_revision_mma.py --method "$method" \
    --seed "$seed" --output-dir "output/comparison/$method-$seed" || break
done
```

| Method | Formulation |
| --- | --- |
| `energy` | Maximize $\eta_{\mathrm r}$ |
| `constraint` | Maximize $\eta_{\mathrm r}$ subject to $\mathcal T_{\mathrm{AC}}\leq1$ before binarization |
| `penalty` | AC penalty, $\alpha=0.01$ |
| `derivative` | Reflectance-derivative penalty, $\kappa=0.07376433445515625$ |
| `asw` | Adaptive spectral weighting in iterations 51–410, broadband scans every 20 iterations |

The derivative and ASW use the measured half-maximum band. We evaluate
$\eta_{\mathrm r}$ and $\mathcal T_{\mathrm{AC}}$ over the full broadband record.

## Sensitivity and timing

Use `scripts/run_revision_mma.py` with seeds 29, 92 and 95 for each setting.

| Method | Option | Values |
| --- | --- | --- |
| `penalty` | `--alpha` | 0, 0.001, 0.01, 0.05, 0.1 |
| `penalty` at $\alpha=0.01$ | `--lag-threshold` | 0.005, 0.01, 0.02 |
| `constraint` | `--bound` | 0.8, 1, 1.2 |

For the derivative calibration, divide 0.0001, 0.0003, 0.001, 0.003 and 0.01
by the median initial $D_R$ (0.040670061245164466) and pass each result
as `--kappa`. We chose the coefficient giving the mean loss in
$\eta_{\mathrm r}$ closest to 0.01 relative to `energy`. The 100 starts include
the three calibration seeds and ten ASW development seeds.

For [Table S12](supplement/paper_metrics.pdf#page=2), use `--method energy --no-ac-diagnostics`, `--method penalty`
and `--method constraint` for seeds 58, 39, 90, 19, 42, 17, 45, 9, 38 and 41.
`status.json` records the wall time per run. The AC timings come from
earlier sessions on the same laptop. Up to four runs were concurrent.

## Verification

Check the derivative coefficient, pulse history and fitted geometry.

```bash
uv run --no-sync python scripts/check_derivative_calibration.py --data-dir "$DATA"
uv run --no-sync python scripts/check_asw_history.py --data-dir "$DATA" --output output/asw-history.json
GRATING_DATA="$DATA" uv run --no-sync pytest -q tests/test_revision_replay.py
```

To reevaluate the five designs for seed 84, reproduce the first adapted
pulse and check all 360 gradient components of the binarized AC-constrained
grating in Fig. 4(a), run

```bash
uv run --no-sync python scripts/check_revision_results.py \
  --data-dir "$DATA" --seed 84 --output output/check-084.json
uv run --no-sync python scripts/prepare_article_asw_scan.py \
  --run-dir "$DATA/bragg-gratings/comparison/adaptive-weighting/jobs/asw/seed-084/attempt-0001/run" \
  --reference "$DATA/bragg-gratings/comparison/pulse/scan-and-pulse.npz" \
  --output-dir output/scan-084
uv run --no-sync python scripts/check_grating_gradient_components.py \
  --input-dir "$DATA/bragg-gratings/short/statistics_autocorrelation_constrained/seed_84" \
  --reference "$DATA/bragg-gratings/validation/gradient/seed-84/components.csv" \
  --output-dir output/gradient-084
```

Run the full test suite with `uv run --no-sync pytest`. See the
[validation figures](tests/output/) and [CI checks](.github/workflows/ci.yml).
