# Scalar results supplement

These tables are generated from normalized `summary.json` artifacts by
`scripts/metric_summary.py supplement`. `paper_metrics.csv` is the normalized
machine-readable form, `paper_metrics.pdf` provides a nicely readable PDF,
and `run_metrics.csv` contains every contributing run.
This checked snapshot was regenerated from the canonical DTU publication reruns;
their source paths and summary hashes are recorded in `run_metrics.csv`.

## Ensemble statistics

| Ensemble | Metric | Mean pre | Mean thresholded | Median pre | Median thresholded | Best pre | Best thresholded | Worst pre | Worst thresholded |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| max eta_r | eta_r | 0.8070 | 0.8071 | 0.8096 | 0.8097 | 0.8153 | 0.8153 | 0.7755 | 0.7755 |
| max eta_r | T_AC | 2.2355 | 2.2340 | 1.8537 | 1.8535 | 1.3712 | 1.3711 | 8.6283 | 8.6162 |
| max eta_r | M_nd_percent | 0.1141 | 0.0000 | 0.0375 | 0.0000 | 0.2853 | 0.0000 | 0.5793 | 0.0000 |
| max eta_r + T_AC constraint | eta_r | 0.8001 | 0.8001 | 0.8093 | 0.8094 | 0.8125 | 0.8128 | 0.7376 | 0.7378 |
| max eta_r + T_AC constraint | T_AC | 1.0000 | 1.0001 | 1.0000 | 0.9996 | 1.0000 | 1.0187 | 1.0000 | 1.0090 |
| max eta_r + T_AC constraint | M_nd_percent | 0.4136 | 0.0000 | 0.3000 | 0.0000 | 0.4793 | 0.0000 | 0.6914 | 0.0000 |

## Paired thresholding changes

| Ensemble | Metric | Median absolute change | Maximum absolute change |
| --- | --- | --- | --- |
| max eta_r | eta_r | 3.56e-05 | 3.58e-05 |
| max eta_r | T_AC | 2.05e-04 | 4.16e-02 |
| max eta_r + T_AC constraint | eta_r | 1.31e-04 | 1.92e-03 |
| max eta_r + T_AC constraint | T_AC | 8.48e-03 | 3.92e-02 |

## Seed 84 comparison

| Optimization | eta_r | T_AC | M_nd (%) |
| --- | --- | --- | --- |
| max eta_r | 0.7755 | 8.6283 | 0.5793 |
| max eta_r + T_AC constraint | 0.8092 | 1.0000 | 0.3632 |

## Penalty sweep, seed 84

| alpha | eta_r | T_AC | M_nd (%) |
| --- | --- | --- | --- |
| 0 | 0.7755 | 8.6283 | 0.5793 |
| 0.001 | 0.7902 | 2.2378 | 0.3102 |
| 0.01 | 0.8090 | 0.9768 | 0.0316 |
| 0.05 | 0.8037 | 0.7791 | 0.2388 |
| 0.1 | 0.7848 | 0.5605 | 0.7070 |
| 0.15 | 0.7578 | 0.3625 | 1.0860 |
| 0.2 | 0.7268 | 0.2089 | 1.7639 |
| 0.5 | 0.6275 | 0.1566 | 26.5921 |
| 0.8 | 0.5266 | 0.1398 | 39.4982 |
| 1 | 0.3728 | 0.1396 | 52.3018 |

## G-fit reconstruction

| Design | eta_r | T_AC |
| --- | --- | --- |
| optimized_parent | 0.9783 | 1.0467 |
| G_reconstruction | 0.9726 | 1.0430 |

## Selection rules

- Ensemble means and medians are evaluated independently for each metric and variant.
- Best and worst runs are selected by thresholded `eta_r`; both variants come from that same run.
- Thresholding changes are paired within each seed and use absolute differences.
- Seed 84 and penalty-sweep tables use a fresh forward evaluation of the saved pre-threshold density.
- The penalty sweep has no thresholded comparison; all runs reached the 2000-iteration limit, and the
  alpha >= 0.2 tail retains a persistent MMA oscillation rather than satisfying a convergence criterion.
  Exact terminal values in this oscillating tail can depend on floating-point summation order across
  platforms, so independent reruns should reproduce the trade-off rather than each endpoint exactly.
- `M_nd_percent` is a pointwise functional of density and reflects small density differences more
  directly than the integrated `eta_r` and `T_AC` responses; it should be interpreted at low precision.
- The G-fit table uses thresholded parent and reconstructed FDTD evaluations.
