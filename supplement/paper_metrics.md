# Scalar results

[PDF](paper_metrics.pdf) · [Summary](paper_metrics.csv) · [Individual runs](run_metrics.csv)

The 1D spectra use the half-maximum interval of the incident power spectrum unless indicated otherwise. The minimum is the lowest sampled reflectance in this interval. The band fractions use linear interpolation at the crossings. The reflected energy fraction and the AC metric use the full time record.

## Ensemble statistics (Fig. 4)

| Formulation | Metric | Mean (pre) | Mean (binary) | Median (pre) | Median (binary) | Best (pre) | Best (binary) | Worst (pre) | Worst (binary) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| $\max\eta_{\mathrm r}$ | $\eta_{\mathrm r}$ | 0.8070 | 0.8071 | 0.8096 | 0.8097 | 0.8153 | 0.8153 | 0.7755 | 0.7755 |
| $\max\eta_{\mathrm r}$ | $\mathcal T_{\mathrm{AC}}$ | 2.2355 | 2.2340 | 1.8537 | 1.8535 | 1.3712 | 1.3711 | 8.6283 | 8.6162 |
| $\max\eta_{\mathrm r}$ | $M_{\mathrm{nd}}$ (%) | 0.1141 | 0.0000 | 0.0375 | 0.0000 | 0.2853 | 0.0000 | 0.5793 | 0.0000 |
| AC constraint | $\eta_{\mathrm r}$ | 0.8001 | 0.8001 | 0.8093 | 0.8094 | 0.8125 | 0.8128 | 0.7376 | 0.7378 |
| AC constraint | $\mathcal T_{\mathrm{AC}}$ | 1.0000 | 1.0001 | 1.0000 | 0.9996 | 1.0000 | 1.0187 | 1.0000 | 1.0090 |
| AC constraint | $M_{\mathrm{nd}}$ (%) | 0.4136 | 0.0000 | 0.3000 | 0.0000 | 0.4793 | 0.0000 | 0.6914 | 0.0000 |

Pre and binary denote the designs before and after binarization at 0.5. We rank the designs by the binarized reflected energy fraction and report both states of the selected designs. For the AC constraint, both best columns use seed 65. Ranking by the continuous values gives seed 79. Means and medians are taken separately for each quantity.

## Paired absolute changes on binarization

| Formulation | Median change in $\eta_{\mathrm r}$ | Max. change in $\eta_{\mathrm r}$ | Median change in $\mathcal T_{\mathrm{AC}}$ | Max. change in $\mathcal T_{\mathrm{AC}}$ |
| --- | --- | --- | --- | --- |
| $\max\eta_{\mathrm r}$ | 3.56e-05 | 3.58e-05 | 2.05e-04 | 4.16e-02 |
| AC constraint | 1.31e-04 | 1.92e-03 | 8.48e-03 | 3.92e-02 |

## Seed 84 before binarization (Fig. 4a)

| Formulation | $\eta_{\mathrm r}$ | $\mathcal T_{\mathrm{AC}}$ | $M_{\mathrm{nd}}$ (%) |
| --- | --- | --- | --- |
| $\max\eta_{\mathrm r}$ | 0.7755 | 8.6283 | 0.5793 |
| AC constraint | 0.8092 | 1.0000 | 0.3632 |

## AC penalty before binarization, seed 84 (Fig. 5)

| $\alpha$ | $\eta_{\mathrm r}$ | $\mathcal T_{\mathrm{AC}}$ | $M_{\mathrm{nd}}$ (%) |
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

The weight sweep uses 2,000 MMA updates per run. At zero weight, the values round to those for seed 84 in Fig. 4 after 460 updates. For $\alpha\geq 0.2$, the last iterates oscillate and the terminal values can depend on rounding.

## Binarized long grating, seed 84 (Fig. 6)

| Design | $\eta_{\mathrm r}$ | $\mathcal T_{\mathrm{AC}}$ | $R_{\min}$ | $F_{R<0.8}$ | $F_{R<0.95}$ |
| --- | --- | --- | --- | --- | --- |
| $\max\eta_{\mathrm r}$ | 0.9660 | 9.5518 | 0.6383 | 0.0120 | 0.1223 |
| AC penalty | 0.9761 | 1.0599 | 0.9442 | 0.0000 | 0.0090 |
| $G(x)$ reconstruction | 0.9711 | 1.0390 | 0.8502 | 0.0000 | 0.0965 |

The two designs in Fig. 6 start from the same grating previously optimized for reflected energy. The separate AC-constrained control is included in the run table. The binary designs and the reconstruction are evaluated at 2.5 nm with 6,400,000 time steps.

## Linear fit on the 10 nm grid

| $a_1$ (rad/µm) | $a_2$ (rad/µm) | Duty cycle | Phase (rad) |
| --- | --- | --- | --- |
| 11.18 | 16.49 | 0.4694 | 3.1631 |

## Medians before binarization for the two ensembles in Fig. 4

| Formulation | $\eta_{\mathrm r}$ | $\mathcal T_{\mathrm{AC}}$ | $R_{\min}$ | $F_{R<0.8}$ | $F_{R<0.95}$ |
| --- | --- | --- | --- | --- | --- |
| $\max\eta_{\mathrm r}$ | 0.8096 | 1.8537 | 0.4853 | 0.3143 | 1.0000 |
| AC constraint | 0.8093 | 1.0000 | 0.5265 | 0.3244 | 1.0000 |

## Five formulations before binarization (Figs. 8 and 9)

| Formulation | Statistic | $\eta_{\mathrm r}$ | $\mathcal T_{\mathrm{AC}}$ | $R_{\min}$ | $F_{R<0.8}$ | $F_{R<0.95}$ |
| --- | --- | --- | --- | --- | --- | --- |
| $\max\eta_{\mathrm r}$ | Mean | 0.8070 | 2.2355 | 0.4731 | 0.3277 | 0.9860 |
| AC constraint | Mean | 0.8001 | 1.0000 | 0.5227 | 0.3655 | 1.0000 |
| AC penalty | Mean | 0.8090 | 1.1665 | 0.5326 | 0.3291 | 0.9982 |
| Derivative penalty | Mean | 0.7832 | 1.0745 | 0.6533 | 0.4996 | 0.9984 |
| ASW | Mean | 0.8122 | 1.1774 | 0.5735 | 0.2792 | 0.9985 |
| $\max\eta_{\mathrm r}$ | Median | 0.8096 | 1.8537 | 0.4853 | 0.3143 | 1.0000 |
| AC constraint | Median | 0.8093 | 1.0000 | 0.5265 | 0.3244 | 1.0000 |
| AC penalty | Median | 0.8101 | 1.1661 | 0.5648 | 0.3383 | 1.0000 |
| Derivative penalty | Median | 0.7884 | 1.0564 | 0.6718 | 0.4536 | 1.0000 |
| ASW | Median | 0.8126 | 1.1536 | 0.5938 | 0.2701 | 1.0000 |

These are separate runs with the same 100 starting densities and 460 MMA updates. ASW denotes adaptive spectral weighting. The AC metric is evaluated with the original broadband pulse.

## Photonic-crystal reflector, seed 0 (Fig. 10)

| Formulation | $\eta_{\mathrm r}$ | $\mathcal T_{\mathrm{AC}}$ | $R_{\min}$ | $fa/c_0$ at minimum |
| --- | --- | --- | --- | --- |
| $\max\eta_{\mathrm r}$ | 0.9851 | 28.9199 | 0.0022 | 0.344835 |
| AC penalty | 0.9944 | 1.0193 | 0.9612 | 0.362818 |

The minimum is sampled over $0.26\leq fa/c_0\leq 0.40$ at 48 cells per period.

## Mean values for seeds 29, 92 and 95

| Parameter | Value | $\tau_{\min}$ (fs) | $\eta_{\mathrm r}$ pre | $\mathcal T_{\mathrm{AC}}$ pre | $\eta_{\mathrm r}$ binary | $\mathcal T_{\mathrm{AC}}$ binary |
| --- | --- | --- | --- | --- | --- | --- |
| $\alpha$ | 0 | 10.140 | 0.8090 | 1.5320 | 0.8091 | 1.5245 |
| $\alpha$ | 0.001 | 10.140 | 0.8119 | 1.5140 | 0.8120 | 1.5139 |
| $\alpha$ | 0.01 | 10.140 | 0.8112 | 1.0964 | 0.8112 | 1.0941 |
| $\alpha$ | 0.05 | 10.140 | 0.8040 | 0.7832 | 0.8040 | 0.7815 |
| $\alpha$ | 0.1 | 10.140 | 0.7889 | 0.5878 | 0.7893 | 0.5925 |
| Cutoff | 0.005 | 10.204 | 0.8112 | 1.0960 | 0.8112 | 1.0937 |
| Cutoff | 0.01 | 10.140 | 0.8112 | 1.0964 | 0.8112 | 1.0941 |
| Cutoff | 0.02 | 10.077 | 0.8112 | 1.0970 | 0.8112 | 1.0946 |
| AC bound | 0.8 | 10.140 | 0.7936 | 0.7992 | 0.7939 | 0.8039 |
| AC bound | 1 | 10.140 | 0.8061 | 1.0000 | 0.8061 | 1.0007 |
| AC bound | 1.2 | 10.140 | 0.8093 | 1.1691 | 0.8093 | 1.1690 |

The cutoff refers to the Hilbert envelope of the incident autocorrelation, normalized by its zero-lag value. It is 0.01 in the weight and bound studies. The cutoff study uses $\alpha=0.01$, so one set of three runs is shared.

## Long grating, nominal band

| $\Delta x$ (nm) | Duration (ps) | $R_{\min}$ |
| --- | --- | --- |
| 10 | 6.338 | 0.6393302 |
| 10 | 12.675 | 0.6393372 |
| 10 | 25.351 | 0.6393372 |
| 10 | 50.702 | 0.6393372 |
| 5 | 50.702 | 0.6386030 |
| 2.5 | 50.702 | 0.6383201 |

The same binarized grating optimized for reflected energy is evaluated over the nominal interval from 247.329 to 352.256 THz.

## Mean run time for ten starts

| Formulation | Time (s) |
| --- | --- |
| $\max\eta_{\mathrm r}$ | 119.9 |
| AC penalty | 124.1 |
| AC constraint | 184.2 |

All three methods use 460 MMA updates. The run without an AC term omits AC diagnostics. The times depend on the hardware and implementation.

## Gradient check of the binarized AC-constrained grating, seed 84

| Metric | Relative $L_2$ error |
| --- | --- |
| $\eta_{\mathrm r}$ | 3.31e-05 |
| $\mathcal T_{\mathrm{AC}}$ | 1.28e-04 |

For all 360 components, the one-sided step is +0.001 at zero density and −0.001 at unit density.

## Data and calculation

In `run_metrics.csv`, each row gives one design state. The file includes both states where available. Blank cells indicate quantities that were not recorded or do not apply. The source paths are relative to the data directory. The two fixed 2D reference designs have no seed. The ASW flags identify the 22 starts for which the sampled minimum depends on the record length.

See the [analysis instructions](../analysis/README.md) to regenerate these tables.
