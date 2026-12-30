# Evaluating the simulation and optimization results

[Download or clone the code](../README.md#installation) and install
[`uv`](https://docs.astral.sh/uv/getting-started/installation/).
The analysis uses its own Python environment.

Download `bragg-mirror-TimeOpt-data-v2.zip` from
[Zenodo](https://doi.org/10.5281/zenodo.21808738).
The ZIP file has a size of 14,406,710,070 bytes and the SHA-256 checksum
`ebe19a1bf40ec69c14586a23d5dbd203cce28e46959582e9b14110c8fa0e7bfc`.

Extract the data into a separate folder. Open a terminal in the
`analysis` folder of the code and set `DATA` to the extracted folder
containing `SHA256SUMS`.

```bash
export DATA=/absolute/path/to/extracted-data
uv sync --frozen --python 3.12
uv run --no-sync python reproduce.py --data-dir "$DATA" --output-dir ../output/paper
```

## Metric tables

The command above generates the tables in `../output/paper/metrics/`.
[`paper_metrics.csv`](../supplement/paper_metrics.csv) contains the scalar
results at full precision and the values displayed in the
[PDF](../supplement/paper_metrics.pdf) and [Markdown](../supplement/paper_metrics.md)
tables. [`run_metrics.csv`](../supplement/run_metrics.csv) gives the individual
evaluations, the source files and their SHA-256 checksums. The paths in
this table are relative to the extracted data directory.

To typeset the tables, run the following command with
[Tectonic](https://tectonic-typesetting.github.io/).

```bash
tectonic ../output/paper/metrics/paper_metrics.tex
```

## Bragg gratings

The scalar results and the values calculated from the reflectance spectra
for the two 100-seed ensembles in Fig. 4 are written to
`original-analysis/scalars.csv` and `original-analysis/spectral_metrics.csv`.
`original-values/original-values.json` includes the ten penalty weights
used in Fig. 5. Figs. 3, 4(a) and 5 use the same filtered initial density
(seed 84). With `--plots`, the script writes the illustration in Fig. 3 to
`fig2-5/setup-matched-seed84.pdf`.

The parameters of the fitted grating in Fig. 6 and the results for the
optimized and reconstructed gratings are written to
`fig6-values/long-grating-values.json`. The fitted binary grating is
checked against the saved design on the refined mesh. The corresponding
comparison of the two runs is provided in
`bragg-gratings/long/metrics/reuse-verification.json` in the dataset.

The results for the five formulations are written to `comparison/`.
`endpoints.csv` contains the results of the individual runs,
`means.csv` and `medians.csv` the corresponding ensemble statistics.
The comparison in Fig. S1 uses four of these formulations. The results
for the AC constraint are included separately in the tables.

Use `pre_threshold` and `thresholded` for the results before and after
binarization, respectively. The interval `measured_fwhm` is determined
from the incident power spectrum. Over this interval, the sampled minimum
reflectance increases in 59 of the 100 pairs in Fig. 4. Over the wider
`nominal` interval it increases in 78 pairs. The time discretization
study for the long grating uses the latter interval.

The reflected energy fraction and the AC metric use the full time record.
For adaptive spectral weighting (`park` in the data), the reflected
energy is recovered from the ratio of the unnormalized and normalized
autocorrelation tail sums. The other four formulations use the saved
time traces. The terminal values in the tables retain the precision
of the stored results after verification.

`histories.csv` and `mean-histories.csv` contain the broadband values
at each iteration. For adaptive spectral weighting these entries are
left blank when the broadband response was not evaluated. The original
record-length checks flag 22 starts for which the sampled minimum is
sensitive to the frequency discretization.

The five ensembles use the same starting densities as the original
two ensembles. The runs were performed separately. Small differences
in the continuous designs are reported in `evidence/evidence.json`.
This file also contains the results of the sensitivity, gradient and
timing checks.

## Photonic-crystal reflector

The results for the 2D example in Fig. 10 are calculated from the recorded
fields and spectra for seed 0. The reflected field is obtained by subtracting
the empty-domain field from the transverse average at the reflection line.
The results are written to `evidence/evidence.json`.

## Individual examples

To evaluate only the long grating, for example, run

```bash
uv run --no-sync python reproduce.py --data-dir "$DATA" --output-dir ../output/paper --only fig6-values
```

The other options are `original-analysis`, `original-values`, `comparison`,
`evidence` and `metrics`. To generate plots as well, add `--plots`. The plotting
scripts use Times New Roman, Nimbus Roman or Liberation Serif. Fig. 1 is
an adapted illustration from the reference cited in the paper.

The commands for running the 1D simulations are given in
[`REPRODUCING.md`](../REPRODUCING.md).
