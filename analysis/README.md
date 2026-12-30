# Evaluating the saved results

Download [bragg-mirror-TimeOpt-data-v2.zip](https://doi.org/10.5281/zenodo.21808738)
and extract it into a separate directory. In `analysis/`, run the following commands with [uv](https://docs.astral.sh/uv/).

```bash
export DATA=/absolute/path/to/extracted-data
(cd "$DATA" && sha256sum --quiet -c SHA256SUMS)
uv sync --frozen --python 3.12
uv run --no-sync python reproduce.py --data-dir "$DATA" --output-dir ../output/paper
```

The [tables](../supplement/paper_metrics.pdf) and individual results are
in `output/paper/metrics/`. To typeset the tables, run
`tectonic ../output/paper/metrics/paper_metrics.tex`.

For the comparison before binarization, select `variant=pre_threshold`
and `band=measured_fwhm` in
`$DATA/bragg-gratings/comparison/summary/report/all-outcomes.csv`.
The label `park` denotes
adaptive spectral weighting. Frequencies are in Hz for the gratings and
$fa/c_0$ for the 2D reflector.

Optional figures (`--plots`) require Times New Roman, Nimbus Roman or
Liberation Serif. In WSL, set `export AC_FONT_DIR=/mnt/c/Windows/Fonts` if needed.

[Running the 1D simulations](../REPRODUCING.md)

**ZIP SHA-256**

`6e297a1488af7b2efbfd8a70d7b74ded69fed3f8e9cf7d08c2969b33b75ff9c3`
