# Evaluating the saved results

Download [bragg-mirror-TimeOpt-data.zip](https://doi.org/10.5281/zenodo.25797586)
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

In the ZIP, `output/publication/metrics/` contains the statistics for Figs. 4–5.
The five methods in `comparison/` use matched starts. The energy and AC
constraint runs repeat the two ensembles in Fig. 4. Each comparison run
contains `progress.jsonl` and `optimization_history.png`. The two 2D
optimizations in Fig. 10 use Adam and store their histories in `checkpoint.json`.

For the comparison before binarization, select `variant=pre_threshold` and
`band=measured_fwhm` in
`$DATA/output/publication/comparison/summary/report/all-outcomes.csv`.
The label `park` denotes adaptive spectral weighting. Frequencies are in Hz
for the gratings and $fa/c_0$ for the 2D reflector.

Append `--plots` to the Python command to generate the figures, or
`--only histories` for the five sets of convergence plots. The individual
plots are written to `output/paper/runs/` following the dataset structure.
Matplotlib renders the figures without LaTeX. If Times New Roman
is unavailable, the plots use Matplotlib’s bundled STIX font.

[Running the 1D simulations](../REPRODUCING.md)

**ZIP SHA-256**

`29ff1a3c908de4a07e8783dd4315700e8a1cf2b129266869082de96f11715706`
