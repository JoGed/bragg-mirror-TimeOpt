# Grating-TimeOpt

This repo provides a finite-difference time-domain (FDTD) framework using
topology optimization (TopOpt), which was used to produce the results presented
in our article "_Spectrally smooth broadband response via autocorrelation-constrained
inverse design_". The data can be found in the output directory. The project was developed in the TopOpt group at DTU as part of the AMSTRAD project.

## What it does:

The tool optimizes 1D dielectric Bragg mirrors for broadband reflection using
the time-domain adjoint method. It maximizes reflected energy and can penalize
delayed ringing through an autocorrelation-based metric, which serves as a way
of smoothing the broadband response.

<p align="center">
  <img src="supplement/propagation.gif" width="760" alt="Field propagation and reflectance of the best design">
</p>

In detail, it maximizes the reflected energy fraction,

$$
\eta_{\mathrm r}
:=
\frac{\int E_{\mathrm r}^2(t)\,\mathrm{d}t}
     {\int E_{\mathrm{inc}}^2(t)\,\mathrm{d}t},
$$

and optionally includes the metric
$\mathcal{T}_{\mathrm{AC}}$ as a constraint or penalty term in the objective,

$$
\mathcal{T}_{\mathrm{AC}}[E_{\mathrm r}; E_{\mathrm{inc}}]
:=
\frac{\mathcal{E}_{\mathrm{AC}}[E_{\mathrm r}]}
     {\mathcal{E}_{\mathrm{AC}}[E_{\mathrm{inc}}]},
$$

with

$$
\mathcal{E}_{\mathrm{AC}}[E]
:=
2\int_{\tau_{\min}}^{\infty}
\left(\frac{\tau}{\tau_{\min}}\right)^2
\left|c_E(\tau)\right|^2\,\mathrm{d}\tau,
$$

where $c_E(\tau)$ is the normalized autocorrelation function. This quantifies
long-lag autocorrelation energy as a measure of delayed ringing and spectral
non-uniformity.


## Installation

After installing [`uv`](https://docs.astral.sh/uv/), the Python environment and
dependencies can be installed with

```bash
uv sync --frozen
```


## Reproducibility

Commands for reproducing and checking the results are provided in
[`REPRODUCING.md`](REPRODUCING.md). The checked paper metrics and the scalar values from every contributing run are provided in [`supplement/paper_metrics.md`](supplement/paper_metrics.md)
and the accompanying CSV files.

## Citation

If you use or extend this tool, please cite the accompanying paper **[To be added when accepted]**:

```bibtex
@misc{joged_grating_2026,
  author       = {Gedeon, Johannes and Christiansen, Rasmus E. and Sigmund, Ole},
  title        = {Spectrally smooth broadband response via autocorrelation-constrained
inverse design},
  year         = {2026},
}
```

## License

The code is distributed under the **GNU General Public License v3.0 only**, the
same license declared by the required `mmapy` optimizer; see
[`LICENSE`](LICENSE).
