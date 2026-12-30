# Grating-TimeOpt

This repo provides a finite-difference time-domain (FDTD) framework using
topology optimization (TopOpt), which was used to produce the 1D results presented
in our article "_Spectrally smooth broadband response via autocorrelation-constrained
inverse design_". The project was developed in the TopOpt group at DTU as part
of the Villum Investigator Project AMSTRAD (VIL54487).

## What it does

The tool optimizes 1D dielectric Bragg mirrors for broadband reflection using
the time-domain adjoint method. It maximizes reflected energy and can penalize
delayed ringing through an autocorrelation-based metric, which serves as a way
of smoothing the broadband response. The code also includes a penalty on
the frequency derivative of the reflectance and an adaptive spectral weighting
strategy inspired by [Park et al.](https://doi.org/10.1016/j.isci.2025.112739).

<p align="center">
  <img src="supplement/propagation.gif" width="600" alt="Field propagation and reflectance of the best design">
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
[`REPRODUCING.md`](REPRODUCING.md). The scalar results for the original
grating examples are provided in [`supplement/paper_metrics.md`](supplement/paper_metrics.md)
and the accompanying CSV files.

The canonical simulation and optimization results can be downloaded from
[Zenodo](https://doi.org/10.5281/zenodo.21808738).

## Citation

J. Gedeon, R. E. Christiansen and O. Sigmund, “Spectrally smooth broadband
response via autocorrelation-constrained inverse design.”


## License

The code is distributed under the **GNU General Public License v3.0 only**, the
same license declared by the required `mmapy` optimizer. See [`LICENSE`](LICENSE).
