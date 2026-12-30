# 🪞 bragg-mirror-TimeOpt

<p align="center">
  <a href="#what-it-does">What it does</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#reproducibility">Reproducibility</a> ·
  <a href="#citation">Citation</a> ·
  <a href="#license">License</a>
</p>

This repo provides a 1D finite-difference time-domain (FDTD) framework using
topology optimization (TopOpt), which was used to produce the results presented
in our article "_Spectrally smooth broadband response via autocorrelation-constrained
inverse design_". The project was developed in the TopOpt group at DTU as part
of the Villum Investigator Project AMSTRAD (VIL54487).

<p align="center">
  <a href="supplement/propagation.gif"><img src="supplement/propagation.gif" width="572" alt="Pulse propagation through the optimized Bragg grating and the corresponding reflectance spectrum"></a><br>
  <sub>Pulse propagation through the optimized Bragg grating and the corresponding reflectance spectrum.</sub>
</p>

<a id="what-it-does"></a>

## 🔬 What it does

The tool optimizes **1D dielectric Bragg mirrors** for broadband reflection using
the time-domain adjoint method. It maximizes reflected energy and can penalize
delayed ringing through an **autocorrelation-based metric**, which serves as a way
of smoothing the broadband response. The code also includes a penalty on
the frequency derivative of the reflectance and an adaptive spectral weighting
strategy inspired by [Park et al.](https://doi.org/10.1016/j.isci.2025.112739).

In detail, it maximizes the reflected energy fraction,

```math
\eta_{\mathrm r}
:=
\frac{\int E_{\mathrm r}^2(t)\,\mathrm{d}t}
     {\int E_{\mathrm{inc}}^2(t)\,\mathrm{d}t},
```

where $s(t)=E_{\mathrm r}(t)$ is the reflected electric field and
$s_0(t)=E_{\mathrm{inc}}(t)$ is the incident electric field.

The autocorrelation metric

```math
\mathcal{T}_{\mathrm{AC}}[s;s_0]
:=
\frac{\mathcal{E}_{\mathrm{AC}}[s]}
     {\mathcal{E}_{\mathrm{AC}}[s_0]}
```

can be included as a constraint or as a penalty term in the objective.
Here, the weighted long-lag autocorrelation energy of a signal $s(t)$ is

```math
\mathcal{E}_{\mathrm{AC}}[s]
:=
2\int_{\tau_{\min}}^{\infty}
\left(\frac{\tau}{\tau_{\min}}\right)^2
\left|c_s(\tau)\right|^2\,\mathrm{d}\tau,
```

where $c_s(\tau)$ is the normalized autocorrelation of $s(t)$ and
$\tau_{\min}$ is the reference delay determined from the incident pulse.

<a id="installation"></a>

## 💻 Installation

Download the [source code as a ZIP file](https://github.com/JoGed/bragg-mirror-TimeOpt/archive/refs/heads/main.zip)
(**Code → Download ZIP**), extract it and open a terminal in the
`bragg-mirror-TimeOpt-main` folder.

Alternatively, clone the repository with Git and enter the project folder.

```bash
git clone https://github.com/JoGed/bragg-mirror-TimeOpt.git
cd bragg-mirror-TimeOpt
```

After installing [`uv`](https://docs.astral.sh/uv/getting-started/installation/),
run the following command in the project folder to set up the Python
environment and install the dependencies.

```bash
uv sync --frozen
```

We tested these steps on Ubuntu under the Windows Subsystem for Linux (WSL).
On Windows, run the commands in WSL because the code uses Python’s Unix-only
[`resource` module](https://docs.python.org/3/library/resource.html) to record memory usage.

To evaluate the saved results, including the 2D reflector data from a
separate solver, follow the [analysis instructions](analysis/README.md).

<a id="reproducibility"></a>

## 📊 Reproducibility

Commands for reproducing and checking the results are provided in
[`REPRODUCING.md`](REPRODUCING.md). The scalar results are provided as
[PDF](supplement/paper_metrics.pdf) and [Markdown](supplement/paper_metrics.md)
tables, together with the [summary](supplement/paper_metrics.csv) and
[results of the individual runs](supplement/run_metrics.csv) in CSV format.

The canonical simulation and optimization results can be downloaded from
[Zenodo](https://doi.org/10.5281/zenodo.21808738).

<a id="citation"></a>

## 📖 Citation

> J. Gedeon, R. E. Christiansen and O. Sigmund, “Spectrally smooth broadband
> response via autocorrelation-constrained inverse design.”

<a id="license"></a>

## ⚖️ License

The code is distributed under the **GNU General Public License v3.0 only**
([LICENSE](LICENSE)). The data on Zenodo are licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
