"""Recompute the original short-grating results and draw Figs. 2–5 from saved data."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm, to_rgb
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from paper_plot_style import add_paired_violin, apply_paper_style

ALPHAS = (0, 0.001, 0.01, 0.05, 0.1, 0.15, 0.2, 0.5, 0.8, 1)
COHORTS = ("statistics_reflection", "statistics_autocorrelation_constrained")
FIELDS = ("eta_r", "T_AC", "M_nd_percent")
INK, BLUE, RED, YELLOW = "#151515", "#29788f", "#d40300", "#fde725"
METRIC_COLORS = ("#566573", "#35b779")
ETA, TAC = r"$\eta_{\mathrm{r}}$", r"$\mathcal{T}_{\mathrm{AC}}$"
TITLES = (
    r"$\max\,\eta_{\mathrm{r}}$",
    r"$\max\,\eta_{\mathrm{r}},\;\mathcal{T}_{\mathrm{AC}}\leq 1$",
)
SAMPLE = 84
CUTOFF_SAMPLES = 160  # Original 1% reference-envelope cutoff, independent of the MMA stages.


@dataclass
class Design:
    rho: np.ndarray
    metrics: np.ndarray
    binary: np.ndarray
    reflectance: np.ndarray


def filtered_start(seed):
    raw = np.random.default_rng(seed).uniform(size=360)
    kernel = np.maximum(2.001 - abs(np.arange(-2, 3)), 0)
    return np.convolve(raw, kernel, "same") / np.convolve(np.ones_like(raw), kernel, "same")


def ac_tail(trace, start):
    """One side of the normalized, weighted linear autocorrelation. Common factors cancel."""
    length = 1 << (2 * trace.size - 1).bit_length()
    corr = np.fft.irfft(abs(np.fft.rfft(trace, n=length)) ** 2, n=length)[: trace.size]
    weight = np.arange(start, trace.size) / start
    return np.sum((weight * corr[start:] / corr[0]) ** 2)


class Reference:
    """Shared incident trace, native FFT bins and the original plotted source markers."""

    def __init__(self, path):
        with np.load(path / "pre_threshold/reflectance_time.npz", allow_pickle=False) as t:
            self.dt = t["t_fs"][1]
            self.incident = t["incident_signal"]
        if self.incident.shape != (25000,):
            raise ValueError("Expected the original 25,000-sample time record")
        self.tail = ac_tail(self.incident, CUTOFF_SAMPLES)
        self.energy = np.sum(self.incident**2)
        f = np.fft.rfftfreq(self.incident.size, self.dt * 1e-15)[1:] / 1e12
        power = abs(np.fft.rfft(self.incident)[1:]) ** 2
        keep = power >= 0.05 * power.max()
        if not np.all(np.diff(np.flatnonzero(keep)) == 1):
            raise ValueError("The trusted frequency range is not contiguous")
        self.keep = keep
        self.f = f[keep]
        self.power = power[keep]
        self.relative = self.power / self.power.max()
        lo, hi = self.f[self.relative >= 0.5][[0, -1]]
        with np.load(path / "pre_threshold/reflectance_frequency.npz", allow_pickle=False) as z:
            p = json.loads(str(z["metadata_json"]))["plot_data"]
        self.markers = [lo, p["f0"] / 1e12, hi]
        np.testing.assert_allclose(
            [lo, hi], np.array([p["fhm_lo"], p["fhm_hi"]]) / 1e12, rtol=1e-12
        )


def load_design(path, ref, seed, alpha=None):
    """Verify physical density, both metric states, and the plotted native spectrum."""
    with np.load(path / "setup_initial.npz", allow_pickle=False) as z:
        np.testing.assert_allclose(z["rho_full"][150:510], filtered_start(seed), atol=1e-14, rtol=0)
    info = json.loads((path / "summary.json").read_text())
    n = 460 if alpha is None else 2000
    if [s["evaluations_recorded"] for s in info["convergence"]["stages"]] != [160, n - 160]:
        raise ValueError(f"{path}: unexpected MMA stages")
    metrics = []
    for state in ("pre_threshold", "thresholded"):
        saved = info["evaluations"][state]
        start = saved["autocorrelation"]["tau_min_fs"] / ref.dt
        np.testing.assert_allclose(start, CUTOFF_SAMPLES, atol=1e-12, rtol=0)
        with np.load(path / state / "density.npz", allow_pickle=False) as d:
            rho = d["density"]
            np.testing.assert_allclose(d["x_nm"], 10 + 20 * np.arange(360), atol=1e-10, rtol=0)
        with np.load(path / state / "reflectance_time.npz", allow_pickle=False) as t:
            np.testing.assert_array_equal(t["incident_signal"], ref.incident)
            np.testing.assert_allclose(t["t_fs"], np.arange(ref.incident.size) * ref.dt, rtol=1e-12)
            reflected = t["reflected_signal"]
        if rho.shape != (360,) or reflected.shape != ref.incident.shape:
            raise ValueError(f"{path}: unexpected density or trace length")
        values = np.array(
            [
                np.sum(reflected**2) / ref.energy,
                ac_tail(reflected, CUTOFF_SAMPLES) / ref.tail,
                400 * np.mean(rho * (1 - rho)),
            ]
        )
        if not np.isfinite(values).all():
            raise ValueError(f"{path}: nonfinite metrics")
        np.testing.assert_allclose(
            values, [saved["metrics"][k] for k in FIELDS], rtol=2e-12, atol=2e-13, err_msg=str(path)
        )
        metrics.append(values)
        if state == "pre_threshold":
            physical = rho
            power = abs(np.fft.rfft(reflected)[1:][ref.keep]) ** 2
            curve = power / ref.power
            if alpha is not None:
                obj = (1 - alpha) * values[0] - alpha * values[1]
                np.testing.assert_allclose(
                    obj, saved["metrics"]["objective"], rtol=2e-12, atol=2e-13
                )
        else:
            np.testing.assert_array_equal(rho, physical >= 0.5)
    with np.load(path / "pre_threshold/reflectance_frequency.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["trusted_incident_mask"].astype(bool), ref.keep)
        np.testing.assert_allclose(z["frequency_hz"][ref.keep] / 1e12, ref.f, rtol=1e-12)
        np.testing.assert_allclose(z["reflectance_f"][ref.keep], curve, rtol=2e-12, atol=2e-13)
    return Design(physical, metrics[0], metrics[1], curve)


def read_inputs(root):
    ref = Reference(root / COHORTS[0] / "seed_84")
    report = {
        "figure_3_seed": SAMPLE,
        "native_plot_markers_THz": ref.markers,
        "tau_min_fs": ref.dt * CUTOFF_SAMPLES,
        "cohorts": {},
        "alpha_sweep": [],
    }
    pairs = []
    for j, name in enumerate(COHORTS):
        group = [load_design(root / name / f"seed_{i}", ref, i) for i in range(100)]
        pairs.append(group)
        metrics = np.array([d.metrics for d in group])
        change = np.max(abs(metrics - np.array([d.binary for d in group])), axis=0)
        median = np.median(metrics, axis=0)
        best = int(np.argmax(metrics[:, 0]))
        report["cohorts"][name] = {
            "starts": len(group),
            "medians": dict(zip(FIELDS, median, strict=True)),
            "seed_84": dict(zip(FIELDS, metrics[SAMPLE], strict=True)),
            "highest_eta_r_seed": best,
            "T_AC_at_highest_eta_r": metrics[best, 1],
            "max_abs_change_on_binarization": dict(zip(FIELDS, change, strict=True)),
        }
        published = [
            ("0.8096", "0.04", "3.58e-05", "4.16e-02"),
            ("0.8093", "0.30", "1.92e-03", "3.92e-02"),
        ]
        check = (f"{median[0]:.4f}", f"{median[2]:.2f}", f"{change[0]:.2e}", f"{change[1]:.2e}")
        if check != published[j]:
            raise ValueError(f"{name}: article values differ: {check}")
        if j == 0:
            printed = [round(v, 3) for v in (metrics[SAMPLE, 1], median[1], metrics[best, 1])]
            np.testing.assert_array_equal(printed, [8.628, 1.854, 1.371])
    eta = [report["cohorts"][name]["medians"]["eta_r"] for name in COHORTS]
    report["difference_of_eta_r_medians"] = eta[0] - eta[1]
    np.testing.assert_equal(f"{eta[0] - eta[1]:.0e}", "3e-04")

    sweep = {}
    for alpha in ALPHAS:
        path = root / "penalty_sweep_seed84" / ("alpha_" + str(alpha).replace(".", "p"))
        sweep[alpha] = load_design(path, ref, SAMPLE, alpha)
        with np.load(path / "optimization_history.npz", allow_pickle=False) as h:
            np.testing.assert_array_equal(h["iteration"], np.arange(1, 2001))
            report["alpha_sweep"].append(
                {
                    "alpha": alpha,
                    **dict(zip(FIELDS, sweep[alpha].metrics, strict=True)),
                    "last_10_objective_range": float(np.ptp(h["objective"][-10:])),
                    "last_density_change": float(h["density_change"][-1]),
                }
            )
    if max(sweep, key=lambda a: sweep[a].metrics[0]) != 0.01:
        raise ValueError("Unexpected maximum reflected energy in the seed-84 sweep")
    return ref, pairs, sweep, report


def canvas(width, height):
    # STIX and other substitutes have taller two-line labels than Times.
    if plt.rcParams["font.serif"][0] != "Times New Roman":
        width += 3
        height += 9
    return plt.figure(figsize=(width / 72, height / 72), dpi=144)


def panel(fig, left, top, width, height):
    """Place an axis at measured manuscript coordinates in PDF points from the top left."""
    w, h = fig.get_size_inches() * 72
    ax = fig.add_axes((left / w, 1 - (top + height) / h, width / w, height / h))
    ax.tick_params(pad=2, length=3)
    ax.set_axisbelow(True)
    return ax


def text(fig, x, y, label, size=8, **kwargs):
    w, h = fig.get_size_inches() * 72
    fig.text(x / w, 1 - y / h, label, fontsize=size, va="center", **kwargs)


def box(color):
    return {"boxstyle": "round,pad=0.25", "ec": color, "fc": "white", "lw": 0.85}


def grid(ax):
    ax.grid(color="#d7d0c8", alpha=0.55, lw=0.55)


def save(fig, path):
    fig.savefig(path, dpi=300, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def gaussian(out):
    """Analytic pair of symmetric spectra in units of the carrier frequency."""
    f = np.linspace(0, 2, 4000)
    lag = np.linspace(-18, 18, 4000)  # sigma_0 tau
    threshold = np.sqrt(-2 * np.log(0.01))

    def pair(sigma):
        return sum(np.exp(-0.5 * ((f - center) / sigma) ** 2) for center in (-1, 1))

    base = pair(0.30)
    modified = base - 0.95 * pair(0.03)
    carrier = np.cos(lag / 0.30)
    envelope = np.exp(-0.5 * lag**2)
    subtracted = 0.095 * np.exp(-0.5 * (lag / 10) ** 2)
    curves = (carrier * envelope, carrier * (envelope - subtracted) / (1 - 0.095))
    fig = canvas(252, 224)
    for j, left in enumerate([31.83, 149.30]):
        ax = panel(fig, left, 17.50, 96.29, 68.22)
        title = ("Broad spectrum $S_0$", "Modif. spectrum $S_0-S_d$")[j]
        text(fig, left + 48.14, 8.3, title, ha="center", bbox=box("#555555"))
        ax.plot(f, base / base.max(), c=INK, ls="--" if j else "-", lw=1.2, zorder=3)
        if j:
            ax.plot(f, modified / base.max(), c=RED, lw=1.45)
            ax.fill_between(f, modified / base.max(), base / base.max(), color=RED, alpha=0.12)
            ax.annotate(
                "$S_d$",
                (1, 0.05),
                xytext=(1.08, 0.34),
                color="#8c4f2f",
                fontsize=8,
                arrowprops={"arrowstyle": "-", "lw": 0.7, "color": "#8c4f2f"},
            )
        ax.set(xlim=(0, 2), xticks=[0, 1, 2], yticks=[0, 0.5, 1])
        ax.set_xlabel(r"frequency $f/f_c$", labelpad=2)
        if not j:
            ax.set_ylabel("Spectrum")
        grid(ax)
        ac = panel(fig, left, 132.54, 96.29, 68.22)
        text(
            fig,
            left + 48.14,
            123.6,
            (r"$C_0(\tau)/C_0(0)$", r"$C(\tau)/C(0)$")[j],
            ha="center",
            bbox=box("#555555"),
        )
        for sign in (-1, 1):
            ac.axvspan(sign * threshold, sign * 18, fc="#e7d4c3", alpha=0.42)
            ac.axvline(sign * threshold, ls=":", lw=0.8, color="#8c4f2f")
        ac.axhline(0, color=INK, lw=0.7)
        ac.plot(lag, curves[j], c=INK, lw=1.05)
        ac.text(
            0.02,
            0.87,
            r"$e^{-\frac{1}{2}\sigma_0^2\tau^2}\!<\!10^{-2}$",
            fontsize=7,
            transform=ac.transAxes,
            va="top",
            color="#8c4f2f",
        )
        ac.set(xlim=(-18, 18), xticks=[-10, 0, 10], yticks=[-0.5, 0, 0.5, 1])
        ac.set_xlabel(r"lag $\sigma_0\tau$", labelpad=2)
        if not j:
            ac.set_ylabel("AC (norm.)")
        grid(ac)
    save(fig, out / "gaussian.pdf")


def density(ax, rho, *, label=True):
    ax.imshow(
        rho[None, :],
        interpolation="nearest",
        extent=(0, 7.2, 0, 1),
        cmap="gray_r",
        aspect="auto",
        vmin=0,
        vmax=1,
    )
    ax.set(yticks=[], xticks=[0, 2, 4, 6])
    ax.tick_params(labelbottom=label)
    if label:
        ax.set_xlabel(r"$x$ ($\mu$m)", labelpad=1.5)


def scale(fig, x, y, h):
    ax = panel(fig, x, y, 5.3, h)
    ax.imshow(np.linspace(1, 0, 256)[:, None], extent=(0, 1, 0, 1), aspect="auto", cmap="gray_r")
    ax.set(xticks=[], yticks=[0, 1])
    ax.tick_params(length=0)
    ax.set_ylabel(r"$\rho$", labelpad=1.5)


def setup(path, seed):
    fig = canvas(243, 69)
    ax = panel(fig, 27.33, 12.6, 215.1, 32.65)
    density(ax, filtered_start(seed))
    ax.set(xlim=(-3, 8.95), xticks=range(-2, 9, 2))
    ax.tick_params(direction="out")
    scale(fig, 14, 12.6, 32.65)
    text(
        fig,
        139,
        5.2,
        r"$\varepsilon(\rho)=(1-\rho)\varepsilon_{\mathrm{b}}+\rho\,\varepsilon_{\mathrm{d}}$",
        size=9,
        ha="center",
    )
    ax.text(3.6, 0.5, "Design Region", ha="center", va="center", fontsize=8, bbox=box("#555555"))
    # The pulse sketches the direction of propagation. It is not a field snapshot.
    u = np.linspace(-3.7, 3.7, 1000)
    pulse = np.sinc(u) * (1 + np.cos(np.pi * u / 6)) / 2 * np.cos(2 * np.pi * u)
    xy = np.column_stack((-1.6 + 0.3 * u, 0.42 + 0.45 * pulse))
    fade = np.clip(1 + u[:-1] / 3.7, 0, 1)[:, None]
    colors = 1 - fade * (1 - np.asarray(to_rgb(RED)))
    ax.add_collection(
        LineCollection(np.stack((xy[:-1], xy[1:]), axis=1), colors=colors, lw=1.0, capstyle="round")
    )
    ax.annotate(
        "",
        (-0.12, 0.42),
        xytext=(-0.58, 0.42),
        arrowprops={"arrowstyle": "-|>", "color": RED, "lw": 1},
    )
    save(fig, path)


def spectra(ax, ref, *, compact=False):
    for f in ref.markers:
        ax.axvline(f, color="#555555", ls="-.", lw=0.8, zorder=1)
    (line,) = ax.plot(
        ref.f, ref.relative, color=RED, ls="--", lw=0.9, label="inc. spectrum", zorder=5
    )
    ax.set(
        xlim=ref.f[[0, -1]],
        ylim=(0, 1.05),
        yticks=(0, 0.5, 1),
        xticks=[250, 300, 350] if compact else [260, 280, 300, 320, 340],
    )
    grid(ax)
    return line


def legend(ax, handles, **kw):
    ax.legend(
        handles=handles,
        loc="lower center",
        handlelength=1.3,
        borderaxespad=0.25,
        borderpad=0.3,
        columnspacing=0.8,
        handletextpad=0.4,
        labelspacing=0.3,
        framealpha=0.92,
        **kw,
    )


def example(out, ref, groups):
    fig = canvas(243, 162)
    text(fig, 1, 8, "(a)", size=9, fontweight="bold")
    scale(fig, 14.28, 26.75, 17.78)
    spectrum = panel(fig, 27.57, 75.96, 215.03, 62.98)
    incident = spectra(spectrum, ref)
    handles = []
    for group, left, color, title in zip(groups, (27.57, 141.17), (INK, BLUE), TITLES, strict=True):
        design = group[SAMPLE]
        density(panel(fig, left, 26.75, 101.43, 17.78), design.rho)
        text(fig, left + 50.72, 7, title, ha="center", bbox=box(color))
        text(
            fig,
            left + 50.72,
            20.5,
            f"{ETA} = {design.metrics[0]:.3f},  {TAC} = {design.metrics[1]:.3f}",
            ha="center",
        )
        handles += spectrum.plot(ref.f, design.reflectance, c=color, lw=1.3, label=title)
    spectrum.set_ylabel("$R(f)$", labelpad=1.5)
    spectrum.set_xlabel("frequency (THz)", labelpad=1.5)
    legend(spectrum, [*handles, incident], ncol=2, bbox_to_anchor=(0.635, 0))
    save(fig, out / "statistics_top.pdf")


def metric_legend(fig, x):
    width, height = fig.get_size_inches() * 72
    colors = METRIC_COLORS
    seeds = tuple(Line2D([], [], marker="o", ms=4, color=c, alpha=0.55, ls="") for c in colors)
    best = Line2D([], [], marker="o", ms=5, mfc=YELLOW, mec=INK, ls="")
    mean, median = [
        tuple(Line2D([], [], color=c, ls=ls, lw=0.9) for c in colors) for ls in ("-", "--")
    ]
    fig.legend(
        [seeds, mean, best, median],
        ["seeds", "mean", "best", "median"],
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
        ncol=2,
        loc="center",
        bbox_to_anchor=(x / width, 1 - 183 / height),
        fontsize=8,
        handlelength=1.8,
        columnspacing=0.85,
        handletextpad=0.4,
        labelspacing=0.35,
    )


def distributions(out, ref, groups):
    fig = canvas(247, 288)
    text(fig, 2, 7, "(b.1)", size=9, fontweight="bold")
    text(fig, 2, 174, "(b.2)", size=9, fontweight="bold")
    text(fig, 8, 236, "Time metrics", size=10, rotation=90, ha="center")
    fig.add_artist(Line2D([137.15 / 247] * 2, [0.03, 0.96], color=INK, lw=0.6, ls=":"))
    upper = 1.05 * max(d.metrics[1] for group in groups for d in group)
    for col, group in enumerate(groups):
        left = (27.594, 142.895)[col]
        color = (INK, BLUE)[col]
        text(fig, left + 51.85, 7, TITLES[col], ha="center", bbox=box(color))
        values = np.array([d.metrics for d in group])
        curves = np.array([d.reflectance for d in group])
        best = int(np.argmax(values[:, 0]))
        overlay = panel(fig, left, 20.211, 103.703, 55.907)
        quantile = panel(fig, left, 87.883, 103.703, 55.902)
        for ax in [overlay, quantile]:
            spectra(ax, ref, compact=True)
            ax.tick_params(labelleft=not col, labelbottom=ax is quantile)
            if not col:
                ax.set_ylabel("$R(f)$", labelpad=1.5)
        for k in np.argsort(values[:, 0]):
            overlay.plot(ref.f, curves[k], color=color, alpha=0.24, lw=0.32)
        (line,) = overlay.plot(ref.f, curves[best], c=YELLOW, lw=1.5, zorder=4)
        line.set_path_effects([effects.Stroke(linewidth=2.3, foreground=INK), effects.Normal()])
        legend(
            overlay,
            [
                Line2D([], [], c=color, lw=0.4, label="Opt. spectra"),
                Line2D([], [], c=YELLOW, lw=1.5, label="best"),
            ],
            fontsize=7.5,
            bbox_to_anchor=((0.665 if col == 0 else 0.5), 0),
        )
        q25, q50, q75 = np.quantile(curves, [0.25, 0.5, 0.75], axis=0)
        band = quantile.fill_between(
            ref.f, q25, q75, lw=0, color=color, alpha=0.28, label=r"$Q_{25}$–$Q_{75}$"
        )
        (line,) = quantile.plot(ref.f, q50, c=color, lw=1.1, label=r"median ($Q_{50}$)")
        quantile.set_xlabel("frequency (THz)", labelpad=1.5)
        legend(quantile, [line, band], fontsize=7.5)
        metric_legend(fig, left + 57)
        for j, metric_color in enumerate(METRIC_COLORS):
            ax = panel(fig, left + (10.535, 62.93)[j], 201.30, 40.77, 69.15)
            vals = values[:, j]
            add_paired_violin(ax, vals, 1, metric_color)
            ax.scatter(np.ones_like(vals), vals, s=10, color=metric_color, alpha=0.35, lw=0)
            ax.scatter([1], [vals[best]], s=24, facecolor=YELLOW, edgecolor=INK, lw=0.55, zorder=5)
            ax.set(
                xlim=(0.7, 1.3),
                ylim=((0.70, 0.85), (0, upper))[j],
                xticks=[1],
                xticklabels=["seeds\n$n=100$"],
                yticks=([0.7, 0.75, 0.8, 0.85], range(0, 11, 2))[j],
            )
            ax.tick_params(axis="y", labelsize=5)
            ax.text(
                0.53,
                (0.25 if not col else 0.15) if not j else 0.58,
                (ETA, TAC)[j],
                fontsize=10,
                ha="center",
                transform=ax.transAxes,
            )
            if col and j:
                ax.axhline(1, lw=0.7, c="#555555", ls="--")
                ax.text(0.94, 0.12, TAC + "=1", fontsize=5, ha="right", transform=ax.transAxes)
            ax.grid(axis="y", color="#d7d0c8", alpha=0.55, lw=0.55)
    save(fig, out / "statistics_bottom.pdf")


def pareto(out, ref, sweep):
    fig = canvas(242, 347)
    for y, part in zip((8, 166, 258), ("(a)", "(b)", "(c)"), strict=True):
        text(fig, 1, y, part, size=9, fontweight="bold")
    colors = LinearSegmentedColormap.from_list(
        "penalty", ["#113640", BLUE, "#21918c", "#35b779", "#bade27"]
    )
    norm = LogNorm(0.001, 1)
    fill = {a: colors(norm(a)) if a else INK for a in sweep}
    eta, tac, nd = np.array([d.metrics for d in sweep.values()]).T
    ax = panel(fig, 28.28, 8.67, 179.38, 131.68)
    ax.set(xscale="log", xlim=(0.103, 12.6), ylim=(0.33, 0.852), yticks=np.arange(0.4, 0.81, 0.1))
    ax.set_xlabel(TAC, labelpad=1.5)
    ax.set_ylabel(ETA, labelpad=1.5)
    ax.axvspan(1, 13, facecolor=YELLOW, alpha=0.08)
    ax.axvline(1, c="#8c4f2f", ls="--", lw=0.8)
    ax.text(4.5, 0.53, TAC + " > 1", color="#8c4f2f", fontsize=8)
    grid(ax)
    ax.plot(tac, eta, lw=0.8, c="#8a8a8a")
    ax.scatter(tac, eta, s=48, facecolor=list(fill.values()), ec=INK, lw=0.65, zorder=3)
    for a in (0, 0.001, 0.01, 0.1, 1):
        eff, score, _ = sweep[a].metrics
        offset = (8, -1) if a == 1 else (0, -8)
        ax.annotate(
            str(a),
            (score, eff),
            xytext=offset,
            textcoords="offset points",
            fontsize=8,
            color="#555555",
            ha="center",
            va="center",
        )
    inset = panel(fig, 70.7, 50.35, 89.69, 65.84)
    inset.patch.set_alpha(0.65)
    inset.plot(tac, nd, c="#8a8a8a", lw=0.6)
    inset.scatter(tac, nd, s=12, c=list(fill.values()), ec="none", zorder=3)
    inset.axvline(1, c="#8c4f2f", ls="--", lw=0.7)
    inset.set(xscale="log", xlim=(0.103, 12.6), ylim=(-5, 58), yticks=(0, 25, 50))
    inset.set_xlabel(TAC, fontsize=8, labelpad=0)
    inset.set_ylabel(r"$M_{\mathrm{nd}}$ (%)", fontsize=8, labelpad=0.5)
    inset.tick_params(labelsize=6, pad=1)
    grid(inset)
    cax = panel(fig, 212.96, 8.67, 10.33, 131.68)
    fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=colors),
        cax=cax,
        ticks=[0.001, 0.01, 0.1, 1],
        format=lambda v, _: "1" if v == 1 else rf"$10^{{{int(np.log10(v))}}}$",
    )
    cax.tick_params(labelsize=7, length=2.3)
    text(fig, 218.12, 4, r"$\alpha$", size=9, ha="center")
    scale(fig, 15.47, 175.92, 53.34)
    spectrum = panel(fig, 28.28, 261, 207.38, 63.01)
    incident = spectra(spectrum, ref)
    lines = []
    for row, a in enumerate((0, 0.01, 1)):
        top = 176.06 + row * 19.35
        density(panel(fig, 28.64, top, 166.18, 14.64), sweep[a].rho, label=row == 2)
        text(fig, 215.5, top + 7.32, rf"$\alpha={a}$", ha="center", bbox=box(fill[a]))
        lines += spectrum.plot(ref.f, sweep[a].reflectance, lw=1.3, color=fill[a])
    spectrum.set_ylabel("$R(f)$", labelpad=1.5)
    spectrum.set_xlabel("frequency (THz)", labelpad=1.5)
    spectrum.legend(
        [tuple(lines), incident],
        [r"$\alpha\uparrow$", "inc. spectrum"],
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
        loc="lower center",
        bbox_to_anchor=(0.555, 0),
        ncol=2,
        borderpad=0.3,
        borderaxespad=0.3,
        handlelength=1.8,
        handletextpad=0.4,
        columnspacing=0.9,
    )
    save(fig, out / "pareto.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-dir", type=Path, help="Root of the extracted dataset")
    source.add_argument("--publication-root", type=Path, help="Original output/publication folder")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--verify-only", action="store_true", help="Write only the numerical report"
    )
    args = parser.parse_args()
    root = args.publication_root or args.data_dir / "output/publication"
    out = args.output_dir.resolve()
    if out.is_relative_to((args.data_dir or root).resolve()):
        parser.error("Choose an output directory outside the dataset")
    ref, pairs, sweep, report = read_inputs(root)
    out.mkdir(parents=True, exist_ok=True)
    if not args.verify_only:
        style = apply_paper_style()
        report["text_font"] = style["text_font"]
        gaussian(out)
        setup(out / f"setup-matched-seed{SAMPLE}.pdf", SAMPLE)
        example(out, ref, pairs)
        distributions(out, ref, pairs)
        pareto(out, ref, sweep)
    (out / "original-values.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Verified 100 paired starts and 10 penalty weights in both density states.")


if __name__ == "__main__":
    main()
