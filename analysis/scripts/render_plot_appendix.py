"""Plot helpers used in the TAP revision, extracted verbatim from render_plot_appendix.py."""

import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
import numpy as np
from analyze_publication import measured_fwhm
from matplotlib.colors import LogNorm, Normalize
from matplotlib.patches import Circle
from scientific_notation import AC_PENALTY, MAX_ETA, normalize_figure


def selected_npz(inp, path, keys):
    with np.load(inp.path(path), allow_pickle=False) as d:
        return {k: d[k] for k in keys}


def save(fig, out, name):
    normalize_figure(fig)
    fig.savefig(out / f"{name}.pdf", dpi=300, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(out / f"{name}.svg", dpi=300, metadata={"Date": None})
    fig.savefig(out / f"{name}.png", dpi=220)
    plt.close(fig)


def source_axes(ax, d, limits, style, draw_source=True, *, centre_frequency=0.33):
    f = d["frequency"]
    m = (f >= limits[0] - 0.001) & (f <= limits[1] + 0.001)
    if draw_source:
        ax.plot(
            f[m],
            d["incident_power"][m] / d["incident_power"].max(),
            "--",
            lw=1,
            color=style["incident_color"],
            label="inc. spectrum",
        )
    fwhm = measured_fwhm(f, d["incident_power"])
    for x in [fwhm[0], centre_frequency, fwhm[1]]:
        ax.axvline(x, color=".7", ls=":", lw=0.65, zorder=0)
    ax.set(
        xlim=limits,
        ylim=style["reflectance_limits"],
        xlabel=r"$fa/c_0$",
        ylabel=r"Reflectance $R$",
        xticks=style["two_d_frequency_ticks"],
        yticks=[0, 0.5, 1],
    )
    ax.grid(alpha=0.13)


def plot_fields(inp, base, out, style, *, energy_minimum_dir=None):
    article_pair = energy_minimum_dir is not None
    fields = energy_minimum_dir if article_pair else base / "fields"
    common = inp.npz(fields / "common.npz")
    labels = {"seed0_energy": f"{MAX_ETA} only"} if article_pair else {"initial": "Initial"}
    labels["seed0_ac"] = AC_PENALTY
    cases = {
        name: selected_npz(inp, fields / f"{name}.npz", ["ez_dft", "radii_over_a"])
        for name in labels
    }
    x, y = common["x_over_a"], common["y_over_a"]
    mask = (x >= -1.4) & (x <= 5.4)
    floor = style["field_display_floor"]
    scale = style["field_color_scale"]
    values = {
        name: np.abs(case["ez_dft"][mask]).T / float(common["incident_modal_amplitude"])
        for name, case in cases.items()
    }
    if article_pair:
        vmax = max(float(value.max()) for value in values.values())
    else:
        vmax = inp.json(fields / "plot.json")["display"]["common_vmax"]
    norm = Normalize(vmin=0, vmax=vmax) if scale == "linear" else LogNorm(vmin=floor, vmax=vmax)
    canvas_height = style["field_canvas_height_inches"]
    panel_width = style["field_panel_width_fraction"]
    fig = plt.figure(figsize=(style["column_width_inches"], canvas_height))
    height = style["column_width_inches"] * panel_width * (2 / 6.8) / canvas_height
    axes = [fig.add_axes([0.14, b, panel_width, height]) for b in [0.57, 0.15]]
    frequency_label = f"{float(common['frequency']):.{3 if article_pair else 2}f}"
    for i, (name, title) in enumerate(labels.items()):
        ax = axes[i]
        value = values[name]
        im = ax.pcolormesh(
            x[mask],
            y,
            value if scale == "linear" else np.maximum(value, floor),
            shading="nearest",
            norm=norm,
            cmap=style["field_cmap"],
            rasterized=True,
        )
        for col, row in np.ndindex(5, 2):
            circle = Circle(
                (col, row), cases[name]["radii_over_a"][col, row], fill=False, ec="white", lw=0.55
            )
            circle.set_path_effects([effects.withStroke(linewidth=1.05, foreground="black")])
            ax.add_patch(circle)
        line = ax.axvline(
            float(common["reflection_monitor_x_over_a"]), color="cyan", ls="--", lw=0.8
        )
        line.set_path_effects([effects.withStroke(linewidth=1.2, foreground="black")])
        arrow_y = style["field_arrow_y_over_a"]
        ax.annotate(
            "",
            xy=(-0.55, arrow_y),
            xytext=(-1.3, arrow_y),
            arrowprops={"arrowstyle": "->", "color": "white", "lw": 1.1},
        )
        ax.set(
            xlim=(-1.4, 5.4),
            ylim=(-0.5, 1.5),
            aspect="equal",
            ylabel=r"$y/a$",
            xticks=[0, 2, 4],
            yticks=[0, 1],
        )
        letter = f"({chr(97 + i)})"
        if article_pair:
            top = ax.get_position()
            title_y = top.y1 + 6 / (72 * canvas_height)
            fig.text(0.018, title_y, letter, ha="left", va="center", fontsize=9, fontweight="bold")
            fig.text(top.x0, title_y, title, ha="left", va="center", fontsize=9)
            # Clear the shared colorbar title to the right of the field maps.
            fig.text(
                top.x1 - 10 / (72 * style["column_width_inches"]),
                title_y,
                rf"$fa/c_0={frequency_label}$",
                ha="right",
                va="center",
                fontsize=9,
            )
        else:
            ax.set_title(f"{letter} {title}", loc="left", pad=2)
            annotation = ax.text(
                0.98,
                0.95,
                rf"$fa/c_0={frequency_label}$",
                transform=ax.transAxes,
                ha="right",
                va="top",
                color="white",
                fontsize=8,
            )
            annotation.set_path_effects([effects.withStroke(linewidth=1.2, foreground="black")])
        if i == 0:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel(r"$x/a$", labelpad=1)
    colorbar_bottom = axes[1].get_position().y0
    colorbar_top = axes[0].get_position().y1
    cb = fig.colorbar(
        im,
        cax=fig.add_axes([0.89, colorbar_bottom, 0.035, colorbar_top - colorbar_bottom]),
        orientation="vertical",
    )
    cb.ax.tick_params(labelsize=8, pad=2)
    field_label = (
        r"$|\hat{E}_z|/|\hat{E}_{\mathrm{inc}}|$"
        if article_pair
        else r"$|\widetilde E_z|/|\widetilde E_{\rm inc}|$"
    )
    cb.ax.set_title(field_label, fontsize=9.5, pad=3)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    layout_bounds = [ax.get_tightbbox(renderer) for ax in [*axes, cb.ax]]
    layout_bounds += [text.get_window_extent(renderer) for text in fig.texts]
    if any(
        b.x0 < 0 or b.y0 < 0 or b.x1 > fig.bbox.width or b.y1 > fig.bbox.height
        for b in layout_bounds
    ):
        raise RuntimeError("Field-figure labels extend outside the fixed canvas")
    save(fig, out, "two-d-fields")
    return {
        "frequency": float(common["frequency"]),
        "frequency_annotation": f"fa/c0 = {frequency_label}",
        "colormap": style["field_cmap"],
        "monitor_x_over_a": float(common["reflection_monitor_x_over_a"]),
        "normalization": "matched incident Fourier amplitude at the capture frequency; common limits for both panels",
        "color_scale": scale,
        "vmin": 0 if scale == "linear" else floor,
        "display_floor": None if scale == "linear" else floor,
        "vmax": vmax,
        "raw_data_changed": False,
        "layout": {
            "canvas_inches": [style["column_width_inches"], canvas_height],
            "panel_width_fraction": panel_width,
            "panel_labels": "bold left gutter"
            if article_pair
            else "upper-left titles, inline with design names",
            "colorbar": "shared, vertical, full span of both panels; slash ratio above, 9.5 pt",
        },
    }
