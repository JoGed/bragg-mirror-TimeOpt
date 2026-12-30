"""Original manuscript typography for derived revision figures (no global installs).

Style source: recovered paper_plots.py at 05ba88ceec89848e6df1c05b047ee811cd8653b2.
Times text, Computer Modern math; 9-pt labels and 8-pt ticks/legends at one column.
Locally available proprietary font files are referenced, never redistributed.
"""

import hashlib
import os
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager

# At the final one-column size. Narrow or overlapping spectra use the fine width.
SPECTRAL_LINEWIDTH = 0.75
DIAGNOSTIC_LINEWIDTH = 0.60

# Physical axes of the manuscript's long-grating spectrum (Fig. 6b).
ARTICLE_COLUMN_WIDTH_PT = 252.0
ARTICLE_SPECTRUM_X_PT = (35.23, 250.555)
ARTICLE_SPECTRUM_HEIGHT_PT = 234.1013 - 169.2502

# The burgundy penalty color matches the paired comparison in Fig. S3.
AC_PENALTY_SPECTRUM = {"color": "#9c355b", "linestyle": "-", "linewidth": 1.20, "zorder": 4}
ENERGY_ONLY_SPECTRUM = {"color": ".48", "linestyle": ":", "linewidth": 0.85, "zorder": 3}
INCIDENT_SPECTRUM = {"color": "#d40300", "linestyle": "--", "linewidth": 0.80, "zorder": 5}


def apply_paper_style(font_dir=None, boxed_axes=True):
    font_dir = font_dir or os.environ.get("AC_FONT_DIR")
    directory = Path(font_dir) if font_dir else None
    files = (
        [directory / n for n in ["times.ttf", "timesi.ttf", "timesbd.ttf", "timesbi.ttf"]]
        if directory
        else []
    )
    for path in files:
        if path.is_file():
            font_manager.fontManager.addfont(str(path))
    available = {entry.name for entry in font_manager.fontManager.ttflist}
    family = next(
        (n for n in ["Times New Roman", "Nimbus Roman", "Liberation Serif"] if n in available), None
    )
    if family is None:
        raise RuntimeError(
            "Times-compatible text font missing; provide locally licensed fonts. Refusing silent DejaVu fallback."
        )
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [family],
            "mathtext.fontset": "cm",
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "lines.linewidth": 1.1,
            "axes.spines.top": boxed_axes,
            "axes.spines.right": boxed_axes,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    return {
        "text_font": family,
        "math_font": "Computer Modern",
        "font_files_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()
        },
        "style_source": "paper_plots.py (05ba88c)",
        "source_commit": "05ba88ceec89848e6df1c05b047ee811cd8653b2",
    }


def add_paired_violin(ax, values, position, color):
    """Original violin + seed presentation, adapted to within-seed differences.

    Scott-bandwidth KDE, clipped to the observed extrema, equal maximum widths.
    Solid/dashed lines mark the mean/median; an external fine interval supplies
    the paired-bootstrap CI. A KDE is descriptive, not extra observations.
    """
    import numpy as np

    values = np.asarray(values, dtype=float)
    if np.ptp(values) == 0:
        ax.hlines(values[0], position - 0.22, position + 0.22, color=color, lw=0.8)
        return
    parts = ax.violinplot(
        [values],
        positions=[position],
        widths=0.5,
        points=160,
        bw_method="scott",
        showmeans=True,
        showmedians=True,
        showextrema=False,
    )
    for body in parts["bodies"]:
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_linewidth(0.55)
        body.set_alpha(0.28)
        body.set_zorder(1)
    parts["cmedians"].set_color(color)
    parts["cmedians"].set_linewidth(0.8)
    parts["cmedians"].set_linestyle("--")
    parts["cmeans"].set_color(color)
    parts["cmeans"].set_linewidth(1.0)
