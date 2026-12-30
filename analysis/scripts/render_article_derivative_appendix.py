"""Plot helpers used in the TAP revision, extracted verbatim from render_article_derivative_appendix.py."""

from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D

ETA_COLOR = "#566573"

AC_COLOR = "#35b779"

BEST_COLOR = "#fde725"


class MetricLegendKey:
    def __init__(self, kind):
        self.kind = kind


class MetricLegendHandler(HandlerBase):
    """Pair gray/green samples and summary lines as in original Fig. 4(b.2)."""

    def create_artists(self, legend, key, xd, yd, width, height, fontsize, trans):
        artists = []
        for j, color in enumerate((ETA_COLOR, AC_COLOR)):
            if key.kind == "seeds":
                line = Line2D(
                    [width * (0.4 + 0.2 * j) - xd],
                    [0.5 * height - yd],
                    ls="none",
                    marker="o",
                    color=color,
                    alpha=0.5,
                    markersize=4,
                )
            else:
                y = height * (0.3 + 0.4 * j) - yd
                line = Line2D(
                    [-xd, width - xd],
                    [y, y],
                    color=color,
                    lw=1.0 if key.kind == "mean" else 0.8,
                    ls="-" if key.kind == "mean" else "--",
                )
            line.set_transform(trans)
            artists.append(line)
        return artists
