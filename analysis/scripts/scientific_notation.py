"""Presentation notation matching the supplied manuscript; no numerical code."""

import re

ETA = r"$\eta_{\mathrm{r}}$"
TAC = r"$\mathcal{T}_{\mathrm{AC}}$"
MAX_ETA = r"$\max\,\eta_{\mathrm{r}}$"
WITH_AC_PENALTY = r"+$\mathcal{T}_{\mathrm{AC}}$ pen."
WITH_AC_CONSTRAINT = r"+$\mathcal{T}_{\mathrm{AC}}$ constr."
AC_PENALTY = r"$\max\,\eta_{\mathrm{r}}+\mathcal{T}_{\mathrm{AC}}$ pen."
AC_CONSTRAINT = r"$\max\,\eta_{\mathrm{r}}+\mathcal{T}_{\mathrm{AC}}$ constr."


def symbols(text):
    """Canonicalize display symbols, leaving machine-readable metric keys alone."""
    text = text.replace("Park-inspired", "ASW").replace("Park\ninspired", "Adaptive\nweighting")
    text = text.replace(r"\eta_R", r"\eta_{\mathrm{r}}")
    text = re.sub(r"\\eta_r\b", lambda _: r"\eta_{\mathrm{r}}", text)
    return re.sub(
        r"(?:\\mathcal\s*(?:\{T\}|T)|T)_\{(?:\\mathrm\{AC\}|\\rm\s*AC)\}",
        lambda _: r"\mathcal{T}_{\mathrm{AC}}",
        text,
    )


def normalize_figure(figure):
    """Apply notation to existing text artists without changing any plotted data."""
    from matplotlib.text import Text

    for artist in figure.findobj(Text):
        artist.set_text(symbols(artist.get_text()))
