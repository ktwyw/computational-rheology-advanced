"""Publication-ready Matplotlib styling & scientific annotation helpers.

Follows the design conventions of ``ktwyw/publication-figures`` paired with
layered fluid-mechanical / rheological field visualization best practices:
- Okabe-Ito colorblind-safe categorical palette + neutral ink hierarchy
- Clean despined axes, outward ticks, frameless legends, 300 DPI export
- ``panel_label`` using physical point offsets (``ScaledTranslation``)
- ``slope_triangle`` for log-log scaling laws and convergence rates
- ``add_field_colorbar`` using aspect-locked ``inset_axes`` for 2D flow fields
"""

from __future__ import annotations

from cycler import cycler
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter
from matplotlib.transforms import ScaledTranslation
import numpy as np

# Neutral ink hierarchy (from ktwyw/publication-figures manuscript.py)
INK = "#272727"
GREY_DARK = "#4D4D4D"
GREY = "#767676"
GREY_LIGHT = "#CFCECE"

# Okabe-Ito colorblind-safe palette
OKABE_ITO = {
    "blue": "#0072B2",
    "red": "#D55E00",       # Vermillion
    "green": "#009E73",
    "purple": "#CC79A7",
    "orange": "#E69F00",
    "cyan": "#56B4E9",      # Sky blue
    "yellow": "#F0E442",
    "black": INK,
    "grey": GREY,
    "grey_light": GREY_LIGHT,
}


def set_plot_style() -> None:
    """Apply crisp publication-ready Matplotlib defaults (after ktwyw/publication-figures)."""
    palette = [
        OKABE_ITO["blue"],
        OKABE_ITO["red"],
        OKABE_ITO["green"],
        OKABE_ITO["purple"],
        OKABE_ITO["orange"],
        OKABE_ITO["cyan"],
        OKABE_ITO["black"],
    ]
    plt.rcParams.update(
        {
            # Typography
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "font.size": 9.5,
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "axes.titlepad": 6.0,
            "axes.labelsize": 9.8,
            "axes.labelpad": 4.0,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.4,
            "legend.title_fontsize": 8.8,
            # Colors & ink
            "axes.prop_cycle": cycler("color", palette),
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            # Spines & subtle background hierarchy
            "axes.linewidth": 0.85,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "axes.axisbelow": True,
            # Lines & markers
            "lines.linewidth": 1.75,
            "lines.markersize": 4.8,
            "lines.markeredgewidth": 0.9,
            "patch.linewidth": 0.8,
            # Ticks
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "xtick.major.width": 0.85,
            "ytick.major.width": 0.85,
            "xtick.minor.size": 2.0,
            "ytick.minor.size": 2.0,
            "xtick.minor.width": 0.6,
            "ytick.minor.width": 0.6,
            # Frameless publication legends
            "legend.frameon": False,
            "legend.handlelength": 1.6,
            "legend.handletextpad": 0.5,
            "legend.labelspacing": 0.32,
            "legend.borderaxespad": 0.3,
            # High-DPI rendering & vector font embedding
            "figure.dpi": 200,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def panel_label(
    ax: plt.Axes,
    letter: str,
    dx_pt: float = -24.0,
    dy_pt: float = 6.0,
    fontsize: float = 10.5,
) -> None:
    """Place a bold lowercase panel label ('a', 'b', ...) at a fixed physical offset."""
    clean = letter.strip("() ")
    offset = ScaledTranslation(dx_pt / 72.0, dy_pt / 72.0, ax.figure.dpi_scale_trans)
    ax.text(
        0.0,
        1.0,
        f"({clean})",
        transform=ax.transAxes + offset,
        fontsize=fontsize,
        fontweight="bold",
        color=INK,
        va="bottom",
        ha="left",
        clip_on=False,
    )


def slope_triangle(
    ax: plt.Axes,
    x0: float,
    y0: float,
    dx_decades: float,
    slope: float,
    label: str | None = None,
    color: str = GREY_DARK,
    fontsize: float = 8.4,
) -> None:
    """Draw a publication log-log scaling right-triangle (after journal_style.py)."""
    x1 = x0 * (10.0**dx_decades)
    y1 = y0 * (10.0 ** (dx_decades * slope))
    ax.plot(
        [x0, x1, x1, x0],
        [y0, y0, y1, y0],
        color=color,
        lw=1.05,
        ls="-",
        zorder=5,
        clip_on=False,
    )
    if label is not None:
        y_mid = np.sqrt(y0 * y1)
        x_pad = 1.12 if dx_decades > 0 else 0.88
        ha = "left" if dx_decades > 0 else "right"
        ax.text(
            x1 * x_pad,
            y_mid,
            label,
            color=color,
            fontsize=fontsize,
            va="center",
            ha=ha,
        )


def plain_log_ticks(axis) -> None:
    """Format moderate-range log axis ticks as plain decimals (0.1, 1, 10)."""
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())


def add_field_colorbar(
    ax: plt.Axes,
    mappable,
    label: str = "",
    location: str = "right",
    size: float = 0.042,
    pad: float = 0.035,
):
    """Attach an aspect-locked inset colorbar to a 2D physical flow-field Axes."""
    if location == "right":
        cax = ax.inset_axes([1.0 + pad, 0.0, size, 1.0])
        cbar = ax.figure.colorbar(mappable, cax=cax, orientation="vertical")
    elif location == "top":
        cax = ax.inset_axes([0.0, 1.0 + pad, 1.0, size])
        cbar = ax.figure.colorbar(mappable, cax=cax, orientation="horizontal")
        cax.xaxis.set_ticks_position("top")
        cax.xaxis.set_label_position("top")
    else:
        cax = ax.inset_axes([0.0, -pad - size, 1.0, size])
        cbar = ax.figure.colorbar(mappable, cax=cax, orientation="horizontal")
    cbar.outline.set_linewidth(0.75)
    cbar.outline.set_edgecolor(INK)
    cbar.ax.tick_params(labelsize=8.0, width=0.75, length=2.8)
    if label:
        cbar.set_label(label, fontsize=8.8, color=INK)
    return cbar


def style_flow_axes(ax: plt.Axes) -> None:
    """Give 2D physical domain plots a crisp full-frame boundary with inward ticks."""
    for spine in ("top", "right", "bottom", "left"):
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_linewidth(0.85)
        ax.spines[spine].set_edgecolor(INK)
    ax.tick_params(direction="in", top=True, right=True)
