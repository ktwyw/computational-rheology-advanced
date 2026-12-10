"""Publication figure style shared across all notebooks, gallery scripts, and physics animations.

Follows the Computational Rheology Trilogy house visual design (matching Volume I
``computational-rheology-fundamentals`` and Volume II ``computational-rheology-applied``):
boxed four-spine axes (1.0 pt), inward major and minor ticks on all four sides, frameless
legends, constrained layout, and the 14-stop diverging palette adapted from
Josey, S. A. et al., Nature 636, 635-639 (2024), https://doi.org/10.1038/s41586-024-08368-y.

Matplotlib is imported here only (without eagerly importing ``pyplot``), so the core
NumPy + SciPy package imports cleanly in minimal environments.
"""

from __future__ import annotations

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, NullFormatter
from matplotlib.transforms import ScaledTranslation
import numpy as np

from ._validation import as_real_float

__all__ = [
    "JOSEY_RGB",
    "JOSEY_COLORS",
    "JOSEY_CMAP",
    "JOSEY_CMAP_R",
    "COLORS",
    "LINE_CYCLE",
    "PALETTE",
    "OKABE_ITO",
    "INK",
    "GREY_DARK",
    "GREY",
    "GREY_LIGHT",
    "palette",
    "use_style",
    "set_plot_style",
    "panel_label",
    "slope_triangle",
    "plain_log_ticks",
    "add_field_colorbar",
    "style_flow_axes",
]

# Neutral ink hierarchy (Trilogy charcoal ink)
INK = "#1f2933"
GREY_DARK = "#334155"
GREY = "#5b6570"
GREY_LIGHT = "#b8c4cf"

# 14-stop diverging RGB palette adapted from Josey, S. A. et al., Nature 636, 635-639 (2024)
# (cool plum -> deep violet -> indigo -> cobalt -> cerulean -> sky -> pale ice ->
#  pale peach -> apricot -> salmon -> warm coral -> vermilion -> crimson -> deep carmine).
JOSEY_RGB = (
    (128, 46, 128),   # 0  plum
    (89, 51, 115),    # 1  deep violet
    (77, 51, 153),    # 2  indigo
    (77, 102, 179),   # 3  cobalt blue
    (77, 153, 191),   # 4  cerulean
    (153, 204, 230),  # 5  sky blue
    (224, 236, 243),  # 6  pale ice
    (251, 229, 216),  # 7  pale peach
    (251, 204, 180),  # 8  soft apricot
    (245, 170, 137),  # 9  salmon peach
    (228, 128, 102),  # 10 warm coral
    (208, 85, 72),    # 11 vermilion
    (184, 37, 49),    # 12 crimson
    (153, 26, 38),    # 13 deep carmine
)

JOSEY_COLORS = tuple(f"#{r:02x}{g:02x}{b:02x}" for r, g, b in JOSEY_RGB)

JOSEY_CMAP = LinearSegmentedColormap.from_list(
    "josey2024",
    [(r / 255.0, g / 255.0, b / 255.0) for r, g, b in JOSEY_RGB],
    N=256,
)
JOSEY_CMAP_R = JOSEY_CMAP.reversed("josey2024_r")
if "josey2024" not in mpl.colormaps:
    mpl.colormaps.register(JOSEY_CMAP, name="josey2024")
if "josey2024_r" not in mpl.colormaps:
    mpl.colormaps.register(JOSEY_CMAP_R, name="josey2024_r")

COLORS = {
    "plum": JOSEY_COLORS[0],        # #802e80
    "violet": JOSEY_COLORS[1],      # #593373
    "indigo": JOSEY_COLORS[2],      # #4d3399
    "cobalt": JOSEY_COLORS[3],      # #4d66b3
    "cerulean": JOSEY_COLORS[4],    # #4d99bf
    "sky": JOSEY_COLORS[5],         # #99cce6
    "ice": JOSEY_COLORS[6],         # #e0ecf3  (shaded bands / light fills)
    "peach": JOSEY_COLORS[7],       # #fbe5d8  (shaded bands / light fills)
    "apricot": JOSEY_COLORS[8],     # #fbccb4
    "salmon": JOSEY_COLORS[9],      # #f5aa89
    "coral": JOSEY_COLORS[10],      # #e48066
    "vermilion": JOSEY_COLORS[11],  # #d05548
    "crimson": JOSEY_COLORS[12],    # #b82531
    "carmine": JOSEY_COLORS[13],    # #991a26
}

# Default categorical cycle: high-contrast Josey 2024 stops alternating cool and warm
LINE_CYCLE = (
    COLORS["cobalt"],
    COLORS["crimson"],
    COLORS["cerulean"],
    COLORS["coral"],
    COLORS["plum"],
    COLORS["indigo"],
    COLORS["carmine"],
    COLORS["vermilion"],
)

# High-contrast ordered progressions (cool -> warm) for parametric sweeps on white backgrounds
_ORDERED = {
    1: (COLORS["cobalt"],),
    2: (COLORS["cobalt"], COLORS["crimson"]),
    3: (COLORS["indigo"], COLORS["cerulean"], COLORS["crimson"]),
    4: (COLORS["indigo"], COLORS["cerulean"], COLORS["coral"], COLORS["carmine"]),
    5: (COLORS["plum"], COLORS["cobalt"], COLORS["cerulean"], COLORS["coral"], COLORS["carmine"]),
    6: (
        COLORS["plum"],
        COLORS["indigo"],
        COLORS["cerulean"],
        COLORS["salmon"],
        COLORS["vermilion"],
        COLORS["carmine"],
    ),
}

# Semantic colour mapping backed by Josey et al. (2024) stops (Trilogy standard)
PALETTE = {
    "blue": COLORS["cobalt"],       # #4d66b3
    "red": COLORS["crimson"],       # #b82531
    "green": COLORS["cerulean"],    # #4d99bf
    "orange": COLORS["coral"],      # #e48066
    "purple": COLORS["plum"],       # #802e80
    "teal": COLORS["indigo"],       # #4d3399
    "gold": COLORS["salmon"],       # #f5aa89
    "grey": GREY,
    "black": INK,
    "grey_light": GREY_LIGHT,
}

# Backwards-compatible alias mapping legacy OKABE_ITO keys onto Josey 2024 stops
OKABE_ITO = {
    "blue": COLORS["cobalt"],
    "red": COLORS["crimson"],
    "green": COLORS["cerulean"],
    "purple": COLORS["plum"],
    "orange": COLORS["coral"],
    "cyan": COLORS["indigo"],
    "yellow": COLORS["salmon"],
    "black": INK,
    "grey": GREY,
    "grey_light": GREY_LIGHT,
}


def palette(n: int) -> list[str]:
    """Return ``n`` high-contrast hex colours ordered cool-to-warm along the Josey 2024 colormap."""
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or int(n) < 1:
        raise ValueError("n must be a positive integer.")
    n_i = int(n)
    if n_i in _ORDERED:
        return list(_ORDERED[n_i])
    n_cool = n_i // 2
    n_warm = n_i - n_cool
    ts = np.concatenate([np.linspace(0.0, 0.35, n_cool), np.linspace(0.74, 1.0, n_warm)])
    return [mpl.colors.to_hex(JOSEY_CMAP(float(t))) for t in ts]


def use_style() -> None:
    """Apply the Computational Rheology Trilogy's Josey 2024 Matplotlib house style.

    Configures boxed 1.0 pt four-spine axes, inward major and minor ticks on all four
    sides, Computer Modern math typography, constrained layout, the ``josey2024`` default
    colormap, and maps one-letter colour codes (``"b"``, ``"r"``, ``"g"``, ``"m"``, ``"c"``,
    ``"y"``) onto ``PALETTE``.
    """
    from cycler import cycler

    named = mpl.colors.get_named_colors_mapping()
    named.update(
        {
            "b": PALETTE["blue"],
            "r": PALETTE["red"],
            "g": PALETTE["green"],
            "m": PALETTE["purple"],
            "c": PALETTE["teal"],
            "y": PALETTE["gold"],
        }
    )
    mpl.colors.colorConverter.cache.clear()
    mpl.rcParams.update(
        {
            # Typography
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "mathtext.fontset": "cm",
            "font.size": 9.8,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.titlepad": 7.0,
            "axes.labelsize": 10.2,
            "axes.labelpad": 4.5,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.4,
            "legend.title_fontsize": 8.8,
            # Colours, colormap & ink
            "axes.prop_cycle": cycler("color", list(LINE_CYCLE)),
            "image.cmap": "josey2024",
            "image.interpolation": "nearest",
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            # Boxed 4-spine frame & inward ticks on all 4 sides
            "axes.linewidth": 1.0,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.grid": False,
            "axes.axisbelow": True,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "xtick.major.size": 4.0,
            "ytick.major.size": 4.0,
            "xtick.major.width": 0.9,
            "ytick.major.width": 0.9,
            "xtick.minor.size": 2.2,
            "ytick.minor.size": 2.2,
            "xtick.minor.width": 0.65,
            "ytick.minor.width": 0.65,
            # Lines & markers
            "lines.linewidth": 1.8,
            "lines.markersize": 5.0,
            "lines.markeredgewidth": 0.9,
            "errorbar.capsize": 2.5,
            "patch.linewidth": 0.85,
            # Frameless publication legends
            "legend.frameon": False,
            "legend.handlelength": 1.7,
            "legend.handletextpad": 0.5,
            "legend.labelspacing": 0.32,
            "legend.borderaxespad": 0.35,
            # Layout, DPI & vector fonts
            "figure.constrained_layout.use": True,
            "figure.dpi": 160,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


set_plot_style = use_style


def panel_label(
    ax,
    letter: str,
    dx_pt: float = -24.0,
    dy_pt: float = 6.0,
    fontsize: float = 10.5,
) -> None:
    """Place a bold lowercase panel label ('a', 'b', ...) at a fixed physical offset."""
    clean = str(letter).strip("() ")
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
    ax,
    x0: float,
    y0: float,
    dx_decades: float,
    slope: float,
    label: str | None = None,
    color: str = GREY_DARK,
    fontsize: float = 8.4,
) -> None:
    """Draw a publication log-log scaling right-triangle."""
    x0 = as_real_float(x0, "x0")
    y0 = as_real_float(y0, "y0")
    dx_decades = as_real_float(dx_decades, "dx_decades")
    slope = as_real_float(slope, "slope")
    if x0 <= 0.0 or y0 <= 0.0:
        raise ValueError("slope_triangle requires positive log-scale coordinates x0 > 0 and y0 > 0.")
    if dx_decades == 0.0:
        raise ValueError("slope_triangle requires nonzero dx_decades.")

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
        y_mid = float(np.sqrt(y0 * y1))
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
    ax,
    mappable,
    label: str = "",
    location: str = "right",
    size: float = 0.042,
    pad: float = 0.035,
):
    """Attach an aspect-locked inset colorbar to a 2D physical flow-field Axes."""
    if location not in ("right", "top", "bottom"):
        raise ValueError(f"location must be 'right', 'top', or 'bottom' (got {location!r}).")
    size = as_real_float(size, "size")
    pad = as_real_float(pad, "pad")
    if size <= 0.0 or pad < 0.0:
        raise ValueError("Require size > 0 and pad >= 0.")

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
    cbar.outline.set_linewidth(0.85)
    cbar.outline.set_edgecolor(INK)
    cbar.ax.tick_params(labelsize=8.0, width=0.8, length=3.0, direction="in")
    if label:
        cbar.set_label(label, fontsize=8.8, color=INK)
    return cbar


def style_flow_axes(ax) -> None:
    """Give 2D physical domain plots a crisp full-frame boundary with inward ticks."""
    for spine in ("top", "right", "bottom", "left"):
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_linewidth(1.0)
        ax.spines[spine].set_edgecolor(INK)
    ax.tick_params(direction="in", top=True, right=True, which="both")
