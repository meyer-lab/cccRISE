"""Plot style for the tutorial's figures.

The sizes and colors copy the paper's figure style, so that the tutorial and
the paper can change separately. Colors follow the Explorer's scheme
(`cccrise/app/colors.py`) but are defined independently.
"""

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap, to_hex

## Figure sizes (inches). Axes are drawn at the paper's print size, so text
# keeps the paper's size relative to the plots.
MM = 1 / 25.4  # inches per millimeter
AXIS_SIZE = {
    "square": (30 * MM, 30 * MM),
    # 1.5x square, for cell embeddings
    "pacmap": (45 * MM, 45 * MM),
    "rect": (46 * MM, 30 * MM),
    # Slightly wider than square, for ranked curves with a column of labels
    "narrow_rect": (38 * MM, 30 * MM),
    # Factor matrices of many rows (samples, LR pairs)
    "tall": (22 * MM, 75 * MM),
}
#: Room beside and below each axes for its ticks, labels, and colorbar
AXIS_MARGIN = (16 * MM, 12 * MM)
#: Extra room beside an axes with an inset colorbar: the bar, its ticks, and label
COLORBAR_ROOM = 14 * MM
#: Gap between axes with inset colorbars, as constrained layout's wspace
COLORBAR_WSPACE = 0.12
SAVE_DPI = 300

## Fonts
FONT_FAMILY = "sans-serif"


# Arial is EMBO's first choice; the rest are metric-compatible fallbacks for
# machines without it. SVG text keeps the name, so Illustrator shows Arial.
FONT_NAMES = ["Arial", "Helvetica", "Helvetica LT Std", "Liberation Sans"]


FONT_SIZE_PANEL_LABEL = 10


FONT_SIZE_TITLE = 8


FONT_SIZE_LABEL = 7  # axis labels


FONT_SIZE_TICK = 7


FONT_SIZE_LEGEND = 7


# Below EMBO's ~7 pt; only for dense tick labels (e.g. LR pairs on a heatmap).
FONT_SIZE_DENSE = 6


## Lines (pt)
LINE_WIDTH = 1.0  # data lines


LINE_WIDTH_THIN = 0.5  # axes, ticks, box outlines, reference lines


LINE_WIDTH_MIN = 0.3  # EMBO's thinnest: marker edges, leader lines


LINE_STYLE_REFERENCE = "--"  # null, chance, and threshold lines


TICK_LENGTH = 2.5


# The axes box: light grey, heavier than the (black) ticks
BOX_COLOR = "0.8"


BOX_LINE_WIDTH = 2 * LINE_WIDTH_THIN


## Resolution (dpi). Rasterized marks (heat maps, cell embeddings) are saved
# at EMBO's line-art resolution; layouts are measured at a fixed, lower dpi.
RASTER_DPI = 1000


## Markers
MARKER_SIZE = 3  # `plot(marker=...)` markersize, pt


POINT_SIZE_CELL = 1  # `scatter` area (pt^2) for per-cell embeddings


POINT_SIZE_BACKGROUND = 4  # bulk / non-emphasized scatter points


POINT_SIZE = 10
POINT_SIZE_FOREGROUND = 18  # highlighted points


## Legends
LEGEND_FRAMEON = False


LEGEND_BORDERPAD = 0.3


LEGEND_LABELSPACING = 0.3


LEGEND_HANDLELENGTH = 1.2


LEGEND_HANDLETEXTPAD = 0.4


LEGEND_BORDERAXESPAD = 0.3


LEGEND_MARKERSCALE = 0.8


## Colors
CATEGORICAL = [to_hex(c) for c in sns.color_palette("colorblind")]


_BLUE, _ORANGE, _GREEN, _VERMILLION, _PINK, _TAN, _, _GREY, _YELLOW, _SKY = CATEGORICAL


_DARK_RED = "#b3382c"


_DARK_BLUE = "#3a6b9c"


COLORS = {
    "emphasis": _DARK_BLUE,  # the one series a panel is about
    "muted": "0.75",  # de-emphasized / not significant
    "ink": "0.25",  # black-ish marks: summary points, error bars
    "reference": "0.45",  # null, chance, and threshold lines
    # Direction of an effect; matches the diverging colormap's ends.
    "up": _DARK_RED,
    "down": _DARK_BLUE,
    "not_significant": "0.75",
    "sender": _ORANGE,
    "receiver": _BLUE,
    "highlight": _GREEN,
    "fit": _BLUE,  # in-sample fit metrics
    "heldout": _VERMILLION,  # held-out / cross-validated metrics
    "fit_full": "0.25",  # the full-data fit, beside per-repeat fit metrics
}


CMAPS = {
    "diverging": sns.diverging_palette(240, 10, as_cmap=True),  # signed loadings
    # Magnitudes and relative weights: light until substantial, so only heavy
    # items read dark.
    "weight": LinearSegmentedColormap.from_list(
        "weight",
        [
            (0, "#eef2f7"),
            (0.45, "#cde2fb"),
            (0.7, "#86b6ef"),
            (0.85, "#2a78d6"),
            (1, "#0d366b"),
        ],
    ),
}


# Fixed per dataset, so a cell type keeps its color wherever it is plotted.
CELL_TYPES = {
    "alad": [
        "Macrophages",
        "Monocytes",
        "Dendritic Cells",
        "CD4 T cells",
        "CD8 T cells",
        "NK cells",
        "Epithelial cells",
        # Listed last so this cell state, not a cell type, takes tab10's grey.
        "Proliferating cells",
    ],
    "ibd": [
        "B cell",
        "Plasma B cell",
        "T cell",
        "Myeloid",
        "Enterocyte",
        "Secretory",
        "Stem cell",
        "Mesenchymal",
    ],
}


_CELL_TYPE_PALETTE = [to_hex(c) for c in sns.color_palette("tab10")]


CELL_TYPE_COLORS = {
    dataset: dict(zip(types, _CELL_TYPE_PALETTE, strict=False))
    for dataset, types in CELL_TYPES.items()
}


# Colors of the stability axes. Seed-only refits are grey because they set a
# reference ceiling rather than a result of their own.
STABILITY_AXIS_COLORS = {"seed_only": "0.55", "jackknife": _PINK}
STABILITY_AXIS_LABELS = {"seed_only": "Seed refit", "jackknife": "Jackknife"}


def apply_style() -> None:
    """Apply the tutorial's rcParams. Call once before drawing figures."""
    sns.reset_orig()
    plt.rcParams.update(
        {
            "font.family": FONT_FAMILY,
            f"font.{FONT_FAMILY}": FONT_NAMES,
            "font.size": FONT_SIZE_LABEL,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.titlesize": FONT_SIZE_TITLE,
            "axes.labelsize": FONT_SIZE_LABEL,
            "axes.linewidth": BOX_LINE_WIDTH,
            "axes.edgecolor": BOX_COLOR,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.grid": False,
            "axes.prop_cycle": plt.cycler(color=CATEGORICAL),
            "figure.titlesize": FONT_SIZE_PANEL_LABEL,
            "figure.titleweight": "bold",
            "xtick.labelsize": FONT_SIZE_TICK,
            "ytick.labelsize": FONT_SIZE_TICK,
            "xtick.major.width": LINE_WIDTH_THIN,
            "ytick.major.width": LINE_WIDTH_THIN,
            "xtick.major.size": TICK_LENGTH,
            "ytick.major.size": TICK_LENGTH,
            "xtick.major.pad": 1.5,
            "ytick.major.pad": 1.5,
            "lines.linewidth": LINE_WIDTH,
            "lines.markersize": MARKER_SIZE,
            "patch.linewidth": LINE_WIDTH_THIN,
            "legend.fontsize": FONT_SIZE_LEGEND,
            "legend.title_fontsize": FONT_SIZE_LEGEND,
            "legend.frameon": LEGEND_FRAMEON,
            "legend.borderpad": LEGEND_BORDERPAD,
            "legend.labelspacing": LEGEND_LABELSPACING,
            "legend.handlelength": LEGEND_HANDLELENGTH,
            "legend.handletextpad": LEGEND_HANDLETEXTPAD,
            "legend.borderaxespad": LEGEND_BORDERAXESPAD,
            "legend.markerscale": LEGEND_MARKERSCALE,
            # Math (R^2, eta^2, ...) in the figures' font, not DejaVu Sans
            "mathtext.fontset": "custom",
            "mathtext.rm": FONT_NAMES[0],
            "mathtext.it": f"{FONT_NAMES[0]}:italic",
            "mathtext.bf": f"{FONT_NAMES[0]}:bold",
            "savefig.dpi": RASTER_DPI,
        }
    )
