"""Plot style of the explorer app's plots: sizes and colors of the paper's figures,
copied here so the explorer app's plots keeps its own and the paper's figures can change
separately. Colors reference the explorer's scheme (`cccrise/app/colors.py`)
but are defined independently."""

import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap, to_hex

FONT_SIZE_LABEL = 7  # axis labels


# Below EMBO's ~7 pt; only for dense tick labels (e.g. LR pairs on a heatmap).
FONT_SIZE_DENSE = 6


## Lines (pt)
LINE_WIDTH = 1.0  # data lines


LINE_WIDTH_THIN = 0.5  # axes, ticks, box outlines, reference lines


LINE_STYLE_REFERENCE = "--"  # null, chance, and threshold lines


## Markers
MARKER_SIZE = 3  # `plot(marker=...)` markersize, pt


POINT_SIZE_CELL = 1  # `scatter` area (pt^2) for per-cell embeddings


POINT_SIZE_BACKGROUND = 4  # bulk / non-emphasized scatter points


POINT_SIZE = 10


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
        # Last, so this cell state rather than type takes tab10's grey.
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


#: Condition groupings drawn as color strips beside condition factor matrices,
#: as the paper's (`figures.common.CONDITION_STRIPS`, Figure 4's `STRIPS`): obs
#: column -> (legend title, {level: color}). ALAD status in greys so its colors
#: don't collide with the outcomes'.
CONDITION_STRIPS = {
    "alad": {
        "ALADstatus": (
            "ALAD status",
            {"control": "0.85", "recovered": "0.55", "declined": "0.25"},
        ),
        "6monthcondition": (
            "6-mo outcome",
            dict(
                zip(
                    ("No CLAD/Stable", "No CLAD/Recovered", "CLAD", "Died"),
                    CATEGORICAL,
                    strict=False,
                )
            ),
        ),
    },
    "ibd": {
        "inflammation_status": (
            "Inflammation status",
            dict(
                zip(
                    ("Healthy", "CD_uninflamed", "CD_inflamed"),
                    CATEGORICAL,
                    strict=False,
                )
            ),
        ),
    },
}
