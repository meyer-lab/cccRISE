"""Plot style of the explorer app's plots: sizes and colors of the paper's figures,
copied here so the explorer app's plots keeps its own and the paper's figures can change
separately. Colors reference the explorer's scheme (`cccrise/app/colors.py`)
but are defined independently."""

import seaborn as sns
from matplotlib.colors import to_hex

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


POINT_SIZE = 10


## Colors
CATEGORICAL = [to_hex(c) for c in sns.color_palette("colorblind")]


COLORS = {
    "ink": "0.25",  # black-ish marks: summary points, error bars
    "reference": "0.45",  # null, chance, and threshold lines
    "fit": CATEGORICAL[0],  # in-sample fit metrics
    "heldout": CATEGORICAL[3],  # held-out / cross-validated metrics
    "fit_full": "0.25",  # the full-data fit, beside per-repeat fit metrics
}


CMAPS = {
    "diverging": sns.diverging_palette(240, 10, as_cmap=True),  # signed loadings
}


# The paper datasets' cell types in color order, so a cell type keeps its
# color wherever it is plotted.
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


# tab10, then Set3's pastels for datasets with more cell types.
_CELL_TYPE_PALETTE = [
    to_hex(c) for c in [*sns.color_palette("tab10"), *sns.color_palette("Set3")]
]


def cell_type_colors(order, present) -> dict[str, str]:
    """{cell type: color} of the cell types in `order` (a dataset's
    `cell_types`), then those `present` but unlisted, alphabetically."""
    extra = sorted(set(present) - set(order))
    return {
        celltype: _CELL_TYPE_PALETTE[i % len(_CELL_TYPE_PALETTE)]
        for i, celltype in enumerate([*order, *extra])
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

# Explorer categorical palette (Set2 extended with Set3).
TEAL, ORANGE, BLUE, PINK, GREEN, YELLOW, TAN, _ = (
    to_hex(c) for c in sns.color_palette("Set2")
)
LIGHT_GREY = "#dddddd"

SENDER = ORANGE
RECEIVER = BLUE
HIGHLIGHT = TEAL
MUTED = LIGHT_GREY

# Set2 without its grey, which is reserved for "none"/"neither" categories.
_EXPLORER_CATEGORICAL = [TEAL, ORANGE, BLUE, PINK, GREEN, YELLOW, TAN] + [
    to_hex(c) for c in sns.color_palette("Set3")
]


def categorical_colors(n: int) -> list[str]:
    """`n` categorical colors, repeating only past the Set2 + Set3 pool."""
    return [_EXPLORER_CATEGORICAL[i % len(_EXPLORER_CATEGORICAL)] for i in range(n)]
