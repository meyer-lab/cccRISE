"""Loaders and comparisons shared by the communication-score comparison
panels of this figure.

Every method, the default included, is read from
``VALIDATION_DIR/alt_score_methods/<method>/`` as written by
``uv run cccrise-altcommscore``, which shares one RISE fit across methods.
Alternate methods' CPD components are paired with the default's on the
condition and LR modes, so sender/receiver (B/C) comparisons stay an
independent check of the pairing.
"""

from functools import cache

import numpy as np
import pandas as pd
from cccrise.factors import load_factors_netcdf, load_factors_to_anndata
from matplotlib import pyplot as plt
from matplotlib.patches import Patch

from ....runners.datasets import (
    COMMUNICATION_SCORES,
    DATASETS,
    DEFAULT_COMMUNICATION_SCORE,
    comparison_output_dir,
)
from ....validation.stability import align_to_reference_components
from ... import style

DATASET = "alad"
SPEC = DATASETS[DATASET]
DEFAULT_SCORE = DEFAULT_COMMUNICATION_SCORE
ALL_SCORES = list(COMMUNICATION_SCORES)
ALT_SCORES = [m for m in ALL_SCORES if m != DEFAULT_SCORE]
SCORE_LABELS = {
    "expression_product": "Product",
    "expression_mean": "Mean",
    "expression_gmean": "Geometric mean",
    "expression_hill": "Hill",
}
#: Tool each score comes from; geometric mean has no single source.
SCORE_SOURCES = {
    "expression_product": "CCC-RISE",
    "expression_mean": "CellPhoneDB",
    "expression_hill": "CellChat",
}
# Blue, orange, green, pink from the shared palette
SCORE_COLORS = dict(
    zip(SCORE_LABELS, [style.CATEGORICAL[i] for i in (0, 1, 2, 4)], strict=True)
)
#: Modes CPD components are paired across methods on: condition and LR.
MATCH_MODES = (0, 3)


@cache
def cpd_factors(method: str) -> tuple[list[np.ndarray], np.ndarray]:
    """`method`'s CPD factors [A, B, C, D] and the LR-pair labels of D's rows."""
    ds = load_factors_netcdf(comparison_output_dir(method) / SPEC.factors_filename)
    return [ds[f"cpd_{mode}"].values for mode in "ABCD"], ds.coords["lr_pair"].values


@cache
def _raw_dataset():
    return SPEC.load()


@cache
def method_adata(method: str):
    """The single-cell data with `method`'s fit attached: per-cell sender
    (`obsm["sc_B"]`) and receiver (`obsm["rc_C"]`) weights, and its factors."""
    return load_factors_to_anndata(
        comparison_output_dir(method) / SPEC.factors_filename,
        adata=_raw_dataset(),
        condition_column=SPEC.condition_column,
    )


@cache
def celltype_loadings(method: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean sender (sc_B) and receiver (rc_C) loading per cell type (rows)
    and component (columns), rows in `style.CELL_TYPES` order."""
    ad = method_adata(method)
    celltypes = ad.obs[SPEC.celltype_column].to_numpy()
    means = [
        pd.DataFrame(ad.obsm[key], index=celltypes).groupby(level=0).mean()
        for key in ("sc_B", "rc_C")
    ]
    order = [c for c in style.CELL_TYPES[DATASET] if c in means[0].index]
    return means[0].loc[order], means[1].loc[order]


@cache
def match_components(method: str) -> pd.DataFrame:
    """Per default-score component, `method`'s 'MatchedComponent' and its
    'MatchScore' (`align_to_reference_components` on `MATCH_MODES`)."""
    ref, _ = cpd_factors(DEFAULT_SCORE)
    alt, _ = cpd_factors(method)
    return align_to_reference_components(
        ref, alt, np.arange(1, ref[0].shape[1] + 1), MATCH_MODES
    )


def matched_pairs(method: str) -> list[tuple[int, int]]:
    """0-based (default component, `method` component) pairs."""
    matching = match_components(method)
    return [
        (int(c) - 1, int(m) - 1)
        for c, m in zip(
            matching["Component"], matching["MatchedComponent"], strict=True
        )
    ]


def score_label(method: str) -> str:
    """`method`'s name, followed by its source in parentheses."""
    source = SCORE_SOURCES.get(method)
    return f"{SCORE_LABELS[method]} ({source})" if source else SCORE_LABELS[method]


def method_legend(fig, **kwargs) -> None:
    """One legend of the alternate methods' colors (the bars compared with the
    default), above `fig` unless `kwargs` place it."""
    handles = [Patch(color=SCORE_COLORS[m], label=score_label(m)) for m in ALT_SCORES]
    fig.legend(
        handles=handles, ncols=len(handles), **{"loc": "outside upper center"} | kwargs
    )


def grouped_bar(ax: plt.Axes, data: pd.DataFrame, ylabel: str) -> None:
    """One bar group per row of `data` (a component), one bar per method
    column."""
    n_methods = data.shape[1]
    width = 0.8 / n_methods
    x = np.arange(len(data))
    for i, method in enumerate(data.columns):
        offset = x + (i - (n_methods - 1) / 2) * width
        ax.bar(
            offset,
            data[method],
            width,
            label=score_label(method),
            color=SCORE_COLORS[method],
        )
    ax.set_xticks(x, data.index)
    ax.set_xlabel("CPD component")
    ax.set_ylabel(ylabel)
