"""Post-processing helpers for read-depth correction and cell-type association."""

from typing import Any, cast

import anndata
import numpy as np
import pandas as pd


def correct_conditions(X: anndata.AnnData) -> np.ndarray:
    """Correct the conditions factors by overall read depth."""
    return correct_by_read_depth(X.uns["A"], condition_read_depths(X))


def condition_read_depths(X: anndata.AnnData) -> np.ndarray:
    """Each condition's total `X` (its read depth), in `condition_unique_idxs`
    order: what `correct_conditions` corrects for."""
    sgIndex = X.obs["condition_unique_idxs"].to_numpy()
    x_count = np.asarray(cast(Any, X.X).sum(axis=1)).reshape(-1)
    return np.bincount(sgIndex, weights=x_count, minlength=np.amax(sgIndex) + 1)


def correct_by_read_depth(A: np.ndarray, read_depths: np.ndarray) -> np.ndarray:
    """Condition factor `A` (conditions x components) divided by each
    condition's read-depth trend: the linear fit of its rows' norms on
    `read_depths`, as `correct_conditions` does from the cells."""
    counts = np.asarray(read_depths, dtype=float)
    slope, intercept = np.polyfit(counts, np.linalg.norm(A, axis=1), 1)
    return A / (slope * counts + intercept).reshape(-1, 1)


# `obsm` key holding the per-cell loadings for each `factor_type`.
LOADING_KEYS = {"sender": "sc_B", "receiver": "rc_C", "eigenstate": "projections"}


def celltype_component_association(
    X: anndata.AnnData,
    factor_type: str = "sender",
    celltype_col: str = "celltype",
    stat: str = "mean",
    top_perc: float = 10,
) -> pd.DataFrame:
    """Summarize the per-cell weights of each component within each cell type.

    CCC-RISE resolves senders and receivers into eigen-states rather than cell
    types. So to relate a component to cell types, aggregate the per-cell
    sender or receiver weights within each annotated type.

    Parameters
    ----------
    X : anndata.AnnData
        A CCC-RISE fit with the per-cell sender and receiver weights in
        ``obsm["sc_B"]`` and ``obsm["rc_C"]``, and cell type labels in
        ``obs``.
    factor_type : {"sender", "receiver", "eigenstate"}, default="sender"
        Which per-cell values to summarize: the sender weights, the receiver
        weights, or the RISE projections onto each eigen-state.
    celltype_col : str, default="celltype"
        Column of ``X.obs`` that holds each cell's type.
    stat : {"mean", "effect_size", "enrichment", "pct_top"}, default="mean"
        How to summarize the weights of a cell type:

        - 'mean': the mean weight. It is on the same scale for every
          component, so components can be compared.
        - 'effect_size': Cohen's d of the cell type against all other cells.
          It has no scale, so it shows how distinct a cell type is rather
          than how large the component is.
        - 'enrichment': the log2 fold enrichment of the cell type among the
          top `top_perc` percent of cells. A pseudocount of one cell keeps
          absent cell types finite. It saturates near log2(100 / `top_perc`),
          so it cannot separate two strongly weighted cell types.
        - 'pct_top': the percent of the cell type's cells in the top
          `top_perc` percent. Unlike 'mean', it still detects a cell type
          whose positive and negative weights cancel in the mean.
    top_perc : float, default=10
        Percent of cells, by weight, that 'enrichment' and 'pct_top' count as
        the top.

    Returns
    -------
    pandas.DataFrame
        One row per cell type, in sorted order, and one column per component
        or eigen-state, numbered from 1.
    """
    if factor_type not in LOADING_KEYS:
        raise ValueError(f"Unknown factor_type: {factor_type}")
    loadings = np.asarray(X.obsm[LOADING_KEYS[factor_type]], dtype=float)

    labels = np.asarray(cast(pd.DataFrame, X.obs)[celltype_col]).astype(str)
    celltypes = np.unique(labels)

    if stat in ("enrichment", "pct_top"):
        is_top = loadings > np.percentile(loadings, 100 - top_perc, axis=0)
        top_rate_all = is_top.mean(axis=0)

    rows = []
    for celltype in celltypes:
        mask = labels == celltype
        if stat == "mean":
            values = loadings[mask].mean(axis=0)
        elif stat == "effect_size":
            inside, outside = loadings[mask], loadings[~mask]
            pooled_sd = np.sqrt(
                (inside.var(axis=0, ddof=1) + outside.var(axis=0, ddof=1)) / 2
            )
            values = (inside.mean(axis=0) - outside.mean(axis=0)) / np.where(
                pooled_sd > 0, pooled_sd, np.nan
            )
        elif stat == "enrichment":
            top_rate_in = (is_top[mask].sum(axis=0) + 1) / (mask.sum() + 1)
            values = np.log2(top_rate_in / top_rate_all)
        elif stat == "pct_top":
            values = 100 * is_top[mask].mean(axis=0)
        else:
            raise ValueError(f"Unknown stat: {stat}")

        rows.append(values)

    return pd.DataFrame(
        np.vstack(rows),
        index=pd.Index(celltypes, name=celltype_col),
        columns=pd.Index(
            np.arange(1, loadings.shape[1] + 1),
            name="Eigenstate" if factor_type == "eigenstate" else "Component",
        ),
    )


def clean_memory() -> None:
    """Run garbage collection and free the CuPy GPU and pinned memory pools."""
    import gc
    import importlib

    gc.collect()
    try:
        cp = importlib.import_module("cupy")

        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:  # no CuPy, or CuPy installed without a visible GPU
        return
