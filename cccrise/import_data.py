"""Load ligand–receptor pairs and prepare single-cell data for CCC-RISE.

`build_ligand_receptor_pairs` builds the human CellChatDB v1 resource at
`LR_PAIRS_PATH` from the CellChat tables, and `import_ligand_receptor_pairs`
loads it. `prepare_dataset` filters a cohort and indexes its conditions.
Finally, `condition_matrices` yields its mean-centered per-condition matrices.
"""

import zlib
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

import anndata
import numpy as np
import pandas as pd
from scipy.sparse import csr_array, issparse

DATA_DIR = Path(__file__).parent / "data"
LR_PAIRS_PATH = DATA_DIR / "Human-2020-Jin-LR-pairs.parquet"

#: LR resource columns loaded as categoricals, whatever dtype the parquet stores.
LR_CATEGORICAL_COLUMNS = (
    "pathway_name",
    "ligand",
    "receptor",
    "agonist",
    "antagonist",
    "co_A_receptor",
    "co_I_receptor",
    "evidence",
    "annotation",
)

#: Upstream errors in CellChatDB.human's complex table, corrected before
#: resolving pairs: complex -> {subunit column: gene}. IL2RA_IL2RB_IL2RG lists
#: IL20RA/IL20RB (the IL-20 receptor) as its first two subunits.
CELLCHAT_COMPLEX_FIXES = {
    "IL2RA_IL2RB_IL2RG": {"subunit_1": "IL2RA", "subunit_2": "IL2RB"}
}
#: Upstream interactions dropped: GH_GHR duplicates GH1_GHR.
CELLCHAT_DROPPED_INTERACTIONS = ("GH_GHR",)
#: Genes whose pairs are dropped, the partner not being at the cell surface.
LR_EXCLUDED_GENES = {
    "LCK": "Src-family kinase on the cytoplasmic face of the T-cell membrane; "
    "binds CD8A's cytoplasmic tail in the same cell",
    "HLA-DMA": "peptide-loading chaperone in late endosome/lysosome membranes; "
    "not presented at the surface",
    "HLA-DMB": "peptide-loading chaperone in late endosome/lysosome membranes; "
    "not presented at the surface",
    "HLA-DOA": "HLA-DM regulator in endosome/lysosome membranes; not presented "
    "at the surface",
    "HLA-DOB": "HLA-DM regulator in endosome/lysosome membranes; not presented "
    "at the surface",
}


def build_ligand_receptor_pairs(
    interaction: pd.DataFrame, complexes: pd.DataFrame
) -> pd.DataFrame:
    """The LR resource at `LR_PAIRS_PATH`, from CellChatDB.human's
    `interaction` table and its `complex` table (indexed by complex name, with
    `subunit_*` columns), at the CellChat version its provenance sidecar
    records. Empty cells may be "" or NaN.

    Corrects `CELLCHAT_COMPLEX_FIXES`, drops `CELLCHAT_DROPPED_INTERACTIONS`,
    resolves each ligand and receptor to `ligand_symbol` / `receptor_symbol`
    (a complex's subunits joined by "&"), drops pairs naming any of
    `LR_EXCLUDED_GENES`, and labels each pair `ligand_symbol^receptor_symbol`
    (`interaction_symbol`). Empty cells are NaN.
    """
    subunits = complexes.fillna("").astype(str)
    for name, fix in CELLCHAT_COMPLEX_FIXES.items():
        subunits.loc[name, list(fix)] = list(fix.values())
    genes = {name: "&".join(g for g in row if g) for name, row in subunits.iterrows()}

    df = interaction[
        ~interaction["interaction_name"].isin(CELLCHAT_DROPPED_INTERACTIONS)
    ].copy()
    for side in ("ligand", "receptor"):
        df[f"{side}_symbol"] = df[side].map(lambda name: genes.get(name, name))
    excluded = (
        (df["ligand_symbol"] + "&" + df["receptor_symbol"])
        .str.split("&")
        .map(lambda names: bool(LR_EXCLUDED_GENES.keys() & set(names)))
    )
    df = df[~excluded]
    df["interaction_symbol"] = df["ligand_symbol"] + "^" + df["receptor_symbol"]
    return df.replace("", np.nan).reset_index(drop=True)


@lru_cache(maxsize=1)
def import_ligand_receptor_pairs(
    filename: str | Path = LR_PAIRS_PATH,
    update_interaction_names: bool = True,
) -> pd.DataFrame:
    """Load the ligand–receptor (LR) pairs scored by CCC-RISE.

    The default file is the human CellChatDB resource bundled with cccRISE.
    Each complex lists its subunits joined by ``&`` (e.g., ``CD74&CD44``).
    Results are cached, so every call with the same arguments returns the same
    DataFrame. Copy it before you edit it.

    Parameters
    ----------
    filename : str or Path, optional
        Parquet file of LR pairs. Defaults to the bundled CellChatDB file.
    update_interaction_names : bool, default=True
        Fill the ``ligand`` and ``receptor`` columns with uppercase gene
        symbols. The symbols come from the ``ligand_symbol`` and
        ``receptor_symbol`` columns when the file has them. Otherwise they are
        parsed from ``interaction_name_2``, which in CellChatDB does not always
        name the genes (e.g., ``FLT3L - FLT3`` for FLT3LG).

    Returns
    -------
    pd.DataFrame
        One row per LR pair, with the gene symbols in ``ligand`` and
        ``receptor``.
    """
    df = pd.read_parquet(filename)
    categorical = [c for c in LR_CATEGORICAL_COLUMNS if c in df.columns]
    df[categorical] = df[categorical].astype("category")

    if update_interaction_names:
        if {"ligand_symbol", "receptor_symbol"} <= set(df.columns):
            df["ligand"] = (
                df["ligand_symbol"].astype(str).str.upper().astype("category")
            )
            df["receptor"] = (
                df["receptor_symbol"].astype(str).str.upper().astype("category")
            )
        elif "interaction_name_2" in df.columns:
            df["ligand"] = (
                df["interaction_name_2"]
                .apply(lambda x: x.split(" - ")[0].upper())
                .astype("category")
            )
            df["receptor"] = (
                df["interaction_name_2"]
                .apply(
                    lambda x: (
                        x.split(" - ")[1]
                        .upper()
                        .replace("(", "")
                        .replace(")", "")
                        .replace("+", "&")
                    )
                )
                .astype("category")
            )
        # Also update interaction_symbol if present
        if "interaction_symbol" in df.columns:
            df["interaction_symbol"] = (
                df["interaction_symbol"].str.upper().str.replace("_", "&")
            )

    return df


def cap_cells_per_condition(
    conditions: pd.Series | np.ndarray,
    max_cells: int,
    seed: int = 0,
    eligible: np.ndarray | None = None,
) -> np.ndarray:
    """Select at most `max_cells` eligible cells from each condition.

    A condition with no more than `max_cells` eligible cells keeps all of them;
    a larger one keeps a uniform random subset. Each condition's draw is seeded
    by `seed` and the condition's own name, never by its position, so a
    condition's cells do not depend on which other conditions are present. The
    kept cells are a prefix of one fixed permutation, so for the same `seed`
    the cells kept under a smaller cap are a subset of those kept under a
    larger one.

    Returns a boolean mask over all cells; ineligible cells are always False.
    """
    if max_cells < 1:
        raise ValueError(f"max_cells must be at least 1; got {max_cells}.")
    labels = np.asarray(conditions).astype(str)
    eligible = (
        np.ones(labels.size, dtype=bool) if eligible is None else np.asarray(eligible)
    )
    keep = np.zeros(labels.size, dtype=bool)

    codes, names = pd.factorize(labels)
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(len(names) + 1))
    for code, name in enumerate(names):
        members = order[bounds[code] : bounds[code + 1]]
        members = members[eligible[members]]
        if members.size <= max_cells:
            keep[members] = True
            continue
        rng = np.random.default_rng([seed, zlib.crc32(name.encode())])
        keep[members[rng.permutation(members.size)[:max_cells]]] = True
    return keep


def add_cond_idxs(X, condition_key):
    """Number the conditions of an AnnData from 0, in sorted label order.

    RISE and CPD order their condition mode by these indices.

    Parameters
    ----------
    X : anndata.AnnData
        Single-cell data. It is modified in place.
    condition_key : str
        Column of ``X.obs`` that holds each cell's condition.

    Returns
    -------
    anndata.AnnData
        `X`, with the index of each cell's condition in
        ``obs["condition_unique_idxs"]``.
    """
    # Get unique conditions and map to indices
    conditions = np.unique(X.obs[condition_key].unique())
    condition_map = {cond: i for i, cond in enumerate(conditions)}

    # Add indices to obs
    X.obs["condition_unique_idxs"] = X.obs[condition_key].map(condition_map).values

    return X


def iter_condition_matrices(X: anndata.AnnData) -> Iterator[np.ndarray]:
    """Yield the expression matrix one condition at a time, centered and dense.

    Each matrix has the gene means in ``X.var["means"]`` subtracted, when that
    column exists. RISE applies the same centering when it fits, so these
    matrices project consistently onto a RISE fit. Only one condition is dense
    at a time, so a pass needs memory for one condition, not the whole dataset.
    """
    assert X.X is not None
    X_mat = cast(Any, X.X)
    sg_index = X.obs["condition_unique_idxs"].to_numpy().astype(int)
    means = X.var["means"].to_numpy() if "means" in X.var else np.zeros(X_mat.shape[1])

    for i in range(int(np.amax(sg_index)) + 1):
        slice_mat = X_mat[sg_index == i]
        dense = slice_mat.toarray() if issparse(slice_mat) else np.asarray(slice_mat)
        yield dense - means


def condition_matrices(X: anndata.AnnData) -> list[np.ndarray]:
    """Return every condition matrix of `iter_condition_matrices` in a list.

    The list holds the whole dataset dense. For a single pass over a large
    cohort, use `iter_condition_matrices` instead.
    """
    return list(iter_condition_matrices(X))


def prepare_dataset(
    X: anndata.AnnData, condition_name: str, gene_threshold: float, normalize=False
) -> anndata.AnnData:
    """Filter and normalize raw counts for CCC-RISE.

    The counts come from ``X.raw.X`` when `X` has a raw layer, and from
    ``X.X`` otherwise. The function keeps cells with more than 10 total counts
    and genes whose mean count is above `gene_threshold`. It replaces ``X.X``
    on the object you pass in, so keep a copy if you still need the input.

    Parameters
    ----------
    X : anndata.AnnData
        Single-cell data with non-negative counts in a sparse matrix.
    condition_name : str
        Column of ``X.obs`` that holds each cell's condition.
    gene_threshold : float
        Minimum mean count of a gene across cells. Genes at or below it are
        removed.
    normalize : bool, default=False
        Scale each cell to the median total count, divide each gene by its
        total, and apply log10(1000x + 1). If False, keep the filtered counts.

    Returns
    -------
    anndata.AnnData
        The filtered data, with ``obs["condition_unique_idxs"]`` (see
        `add_cond_idxs`) and the gene means in ``var["means"]``.
    """
    assert issparse(X.X)
    # Use raw data if available, otherwise use the current X data
    data = cast(Any, csr_array(X.raw.X if X.raw is not None else X.X))
    assert np.amin(data.data) >= 0.0

    # Filter out genes with too few reads, and cells with fewer than 10 counts
    row_mask = data.sum(axis=1) > 10
    col_mask = data.mean(axis=0) > gene_threshold

    # Do the (expensive) sparse row/column filtering ourselves, once. Some source
    # files alias X.layers[None] to the same array as X.X, which would otherwise
    # make AnnData's view/copy machinery redundantly filter and copy the same
    # large matrix twice. Swap in a cheap empty placeholder first so that step
    # only has to filter/copy the (tiny) placeholder to keep obs/var/obsm aligned.
    filtered_data = data[row_mask][:, col_mask]
    X.X = csr_array(X.shape, dtype=data.dtype)
    X = X[row_mask, col_mask]

    # Copy so that the subsetting is preserved
    X._init_as_actual(X.copy())
    X.X = filtered_data
    data = filtered_data

    # Convert counts to floats
    if issubclass(data.dtype.type, int | np.integer):
        data.data = data.data.astype(np.float32)

    if normalize:
        ## Normalize total counts per cell
        # Keep the counts on a reasonable scale to avoid accuracy issues
        counts_per_cell = data.sum(axis=1)
        counts_per_cell /= np.median(counts_per_cell)
        # inplace csr row scale
        data.data /= np.repeat(counts_per_cell, np.diff(data.indptr))

        # Scale genes by sum, inplace csr col scale
        data.data /= data.sum(axis=0).take(data.indices, mode="clip")

        # Transform values
        data.data = np.log10((1000.0 * data.data) + 1.0)

    # Get the indices for subsetting the data
    X = add_cond_idxs(X, condition_name)

    # Pre-calculate gene means
    X.var["means"] = data.mean(axis=0)

    return X
