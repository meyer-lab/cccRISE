"""Load single-cell data and ligand–receptor pairs, and prepare them for CCC-RISE.

`build_ligand_receptor_pairs` builds the human CellChatDB v1 resource at
`LR_PAIRS_PATH` from the CellChat tables, and `import_ligand_receptor_pairs`
loads it. `import_alad` and `import_ibdverse` load the two cohorts.
`prepare_dataset` filters a cohort and indexes its conditions. Finally,
`condition_matrices` yields its mean-centered per-condition matrices.
"""

import zlib
from collections.abc import Iterator, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

import anndata
import numpy as np
import pandas as pd
import vsparse
from scipy.sparse import csr_array, issparse

from .gene_filters import mito_ribo_mask

DATA_DIR = Path(__file__).parent / "data"
LR_PAIRS_PATH = DATA_DIR / "Human-2020-Jin-LR-pairs.parquet"

IBD_DATA_DIR = Path("/opt/IVCSC")
IBD_FULL_COHORT_IVCSC = IBD_DATA_DIR / "full_IBD_cohort.ivcsc.h5ad"

# Depth-normalize to the median, scale by gene sum, then log10(1 + 1000x)
IBD_NORMALIZATION = vsparse.RECIPES["parafac2"]

#: Broad lineages (`broad_cell_type`) left out of the IBD cohort before
#: anything else is done to it.
#:
#: Mesenchymal cells (fibroblasts, endothelial cells and pericytes; 11,286 of
#: 1,185,861 cells) are a by-product of how the tissue was sampled, not a
#: measurement of each patient's stroma. The atlas authors attribute it to the
#: sampling themselves: "The underrepresentation of stromal cells in our atlas
#: due to a combination of using pinch biopsies and digestive enzymes that
#: favor epithelial cell capture probably also reduces our power to detect
#: enrichments" [1]. The dissociation protocol also differed between samples:
#: for some, the authors mixed the mechanically released and the
#: enzyme-digested cells "at different ratios ... in an attempt to make the
#: representation of immune cell types more equal to epithelial cells in
#: variably inflamed samples" [1].
#:
#: In this cohort the stromal yield is accordingly uneven: from none
#: (6 biopsies) to 11% of a biopsy's cells, with no difference between healthy,
#: uninflamed and inflamed biopsies. Left in, the biopsies that happened to capture the most stroma
#: dominated the fitted communication model whatever their disease status.
#: Dropping the lineage removes that sampling artifact; the price is that this
#: model says nothing about stromal signalling, which the authors themselves
#: call disease-relevant but underrepresented [1].
#:
#: [1] Krzak, Alegbe, Taylor, Jones et al. Nat Genet (2026).
#:     https://doi.org/10.1038/s41588-026-02634-7
IBD_EXCLUDED_BROAD_CELL_TYPES = ("Mesenchymal",)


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


#: ALAD1-HS63 and ALAD1-HS65 each contributed two dsco_id samples; every other
#: dsco_id is its own patient. Hardcoded rather than parsed out of dsco_id,
#: since these are the only known pairs -- a regex would silently "find"
#: pairs in any future dsco_id that happens to share a prefix.
ALAD_PATIENT_OF: dict[str, str] = {
    "ALAD1-HS63-E1": "HS63",
    "ALAD1-HS63-E2": "HS63",
    "ALAD1-HS65-E1": "HS65",
    "ALAD1-HS65-E2": "HS65",
}


def add_alad_patient_id(data: anndata.AnnData) -> anndata.AnnData:
    """Add `patient_id`, pairing dsco_id's two known multi-sample patients.

    Every dsco_id not in `ALAD_PATIENT_OF` is treated as its own patient (its
    `patient_id` is just its `dsco_id`), so `patient_id` is safe to pass as
    `validation.stability`'s `patient_column` unconditionally: a
    singleton dsco_id groups to itself and so never gets paired.
    """
    dsco_id = data.obs["dsco_id"].astype(str)
    data.obs["patient_id"] = dsco_id.map(ALAD_PATIENT_OF).fillna(dsco_id)
    return data


def _normalized_anndata(packed: Any) -> anndata.AnnData:
    """AnnData of a packed array's depth-normalized (`IBD_NORMALIZATION`) values.

    `to_scipy_sparse` leaves the centering term out of `X` so the matrix stays
    sparse; `var["means"]` is what `condition_matrices` subtracts once a
    condition block is densified.
    """
    view = packed.normalized(IBD_NORMALIZATION)
    # vsparse returns int32 indices and indptr whenever nnz and the shape fit
    # (what MKL's default LP64 interface needs), so none is narrowed here. A
    # column-packed file comes back as CSC, so make it CSR (a no-op if it is).
    X = csr_array(view.to_scipy_sparse(dtype=np.float32))
    data = anndata.AnnData(
        X=X,
        obs=cast(pd.DataFrame, packed.obs).copy(),
        var=cast(pd.DataFrame, packed.var).copy(),
    )
    data.var["means"] = np.asarray(view.means, dtype=np.float64)
    return data


def _load_normalized(
    filename: str | Path, min_cell_counts: float, gene_threshold: float
) -> anndata.AnnData:
    """Load a packed counts file, filter it, and normalize it.

    Cells with at most `min_cell_counts` total counts, and genes whose total
    counts are at most `gene_threshold` times the number of cells, are dropped;
    both are measured on the raw counts of the full file. The rest is
    normalized with `IBD_NORMALIZATION`; see `_normalized_anndata`.
    """
    packed = vsparse.load_packed(filename)
    counts = cast(Any, packed.X)
    keep_cells = np.asarray(counts.sum(axis=1)).reshape(-1) > min_cell_counts
    keep_genes = (
        np.asarray(counts.sum(axis=0)).reshape(-1) > gene_threshold * counts.shape[0]
    )
    kept = packed[keep_cells, keep_genes]
    del packed, counts
    return _normalized_anndata(kept)


def import_alad(
    filename: str | Path = "/opt/IVCSC/BAL-scRNAseq.raw.h5ad",
    gene_threshold: float = 0.001,
    normalize: bool = True,
):
    """Load the ALAD bronchoalveolar lavage (BAL) cohort for CCC-RISE.

    Each BAL sample (``dsco_id``) is one condition. The loader filters and
    normalizes the counts as `prepare_dataset` does, and adds the cell type
    labels ``celltype`` and ``broad_cell_type`` to ``obs``. It also adds
    ``patient_id``, which joins the two patients who each gave two samples
    (see `ALAD_PATIENT_OF`).

    Parameters
    ----------
    filename : str or Path, optional
        The cohort's raw-count ``.h5ad`` file, stored in vsparse's IVCSC
        format.
    gene_threshold : float, default=0.001
        Minimum mean count of a gene across cells. Genes at or below it are
        removed.
    normalize : bool, default=True
        Normalize and log-transform the counts. If False, filter the cells and
        genes but keep raw counts.

    Returns
    -------
    anndata.AnnData
        The prepared cohort, with ``obs["condition_unique_idxs"]`` and
        ``var["means"]`` set.
    """
    if normalize:
        data = _load_normalized(
            filename, min_cell_counts=10.0, gene_threshold=gene_threshold
        )
    else:
        data = vsparse.load_packed(filename).to_anndata()

    data = add_alad_patient_id(data)

    # Map cell types directly from the metadata column revised_annotations_10_5
    if "revised_annotations_10_5" in data.obs:
        celltype_map = {
            0: "Macrophage 1",
            1: "Macrophage 2",
            2: "Monocyte",
            3: "Macrophage 3",
            4: "Macrophage 4",
            5: "Macrophage 5",
            7: "Macrophage 6",
            8: "Macrophage 7",
            9: "Macrophage",
            10: "Macrophage 8",
            11: "Macrophage Ribo-high",
            12: "CD8 T cells",
            13: "Cytokine prod.macrophage",
            15: "Cytokine prod.macrophage 2",
            16: "CD4 T cells",
            17: "Tissue resident Macrophage",
            18: "Activated Mono/Mac",
            19: "Proliferating cells",
            20: "cDC2",
            21: "NK cells",
            22: "Treg",
            23: "Lung epithelium",
            24: "Activated CD8",
            25: "Activated DCs",
            26: "Anti-Inflammatory Macrophages",
            27: "cDC1",
        }
        broad_map = {
            0: "Macrophages",
            1: "Macrophages",
            2: "Monocytes",
            3: "Macrophages",
            4: "Macrophages",
            5: "Macrophages",
            7: "Macrophages",
            8: "Macrophages",
            9: "Macrophages",
            10: "Macrophages",
            11: "Macrophages",
            12: "CD8 T cells",
            13: "Macrophages",
            15: "Macrophages",
            16: "CD4 T cells",
            17: "Macrophages",
            18: "Macrophages",
            19: "Proliferating cells",
            20: "Dendritic Cells",
            21: "NK cells",
            22: "CD4 T cells",
            23: "Epithelial cells",
            24: "CD8 T cells",
            25: "Dendritic Cells",
            26: "Macrophages",
            27: "Dendritic Cells",
        }
        data.obs["celltype"] = (
            data.obs["revised_annotations_10_5"].map(celltype_map).values
        )
        data.obs["broad_cell_type"] = (
            data.obs["revised_annotations_10_5"].map(broad_map).values
        )

    if normalize:
        return add_cond_idxs(data, "dsco_id")

    return prepare_dataset(
        data, "dsco_id", geneThreshold=gene_threshold, normalize=normalize
    )


def use_gene_symbols(
    data: anndata.AnnData, symbol_column: str = "gene_symbols"
) -> anndata.AnnData:
    """Re-index an AnnData's genes by HGNC symbol, in place."""
    if symbol_column not in data.var:
        return data

    symbols = data.var[symbol_column].astype(str)
    missing = symbols.isin(["", "nan", "None"])
    data.var["ensembl_id"] = data.var_names
    data.var_names = symbols.where(~missing, data.var_names).astype(str).tolist()
    data.var_names_make_unique()
    return data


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


def import_ibdverse(
    filename: str | Path = IBD_FULL_COHORT_IVCSC,
    gene_threshold: float = 0.001,
    normalize: bool = True,
    condition_name: str = "sanger_sample_id",
    max_cells_per_condition: int | None = None,
    cell_cap_seed: int = 0,
    excluded_broad_cell_types: Sequence[str] = IBD_EXCLUDED_BROAD_CELL_TYPES,
) -> anndata.AnnData:
    """IBDverse terminal-ileum biopsies: 343 samples, 232 healthy and 111 Crohn's.

    Cells of the `excluded_broad_cell_types` lineages are removed first (by
    default the mesenchymal cells; see `IBD_EXCLUDED_BROAD_CELL_TYPES` for
    why), so every later step sees only the cohort being analyzed.

    `max_cells_per_condition` caps each sample at that many cells, drawn with
    `cap_cells_per_condition` from the cells passing the count filter. The gene
    filter is measured on the full, uncapped cohort (after the lineage
    exclusion), so capped and uncapped loads share one gene set; normalization
    runs on the capped cells.

    References:
    [1] Krzak, Alegbe, Taylor, Jones et al. Nat Genet (2026).
        https://doi.org/10.1038/s41588-026-02634-7
    """
    print("Loading IBDverse data...")
    packed = vsparse.load_packed(filename)
    counts = cast(Any, packed.X)
    var = cast(pd.DataFrame, packed.var)

    excluded = mito_ribo_mask(var)
    in_cohort = ~(
        cast(pd.DataFrame, packed.obs)["broad_cell_type"]
        .isin(list(excluded_broad_cell_types))
        .to_numpy()
    )

    # Thresholds read the raw counts of the cohort, before anything else is
    # dropped, so the surviving set does not depend on the order the masks are
    # applied. A gene detected only in an excluded lineage fails the filter.
    n_cells = int(in_cohort.sum())
    keep_cells = (np.asarray(counts.sum(axis=1)).reshape(-1) > 10.0) & in_cohort
    cohort_counts = (
        cast(Any, packed[in_cohort].X) if n_cells < counts.shape[0] else counts
    )
    gene_totals = cohort_counts.sum(axis=0)
    keep_genes = np.asarray(gene_totals).reshape(-1) > gene_threshold * n_cells
    keep_genes &= ~excluded
    if max_cells_per_condition is not None:
        keep_cells = cap_cells_per_condition(
            cast(pd.DataFrame, packed.obs)[condition_name],
            max_cells_per_condition,
            seed=cell_cap_seed,
            eligible=keep_cells,
        )
    kept = packed[keep_cells, keep_genes]
    del packed, counts

    if not normalize:
        data = use_gene_symbols(kept.to_anndata())
        return prepare_dataset(
            data, condition_name, geneThreshold=gene_threshold, normalize=normalize
        )

    data = _normalized_anndata(kept)
    data = use_gene_symbols(data)
    return add_cond_idxs(data, condition_name)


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
    # Create a copy to avoid modifying a view
    # X = X.copy()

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
    X: anndata.AnnData, condition_name: str, geneThreshold: float, normalize=False
) -> anndata.AnnData:
    """Filter and normalize raw counts for CCC-RISE.

    The counts come from ``X.raw.X`` when `X` has a raw layer, and from
    ``X.X`` otherwise. The function keeps cells with more than 10 total counts
    and genes whose mean count is above `geneThreshold`. It replaces ``X.X``
    on the object you pass in, so keep a copy if you still need the input.

    Parameters
    ----------
    X : anndata.AnnData
        Single-cell data with non-negative counts in a sparse matrix.
    condition_name : str
        Column of ``X.obs`` that holds each cell's condition.
    geneThreshold : float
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
    col_mask = data.mean(axis=0) > geneThreshold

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
