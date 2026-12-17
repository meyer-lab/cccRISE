"""Cohort-specific loaders for the paper's ALAD and IBDverse datasets."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import anndata
import numpy as np
import pandas as pd
import vsparse
from cccrise.import_data import (
    add_cond_idxs,
    cap_cells_per_condition,
    prepare_dataset,
)
from scipy.sparse import csr_array

from .gene_filters import mito_ribo_mask

#: The cohorts' raw counts, git-ignored (see the README for the downloads)
RAW_DATA_DIR = Path(__file__).parent.parent / "data" / "raw"
ALAD_RAW_PATH = RAW_DATA_DIR / "BAL-scRNAseq.raw.h5ad"
IBD_RAW_PATH = RAW_DATA_DIR / "full_IBD_cohort.ivcsc.h5ad"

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
    sparse; `var["means"]` is what `iter_condition_matrices` subtracts once a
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
    filename: str | Path = ALAD_RAW_PATH,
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
        data, "dsco_id", gene_threshold=gene_threshold, normalize=normalize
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


def import_ibdverse(
    filename: str | Path = IBD_RAW_PATH,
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
            data, condition_name, gene_threshold=gene_threshold, normalize=normalize
        )

    data = _normalized_anndata(kept)
    data = use_gene_symbols(data)
    return add_cond_idxs(data, condition_name)
