"""Load the single-cell data behind the Explorer's ALAD and IBD datasets.

Only `build_cells` needs these loaders. They reproduce the cells, genes, and
normalization of the published fits, which `factors.compute_cell_projections`
checks against each factors file.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import anndata
import numpy as np
import pandas as pd
from scipy.sparse import csr_array

from cccrise.import_data import add_cond_idxs, cap_cells_per_condition

ALAD_PATH = Path("/opt/IVCSC/BAL-scRNAseq.raw.h5ad")
IBD_PATH = Path("/opt/IVCSC/full_IBD_cohort.ivcsc.h5ad")

#: Cells with at most this many counts are dropped.
MIN_CELL_COUNTS = 10
#: Genes with at most this mean count across the cohort's cells are dropped.
GENE_THRESHOLD = 0.001

#: The samples of the two ALAD patients who each gave two.
ALAD_PATIENT_OF = {
    "ALAD1-HS63-E1": "HS63",
    "ALAD1-HS63-E2": "HS63",
    "ALAD1-HS65-E1": "HS65",
    "ALAD1-HS65-E2": "HS65",
}
ALAD_CLUSTER_COLUMN = "revised_annotations_10_5"
#: Clusters of `ALAD_CLUSTER_COLUMN` in each ALAD cell type.
ALAD_CLUSTERS = {
    "Macrophages": (0, 1, 3, 4, 5, 7, 8, 9, 10, 11, 13, 15, 17, 18, 26),
    "Monocytes": (2,),
    "Dendritic Cells": (20, 25, 27),
    "CD4 T cells": (16, 22),
    "CD8 T cells": (12, 24),
    "NK cells": (21,),
    "Epithelial cells": (23,),
    "Proliferating cells": (19,),
}

#: IBD cells kept per sample, and the seed of their draw.
IBD_CELL_CAP = 2000
IBD_CELL_CAP_SEED = 0
#: IBD lineages dropped, as artifacts of how the biopsies were sampled.
IBD_EXCLUDED_CELL_TYPES = ("Mesenchymal",)
#: IBD `var` columns flagging mitochondrial and ribosomal genes.
IBD_EXCLUDED_GENE_FLAGS = (
    "gene_group__mito_transcript",
    "gene_group__mito_protein",
    "gene_group__ribo_protein",
    "gene_group__ribo_rna",
)
#: Mitochondrial and ribosomal genes those columns miss.
IBD_EXCLUDED_GENES = r"^MTRNR2L|^(?:RPL13|RPL18|RPSA)$"


def load_alad() -> anndata.AnnData:
    """Load the ALAD bronchoalveolar lavage cohort, one condition per sample."""
    packed = _load_packed(ALAD_PATH)
    data = _filter_and_normalize(
        packed,
        condition_column="dsco_id",
        in_cohort=np.ones(len(packed.obs), dtype=bool),
        excluded_genes=np.zeros(len(packed.var), dtype=bool),
    )
    samples = data.obs["dsco_id"].astype(str)
    data.obs["patient_id"] = samples.map(ALAD_PATIENT_OF).fillna(samples)
    cell_type_of = {c: name for name, cs in ALAD_CLUSTERS.items() for c in cs}
    data.obs["broad_cell_type"] = data.obs[ALAD_CLUSTER_COLUMN].map(cell_type_of).values
    return data


def load_ibd() -> anndata.AnnData:
    """Load the IBDverse terminal-ileum cohort, one condition per biopsy."""
    packed = _load_packed(IBD_PATH)
    data = _filter_and_normalize(
        packed,
        condition_column="sanger_sample_id",
        in_cohort=~packed.obs["broad_cell_type"]
        .isin(IBD_EXCLUDED_CELL_TYPES)
        .to_numpy(),
        excluded_genes=_mito_ribo_genes(packed.var),
        max_cells=IBD_CELL_CAP,
    )
    symbols = data.var["gene_symbols"].astype(str)
    missing = symbols.isin(["", "nan", "None"])
    data.var_names = symbols.where(~missing, data.var_names).astype(str).tolist()
    data.var_names_make_unique()
    return data


def _load_packed(path: Path) -> Any:
    # Imported here because only rebuilding the app's tables needs vsparse
    import vsparse

    return vsparse.load_packed(path)


def _mito_ribo_genes(
    var: pd.DataFrame, flags: Sequence[str] = IBD_EXCLUDED_GENE_FLAGS
) -> np.ndarray:
    """Mask the mitochondrial and ribosomal genes of the IBD cohort."""
    missed = var["gene_symbols"].astype(str).str.match(IBD_EXCLUDED_GENES)
    return var[list(flags)].any(axis=1).to_numpy() | missed.to_numpy()


def _filter_and_normalize(
    packed: Any,
    condition_column: str,
    in_cohort: np.ndarray,
    excluded_genes: np.ndarray,
    max_cells: int | None = None,
) -> anndata.AnnData:
    """Filter packed counts to a cohort and normalize them as `prepare_dataset`.

    The gene filter uses every cell in `in_cohort`, before the cap of
    `max_cells` per condition.
    """
    import vsparse

    counts = packed.X
    cells = in_cohort & (np.asarray(counts.sum(axis=1)).ravel() > MIN_CELL_COUNTS)
    cohort = counts if in_cohort.all() else packed[in_cohort].X
    totals = np.asarray(cohort.sum(axis=0)).ravel()
    genes = (totals > GENE_THRESHOLD * in_cohort.sum()) & ~excluded_genes
    if max_cells is not None:
        cells = cap_cells_per_condition(
            packed.obs[condition_column],
            max_cells,
            seed=IBD_CELL_CAP_SEED,
            eligible=cells,
        )
    kept = packed[cells, genes]
    view = kept.normalized(vsparse.RECIPES["parafac2"])
    data = anndata.AnnData(
        X=csr_array(view.to_scipy_sparse(dtype=np.float32)),
        obs=cast(pd.DataFrame, kept.obs).copy(),
        var=cast(pd.DataFrame, kept.var).copy(),
    )
    data.var["means"] = np.asarray(view.means, dtype=np.float64)
    return add_cond_idxs(data, condition_column)
