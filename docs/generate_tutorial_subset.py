"""Build the ALAD subset for a quick run of the tutorial.

The script reads the full cohort from `FULL_DATA_PATH` and writes the subset
to `SUBSET_PATH`, which `generate_tutorial_figures.py --subset` reads. The
subset keeps one sample per patient, the patient's first sample, if it has at
least `N_CELLS` cells. It keeps the raw counts of `N_CELLS` random cells
from each of these samples. Its genes are the `N_VARIABLE_GENES` most
variable genes plus every gene of a CellChat ligand–receptor (LR) pair.
"""

from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.sparse import csr_array

from cccrise.import_data import (
    cap_cells_per_condition,
    import_ligand_receptor_pairs,
    prepare_dataset,
)

DATA_DIR = Path(__file__).parent / "data"
#: Full ALAD cohort as downloaded from GEO (GSE000000 is a placeholder)
FULL_DATA_PATH = DATA_DIR / "BAL-scRNAseq.raw.h5ad"
CELLTYPES_PATH = DATA_DIR / "alad_celltypes.parquet"
SUBSET_PATH = DATA_DIR / "alad_tutorial_subset.h5ad"
N_CELLS = 700
N_VARIABLE_GENES = 2000
SEED = 0
CONDITION_COLUMN = "dsco_id"
OBS_COLUMNS = [
    CONDITION_COLUMN,
    "patient_id",
    "ALADstatus",
    "6monthcondition",
    "celltype",
    "broad_cell_type",
]


def pick_samples(obs: pd.DataFrame) -> pd.Index:
    """Pick each patient's first sample, if it has at least `N_CELLS` cells."""
    sizes = obs[CONDITION_COLUMN].value_counts()
    samples = obs.drop_duplicates("patient_id")[CONDITION_COLUMN]
    return pd.Index(samples[sizes.reindex(samples).to_numpy() >= N_CELLS])


def lr_genes() -> set[str]:
    """Collect every ligand and receptor gene, including complex subunits."""
    lr = import_ligand_receptor_pairs()
    return {
        gene
        for col in ("ligand", "receptor")
        for entry in lr[col].astype(str)
        for gene in entry.split("&")
    }


def variable_genes(counts: anndata.AnnData) -> np.ndarray:
    """Mask the `N_VARIABLE_GENES` most variable genes of log-normalized `counts`."""
    logged = counts.copy()
    sc.pp.normalize_total(logged)
    sc.pp.log1p(logged)
    sc.pp.highly_variable_genes(logged, n_top_genes=N_VARIABLE_GENES)
    return logged.var["highly_variable"].to_numpy()


def attach_celltypes(adata: anndata.AnnData) -> anndata.AnnData:
    """Join the ALAD cell-type annotations onto `adata.obs` if absent."""
    if "broad_cell_type" in adata.obs and "celltype" in adata.obs:
        return adata
    labels = pd.read_parquet(CELLTYPES_PATH)
    for col in labels.columns:
        if col not in adata.obs:
            adata.obs[col] = labels[col].reindex(adata.obs_names).to_numpy()
    return adata


def main() -> None:
    full = prepare_dataset(
        attach_celltypes(anndata.read_h5ad(FULL_DATA_PATH)),
        CONDITION_COLUMN,
        gene_threshold=0.001,
    )
    samples = pick_samples(full.obs)
    in_samples = full.obs[CONDITION_COLUMN].isin(samples).to_numpy()
    cells = cap_cells_per_condition(
        full.obs[CONDITION_COLUMN], N_CELLS, seed=SEED, eligible=in_samples
    )
    counts = full[cells].copy()
    genes = variable_genes(counts) | counts.var_names.isin(list(lr_genes()))
    counts = counts[:, genes]

    subset = anndata.AnnData(
        X=csr_array(counts.X).astype(np.int32),
        obs=counts.obs[OBS_COLUMNS].copy(),
        var=pd.DataFrame(index=counts.var_names),
    )
    SUBSET_PATH.parent.mkdir(exist_ok=True)
    subset.write_h5ad(SUBSET_PATH, compression="gzip")
    print(f"Wrote {subset.n_obs} cells by {subset.n_vars} genes to {SUBSET_PATH}")


if __name__ == "__main__":
    main()
