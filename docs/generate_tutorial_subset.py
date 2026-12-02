"""Build the tutorial's ALAD subset, `docs/data/alad_tutorial_subset.h5ad`, from
the full cohort (`FULL_DATA_PATH`), for a quick run of the tutorial
(`generate_tutorial_figures.py --subset`).

The subset keeps the raw counts of `N_CELLS` random cells from each sample
with at least that many (one sample per patient), and the
`N_VARIABLE_GENES` most variable genes plus every gene of a CellChat LR pair.
It is small enough for the tutorial's rank selection to run in minutes.
"""

from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.sparse import csr_array

from cccrise.ccc import get_genes_from_complexes
from cccrise.import_data import (
    cap_cells_per_condition,
    import_alad,
    import_ligand_receptor_pairs,
)

DATA_DIR = Path(__file__).parent / "data"
#: The full ALAD cohort, as downloaded from GEO (GSE000000, placeholder)
FULL_DATA_PATH = DATA_DIR / "BAL-scRNAseq.raw.h5ad"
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
    """Every sample with at least `N_CELLS` cells, one per patient."""
    sizes = obs[CONDITION_COLUMN].value_counts()
    samples = obs.drop_duplicates("patient_id")[CONDITION_COLUMN]
    return pd.Index(samples[sizes.reindex(samples).to_numpy() >= N_CELLS])


def lr_genes() -> set[str]:
    """Every ligand and receptor gene, complex subunits included."""
    ligands, ligand_units, receptors, receptor_units, _ = get_genes_from_complexes(
        import_ligand_receptor_pairs(), "&", ("ligand", "receptor")
    )
    return ligands | ligand_units | receptors | receptor_units


def variable_genes(counts: anndata.AnnData) -> np.ndarray:
    """Mask of the `N_VARIABLE_GENES` most variable genes of log-normalized
    `counts`."""
    logged = counts.copy()
    sc.pp.normalize_total(logged)
    sc.pp.log1p(logged)
    sc.pp.highly_variable_genes(logged, n_top_genes=N_VARIABLE_GENES)
    return logged.var["highly_variable"].to_numpy()


def main() -> None:
    full = import_alad(FULL_DATA_PATH, normalize=False)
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
    print(f"Wrote {subset.n_obs} cells x {subset.n_vars} genes to {SUBSET_PATH}")


if __name__ == "__main__":
    main()
