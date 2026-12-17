"""Load the data of the CCC-RISE Explorer's registered datasets."""

import copy
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

import anndata
import numpy as np
import pandas as pd
import xarray as xr
import yaml
from scipy.sparse import csr_array

from cccrise.app import style
from cccrise.app.registry import DATASETS, DatasetSpec, sidecar_path
from cccrise.ccc_rise import add_cell_embeddings
from cccrise.factors import load_factors_netcdf, load_factors_to_anndata
from cccrise.import_data import add_cond_idxs, cap_cells_per_condition
from cccrise.rank_selection import distinct_minima
from cccrise.utils import correct_by_read_depth

#: `build_cells`' column names
PROJECTION_PREFIX = "Projection "
PACMAP_COLUMNS = ["PaCMAP 1", "PaCMAP 2"]


@dataclass(frozen=True)
class LoadedDataset:
    adata: anndata.AnnData
    spec: DatasetSpec
    #: Per-cell projections and sender/receiver weights (`obsm["projections"]`,
    #: `obsm["sc_B"]`/`obsm["rc_C"]`) and the condition metadata are
    #: available -- from `build_cells`' tables, so absent without them.
    #: Drives the Component Explorer's condition associations and per-cell
    #: views.
    has_projections: bool
    #: 2D PaCMAP coordinates (`obsm["PaCMAP"]`) are available -- drives the
    #: Component Explorer's PaCMAPs. Stored only when the fit ran PaCMAP, so
    #: tracked separately from `has_projections`.
    has_pacmap: bool
    #: {cell type: color} of the cells' types (`style.cell_type_colors`).
    celltype_colors: dict[str, str] = field(default_factory=dict)


@lru_cache(maxsize=4)
def load_dataset(key: str) -> LoadedDataset:
    """Load the factor matrices of a dataset, plus its per-cell data if built.

    The factor matrices go in `uns`. With the per-cell tables of `build_cells`,
    obs gets one row per cell with its condition metadata. `obsm` gets the RISE
    projections, the per-cell sender and receiver weights, and the PaCMAP.
    `uns["A_corrected"]` gets the condition loadings corrected for read depth.
    """
    spec = DATASETS[key]
    factors = load_factors_to_anndata(spec.factors_path)
    cells_path = spec.app_data.fetch(spec.cells_file)
    conditions_path = spec.app_data.fetch(spec.conditions_file)
    if cells_path is None or conditions_path is None:
        return LoadedDataset(factors, spec, has_projections=False, has_pacmap=False)
    cells = pd.read_parquet(cells_path)
    conditions = pd.read_parquet(conditions_path).set_index(spec.condition_col)
    names = factors.obs[spec.condition_col].astype(str).to_numpy()
    assert np.array_equal(conditions.index.astype(str), names), "condition order"

    obs = conditions.drop(columns="Read depth").loc[cells[spec.condition_col]]
    obs = obs.reset_index().assign(**{spec.celltype_col: cells[spec.celltype_col]})
    projections = cells.filter(like=PROJECTION_PREFIX).to_numpy(dtype=np.float32)
    obsm: dict[str, Any] = {"projections": projections}
    if has_pacmap := set(PACMAP_COLUMNS) <= set(cells.columns):
        obsm["PaCMAP"] = cells[PACMAP_COLUMNS].to_numpy(dtype=np.float32)
    A = factors.uns["A"]
    corrected = correct_by_read_depth(A, conditions["Read depth"].to_numpy())
    adata = anndata.AnnData(
        obs=obs, obsm=obsm, uns={**factors.uns, "A_corrected": corrected}
    )
    adata = add_cell_embeddings(adata, factors.uns["B"], factors.uns["C"])
    colors = style.cell_type_colors(spec.cell_types, cells[spec.celltype_col])
    return LoadedDataset(adata, spec, True, has_pacmap, colors)


@lru_cache(maxsize=4)
def load_factors(key: str) -> xr.Dataset:
    """Load the RISE (`pf2_*`) and CPD (`cpd_*`) factor matrices of a dataset."""
    return load_factors_netcdf(DATASETS[key].factors_path)


def condition_groups(ds: LoadedDataset, columns) -> pd.DataFrame | None:
    """Return the condition-level obs `columns` of `ds`, indexed by condition.

    Return None if obs lacks any of them, e.g., without the per-cell tables.
    """
    obs = cast(pd.DataFrame, ds.adata.obs)
    if not set(columns) <= set(obs.columns):
        return None
    condition_col = ds.spec.condition_col
    obs = obs.drop_duplicates(condition_col)
    return obs.set_index(obs[condition_col].astype(str).to_numpy())[list(columns)]


def read_depth_corrected(adata: anndata.AnnData) -> anndata.AnnData:
    """Swap the read-depth-corrected condition loadings into `uns["A"]`.

    Pass the result to the ANOVA with `read_depth_correct=False`.
    """
    out = copy.copy(adata)
    out.uns = {**adata.uns, "A": adata.uns["A_corrected"]}
    return out


@dataclass(frozen=True)
class RankSelection:
    """The rank-selection sweeps of a dataset, each None if its file is missing.

    `rank_selection.save_rank_sweep` writes the sweeps.
    """

    rise: pd.DataFrame | None
    #: The CPD sweep's production start (start 0), one row per rank.
    cpd: pd.DataFrame | None
    #: Every seeded start of the CPD sweep, one row per (rank, start).
    cpd_starts: pd.DataFrame | None
    #: The distinct solutions the CPD sweep's starts reach, one row per
    #: (rank, solution), as `rank_selection.distinct_minima`.
    cpd_minima: pd.DataFrame | None
    #: The CPD sweep's imputation R2X, one row per (rank, fold split).
    cpd_imputation: pd.DataFrame | None
    #: RISE rank the CPD sweep's interaction tensor was built at.
    cpd_rise_rank: int | None


def _read_sweep(spec: DatasetSpec, filename: str | None) -> pd.DataFrame | None:
    if filename is None:
        return None
    path = spec.results.fetch(filename)
    return None if path is None else pd.read_parquet(path)


def cpd_sweep_metadata(
    spec: DatasetSpec, cpd_rank_file: Path, sweep: pd.DataFrame
) -> dict[str, Any]:
    """Return the RISE rank and start FMS file name of a CPD `sweep`.

    `save_rank_sweep` stores them in the file's attrs. The paper's sweeps store
    them in a provenance file beside the sweep.
    """
    sidecar = spec.results.fetch(str(sidecar_path(cpd_rank_file)))
    provenance = {} if sidecar is None else yaml.safe_load(sidecar.read_text())
    return {
        "rise_rank": provenance.get("rise_rank"),
        "start_fms": provenance.get("files", {}).get("start_fms"),
    } | {k: sweep.attrs[k] for k in ("rise_rank", "start_fms") if k in sweep.attrs}


@lru_cache(maxsize=4)
def load_rank_selection(key: str) -> RankSelection:
    spec = DATASETS[key]
    cpd_starts = _read_sweep(spec, spec.cpd_rank_file)
    cpd, cpd_minima, cpd_rise_rank = None, None, None
    if cpd_starts is not None:
        assert spec.cpd_rank_file is not None
        path = Path(spec.cpd_rank_file)
        cpd = cpd_starts[cpd_starts["Start"] == 0]
        metadata = cpd_sweep_metadata(spec, path, cpd_starts)
        cpd_rise_rank = metadata["rise_rank"]
        if metadata["start_fms"] is not None:
            start_fms = _read_sweep(spec, str(path.with_name(metadata["start_fms"])))
            if start_fms is not None:
                r2x = cpd_starts.set_index(["Rank", "Seed"])["FitR2X"]
                cpd_minima = distinct_minima(start_fms, r2x)
    return RankSelection(
        rise=_read_sweep(spec, spec.rise_rank_file),
        cpd=cpd,
        cpd_starts=cpd_starts,
        cpd_minima=cpd_minima,
        cpd_imputation=_read_sweep(spec, spec.cpd_imputation_file),
        cpd_rise_rank=cpd_rise_rank,
    )


# =============================================================================
# Single-cell data, which only `build_cells` reads
#
# The ALAD and IBD loaders reproduce the cells, genes, and normalization of the
# published fits, which `factors.compute_cell_projections` checks against each
# factors file.
# =============================================================================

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


def load_raw(spec: DatasetSpec) -> anndata.AnnData:
    """Load the single-cell data the fit of `spec` was made on."""
    if spec.adata_file is not None:
        return anndata.read_h5ad(spec.results.require(spec.adata_file))
    if spec.key not in COHORT_LOADERS:
        raise ValueError(f"{spec.key}: set adata_file.")
    return COHORT_LOADERS[spec.key]()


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


#: Loaders of the paper's single-cell data, by dataset.
COHORT_LOADERS = {"alad": load_alad, "ibd": load_ibd}
