"""Dataset registry and cached loading for the CCC-RISE explorer app."""

import os
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import anndata
import pandas as pd
import yaml

from cccrise.factors import load_factors_netcdf, load_factors_to_anndata
from cccrise.import_data import import_alad

#: The app's copy of the paper results it reads (`sync_results`).
APP_DATA_DIR = Path(__file__).parent / "data"
#: Root of the results the app reads; `CCCRISE_RESULTS_DIR` points the app at
#: another copy laid out the same way.
RESULTS_DIR = Path(os.environ.get("CCCRISE_RESULTS_DIR", APP_DATA_DIR))
#: Suffix of the provenance sidecar written beside each results file.
PROVENANCE_SUFFIX = ".provenance.yaml"


def sidecar_path(path: Path) -> Path:
    """The provenance sidecar of the results file at `path`."""
    return path.with_name(path.stem + PROVENANCE_SUFFIX)


@dataclass(frozen=True)
class DatasetSpec:
    """Static metadata describing how to load and interpret one dataset."""

    key: str
    label: str
    raw_loader: Callable[[], anndata.AnnData]
    celltype_col: str
    condition_col: str
    group_col: str | None
    patient_col: str | None
    outcome_col: str | None
    #: Results files, relative to `RESULTS_DIR`: the canonical factors and the
    #: RISE, CPD, and CPD imputation rank-selection sweeps.
    factors_file: str
    rise_rank_file: str
    cpd_rank_file: str
    cpd_imputation_file: str
    #: Value of `group_col` treated as the reference class for the logistic
    #: regression weight summary, and the name given to every other value.
    #: None if no case/control grouping is defined for this dataset.
    control_label: str | None = None
    other_label: str | None = None

    @property
    def factors_path(self) -> Path:
        return RESULTS_DIR / self.factors_file

    @property
    def result_files(self) -> list[str]:
        """Every results file the app reads, each with its provenance sidecar."""
        files = [
            self.factors_file,
            self.rise_rank_file,
            self.cpd_rank_file,
            self.cpd_imputation_file,
        ]
        return [str(f) for name in files for f in (name, sidecar_path(Path(name)))]


DATASETS: dict[str, DatasetSpec] = {
    "alad": DatasetSpec(
        key="alad",
        label="ALAD Lung Transplant",
        raw_loader=import_alad,
        celltype_col="broad_cell_type",
        condition_col="dsco_id",
        group_col="ALADstatus",
        patient_col="patient_id",
        outcome_col="6monthcondition",
        factors_file="factors/bal_alad_factors.nc",
        rise_rank_file="rank_selection_results/rise_rank_alad.parquet",
        cpd_rank_file="rank_selection_results/cpd_rank_alad.parquet",
        cpd_imputation_file="rank_selection_results/cpd_imputation_alad.parquet",
        control_label="control",
        other_label="alad",
    ),
}


@dataclass(frozen=True)
class LoadedDataset:
    adata: anndata.AnnData
    spec: DatasetSpec
    #: Per-cell sender/receiver weights (`obsm["sc_B"]`/`obsm["rc_C"]`) are
    #: available -- recomputed from the raw data, so absent without it.
    #: Drives the Component Explorer's per-cell views.
    has_projections: bool
    #: 2D PaCMAP coordinates (`obsm["PaCMAP"]`) are available -- drives the
    #: Cell Projections tab. Stored in the factors file only when the fit ran
    #: PaCMAP, so tracked separately from `has_projections`.
    has_pacmap: bool


@lru_cache(maxsize=4)
def load_dataset(key: str) -> LoadedDataset:
    """Load a dataset's factor matrices, plus per-cell projections, sender/
    receiver weights and PaCMAP, which need the raw single-cell data
    (`load_raw_dataset`) to recompute; without it, only the factor matrices."""
    spec = DATASETS[key]
    raw = load_raw_dataset(key).adata
    adata = raw if raw is not None else load_factors_to_anndata(spec.factors_path)
    has_projections = "sc_B" in adata.obsm
    has_pacmap = "PaCMAP" in adata.obsm
    return LoadedDataset(
        adata=adata, spec=spec, has_projections=has_projections, has_pacmap=has_pacmap
    )


@lru_cache(maxsize=4)
def load_rise_factors(key: str) -> anndata.AnnData:
    """RISE (PARAFAC2) factors in the layout `scrise.plotting` expects: one
    obs row per condition and one var per gene."""
    spec = DATASETS[key]
    ds = load_factors_netcdf(spec.factors_path)
    conditions = ds.coords["condition"].values.astype(str)
    out = anndata.AnnData(
        obs=pd.DataFrame({spec.condition_col: conditions}, index=conditions),
        var=pd.DataFrame(index=ds.coords["gene"].values.astype(str)),
    )
    out.uns["Pf2_A"] = ds["pf2_A"].values
    out.uns["Pf2_B"] = ds["pf2_B"].values
    out.varm["Pf2_C"] = ds["pf2_C"].values
    return out


@dataclass(frozen=True)
class RawDataset:
    adata: anndata.AnnData | None
    error: str | None = None


@lru_cache(maxsize=4)
def load_raw_dataset(key: str) -> RawDataset:
    """Load raw single-cell expression for a dataset, cached for the life of
    the process. Needed for gene-level interaction heatmaps (actual
    expression values), the boot-time logistic regression fit (which
    needs real per-cell counts for its read-depth correction), and the
    per-cell projections `load_dataset` recomputes. Falls back gracefully if
    the raw file isn't available locally.

    The app's boot-time logreg fit (see `app.py`) calls this for every
    dataset up front, so in practice it's rarely "lazy" in a running
    server -- by the time a session opens an interaction heatmap, the raw
    data is normally already loaded and cached from that.
    """
    spec = DATASETS[key]
    try:
        raw = spec.raw_loader()
        return RawDataset(adata=load_factors_to_anndata(spec.factors_path, adata=raw))
    except (FileNotFoundError, OSError) as exc:
        return RawDataset(
            adata=None,
            error=(
                "Raw single-cell expression data for this dataset was not found "
                f"locally, so interaction heatmaps are unavailable ({exc})."
            ),
        )


@dataclass(frozen=True)
class RankSelection:
    """The paper's rank-selection sweeps (`cccrise-riserank` /
    `cccrise-cpdrank`). Each is None if its file is missing."""

    rise: pd.DataFrame | None
    #: The CPD sweep's production start (start 0), one row per rank.
    cpd: pd.DataFrame | None
    #: Every seeded start of the CPD sweep, one row per (rank, start).
    cpd_starts: pd.DataFrame | None
    #: The CPD sweep's imputation R2X, one row per (rank, fold split).
    cpd_imputation: pd.DataFrame | None
    #: RISE rank the CPD sweep's interaction tensor was built at.
    cpd_rise_rank: int | None


def _read_sweep(filename: str) -> pd.DataFrame | None:
    path = RESULTS_DIR / filename
    return pd.read_parquet(path) if path.exists() else None


@lru_cache(maxsize=4)
def load_rank_selection(key: str) -> RankSelection:
    spec = DATASETS[key]
    cpd_starts = _read_sweep(spec.cpd_rank_file)
    cpd, cpd_rise_rank = None, None
    if cpd_starts is not None:
        cpd = cpd_starts[cpd_starts["Start"] == 0]
        sidecar = sidecar_path(RESULTS_DIR / spec.cpd_rank_file)
        if sidecar.exists():
            cpd_rise_rank = yaml.safe_load(sidecar.read_text()).get("rise_rank")
    return RankSelection(
        rise=_read_sweep(spec.rise_rank_file),
        cpd=cpd,
        cpd_starts=cpd_starts,
        cpd_imputation=_read_sweep(spec.cpd_imputation_file),
        cpd_rise_rank=cpd_rise_rank,
    )
