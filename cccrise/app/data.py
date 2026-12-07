"""Dataset registry and cached loading for the CCC-RISE explorer app."""

import argparse
import copy
import os
import shutil
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast

import anndata
import numpy as np
import pandas as pd
import xarray as xr
import yaml

from cccrise.app import style
from cccrise.associations import ALAD_ASSOCIATIONS, IBD_ASSOCIATIONS
from cccrise.ccc_rise import add_cell_embeddings
from cccrise.factors import load_factors_netcdf, load_factors_to_anndata
from cccrise.import_data import import_alad
from cccrise.runners.datasets import DATASETS as RUNNER_DATASETS
from cccrise.utils import correct_by_read_depth

#: Where downloaded results files are cached.
CACHE_DIR = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "cccrise"
#: Seconds a results download may stall before it is abandoned.
DOWNLOAD_TIMEOUT = 60
#: The repository tag matching the installed package, which pins the files
#: downloaded for it.
RELEASE_TAG = f"v{version('cccrise')}"


@dataclass(frozen=True)
class ResultsSource:
    """A directory of results files, read from `local_dir` when present (a
    repository checkout) and otherwise downloaded from `base_url` once and
    cached in `cache_dir`."""

    local_dir: Path
    base_url: str
    cache_dir: Path

    def fetch(self, relative: str) -> Path | None:
        """Local path of the file `relative`, or None if it is neither present
        nor downloadable."""
        local = self.local_dir / relative
        if local.exists():
            return local
        cached = self.cache_dir / relative
        if cached.exists() or download(f"{self.base_url}/{relative}", cached):
            return cached
        return None


def download(url: str, dest: Path) -> bool:
    """Download `url` to `dest` (whole or not at all); False if it fails."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    try:
        with (
            urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT) as response,
            partial.open("wb") as f,
        ):
            shutil.copyfileobj(response, f)
    except (urllib.error.URLError, TimeoutError):
        partial.unlink(missing_ok=True)
        return False
    partial.replace(dest)
    return True


def prune_cache() -> None:
    """`cccrise-prune-cache`: delete every results file the app has
    downloaded (`CACHE_DIR`), for all releases."""
    argparse.ArgumentParser(description=prune_cache.__doc__).parse_args()
    shutil.rmtree(CACHE_DIR, ignore_errors=True)
    print(f"Deleted {CACHE_DIR}")


#: The app's own per-cell tables (`build_cells`), in the repository's
#: `app-data/`, outside the package so they stay out of its install; an
#: installed package downloads them from its release's tag.
APP_DATA_DIR = Path(__file__).parents[2] / "app-data"
APP_DATA = ResultsSource(
    local_dir=APP_DATA_DIR,
    base_url="https://raw.githubusercontent.com/meyer-lab/cccRISE/"
    f"{RELEASE_TAG}/app-data",
    cache_dir=CACHE_DIR / RELEASE_TAG / "app-data",
)
#: The paper's results directory the app reads factors and rank sweeps from:
#: the paper's `cccrise/data`, here while the repositories are merged.
#: `CCCRISE_RESULTS_DIR` points the app at a checkout of the paper repository's
#: results laid out the same way.
PAPER_RESULTS_DIR = Path(
    os.environ.get("CCCRISE_RESULTS_DIR", Path(__file__).parents[1] / "data")
)
#: Suffix of the provenance sidecar written beside each results file.
PROVENANCE_SUFFIX = ".provenance.yaml"


def sidecar_path(path: Path) -> Path:
    """The provenance sidecar of the results file at `path`."""
    return path.with_name(path.stem + PROVENANCE_SUFFIX)


def paper_result(relative: str) -> Path:
    """Local path of the paper results file `relative` (to `PAPER_RESULTS_DIR`)."""
    return PAPER_RESULTS_DIR / relative


@dataclass(frozen=True)
class DatasetSpec:
    """Static metadata describing how to load and interpret one dataset."""

    key: str
    label: str
    #: Loads the single-cell data the fit was made on; only `build_cells`
    #: needs it.
    raw_loader: Callable[[], anndata.AnnData]
    celltype_col: str
    condition_col: str
    group_col: str | None
    patient_col: str | None
    #: Condition associations the Component Explorer tests (see
    #: `cccrise.associations`).
    associations: list[dict[str, Any]]
    #: Paper results files (`paper_result`): the canonical factors and the
    #: RISE, CPD, and CPD imputation rank-selection sweeps (None if the
    #: dataset's CPD sweep ran no imputation).
    factors_file: str
    rise_rank_file: str
    cpd_rank_file: str
    cpd_imputation_file: str | None
    #: Cells per condition `build_cells` keeps (None keeps them all),
    #: bounding the app's per-cell data.
    max_cells_per_condition: int | None = None

    @property
    def factors_path(self) -> Path:
        return paper_result(self.factors_file)

    @property
    def cells_file(self) -> str:
        """`build_cells`' per-cell table (in `APP_DATA`): condition, cell
        type, RISE projections, and PaCMAP coordinates (if the fit stored
        them), the last two as float16 (errors under 3e-4, invisible in the
        app)."""
        return f"cells_{self.key}.parquet"

    @property
    def conditions_file(self) -> str:
        """`build_cells`' per-condition table (in `APP_DATA`): read depth and
        the obs columns the app groups conditions by, in the factors file's
        condition order."""
        return f"conditions_{self.key}.parquet"

    @property
    def cells_path(self) -> Path:
        """Where `build_cells` writes `cells_file`."""
        return APP_DATA_DIR / self.cells_file

    @property
    def conditions_path(self) -> Path:
        """Where `build_cells` writes `conditions_file`."""
        return APP_DATA_DIR / self.conditions_file

    @property
    def condition_columns(self) -> list[str]:
        """Condition-level obs columns the app reads: its groupings, patient,
        association, and condition strip columns."""
        columns = [self.group_col, self.patient_col]
        columns += [cfg["group_column"] for cfg in self.associations]
        columns += list(style.CONDITION_STRIPS[self.key])
        return list(dict.fromkeys(c for c in columns if c is not None))


DATASETS: dict[str, DatasetSpec] = {
    "alad": DatasetSpec(
        key="alad",
        label="ALAD Lung Transplant",
        raw_loader=import_alad,
        celltype_col="broad_cell_type",
        condition_col="dsco_id",
        group_col="ALADstatus",
        patient_col="patient_id",
        associations=ALAD_ASSOCIATIONS,
        factors_file="factors/bal_alad_factors.nc",
        rise_rank_file="rank_selection_results/rise_rank_alad.parquet",
        cpd_rank_file="rank_selection_results/cpd_rank_alad.parquet",
        cpd_imputation_file="rank_selection_results/cpd_imputation_alad.parquet",
    ),
    "ibd": DatasetSpec(
        key="ibd",
        label="IBDverse Crohn's Disease",
        # The capped, mesenchyme-excluded cohort the canonical IBD fit used
        raw_loader=RUNNER_DATASETS["ibd"].load,
        celltype_col="broad_cell_type",
        condition_col="sanger_sample_id",
        group_col="inflammation_status",
        patient_col=None,
        associations=IBD_ASSOCIATIONS,
        factors_file="factors/ibd_ti_factors.nc",
        rise_rank_file="rank_selection_results/rise_rank_ibd.parquet",
        cpd_rank_file="rank_selection_results/cpd_rank_ibd.parquet",
        cpd_imputation_file=None,
        # ~100k of the fit's ~630k cells, about twice ALAD's 51k
        max_cells_per_condition=300,
    ),
}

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


@lru_cache(maxsize=4)
def load_dataset(key: str) -> LoadedDataset:
    """A dataset's factor matrices (`uns`), plus, from `build_cells`' tables,
    one obs row per cell with its condition's metadata, its RISE projections,
    sender/receiver weights and PaCMAP (`obsm`), and the read-depth-corrected
    condition loadings (`uns["A_corrected"]`); without those tables, only the
    factor matrices."""
    spec = DATASETS[key]
    factors = load_factors_to_anndata(spec.factors_path)
    cells_path = APP_DATA.fetch(spec.cells_file)
    conditions_path = APP_DATA.fetch(spec.conditions_file)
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
    return LoadedDataset(adata, spec, has_projections=True, has_pacmap=has_pacmap)


@lru_cache(maxsize=4)
def load_factors(key: str) -> xr.Dataset:
    """A dataset's RISE (`pf2_*`) and CPD (`cp_*`) factor matrices."""
    return load_factors_netcdf(DATASETS[key].factors_path)


def condition_groups(ds: LoadedDataset, columns) -> pd.DataFrame | None:
    """`columns` of `ds`'s condition-level obs, indexed by condition, or None
    if the obs lack any (e.g. without `build_cells`' tables)."""
    obs = cast(pd.DataFrame, ds.adata.obs)
    if not set(columns) <= set(obs.columns):
        return None
    condition_col = ds.spec.condition_col
    obs = obs.drop_duplicates(condition_col)
    return obs.set_index(obs[condition_col].astype(str).to_numpy())[list(columns)]


def read_depth_corrected(adata: anndata.AnnData) -> anndata.AnnData:
    """`load_dataset`'s `adata` with its read-depth-corrected condition
    loadings as `uns["A"]`, for the ANOVA (with `read_depth_correct=False`)."""
    out = copy.copy(adata)
    out.uns = {**adata.uns, "A": adata.uns["A_corrected"]}
    return out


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


def _read_sweep(filename: str | None) -> pd.DataFrame | None:
    if filename is None:
        return None
    path = paper_result(filename)
    return pd.read_parquet(path) if path.exists() else None


@lru_cache(maxsize=4)
def load_rank_selection(key: str) -> RankSelection:
    spec = DATASETS[key]
    cpd_starts = _read_sweep(spec.cpd_rank_file)
    cpd, cpd_rise_rank = None, None
    if cpd_starts is not None:
        cpd = cpd_starts[cpd_starts["Start"] == 0]
        sidecar = sidecar_path(paper_result(spec.cpd_rank_file))
        if sidecar.exists():
            cpd_rise_rank = yaml.safe_load(sidecar.read_text()).get("rise_rank")
    return RankSelection(
        rise=_read_sweep(spec.rise_rank_file),
        cpd=cpd,
        cpd_starts=cpd_starts,
        cpd_imputation=_read_sweep(spec.cpd_imputation_file),
        cpd_rise_rank=cpd_rise_rank,
    )
