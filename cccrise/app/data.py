"""Register and load the datasets of the CCC-RISE Explorer."""

import argparse
import copy
import os
import shutil
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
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
from cccrise.ccc_rise import add_cell_embeddings
from cccrise.factors import load_factors_netcdf, load_factors_to_anndata
from cccrise.rank_selection import distinct_minima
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
    """A directory of results files.

    Files are read from `local_dir` when present, as in a repository checkout.
    Otherwise they are downloaded once from `base_url` and cached in
    `cache_dir`.
    """

    local_dir: Path
    #: None reads `local_dir` only (a user's own results).
    base_url: str | None = None
    cache_dir: Path | None = None

    def fetch(self, relative: str) -> Path | None:
        """Return the local path of the file `relative`, or None if it is
        neither present nor downloadable."""
        local = self.local_dir / relative
        if local.exists():
            return local
        if self.base_url is None or self.cache_dir is None:
            return None
        cached = self.cache_dir / relative
        if cached.exists() or download(f"{self.base_url}/{relative}", cached):
            return cached
        return None


def download(url: str, dest: Path) -> bool:
    """Download `url` to `dest`, whole or not at all. Return False on failure."""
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
    """Delete every results file the explorer has downloaded, for all releases."""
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
#: Environment variable naming a YAML file of datasets to explore besides the
#: paper's (`load_config`; example in `docs/explorer_datasets.yaml`).
CONFIG_ENV = "CCCRISE_EXPLORER_DATASETS"
#: A config's per-cell tables directory, relative to the config, by default.
CONFIG_APP_DATA_DIR = "app-data"


def sidecar_path(path: Path) -> Path:
    """The provenance sidecar of the results file at `path`."""
    return path.with_name(path.stem + PROVENANCE_SUFFIX)


@dataclass(frozen=True)
class DatasetSpec:
    """Describe how to load and show one dataset."""

    key: str
    label: str
    celltype_col: str
    condition_col: str
    #: The fit's factors file (`factors.save_ccc_rise_fit` / `cccrise-run`).
    #: This and the other files are relative to `results_dir` (or absolute).
    factors_file: str
    group_col: str | None = None
    patient_col: str | None = None
    #: Condition associations the Component Explorer tests, in the format of
    #: `ALAD_ASSOCIATIONS`.
    associations: list[dict[str, Any]] = field(default_factory=list)
    #: The RISE, CPD, and CPD imputation rank-selection sweeps
    #: (`cccrise-riserank` / `cccrise-cpdrank`); None if not run.
    rise_rank_file: str | None = None
    cpd_rank_file: str | None = None
    cpd_imputation_file: str | None = None
    #: The single-cell data the fit was made on, which only `build_cells`
    #: reads: a loader, or else an .h5ad file.
    raw_loader: Callable[[], anndata.AnnData] | None = None
    adata_file: str | None = None
    #: Cells per condition `build_cells` keeps (None keeps them all),
    #: bounding the app's per-cell data.
    max_cells_per_condition: int | None = None
    #: Color strips beside condition factor matrices: obs column -> (legend
    #: title, {level: color}, or None to color its levels automatically).
    #: None draws one strip of `group_col`.
    condition_strips: Mapping[str, tuple[str, Mapping | None]] | None = None
    #: Cell types in color order (so each keeps its color across datasets'
    #: subsets); unlisted ones follow alphabetically.
    cell_types: tuple[str, ...] = ()
    #: Association shown first (None: the first) and the Cross-component
    #: Comparison's first (x, y) components (None: 1 and 2).
    default_comparison: str | None = None
    default_components: tuple[int, int] | None = None
    results_dir: Path = PAPER_RESULTS_DIR
    #: Where `build_cells` writes its tables and the app reads them.
    app_data: ResultsSource = APP_DATA

    def __post_init__(self):
        names = [cfg["name"] for cfg in self.associations]
        if self.default_comparison not in (None, *names):
            raise ValueError(
                f"{self.key}: default_comparison {self.default_comparison!r} "
                f"is not among its associations {names}."
            )

    def path(self, relative: str) -> Path:
        """Return the local path of the results file `relative`."""
        return self.results_dir / relative

    @property
    def factors_path(self) -> Path:
        return self.path(self.factors_file)

    def load_raw(self) -> anndata.AnnData:
        """Load the single-cell data the fit was made on."""
        if self.raw_loader is not None:
            return self.raw_loader()
        if self.adata_file is None:
            raise ValueError(f"{self.key}: set raw_loader or adata_file.")
        return anndata.read_h5ad(self.path(self.adata_file))

    @property
    def strips(self) -> Mapping[str, tuple[str, Mapping | None]]:
        if self.condition_strips is not None:
            return self.condition_strips
        return (
            {} if self.group_col is None else {self.group_col: (self.group_col, None)}
        )

    @property
    def cells_file(self) -> str:
        """`build_cells`' per-cell table (in `app_data`): condition, cell
        type, RISE projections, and PaCMAP coordinates (if the fit stored
        them), the last two as float16 (errors under 3e-4, invisible in the
        app)."""
        return f"cells_{self.key}.parquet"

    @property
    def conditions_file(self) -> str:
        """`build_cells`' per-condition table (in `app_data`): read depth and
        the obs columns the app groups conditions by, in the factors file's
        condition order."""
        return f"conditions_{self.key}.parquet"

    @property
    def cells_path(self) -> Path:
        """Where `build_cells` writes `cells_file`."""
        return self.app_data.local_dir / self.cells_file

    @property
    def conditions_path(self) -> Path:
        """Where `build_cells` writes `conditions_file`."""
        return self.app_data.local_dir / self.conditions_file

    @property
    def condition_columns(self) -> list[str]:
        """Condition-level obs columns the app reads: its groupings, patient,
        association, and condition strip columns."""
        columns = [self.group_col, self.patient_col]
        columns += [cfg["group_column"] for cfg in self.associations]
        columns += list(self.strips)
        return list(dict.fromkeys(c for c in columns if c is not None))


#: Outcome associations tested against every CPD component: `name` labels the
#: row, `group_column` is the condition-level `obs` column, and the optional
#: `levels` / `mapping` / `control_label` / `other_label` regroup it (see
#: `anova.prepare_group_labels`).
ALAD_ASSOCIATIONS: list[dict[str, Any]] = [
    {
        "name": "Control vs. ALAD (All)",
        "group_column": "ALADstatus",
        "control_label": "control",
        "other_label": "alad",
    },
    {
        "name": "ALAD Status (3-Way)",
        "group_column": "ALADstatus",
    },
    {
        "name": "6-Month Outcome (4-Way)",
        "group_column": "6monthcondition",
    },
    # CLAD among survivors; death against every survivor
    {
        "name": "6-Month CLAD vs. Stable/Recovered",
        "group_column": "6monthcondition",
        "mapping": {
            "CLAD": "CLAD",
            "No CLAD/Stable": "Stable/Recovered",
            "No CLAD/Recovered": "Stable/Recovered",
        },
        "control_label": "Stable/Recovered",
    },
    {
        "name": "6-Month Died vs. Alive",
        "group_column": "6monthcondition",
        "mapping": {
            "Died": "Died",
            "CLAD": "Alive",
            "No CLAD/Stable": "Alive",
            "No CLAD/Recovered": "Alive",
        },
        "control_label": "Alive",
    },
    # The one No CLAD/Declined sample fits none of the four groups and is left out
    {
        "name": "1-Year Outcome (4-Way)",
        "group_column": "1yearcondition",
        "mapping": {
            "No CLAD/Stable": "No CLAD/Stable",
            "No CLAD/Recovered": "No CLAD/Recovered",
            "Recovered": "No CLAD/Recovered",
            "CLAD/Declined": "CLAD",
            "CLAD/Stable": "CLAD",
            "Died": "Died",
        },
    },
    {
        "name": "1-Year CLAD vs. No CLAD",
        "group_column": "1yearcondition",
        "mapping": {
            "CLAD/Declined": "CLAD",
            "CLAD/Stable": "CLAD",
            "No CLAD/Stable": "No CLAD",
            "No CLAD/Recovered": "No CLAD",
            "No CLAD/Declined": "No CLAD",
            "Recovered": "No CLAD",
        },
        "control_label": "No CLAD",
    },
    {
        "name": "1-Year Died vs. Alive",
        "group_column": "1yearcondition",
        "mapping": {
            "Died": "Died",
            "CLAD/Declined": "Alive",
            "CLAD/Stable": "Alive",
            "No CLAD/Stable": "Alive",
            "No CLAD/Recovered": "Alive",
            "No CLAD/Declined": "Alive",
            "Recovered": "Alive",
        },
        "control_label": "Alive",
    },
    {
        "name": "Acute Rejection (Yes vs. No)",
        "group_column": "rejection.y",
        "levels": ["no", "yes"],
        "control_label": "no",
    },
]

#: IBD inflammation-status associations, as `ALAD_ASSOCIATIONS`
IBD_ASSOCIATIONS: list[dict[str, Any]] = [
    {"name": "Inflammation status (3-way)", "group_column": "inflammation_status"},
    {
        "name": "Healthy vs. CD",
        "group_column": "inflammation_status",
        "control_label": "Healthy",
        "other_label": "CD",
    },
    {
        "name": "CD uninflamed vs. inflamed",
        "group_column": "inflammation_status",
        "levels": ["CD_uninflamed", "CD_inflamed"],
        "control_label": "CD_uninflamed",
    },
]


def _load_paper_alad() -> anndata.AnnData:
    from cccrise.runners.cohorts import import_alad

    return import_alad()


def _load_paper_ibd() -> anndata.AnnData:
    from cccrise.runners.datasets import DATASETS

    return DATASETS["ibd"].load()


PAPER_DATASETS: dict[str, DatasetSpec] = {
    "alad": DatasetSpec(
        key="alad",
        label="ALAD Lung Transplant",
        raw_loader=_load_paper_alad,
        celltype_col="broad_cell_type",
        condition_col="dsco_id",
        group_col="ALADstatus",
        patient_col="patient_id",
        associations=ALAD_ASSOCIATIONS,
        factors_file="factors/bal_alad_factors.nc",
        rise_rank_file="rank_selection_results/rise_rank_alad.parquet",
        cpd_rank_file="rank_selection_results/cpd_rank_alad.parquet",
        cpd_imputation_file="rank_selection_results/cpd_imputation_alad.parquet",
        condition_strips=style.CONDITION_STRIPS["alad"],
        cell_types=tuple(style.CELL_TYPES["alad"]),
        default_comparison="6-Month Outcome (4-Way)",
        default_components=(1, 6),
    ),
    "ibd": DatasetSpec(
        key="ibd",
        label="IBDverse Crohn's Disease",
        # The capped, mesenchyme-excluded cohort the canonical IBD fit used
        raw_loader=_load_paper_ibd,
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
        condition_strips=style.CONDITION_STRIPS["ibd"],
        cell_types=tuple(style.CELL_TYPES["ibd"]),
        default_comparison="CD uninflamed vs. inflamed",
        default_components=(3, 4),
    ),
}


def load_config(path: Path) -> dict[str, DatasetSpec]:
    """Load the datasets of a config YAML, keyed by dataset.

    Each entry gives `DatasetSpec` fields. File paths are relative to the
    config. Per-cell tables go in `app_data_dir` (default: `app-data/` beside
    the config). See `docs/explorer_datasets.yaml` for an example.
    """
    base = path.resolve().parent
    return {
        key: config_spec(key, dict(entry), base)
        for key, entry in yaml.safe_load(path.read_text()).items()
    }


def config_spec(key: str, entry: dict[str, Any], base: Path) -> DatasetSpec:
    """Build the `DatasetSpec` of one config entry."""
    app_data_dir = base / entry.pop("app_data_dir", CONFIG_APP_DATA_DIR)
    strips = entry.pop("condition_strips", None)
    if strips is not None:
        strips = {
            column: ((s or {}).get("title", column), (s or {}).get("colors"))
            for column, s in strips.items()
        }
    components = entry.pop("default_components", None)
    cell_types = tuple(entry.pop("cell_types", ()))
    return DatasetSpec(
        key=key,
        **entry,
        condition_strips=strips,
        cell_types=cell_types,
        default_components=None if components is None else tuple(components),
        results_dir=base,
        app_data=ResultsSource(local_dir=app_data_dir),
    )


def registered_datasets() -> dict[str, DatasetSpec]:
    """Return the paper's datasets whose factors are present, plus those of
    the `CONFIG_ENV` config. A config dataset replaces a paper dataset with the
    same key."""
    datasets = {k: s for k, s in PAPER_DATASETS.items() if s.factors_path.exists()}
    if config := os.environ.get(CONFIG_ENV):
        datasets |= load_config(Path(config))
    return datasets


DATASETS = registered_datasets()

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

    `cccrise-riserank`, `cccrise-cpdrank`, or `rank_selection.save_rank_sweep`
    write the sweeps.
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
    path = spec.path(filename)
    return pd.read_parquet(path) if path.exists() else None


def cpd_sweep_metadata(path: Path, sweep: pd.DataFrame) -> dict[str, Any]:
    """Return the RISE rank and start FMS file name of the CPD sweep at
    `path`. `save_rank_sweep` stores them in the file's attrs, and
    `cccrise-cpdrank` in its provenance sidecar."""
    sidecar = sidecar_path(path)
    provenance = yaml.safe_load(sidecar.read_text()) if sidecar.exists() else {}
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
        path = spec.path(spec.cpd_rank_file)
        cpd = cpd_starts[cpd_starts["Start"] == 0]
        metadata = cpd_sweep_metadata(path, cpd_starts)
        cpd_rise_rank = metadata["rise_rank"]
        if metadata["start_fms"] is not None:
            fms_path = path.with_name(metadata["start_fms"])
            if fms_path.exists():
                r2x = cpd_starts.set_index(["Rank", "Seed"])["FitR2X"]
                cpd_minima = distinct_minima(pd.read_parquet(fms_path), r2x)
    return RankSelection(
        rise=_read_sweep(spec, spec.rise_rank_file),
        cpd=cpd,
        cpd_starts=cpd_starts,
        cpd_minima=cpd_minima,
        cpd_imputation=_read_sweep(spec, spec.cpd_imputation_file),
        cpd_rise_rank=cpd_rise_rank,
    )
