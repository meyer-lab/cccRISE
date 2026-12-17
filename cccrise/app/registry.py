"""Register the datasets of the CCC-RISE Explorer and where their files live."""

import argparse
import os
import shutil
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from cccrise.app import style

#: Where downloaded results files are cached.
CACHE_DIR = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "cccrise"
#: Seconds a results download may stall before it is abandoned.
DOWNLOAD_TIMEOUT = 60


@dataclass(frozen=True)
class ResultsSource:
    """A directory of results files.

    Files are read from `local_dir` when present, as in a repository checkout.
    Otherwise they are downloaded once from `base_url` and cached in
    `cache_dir`.
    """

    #: None always downloads.
    local_dir: Path | None = None
    #: None reads `local_dir` only (a user's own results).
    base_url: str | None = None
    cache_dir: Path | None = None

    def fetch(self, relative: str) -> Path | None:
        """Return the local path of the file `relative`, or None if it is
        neither present nor downloadable."""
        if self.local_dir is not None:
            local = self.local_dir / relative
            if local.exists():
                return local
        if self.base_url is None or self.cache_dir is None:
            return None
        cached = self.cache_dir / relative
        if cached.exists() or download(f"{self.base_url}/{relative}", cached):
            return cached
        return None

    def require(self, relative: str) -> Path:
        """Return the local path of the file `relative`, or raise if it is
        neither present nor downloadable."""
        path = self.fetch(relative)
        if path is None:
            source = self.base_url or self.local_dir
            raise FileNotFoundError(f"Could not get {relative} from {source}.")
        return path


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
            if getattr(response, "length", None):  # bytes still owed
                raise ConnectionError(f"{url} ended early")
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        partial.unlink(missing_ok=True)
        return False
    partial.replace(dest)
    return True


def prune_cache() -> None:
    """Delete every results file the explorer has downloaded, for all releases."""
    argparse.ArgumentParser(description=prune_cache.__doc__).parse_args()
    shutil.rmtree(CACHE_DIR, ignore_errors=True)
    print(f"Deleted {CACHE_DIR}")


#: The commit that pins the paper's results and Explorer tables.
PAPER_RESULTS_COMMIT = "bdd957e95d8626e331d1822bc2c5907c6abe08ff"
#: The paper's factors and rank sweeps. `CCCRISE_RESULTS_DIR` reads them from a
#: local copy of the paper's results directory instead of downloading them.
# TODO: point at the paper repository once #335 moves the results there.
PAPER_RESULTS = ResultsSource(
    local_dir=Path(os.environ["CCCRISE_RESULTS_DIR"])
    if "CCCRISE_RESULTS_DIR" in os.environ
    else None,
    base_url="https://raw.githubusercontent.com/meyer-lab/cccRISE/"
    f"{PAPER_RESULTS_COMMIT}/cccrise/data",
    cache_dir=CACHE_DIR / "paper" / PAPER_RESULTS_COMMIT,
)
#: The paper's per-cell tables (`build_cells`), in the paper repository's
#: `app_data/`. `CCCRISE_APP_DATA_DIR` reads them from a local copy instead of
#: downloading them.
# TODO: point at the paper repository (`app_data`) once #335 moves the results there.
APP_DATA = ResultsSource(
    local_dir=Path(os.environ["CCCRISE_APP_DATA_DIR"])
    if "CCCRISE_APP_DATA_DIR" in os.environ
    else None,
    base_url="https://raw.githubusercontent.com/meyer-lab/cccRISE/"
    f"{PAPER_RESULTS_COMMIT}/app-data",
    cache_dir=CACHE_DIR / "paper" / PAPER_RESULTS_COMMIT / "app_data",
)
#: Suffix of the provenance file beside each results file.
PROVENANCE_SUFFIX = ".provenance.yaml"
#: Environment variable naming a YAML file of datasets to explore besides the
#: paper's (`load_config`; example in `docs/explorer_datasets.yaml`).
CONFIG_ENV = "CCCRISE_EXPLORER_DATASETS"
#: A config's per-cell tables directory, relative to the config, by default.
CONFIG_APP_DATA_DIR = "app_data"


def sidecar_path(path: Path) -> Path:
    """The provenance file of the results file at `path`."""
    return path.with_name(path.stem + PROVENANCE_SUFFIX)


@dataclass(frozen=True)
class DatasetSpec:
    """Describe how to load and show one dataset."""

    key: str
    label: str
    celltype_col: str
    condition_col: str
    #: The fit's factors file (`factors.save_ccc_rise_fit`).
    #: This and the other files are in `results` (or absolute).
    factors_file: str
    group_col: str | None = None
    patient_col: str | None = None
    #: Condition associations the Component Explorer tests, in the format of
    #: `ALAD_ASSOCIATIONS`.
    associations: list[dict[str, Any]] = field(default_factory=list)
    #: The RISE, CPD, and CPD imputation rank-selection sweeps
    #: (`rank_selection.save_rank_sweep`); None if not run.
    rise_rank_file: str | None = None
    cpd_rank_file: str | None = None
    cpd_imputation_file: str | None = None
    #: The .h5ad of the single-cell data the fit was made on, which only
    #: `build_cells` reads. None for the paper's datasets (their tables ship
    #: pre-built in the paper repository's `app_data/`).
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
    results: ResultsSource = PAPER_RESULTS
    #: Where `build_cells` writes its tables and the app reads them.
    app_data: ResultsSource = APP_DATA

    def __post_init__(self):
        names = [cfg["name"] for cfg in self.associations]
        if self.default_comparison not in (None, *names):
            raise ValueError(
                f"{self.key}: default_comparison {self.default_comparison!r} "
                f"is not among its associations {names}."
            )

    @property
    def factors_path(self) -> Path:
        """Local path of `factors_file`, downloaded if needed."""
        return self.results.require(self.factors_file)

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


PAPER_DATASETS: dict[str, DatasetSpec] = {
    "alad": DatasetSpec(
        key="alad",
        label="ALAD Lung Transplant",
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
    config. Per-cell tables go in `app_data_dir` (default: `app_data/` beside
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
        results=ResultsSource(local_dir=base),
        app_data=ResultsSource(local_dir=app_data_dir),
    )


def registered_datasets() -> dict[str, DatasetSpec]:
    """Return the paper's datasets plus those of the `CONFIG_ENV` config. A
    config dataset replaces a paper dataset with the same key."""
    config = os.environ.get(CONFIG_ENV)
    return PAPER_DATASETS | (load_config(Path(config)) if config else {})


DATASETS = registered_datasets()
