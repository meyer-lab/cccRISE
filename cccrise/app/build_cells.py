"""Build the per-cell tables of the CCC-RISE Explorer from single-cell data.

The RISE projections of each condition need every cell the fit used, so this
command loads all of them once. The app then reads only the tables and runs
without the single-cell data. Re-run it after you refit a dataset:

    cccrise-explorer-build --config DATASETS.yaml [--dataset KEY ...]
"""

import argparse
import hashlib
import subprocess
from collections.abc import Mapping
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast

import anndata
import numpy as np
import pandas as pd
import yaml

from cccrise.app.data import PACMAP_COLUMNS, PROJECTION_PREFIX, load_raw
from cccrise.app.registry import DatasetSpec, load_config, sidecar_path
from cccrise.factors import load_factors_netcdf, load_factors_to_anndata
from cccrise.import_data import cap_cells_per_condition
from cccrise.utils import condition_read_depths

REPO_ROOT = Path(__file__).parents[2]
#: Seed of `cap_cells_per_condition`'s draw of the cells kept
SEED = 0


def build(
    spec: DatasetSpec,
    pacmap_from: Path | None = None,
    adata: anndata.AnnData | None = None,
) -> None:
    """Write the per-cell and per-condition tables of `spec`.

    Take the PaCMAP from `pacmap_from` if given, a factors file of a refit of
    the same cells. Pass `adata` directly if the single-cell data was already
    loaded; otherwise it is read from `spec.adata_file`.
    """
    adata = load_factors_to_anndata(
        spec.factors_path,
        adata=load_raw(spec) if adata is None else adata,
        condition_column=spec.condition_col,
    )
    obs = cast(pd.DataFrame, adata.obs)
    # The factors file's condition order, which `condition_read_depths` follows
    names = load_factors_netcdf(spec.factors_path).coords["condition"].values
    conditions = (
        obs.drop_duplicates(spec.condition_col)
        .set_index(obs[spec.condition_col].drop_duplicates().astype(str).to_numpy())
        .loc[names.astype(str), spec.condition_columns]
        .rename_axis(spec.condition_col)
        .assign(**{"Read depth": condition_read_depths(adata)})
    )

    keep = np.ones(adata.n_obs, dtype=bool)
    if spec.max_cells_per_condition is not None:
        keep = cap_cells_per_condition(
            obs[spec.condition_col], spec.max_cells_per_condition, seed=SEED
        )
    projections = np.asarray(adata.obsm["projections"], dtype=np.float16)[keep]
    cells = pd.DataFrame(
        {
            spec.condition_col: obs[spec.condition_col].astype(str).to_numpy()[keep],
            spec.celltype_col: obs[spec.celltype_col].astype(str).to_numpy()[keep],
        }
        | {
            f"{PROJECTION_PREFIX}{i + 1}": projections[:, i]
            for i in range(projections.shape[1])
        }
    )
    pacmap_fields = {}
    if pacmap_from is not None:
        pacmap, cosine = _refit_pacmap(spec, pacmap_from)
        pacmap_fields = {
            "pacmap_sha256": sha256_file(pacmap_from),
            "pacmap_note": (
                f"{spec.factors_file} stores no PaCMAP (its fit ran without "
                "one), so the PaCMAP columns come from a refit of the same "
                "cells with it, at the fit's ranks and seed. Every RISE and CPD "
                "factor component of the refit matches the fit's to the "
                "cosine below, so the PaCMAP lays out these cells' "
                "projections. The refit itself (sha256 above) is not kept: "
                "beyond those coordinates it only duplicates the fit, and the "
                "per-cell data the app needs is all in these tables, so no "
                "factors file here holds per-cell data."
            ),
            "refit_min_component_cosine": round(cosine, 6),
        }
    else:
        pacmap = adata.obsm.get("PaCMAP")
    if pacmap is not None:
        cells[PACMAP_COLUMNS] = np.asarray(pacmap, dtype=np.float16)[keep]

    provenance = {
        "dataset": spec.key,
        "factors_file": spec.factors_file,
        "factors_sha256": sha256_file(spec.factors_path),
        **pacmap_fields,
        "max_cells_per_condition": spec.max_cells_per_condition,
        "seed": SEED,
        "command": "cccrise-explorer-build"
        + (f" --dataset {spec.key} --pacmap-from <refit>" if pacmap_from else ""),
    }
    app_data_dir = cast(Path, spec.app_data.local_dir)  # always set
    app_data_dir.mkdir(parents=True, exist_ok=True)
    for filename, table in (
        (spec.conditions_file, conditions.reset_index()),
        (spec.cells_file, cells),
    ):
        path = app_data_dir / filename
        table.to_parquet(path, index=False, compression="zstd")
        write_provenance(path, provenance)
        print(f"Wrote {path} ({len(table)} rows)", flush=True)


#: Smallest cosine between a refit's factor components and the fit's that
#: `--pacmap-from` accepts
MIN_REFIT_COSINE = 0.999
FACTOR_MATRICES = ("pf2_A", "pf2_C", "cpd_A", "cpd_B", "cpd_C", "cpd_D")


def _refit_pacmap(spec: DatasetSpec, path: Path) -> tuple[np.ndarray, float]:
    """The per-cell PaCMAP stored in the factors file at `path`, a refit of
    `spec`'s fit on the same cells in the same order, and the smallest cosine
    between the two fits' factor components (at least `MIN_REFIT_COSINE`)."""
    refit = load_factors_netcdf(path)
    fit = load_factors_netcdf(spec.factors_path)
    key = "cell_ids_sha256"
    if refit.attrs[key] != fit.attrs[key]:
        raise ValueError(
            f"{path} was not fit on the same cells as {spec.factors_file}."
        )
    cosine = min(
        float(
            np.min(
                (a * b).sum(0) / (np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0))
            )
        )
        for a, b in (
            (fit[m].values.astype(float), refit[m].values.astype(float))
            for m in FACTOR_MATRICES
        )
    )
    if cosine < MIN_REFIT_COSINE:
        raise ValueError(f"{path}'s factors differ from {spec.factors_file}'s.")
    return refit["cell_pacmap"].values, cosine


def write_provenance(path: Path, fields: Mapping[str, Any]) -> None:
    """Write `fields`, the code version, and the time beside the table at `path`."""
    record = {
        **fields,
        "cccrise_version": version("cccrise"),
        "git_sha": git_sha(),
        "generated": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    sidecar_path(path).write_text(
        yaml.safe_dump(record, sort_keys=False, allow_unicode=True, width=88)
    )


def git_sha() -> str | None:
    """The commit of a clone, marked ``-dirty`` if its tracked files changed.

    None for an installed package.
    """
    if not (REPO_ROOT / ".git").exists():
        return None
    return subprocess.run(
        ["git", "describe", "--always", "--abbrev=40", "--exclude=*", "--dirty"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def sha256_file(path: Path) -> str:
    """Checksum of the file at `path`."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Datasets config YAML to build.",
    )
    parser.add_argument(
        "--dataset", nargs="+", default=None, help="Dataset keys (default: all)."
    )
    parser.add_argument(
        "--pacmap-from",
        type=Path,
        default=None,
        help="Take the PaCMAP from this factors file, a refit of the same "
        "cells. Needs a single --dataset.",
    )
    args = parser.parse_args()
    datasets = load_config(args.config)
    keys = args.dataset or list(datasets)
    if args.pacmap_from is not None and len(keys) != 1:
        parser.error("--pacmap-from takes a single --dataset.")
    for key in keys:
        build(datasets[key], args.pacmap_from)


if __name__ == "__main__":
    main()
