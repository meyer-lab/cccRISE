"""Build the per-cell tables the explorer app reads (`DatasetSpec.cells_path`,
`DatasetSpec.conditions_path`) from each dataset's single-cell data, so the app
runs without it. Computing the projections needs every cell the fit used
(each condition's projections are one polar factor), so this loads them all
once; the app then reads only the tables. Re-run after regenerating a
dataset's factors:

    uv run python -m cccrise.app.build_cells [--dataset alad ibd]

A fit run without its PaCMAP (`cccrise-run --no-embedding`) can take one
from a refit of the same cells with it, without the app reading that refit:

    uv run python -m cccrise.app.build_cells --dataset ibd --pacmap-from REFIT.nc
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cccrise.app.data import (
    DATASETS,
    PACMAP_COLUMNS,
    PROJECTION_PREFIX,
    DatasetSpec,
)
from cccrise.factors import load_factors_netcdf, load_factors_to_anndata
from cccrise.import_data import cap_cells_per_condition
from cccrise.runners.provenance import build_metadata, sha256_file, write_metadata
from cccrise.utils import condition_read_depths

#: Seed of `cap_cells_per_condition`'s draw of the cells kept
SEED = 0


def build(spec: DatasetSpec, pacmap_from: Path | None = None) -> None:
    """`spec`'s tables, its PaCMAP taken from the factors file `pacmap_from`
    (a refit of the same cells) if given."""
    adata = load_factors_to_anndata(spec.factors_path, adata=spec.raw_loader())
    obs = adata.obs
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
        pacmap = _refit_pacmap(spec, pacmap_from)
        pacmap_fields = {
            "pacmap_file": str(pacmap_from),
            "pacmap_sha256": sha256_file(pacmap_from),
        }
    else:
        pacmap = adata.obsm.get("PaCMAP")
    if pacmap is not None:
        cells[PACMAP_COLUMNS] = np.asarray(pacmap, dtype=np.float16)[keep]

    metadata = build_metadata(
        {
            "dataset": spec.key,
            "factors_file": spec.factors_file,
            "factors_sha256": sha256_file(spec.factors_path),
            **pacmap_fields,
            "max_cells_per_condition": spec.max_cells_per_condition,
            "seed": SEED,
            "command": "python -m cccrise.app.build_cells"
            + (
                f" --dataset {spec.key} --pacmap-from {pacmap_from}"
                if pacmap_from
                else ""
            ),
        }
    )
    spec.cells_path.parent.mkdir(parents=True, exist_ok=True)
    for path, table in (
        (spec.conditions_path, conditions.reset_index()),
        (spec.cells_path, cells),
    ):
        table.to_parquet(path, index=False, compression="zstd")
        write_metadata(path, metadata)
        print(f"Wrote {path} ({len(table)} rows)", flush=True)


def _refit_pacmap(spec: DatasetSpec, path: Path) -> np.ndarray:
    """The per-cell PaCMAP stored in the factors file at `path`, a refit of
    `spec`'s fit on the same cells in the same order."""
    refit = load_factors_netcdf(path)
    fit = load_factors_netcdf(spec.factors_path)
    key = "cell_ids_sha256"
    if refit.attrs[key] != fit.attrs[key]:
        raise ValueError(f"{path} was fit on other cells than {spec.factors_file}.")
    return refit["cell_pacmap"].values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", nargs="+", default=list(DATASETS))
    parser.add_argument(
        "--pacmap-from",
        type=Path,
        default=None,
        help="Factors file of a refit of the same cells whose PaCMAP to use "
        "(one dataset only).",
    )
    args = parser.parse_args()
    if args.pacmap_from is not None and len(args.dataset) != 1:
        parser.error("--pacmap-from takes a single --dataset.")
    for key in args.dataset:
        build(DATASETS[key], args.pacmap_from)


if __name__ == "__main__":
    main()
