"""Build the per-cell tables the explorer app reads (`DatasetSpec.cells_path`,
`DatasetSpec.conditions_path`) from each dataset's single-cell data, so the app
runs without it. Computing the projections needs every cell the fit used
(each condition's projections are one polar factor), so this loads them all
once; the app then reads only the tables. Re-run after regenerating a
dataset's factors:

    uv run python -m cccrise.app.build_cells [--dataset alad ibd]
"""

import argparse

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


def build(spec: DatasetSpec) -> None:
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
    if "PaCMAP" in adata.obsm:
        pacmap = np.asarray(adata.obsm["PaCMAP"], dtype=np.float16)[keep]
        cells[PACMAP_COLUMNS] = pacmap

    metadata = build_metadata(
        {
            "dataset": spec.key,
            "factors_file": spec.factors_file,
            "factors_sha256": sha256_file(spec.factors_path),
            "max_cells_per_condition": spec.max_cells_per_condition,
            "seed": SEED,
            "command": "python -m cccrise.app.build_cells",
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", nargs="+", default=list(DATASETS))
    for key in parser.parse_args().dataset:
        build(DATASETS[key])


if __name__ == "__main__":
    main()
