#!/usr/bin/env python
"""
Runner: CCC-RISE refit at a lower RISE rank, for the label-sensitivity
panels of Figure 5 (E-F, `figure5._coarse_fine`).

The comparators' coarse -> fine test asks what a label-based method keeps and
loses when its cell-type labels get finer. CCC-RISE has no labels; its
counterpart is the RISE rank, the number of eigen-states its cells are
described by. This runner refits the whole pipeline (`run_ccc_rise`'s
settings: uncompressed RISE, CPD from the production SVD start on the
default device and precision) at `--rise-rank` and `--cpd-rank` and writes
what Figure 5E-F reads, so no model file is kept:

    reduced_rise_lr_loadings_<dataset>.parquet
        one row per LR pair and component ('Method' cccRISE, 'RiseRank',
        'CpdRank', 'Component', 'LRPair', 'Loading');
    reduced_rise_associations_<dataset>.parquet
        the fit's condition loadings tested against the cohort's outcomes as
        every fit's are (`run_comparator_scores.loadings_associations`:
        read-depth corrected, FDR over this fit's associations and
        components): the associations table's columns, with 'Method'
        cccRISE, 'Labelling' reduced, 'RiseRank' and 'CpdRank',

beside the comparator scores (`COMPARATOR_SCORES_DIR`), each recorded in that
folder's `provenance.yaml` under its header (`run_comparator_scores.HEADER`).
The CPD rank is selected by CCC-RISE's rank selection (`run_cpd_rank`'s
seeded-start sweep and its diagnostics) on the reduced fit.

    uv run cccrise-reduced-rise --dataset alad --rise-rank 10 --cpd-rank 4
"""

import argparse

import numpy as np
import pandas as pd
from cccrise.anova import _resolve_factors_and_metadata
from cccrise.ccc_rise import CPD_DTYPE, CPD_FIT_OPTIONS, run_ccc_rise_workflow
from cccrise.import_data import import_ligand_receptor_pairs

from ._cli import (
    CPD_N_ITER_MAX,
    CPD_TOL,
    RISE_N_ITER_MAX,
    RISE_TOL,
    add_dataset_argument,
    cpd_device_metadata,
    dataset_metadata,
    parse_command,
    resolve_dataset,
)
from .datasets import COMPARATOR_SCORES_DIR, DatasetSpec, scores_filename
from .provenance import build_metadata, git_sha, read_metadata, record_output
from .run_comparator_scores import HEADER, loadings_associations

TABLE = "reduced_rise_lr_loadings"
ASSOCIATIONS = "reduced_rise_associations"


def lr_loading_table(fit: dict, rise_rank: int, cpd_rank: int) -> pd.DataFrame:
    """The CPD fit's LR pair mode, long: one row per LR pair and component."""
    pairs = fit["filtered_lr_pairs"]["interaction_symbol"].astype(str).to_numpy()
    lr = fit["cpd_factors"][3]
    return (
        pd.DataFrame(lr, index=pairs, columns=range(1, lr.shape[1] + 1))
        .rename_axis(index="LRPair", columns="Component")
        .stack()
        .rename("Loading")
        .reset_index()
        .assign(Method="cccRISE", RiseRank=rise_rank, CpdRank=cpd_rank)
    )[["Method", "RiseRank", "CpdRank", "Component", "LRPair", "Loading"]]


def association_table(
    fit: dict, reference, spec: DatasetSpec, rise_rank: int, cpd_rank: int
) -> pd.DataFrame:
    """The fit's condition loadings (CPD mode 0, rows in sorted condition
    order, as `import_data.add_cond_idxs` numbers them) tested against the
    cohort's outcomes on the reported fit's `reference`."""
    conditions = np.unique(fit["adata"].obs[spec.condition_column].unique())
    samples = np.asarray(fit["cpd_factors"][0])
    loadings = pd.DataFrame(
        samples, index=conditions.astype(str), columns=range(1, samples.shape[1] + 1)
    )
    return loadings_associations(reference, loadings, spec, "The reduced fit").assign(
        Method="cccRISE", Labelling="reduced", RiseRank=rise_rank, CpdRank=cpd_rank
    )


def run_reduced_rise(
    spec: DatasetSpec,
    rise_rank: int,
    cpd_rank: int,
    command: str,
    random_state: int = 42,
) -> pd.DataFrame:
    """Fit CCC-RISE at `rise_rank` / `cpd_rank` and write its LR loadings and
    outcome associations."""
    git_sha()
    print(f"=== Reduced RISE: {spec.label}, RISE {rise_rank} / CPD {cpd_rank} ===")
    reported = read_metadata(spec.factors_path())["rank_selection"]
    adata = spec.load()
    reference, _, _ = _resolve_factors_and_metadata(
        spec.factors_path(), adata=adata, condition_column=spec.condition_column
    )
    fit = run_ccc_rise_workflow(
        adata=adata,
        rise_rank=rise_rank,
        lr_pairs=import_ligand_receptor_pairs(),
        cpd_rank=cpd_rank,
        condition_column=spec.condition_column,
        random_state=random_state,
        backend=spec.backend,
        compress=False,
        cpd_dtype=CPD_DTYPE,
        rise_n_iter_max=RISE_N_ITER_MAX,
        cpd_n_iter_max=CPD_N_ITER_MAX,
        rise_tol=RISE_TOL,
        cpd_tol=CPD_TOL,
    )
    print(f"   RISE R2X {fit['r2x_rise']:.4f}, CPD R2X {fit['r2x_cpd']:.4f}")
    tables = {
        TABLE: lr_loading_table(fit, rise_rank, cpd_rank),
        ASSOCIATIONS: association_table(fit, reference, spec, rise_rank, cpd_rank),
    }
    metadata = build_metadata(
        dataset_metadata(spec)
        | {
            "rise_rank": rise_rank,
            "cpd_rank": cpd_rank,
            "reported_fit": {
                "factors_file": spec.factors_filename,
                "rise_rank": reported["rise"]["rank"],
                "cpd_rank": reported["cpd"]["rank"],
            },
            "random_state": random_state,
            "rise_compressed": False,
            "rise_backend": spec.backend or "auto",
            "rise_n_iter_max": RISE_N_ITER_MAX,
            "rise_tol": RISE_TOL,
            "cpd_n_iter_max": CPD_N_ITER_MAX,
            "cpd_tol": CPD_TOL,
            "cpd_fit_options": CPD_FIT_OPTIONS,
            **cpd_device_metadata(None, CPD_DTYPE),
            "r2x_rise": float(fit["r2x_rise"]),
            "r2x_cpd": float(fit["r2x_cpd"]),
        }
    )
    for name, table in tables.items():
        path = COMPARATOR_SCORES_DIR / scores_filename(name, spec.output_key)
        table.to_parquet(path, index=False)
        record_output(path, metadata, command, header=HEADER)
        print(f"   wrote {path.name}")
    return tables[TABLE]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_dataset_argument(parser)
    parser.add_argument("--rise-rank", type=int, required=True)
    parser.add_argument("--cpd-rank", type=int, required=True)
    parser.add_argument("--random-state", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> None:
    args, command = parse_command(build_parser(), "cccrise-reduced-rise", argv)
    run_reduced_rise(
        resolve_dataset(args),
        args.rise_rank,
        args.cpd_rank,
        command,
        args.random_state,
    )


if __name__ == "__main__":
    main()
