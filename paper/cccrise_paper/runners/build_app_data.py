"""Rebuild the paper's per-cell tables in ``app_data/`` for the CCC-RISE Explorer.

Uses the paper's cohort loaders (`runners.datasets.DATASETS`) and the package's
`cccrise.app.build_cells.build` helper, writing the tables to ``app_data/`` at
the root of the paper repository:

    uv run python -m cccrise_paper.runners.build_app_data [--dataset alad ibd]
"""

import argparse
from dataclasses import replace
from pathlib import Path

from cccrise.app.build_cells import build
from cccrise.app.registry import PAPER_DATASETS, ResultsSource

from .datasets import DATA_DIR, DATASETS
from .provenance import REPO_ROOT

APP_DATA_DIR = REPO_ROOT / "app_data"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        nargs="+",
        choices=list(PAPER_DATASETS),
        default=None,
        help="Dataset keys to rebuild (default: all).",
    )
    parser.add_argument(
        "--pacmap-from",
        type=Path,
        default=None,
        help="Take the PaCMAP from this factors file, a refit of the same "
        "cells. Needs a single --dataset.",
    )
    args = parser.parse_args()
    keys = args.dataset or list(PAPER_DATASETS)
    if args.pacmap_from is not None and len(keys) != 1:
        parser.error("--pacmap-from takes a single --dataset.")
    for key in keys:
        spec = replace(
            PAPER_DATASETS[key],
            results=ResultsSource(local_dir=DATA_DIR),
            app_data=ResultsSource(local_dir=APP_DATA_DIR),
        )
        build(spec, pacmap_from=args.pacmap_from, adata=DATASETS[key].load())


if __name__ == "__main__":
    main()
