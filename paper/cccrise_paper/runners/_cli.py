import argparse
import shlex
import sys
from pathlib import Path

from cccrise.factors import load_factors_netcdf
from cccrise.rank_selection import CPD_DEVICES, CPD_DTYPE, cpd_backend

from .datasets import (
    COMMUNICATION_SCORES,
    DATASET_KEYS,
    DATASETS,
    DEFAULT_COMMUNICATION_SCORE,
    DatasetSpec,
)
from .provenance import relpath, sha256_file

# (control label, other label) for `anova.collapse_group`,
# per dataset. Only datasets with a confirmed binary encoding of `group_column`
# are listed; an unlisted dataset requires --control-label/--other-label
# explicitly.
DEFAULT_GROUP_LABELS: dict[str, tuple[str, str]] = {
    "alad": ("control", "alad"),
    "ibd": ("Healthy", "Crohn's"),
}

# CPD fit precisions a runner may choose.
CPD_DTYPES = ("float32", "float64")

# Fit controls shared by every runner's RISE (PARAFAC2) and CPDs.
RISE_TOL = 1e-8
CPD_TOL = 1e-12
RISE_N_ITER_MAX = 300
CPD_N_ITER_MAX = 4000
#: Every replicate-type runner (stability, RISE rank sweep) fits RISE
#: compressed (significance loads its RISE fit); the core and alt-score runners
#: never do. CPD is never compressed: its only speed options are the device and
#: precision (`add_cpd_device_arguments`).
REPLICATE_COMPRESS = True


def parse_ranks(spec: str) -> list[int]:
    """Parse a rank specification into a sorted list of unique ranks.

    Accepts comma-separated values and ``start:stop[:step]`` slices (``stop``
    exclusive, matching `range`), mixed freely::

        "5,10,15"    -> [5, 10, 15]
        "1:26"       -> [1, 2, ..., 25]
        "5:51:5"     -> [5, 10, ..., 50]
        "1:6,10,20"  -> [1, 2, 3, 4, 5, 10, 20]
    """
    ranks: set[int] = set()
    for chunk in spec.split(","):
        if ":" in chunk:
            ranks.update(range(*(int(p) for p in chunk.split(":"))))
        else:
            ranks.add(int(chunk))
    return sorted(ranks)


def parse_command(
    parser: argparse.ArgumentParser, script: str, argv: list[str] | None
) -> tuple[argparse.Namespace, str]:
    """`argv` (by default the command line's) parsed by `parser`, and the
    command it makes, ``uv run <script> ...``, for a provenance record."""
    argv = sys.argv[1:] if argv is None else argv
    return parser.parse_args(argv), shlex.join(["uv", "run", script, *argv])


def add_dataset_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dataset",
        required=True,
        choices=DATASET_KEYS,
        help="Dataset label from the runner registry.",
    )
    parser.add_argument(
        "--max-cells-per-condition",
        type=int,
        default=None,
        help="Randomly cap every condition at this many cells (default: the "
        "registry's cap, if any, else keep all). Outputs at any other cap are "
        "named for it, e.g. ibd_cap500.",
    )
    parser.add_argument(
        "--cell-cap-seed",
        type=int,
        default=0,
        help="Seed for --max-cells-per-condition's per-condition draw.",
    )


def seeded_dataset_parser(description: str | None) -> argparse.ArgumentParser:
    """A runner's parser taking `--dataset` (`add_dataset_argument`) and a
    `--random-state`, with `description` (its docstring) kept as written."""
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_dataset_argument(parser)
    parser.add_argument("--random-state", type=int, default=0)
    return parser


def resolve_dataset(args: argparse.Namespace) -> DatasetSpec:
    """The registry entry `add_dataset_argument`'s arguments select."""
    spec = DATASETS[args.dataset]
    if args.max_cells_per_condition is not None:
        spec = spec.with_cell_cap(args.max_cells_per_condition, args.cell_cap_seed)
    return spec


def add_group_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the binary-outcome arguments every group-comparison runner takes."""
    parser.add_argument(
        "--group-column",
        type=str,
        default=None,
        help="Column in adata.obs carrying the binary group label "
        "(default: the dataset registry's group_column).",
    )
    parser.add_argument(
        "--control-label",
        type=str,
        default=None,
        help="Value of --group-column mapped to the reference class "
        "(default: dataset-specific, see DEFAULT_GROUP_LABELS).",
    )
    parser.add_argument(
        "--other-label",
        type=str,
        default=None,
        help="Label applied to every other value of --group-column "
        "(default: dataset-specific, see DEFAULT_GROUP_LABELS).",
    )


def resolve_group_labels(
    spec: DatasetSpec,
    group_column: str | None,
    control_label: str | None,
    other_label: str | None,
) -> tuple[str, str | None, str | None]:
    """Fill a runner's group encoding in from the dataset registry.

    When both labels are omitted and the dataset has a registered default
    binary encoding in `DEFAULT_GROUP_LABELS`, those defaults are used.
    When omitted and no default exists, returns ``(group_column, None, None)``
    to test every level.

    Returns
    -------
    tuple[str, str | None, str | None]
        The group column, the control label, and the other label.
    """
    group_column = group_column or spec.group_column
    if group_column is None:
        raise ValueError(
            f"Dataset {spec.key!r} has no group_column in the registry; "
            "pass --group-column explicitly."
        )
    if control_label is None and other_label is None:
        defaults = DEFAULT_GROUP_LABELS.get(spec.key)
        if defaults is not None:
            return group_column, defaults[0], defaults[1]
        return group_column, None, None
    if control_label is None or other_label is None:
        raise ValueError(
            f"Pass both --control-label and --other-label to collapse to two named "
            f"levels, or neither to test every level of {group_column!r}; got "
            f"control_label={control_label!r}, other_label={other_label!r}."
        )
    return group_column, control_label, other_label


def add_scoring_arguments(parser: argparse.ArgumentParser) -> None:
    """Add ``--communication-score`` and ``--hill-k``."""
    parser.add_argument(
        "--communication-score",
        type=str,
        default=DEFAULT_COMMUNICATION_SCORE,
        choices=COMMUNICATION_SCORES,
        help="Scoring function for ligand-receptor interactions "
        f"(default: {DEFAULT_COMMUNICATION_SCORE}).",
    )
    parser.add_argument(
        "--hill-k",
        type=float,
        default=0.5,
        help="Hill function half-saturation constant (default: 0.5).",
    )


def resolve_anova_labels(
    spec: DatasetSpec,
    group_column: str | None,
    control_label: str | None,
    other_label: str | None,
) -> tuple[str, str | None, str | None]:
    """`resolve_group_labels` for the ANOVA runners: with nothing passed,
    test every level of `spec.outcome_column` when the dataset registers one.
    """
    if spec.outcome_column and not (group_column or control_label or other_label):
        return spec.outcome_column, None, None
    return resolve_group_labels(spec, group_column, control_label, other_label)


def dataset_metadata(spec: DatasetSpec) -> dict:
    """The dataset-identity head of a sidecar."""
    meta: dict = {
        "dataset": spec.key,
        "dataset_label": spec.label,
        "source_file": relpath(spec.source_file),
        "source_sha256": sha256_file(spec.source_file),
        "loader_args": spec.loader_args | {"filename": relpath(spec.source_file)},
        "condition_key": spec.condition_column,
        "celltype_key": spec.celltype_column,
    }
    if spec.group_column:
        meta["group_key"] = spec.group_column
    if spec.notes:
        meta["dataset_notes"] = spec.notes
    return meta


def resulting_dims(spec: DatasetSpec, adata, n_lr_pairs: int | None = None) -> dict:
    """Dimensions of the data a run actually saw."""
    dims: dict = {
        "conditions": int(adata.obs[spec.condition_column].nunique()),
        "genes": int(adata.n_vars),
        "cells": int(adata.n_obs),
    }
    if n_lr_pairs is not None:
        dims["lr_pairs"] = int(n_lr_pairs)
    return dims


def core_numbering_reference(
    spec: DatasetSpec, rise_rank: int, cpd_rank: int
) -> Path | None:
    """The core fit (``spec.factors_path()``) a validation runner relabels its
    reference fit's components into, or None -- with a warning, leaving the
    reference's own numbering -- when it is missing or at other ranks."""
    path = spec.factors_path()
    if not path.exists():
        reason = "it does not exist"
    else:
        ds = load_factors_netcdf(path)
        ranks = (ds.sizes["rise_component"], ds.sizes["cpd_component"])
        if ranks == (rise_rank, cpd_rank):
            return path
        reason = f"it is at (RISE, CPD) ranks {ranks}"
    print(
        f"   WARNING: not relabeling components to the core fit {relpath(path)} "
        f"({reason}); reporting the reference fit's own numbering."
    )
    return None


def component_numbering(core: Path | None) -> str:
    """Provenance description of the numbering `core_numbering_reference` chose."""
    if core is None:
        return "reference fit's own (ccc_rise.standardize_cc_pf2)"
    return f"core fit {relpath(core)} (validation.relabel_workflow_fit)"


def resolve_output(explicit: str | None, default_dir: Path, default_name: str) -> Path:
    """Return the output path, defaulting to ``default_dir / default_name``."""
    path = Path(explicit) if explicit else default_dir / default_name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def add_cpd_device_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the device and precision every CPD fit of the runner uses."""
    parser.add_argument(
        "--cpd-device",
        choices=CPD_DEVICES,
        default=None,
        help="Device the CPD fits run on (default: the GPU when there is one).",
    )
    parser.add_argument(
        "--cpd-dtype",
        choices=CPD_DTYPES,
        default=CPD_DTYPE,
        help=f"Precision the CPD fits run in (default: {CPD_DTYPE}).",
    )


def cpd_device_metadata(device: str | None, dtype: str) -> dict[str, str]:
    """Sidecar fields recording where and in what precision CPD was fit."""
    return {
        "cpd_device": device or "auto",
        "cpd_backend": cpd_backend(device),
        "cpd_dtype": dtype,
    }
