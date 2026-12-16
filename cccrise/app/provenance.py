"""Record what built each table of the Explorer, in a YAML file beside it."""

import hashlib
import subprocess
from collections.abc import Mapping
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).parents[2]
#: Suffix of the provenance file beside each results file.
PROVENANCE_SUFFIX = ".provenance.yaml"


def sidecar_path(path: Path) -> Path:
    """The provenance file of the results file at `path`."""
    return path.with_name(path.stem + PROVENANCE_SUFFIX)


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
