"""Copy the paper results the explorer app reads into its own data directory
(`data.APP_DATA_DIR`), so the app runs without the paper's cached results.
Re-run after regenerating any of `RESULT_FILES` in the paper:

    uv run python -m cccrise.app.sync_results
"""

import shutil
from pathlib import Path

from cccrise.app.data import APP_DATA_DIR, DATASETS

#: The paper's cached results, until they move out of this repository.
PAPER_DATA_DIR = Path(__file__).parents[1] / "data"
#: Results files the app reads, relative to both data directories.
RESULT_FILES = [name for spec in DATASETS.values() for name in spec.result_files]


def main() -> None:
    for relative in RESULT_FILES:
        target = APP_DATA_DIR / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PAPER_DATA_DIR / relative, target)
        print(f"Copied {relative}")


if __name__ == "__main__":
    main()
