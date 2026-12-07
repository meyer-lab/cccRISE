"""`cccrise-explorer`: run the explorer app on the paper's datasets, plus those
of a config YAML (`data.load_config`).

Kept apart from `data` so the config is set before `data` first loads its
datasets.
"""

import argparse
import os
from pathlib import Path

from shiny import run_app

#: Mirrors `data.CONFIG_ENV`, which this module can't import (see above).
CONFIG_ENV = "CCCRISE_EXPLORER_DATASETS"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Datasets config YAML.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.config is not None:
        os.environ[CONFIG_ENV] = str(args.config.resolve())
    assert run_app is not None  # None only under Pyodide
    run_app("cccrise.app.app:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
