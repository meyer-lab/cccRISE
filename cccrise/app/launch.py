"""Run the CCC-RISE Explorer on the paper's datasets and those of a config YAML.

Kept apart from `registry` so the config is set before `registry` first reads it.
"""

import argparse
import os
from pathlib import Path

from shiny import run_app

#: Mirrors `registry.CONFIG_ENV`, which this module can't import (see above).
CONFIG_ENV = "CCCRISE_EXPLORER_DATASETS"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        help="Datasets config YAML (see docs/explorer_datasets.yaml).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host to serve on.")
    parser.add_argument("--port", type=int, default=8000, help="Port to serve on.")
    args = parser.parse_args()
    if args.config is not None:
        os.environ[CONFIG_ENV] = str(args.config.resolve())
    assert run_app is not None  # None only under Pyodide
    run_app("cccrise.app.app:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
