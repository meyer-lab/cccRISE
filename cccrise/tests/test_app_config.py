"""Tests for the Explorer's data, config, and strip colors, and the tutorial plotting exports."""

import importlib.util
import sys
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import anndata
import numpy as np
import pandas as pd
import pytest
import yaml

from cccrise.app import data
from cccrise.app.build_cells import write_provenance
from cccrise.app.registry import (
    PAPER_DATASETS,
    DatasetSpec,
    ResultsSource,
    load_config,
    sidecar_path,
)
from cccrise.app.ui_helpers import condition_strips

REPO_ROOT = Path(__file__).parents[2]
EXAMPLE = REPO_ROOT / "docs" / "explorer_datasets.yaml"


def test_example_config_resolves_beside_itself():
    (spec,) = load_config(EXAMPLE).values()
    assert spec.results == ResultsSource(local_dir=EXAMPLE.parent)
    assert spec.app_data == ResultsSource(local_dir=EXAMPLE.parent / "app_data")
    assert spec.condition_columns == ["disease"]


def test_load_raw_reads_a_config_datasets_own_file(tmp_path):
    """Even when the config reuses a paper dataset's key."""
    with pytest.raises(ValueError, match="set adata_file"):
        data.load_raw(PAPER_DATASETS["alad"])
    anndata.AnnData(np.ones((2, 3))).write_h5ad(tmp_path / "mine.h5ad")
    spec = replace(
        PAPER_DATASETS["alad"],
        adata_file="mine.h5ad",
        results=ResultsSource(local_dir=tmp_path),
    )
    assert data.load_raw(spec).shape == (2, 3)


def test_results_are_downloaded_once_and_cached(tmp_path):
    remote = tmp_path / "remote"
    (remote / "factors").mkdir(parents=True)
    (remote / "factors" / "fit.nc").write_text("fit")
    source = ResultsSource(base_url=remote.as_uri(), cache_dir=tmp_path / "cache")

    path = source.require("factors/fit.nc")
    assert path == tmp_path / "cache" / "factors" / "fit.nc"
    (remote / "factors" / "fit.nc").unlink()
    assert source.require("factors/fit.nc").read_text() == "fit"

    assert source.fetch("missing.nc") is None
    with pytest.raises(FileNotFoundError, match=r"missing\.nc"):
        source.require("missing.nc")


def test_write_provenance_records_the_code_version(tmp_path):
    path = tmp_path / "cells_toy.parquet"
    write_provenance(path, {"dataset": "toy"})
    record = yaml.safe_load(sidecar_path(path).read_text())
    assert record["dataset"] == "toy"
    assert record["cccrise_version"] == version("cccrise")


def test_condition_strips_fills_automatic_colors_for_none():
    spec = DatasetSpec(
        key="toy",
        label="Toy",
        factors_file="factors.nc",
        condition_col="sample",
        celltype_col="celltype",
        condition_strips={"sex": ("Sex", None)},
    )
    adata = anndata.AnnData(
        obs=pd.DataFrame(
            {"sample": ["s1", "s2"], "celltype": ["T", "B"], "sex": ["F", "M"]}
        )
    )
    ds = SimpleNamespace(spec=spec, adata=adata)
    strips = condition_strips(ds)  # ty: ignore[invalid-argument-type]
    assert "sex" in strips
    title, colors = strips["sex"]
    assert title == "Sex"
    assert set(colors) == {"F", "M"}


def test_tutorial_plotting_reexports_shared_helpers():
    docs_dir = str(REPO_ROOT / "docs")
    added = docs_dir not in sys.path
    if added:
        sys.path.insert(0, docs_dir)
    try:
        spec = importlib.util.spec_from_file_location(
            "tutorial_plotting", REPO_ROOT / "docs" / "tutorial_plotting.py"
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert callable(mod.plot_celltype_association)
        assert callable(mod.plot_association_effect_sizes)
    finally:
        if added:
            sys.path.remove(docs_dir)
