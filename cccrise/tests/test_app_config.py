"""Tests for the Explorer's data, config, and strip colors, and the tutorial plotting exports."""

import importlib.util
import sys
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import anndata
import numpy as np
import pandas as pd
import pytest
import vsparse
import yaml
from scipy.sparse import csr_array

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
from cccrise.import_data import prepare_dataset

REPO_ROOT = Path(__file__).parents[2]
EXAMPLE = REPO_ROOT / "docs" / "explorer_datasets.yaml"


def test_example_config_resolves_beside_itself():
    (spec,) = load_config(EXAMPLE).values()
    assert spec.results == ResultsSource(local_dir=EXAMPLE.parent)
    assert spec.app_data == ResultsSource(local_dir=EXAMPLE.parent / "app_data")
    assert spec.condition_columns == ["disease"]


def test_load_raw_reads_a_config_datasets_own_file(tmp_path):
    """Even when the config reuses a paper dataset's key."""
    assert set(data.COHORT_LOADERS) == set(PAPER_DATASETS)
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


@pytest.mark.parametrize("max_cells", [None, 20])
def test_cohort_loader_matches_prepare_dataset(tmp_path, max_cells):
    """The app's loader filters and normalizes as `prepare_dataset` does, and
    caps cells after the gene filter."""
    rng = np.random.default_rng(0)
    counts = csr_array(rng.poisson(0.4, size=(300, 80)).astype(float))
    obs = pd.DataFrame({"sample": [f"s{i % 6}" for i in range(300)]})
    obs.index = obs.index.astype(str)
    raw = anndata.AnnData(X=counts, obs=obs)
    path = tmp_path / "counts.h5ad"
    vsparse.VCSCAnnData.from_anndata(raw, format="csr").write_h5ad(path, format="ivcsc")

    loaded = data._filter_and_normalize(
        vsparse.load_packed(path),
        condition_column="sample",
        in_cohort=np.ones(300, dtype=bool),
        excluded_genes=np.zeros(80, dtype=bool),
        max_cells=max_cells,
    )
    if max_cells is not None:
        assert (loaded.obs["sample"].value_counts() == max_cells).all()
        raw = raw[loaded.obs_names].copy()
    expected = prepare_dataset(raw, "sample", data.GENE_THRESHOLD, normalize=True)

    assert list(loaded.obs_names) == list(expected.obs_names)
    np.testing.assert_allclose(
        cast(Any, loaded.X).toarray(),
        cast(Any, expected.X).toarray(),
        rtol=1e-5,
        atol=1e-6,
    )
    np.testing.assert_allclose(loaded.var["means"], expected.var["means"], rtol=1e-5)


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
