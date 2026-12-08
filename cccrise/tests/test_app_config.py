"""Tests for the Explorer config, strip color resolution, and tutorial plotting exports."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import anndata
import pandas as pd

from cccrise.app.data import DatasetSpec, load_config
from cccrise.app.ui_helpers import condition_strips

REPO_ROOT = Path(__file__).parents[2]
EXAMPLE = REPO_ROOT / "docs" / "explorer_datasets.yaml"


def test_example_config_resolves_beside_itself():
    (spec,) = load_config(EXAMPLE).values()
    assert spec.factors_path == EXAMPLE.parent / "results/my_cohort_factors.nc"
    assert spec.cells_path.parent == EXAMPLE.parent / "app-data"
    assert spec.condition_columns == ["disease"]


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
