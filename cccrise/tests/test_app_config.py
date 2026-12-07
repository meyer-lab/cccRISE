"""The explorer's example datasets config stays loadable (`app.data.load_config`)."""

from pathlib import Path

from cccrise.app.data import load_config

EXAMPLE = Path(__file__).parents[2] / "docs" / "explorer_datasets.yaml"


def test_example_config_resolves_beside_itself():
    (spec,) = load_config(EXAMPLE).values()
    assert spec.factors_path == EXAMPLE.parent / "results/my_cohort_factors.nc"
    assert spec.cells_path.parent == EXAMPLE.parent / "app-data"
    assert spec.condition_columns == ["disease"]
