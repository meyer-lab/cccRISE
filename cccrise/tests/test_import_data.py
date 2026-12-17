"""Unit tests for cccrise.import_data."""

import anndata
import numpy as np
import pandas as pd
from scipy.sparse import csr_array

from cccrise.import_data import (
    add_cond_idxs,
    cap_cells_per_condition,
    import_ligand_receptor_pairs,
    prepare_dataset,
)


def test_add_cond_idxs():
    n_cells = 30
    conditions = ["cond_B", "cond_A", "cond_C"]
    obs = pd.DataFrame(
        {"sample": [conditions[i % len(conditions)] for i in range(n_cells)]},
        index=[f"cell_{i}" for i in range(n_cells)],
    )
    var = pd.DataFrame(index=["gene1", "gene2"])
    X = np.ones((n_cells, 2), dtype=np.float32)
    adata = anndata.AnnData(X=X, obs=obs, var=var)

    adata = add_cond_idxs(adata, "sample")
    assert "condition_unique_idxs" in adata.obs.columns

    unique_idxs = adata.obs["condition_unique_idxs"].to_numpy()
    assert unique_idxs.min() == 0
    assert unique_idxs.max() == 2
    assert len(np.unique(unique_idxs)) == 3

    # All cells of the same sample must share the exact same condition index
    for cond in conditions:
        mask = adata.obs["sample"] == cond
        cond_idx_set = set(unique_idxs[mask])
        assert len(cond_idx_set) == 1


def test_prepare_dataset_filtering_and_normalization():
    # Construct 10 cells x 6 genes sparse count matrix
    # Cell 0: all zeros (total counts <= 10, should be filtered out)
    # Cells 1-9: nonzero counts > 10
    # Gene 0: zero across all cells (mean = 0 <= gene_threshold, filtered out)
    # Genes 1-5: expression above threshold
    n_cells, n_genes = 10, 6
    counts = np.zeros((n_cells, n_genes), dtype=np.float32)
    for i in range(1, n_cells):
        counts[i, 1:] = np.arange(1, n_genes) * (i + 1)

    obs = pd.DataFrame(
        {"patient": [f"P{i % 2}" for i in range(n_cells)]},
        index=[f"cell_{i}" for i in range(n_cells)],
    )
    var = pd.DataFrame(index=[f"gene_{j}" for j in range(n_genes)])
    adata = anndata.AnnData(X=csr_array(counts), obs=obs, var=var)

    processed = prepare_dataset(
        adata, condition_name="patient", gene_threshold=0.05, normalize=True
    )

    # Cell 0 filtered (9 remaining cells)
    assert processed.n_obs == 9
    # Gene 0 filtered (5 remaining genes)
    assert processed.n_vars == 5
    assert "gene_0" not in processed.var_names

    # Check that condition_unique_idxs and means exist
    assert "condition_unique_idxs" in processed.obs.columns
    assert "means" in processed.var.columns
    assert len(processed.var["means"]) == 5
    assert np.all(processed.var["means"] > 0)


def test_import_ligand_receptor_pairs_structure():
    df = import_ligand_receptor_pairs()

    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0
    assert "ligand" in df.columns
    assert "receptor" in df.columns
    assert "interaction_symbol" in df.columns

    # Verify formatting of complex components (standardized uppercase)
    ligands = df["ligand"].astype(str)
    receptors = df["receptor"].astype(str)
    assert not ligands.str.contains(" ").any()
    assert not receptors.str.contains(" ").any()


def _conditions(sizes: dict[str, int]) -> np.ndarray:
    return np.concatenate([[name] * n for name, n in sizes.items()])


def test_cap_cells_per_condition_caps_large_and_keeps_small_conditions():
    conditions = _conditions({"big": 50, "small": 5, "exact": 10})

    keep = cap_cells_per_condition(conditions, max_cells=10, seed=0)

    kept = pd.Series(conditions[keep]).value_counts()
    assert kept["big"] == 10
    assert kept["small"] == 5
    assert kept["exact"] == 10


def test_cap_cells_per_condition_is_deterministic_in_the_seed():
    conditions = _conditions({"a": 100, "b": 80})

    first = cap_cells_per_condition(conditions, max_cells=20, seed=3)
    again = cap_cells_per_condition(conditions, max_cells=20, seed=3)
    other = cap_cells_per_condition(conditions, max_cells=20, seed=4)

    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)


def test_cap_cells_per_condition_nests_smaller_caps_inside_larger_ones():
    """A smaller cap's cells are a subset of a larger cap's, same seed."""
    conditions = _conditions({"a": 100, "b": 60})

    small = cap_cells_per_condition(conditions, max_cells=10, seed=0)
    large = cap_cells_per_condition(conditions, max_cells=40, seed=0)

    assert np.all(large[small])


def test_cap_cells_per_condition_ignores_the_other_conditions():
    """A condition's draw depends on its own name and cells, not its neighbors'."""
    alone = _conditions({"a": 100})
    with_neighbor = _conditions({"z": 30, "a": 100})

    keep_alone = cap_cells_per_condition(alone, max_cells=10, seed=0)
    keep_with = cap_cells_per_condition(with_neighbor, max_cells=10, seed=0)

    np.testing.assert_array_equal(keep_alone, keep_with[30:])


def test_cap_cells_per_condition_draws_only_eligible_cells():
    conditions = _conditions({"a": 30})
    eligible = np.arange(30) % 2 == 0  # 15 eligible cells

    keep = cap_cells_per_condition(conditions, max_cells=10, eligible=eligible)

    assert keep.sum() == 10
    assert not np.any(keep & ~eligible)

    keep_all = cap_cells_per_condition(conditions, max_cells=20, eligible=eligible)
    np.testing.assert_array_equal(keep_all, eligible)
