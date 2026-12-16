"""Tests for cccrise.anova."""

import anndata
import numpy as np
import pandas as pd
import pytest
from scipy.stats import f_oneway, ttest_ind

from cccrise.anova import (
    _eta_squared,
    adjust_pvalues,
    anova_component_associations,
    get_sample_to_group,
    prepare_group_labels,
)
from cccrise.import_data import add_cond_idxs
from cccrise.resampling import leave_out_patient


def _synthetic_cohort(
    n_conditions: int = 20, cells_per_cond: int = 10, n_genes: int = 8, seed: int = 123
) -> anndata.AnnData:
    rng = np.random.default_rng(seed)
    X = rng.exponential(scale=1.0, size=(n_conditions * cells_per_cond, n_genes))
    samples = [
        f"Sample_{i}" for i in range(n_conditions) for _ in range(cells_per_cond)
    ]
    groups = [
        "Ctrl" if i < n_conditions // 2 else "Treat"
        for i in range(n_conditions)
        for _ in range(cells_per_cond)
    ]
    gene_names = [f"Gene_{i}" for i in range(n_genes)]
    adata = anndata.AnnData(
        X=X,
        obs=pd.DataFrame({"Sample": samples, "Group": groups}),
        var=pd.DataFrame(index=gene_names),
    )
    adata.var["means"] = np.asarray(X.mean(axis=0)).ravel()
    return adata


def test_eta_squared_matches_hand_computed_sums_of_squares():
    """Verify eta-squared SS_between / SS_total matches manual formula."""
    group1 = np.array([2.0, 4.0, 6.0])
    group2 = np.array([10.0, 12.0, 14.0])
    # Grand mean = 8.0, SS_between = 96.0, SS_within = 16.0, SS_total = 112.0
    expected_eta = 96.0 / 112.0
    computed_eta = _eta_squared([group1, group2])
    np.testing.assert_allclose(computed_eta, expected_eta)


def test_two_group_anova_f_equals_squared_t():
    """Verify one-way ANOVA F-statistic on two groups equals two-sample t^2."""
    rng = np.random.default_rng(42)
    n1, n2 = 12, 15
    g1 = rng.normal(loc=1.0, scale=1.5, size=n1)
    g2 = rng.normal(loc=2.5, scale=1.5, size=n2)

    A = np.column_stack([np.concatenate([g1, g2])])  # 1 component
    labels = pd.Series(["Ctrl"] * n1 + ["Treat"] * n2)

    adata = anndata.AnnData(X=np.zeros((len(labels), 1)), uns={"A": A})
    res = anova_component_associations(adata, labels, control_label="Ctrl")

    f_stat = res.loc[0, "F"]
    t_stat = ttest_ind(g2, g1, equal_var=True).statistic
    np.testing.assert_allclose(f_stat, t_stat**2)
    np.testing.assert_allclose(
        res.loc[0, "GroupMeanDiff"], float(g2.mean() - g1.mean())
    )


def test_anova_reports_nan_for_a_degenerate_component():
    """A component with a group having fewer than 2 samples reports NaN rather
    than raising an error, so a stability replicate survives."""
    A = np.array([[1.0], [2.0], [3.0], [4.0]])
    labels = pd.Series(["Ctrl", "Treat", "Treat", "Treat"])  # Ctrl has only 1 sample

    adata = anndata.AnnData(X=np.zeros((4, 1)), uns={"A": A})
    res = anova_component_associations(adata, labels, control_label="Ctrl")

    assert len(res) == 1
    assert np.isnan(res.loc[0, "F"])
    assert np.isnan(res.loc[0, "P"])
    assert np.isnan(res.loc[0, "EtaSquared"])
    assert np.isnan(res.loc[0, "GroupMeanDiff"])
    assert not res.loc[0, "Significant"]


def test_anova_keeps_a_single_condition_group_when_allowed():
    """`min_group_size=1` keeps a group of one in the test instead of voiding
    it, matching scipy's one-way ANOVA on the same groups."""
    A = np.array([[1.0], [2.0], [3.0], [4.0], [6.0]])
    labels = pd.Series(["Ctrl", "Treat", "Treat", "Treat", "Other"])

    adata = anndata.AnnData(X=np.zeros((5, 1)), uns={"A": A})
    res = anova_component_associations(adata, labels, min_group_size=1)

    expected = f_oneway([1.0], [6.0], [2.0, 3.0, 4.0])
    np.testing.assert_allclose(res.loc[0, "F"], expected.statistic)
    np.testing.assert_allclose(res.loc[0, "P"], expected.pvalue)


def test_get_sample_to_group_is_ordered_by_condition_unique_idxs():
    """`anova_component_associations` reads `sample_to_group` as aligned to
    `uns["A"]`'s rows, which are in `condition_unique_idxs` order -- on a
    jackknife replicate's roster as on the full cohort's."""
    adata = _synthetic_cohort(n_conditions=6)
    resampled = add_cond_idxs(leave_out_patient(adata, "Sample", "Sample_2"), "Sample")

    sample_to_group = get_sample_to_group(resampled, "Sample", "Group")

    rows = resampled.obs["condition_unique_idxs"].to_numpy()
    labels = resampled.obs["Sample"].to_numpy().astype(str)
    for row, label in zip(rows, labels, strict=True):
        assert sample_to_group.index[row] == label


def test_adjust_pvalues_methods():
    """Verify multiple test correction methods and preservation of NaNs."""
    ps = [0.01, 0.04, 0.03, float("nan")]

    # Raw / None
    np.testing.assert_allclose(
        adjust_pvalues(ps, method=None),
        [0.01, 0.04, 0.03, np.nan],
    )

    # Bonferroni: min(p * 3, 1.0)
    np.testing.assert_allclose(
        adjust_pvalues(ps, method="bonferroni"),
        [0.03, 0.12, 0.09, np.nan],
    )

    # Benjamini-Hochberg FDR
    bh = adjust_pvalues(ps, method="fdr_bh")
    assert np.isnan(bh[3])
    assert bh[0] == pytest.approx(0.03)  # 0.01 * 3 / 1
    assert bh[2] == pytest.approx(0.04)  # 0.03 * 3 / 2 = 0.045 -> monotonized to 0.04
    assert bh[1] == pytest.approx(0.04)  # 0.04 * 3 / 3 = 0.04

    # Holm-Bonferroni
    holm = adjust_pvalues(ps, method="holm")
    assert np.isnan(holm[3])
    assert holm[0] == pytest.approx(0.03)  # 0.01 * 3
    assert holm[2] == pytest.approx(0.06)  # 0.03 * 2
    assert holm[1] == pytest.approx(0.06)  # max(0.06, 0.04 * 1)


def test_anova_component_associations_with_correction():
    """`anova_component_associations` incorporates multiple testing corrections into PAdj and Significant."""
    A = np.array(
        [
            [1.0, 10.0],
            [1.1, 10.1],
            [5.0, 1.0],
            [5.2, 1.2],
        ]
    )
    adata = anndata.AnnData(
        X=np.zeros((4, 2)),
        obs=pd.DataFrame({"sample": ["S1", "S2", "S3", "S4"]}),
        uns={"A": A},
    )
    s2g = pd.Series(["Ctrl", "Ctrl", "Treat", "Treat"], index=["S1", "S2", "S3", "S4"])

    # Uncorrected
    df_raw = anova_component_associations(adata, s2g, alpha=0.05, correction=None)
    assert "PAdj" in df_raw.columns
    np.testing.assert_allclose(df_raw["P"], df_raw["PAdj"])

    # Bonferroni corrected
    df_bonf = anova_component_associations(
        adata, s2g, alpha=0.05, correction="bonferroni"
    )
    np.testing.assert_allclose(
        df_bonf["PAdj"], np.clip(df_raw["P"] * len(df_raw), 0.0, 1.0)
    )


def test_prepare_group_labels():
    """`prepare_group_labels` correctly handles levels filtering, mapping, and binary collapsing."""
    raw = pd.Series(
        ["control", "declined", "recovered", "control", "unknown"],
        index=["S1", "S2", "S3", "S4", "S5"],
    )

    # Levels subsetting
    s_levels = prepare_group_labels(raw, levels=["control", "declined"])
    assert s_levels["S1"] == "control"
    assert s_levels["S2"] == "declined"
    assert pd.isna(s_levels["S3"])
    assert pd.isna(s_levels["S5"])

    # Mapping
    s_map = prepare_group_labels(
        raw, mapping={"control": "Healthy", "declined": "Diseased"}
    )
    assert s_map["S1"] == "Healthy"
    assert s_map["S2"] == "Diseased"
    assert pd.isna(s_map["S3"])

    # Binary collapsing
    s_collapse = prepare_group_labels(raw, control_label="control", other_label="alad")
    assert s_collapse["S1"] == "control"
    assert s_collapse["S2"] == "alad"
    assert s_collapse["S3"] == "alad"
