import numpy as np
import pandas as pd
import pytest
from cccrise.anova import (
    run_multiple_factors_anova,
    run_saved_factors_anova,
)

from cccrise_paper.validation.stability import (
    JACKKNIFE_AXIS,
    SEED_AXIS,
    STAGE_CPD,
    STAGE_RISE,
    align_to_reference_components,
    summarize_anova_stability,
    top_lr_pairs,
)


def _synthetic_factors(
    n_lr: int = 10, rank: int = 3, seed: int = 42
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((8, rank))
    B = rng.standard_normal((5, rank))
    C = rng.standard_normal((5, rank))
    D = rng.standard_normal((n_lr, rank))
    return [A, B, C, D]


# =============================================================================
# Alignment helpers
# =============================================================================


def test_align_to_reference_components_exact_match():
    factors = _synthetic_factors(n_lr=10, rank=3, seed=1)
    values = np.array([1.5, -2.0, 0.5])
    aligned = align_to_reference_components(factors, factors, values)

    assert len(aligned) == 3
    assert list(aligned["Component"]) == [1, 2, 3]
    assert list(aligned["MatchedComponent"]) == [1, 2, 3]
    np.testing.assert_allclose(aligned["Value"], values)
    np.testing.assert_allclose(aligned["MatchScore"], [1.0, 1.0, 1.0])
    np.testing.assert_allclose(aligned["SignedCosine"], [1.0, 1.0, 1.0])


def test_align_to_reference_components_sign_flip():
    ref_factors = _synthetic_factors(n_lr=10, rank=2, seed=2)
    rep_factors = [f.copy() for f in ref_factors]
    # Invert sign of component 2 in replicate Mode 3 (LR)
    rep_factors[3][:, 1] = -rep_factors[3][:, 1]

    # Suppose raw replicate difference was -3.0 on comp 2
    raw_values = np.array([1.0, -3.0])
    aligned = align_to_reference_components(ref_factors, rep_factors, raw_values)

    assert aligned.loc[aligned["Component"] == 2, "MatchedComponent"].iloc[0] == 2
    np.testing.assert_allclose(
        aligned.loc[aligned["Component"] == 2, "SignedCosine"].iloc[0], -1.0
    )
    # Value should be flipped from -3.0 to +3.0 to match reference orientation
    np.testing.assert_allclose(
        aligned.loc[aligned["Component"] == 2, "Value"].iloc[0], 3.0
    )


def test_align_to_reference_components_permutation():
    ref_factors = _synthetic_factors(n_lr=10, rank=3, seed=3)
    rep_factors = [f.copy() for f in ref_factors]
    # Swap columns 0 and 2 in all replicate modes
    for m in range(4):
        rep_factors[m][:, [0, 2]] = rep_factors[m][:, [2, 0]]

    raw_values = np.array([10.0, 20.0, 30.0])  # raw values on comp 1, 2, 3 of replicate
    aligned = align_to_reference_components(ref_factors, rep_factors, raw_values)

    # Reference comp 1 was moved to replicate comp 3 (raw value 30.0)
    # Reference comp 2 stayed replicate comp 2 (raw value 20.0)
    # Reference comp 3 was moved to replicate comp 1 (raw value 10.0)
    comp1_row = aligned[aligned["Component"] == 1].iloc[0]
    comp3_row = aligned[aligned["Component"] == 3].iloc[0]

    assert comp1_row["MatchedComponent"] == 3
    np.testing.assert_allclose(comp1_row["Value"], 30.0)
    assert comp3_row["MatchedComponent"] == 1
    np.testing.assert_allclose(comp3_row["Value"], 10.0)


def test_top_lr_pairs():
    lr_symbols = np.array(["L1_R1", "L2_R2", "L3_R3", "L4_R4", "L5_R5"])
    D = np.array(
        [
            [0.1, 0.9],
            [0.8, -0.2],
            [0.3, 0.4],
            [-0.95, 0.05],
            [0.0, -0.85],
        ]
    )
    df = top_lr_pairs(D, lr_symbols, top_n=2)
    assert len(df) == 4  # 2 components * 2 slots

    c1 = df[df["Component"] == 1].sort_values("TopRank")
    assert list(c1["LRPair"]) == ["L4_R4", "L2_R2"]
    np.testing.assert_allclose(c1["DLoading"], [-0.95, 0.8])

    c2 = df[df["Component"] == 2].sort_values("TopRank")
    assert list(c2["LRPair"]) == ["L1_R1", "L5_R5"]


# =============================================================================
# Summary
# =============================================================================


def test_summarize_anova_stability_metrics():
    # Component 1: large eta, significant, positive diff
    # Component 2: small eta, p > 0.05, 0 diff
    # Component 3: medium eta, mixed p, negative diff
    rows = []
    for b in range(100):
        rows.append(
            {
                "Axis": JACKKNIFE_AXIS,
                "Stage": STAGE_CPD,
                "Replicate": b,
                "Component": 1,
                "MatchedComponent": 1,
                "EtaSquared": 0.6 + 0.01 * (b % 5 - 2),
                "F": 15.0 + (b % 5),
                "P": 0.001 if b < 95 else 0.06,
                "PAdj": 0.003 if b < 95 else 0.09,  # 95% significant (< 0.05)
                "GroupMeanDiff": 2.0 + 0.1 * (b % 5 - 2),
                "FMS": 0.95,
            }
        )
        rows.append(
            {
                "Axis": JACKKNIFE_AXIS,
                "Stage": STAGE_CPD,
                "Replicate": b,
                "Component": 2,
                "MatchedComponent": 2,
                "EtaSquared": 0.02 + 0.001 * (b % 5 - 2),
                "F": 0.5 + 0.1 * (b % 5),
                "P": 0.40,
                "PAdj": 0.40,
                "GroupMeanDiff": 0.0 if b < 80 else 0.5,
                "FMS": 0.90,
            }
        )
        rows.append(
            {
                "Axis": JACKKNIFE_AXIS,
                "Stage": STAGE_CPD,
                "Replicate": b,
                "Component": 3,
                "MatchedComponent": 3,
                "EtaSquared": 0.3 + 0.02 * (b % 3 - 1),
                "F": 8.0 + (b % 3),
                "P": 0.02 if b < 60 else 0.10,
                "PAdj": 0.03 if b < 60 else 0.15,  # 60% significant
                "GroupMeanDiff": -1.5 + 0.05 * (b % 3 - 1),
                "FMS": 0.80,
            }
        )

    df = pd.DataFrame(rows)
    # Rows of other axes and of the RISE stage must not leak into the summary.
    noise = df.assign(EtaSquared=0.99, P=0.0, PAdj=0.0, FMS=0.0)
    df = pd.concat(
        [
            df,
            noise.assign(Axis=SEED_AXIS),
            noise.assign(Stage=STAGE_RISE),
        ],
        ignore_index=True,
    )
    reference_anova = pd.DataFrame(
        {
            "Component": [1, 2, 3],
            "EtaSquared": [0.6, 0.02, 0.3],
            "F": [15.0, 0.5, 8.0],
            "P": [0.001, 0.40, 0.02],
            "PAdj": [0.003, 0.40, 0.03],
            "GroupMeanDiff": [2.0, 0.0, -1.5],
        }
    )
    summary = summarize_anova_stability(
        df, reference_anova, JACKKNIFE_AXIS, ci_level=90.0, alpha=0.05
    )

    assert len(summary) == 3
    assert (summary["NReplicates"] == 100).all()
    s1 = summary[summary["Component"] == 1].iloc[0]
    assert s1["FracSignificant"] == 0.95
    assert s1["FracSameSignAsReference"] == 1.0
    assert s1["CILow"] < s1["ReferenceEtaSquared"] < s1["CIHigh"]
    assert s1["ReferenceEtaSquared"] == 0.6
    assert s1["ReferenceGroupMeanDiff"] == 2.0
    assert s1["MedianFMS"] == 0.95

    s2 = summary[summary["Component"] == 2].iloc[0]
    assert s2["FracSignificant"] == 0.0
    assert np.isnan(s2["FracSameSignAsReference"])  # ReferenceGroupMeanDiff is 0.0

    s3 = summary[summary["Component"] == 3].iloc[0]
    assert s3["FracSignificant"] == 0.60
    assert s3["FracSameSignAsReference"] == 1.0
    assert s3["ReferenceGroupMeanDiff"] == -1.5


def test_run_saved_factors_anova_and_multiple_associations():
    """`run_saved_factors_anova`, `run_multiple_factors_anova`, and the Figure 3
    association plots work."""
    import os

    # `resolve_factors_and_metadata` falls back to loading the real ALAD
    # source file for `ALADstatus` annotations not stored in the saved
    # factors dataset; that file is private and absent on CI runners.
    if not os.path.exists("/opt/IVCSC/BAL-scRNAseq.raw.h5ad"):
        pytest.skip("requires local ALAD source data")

    import matplotlib.pyplot as plt
    from cccrise.factors import load_factors_netcdf

    from cccrise_paper.figures import common
    from cccrise_paper.figures.figure3 import _common as figure3_data
    from cccrise_paper.runners.cohorts import import_alad

    alad_adata = import_alad(gene_threshold=0.001, normalize=True)
    ds = load_factors_netcdf("cccrise_paper/data/factors/bal_alad_factors.nc")
    n_cond = ds.sizes["condition"]
    cond_names = [str(c) for c in ds["condition"].values]
    s2g = pd.Series(
        [
            "control" if i % 3 == 0 else "declined" if i % 3 == 1 else "recovered"
            for i in range(n_cond)
        ],
        index=cond_names,
    )

    # Test running ANOVA on bal_alad_factors.nc with kwargs
    df = run_saved_factors_anova(
        "cccrise_paper/data/factors/bal_alad_factors.nc",
        adata=alad_adata,
        sample_to_group=s2g,
        group_column="ALADstatus",
        levels=["control", "declined"],
        control_label="control",
        association_name="Control vs Declined",
    )
    assert isinstance(df, pd.DataFrame)
    assert len(df) == ds.sizes["cpd_component"]
    assert df["Association"].iloc[0] == "Control vs Declined"
    assert {
        "Component",
        "F",
        "P",
        "PAdj",
        "EtaSquared",
        "GroupMeanDiff",
        "Significant",
        "NGroups",
        "GroupSizes",
    }.issubset(df.columns)

    # Test plotting subplots
    fig, ax = plt.subplots()
    common.plot_association_effect_sizes(df, ax)
    plt.close(fig)

    # Test multiple associations with global correction
    associations_config = [
        {
            "name": "Control vs. ALAD",
            "group_column": "ALADstatus",
            "control_label": "control",
            "other_label": "alad",
        },
        {
            "name": "Control vs. Declined",
            "group_column": "ALADstatus",
            "levels": ["control", "declined"],
            "control_label": "control",
        },
    ]
    multi_df = run_multiple_factors_anova(
        "cccrise_paper/data/factors/bal_alad_factors.nc",
        adata=alad_adata,
        associations=associations_config,
        global_correction=True,
    )
    assert len(multi_df) == 2 * ds.sizes["cpd_component"]
    assert set(multi_df["Association"]) == {"Control vs. ALAD", "Control vs. Declined"}

    # Test summary heatmap
    fig_hm, ax_hm = plt.subplots()
    common.plot_association_heatmap(multi_df, ax_hm)
    plt.close(fig_hm)

    # Test component loadings by outcome, with regrouping and patient pairing
    fig_bp, ax_bp = plt.subplots()
    common.plot_category_component_weights(
        figure3_data.factors_adata(),
        1,
        "ALADstatus",
        ax_bp,
        anova_df=df,
        patient_column="patient_id",
        levels=["control", "declined"],
        control_label="control",
    )
    plt.close(fig_bp)

    # Test the full Figure 3 build (all ALAD associations)
    fig_3 = common.build_figure("3")
    assert isinstance(fig_3, plt.Figure)
    plt.close(fig_3)
