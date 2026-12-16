"""Tests for cccrise.rank_selection.

Only the CPD stage is covered here. The RISE-side bi-cross-validation and its
compression moved to `scrise`, and are tested there; what remains is the
interaction tensor's own rank criteria: fit R2X and collinearity across seeded
starts, the distinct minima those starts reach, and imputation.
"""

from typing import Any

import numpy as np
import pandas as pd
import pytest
from tensorly.cp_tensor import CPTensor, cp_to_tensor
from tensorly.decomposition import parafac
from tlviz.factor_tools import factor_match_score

from cccrise.ccc_rise import CPD_FIT_OPTIONS
from cccrise.rank_selection import (
    calculate_r2x,
    cpd_backend,
    cpd_component_collinearity,
    cpd_imputation_sweep,
    distinct_minima,
    fit_cpd_on_device,
    masked_cpd_reconstruction,
    max_mode_cosines,
    per_component_fms,
    save_rank_sweep,
)

IMPUTATION_FIT: dict[str, Any] = {**CPD_FIT_OPTIONS, "n_iter_max": 500, "tol": 1e-10}


def _simulate_cpd_tensor(
    shape: tuple[int, ...], rank: int, noise_std: float = 0.05, random_state: int = 0
) -> np.ndarray:
    """Simulate a plain CPD tensor of a known true rank, plus noise."""
    rng = np.random.default_rng(random_state)
    factors = [rng.normal(size=(dim, rank)) for dim in shape]
    tensor = cp_to_tensor((np.ones(rank), factors))
    tensor += rng.normal(scale=noise_std, size=tensor.shape)
    return tensor


def _cpd_fit(tensor: np.ndarray, rank: int, n_iter_max: int = 2000, tol: float = 1e-12):
    """Fit CPD with the production options, from one seeded start."""
    weights, factors = parafac(
        tensor,
        rank=rank,
        n_iter_max=n_iter_max,
        tol=tol,
        random_state=0,
        **CPD_FIT_OPTIONS,
    )
    return weights, factors, calculate_r2x(weights, factors, tensor)


def _factors_with_pair(
    dims: tuple[int, ...], flip_mode: int | None
) -> list[np.ndarray]:
    """Rank-3 factors whose components 0 and 1 are near-duplicates in every
    mode, negated in `flip_mode` if given (the canceling-pair signature).
    Component 2 is independent noise."""
    rng = np.random.default_rng(0)
    factors = []
    for mode, dim in enumerate(dims):
        base = rng.normal(size=dim)
        col1 = -base if mode == flip_mode else base
        other = rng.normal(size=(dim, 1))
        factors.append(np.column_stack([base, col1, other.ravel()]))
    return factors


def test_cpd_component_collinearity_flags_duplicate_and_canceling_pairs():
    weights = np.ones(3)
    dims = (5, 6, 6, 8)

    duplicate = {3: (weights, _factors_with_pair(dims, flip_mode=None))}
    df = cpd_component_collinearity(duplicate)
    assert df.loc[df["Rank"] == 3, "MaxModesCollinear"].item() == 4
    assert df.loc[df["Rank"] == 3, "WorstPairCanceling"].item() is False

    canceling = {3: (weights, _factors_with_pair(dims, flip_mode=1))}
    df = cpd_component_collinearity(canceling)
    assert df.loc[df["Rank"] == 3, "WorstPairCanceling"].item() is True


def test_cpd_component_collinearity_rank_below_two_is_trivial():
    df = cpd_component_collinearity({1: (np.ones(1), [np.ones((4, 1))] * 4)})
    row = df.iloc[0]
    assert row["MaxModesCollinear"] == 0
    assert pd.isna(row["WorstPairCanceling"])


def test_calculate_r2x_matches_the_reconstruction():
    tensor = _simulate_cpd_tensor((5, 6, 6, 9), rank=2, noise_std=0.5, random_state=4)
    weights, factors, r2x = _cpd_fit(tensor, 2, n_iter_max=100, tol=1e-8)
    residual = tensor - cp_to_tensor((weights, factors))
    assert r2x == pytest.approx(1 - np.sum(residual**2) / np.sum(tensor**2), abs=1e-10)


def test_max_mode_cosines_reads_the_most_collinear_pair_per_mode():
    factors = _factors_with_pair((5, 6, 6, 8), flip_mode=1)
    assert max_mode_cosines(factors) == pytest.approx([1.0] * 4)
    assert np.isnan(max_mode_cosines([np.ones((4, 1))] * 4)).all()


def _start_fms(rank: int, fms: dict[tuple[int, int], float]) -> pd.DataFrame:
    return pd.DataFrame(
        {"Rank": rank, "SeedA": a, "SeedB": b, "FMS": v} for (a, b), v in fms.items()
    )


def test_distinct_minima_groups_starts_by_agreement():
    """Starts 0-2 agree (0-2 only through 1), start 3 is alone: two minima,
    the larger first, each scored against the larger's best start."""
    fms = {
        (0, 1): 0.99,
        (1, 2): 0.97,
        (0, 2): 0.9,
        (0, 3): 0.6,
        (1, 3): 0.6,
        (2, 3): 0.7,
    }
    r2x = pd.Series(
        [0.5, 0.52, 0.51, 0.4],
        index=pd.MultiIndex.from_product([[4], range(4)], names=["Rank", "Seed"]),
    )
    minima = distinct_minima(_start_fms(4, fms), r2x)
    assert minima["Starts"].tolist() == [3, 1]
    assert minima["R2X"].tolist() == [0.52, 0.4]
    assert minima["FMS"].tolist() == [1.0, 0.6]
    assert minima["Order"].tolist() == [1, 2]
    assert not minima["Tied"].any()
    assert minima["Seeds"].tolist() == [(0, 1, 2), (3,)]


def test_distinct_minima_ties_have_no_fmax():
    fms = {
        (0, 1): 0.99,
        (2, 3): 0.99,
        (0, 2): 0.5,
        (0, 3): 0.5,
        (1, 2): 0.5,
        (1, 3): 0.5,
    }
    r2x = pd.Series(
        [0.4, 0.4, 0.6, 0.6],
        index=pd.MultiIndex.from_product([[4], range(4)], names=["Rank", "Seed"]),
    )
    minima = distinct_minima(_start_fms(4, fms), r2x)
    assert minima["Tied"].all()
    # The reference is the tied minimum with the higher R2X
    assert minima["R2X"].tolist() == [0.6, 0.4]
    assert minima["FMS"].tolist() == [1.0, 0.5]


# =============================================================================
# Device and precision
# =============================================================================


def test_cpd_backend_picks_the_device():
    assert cpd_backend("cpu") == "numpy"
    with pytest.raises(ValueError, match="device"):
        cpd_backend("tpu")


def test_float32_and_float64_fits_agree():
    tensor = _simulate_cpd_tensor((8, 9, 9, 20), rank=3, random_state=7)
    fits = {
        dtype: fit_cpd_on_device(
            tensor, 3, "cpu", dtype, random_state=0, **IMPUTATION_FIT
        )
        for dtype in ("float32", "float64")
    }
    for weights, factors in fits.values():
        assert weights.dtype == np.float64
        assert all(f.dtype == np.float64 for f in factors)
    fms = per_component_fms(fits["float32"][1], fits["float64"][1])["FMS"]
    assert (fms > 0.999).all()


# =============================================================================
# Entry-masked imputation
# =============================================================================


def test_masked_cpd_reconstruction_imputes_a_low_rank_tensor():
    """Held-out entries of a noise-free low-rank tensor are recovered, and the
    values at those entries never reach the fit."""
    tensor = _simulate_cpd_tensor((8, 9, 9, 20), rank=3, noise_std=0.0, random_state=1)
    observed = np.random.default_rng(0).uniform(size=tensor.shape) > 0.2
    recon = masked_cpd_reconstruction(tensor, observed, 3, **IMPUTATION_FIT)
    np.testing.assert_allclose(recon[~observed], tensor[~observed], atol=1e-4)

    corrupted = np.where(observed, tensor, 1e3)
    np.testing.assert_allclose(
        masked_cpd_reconstruction(corrupted, observed, 3, **IMPUTATION_FIT), recon
    )


def test_cpd_imputation_peaks_at_the_true_rank():
    true_rank = 3
    tensor = _simulate_cpd_tensor(
        (10, 12, 12, 30), rank=true_rank, noise_std=1.0, random_state=5
    )
    df = cpd_imputation_sweep(
        tensor, [1, 2, 3, 6], n_repeats=2, n_folds=5, l2_reg=0.1, **IMPUTATION_FIT
    )
    assert len(df) == 2 * 4 and set(df["Repeat"]) == {0, 1}
    r2x = df.groupby("Rank")["ImputationR2X"]
    assert r2x.mean().idxmax() == true_rank
    assert (r2x.std() < 0.01).all()


def test_saved_sweep_keeps_its_rise_rank_start_fms_and_attrs(tmp_path):
    sweep = pd.DataFrame({"Rank": [1, 2], "Start": [0, 0], "FitR2X": [0.5, 0.7]})
    start_fms = _start_fms(2, {(0, 1): 0.99})
    path = tmp_path / "cpd_rank.parquet"
    save_rank_sweep(path, sweep, rise_rank=4, start_fms=start_fms, attrs={"note": "x"})
    loaded = pd.read_parquet(path)
    pd.testing.assert_frame_equal(loaded, sweep)
    fms_file = "cpd_rank_start_fms.parquet"
    assert loaded.attrs == {"rise_rank": 4, "start_fms": fms_file, "note": "x"}
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / fms_file), start_fms)
    assert sweep.attrs == {}


# =============================================================================
# Component matching
# =============================================================================


def _random_factors(dims: tuple[int, ...], rank: int, random_state: int) -> list:
    rng = np.random.default_rng(random_state)
    return [rng.random((dim, rank)) for dim in dims]


def test_per_component_fms_is_one_against_itself():
    factors = _random_factors((5, 4, 4, 7), rank=3, random_state=1)
    df = per_component_fms(factors, factors)

    assert list(df["Component"]) == [1, 2, 3]
    assert list(df["MatchedComponent"]) == [1, 2, 3]
    np.testing.assert_allclose(df["FMS"], 1.0, atol=1e-9)


@pytest.mark.parametrize("skip_modes", [(), (3,), (1, 2)])
def test_per_component_fms_mean_reproduces_tlviz_fms(skip_modes):
    """The per-component values are a decomposition of the aggregate FMS the
    Methods define, not a different metric, so their mean must equal it."""
    dims = (5, 4, 4, 7)
    a = _random_factors(dims, rank=3, random_state=2)
    b = _random_factors(dims, rank=3, random_state=3)

    kept = [m for m in range(len(dims)) if m not in skip_modes]
    reference = factor_match_score(
        CPTensor((np.ones(3), [a[m] for m in kept])),
        CPTensor((np.ones(3), [b[m] for m in kept])),
        consider_weights=False,
    )
    mine = per_component_fms(a, b, skip_modes)
    np.testing.assert_allclose(mine["FMS"].mean(), reference, atol=1e-9)


def test_per_component_fms_reports_the_runner_up_match():
    """A component's runner-up must be a different component."""
    a = _random_factors((6, 5, 5, 8), rank=3, random_state=4)
    b = _random_factors((6, 5, 5, 8), rank=3, random_state=5)
    df = per_component_fms(a, b)

    assert (df["RunnerUpComponent"] != df["MatchedComponent"]).all()
    assert (df["RunnerUpComponent"] >= 1).all()
    assert (df["RunnerUpComponent"] <= 3).all()
    assert df["RunnerUpFMS"].notna().all()
    assert (df["RunnerUpFMS"] >= 0.0).all()


def test_per_component_fms_compares_all_modes_by_default():
    dims = (5, 4, 3, 6)
    a = _random_factors(dims, rank=2, random_state=10)
    b = _random_factors(dims, rank=2, random_state=11)
    df = per_component_fms(a, b)
    for mode in range(len(dims)):
        assert df[f"SignedCosMode{mode}"].notna().all()


def test_per_component_fms_runner_up_is_absent_at_rank_one():
    a = _random_factors((6, 5, 5, 8), rank=1, random_state=6)
    df = per_component_fms(a, a)

    assert list(df["RunnerUpComponent"]) == [-1]
    assert df["RunnerUpFMS"].isna().all()


def test_per_component_fms_signed_cosines_are_nan_on_skipped_modes():
    """The congruence product is absolute, so a genuine sign reversal is only
    visible in the per-mode signed cosines."""
    a = _random_factors((6, 5, 5, 8), rank=2, random_state=7)
    b = [f.copy() for f in a]
    b[0] = -b[0]

    df = per_component_fms(a, b, skip_modes=(1, 2))

    np.testing.assert_allclose(df["FMS"], 1.0, atol=1e-9)
    np.testing.assert_allclose(df["SignedCosMode0"], -1.0, atol=1e-9)
    np.testing.assert_allclose(df["SignedCosMode3"], 1.0, atol=1e-9)
    assert df["SignedCosMode1"].isna().all()
    assert df["SignedCosMode2"].isna().all()
