"""Tests for cccrise.resampling."""

from typing import Any, cast

import anndata
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_array

from cccrise.resampling import jackknife_units, leave_out_patient, replicate_seed


def _cohort() -> anndata.AnnData:
    """Four samples of eight cells, the first two from one patient."""
    counts = np.random.default_rng(0).poisson(3.0, size=(32, 6)).astype(np.float32)
    sample = np.repeat(["S0", "S1", "S2", "S3"], 8)
    obs = pd.DataFrame({"sample": pd.Categorical(sample)})
    obs.index = obs.index.astype(str)
    obs["patient"] = np.repeat(["P_pair", "P_pair", "P3", "P2"], 8)
    return anndata.AnnData(X=csr_array(counts), obs=obs)


def test_jackknife_units_are_sorted_patients():
    np.testing.assert_array_equal(
        jackknife_units(_cohort(), "patient"), ["P2", "P3", "P_pair"]
    )


def test_leave_out_patient_drops_every_condition_of_the_patient():
    adata = _cohort()
    left = leave_out_patient(adata, "patient", "P_pair")

    assert set(left.obs["sample"]) == {"S2", "S3"}
    np.testing.assert_allclose(
        left.var["means"], cast(Any, adata.X)[16:].mean(axis=0), rtol=1e-6
    )
    # The caller's object is untouched.
    assert adata.n_obs == 32


def test_leave_out_patient_rejects_an_unknown_patient():
    with pytest.raises(ValueError, match="No cells"):
        leave_out_patient(_cohort(), "patient", "nobody")


def test_replicate_seed_determinism():
    assert replicate_seed(0, 0) == 1
    assert replicate_seed(0, 5) == 6
    assert replicate_seed(42, 3) == 42004
