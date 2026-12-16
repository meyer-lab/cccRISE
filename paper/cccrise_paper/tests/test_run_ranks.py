"""Tests for the paper's rank-selection runners."""

from dataclasses import replace
from math import comb
from typing import Any
from unittest.mock import patch

import anndata
import numpy as np
import pandas as pd
import pytest
from tensorly.cp_tensor import cp_to_tensor

from cccrise_paper.runners.datasets import DATASETS
from cccrise_paper.runners.provenance import sidecar_path

#: Canonical-fit provenance `_run_cpd_rank` stands in for the factors sidecar.
CANONICAL_PROVENANCE: dict[str, Any] = {
    "rank_selection": {"rise": {"rank": 5}, "cpd": {"rank": 2}},
    "complex_sep": "&",
    "communication_score": "expression_product",
    "hill_k": 0.5,
    "resulting_dims": {},
    "lr_pairs_annotated": 36,
    "r2x_pf2": 0.1,
}


def _simulate_cpd_tensor(
    shape: tuple[int, ...], rank: int, noise_std: float = 0.05, random_state: int = 0
) -> np.ndarray:
    """Simulate a plain CPD tensor of a known true rank, plus noise."""
    rng = np.random.default_rng(random_state)
    factors = [rng.normal(size=(dim, rank)) for dim in shape]
    tensor = cp_to_tensor((np.ones(rank), factors))
    tensor += rng.normal(scale=noise_std, size=tensor.shape)
    return tensor


def _run_cpd_rank(tensor: np.ndarray, output_path, **kwargs):
    """`run_cpd_rank_selection` on `tensor` in place of the canonical ALAD
    tensor, with the canonical fit's provenance stubbed."""
    import cccrise_paper.runners.run_cpd_rank as runner

    with (
        patch.object(runner, "canonical_tensor", return_value=tensor),
        patch.object(runner, "read_metadata", return_value=CANONICAL_PROVENANCE),
        # DATASETS["alad"] points at the real (private, multi-GB) BAL
        # source file, which isn't present in CI; only the mocked tensor
        # above should matter here, so stub out the hash of that file.
        patch("cccrise_paper.runners._cli.sha256_file", return_value="0" * 64),
    ):
        # CPU: the GPU extra (CuPy) isn't installed in CI.
        kwargs.setdefault("cpd_device", "cpu")
        return runner.run_cpd_rank_selection(
            replace(DATASETS["alad"], backend=None), output_path=output_path, **kwargs
        )


def _run_start_sweep(tmp_path, true_rank: int = 3):
    """`_run_cpd_rank` over ranks 1-4 from three seeded starts (seeds 7-9),
    without imputation."""
    tensor = _simulate_cpd_tensor((24, 10, 10, 36), rank=true_rank, random_state=22)
    return _run_cpd_rank(
        tensor,
        tmp_path / "cpd.parquet",
        ranks=[1, 2, 3, 4],
        n_starts=3,
        cpd_n_iter_max=2000,
        cpd_tol=1e-12,
        imputation_repeats=0,
        random_state=7,
    )


def test_runner_fits_every_rank_from_seeded_starts(tmp_path):
    """One row per (rank, start), start 0 the production seed."""
    df, _out, sidecar = _run_start_sweep(tmp_path)
    assert df.groupby("Rank").size().to_dict() == {1: 3, 2: 3, 3: 3, 4: 3}
    assert set(df.loc[df["Start"] == 0, "Seed"]) == {7}
    assert df.groupby("Rank")["FitR2X"].median().is_monotonic_increasing
    assert df.loc[df["Rank"] == 1, "MaxCosA"].isna().all()
    assert df.loc[df["Rank"] > 1, [f"MaxCos{m}" for m in "ABCD"]].notna().all().all()
    text = sidecar.read_text()
    for field in ("n_starts: 3", "cpd_dtype: float32", "cpd_backend: numpy"):
        assert field in text
    assert "compress" not in text


def test_runner_writes_every_pair_of_starts_agreement(tmp_path):
    """The FMS of every pair of a rank's starts; at the true rank every start
    agrees."""

    _df, out, _sidecar = _run_start_sweep(tmp_path, true_rank=3)
    path = out.with_name(DATASETS["alad"].cpd_start_fms_filename())
    agreement = pd.read_parquet(path)
    assert len(agreement) == 4 * comb(3, 2)
    assert (agreement.loc[agreement["Rank"] == 3, "FMS"] > 0.99).all()
    assert sidecar_path(path).exists()


def test_runner_writes_per_split_imputation(tmp_path, monkeypatch):
    import cccrise_paper.runners.run_cpd_rank as runner

    monkeypatch.setitem(runner.IMPUTATION_OPTIONS, "n_folds", 3)
    tensor = _simulate_cpd_tensor((8, 6, 6, 12), rank=2, noise_std=0.3, random_state=3)
    _df, out, sidecar = _run_cpd_rank(
        tensor,
        tmp_path / "cpd.parquet",
        ranks=[1, 2, 3],
        cpd_n_iter_max=200,
        cpd_tol=1e-8,
        n_starts=1,
        imputation_repeats=2,
    )

    path = out.with_name(DATASETS["alad"].cpd_imputation_filename())
    imputation = pd.read_parquet(path)
    assert len(imputation) == 2 * 3 and imputation["ImputationR2X"].notna().all()
    assert imputation.groupby("Rank")["ImputationR2X"].mean().idxmax() == 2
    assert "imputation_repeats: 2" in sidecar.read_text()
    assert sidecar_path(path).exists()


def test_run_rise_rank_hands_bicv_the_shared_rise_settings(monkeypatch, tmp_path):
    from cccrise.ccc_rise import RISE_COMPRESSION_OPTIONS, RISE_FIT_OPTIONS

    import cccrise_paper.runners.run_rise_rank as runner
    from cccrise_paper.runners._cli import REPLICATE_COMPRESS

    adata = anndata.AnnData(np.zeros((1, 1)))
    captured = {}
    monkeypatch.setattr(
        runner, "bicv", lambda *a, **kw: captured.update(kw) or pd.DataFrame()
    )
    monkeypatch.setattr(runner, "dataset_metadata", lambda spec: {})
    monkeypatch.setattr(runner, "resulting_dims", lambda spec, adata: {})
    spec = DATASETS["alad"]
    monkeypatch.setattr(type(spec), "load", lambda self: adata)
    runner.run_rise_rank_selection(spec, ranks=[2], output_path=tmp_path / "r.parquet")

    assert captured["compress"] is REPLICATE_COMPRESS
    assert captured["compression_kwarg"] == RISE_COMPRESSION_OPTIONS
    assert captured["parafac2_kwarg"] == RISE_FIT_OPTIONS | {"backend": spec.backend}
    with pytest.raises(SystemExit):
        runner.build_parser().parse_args(["--dataset", "alad", "--compress", "none"])
