"""Choose the CPD rank and compare factor models with the factor match score (FMS)."""

import time
from collections.abc import Hashable
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tensorly as tl
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components
from tensorly.cp_tensor import cp_to_tensor
from tensorly.decomposition import parafac

from .utils import clean_memory

Factors = list[np.ndarray]

#: Precision every CPD fit runs in unless a caller asks otherwise. On the ALAD
#: and IBD tensors, float32 fits stop earlier than float64 ones (the error
#: change falls below float32 resolution) but reach the same optima at the
#: selected ranks (per-component FMS 1.000 to the float64 CPU fits).
CPD_DTYPE = "float32"
#: Precision of masked (imputation) fits: in float32 the EM fill-in on ALAD
#: went NaN at CPD rank 8 (float64: imputation R2X 0.311), though it matched
#: float64 to 1e-4 at ranks 3 and 5.
MASKED_CPD_DTYPE = "float64"
#: CPD fit devices callers may choose (`fit_cpd_on_device`).
CPD_DEVICES = ("gpu", "cpu")
#: CPD options every CCC-RISE fit uses, including the rank sweep (`start_sweep`).
CPD_FIT_OPTIONS: dict[str, Any] = {
    "init": "svd",
    "svd": "randomized_svd",
    "normalize_factors": True,
}


def calculate_r2x(weights: np.ndarray, factors: Factors, tensor: np.ndarray) -> float:
    """Compute the R²X of a CPD fit, the fraction of the tensor it explains.

    The residual norm is expanded as
    ``||X - Xhat||^2 = ||X||^2 - 2<X, Xhat> + ||Xhat||^2``. Thus the
    reconstruction, which is as large as `tensor`, is never built.

    Parameters
    ----------
    weights : np.ndarray
        Component weights from the CPD.
    factors : list[np.ndarray]
        List of factor matrices from the CPD.
    tensor : np.ndarray
        Original data tensor against which reconstruction is evaluated.

    Returns
    -------
    float
        Fraction of variance explained (R2X) by the CPD.
    """
    flat = np.asarray(tensor).reshape(-1)
    norm_tensor_sq = float(np.dot(flat, flat))
    if norm_tensor_sq == 0:
        return 0.0
    weights = np.asarray(weights, dtype=float)
    factors = [np.asarray(f, dtype=float) for f in factors]
    inner = np.tensordot(tensor, factors[-1], axes=([tensor.ndim - 1], [0]))
    for factor in reversed(factors[:-1]):
        inner = np.einsum("...ir,ir->...r", inner, factor)
    gram = np.prod([f.T @ f for f in factors], axis=0)
    norm_residual_sq = (
        norm_tensor_sq - 2 * float(weights @ inner) + float(weights @ gram @ weights)
    )
    return float(1.0 - norm_residual_sq / norm_tensor_sq)


def max_mode_cosines(factors: Factors) -> list[float]:
    """Return the largest |cosine| between two components in each factor.

    The value is NaN for a rank-1 fit.
    """
    cosines = []
    for f in factors:
        unit = f / np.linalg.norm(f, axis=0, keepdims=True)
        gram = np.abs(unit.T @ unit)
        np.fill_diagonal(gram, np.nan)
        cosines.append(float(np.nanmax(gram)) if f.shape[1] > 1 else np.nan)
    return cosines


def distinct_minima(
    start_fms: pd.DataFrame, r2x: pd.Series, same_minimum_fms: float = 0.95
) -> pd.DataFrame:
    """Group the starts at each rank by the solution they reach.

    Two starts reach the same solution when their FMS is at least
    `same_minimum_fms`. A solution is a connected group of such starts.

    Parameters
    ----------
    start_fms : pd.DataFrame
        One row per pair of starts, with columns ``Rank``, ``SeedA``,
        ``SeedB``, and ``FMS``. This is the second table `start_sweep`
        returns.
    r2x : pd.Series
        The R²X of each start, indexed by ``Rank`` and ``Seed``.
    same_minimum_fms : float, default=0.95
        Minimum FMS between two starts that reach the same solution.

    Returns
    -------
    pd.DataFrame
        One row per solution. ``Starts`` counts the starts that reach it, and
        ``Seeds`` lists their seeds. ``R2X`` is the R²X of its best start.
        ``Order`` ranks the solutions within a rank, with 1 for the solution
        most starts reach and ties broken by higher R²X. ``FMS`` compares its
        best start with the best start of solution 1. ``Tied`` marks ranks
        where the two most common solutions are reached by equally many
        starts.
    """
    frames = [
        _rank_minima(rank, pairs, r2x.loc[rank], same_minimum_fms)
        for rank, pairs in start_fms.groupby("Rank")
    ]
    return pd.concat(frames, ignore_index=True)


def _rank_minima(
    rank: Hashable, pairs: pd.DataFrame, r2x: pd.Series, same_minimum_fms: float
) -> pd.DataFrame:
    seeds = sorted(set(pairs["SeedA"]) | set(pairs["SeedB"]))
    index = {seed: i for i, seed in enumerate(seeds)}
    a, b = pairs["SeedA"].map(index), pairs["SeedB"].map(index)
    fms = np.eye(len(seeds))
    fms[a, b] = fms[b, a] = pairs["FMS"]
    _, labels = connected_components(fms >= same_minimum_fms, directed=False)
    fit = r2x.loc[seeds].to_numpy()
    groups = []
    for label in np.unique(labels):
        members = np.flatnonzero(labels == label)
        best = members[fit[members].argmax()]
        groups.append((len(members), fit[best], best, members))
    groups.sort(key=lambda g: (-g[0], -g[1]))
    reference = groups[0][2]
    return pd.DataFrame(
        {
            "Rank": rank,
            "Starts": n,
            "R2X": best_r2x,
            "FMS": fms[best, reference],
            "Order": order,
            "Tied": len(groups) > 1 and groups[0][0] == groups[1][0],
            "Seeds": tuple(seeds[m] for m in members),
        }
        for order, (n, best_r2x, best, members) in enumerate(groups, start=1)
    )


def cpd_component_collinearity(
    factors_by_rank: dict[int, tuple[np.ndarray, Factors]],
    threshold: float = 0.9,
) -> pd.DataFrame:
    """Find the most collinear pair of components in CPD fits at each rank.

    Two components that are nearly identical in most factors but flip sign in
    one nearly cancel each other, though each carries a large weight. Such a
    pair marks a degenerate fit. A collinear pair with no sign flip is a
    near-duplicate instead, so the sign is reported apart from the count.

    Parameters
    ----------
    factors_by_rank : dict[int, tuple[np.ndarray, list[np.ndarray]]]
        The weights and factors of one fit at each rank.
    threshold : float, default=0.9
        Minimum |cosine| at which two components count as collinear in a
        factor.

    Returns
    -------
    pd.DataFrame
        One row per rank. ``MaxModesCollinear`` counts the factors in which
        the worst pair is collinear. ``WorstPairCanceling`` is True when the
        signs of those factors cancel. ``WorstPairI`` and ``WorstPairJ``
        number the pair from 1, or are -1 below rank 2.
    """
    rows = []
    for rank in sorted(factors_by_rank):
        _weights, factors = factors_by_rank[rank]
        if rank < 2:
            rows.append(_no_collinearity_row(rank))
            continue

        best_count, canceling, best_pair = _worst_collinear_pair(
            factors, rank, threshold
        )
        rows.append(
            {
                "Rank": rank,
                "MaxModesCollinear": best_count,
                "WorstPairCanceling": canceling,
                "WorstPairI": best_pair[0],
                "WorstPairJ": best_pair[1],
            }
        )

    return pd.DataFrame(rows)


def _no_collinearity_row(rank: int) -> dict:
    return {
        "Rank": rank,
        "MaxModesCollinear": 0,
        "WorstPairCanceling": np.nan,
        "WorstPairI": -1,
        "WorstPairJ": -1,
    }


def _worst_collinear_pair(
    factors: Factors, rank: int, threshold: float
) -> tuple[int, float, tuple[int, int]]:
    """Find the component pair with the most modes exceeding the collinearity
    threshold, and whether its collinear modes cancel (net-negative sign)."""
    cos_by_mode = []
    for f in factors:
        norm = f / np.linalg.norm(f, axis=0, keepdims=True)
        cos_by_mode.append(norm.T @ norm)

    best_count = -1
    best_pair = (-1, -1)
    best_signs: list[float] = []
    for i in range(rank):
        for j in range(i + 1, rank):
            signs = [cos_by_mode[m][i, j] for m in range(len(factors))]
            count = int(sum(abs(s) > threshold for s in signs))
            if count > best_count:
                best_count = count
                best_pair = (i + 1, j + 1)
                best_signs = signs

    canceling = np.nan
    if best_count > 0:
        collinear_signs = [s for s in best_signs if abs(s) > threshold]
        canceling = bool(np.prod(np.sign(collinear_signs)) < 0)

    return best_count, canceling, best_pair


def cpd_backend(device: str | None = None) -> str:
    """Return the tensorly backend of a CPD fit on `device`.

    The backend is 'cupy' for 'gpu' and 'numpy' for 'cpu'. For None, it is
    'cupy' when CuPy can see a GPU.
    """
    if device not in (None, *CPD_DEVICES):
        raise ValueError(
            f"device must be one of {CPD_DEVICES} or None; got {device!r}."
        )
    if device == "cpu" or (device is None and not _gpu_available()):
        return "numpy"
    _real_conj_on_cupy()
    return "cupy"


def _gpu_available() -> bool:
    try:
        import cupy  # ty: ignore[unresolved-import]

        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:  # no CuPy, or CuPy installed without a visible GPU
        return False


def _real_conj_on_cupy() -> None:
    """Make tensorly's CuPy `conj` the identity on real arrays.

    tensorly's randomized SVD (the SVD start) takes
    ``conj(transpose(A))`` of each unfolding, and CuPy's `conj` copies even a
    real array. On the IBD tensor that second copy of a 60 x 25.8M unfolding
    runs a 24 GB GPU out of memory; the conjugate of a real array is the
    array itself, so nothing numerical changes.
    """
    import cupy  # ty: ignore[unresolved-import]

    with tl.backend_context("cupy"):
        tl.backend.core.Backend._available_backends["cupy"].register_method(
            "conj",
            lambda x, *args, **kwargs: (
                cupy.conj(x, *args, **kwargs) if cupy.iscomplexobj(x) else x
            ),
        )


def fit_cpd_on_device(
    tensor: np.ndarray,
    rank: int,
    device: str | None = None,
    dtype: str = CPD_DTYPE,
    mask: np.ndarray | None = None,
    **parafac_kwargs,
) -> tuple[np.ndarray, Factors]:
    """Fit CPD with tensorly's `parafac` on a chosen device and precision.

    If `device` is None, the fit runs on the GPU when there is one (see
    `cpd_backend`). `tensor` is cast to `dtype` before it moves to the device,
    so the device never holds a float64 copy of a float32 fit. The weights
    and factors are returned as float64 NumPy arrays.
    """
    with tl.backend_context(cpd_backend(device)):
        cpd = parafac(
            tl.tensor(np.asarray(tensor, dtype=dtype)),
            rank,
            mask=None if mask is None else tl.tensor(np.asarray(mask, dtype=dtype)),
            **parafac_kwargs,
        )
        return (
            tl.to_numpy(cpd.weights).astype(float),
            [tl.to_numpy(f).astype(float) for f in cpd.factors],
        )


def masked_cpd_reconstruction(
    tensor: np.ndarray,
    observed: np.ndarray,
    rank: int,
    device: str | None = None,
    dtype: str = MASKED_CPD_DTYPE,
    **parafac_kwargs,
) -> np.ndarray:
    """Reconstruct a tensor from a CPD fit to its `observed` entries only.

    The masked fit in tensorly fills the unobserved entries from the current
    model at each iteration. They are set to zero first, because the SVD
    start and the first iteration read them. See `fit_cpd_on_device` for
    `device` and `dtype`.
    """
    return cp_to_tensor(
        fit_cpd_on_device(
            np.where(observed, tensor, 0.0),
            rank,
            device,
            dtype,
            observed,
            **parafac_kwargs,
        )
    )


def cpd_imputation_r2x(
    tensor: np.ndarray,
    rank: int,
    n_folds: int = 10,
    random_state: int | None = None,
    device: str | None = None,
    dtype: str = MASKED_CPD_DTYPE,
    **parafac_kwargs,
) -> float:
    """Compute the imputation R²X of a CPD model by k-fold entry masking.

    The entries are split into `n_folds` random folds. A CPD fit to the other
    folds predicts each fold (see `masked_cpd_reconstruction`). R²X then
    compares all the predictions with the whole tensor at once. So every
    entry is scored exactly once, and the result does not depend on which few
    dominant entries a single random hold-out happens to draw.
    """
    rng = np.random.default_rng(random_state)
    fold = (rng.permutation(tensor.size) % n_folds).reshape(tensor.shape)
    imputed = np.empty_like(tensor, dtype=float)
    for k in range(n_folds):
        held_out = fold == k
        imputed[held_out] = masked_cpd_reconstruction(
            tensor,
            ~held_out,
            rank,
            device,
            dtype,
            random_state=random_state,
            **parafac_kwargs,
        )[held_out]
    return float(1.0 - np.sum((tensor - imputed) ** 2) / np.sum(tensor**2))


def cpd_imputation_sweep(
    tensor: np.ndarray,
    ranks: list[int],
    n_repeats: int = 3,
    n_folds: int = 10,
    random_state: int = 0,
    device: str | None = None,
    dtype: str = MASKED_CPD_DTYPE,
    **parafac_kwargs,
) -> pd.DataFrame:
    """Test how well CPD predicts held-out tensor entries at every rank.

    The tensor entries are split into `n_folds` random folds. Each CPD model is
    fit on `n_folds` – 1 folds and used to predict the held-out fold. The
    imputation R²X is the fraction of variance explained between the combined
    imputed folds and the original tensor.

    Parameters
    ----------
    tensor : np.ndarray
        The communication tensor, from `ccc_rise.calculate_interaction_tensor`.
    ranks : list[int]
        CPD ranks to test.
    n_repeats : int, default=3
        Number of random fold splits. Repeat ``r`` uses the same split at every
        rank, seeded with ``random_state + r``.
    n_folds : int, default=10
        Number of folds per split. Each fold takes one CPD fit.
    random_state : int, default=0
        Seed of the first split.
    device : str, optional
        "gpu" or "cpu". Defaults to the GPU when there is one.
    dtype : str, default="float64"
        Precision of the fits.
    **parafac_kwargs
        Options for tensorly's `parafac`. Set a ridge penalty, such as
        ``l2_reg=0.1``. Without it, components can drift on the held-out
        entries and make the R²X strongly negative.

    Returns
    -------
    pd.DataFrame
        One row per rank and repeat, with columns ``Rank``, ``Repeat``,
        ``Seed``, and ``ImputationR2X``.
    """
    return pd.DataFrame(
        {
            "Rank": rank,
            "Repeat": r,
            "Seed": random_state + r,
            "ImputationR2X": cpd_imputation_r2x(
                tensor,
                rank,
                n_folds,
                random_state + r,
                device,
                dtype,
                **parafac_kwargs,
            ),
        }
        for r in range(n_repeats)
        for rank in ranks
    )


#: Factor modes, in the sweep table's per-mode column names.
MODES = "ABCD"


def start_sweep(
    tensor: np.ndarray, ranks: list[int], seeds: list[int], **fit_kwargs
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit CPD at every rank from several seeded starts.

    Each start is a CPD fit with `CPD_FIT_OPTIONS` and one seed from `seeds`.
    Pass `n_iter_max`, `tol`, `device`, and `dtype` through `fit_kwargs` (see
    `fit_cpd_on_device`).

    Returns
    -------
    pd.DataFrame
        One row per fit, with columns ``Rank``, ``Start``, ``Seed``,
        ``FitR2X``, ``MaxCosA`` to ``MaxCosD``, and ``Seconds``. ``MaxCosA``
        to ``MaxCosD`` hold the largest absolute cosine between two components in
        the condition, sender, receiver, and LR pair factors. Start 0 uses the
        first seed.
    pd.DataFrame
        One row per pair of starts at a rank, with columns ``Rank``,
        ``SeedA``, ``SeedB``, and ``FMS``. Pass it to `distinct_minima`.
    """
    fits, agreement = [], []
    for rank in ranks:
        factors_by_seed: dict[int, Factors] = {}
        for start, seed in enumerate(seeds):
            began = time.perf_counter()
            weights, factors = fit_cpd_on_device(
                tensor, rank, random_state=seed, **fit_kwargs, **CPD_FIT_OPTIONS
            )
            factors_by_seed[seed] = factors
            # Each fit moves its own copy of the tensor to the device; without
            # releasing the pool, IBD's 6 GB copies fragment it past 24 GB.
            clean_memory()
            fits.append(
                {
                    "Rank": rank,
                    "Start": start,
                    "Seed": seed,
                    "FitR2X": calculate_r2x(weights, factors, tensor),
                    **dict(
                        zip(
                            [f"MaxCos{m}" for m in MODES],
                            max_mode_cosines(factors),
                            strict=True,
                        )
                    ),
                    "Seconds": time.perf_counter() - began,
                }
            )
        agreement += start_agreement(rank, factors_by_seed)
        r2x = [f["FitR2X"] for f in fits[-len(seeds) :]]
        print(
            f"   rank {rank}: R2X {min(r2x):.4f}-{max(r2x):.4f} over {len(seeds)} starts"
        )
    return pd.DataFrame(fits), pd.DataFrame(agreement)


def start_agreement(rank: int, factors_by_seed: dict[int, Factors]) -> list[dict]:
    """Compute the FMS between every pair of starts at one rank."""
    return [
        {
            "Rank": rank,
            "SeedA": a,
            "SeedB": b,
            "FMS": per_component_fms(factors_by_seed[a], factors_by_seed[b])[
                "FMS"
            ].mean(),
        }
        for a, b in combinations(sorted(factors_by_seed), 2)
    ]


#: Suffix of the start FMS file `save_rank_sweep` writes beside a CPD sweep
START_FMS_SUFFIX = "_start_fms.parquet"


def save_rank_sweep(
    path: str | Path,
    sweep: pd.DataFrame,
    rise_rank: int | None = None,
    start_fms: pd.DataFrame | None = None,
    attrs: dict[str, Any] | None = None,
) -> None:
    """Save a rank-selection sweep to the parquet file read by the Explorer.

    Parameters
    ----------
    path : str or Path
        Destination parquet file.
    sweep : pd.DataFrame
        A RISE sweep from `scrise.rank_selection.bicv`, or a CPD sweep, i.e.,
        the first table `start_sweep` returns.
    rise_rank : int, optional
        For a CPD sweep, the RISE rank of the communication tensor.
    start_fms : pd.DataFrame, optional
        For a CPD sweep, the FMS between its starts, i.e., the second table
        `start_sweep` returns. It is saved beside `path` as
        ``<name>_start_fms.parquet``, and its file name is stored as the
        ``start_fms`` attribute.
    attrs : dict, optional
        Extra JSON-serializable attributes to store. Read them back with
        ``pd.read_parquet(path).attrs``.
    """
    path = Path(path)
    out = sweep.copy()
    if rise_rank is not None:
        out.attrs["rise_rank"] = rise_rank
    if start_fms is not None:
        out.attrs["start_fms"] = f"{path.stem}{START_FMS_SUFFIX}"
        start_fms.to_parquet(path.with_name(out.attrs["start_fms"]), index=False)
    out.attrs.update(attrs or {})
    out.to_parquet(path, index=False)


def per_component_fms(
    factors_a: Factors,
    factors_b: Factors,
    skip_modes: tuple[int, ...] = (),
) -> pd.DataFrame:
    """Compute the factor match score (FMS) of each component between two fits.

    The FMS of a matched pair of components is the product, over the compared
    factors, of the cosine between them. Components are matched by optimal
    (Hungarian) assignment on that score, not by index, because the order
    from `ccc_rise.standardize_cc_pf2` can change between fits. The mean of
    the ``FMS`` column is the overall FMS of the two fits.

    Weights are ignored (equivalently, ``consider_weights=False``), which is
    forced whenever a mode is skipped: dropping a mode leaves the scaling split
    between the remaining modes indeterminate.

    Parameters
    ----------
    factors_a, factors_b : list[np.ndarray]
        Factor lists from two fits of equal rank, sharing dimensions in every
        mode that is not skipped. `factors_a` supplies the reference numbering.
    skip_modes : tuple[int, ...], default=()
        Indices of the factors to leave out of the comparison. Leave out the
        eigen-state factors, because each fit has its own eigen-states: ``(1,)``
        for RISE and ``(1, 2)`` for CPD.

    Returns
    -------
    pd.DataFrame
        One row per component of `factors_a`, with columns:

        - ``Component`` and ``MatchedComponent``: the matched components of
          `factors_a` and `factors_b`, numbered from 1.
        - ``FMS``: the absolute FMS of the pair.
        - ``RunnerUpComponent`` and ``RunnerUpFMS``: the next-best match in
          `factors_b` and its FMS, or -1 and NaN at rank 1. A runner-up close
          to ``FMS`` means the second fit could not tell the two apart.
        - ``SignedCosMode0`` to ``SignedCosMode3``: the signed cosine in each
          factor, NaN in skipped factors. They show sign reversals, which the
          absolute ``FMS`` hides.
    """
    n_modes = len(factors_a)
    signed = {}
    congruence = np.ones((factors_a[0].shape[1], factors_b[0].shape[1]))
    for mode, (fa, fb) in enumerate(zip(factors_a, factors_b, strict=True)):
        if mode in skip_modes:
            continue
        na = fa / np.linalg.norm(fa, axis=0, keepdims=True)
        nb = fb / np.linalg.norm(fb, axis=0, keepdims=True)
        signed[mode] = na.T @ nb
        congruence = congruence * signed[mode]

    congruence = np.abs(congruence)
    row_ind, col_ind = linear_sum_assignment(-congruence)

    # Best alternative for each reference component, excluding its assignment.
    masked = congruence.copy()
    masked[row_ind, col_ind] = -np.inf
    if masked.shape[1] > 1:
        runner_up_col = masked[row_ind].argmax(axis=1)
        runner_up_fms = masked[row_ind, runner_up_col]
        runner_up_component = runner_up_col + 1
    else:
        runner_up_fms = np.full(row_ind.size, np.nan)
        runner_up_component = np.full(row_ind.size, -1)

    out = pd.DataFrame(
        {
            "Component": row_ind + 1,
            "MatchedComponent": col_ind + 1,
            "FMS": congruence[row_ind, col_ind],
            "RunnerUpComponent": runner_up_component,
            "RunnerUpFMS": runner_up_fms,
        }
    )
    for mode in range(max(n_modes, 4)):
        out[f"SignedCosMode{mode}"] = (
            signed[mode][row_ind, col_ind] if mode in signed else np.nan
        )
    return out
