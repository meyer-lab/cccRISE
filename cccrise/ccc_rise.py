"""Fit a CCC-RISE model."""

from typing import Any

import anndata
import numpy as np
import pandas as pd
from pacmap import PaCMAP
from parafac2.parafac2 import parafac2_nd, store_pf2
from tensorly.cp_tensor import cp_flip_sign, cp_normalize

from .ccc import (
    build_interaction_tensor,
    resolve_subunit_indices,
)
from .import_data import (
    add_cond_idxs,
    import_ligand_receptor_pairs,
    iter_condition_matrices,
)
from .rank_selection import (
    CPD_DTYPE,
    CPD_FIT_OPTIONS,
    Factors,
    calculate_r2x,
    cpd_component_collinearity,
    fit_cpd_on_device,
)

#: PARAFAC2 options every CCC-RISE fit uses, including those in BiCV.
RISE_FIT_OPTIONS: dict[str, Any] = {"normalize_slices": True, "fix_B_identity": True}
#: RISE compression options for runs with `compress=True` (CPD is never
#: compressed). parafac2's default, passed explicitly so `fit_rise` and `bicv`
#: (`compression_kwarg`, which must be non-empty for `bicv` to compress once
#: per fold) provably match.
RISE_COMPRESSION_OPTIONS: dict[str, Any] = {"n_power_iter": 20}


def calc_communication_score(
    projected_matrices: list[np.ndarray],
    gene_names: list[str] | None = None,
    lr_pairs: pd.DataFrame | None = None,
    complex_sep: str | None = None,
    complex_agg_method: str = "min",
    gene_means: np.ndarray | None = None,
    communication_score: str = "expression_product",
    hill_k: float = 0.5,
    verbose: bool = False,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Score ligand–receptor (LR) communication between eigen-states.

    Parameters
    ----------
    projected_matrices : list[np.ndarray]
        One eigen-state by gene expression matrix per condition.
    gene_names : list[str], optional
        Gene names of the matrix columns. Defaults to placeholder names.
    lr_pairs : pd.DataFrame, optional
        LR pairs with ``ligand`` and ``receptor`` columns. Defaults to
        `import_ligand_receptor_pairs`.
    complex_sep : str, optional
        Separator between the subunits of a complex. If None, complexes are
        not scored from their subunits.
    complex_agg_method : str, default='min'
        How subunit expression combines into complex expression ('min',
        'mean', or 'gmean').
    gene_means : np.ndarray, optional
        Gene means subtracted from the data before the RISE fit. If given,
        they are added back to each matrix and negative values are clipped to
        0, so scores use non-negative expression. If None, the matrices are scored as-is.
    communication_score : str, default='expression_product'
        How ligand and receptor expression combine into a score
        ('expression_product', 'expression_mean', 'expression_gmean', or
        'expression_hill'). See `cccrise.ccc.combine_communication_score`.
    hill_k : float, default=0.5
        Half-saturation constant of the 'expression_hill' score.
    verbose : bool, default=False
        Print progress.

    Returns
    -------
    np.ndarray
        The condition by sender eigen-state by receiver eigen-state by LR pair
        communication tensor.
    pd.DataFrame
        The rows of `lr_pairs` kept along the tensor's last mode.

    Raises
    ------
    ValueError
        If no LR pair matches the gene names.
    """
    if lr_pairs is None:
        lr_pairs = import_ligand_receptor_pairs()

    if gene_names is None:
        gene_names = [f"gene_{i}" for i in range(projected_matrices[0].shape[1])]

    matrices = [np.asarray(m, dtype=float) for m in projected_matrices]
    if gene_means is not None:
        means_row = np.asarray(gene_means, dtype=float).reshape(1, -1)
        matrices = [np.clip(m + means_row, 0.0, None) for m in matrices]

    gene_index = {g: i for i, g in enumerate(gene_names)}
    lig_idx, lig_mask, lig_valid = resolve_subunit_indices(
        lr_pairs["ligand"], gene_index, complex_sep
    )
    rec_idx, rec_mask, rec_valid = resolve_subunit_indices(
        lr_pairs["receptor"], gene_index, complex_sep
    )
    keep = lig_valid & rec_valid
    if not np.any(keep):
        raise ValueError(
            "No ligand–receptor pair matched the expression data, so the "
            "interaction tensor would have a zero-length LR mode. "
            f"First few gene names seen: {gene_names[:5]}"
        )

    if verbose:
        print(f"Building communication tensor for {int(keep.sum())} LR pairs")

    interaction_tensor = build_interaction_tensor(
        matrices,
        lig_idx[keep],
        lig_mask[keep],
        lig_valid[keep],
        rec_idx[keep],
        rec_mask[keep],
        rec_valid[keep],
        complex_agg_method=complex_agg_method,
        communication_score=communication_score,
        hill_k=hill_k,
    )
    filtered_lr_pairs = lr_pairs.loc[keep].reset_index(drop=True)
    return interaction_tensor, filtered_lr_pairs


def validate_cpd_rank(cpd_rank: int, tensor_shape: tuple[int, ...]) -> None:
    """Reject a CPD rank larger than the smallest mode of the tensor.

    Above that rank, the SVD initialization in tensorly runs a full SVD of a
    mode unfolding. For a realistic communication tensor that needs hundreds
    of GiB. It also starts the extra components from random noise rather than
    from the data. Because the communication tensor is condition by eigen-state
    by eigen-state by LR pair, the limit is in practice the smaller of the
    number of conditions and the RISE rank.

    Raises
    ------
    ValueError
        If `cpd_rank` exceeds the smallest mode of `tensor_shape`.
    """
    smallest_mode = min(tensor_shape)
    if cpd_rank > smallest_mode:
        raise ValueError(
            f"cpd_rank={cpd_rank} exceeds the smallest mode of the communication "
            f"tensor (shape {tuple(tensor_shape)}, smallest mode {smallest_mode}). "
            f"Use cpd_rank <= {smallest_mode}, or raise the binding mode -- for "
            "the communication tensor that means more conditions or a larger "
            "rise_rank."
        )


def run_ccc_rise_workflow(
    adata: anndata.AnnData,
    rise_rank: int,
    lr_pairs: pd.DataFrame,
    cpd_rank: int | None = None,
    condition_column: str = "sample",
    random_state: int | None = None,
    complex_sep: str | None = "&",
    communication_score: str = "expression_product",
    hill_k: float = 0.5,
    backend: str | None = None,
    compress: bool = False,
    cpd_device: str | None = None,
    cpd_dtype: str = CPD_DTYPE,
    do_embedding: bool = False,
    keep_tensor: bool = False,
    *,
    rise_n_iter_max: int = 300,
    cpd_n_iter_max: int = 4000,
    rise_tol: float = 1e-8,
    cpd_tol: float = 1e-12,
) -> dict[str, Any]:
    """Run CCC-RISE on prepared single-cell data.

    RISE projects the cells onto eigen-states (`fit_rise`). The function then
    scores LR communication between eigen-states to build the communication
    tensor. Finally, CPD decomposes the tensor into components (`fit_ccc_cpd`).

    The results are written into `adata`, so pass a copy to keep the input
    unchanged. ``uns`` gets the RISE factors, the CPD factors ``A`` to ``D``,
    the component ``weights``, the ``lr_pairs`` labels, and the CPD R²X as
    ``r2x``. ``obsm`` gets the RISE projections, the per-cell sender and
    receiver weights (``sc_B`` and ``rc_C``), and the PaCMAP embedding when
    `do_embedding` is True.

    Parameters
    ----------
    adata : anndata.AnnData
        Prepared single-cell data, e.g., from `prepare_dataset`.
    rise_rank : int
        Number of eigen-states.
    lr_pairs : pd.DataFrame
        LR pairs to score, with ``ligand`` and ``receptor`` columns.
    cpd_rank : int, optional
        Number of CPD components. Defaults to `rise_rank`.
    condition_column : str, default="sample"
        Column of ``adata.obs`` that holds each cell's condition.
    random_state : int, optional
        Seed for the RISE fit, the CPD fit, and PaCMAP.
    complex_sep : str, optional, default="&"
        Separator between the subunits of a complex.
    communication_score : str, default='expression_product'
        How ligand and receptor expression combine into a score. See
        `calculate_interaction_tensor`.
    hill_k : float, default=0.5
        Half-saturation constant of the 'expression_hill' score.
    backend : str, optional
        RISE backend ('cpu', 'cupy', or 'mlx'). If None, it is chosen
        automatically.
    compress : bool, default=False
        Fit RISE in a compressed gene and cell subspace (see `fit_rise`). CPD
        is never compressed.
    cpd_device : str, optional
        Device of the CPD fit ('gpu' or 'cpu'). If None, the GPU is used when
        there is one.
    cpd_dtype : str, default='float32'
        Precision of the CPD fit ('float32' or 'float64').
    do_embedding : bool, default=False
        Fit a PaCMAP embedding of the RISE projections.
    keep_tensor : bool, default=False
        Return the communication tensor.
    rise_n_iter_max : int, default=300
        Maximum iterations of the RISE fit.
    cpd_n_iter_max : int, default=4000
        Maximum iterations of the CPD fit.
    rise_tol : float, default=1e-8
        Convergence tolerance of the RISE fit.
    cpd_tol : float, default=1e-12
        Convergence tolerance of the CPD fit.

    Returns
    -------
    dict[str, Any]
        The fit, with keys ``adata``, ``tensor`` (None unless `keep_tensor`),
        ``filtered_lr_pairs``, ``cpd_weights``, ``cpd_factors``, ``r2x_rise``,
        ``r2x_cpd``, and ``diagnostics``. ``cpd_factors`` lists the condition,
        sender, receiver, and LR pair factors, standardized as in
        `standardize_cc_pf2`. ``diagnostics`` reports CPD component
        collinearity (see `fit_cpd`).
    """
    adata = add_cond_idxs(adata, condition_column)
    adata, r2x_rise = fit_rise(
        adata,
        rank=rise_rank,
        n_iter_max=rise_n_iter_max,
        tolerance=rise_tol,
        random_state=random_state,
        backend=backend,
        compress=compress,
    )
    fit = fit_ccc_cpd(
        adata,
        lr_pairs,
        cpd_rank if cpd_rank is not None else rise_rank,
        complex_sep=complex_sep,
        communication_score=communication_score,
        hill_k=hill_k,
        random_state=random_state,
        cpd_device=cpd_device,
        cpd_dtype=cpd_dtype,
        cpd_n_iter_max=cpd_n_iter_max,
        cpd_tol=cpd_tol,
    )
    cpd_weights, cpd_factors = fit["cpd_weights"], fit["cpd_factors"]
    adata = save_ccc_rise_results(
        adata, cpd_factors, cpd_weights, fit["filtered_lr_pairs"]
    )
    adata.uns["r2x"] = fit["r2x_cpd"]
    adata = add_cell_embeddings(
        adata, cpd_factors[1], cpd_factors[2], do_embedding, random_state
    )
    return fit | {
        "adata": adata,
        "tensor": fit["tensor"] if keep_tensor else None,
        "r2x_rise": r2x_rise,
    }


def fit_ccc_cpd(
    adata: anndata.AnnData,
    lr_pairs: pd.DataFrame,
    cpd_rank: int,
    complex_sep: str | None = "&",
    communication_score: str = "expression_product",
    hill_k: float = 0.5,
    random_state: int | None = None,
    cpd_device: str | None = None,
    cpd_dtype: str = CPD_DTYPE,
    *,
    cpd_n_iter_max: int,
    cpd_tol: float,
) -> dict[str, Any]:
    """Build the communication tensor from a RISE fit and decompose it by CPD.

    This is the second half of `run_ccc_rise_workflow`. It only reads
    `adata`, so one RISE fit can back several CPD fits, e.g., one per
    communication score. The parameters match `run_ccc_rise_workflow`.

    Returns
    -------
    dict[str, Any]
        The fit, with keys ``tensor``, ``filtered_lr_pairs``, ``cpd_weights``,
        ``cpd_factors``, ``r2x_cpd``, and ``diagnostics`` (see `fit_cpd`).
    """
    tensor, filtered_lr_pairs = calculate_interaction_tensor(
        adata,
        lr_pairs,
        complex_sep=complex_sep,
        communication_score=communication_score,
        hill_k=hill_k,
    )
    cpd_weights, cpd_factors, r2x_cpd, diagnostics = fit_cpd(
        tensor,
        cpd_rank,
        n_iter_max=cpd_n_iter_max,
        tol=cpd_tol,
        random_state=random_state,
        device=cpd_device,
        dtype=cpd_dtype,
    )
    return {
        "tensor": tensor,
        "filtered_lr_pairs": filtered_lr_pairs,
        "cpd_weights": cpd_weights,
        "cpd_factors": cpd_factors,
        "r2x_cpd": r2x_cpd,
        "diagnostics": diagnostics,
    }


def fit_rise(
    X: anndata.AnnData,
    rank: int,
    n_iter_max: int,
    tolerance: float,
    random_state: int | None = None,
    backend: str | None = None,
    compress: bool = False,
):
    """Fit RISE to prepared single-cell data and store the fit on it.

    RISE is fit with `RISE_FIT_OPTIONS`. The fit is written into `X`. ``uns``
    gets ``Pf2_A``, ``Pf2_B``, ``Pf2_weights``, and the R²X as ``r2x_pf2``.
    ``varm`` gets ``Pf2_C``, and ``obsm`` gets the RISE projections as
    ``projections``.

    Parameters
    ----------
    X : anndata.AnnData
        Prepared single-cell data with ``obs["condition_unique_idxs"]`` (see
        `add_cond_idxs`).
    rank : int
        Number of eigen-states.
    n_iter_max : int
        Maximum iterations.
    tolerance : float
        Convergence tolerance.
    random_state : int, optional
        Seed of the fit.
    backend : str, optional
        RISE backend ('cpu', 'cupy', or 'mlx'). If None, it is chosen
        automatically.
    compress : bool, default=False
        Fit in a compressed gene and cell subspace sized from `rank`, with
        `RISE_COMPRESSION_OPTIONS`. Pass the same options to BiCV so that
        it compresses the same way.

    Returns
    -------
    anndata.AnnData
        `X`, with the fit stored on it.
    float
        R²X of the fit.
    """
    pf2_out, r2x = parafac2_nd(
        X,
        rank=rank,
        random_state=random_state,
        tol=tolerance,
        n_iter_max=n_iter_max,
        backend=backend,
        compress=compress,
        **RISE_COMPRESSION_OPTIONS,
        **RISE_FIT_OPTIONS,
    )
    X = store_pf2(X, pf2_out)
    X.uns["r2x_pf2"] = r2x
    return X, r2x


def condition_projections(adata: anndata.AnnData) -> list[np.ndarray]:
    """Split the RISE projections in ``obsm["projections"]`` by condition."""
    cond_idx = adata.obs["condition_unique_idxs"].to_numpy().astype(int)
    return [adata.obsm["projections"][cond_idx == i] for i in range(cond_idx.max() + 1)]


def calculate_interaction_tensor(
    adata: anndata.AnnData,
    lr_pairs: pd.DataFrame,
    complex_sep: str | None = "&",
    communication_score: str = "expression_product",
    hill_k: float = 0.5,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Build the communication tensor from data fit by `fit_rise`.

    The RISE projections of each condition map its centered expression
    matrix to eigen-state expression (``P_k^T X_k``). The function adds the
    gene means back and scores ligand–receptor (LR) communication between
    every pair of sender and receiver eigen-states. Only one condition is
    dense in memory at a time.

    Parameters
    ----------
    adata : anndata.AnnData
        Data fit by `fit_rise`, with ``obsm["projections"]`` and
        ``obs["condition_unique_idxs"]``.
    lr_pairs : pd.DataFrame
        LR pairs to score, with ``ligand`` and ``receptor`` columns.
    complex_sep : str, optional, default="&"
        Separator between the subunits of a complex.
    communication_score : str, default='expression_product'
        How ligand and receptor expression combine into a score
        ('expression_product', 'expression_mean', 'expression_gmean', or
        'expression_hill'). See `cccrise.ccc.combine_communication_score`.
    hill_k : float, default=0.5
        Half-saturation constant of the 'expression_hill' score.

    Returns
    -------
    np.ndarray
        The condition by sender eigen-state by receiver eigen-state by LR pair
        communication tensor.
    pd.DataFrame
        The rows of `lr_pairs` kept along the tensor's last mode.
    """
    assert "projections" in adata.obsm, "Fit RISE first (`fit_rise`)."
    projected_matrices = [
        P.T @ X
        for P, X in zip(
            condition_projections(adata), iter_condition_matrices(adata), strict=True
        )
    ]
    # Per-gene mean subtracted before fitting RISE (see `prepare_dataset`); added
    # back during scoring to keep communication scores non-negative (issue #139).
    gene_means = (
        adata.var["means"].to_numpy()
        if "means" in adata.var
        else np.zeros(adata.n_vars)
    )
    return calc_communication_score(
        projected_matrices,
        gene_names=list(adata.var_names),
        lr_pairs=lr_pairs,
        complex_sep=complex_sep,
        gene_means=gene_means,
        communication_score=communication_score,
        hill_k=hill_k,
    )


def fit_cpd(
    tensor: np.ndarray,
    rank: int,
    n_iter_max: int,
    tol: float,
    random_state: int | None = None,
    device: str | None = None,
    dtype: str = CPD_DTYPE,
) -> tuple[np.ndarray, Factors, float, dict[str, Any]]:
    """Decompose a communication tensor by CPD at one rank.

    CPD is fit with `CPD_FIT_OPTIONS`, and the factors are then standardized
    by `standardize_cc_pf2`.

    Parameters
    ----------
    tensor : np.ndarray
        The communication tensor.
    rank : int
        Number of components. It cannot exceed the smallest mode of `tensor`
        (see `validate_cpd_rank`).
    n_iter_max : int
        Maximum iterations.
    tol : float
        Convergence tolerance.
    random_state : int, optional
        Seed of the fit.
    device : str, optional
        Device of the fit ('gpu' or 'cpu'). If None, the GPU is used when
        there is one.
    dtype : str, default='float32'
        Precision of the fit ('float32' or 'float64').

    Returns
    -------
    np.ndarray
        Component weights.
    list[np.ndarray]
        The condition, sender, receiver, and LR pair factors.
    float
        R²X of the fit.
    dict[str, Any]
        Collinearity of the most collinear component pair, as
        ``MaxModesCollinear`` and ``WorstPairCanceling`` (see
        `rank_selection.cpd_component_collinearity`).
    """
    validate_cpd_rank(rank, tensor.shape)
    weights, factors = fit_cpd_on_device(
        tensor,
        rank,
        device,
        dtype,
        n_iter_max=n_iter_max,
        tol=tol,
        random_state=random_state,
        **CPD_FIT_OPTIONS,
    )
    diagnostics = _cpd_diagnostics(weights, factors, rank)
    r2x = calculate_r2x(weights, factors, tensor)
    weights, factors = standardize_cc_pf2(weights, factors)
    return weights, factors, r2x, diagnostics


def _cpd_diagnostics(
    weights: np.ndarray, factors: Factors, rank: int
) -> dict[str, Any]:
    """CPD fit collinearity at the fixed rank.

    Lets a wide replicate spread traceable to a degenerate fit be told apart
    from genuine component instability.
    """
    collinearity = cpd_component_collinearity({rank: (weights, factors)}).iloc[0]
    return {
        "MaxModesCollinear": int(collinearity["MaxModesCollinear"]),
        "WorstPairCanceling": collinearity["WorstPairCanceling"],
    }


def add_cell_embeddings(
    adata: anndata.AnnData,
    B: np.ndarray,
    C: np.ndarray,
    do_embedding: bool = False,
    random_state: int | None = None,
) -> anndata.AnnData:
    """Compute the per-cell sender and receiver weights of each component.

    The RISE projections times the sender factor `B` give the sender weights
    in ``obsm["sc_B"]``. The projections times the receiver factor `C` give
    the receiver weights in ``obsm["rc_C"]``. If `do_embedding` is True, a
    PaCMAP embedding of the projections is stored in ``obsm["PaCMAP"]``.
    """
    projections = np.asarray(adata.obsm["projections"])
    adata.obsm["sc_B"] = projections @ B
    adata.obsm["rc_C"] = projections @ C
    if do_embedding:
        pcm = PaCMAP(random_state=random_state)
        adata.obsm["PaCMAP"] = pcm.fit_transform(adata.obsm["projections"])
    return adata


def standardize_cc_pf2(
    weights: np.ndarray, factors: list[np.ndarray]
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Put CPD components in a standard order, scale, and sign.

    Components are sorted by the variance-to-mean ratio of their condition
    loadings, from lowest to highest. Each factor column is scaled to unit
    norm, and the weights absorb the scale. Finally, signs are flipped so that
    every factor except the sender factor has a positive mean loading and
    every weight is positive. The sender factor absorbs the sign changes.

    Parameters
    ----------
    weights : np.ndarray
        Component weights. If None, they start as ones.
    factors : list[np.ndarray]
        CPD factors, as NumPy arrays.

    Returns
    -------
    tuple[np.ndarray, list[np.ndarray]]
        The standardized weights and factors.
    """
    # Order components by condition variance-to-mean ratio (index of dispersion)
    means = np.mean(factors[0], axis=0)
    dispersion = np.divide(
        np.var(factors[0], axis=0),
        means,
        out=np.full(means.shape, np.inf, dtype=float),
        where=means != 0,
    )
    order = np.argsort(dispersion)
    factors = [f[:, order] for f in factors]
    if weights is not None:
        weights = weights[order]

    weights, factors = cp_flip_sign(cp_normalize((weights, factors)), mode=1)

    return weights, factors


def save_ccc_rise_results(
    X: anndata.AnnData,
    cpd_factors: list[np.ndarray],
    weights: np.ndarray,
    lr_pairs: pd.DataFrame,
):
    """Store CPD factors, weights, and LR pair labels in ``X.uns``.

    The condition, sender, receiver, and LR pair factors go to ``A``, ``B``,
    ``C``, and ``D``. The weights go to ``weights``, and the
    ``interaction_symbol`` column of `lr_pairs` goes to ``lr_pairs``.
    """
    X.uns["A"] = cpd_factors[0]  # Condition factor
    X.uns["B"] = cpd_factors[1]  # Sender cell types factor
    X.uns["C"] = cpd_factors[2]  # Receiver cell types factor
    X.uns["D"] = cpd_factors[3]  # LR pairs factor
    X.uns["lr_pairs"] = lr_pairs["interaction_symbol"].values  # LR pairs
    X.uns["weights"] = weights  # Component weights

    return X
