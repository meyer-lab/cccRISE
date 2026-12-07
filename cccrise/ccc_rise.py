"""Fit a CCC-RISE model."""

from typing import Any

import anndata
import numpy as np
import pandas as pd
from pacmap import PaCMAP
from parafac2.parafac2 import parafac2_nd, store_pf2
from tensorly.cp_tensor import cp_flip_sign, cp_normalize
from tensorly.decomposition import parafac

from .ccc import (
    build_context_ccc_tensor,
    get_genes_from_complexes,
)
from .import_data import (
    add_cond_idxs,
    import_ligand_receptor_pairs,
    iter_condition_matrices,
)
from .rank_selection import (
    CP_DTYPE,
    CP_FIT_OPTIONS,
    Factors,
    calculate_r2x,
    cpd_component_collinearity,
    fit_cp_on_device,
)

#: PARAFAC2 options every CCC-RISE fit uses, including `bicv` in `run_rise_rank`.
RISE_FIT_OPTIONS: dict[str, Any] = {"normalize_slices": True, "fix_B_identity": True}
#: RISE compression options for runs with `compress=True` (CP is never
#: compressed). parafac2's default, passed explicitly so `fit_rise` and `bicv`
#: (`compression_kwarg`, which must be non-empty for `bicv` to compress once
#: per fold) provably match.
RISE_COMPRESSION_OPTIONS: dict[str, Any] = {"n_power_iter": 20}


def _matrices_to_rnaseq_dataframes(
    projected_matrices: list[np.ndarray],
    gene_names: list[str],
    gene_means: np.ndarray | None,
) -> list[pd.DataFrame]:
    """Optionally re-add gene means, then convert projected matrices to
    genes x cells DataFrames for `build_context_ccc_tensor`."""
    if gene_means is not None:
        means_row = np.asarray(gene_means).reshape(1, -1)
        projected_matrices = [
            np.clip(matrix + means_row, 0.0, None) for matrix in projected_matrices
        ]

    return [
        pd.DataFrame(
            matrix.T,
            index=pd.Index(gene_names),
            columns=pd.Index([f"rank_{j}" for j in range(matrix.shape[0])]),
        )
        for matrix in projected_matrices
    ]


def _rename_lr_columns(lr_pairs: pd.DataFrame) -> pd.DataFrame:
    """Rename ligand/receptor columns to Cell2Cell's A/B convention, if present."""
    if "ligand" in lr_pairs.columns and "receptor" in lr_pairs.columns:
        return lr_pairs.rename(columns={"ligand": "A", "receptor": "B"})
    return lr_pairs


def _apply_complex_aggregation(
    rnaseq_matrices: list[pd.DataFrame],
    lr_pairs_renamed: pd.DataFrame,
    complex_sep: str | None,
    complex_agg_method: str,
    verbose: bool,
) -> list[pd.DataFrame]:
    """Aggregate multimeric complex subunits into single rows, if requested."""
    if complex_sep is None:
        return [df.copy() for df in rnaseq_matrices]

    if verbose:
        print("Getting expression values for protein complexes")
    _, _, _, _, complexes = get_genes_from_complexes(
        ppi_data=lr_pairs_renamed,
        complex_sep=complex_sep,
        interaction_columns=("A", "B"),
    )
    return [
        add_complexes_to_expression(rnaseq, complexes, agg_method=complex_agg_method)
        for rnaseq in rnaseq_matrices
    ]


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
    """Score ligand–receptor (LR) communication between eigen-states using Tensor-cell2cell's `build_context_ccc_tensor`.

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

    rnaseq_matrices = _matrices_to_rnaseq_dataframes(
        projected_matrices, gene_names, gene_means
    )
    lr_pairs_renamed = _rename_lr_columns(lr_pairs)
    mod_rnaseq_matrices = _apply_complex_aggregation(
        rnaseq_matrices, lr_pairs_renamed, complex_sep, complex_agg_method, verbose
    )

    # Generate communication tensor for all contexts
    tensors, _, _, ppi_names, _ = build_context_ccc_tensor(
        rnaseq_matrices=mod_rnaseq_matrices,
        ppi_data=lr_pairs_renamed,
        how="inner",
        communication_score=communication_score,
        hill_k=hill_k,
        complex_sep=complex_sep,
        upper_letter_comparison=False,
        interaction_columns=("A", "B"),
        group_ppi_by=None,
        group_ppi_method="gmean",
        verbose=verbose,
    )

    # Filter the original lr_pairs to match the pairs used in the tensor
    lr_pair_names = (
        lr_pairs["ligand"].astype(str) + "^" + lr_pairs["receptor"].astype(str)
    )
    filtered_lr_pairs = lr_pairs[lr_pair_names.isin(ppi_names)].reset_index(drop=True)

    if not ppi_names:
        raise ValueError(
            "No ligand–receptor pair matched the expression data, so the "
            "interaction tensor would have a zero-length LR mode. "
            f"First few gene names seen: {list(rnaseq_matrices[0].index[:5])}"
        )

    # Transpose to the expected format
    # From: (context, ppi_idx, rank, rank)
    # To:   (context, rank, rank, ppi_idx)
    interaction_tensor = np.transpose(np.asarray(tensors), (0, 2, 3, 1))

    return interaction_tensor, filtered_lr_pairs


def validate_cp_rank(cp_rank: int, tensor_shape: tuple[int, ...]) -> None:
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
        If `cp_rank` exceeds the smallest mode of `tensor_shape`.
    """
    smallest_mode = min(tensor_shape)
    if cp_rank > smallest_mode:
        raise ValueError(
            f"cp_rank={cp_rank} exceeds the smallest mode of the communication "
            f"tensor (shape {tuple(tensor_shape)}, smallest mode {smallest_mode}). "
            f"Use cp_rank <= {smallest_mode}, or raise the binding mode -- for "
            "the communication tensor that means more conditions or a larger "
            "rise_rank."
        )


def run_ccc_rise_workflow(
    adata: anndata.AnnData,
    rise_rank: int,
    lr_pairs: pd.DataFrame,
    cp_rank: int | None = None,
    condition_column: str = "sample",
    random_state: int | None = None,
    complex_sep: str | None = "&",
    communication_score: str = "expression_product",
    hill_k: float = 0.5,
    backend: str | None = None,
    compress: bool = False,
    cp_device: str | None = None,
    cp_dtype: str = CP_DTYPE,
    doEmbedding: bool = False,
    keep_tensor: bool = False,
    *,
    rise_n_iter_max: int,
    cp_n_iter_max: int,
    rise_tol: float,
    cp_tol: float,
) -> dict[str, Any]:
    """Run CCC-RISE on prepared single-cell data.

    RISE projects the cells onto eigen-states (`fit_rise`). The function then
    scores LR communication between eigen-states to build the communication
    tensor. Finally, CPD decomposes the tensor into components (`fit_ccc_cp`).

    The results are written into `adata`, so pass a copy to keep the input
    unchanged. ``uns`` gets the RISE factors, the CPD factors ``A`` to ``D``,
    the component ``weights``, the ``lr_pairs`` labels, and the CPD R²X as
    ``r2x``. ``obsm`` gets the RISE projections, the per-cell sender and
    receiver weights (``sc_B`` and ``rc_C``), and the PaCMAP embedding when
    `doEmbedding` is True.

    Parameters
    ----------
    adata : anndata.AnnData
        Prepared single-cell data, e.g., from `prepare_dataset`.
    rise_rank : int
        Number of eigen-states.
    lr_pairs : pd.DataFrame
        LR pairs to score, with ``ligand`` and ``receptor`` columns.
    cp_rank : int, optional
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
    cp_device : str, optional
        Device of the CPD fit ('gpu' or 'cpu'). If None, the GPU is used when
        there is one.
    cp_dtype : str, default='float32'
        Precision of the CPD fit ('float32' or 'float64').
    doEmbedding : bool, default=False
        Fit a PaCMAP embedding of the RISE projections.
    keep_tensor : bool, default=False
        Return the communication tensor.
    rise_n_iter_max, cp_n_iter_max : int
        Maximum iterations of the RISE and CPD fits.
    rise_tol, cp_tol : float
        Convergence tolerances of the RISE and CPD fits.

    Returns
    -------
    dict[str, Any]
        The fit, with keys ``adata``, ``tensor`` (None unless `keep_tensor`),
        ``filtered_lr_pairs``, ``cp_weights``, ``cp_factors``, ``r2x_rise``,
        ``r2x_cp``, and ``diagnostics``. ``cp_factors`` lists the condition,
        sender, receiver, and LR pair factors, standardized as in
        `standardize_cc_pf2`. ``diagnostics`` reports CPD component
        collinearity (see `fit_cp`).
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
    fit = fit_ccc_cp(
        adata,
        lr_pairs,
        cp_rank if cp_rank is not None else rise_rank,
        complex_sep=complex_sep,
        communication_score=communication_score,
        hill_k=hill_k,
        random_state=random_state,
        cp_device=cp_device,
        cp_dtype=cp_dtype,
        cp_n_iter_max=cp_n_iter_max,
        cp_tol=cp_tol,
    )
    cp_weights, cp_factors = fit["cp_weights"], fit["cp_factors"]
    adata = save_ccc_rise_results(
        adata, cp_factors, cp_weights, fit["filtered_lr_pairs"]
    )
    adata.uns["r2x"] = fit["r2x_cp"]
    adata = add_cell_embeddings(
        adata, cp_factors[1], cp_factors[2], doEmbedding, random_state
    )
    return fit | {
        "adata": adata,
        "tensor": fit["tensor"] if keep_tensor else None,
        "r2x_rise": r2x_rise,
    }


def fit_ccc_cp(
    adata: anndata.AnnData,
    lr_pairs: pd.DataFrame,
    cp_rank: int,
    complex_sep: str | None = "&",
    communication_score: str = "expression_product",
    hill_k: float = 0.5,
    random_state: int | None = None,
    cp_device: str | None = None,
    cp_dtype: str = CP_DTYPE,
    *,
    cp_n_iter_max: int,
    cp_tol: float,
) -> dict[str, Any]:
    """Build the communication tensor from a RISE fit and decompose it by CPD.

    This is the second half of `run_ccc_rise_workflow`. It only reads
    `adata`, so one RISE fit can back several CPD fits, e.g., one per
    communication score. The parameters match `run_ccc_rise_workflow`.

    Returns
    -------
    dict[str, Any]
        The fit, with keys ``tensor``, ``filtered_lr_pairs``, ``cp_weights``,
        ``cp_factors``, ``r2x_cp``, and ``diagnostics`` (see `fit_cp`).
    """
    tensor, filtered_lr_pairs = calculate_interaction_tensor(
        adata,
        lr_pairs,
        complex_sep=complex_sep,
        communication_score=communication_score,
        hill_k=hill_k,
    )
    cp_weights, cp_factors, r2x_cp, diagnostics = fit_cp(
        tensor,
        cp_rank,
        n_iter_max=cp_n_iter_max,
        tol=cp_tol,
        random_state=random_state,
        device=cp_device,
        dtype=cp_dtype,
    )
    return {
        "tensor": tensor,
        "filtered_lr_pairs": filtered_lr_pairs,
        "cp_weights": cp_weights,
        "cp_factors": cp_factors,
        "r2x_cp": r2x_cp,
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
        `RISE_COMPRESSION_OPTIONS`. BiCV in `run_rise_rank` compresses the
        same way.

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


def fit_cp(
    tensor: np.ndarray,
    rank: int,
    n_iter_max: int,
    tol: float,
    random_state: int | None = None,
    device: str | None = None,
    dtype: str = CP_DTYPE,
) -> tuple[np.ndarray, Factors, float, dict[str, Any]]:
    """Decompose a communication tensor by CPD at one rank.

    CPD is fit with `CP_FIT_OPTIONS`, and the factors are then standardized
    by `standardize_cc_pf2`.

    Parameters
    ----------
    tensor : np.ndarray
        The communication tensor.
    rank : int
        Number of components. It cannot exceed the smallest mode of `tensor`
        (see `validate_cp_rank`).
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
    validate_cp_rank(rank, tensor.shape)
    weights, factors = fit_cp_on_device(
        tensor,
        rank,
        device,
        dtype,
        n_iter_max=n_iter_max,
        tol=tol,
        random_state=random_state,
        **CP_FIT_OPTIONS,
    )
    diagnostics = _cpd_diagnostics(weights, factors, rank)
    r2x = calculate_r2x(weights, factors, tensor)
    weights, factors = standardize_cc_pf2(weights, factors)
    return weights, factors, r2x, diagnostics


def _cpd_diagnostics(
    weights: np.ndarray, factors: Factors, rank: int
) -> dict[str, Any]:
    """CP fit collinearity at the fixed rank.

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
    # Order components by condition variance
    gini = np.var(factors[0], axis=0) / np.mean(factors[0], axis=0)
    gini_idx = np.argsort(gini)
    factors = [f[:, gini_idx] for f in factors]
    if weights is not None:
        weights = weights[gini_idx]

    weights, factors = cp_flip_sign(cp_normalize((weights, factors)), mode=1)

    return weights, factors


def calc_communication_score_pseudobulk(
    pseudobulk_matrices_df: list[pd.DataFrame],
    gene_names: list[str] | None = None,
    lr_pairs: pd.DataFrame | None = None,
    complex_sep: str | None = "&",
    complex_agg_method: str = "min",
    verbose: bool = False,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Score ligand–receptor communication between pseudobulk cell groups.

    Parameters
    ----------
    pseudobulk_matrices_df : list[pd.DataFrame]
        List of dataframes of shape (genes, groupby)
    gene_names : list[str], optional
        List of gene names corresponding to columns in the matrices
    lr_pairs : pd.DataFrame, optional
        DataFrame with 'ligand' and 'receptor' columns
    complex_sep : str, default="&"
        Symbol that separates the protein subunits in a multimeric complex
    complex_agg_method : str, default="min"
        Method to aggregate expression values for complexes
    verbose : bool, default=False
        Print verbose output

    Returns
    -------
    np.ndarray
        4D interaction tensor of shape (conditions, sender, receiver, n_lr_pairs)
    pd.DataFrame
        The filtered ligand–receptor pairs that correspond to the tensor's last dimension.
    """
    if lr_pairs is None:
        lr_pairs = import_ligand_receptor_pairs()

    if gene_names is None:
        gene_names = [f"gene_{i}" for i in range(pseudobulk_matrices_df[0].shape[1])]

    # Rename columns to match Cell2Cell convention
    if "ligand" in lr_pairs.columns and "receptor" in lr_pairs.columns:
        lr_pairs_renamed = lr_pairs.rename(columns={"ligand": "A", "receptor": "B"})
        interaction_columns = ("A", "B")
    else:
        lr_pairs_renamed = lr_pairs
        interaction_columns = ("A", "B")

    # Generate expression values for protein complexes in PPI data
    if complex_sep is not None:
        if verbose:
            print("Getting expression values for protein complexes")
        _, _, _, _, complexes = get_genes_from_complexes(
            ppi_data=lr_pairs_renamed,
            complex_sep=complex_sep,
            interaction_columns=interaction_columns,
        )
        mod_rnaseq_matrices = [
            add_complexes_to_expression(
                rnaseq, complexes, agg_method=complex_agg_method
            )
            for rnaseq in pseudobulk_matrices_df
        ]
    else:
        mod_rnaseq_matrices = [df.copy() for df in pseudobulk_matrices_df]

    tensors, _, _, ppi_names, _ = build_context_ccc_tensor(
        rnaseq_matrices=mod_rnaseq_matrices,
        ppi_data=lr_pairs_renamed,
        how="inner",
        communication_score="expression_product",
        complex_sep=complex_sep,
        upper_letter_comparison=True,
        interaction_columns=interaction_columns,
        group_ppi_by=None,
        group_ppi_method="gmean",
        verbose=verbose,
    )

    # Only keep ppi_names to match the pairs used in the tensor in the interaction symbol column of the lr_pairs DataFrame
    lr_pair_names = (
        lr_pairs["ligand"].astype(str) + "^" + lr_pairs["receptor"].astype(str)
    )
    filtered_lr_pairs = lr_pairs[lr_pair_names.isin(ppi_names)].reset_index(drop=True)

    # Convert to numpy and transpose to expected format
    # From: (context, ppi_idx, sender, receiver)
    # To:   (context, sender, receiver, ppi_idx)
    interaction_tensor = np.array(tensors)
    interaction_tensor = np.transpose(interaction_tensor, (0, 2, 3, 1))

    return interaction_tensor, filtered_lr_pairs


def pseudobulk_cp_decomposition(
    interaction_tensors: np.ndarray,
    cp_rank: int,
    n_iter_max: int,
    tol: float | None = None,
    random_state: int | None = None,
) -> tuple[np.ndarray, list[np.ndarray], float]:
    """Decompose a pseudobulk communication tensor by CPD.

    Parameters
    ----------
    interaction_tensors : np.ndarray
        The interaction tensors to decompose.
    cp_rank : int
        The rank for the CP decomposition.
    n_iter_max : int
        The maximum number of iterations for the decomposition.
    tol: float | None
        Tolerance for convergence.
    random_state : int | None
        Random seed for reproducibility.
    Returns
    -------
    tuple[np.ndarray, list[np.ndarray], float]
        A tuple containing the CP weights, CP factors, and the R2X value.
    """
    # CP decomposition
    cp_weights, cp_factors = parafac(
        interaction_tensors,
        cp_rank,
        n_iter_max=n_iter_max,
        tol=tol,
        init="svd",  # Use SVD initialization
        svd="randomized_svd",
        normalize_factors=True,
        random_state=random_state,
    )

    # Calculate R2X for the CP decomposition of the interaction tensor
    r2x = calculate_r2x(cp_weights, cp_factors, interaction_tensors)

    return cp_weights, cp_factors, r2x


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


def add_complexes_to_expression(rnaseq_data, complexes, agg_method="min"):
    """Add a row for each multimeric complex to a gene expression matrix.

    A complex's expression combines its subunits by `agg_method`. A complex
    with any subunit missing from the matrix gets zero expression.

    Parameters
    ----------
    rnaseq_data : pandas.DataFrame
        Gene expression data for RNA-seq experiment. Columns are
        cell-types/tissues/samples and rows are genes.

    complexes : dict
        Dictionary where keys are the complex names in the list of PPIs, while
        values are list of subunits for the respective complex names.

    agg_method : str, default='min'
        Method to aggregate the expression value of multiple genes in a
        complex.

        - 'min' : Minimum expression value among all genes.
        - 'mean' : Average expression value among all genes.
        - 'gmean' : Geometric mean expression value among all genes.

    Returns
    -------
    tmp_rna : pandas.DataFrame
        A copy of `rnaseq_data` with one added row per complex.
    """
    tmp_rna = rnaseq_data.copy()
    for k, v in complexes.items():
        if isinstance(v, set):
            v = list(v)
        elif isinstance(v, list):
            pass  # No need to convert, already a list
        else:
            raise TypeError(
                "Values in the `complexes`dictionary must be sets or lists."
            )
        if all(g in tmp_rna.index for g in v):
            df = tmp_rna.loc[v, :]
            if agg_method == "min":
                tmp_rna.loc[k] = df.min().values.tolist()
            elif agg_method == "mean":
                tmp_rna.loc[k] = df.mean().values.tolist()
            elif agg_method == "gmean":
                tmp_rna.loc[k] = df.apply(
                    lambda x: np.exp(np.mean(np.log(x)))
                ).values.tolist()
            else:
                raise ValueError(f"{agg_method} is not a valid agg_method")
        else:
            tmp_rna.loc[k] = [0] * tmp_rna.shape[1]
    return tmp_rna
