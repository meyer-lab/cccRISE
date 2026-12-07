from pathlib import Path
from typing import Any, cast

import anndata
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from .factors import compute_cell_projections, load_factors_netcdf
from .import_data import add_cond_idxs


def resample(
    data: anndata.AnnData, condition_name: str, random_seed: int | None = None
) -> anndata.AnnData:
    """Perform stratified bootstrap sampling by resampling cells within each sample.

    This maintains the same number of cells per sample in the resampled dataset.
    """
    # Set random seed for reproducibility if provided
    if random_seed is not None:
        np.random.seed(random_seed)

    resampled_indices = []
    for sample in data.obs[condition_name].unique():
        # Get indices of cells in this sample
        sample_cell_indices = np.where(data.obs[condition_name] == sample)[0]
        n_cells = len(sample_cell_indices)

        # Sample with replacement within this sample's cells
        random_local_indices = np.random.randint(0, n_cells, size=n_cells)
        resampled_indices.extend(sample_cell_indices[random_local_indices])

    # Create new AnnData from resampled indices
    resampled_data = data[resampled_indices].copy()
    resampled_data.obs_names_make_unique()
    return resampled_data


def jackknife_units(data: anndata.AnnData, patient_name: str) -> np.ndarray:
    """List the patients that jackknife refits leave out, in sorted order.

    Because the order is fixed, jackknife replicate ``i`` always leaves out
    the same patient. Pass each patient to `leave_out_patient`.
    """
    return np.unique(np.asarray(data.obs[patient_name]).astype(str))


def leave_out_patient(
    data: anndata.AnnData, patient_name: str, patient: str
) -> anndata.AnnData:
    """Remove every cell of one patient for a jackknife refit.

    The patient loses all of their conditions. No cells are resampled, so the
    other conditions keep their cells and labels.

    Parameters
    ----------
    data : anndata.AnnData
        Prepared single-cell data.
    patient_name : str
        Column of ``data.obs`` that holds each cell's patient.
    patient : str
        The patient to leave out, e.g., from `jackknife_units`.

    Returns
    -------
    anndata.AnnData
        A copy without the patient's cells. Its gene means in ``var["means"]``
        are recomputed from the remaining cells, because RISE centers the data
        with them and the communication scores add them back.

    Raises
    ------
    ValueError
        If no cell belongs to `patient`.
    """
    keep = np.asarray(data.obs[patient_name]).astype(str) != str(patient)
    if keep.all():
        raise ValueError(f"No cells of patient {patient!r} in {patient_name!r}.")
    left = data[keep].copy()
    left.var["means"] = np.asarray(cast(Any, left.X).mean(axis=0)).ravel()
    return left


def replicate_seed(random_state: int, replicate: int) -> int:
    """Return the seed of one refit, ``random_state * 1000 + replicate + 1``.

    Use the same seed for the RISE and CPD fits of a refit. The ``+ 1`` keeps
    `random_state` itself for the original fit, so no refit starts from the
    same point as the original.
    """
    return random_state * 1000 + replicate + 1


def load_rise_reference(
    reference_path: str | Path,
    adata: anndata.AnnData,
    condition_column: str,
) -> anndata.AnnData:
    """Populate `adata` with a RISE (PARAFAC2) fit loaded from a factors.nc,
    instead of fitting PARAFAC2.

    Mimics `parafac2.store_pf2`'s effect on `adata` (`Pf2_weights`/`Pf2_A`/
    `Pf2_B` in `.uns`, `Pf2_C` in `.varm`, `.obsm["projections"]`), with the
    per-cell projections recomputed by `factors.compute_cell_projections`, so
    downstream code that expects a RISE-fit AnnData works unchanged.

    Parameters
    ----------
    reference_path : str | Path
        A factors.nc holding a RISE fit (see `factors.save_ccc_rise_fit`).
    adata : anndata.AnnData
        The raw dataset the reference was fit on; its cells and genes must
        match the reference's exactly, in the same order (checked, not
        assumed).
    condition_column : str
        Column in `adata.obs` holding the condition/patient identity.

    Returns
    -------
    anndata.AnnData
        `adata`, mutated in place and returned.
    """
    ds = load_factors_netcdf(reference_path)
    adata = add_cond_idxs(adata, condition_column)
    adata.obsm["projections"] = compute_cell_projections(ds, adata)
    adata.uns["Pf2_weights"] = ds["pf2_weights"].values
    adata.uns["Pf2_A"] = ds["pf2_A"].values
    adata.uns["Pf2_B"] = ds["pf2_B"].values
    adata.varm["Pf2_C"] = ds["pf2_C"].values
    adata.uns["r2x_pf2"] = float(ds.attrs.get("r2x_pf2", 0.0))
    return adata


def resample_tensor(
    interaction_tensors: np.ndarray,
    random_seed: int | None = None,
    return_indices: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Bootstrap the communication tensor's ligand–receptor mode."""
    rng = np.random.default_rng(random_seed)
    n_lr = interaction_tensors.shape[-1]
    indices = rng.choice(n_lr, size=n_lr, replace=True)
    resampled = interaction_tensors[..., indices]
    if return_indices:
        return resampled, indices
    return resampled


def correct_conditions(X: anndata.AnnData) -> np.ndarray:
    """Correct the conditions factors by overall read depth."""
    return correct_by_read_depth(X.uns["A"], condition_read_depths(X))


def condition_read_depths(X: anndata.AnnData) -> np.ndarray:
    """Each condition's total `X` (its read depth), in `condition_unique_idxs`
    order: what `correct_conditions` corrects for."""
    sgIndex = X.obs["condition_unique_idxs"].to_numpy()
    x_count = np.asarray(cast(Any, X.X).sum(axis=1)).reshape(-1)
    return np.bincount(sgIndex, weights=x_count, minlength=np.amax(sgIndex) + 1)


def correct_by_read_depth(A: np.ndarray, read_depths: np.ndarray) -> np.ndarray:
    """Condition factor `A` (conditions x components) divided by each
    condition's read-depth trend: the linear fit of its rows' norms on
    `read_depths`, as `correct_conditions` does from the cells."""
    counts = np.asarray(read_depths, dtype=float).reshape(-1, 1)
    lr = LinearRegression()
    lr.fit(counts, np.linalg.norm(A, axis=1).reshape(-1, 1))
    return A / lr.predict(counts)


def pseudobulk_X(
    X: anndata.AnnData, condition_name: str, groupby: str, type: str
) -> list[pd.DataFrame]:
    """
    Calculate average gene expression for each groupby in each sample
    """
    # Get unique samples and cell types
    samples = np.unique(X.obs[condition_name].unique())
    groupby_names = np.unique(X.obs[groupby].unique())
    gene_names = X.var_names

    total_df = []
    for sample in samples:
        # Subset to current sample
        sample_mask = X.obs[condition_name] == sample
        X_sample = X[sample_mask, :]
        results = []
        for group_name in groupby_names:
            # Subset to current groupby
            group_mask = X_sample.obs[groupby] == group_name
            adata_subset = X_sample[group_mask, :]
            result_dict = {}
            subset_X = cast(Any, adata_subset.X)
            if adata_subset.n_obs > 0 and type == "mean":
                mean_expression = np.mean(subset_X.toarray(), axis=0)
                for i, gene in enumerate(gene_names):
                    result_dict[gene] = mean_expression[i]
            elif adata_subset.n_obs > 0 and type == "fraction":
                ct_df = subset_X.toarray()
                cell_fraction = (ct_df > 0).sum(axis=0) / ct_df.shape[0]
                for i, gene in enumerate(gene_names):
                    result_dict[gene] = cell_fraction[i]
            else:
                # Set zero expression for missing combinations
                for gene in gene_names:
                    result_dict[gene] = 0.0

            results.append(result_dict)

        # Dataframe with genes as rows and groupby as columns
        results_df = pd.DataFrame(results, columns=gene_names, index=groupby_names)
        total_df.append(results_df.T)

    return total_df


def add_obs_cmp_unique_one(X: anndata.AnnData, cmp: int):
    """Creates AnnData observation column for a single component."""
    if X.is_view:
        X = X.copy()
    label_col = f"Cmp{cmp}"
    X.obs["Label"] = np.where(X.obs[label_col], label_col, "NoLabel")

    return X


def add_obs_cmp_label(
    X: anndata.AnnData,
    cmp: int,
    pos: bool = True,
    top_perc: float = 1,
    type: str = "receiver",
):
    """Adds a boolean label to X.obs for cells in the top or bottom percentage of a single component."""
    if X.is_view:
        X = X.copy()
    if type == "sender":
        factor_type = cast(np.ndarray, X.obsm["sc_B"])
    elif type == "receiver":
        factor_type = cast(np.ndarray, X.obsm["rc_C"])

    if pos:
        thres_value = 100 - top_perc
        threshold = np.percentile(factor_type, thres_value, axis=0)
        idx = factor_type[:, cmp - 1] > threshold[cmp - 1]
    else:
        thres_value = top_perc
        threshold = np.percentile(factor_type, thres_value, axis=0)
        idx = factor_type[:, cmp - 1] < threshold[cmp - 1]

    X.obs[f"Cmp{cmp}"] = idx

    return X


def _gene_vector(X: anndata.AnnData, gene: str) -> np.ndarray:
    """Extract a gene's expression as a dense 1D array, whether X.X is sparse or dense."""
    expr: Any = X[:, gene].X
    if hasattr(expr, "toarray"):
        return np.ravel(expr.toarray())
    if hasattr(expr, "to_memory"):
        return np.ravel(expr.to_memory())
    return np.ravel(np.asarray(expr))


def expression_product_matrix(
    X1: anndata.AnnData, X2: anndata.AnnData, ligand: str, receptor: str
):
    """Compute the ligand–receptor expression product for every pair of cells.

    Each entry is the ligand expression of a sender cell times the receptor
    expression of a receiver cell. The matrix has one entry per pair, so
    for large groups use `binned_expression_product_matrix` instead.

    Parameters
    ----------
    X1 : anndata.AnnData
        Sender cells.
    X2 : anndata.AnnData
        Receiver cells.
    ligand : str
        Ligand gene, which must be in ``X1.var_names``.
    receptor : str
        Receptor gene, which must be in ``X2.var_names``.

    Returns
    -------
    pd.DataFrame
        The products, with sender cells as rows and receiver cells as columns.
    """
    # Ensure gene names are present
    assert ligand in X1.var_names, f"{ligand} not in X1"
    assert receptor in X2.var_names, f"{receptor} not in X2"

    expr1 = _gene_vector(X1, ligand)
    expr2 = _gene_vector(X2, receptor)

    # Compute outer product
    product_matrix = np.outer(expr1, expr2)

    # Build DataFrame
    df = pd.DataFrame(product_matrix, index=X1.obs_names, columns=X2.obs_names)
    return df


def _binned_means(expr: np.ndarray, n_bins: int) -> np.ndarray:
    """Mean of `expr` within `n_bins` contiguous blocks (last block absorbs the remainder)."""
    n = len(expr)
    if n == 0:
        return np.zeros(n_bins)
    group_size = max(1, n // n_bins)
    groups = np.clip(np.arange(n) // group_size, 0, n_bins - 1)
    return np.array(
        [
            float(np.mean(expr[groups == g])) if np.any(groups == g) else 0.0
            for g in range(n_bins)
        ]
    )


def binned_expression_product_matrix(
    X1: anndata.AnnData,
    X2: anndata.AnnData,
    ligand: str,
    receptor: str,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Compute the ligand–receptor expression product, averaged in blocks of cells.

    The senders and receivers are each split into `n_bins` contiguous blocks
    in their given order, and the last block takes any remainder. Each entry
    is the mean of `expression_product_matrix` over one sender block and one
    receiver block. That mean equals the mean ligand expression of the block
    times the mean receptor expression, so the full matrix is never built.

    Parameters
    ----------
    X1 : anndata.AnnData
        Sender cells, in the order to bin them.
    X2 : anndata.AnnData
        Receiver cells, in the order to bin them.
    ligand : str
        Ligand gene, which must be in ``X1.var_names``.
    receptor : str
        Receptor gene, which must be in ``X2.var_names``.
    n_bins : int, default=10
        Number of blocks along each axis.

    Returns
    -------
    pd.DataFrame
        The `n_bins` by `n_bins` block means, with sender blocks as rows.
    """
    assert ligand in X1.var_names, f"{ligand} not in X1"
    assert receptor in X2.var_names, f"{receptor} not in X2"

    expr1 = _gene_vector(X1, ligand)
    expr2 = _gene_vector(X2, receptor)

    row_means = _binned_means(expr1, n_bins)
    col_means = _binned_means(expr2, n_bins)

    product_matrix = np.outer(row_means, col_means)
    return pd.DataFrame(
        product_matrix, index=np.arange(n_bins), columns=np.arange(n_bins)
    )


def binned_complex_ligand_product_matrix(
    X1: anndata.AnnData,
    X2: anndata.AnnData,
    ligand_subunits: list[str],
    receptor: str,
    n_bins: int = 10,
) -> pd.DataFrame:
    """
    Same as `binned_expression_product_matrix`, but for a multi-subunit ligand complex
    (e.g. LTA&LTB). The complex's per-cell expression is the minimum across its subunits,
    the limiting-subunit convention used elsewhere for scoring ligand complexes.
    """
    for subunit in ligand_subunits:
        assert subunit in X1.var_names, f"{subunit} not in X1"
    assert receptor in X2.var_names, f"{receptor} not in X2"

    expr1 = np.minimum.reduce([_gene_vector(X1, s) for s in ligand_subunits])
    expr2 = _gene_vector(X2, receptor)

    row_means = _binned_means(expr1, n_bins)
    col_means = _binned_means(expr2, n_bins)

    product_matrix = np.outer(row_means, col_means)
    return pd.DataFrame(
        product_matrix, index=np.arange(n_bins), columns=np.arange(n_bins)
    )


# `obsm` key holding the per-cell loadings for each `factor_type`.
LOADING_KEYS = {"sender": "sc_B", "receiver": "rc_C", "eigenstate": "projections"}


def celltype_component_association(
    X: anndata.AnnData,
    factor_type: str = "sender",
    celltype_col: str = "celltype",
    stat: str = "mean",
    top_perc: float = 10,
) -> pd.DataFrame:
    """Summarize the per-cell weights of each component within each cell type.

    CCC-RISE resolves senders and receivers into eigen-states rather than cell
    types. So to relate a component to cell types, aggregate the per-cell
    sender or receiver weights within each annotated type.

    Parameters
    ----------
    X : anndata.AnnData
        A CCC-RISE fit with the per-cell sender and receiver weights in
        ``obsm["sc_B"]`` and ``obsm["rc_C"]``, and cell type labels in
        ``obs``.
    factor_type : {"sender", "receiver", "eigenstate"}, default="sender"
        Which per-cell values to summarize: the sender weights, the receiver
        weights, or the RISE projections onto each eigen-state.
    celltype_col : str, default="celltype"
        Column of ``X.obs`` that holds each cell's type.
    stat : {"mean", "effect_size", "enrichment", "pct_top"}, default="mean"
        How to summarize the weights of a cell type:

        - 'mean': the mean weight. It is on the same scale for every
          component, so components can be compared.
        - 'effect_size': Cohen's d of the cell type against all other cells.
          It has no scale, so it shows how distinct a cell type is rather
          than how large the component is.
        - 'enrichment': the log2 fold enrichment of the cell type among the
          top `top_perc` percent of cells. A pseudocount of one cell keeps
          absent cell types finite. It saturates near log2(100 / `top_perc`),
          so it cannot separate two strongly weighted cell types.
        - 'pct_top': the percent of the cell type's cells in the top
          `top_perc` percent. Unlike 'mean', it still detects a cell type
          whose positive and negative weights cancel in the mean.
    top_perc : float, default=10
        Percent of cells, by weight, that 'enrichment' and 'pct_top' count as
        the top.

    Returns
    -------
    pandas.DataFrame
        One row per cell type, in sorted order, and one column per component
        or eigen-state, numbered from 1.
    """
    if factor_type not in LOADING_KEYS:
        raise ValueError(f"Unknown factor_type: {factor_type}")
    loadings = np.asarray(X.obsm[LOADING_KEYS[factor_type]], dtype=float)

    labels = np.asarray(cast(pd.DataFrame, X.obs)[celltype_col]).astype(str)
    celltypes = np.unique(labels)

    if stat in ("enrichment", "pct_top"):
        is_top = loadings > np.percentile(loadings, 100 - top_perc, axis=0)
        top_rate_all = is_top.mean(axis=0)

    rows = []
    for celltype in celltypes:
        mask = labels == celltype
        if stat == "mean":
            values = loadings[mask].mean(axis=0)
        elif stat == "effect_size":
            inside, outside = loadings[mask], loadings[~mask]
            pooled_sd = np.sqrt(
                (inside.var(axis=0, ddof=1) + outside.var(axis=0, ddof=1)) / 2
            )
            values = (inside.mean(axis=0) - outside.mean(axis=0)) / np.where(
                pooled_sd > 0, pooled_sd, np.nan
            )
        elif stat == "enrichment":
            top_rate_in = (is_top[mask].sum(axis=0) + 1) / (mask.sum() + 1)
            values = np.log2(top_rate_in / top_rate_all)
        elif stat == "pct_top":
            values = 100 * is_top[mask].mean(axis=0)
        else:
            raise ValueError(f"Unknown stat: {stat}")

        rows.append(values)

    return pd.DataFrame(
        np.vstack(rows),
        index=pd.Index(celltypes, name=celltype_col),
        columns=pd.Index(
            np.arange(1, loadings.shape[1] + 1),
            name="Eigenstate" if factor_type == "eigenstate" else "Component",
        ),
    )
