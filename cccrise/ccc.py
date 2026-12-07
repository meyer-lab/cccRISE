"""Vectorized ligand–receptor communication scoring and subunit complex handling.

Implements the communication scoring and 4D tensor assembly from
Tensor-cell2cell (Armingol et al., Nat Commun 2022;
https://doi.org/10.1038/s41467-022-31369-2).
"""

from collections.abc import Iterable
from typing import cast

import numpy as np
import pandas as pd


def combine_communication_score(
    raw_product: np.ndarray,
    raw_sum: np.ndarray,
    communication_score: str = "expression_product",
    hill_k: float = 0.5,
) -> np.ndarray:
    """Combine a ligand–receptor pair's elementwise product and sum into a score.

    Shared by `compute_ccc_matrix` (a single LR pair) and
    `build_interaction_tensor` (a batch of LR pairs). `raw_product` and
    `raw_sum` must already have the same target shape.

    Parameters
    ----------
    raw_product : np.ndarray
        Elementwise ligand × receptor product.
    raw_sum : np.ndarray
        Elementwise ligand + receptor sum, same shape as `raw_product`.
    communication_score : str, default='expression_product'
        Scoring function:

        - ``'expression_product'``: product of ligand and receptor expression.
        - ``'expression_mean'``: average of ligand and receptor expression
          (CellPhoneDB).
        - ``'expression_gmean'``: geometric mean of ligand and receptor
          expression.
        - ``'expression_hill'``: CellChat-style saturating Hill function,
          ``product / (hill_k + product)``.

        Every option other than ``'expression_product'`` clips the raw product
        at 0 before use, since they assume non-negative expression.
    hill_k : float, default=0.5
        Half-saturation constant for ``'expression_hill'``.

    Returns
    -------
    np.ndarray
        Combined communication score, same shape as `raw_product`.
    """
    if communication_score == "expression_product":
        return raw_product
    if communication_score == "expression_mean":
        return raw_sum / 2.0
    if communication_score == "expression_gmean":
        return np.sqrt(np.clip(raw_product, 0.0, None))
    if communication_score == "expression_hill":
        product = np.clip(raw_product, 0.0, None)
        return product / (hill_k + product)
    raise ValueError(f"Not a valid communication_score: {communication_score!r}")


def compute_ccc_matrix(
    prot_a_exp: np.ndarray,
    prot_b_exp: np.ndarray,
    communication_score: str = "expression_product",
    hill_k: float = 0.5,
) -> np.ndarray:
    """Compute the sender-by-receiver communication matrix for one LR pair.

    Parameters
    ----------
    prot_a_exp : array-like
        Ligand expression vector across senders.
    prot_b_exp : array-like
        Receptor expression vector across receivers.
    communication_score : str, default='expression_product'
        Scoring function. See `combine_communication_score`.
    hill_k : float, default=0.5
        Half-saturation constant for ``'expression_hill'``.

    Returns
    -------
    np.ndarray
        Sender-by-receiver matrix of communication scores.
    """
    raw_product = np.outer(prot_a_exp, prot_b_exp)
    raw_sum = np.add.outer(prot_a_exp, prot_b_exp)
    return combine_communication_score(
        raw_product, raw_sum, communication_score=communication_score, hill_k=hill_k
    )


def filter_ppi_by_proteins(
    ppi_data: pd.DataFrame,
    proteins: Iterable[str],
    complex_sep: str | None = None,
    upper_letter_comparison: bool = True,
    interaction_columns: tuple[str, str] = ("A", "B"),
) -> pd.DataFrame:
    """Filter an LR/PPI table to rows whose partners (and all complex subunits) are in `proteins`.

    Parameters
    ----------
    ppi_data : pd.DataFrame
        Interaction table containing `interaction_columns`.
    proteins : Iterable[str]
        Available gene/protein names.
    complex_sep : str, optional
        Separator between subunits of a multimeric complex (e.g., ``'&'``).
        If None, partner strings are matched verbatim.
    upper_letter_comparison : bool, default=True
        Match names case-insensitively by upper-casing both `proteins` and
        the partner columns.
    interaction_columns : tuple[str, str], default=('A', 'B')
        Names of the ligand and receptor columns in `ppi_data`.

    Returns
    -------
    pd.DataFrame
        Filtered copy of `ppi_data` with a reset integer index.
    """
    col_a, col_b = interaction_columns
    prots = (
        {str(p).upper() for p in proteins}
        if upper_letter_comparison
        else {str(p) for p in proteins}
    )

    def _partner_present(series: pd.Series) -> pd.Series:
        names = series.astype(str)
        if upper_letter_comparison:
            names = names.str.upper()
        if complex_sep is None:
            return names.isin(prots)
        return names.map(lambda s: all(sub in prots for sub in s.split(complex_sep)))

    keep = _partner_present(ppi_data[col_a]) & _partner_present(ppi_data[col_b])
    return ppi_data.loc[keep].reset_index(drop=True)


def resolve_subunit_indices(
    names: pd.Series, gene_index: dict[str, int], complex_sep: str | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map each ligand or receptor entry to gene indices for vectorized lookup.

    Parameters
    ----------
    names : pd.Series
        Partner names, possibly joined by `complex_sep` for multimeric complexes.
    gene_index : dict[str, int]
        Mapping from gene name to column index.
    complex_sep : str, optional
        Separator between subunits of a complex. If None, entries are not split.

    Returns
    -------
    idx : np.ndarray of shape (n_entries, max_subunits)
        Gene indices for each subunit (0-padded where `mask` is False).
    mask : np.ndarray of shape (n_entries, max_subunits)
        True where `idx` holds a real subunit.
    valid : np.ndarray of shape (n_entries,)
        True where every subunit of the entry was found in `gene_index`.
    """
    split_names = [
        str(n).split(complex_sep) if complex_sep is not None else [str(n)]
        for n in names
    ]
    n = len(split_names)
    if n == 0:
        return (
            np.zeros((0, 0), dtype=np.int64),
            np.zeros((0, 0), dtype=bool),
            np.zeros(0, dtype=bool),
        )

    max_subunits = max(len(s) for s in split_names)
    idx = np.zeros((n, max_subunits), dtype=np.int64)
    mask = np.zeros((n, max_subunits), dtype=bool)
    valid = np.zeros(n, dtype=bool)

    for i, subunits in enumerate(split_names):
        found = [gene_index.get(s) for s in subunits]
        if all(f is not None for f in found):
            valid[i] = True
            for j, f in enumerate(found):
                idx[i, j] = cast(int, f)
                mask[i, j] = True

    return idx, mask, valid


def aggregate_subunit_expression(
    matrix: np.ndarray,
    idx: np.ndarray,
    mask: np.ndarray,
    valid: np.ndarray,
    agg_method: str = "min",
) -> np.ndarray:
    """Reduce subunit expression to one value per ligand or receptor entry.

    Parameters
    ----------
    matrix : np.ndarray of shape (rank, n_genes)
        Eigen-state by gene expression matrix for one condition.
    idx, mask, valid : np.ndarray
        Arrays returned by `resolve_subunit_indices`.
    agg_method : {'min', 'mean', 'gmean'}, default='min'
        How subunit expression combines into complex expression.

    Returns
    -------
    np.ndarray of shape (rank, n_entries)
        Aggregated expression per eigen-state and LR partner.
    """
    vals = matrix[:, idx]  # (rank, n_entries, max_subunits)
    counts = np.maximum(mask.sum(axis=1), 1)

    if agg_method == "min":
        out = np.where(mask, vals, np.inf).min(axis=2)
    elif agg_method == "mean":
        out = np.where(mask, vals, 0.0).sum(axis=2) / counts
    elif agg_method == "gmean":
        with np.errstate(divide="ignore"):
            log_vals = np.where(mask, np.log(vals), 0.0)
        out = np.exp(log_vals.sum(axis=2) / counts)
    else:
        raise ValueError(f"{agg_method} is not a valid agg_method")

    out[:, ~valid] = 0.0
    return out


def build_interaction_tensor(
    projected_matrices: list[np.ndarray],
    lig_idx: np.ndarray,
    lig_mask: np.ndarray,
    lig_valid: np.ndarray,
    rec_idx: np.ndarray,
    rec_mask: np.ndarray,
    rec_valid: np.ndarray,
    complex_agg_method: str = "min",
    communication_score: str = "expression_product",
    hill_k: float = 0.5,
) -> np.ndarray:
    """Build the 4D communication tensor (condition by sender by receiver by LR pair).

    Writes each condition slab directly into a preallocated output array so peak
    memory stays at one tensor plus one slab.
    """
    out = None
    for i, matrix in enumerate(projected_matrices):
        lig = aggregate_subunit_expression(
            matrix, lig_idx, lig_mask, lig_valid, complex_agg_method
        )
        rec = aggregate_subunit_expression(
            matrix, rec_idx, rec_mask, rec_valid, complex_agg_method
        )
        raw_product = np.einsum("rl,sl->rsl", lig, rec)
        raw_sum = lig[:, np.newaxis, :] + rec[np.newaxis, :, :]
        score = combine_communication_score(
            raw_product,
            raw_sum,
            communication_score=communication_score,
            hill_k=hill_k,
        )
        if out is None:
            out = np.empty((len(projected_matrices), *score.shape), dtype=score.dtype)
        out[i] = score

    if out is None:
        raise ValueError("No projected matrices to build a communication tensor from.")
    return out
