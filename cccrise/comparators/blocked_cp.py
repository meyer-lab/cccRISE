"""tensorly's masked non-negative CP, built a block of first-mode rows at a time.

With a mask, tensorly's ``non_negative_parafac`` fills the tensor's missing
entries before every mode update with ``T * M + cp_to_tensor(cp, mask=1 -
M)``, a Khatri-Rao product with a row for every entry of the tensor, and its
error rebuilds the whole reconstruction: several tensor-sized copies at once,
more than a 24 GB GPU holds for IBD's fine Tensor-cell2cell tensor (343 x 1332
x 54 x 54, about 5.3 GB in float32). `blocked_non_negative_parafac` runs the
same multiplicative updates from the same random start, but builds the
fill-in, every mode's MTTKRP and the error `block_rows` rows of the first
(sample) mode at a time, so beyond the tensor and its mask it needs memory in
proportion to `block_rows`, not to the tensor.

Every entry's fill-in is computed as tensorly computes it; the MTTKRPs of
the other modes and the error's norms add the blocks' partial sums, so they
agree with tensorly's up to summation order (exactly, for a single block).
The fill-in is written into `tensor` in place, as tensorly reassigns it.
"""

import tensorly as tl
from tensorly.cp_tensor import CPTensor, validate_cp_rank
from tensorly.decomposition._cp import initialize_cp
from tensorly.tenalg import unfolding_dot_khatri_rao  # ty: ignore[unresolved-import]


def blocked_non_negative_parafac(
    tensor,
    rank: int,
    mask,
    block_rows: int,
    n_iter_max: int = 100,
    tol: float = 10e-7,
    random_state=None,
) -> CPTensor:
    """tensorly's ``non_negative_parafac(tensor, rank, init="random",
    mask=mask, ...)`` (its defaults otherwise: unnormalized factors, no
    fixed modes, the absolute-error stopping rule) with the fill-in, MTTKRPs
    and error built `block_rows` first-mode rows at a time (module
    docstring). `tensor` and `mask` are tensors of the active tensorly
    backend; `tensor`'s missing entries are overwritten."""
    if block_rows < 1:
        raise ValueError(f"block_rows must be positive; got {block_rows}.")
    epsilon = tl.eps(tensor.dtype)
    rank = validate_cp_rank(tl.shape(tensor), rank=rank)
    weights, factors = initialize_cp(
        tensor,
        rank,
        init="random",
        non_negative=True,
        mask=mask,
        random_state=random_state,
    )
    n_rows = tl.shape(tensor)[0]
    blocks = [
        slice(start, min(start + block_rows, n_rows))
        for start in range(0, n_rows, block_rows)
    ]
    rec_errors = []
    for iteration in range(n_iter_max):
        for mode in range(tl.ndim(tensor)):
            accum = _gram_product(weights, factors, mode)
            _fill(tensor, mask, weights, factors, blocks)
            mttkrp = _mttkrp(tensor, weights, factors, mode, blocks)
            numerator = tl.clip(mttkrp, a_min=epsilon, a_max=None)
            denominator = tl.clip(
                tl.dot(factors[mode], accum), a_min=epsilon, a_max=None
            )
            factors[mode] = factors[mode] * numerator / denominator
        if tol:
            rec_errors.append(_filled_error(tensor, mask, weights, factors, blocks))
            if iteration >= 1 and tl.abs(rec_errors[-2] - rec_errors[-1]) < tol:
                break
    return CPTensor((weights, factors))


def _gram_product(weights, factors, mode):
    """The Hadamard product of the other modes' factor Gram matrices,
    scaled by the weights: tensorly's ``accum``."""
    accum = 1
    sub_indices = [i for i in range(len(factors)) if i != mode]
    for i, e in enumerate(sub_indices):
        if i:
            accum *= tl.dot(tl.transpose(factors[e]), factors[e])
        else:
            accum = tl.dot(tl.transpose(factors[e]), factors[e])
    return tl.reshape(weights, (-1, 1)) * accum * tl.reshape(weights, (1, -1))


def _rows(weights, factors, rows):
    """The CP tensor of the first-mode `rows` slice of (`weights`, `factors`)."""
    return weights, [factors[0][rows], *factors[1:]]


def _fill(tensor, mask, weights, factors, blocks) -> None:
    """``tensor = tensor * mask + cp_to_tensor(cp, mask=1 - mask)``, a block
    at a time, in place."""
    for rows in blocks:
        tensor[rows] = tensor[rows] * mask[rows] + tl.cp_to_tensor(
            _rows(weights, factors, rows), mask=1 - mask[rows]
        )


def _mttkrp(tensor, weights, factors, mode, blocks):
    """``unfolding_dot_khatri_rao(tensor, cp, mode)``. The first mode's
    unfolding is a view of the tensor, so it is tensorly's own product; every
    other mode's adds the blocks' products."""
    if mode == 0:
        return unfolding_dot_khatri_rao(tensor, (weights, factors), 0)
    total = 0
    for rows in blocks:
        total = total + unfolding_dot_khatri_rao(
            tensor[rows], _rows(weights, factors, rows), mode
        )
    return total


def _filled_error(tensor, mask, weights, factors, blocks):
    """tensorly's masked error: the tensor's missing entries refilled from
    the reconstruction (in place), then ``||tensor - reconstruction||`` over
    ``||tensor||``, from the blocks' sums of squares."""
    norm_sq = err_sq = 0
    for rows in blocks:
        low_rank = tl.cp_to_tensor(_rows(weights, factors, rows))
        tensor[rows] = tensor[rows] * mask[rows] + low_rank * (1 - mask[rows])
        norm_sq = norm_sq + tl.norm(tensor[rows], 2) ** 2
        err_sq = err_sq + tl.norm(tensor[rows] - low_rank, 2) ** 2
    return tl.sqrt(err_sq) / tl.sqrt(norm_sq)
