"""Save and load CCC-RISE fits as NetCDF factors files.

A factors file holds the RISE and CPD factors of one fit in a few MB. It does
not hold the single-cell data, so `load_factors_to_anndata` recomputes the
RISE projections from the data the fit was made on.
"""

import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import anndata
import numpy as np
import pandas as pd
import xarray as xr
from parafac2.utils import polar_factor

from .ccc_rise import add_cell_embeddings
from .import_data import add_cond_idxs

DATA_DIR = Path(__file__).parent / "data"
#: Factors-file attribute fingerprinting the fit's cells (see `save_ccc_rise_fit`).
CELL_IDS_ATTR = "cell_ids_sha256"
#: Optional sink set by `track_loaded_factors` while a figure build records
#: the factors files its panels read.
_TRACKED_PATHS: set[Path] | None = None
#: Pre-rename (``cp``) names of factors-file variables and attributes, which
#: the committed, released, and user-saved factors files still use
LEGACY_NAMES = {
    **{f"cp_{n}": f"cpd_{n}" for n in ("A", "B", "C", "D", "weights", "component")},
    "cp_rank": "cpd_rank",
    "r2x_cp": "r2x_cpd",
}


def _resolve_lr_symbols(
    filtered_lr_pairs: pd.DataFrame | list[str] | np.ndarray,
) -> np.ndarray:
    """Derive ligand–receptor pair label strings from any of the supported input forms."""
    if not isinstance(filtered_lr_pairs, pd.DataFrame):
        return np.asarray(filtered_lr_pairs)

    if "interaction_symbol" in filtered_lr_pairs.columns:
        return filtered_lr_pairs["interaction_symbol"].values
    if (
        "ligand" in filtered_lr_pairs.columns
        and "receptor" in filtered_lr_pairs.columns
    ):
        return (
            filtered_lr_pairs["ligand"].astype(str)
            + "_"
            + filtered_lr_pairs["receptor"].astype(str)
        ).values
    return np.array([f"pair_{i}" for i in range(len(filtered_lr_pairs))])


def _add_pf2_factors(
    data_vars: dict[str, tuple[list[str], np.ndarray]],
    coords: dict[str, Any],
    pf2_factors: list[np.ndarray] | None,
    pf2_weights: np.ndarray | None,
    gene_names: list[str] | np.ndarray | None,
) -> None:
    """Add PARAFAC2 factor matrices/weights to data_vars and coords, in place."""
    if pf2_factors is None or len(pf2_factors) < 3:
        return

    data_vars["pf2_A"] = (
        ["condition", "rise_component"],
        np.asarray(pf2_factors[0], dtype=np.float32),
    )
    data_vars["pf2_B"] = (
        ["rise_component", "rise_component_dim2"],
        np.asarray(pf2_factors[1], dtype=np.float32),
    )
    coords["rise_component_dim2"] = np.arange(1, pf2_factors[1].shape[1] + 1)
    if gene_names is not None:
        data_vars["pf2_C"] = (
            ["gene", "rise_component"],
            np.asarray(pf2_factors[2], dtype=np.float32),
        )
    if pf2_weights is not None:
        data_vars["pf2_weights"] = (
            ["rise_component"],
            np.asarray(pf2_weights, dtype=np.float32),
        )


def factors_to_xarray(
    cpd_factors: list[np.ndarray],
    cpd_weights: np.ndarray,
    filtered_lr_pairs: pd.DataFrame | list[str] | np.ndarray,
    condition_names: list[str] | np.ndarray,
    gene_names: list[str] | np.ndarray | None = None,
    pf2_factors: list[np.ndarray] | None = None,
    pf2_weights: np.ndarray | None = None,
    r2x_cpd: float | None = None,
    r2x_pf2: float | None = None,
    attrs: dict[str, Any] | None = None,
) -> xr.Dataset:
    """Collect the RISE and CPD factors of a fit in an xarray Dataset.

    Each factor is labeled by its conditions, eigen-states, components, LR
    pairs, and genes.

    Parameters
    ----------
    cpd_factors : list[np.ndarray]
        The condition, sender, receiver, and LR pair factors of the CPD fit.
    cpd_weights : np.ndarray
        CPD component weights.
    filtered_lr_pairs : pd.DataFrame or list[str] or np.ndarray
        Labels of the LR pairs, in the order of the LR pair factor. From a
        DataFrame, the labels come from ``interaction_symbol``, or else from
        ``ligand`` and ``receptor``.
    condition_names : list[str] or np.ndarray
        Labels of the conditions, in the order of the condition factor.
    gene_names : list[str] or np.ndarray, optional
        Gene labels. The RISE gene factor is stored only when they are given.
    pf2_factors : list[np.ndarray], optional
        The RISE factors ``Pf2_A``, ``Pf2_B``, and ``Pf2_C``.
    pf2_weights : np.ndarray, optional
        RISE component weights.
    r2x_cpd : float, optional
        R²X of the CPD fit.
    r2x_pf2 : float, optional
        R²X of the RISE fit.
    attrs : dict, optional
        Extra attributes to store, e.g., the dataset name.

    Returns
    -------
    xr.Dataset
        The factors as float32 arrays, with the ranks and R²X values in
        ``attrs``.
    """
    lr_symbols = _resolve_lr_symbols(filtered_lr_pairs)

    condition_names = np.asarray(condition_names)
    rise_rank = cpd_factors[1].shape[0]
    cpd_rank = cpd_factors[0].shape[1]

    data_vars: dict[str, tuple[list[str], np.ndarray]] = {
        "cpd_A": (
            ["condition", "cpd_component"],
            np.asarray(cpd_factors[0], dtype=np.float32),
        ),
        "cpd_B": (
            ["rise_component", "cpd_component"],
            np.asarray(cpd_factors[1], dtype=np.float32),
        ),
        "cpd_C": (
            ["rise_component", "cpd_component"],
            np.asarray(cpd_factors[2], dtype=np.float32),
        ),
        "cpd_D": (
            ["lr_pair", "cpd_component"],
            np.asarray(cpd_factors[3], dtype=np.float32),
        ),
        "cpd_weights": (["cpd_component"], np.asarray(cpd_weights, dtype=np.float32)),
    }

    coords: dict[str, Any] = {
        "condition": condition_names,
        "rise_component": np.arange(1, rise_rank + 1),
        "cpd_component": np.arange(1, cpd_rank + 1),
        "lr_pair": lr_symbols,
    }

    if gene_names is not None:
        coords["gene"] = np.asarray(gene_names)

    _add_pf2_factors(data_vars, coords, pf2_factors, pf2_weights, gene_names)

    ds_attrs = {
        "rise_rank": rise_rank,
        "cpd_rank": cpd_rank,
    }
    if r2x_cpd is not None:
        ds_attrs["r2x_cpd"] = float(r2x_cpd)
    if r2x_pf2 is not None:
        ds_attrs["r2x_pf2"] = float(r2x_pf2)
    if attrs is not None:
        ds_attrs.update(attrs)

    return xr.Dataset(data_vars=data_vars, coords=coords, attrs=ds_attrs)


def save_factors_netcdf(ds: xr.Dataset, filepath: str | Path) -> None:
    """Save a factors Dataset to a NetCDF file.

    Float arrays are stored as float32, except float16 arrays such as the
    PaCMAP coordinates from `save_ccc_rise_fit`. Because netCDF-4 has no
    float16 type, a file with float16 arrays is written with the ``h5netcdf``
    engine. Missing parent directories are created.
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds_to_save = ds.copy()
    has_float16 = False
    for var_name in ds_to_save.data_vars:
        dtype = ds_to_save[var_name].dtype
        if dtype == np.float16:
            has_float16 = True
        elif np.issubdtype(dtype, np.floating):
            ds_to_save[var_name] = ds_to_save[var_name].astype(np.float32)

    if has_float16:
        ds_to_save.to_netcdf(path, engine="h5netcdf", invalid_netcdf=True)
    else:
        ds_to_save.to_netcdf(path, engine="h5netcdf")


@contextmanager
def track_loaded_factors(paths: set[Path]) -> Iterator[set[Path]]:
    """Record every factors file read by `load_factors_netcdf` within this block."""
    global _TRACKED_PATHS
    previous = _TRACKED_PATHS
    _TRACKED_PATHS = paths
    try:
        yield paths
    finally:
        _TRACKED_PATHS = previous


def load_factors_netcdf(filepath: str | Path) -> xr.Dataset:
    """Load a factors Dataset from a NetCDF file.

    The file is read with the ``h5netcdf`` engine, which also reads the
    float16 arrays that `save_factors_netcdf` can write. The default
    ``netcdf4`` engine does not fail cleanly on them. The whole file is loaded
    into memory, so you can overwrite the file afterwards.
    """
    if _TRACKED_PATHS is not None:
        _TRACKED_PATHS.add(Path(filepath).resolve())
    ds = xr.load_dataset(Path(filepath), engine="h5netcdf")
    ds = ds.rename({k: v for k, v in LEGACY_NAMES.items() if k in ds.variables})
    ds.attrs = {LEGACY_NAMES.get(k, k): v for k, v in ds.attrs.items()}
    return ds


def save_ccc_rise_fit(
    path: str | Path,
    adata: anndata.AnnData,
    cpd_fit: dict[str, Any],
    condition_column: str,
    attrs: dict[str, Any] | None = None,
) -> None:
    """Save a CCC-RISE fit to a NetCDF factors file.

    Pass the AnnData the fit was made on and the dict returned by
    `run_ccc_rise_workflow`. Load the file with `load_factors_to_anndata`.

    The file does not store the RISE projections. Instead, it records a
    fingerprint of the cells and gene means of the fit (see
    `add_fit_fingerprint`), and `compute_cell_projections` recomputes the
    projections from the same data. The PaCMAP embedding cannot be recomputed
    exactly, so it is stored in float16 when `adata` has one.

    Parameters
    ----------
    path : str or Path
        Destination NetCDF file.
    adata : anndata.AnnData
        The data after the fit, from `run_ccc_rise_workflow` or `fit_rise`.
    cpd_fit : dict[str, Any]
        The dict returned by `run_ccc_rise_workflow` or `fit_ccc_cpd` on
        `adata`.
    condition_column : str
        Column of ``adata.obs`` that holds each cell's condition.
    attrs : dict, optional
        Extra attributes to store, e.g., the dataset name or `complex_sep`.
    """
    ds = factors_to_xarray(
        cpd_factors=cpd_fit["cpd_factors"],
        cpd_weights=cpd_fit["cpd_weights"],
        filtered_lr_pairs=cpd_fit["filtered_lr_pairs"],
        # The row order `add_cond_idxs` gave the fit's condition mode
        condition_names=np.unique(adata.obs[condition_column].unique()),
        gene_names=list(adata.var_names),
        pf2_factors=[
            adata.uns["Pf2_A"],
            adata.uns["Pf2_B"],
            np.asarray(adata.varm["Pf2_C"]),
        ],
        pf2_weights=adata.uns["Pf2_weights"],
        r2x_cpd=cpd_fit["r2x_cpd"],
        r2x_pf2=adata.uns["r2x_pf2"],
        attrs={"condition_key": condition_column} | (attrs or {}),
    )
    ds = add_fit_fingerprint(ds, adata)
    if "PaCMAP" in adata.obsm:
        ds["cell_pacmap"] = (
            ["cell", "pacmap_dim"],
            np.asarray(adata.obsm["PaCMAP"], dtype=np.float16),
        )
    save_factors_netcdf(ds, path)


def add_fit_fingerprint(ds: xr.Dataset, adata: anndata.AnnData) -> xr.Dataset:
    """Record which data a RISE fit was made on in its factors Dataset.

    The fingerprint is a hash of the cell IDs, stored as the
    `CELL_IDS_ATTR` attribute, and the gene means, stored as ``gene_means``.
    `compute_cell_projections` requires both and checks them against its
    input.

    Returns
    -------
    xr.Dataset
        A copy of `ds` with the fingerprint.
    """
    ds = ds.copy()
    ds.attrs[CELL_IDS_ATTR] = _cell_ids_digest(adata)
    ds["gene_means"] = (["gene"], _gene_means(adata))
    return ds


def _cell_ids_digest(adata: anndata.AnnData) -> str:
    """SHA-256 of `adata`'s cell IDs, in order."""
    return hashlib.sha256("\n".join(map(str, adata.obs_names)).encode()).hexdigest()


def _gene_means(adata: anndata.AnnData) -> np.ndarray:
    """The per-gene centering `condition_matrices` and `parafac2` apply."""
    if "means" in adata.var:
        return adata.var["means"].to_numpy()
    return np.zeros(adata.n_vars)


def _check_fit_inputs(factors_ds: xr.Dataset, adata: anndata.AnnData) -> None:
    """Raise unless `adata` has the cells, genes and gene centering the
    stored RISE fit was made on (`add_fit_fingerprint`)."""
    if not np.array_equal(
        factors_ds.coords["gene"].values.astype(str),
        np.asarray(adata.var_names).astype(str),
    ):
        raise ValueError("`adata`'s genes do not match the RISE fit's.")
    if factors_ds.attrs[CELL_IDS_ATTR] != _cell_ids_digest(adata):
        raise ValueError("`adata`'s cells do not match the RISE fit's (IDs or order).")
    if not np.allclose(
        factors_ds["gene_means"].values, _gene_means(adata), rtol=1e-5, atol=1e-7
    ):
        raise ValueError(
            "`adata`'s gene means differ from the RISE fit's; the raw data or "
            "its preprocessing changed since the fit."
        )


def compute_cell_projections(
    factors_ds: xr.Dataset, adata: anndata.AnnData
) -> np.ndarray:
    """Recompute the RISE projections of each cell from a stored RISE fit.

    For each condition k, the projections are the polar factor of the
    centered ``X_k @ C diag(w * A_k) B^T``. RISE ends its fit with the same
    step, so the result reproduces the projections of the fit. A sparse
    ``adata.X`` is never made dense.

    Parameters
    ----------
    factors_ds : xr.Dataset
        A factors Dataset with ``pf2_A``, ``pf2_B``, ``pf2_C``, and
        ``pf2_weights``.
    adata : anndata.AnnData
        The data the fit was made on, with ``obs["condition_unique_idxs"]``
        (see `add_cond_idxs`).

    Returns
    -------
    np.ndarray
        The cell by eigen-state projections in float32, in the cell order of
        `adata`.

    Raises
    ------
    ValueError
        If the genes, cell IDs, or gene means of `adata` differ from the
        fingerprint in `factors_ds` (see `add_fit_fingerprint`).
    """
    _check_fit_inputs(factors_ds, adata)
    A, B, C, weights = (
        factors_ds[f"pf2_{m}"].values.astype(np.float64)
        for m in ("A", "B", "C", "weights")
    )
    means = _gene_means(adata)
    cond_idx = adata.obs["condition_unique_idxs"].to_numpy().astype(int)
    assert cond_idx.max() + 1 == A.shape[0], "`adata` has a different condition count"

    projections = np.zeros((adata.n_obs, A.shape[1]), dtype=np.float32)
    for k in range(A.shape[0]):
        rows = cond_idx == k
        W = (C * (weights * A[k])) @ B.T
        M = np.asarray(cast(Any, adata.X)[rows] @ W) - means @ W
        projections[rows] = polar_factor(M)
    return projections


def _add_cpd_factors(out: anndata.AnnData, factors_ds: xr.Dataset) -> anndata.AnnData:
    """CPD factors, weights, LR-pair labels and R2X into `out.uns`."""
    for key in "ABCD":
        out.uns[key] = factors_ds[f"cpd_{key}"].values
    out.uns["weights"] = factors_ds["cpd_weights"].values
    out.uns["lr_pairs"] = factors_ds.coords["lr_pair"].values
    out.uns["r2x"] = float(factors_ds.attrs.get("r2x_cpd", 0.0))
    return out


def load_factors_to_anndata(
    factors_ds: xr.Dataset | str | Path,
    adata: anndata.AnnData | None = None,
    condition_column: str | None = None,
    do_embedding: bool = False,
    random_state: int | None = 42,
) -> anndata.AnnData:
    """Load a CCC-RISE fit into an AnnData.

    The CPD factors go to ``uns`` as ``A`` to ``D``, with ``weights``,
    ``lr_pairs``, and the CPD R²X as ``r2x``. If you pass the single-cell
    data the fit was made on, the function copies it and adds the RISE
    projections and the per-cell sender and receiver weights to ``obsm``.
    If you pass no data, it returns a small AnnData with one row per
    condition, which holds only the factors.

    Parameters
    ----------
    factors_ds : xr.Dataset or str or Path
        A factors Dataset, or the path of a factors file.
    adata : anndata.AnnData, optional
        The data the fit was made on, prepared the same way. It is subset to
        the genes of the fit when it holds them all.
    condition_column : str, optional
        Column of ``adata.obs`` that holds each cell's condition. If None, the
        column recorded in the file is used.
    do_embedding : bool, default=False
        Fit a PaCMAP embedding of the RISE projections when the file stores
        none. A stored embedding is always loaded.
    random_state : int, optional, default=42
        Seed of the PaCMAP embedding.

    Returns
    -------
    anndata.AnnData
        The factors, with ``obsm["projections"]``, ``obsm["sc_B"]``,
        ``obsm["rc_C"]``, and, when available, ``obsm["PaCMAP"]`` if `adata`
        was given.
    """
    if isinstance(factors_ds, (str, Path)):
        factors_ds = load_factors_netcdf(factors_ds)

    cond_key = condition_column or factors_ds.attrs.get("condition_key", "sample")

    if adata is None:
        conditions = factors_ds.coords["condition"].values
        out = anndata.AnnData(
            obs=pd.DataFrame({cond_key: conditions}, index=conditions),
            shape=(len(conditions), 0),
        )
        return _add_cpd_factors(out, factors_ds)

    out = add_cond_idxs(_add_cpd_factors(adata.copy(), factors_ds), cond_key)

    # Subset `adata` to the fit's genes when it holds them all
    ds_genes = factors_ds.coords["gene"].values
    if not np.array_equal(out.var_names, ds_genes) and set(ds_genes) <= set(
        out.var_names
    ):
        out = out[:, ds_genes].copy()

    out.obsm["projections"] = compute_cell_projections(factors_ds, out)
    has_pacmap = "cell_pacmap" in factors_ds
    out = add_cell_embeddings(
        out,
        factors_ds["cpd_B"].values,
        factors_ds["cpd_C"].values,
        do_embedding and not has_pacmap,
        random_state,
    )
    if has_pacmap:
        out.obsm["PaCMAP"] = np.asarray(
            factors_ds["cell_pacmap"].values, dtype=np.float32
        )
    return out


def load_rise_reference(
    reference_path: str | Path,
    adata: anndata.AnnData,
    condition_column: str,
) -> anndata.AnnData:
    """Populate `adata` with a RISE (PARAFAC2) fit loaded from a factors.nc,
    instead of fitting PARAFAC2.

    Mimics `parafac2.store_pf2`'s effect on `adata` (`Pf2_weights`/`Pf2_A`/
    `Pf2_B` in `.uns`, `Pf2_C` in `.varm`, `.obsm["projections"]`), with the
    per-cell projections recomputed by `compute_cell_projections`, so
    downstream code that expects a RISE-fit AnnData works unchanged.

    Parameters
    ----------
    reference_path : str | Path
        A factors.nc holding a RISE fit (see `save_ccc_rise_fit`).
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
