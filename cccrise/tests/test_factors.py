"""Tests for the factors module (xarray NetCDF serialization & reconstruction)."""

import tempfile

import anndata
import numpy as np
import pandas as pd
import xarray as xr

from cccrise.ccc_rise import calculate_interaction_tensor
from cccrise.factors import (
    LEGACY_NAMES,
    add_fit_fingerprint,
    factors_to_xarray,
    load_factors_netcdf,
    load_factors_to_anndata,
    save_factors_netcdf,
)
from cccrise.import_data import import_ligand_receptor_pairs


def test_factors_to_xarray_and_netcdf_roundtrip():
    n_cond = 5
    rise_rank = 6
    cpd_rank = 4
    n_lr = 10
    n_genes = 20

    # Synthetic factor matrices
    A_cpd = np.random.rand(n_cond, cpd_rank)
    B_cpd = np.random.rand(rise_rank, cpd_rank)
    C_cpd = np.random.rand(rise_rank, cpd_rank)
    D_cpd = np.random.rand(n_lr, cpd_rank)
    weights_cpd = np.ones(cpd_rank)
    lr_symbols = [f"L{i}_R{i}" for i in range(n_lr)]
    cond_names = [f"Sample_{i}" for i in range(n_cond)]
    gene_names = [f"Gene_{i}" for i in range(n_genes)]

    A_pf2 = np.random.rand(n_cond, rise_rank)
    B_pf2 = np.eye(rise_rank)
    C_pf2 = np.random.rand(n_genes, rise_rank)

    ds = factors_to_xarray(
        cpd_factors=[A_cpd, B_cpd, C_cpd, D_cpd],
        cpd_weights=weights_cpd,
        filtered_lr_pairs=lr_symbols,
        condition_names=cond_names,
        gene_names=gene_names,
        pf2_factors=[A_pf2, B_pf2, C_pf2],
        r2x_cpd=0.85,
        r2x_pf2=0.15,
        attrs={"condition_key": "sample_id", "study": "unit_test"},
    )

    assert ds.sizes["condition"] == n_cond
    assert ds.sizes["rise_component"] == rise_rank
    assert ds.sizes["cpd_component"] == cpd_rank
    assert ds.sizes["lr_pair"] == n_lr
    assert ds.sizes["gene"] == n_genes
    assert ds.attrs["r2x_cpd"] == 0.85

    # Test NetCDF save & load
    with tempfile.NamedTemporaryFile(suffix=".nc") as tmp:
        save_factors_netcdf(ds, tmp.name)
        loaded_ds = load_factors_netcdf(tmp.name)

        assert loaded_ds["cpd_A"].dtype == np.float32
        assert loaded_ds["pf2_C"].dtype == np.float32
        np.testing.assert_allclose(
            loaded_ds["cpd_A"].values, A_cpd, rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            loaded_ds["cpd_D"].values, D_cpd, rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            loaded_ds["pf2_C"].values, C_pf2, rtol=1e-5, atol=1e-6
        )

        # Test conversion to lightweight AnnData
        adata_light = load_factors_to_anndata(loaded_ds)
        assert adata_light.shape == (n_cond, 0)
        assert "A" in adata_light.uns
        assert "D" in adata_light.uns
        assert len(adata_light.uns["lr_pairs"]) == n_lr


def test_load_factors_with_sc_projection():
    n_cells = 30
    n_genes = 15
    rise_rank = 4
    cpd_rank = 3
    n_cond = 2
    n_lr = 5

    # Create dummy AnnData
    X_counts = np.random.poisson(lam=2.0, size=(n_cells, n_genes)).astype(float)
    obs = pd.DataFrame(
        {
            "sample": [f"S{i % n_cond}" for i in range(n_cells)],
            "celltype": ["T_cell" if i % 2 == 0 else "B_cell" for i in range(n_cells)],
        },
        index=[f"cell_{i}" for i in range(n_cells)],
    )
    var = pd.DataFrame(index=[f"G_{i}" for i in range(n_genes)])
    adata = anndata.AnnData(X=X_counts, obs=obs, var=var)

    A_cpd = np.random.rand(n_cond, cpd_rank)
    B_cpd = np.random.rand(rise_rank, cpd_rank)
    C_cpd = np.random.rand(rise_rank, cpd_rank)
    D_cpd = np.random.rand(n_lr, cpd_rank)
    weights_cpd = np.ones(cpd_rank)

    A_pf2 = np.random.rand(n_cond, rise_rank)
    B_pf2 = np.eye(rise_rank)
    C_pf2 = np.random.rand(n_genes, rise_rank)

    ds = factors_to_xarray(
        cpd_factors=[A_cpd, B_cpd, C_cpd, D_cpd],
        cpd_weights=weights_cpd,
        filtered_lr_pairs=[f"L{i}_R{i}" for i in range(n_lr)],
        condition_names=[f"S{i}" for i in range(n_cond)],
        gene_names=[f"G_{i}" for i in range(n_genes)],
        pf2_factors=[A_pf2, B_pf2, C_pf2],
        pf2_weights=np.ones(rise_rank),
        attrs={"condition_key": "sample"},
    )

    out = load_factors_to_anndata(
        add_fit_fingerprint(ds, adata), adata=adata, do_embedding=True
    )

    assert "projections" in out.obsm
    assert out.obsm["projections"].shape == (n_cells, rise_rank)
    assert "sc_B" in out.obsm
    assert out.obsm["sc_B"].shape == (n_cells, cpd_rank)
    assert "rc_C" in out.obsm
    assert out.obsm["rc_C"].shape == (n_cells, cpd_rank)
    assert "PaCMAP" in out.obsm
    assert out.obsm["PaCMAP"].shape == (n_cells, 2)


def test_calculate_interaction_tensor():
    n_cells = 20
    n_genes = 6
    rise_rank = 3
    n_cond = 2

    # Create dummy AnnData with projections
    X_counts = np.random.poisson(lam=2.0, size=(n_cells, n_genes)).astype(float)
    gene_names = ["L1", "R1", "L2", "R2", "L3", "R3"]
    obs = pd.DataFrame(
        {
            "sample": [f"S{i % n_cond}" for i in range(n_cells)],
            "condition_unique_idxs": [i % n_cond for i in range(n_cells)],
        },
        index=[f"cell_{i}" for i in range(n_cells)],
    )
    var = pd.DataFrame(index=gene_names)
    adata = anndata.AnnData(X=X_counts, obs=obs, var=var)
    adata.obsm["projections"] = np.random.rand(n_cells, rise_rank)

    lr_pairs = pd.DataFrame(
        {
            "ligand": ["L1", "L2"],
            "receptor": ["R1", "R2"],
            "interaction_symbol": ["L1&R1", "L2&R2"],
        }
    )

    tensor, filtered_lr = calculate_interaction_tensor(adata, lr_pairs)
    assert tensor.shape == (n_cond, rise_rank, rise_rank, len(lr_pairs))
    assert len(filtered_lr) == len(lr_pairs)


def test_import_ligand_receptor_pairs():
    df = import_ligand_receptor_pairs()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 1933
    assert df["ligand"].dtype.name == "category"
    assert df["receptor"].dtype.name == "category"
    assert df["pathway_name"].dtype.name == "category"
    assert df["annotation"].dtype.name == "category"
    assert df["agonist"].dtype.name == "category"
    assert df["antagonist"].dtype.name == "category"
    assert df["co_A_receptor"].dtype.name == "category"
    assert df["co_I_receptor"].dtype.name == "category"
    assert df["evidence"].dtype.name == "category"
    assert "interaction_symbol" in df.columns


def test_load_factors_renames_legacy_cp_names(tmp_path):
    legacy = xr.Dataset(
        {"cp_A": (("condition", "cp_component"), np.ones((3, 2)))},
        coords={"cp_component": [1, 2]},
        attrs={"cp_rank": 2, "r2x_cp": 0.5},
    )
    path = tmp_path / "legacy.nc"
    legacy.to_netcdf(path, engine="h5netcdf")

    ds = load_factors_netcdf(path)
    assert not set(LEGACY_NAMES) & (set(ds.variables) | set(ds.attrs))
    assert ds["cpd_A"].dims == ("condition", "cpd_component")
    assert ds.attrs["cpd_rank"] == ds.sizes["cpd_component"]
    assert ds.attrs["r2x_cpd"] == 0.5
