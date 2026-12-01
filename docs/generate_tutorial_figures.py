"""Run the tutorial's pipeline on the ALAD subset
(`generate_tutorial_subset.py`) and save its figures. Each block mirrors a
code block in `tutorial.rst`."""

import time
from pathlib import Path

import anndata
import matplotlib.pyplot as plt
import numpy as np
import tutorial_plotting as plotting
import tutorial_style as style
from generate_tutorial_subset import CONDITION_COLUMN, SUBSET_PATH
from scrise.rank_selection import bicv
from tutorial_plotting import (
    pacmap_axes,
    plot_categorical_scatter,
    plot_celltype_association,
    plot_celltype_points,
    plot_cp_factor_heatmaps,
    plot_interaction_heatmap,
    plot_lr_rank,
    plot_value_pacmap,
)

from cccrise import run_ccc_rise_workflow
from cccrise.anova import run_saved_factors_anova
from cccrise.ccc_rise import (
    RISE_FIT_OPTIONS,
    calculate_interaction_tensor,
    fit_rise,
)
from cccrise.import_data import import_ligand_receptor_pairs, prepare_dataset
from cccrise.rank_selection import distinct_minima, start_sweep
from cccrise.utils import celltype_component_association

OUTPUT_DIR = Path(__file__).parent / "_static" / "tutorial_images"
DPI = 200
SEED = 42
RISE_RANKS = list(range(4, 29, 4))
BICV_REPEATS = 3
CP_RANKS = list(range(1, 11))
CP_SEEDS = list(range(SEED, SEED + 5))
#: Largest |cosine| between two components' LR pair factors that still counts
#: as distinct components.
MAX_LR_COSINE = 0.9
FIT_OPTIONS = {
    "rise_n_iter_max": 300,
    "cp_n_iter_max": 4000,
    "rise_tol": 1e-8,
    "cp_tol": 1e-12,
}
OUTCOME = "ALADstatus"
CELLTYPE_COLUMN = "broad_cell_type"


def save(fig, name: str) -> None:
    fig.savefig(OUTPUT_DIR / f"{name}.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def select_cp_rank(cp_sweep, minima) -> int:
    """The rank before the first at which the starts disagree or two
    components' LR pair factors are collinear."""
    agree = minima.query("Order == 1").set_index("Rank")["Starts"] == len(CP_SEEDS)
    distinct = cp_sweep.groupby("Rank")["MaxCosD"].max().fillna(0) < MAX_LR_COSINE
    stable = agree & distinct
    return int(stable.index[~stable].min() - 1) if not stable.all() else CP_RANKS[-1]


def top_single_gene_pair(X: anndata.AnnData, component: int) -> tuple[str, str]:
    """The (ligand, receptor) of `component`'s most heavily weighted LR pair
    whose ligand and receptor are single genes."""
    order = np.argsort(-np.abs(X.uns["D"][:, component - 1]))
    names = np.asarray(X.uns["lr_pairs"]).astype(str)[order]
    ligand, receptor = next(n.split("^") for n in names if "&" not in n)
    return ligand, receptor


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    style.apply_style()
    began = time.perf_counter()

    X = anndata.read_h5ad(SUBSET_PATH)
    X = prepare_dataset(X, CONDITION_COLUMN, geneThreshold=0.001, normalize=True)
    lr_pairs = import_ligand_receptor_pairs()

    rise_sweep = bicv(
        X,
        ranks=RISE_RANKS,
        n_repeats=BICV_REPEATS,
        random_state=SEED,
        parafac2_kwarg=RISE_FIT_OPTIONS,
        condition_key=CONDITION_COLUMN,
    )
    held_out = rise_sweep.query("Metric == 'BiCV R2X'").groupby("Rank")["R2X"].mean()
    rise_rank = int(held_out.idxmax())
    fig, ax = plt.subplots(figsize=(5, 4))
    plotting.plot_rise_rank(rise_sweep, ax, rank=rise_rank)
    save(fig, "rise_rank")

    X, _ = fit_rise(
        X,
        rise_rank,
        n_iter_max=FIT_OPTIONS["rise_n_iter_max"],
        tolerance=FIT_OPTIONS["rise_tol"],
        random_state=SEED,
    )
    tensor, _ = calculate_interaction_tensor(X, lr_pairs)
    cp_sweep, start_fms = start_sweep(
        tensor,
        CP_RANKS,
        CP_SEEDS,
        n_iter_max=FIT_OPTIONS["cp_n_iter_max"],
        tol=FIT_OPTIONS["cp_tol"],
    )
    minima = distinct_minima(start_fms, cp_sweep.set_index(["Rank", "Seed"])["FitR2X"])
    cp_rank = select_cp_rank(cp_sweep, minima)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    plotting.plot_cpd_fit_r2x(plotting.production_fits(cp_sweep), ax[0], rank=cp_rank)
    plotting.plot_start_boxes(
        ax[1], cp_sweep.query("Rank > 1"), "MaxCosD", minima, rank=cp_rank
    )
    ax[1].set_ylabel("LR pair max |cosine|")
    fig.tight_layout()
    save(fig, "cpd_rank")

    fit = run_ccc_rise_workflow(
        adata=X,
        rise_rank=rise_rank,
        cp_rank=cp_rank,
        lr_pairs=lr_pairs,
        condition_column=CONDITION_COLUMN,
        random_state=SEED,
        doEmbedding=True,
        **FIT_OPTIONS,
    )
    X = fit["adata"]
    print(
        f"RISE rank {rise_rank}, CPD rank {cp_rank}, R2X {fit['r2x_cp']:.3f}; "
        f"pipeline {time.perf_counter() - began:.0f} s"
    )

    fig, axes = plt.subplots(1, 4, figsize=(16, 8), constrained_layout=True)
    plot_cp_factor_heatmaps(X, axes, condition_col=CONDITION_COLUMN, lr_weight=0.15)
    for ax, title in zip(axes, ["Condition", "Sender", "Receiver", "LR pair"]):
        ax.set_title(f"{title} factor")
    save(fig, "cp_factors")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    points = np.asarray(X.obsm["PaCMAP"])
    plot_celltype_points(axes[0], X, "alad", "broad_cell_type", points)
    outcome = X.obs[OUTCOME].astype(str).to_numpy()
    colors = dict(zip(sorted(set(outcome)), style.CATEGORICAL, strict=False))
    plot_categorical_scatter(axes[1], points, outcome, colors)
    for ax, title in zip(axes, ["Cell type", "ALAD status"]):
        pacmap_axes(ax)
        ax.set_title(title)
    save(fig, "pacmap")

    anova = run_saved_factors_anova(
        X, group_column=OUTCOME, condition_column=CONDITION_COLUMN
    )
    component = int(anova.loc[anova["P"].idxmin(), "Component"])
    print(anova[["Component", "F", "P", "PAdj", "EtaSquared"]].to_string(index=False))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    plotting.plot_association_effect_sizes(
        anova, axes[0], highlight_component=component
    )
    plotting.plot_category_component_weights(
        X, component, OUTCOME, axes[1], anova_df=anova, patient_column="patient_id"
    )
    save(fig, "outcome_association")

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), constrained_layout=True)
    for ax, key, role in zip(axes, ["sc_B", "rc_C"], ["Sender", "Receiver"]):
        values = X.obsm[key][:, component - 1]
        plot_value_pacmap(X, values, ax, f"Cmp. {component} {role} Cells", "Weight", 99)
    save(fig, "component_pacmap")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, role in zip(axes, ["sender", "receiver"]):
        plot_celltype_association(X, ax, role, CELLTYPE_COLUMN, "mean", 10)
        ax.set_title(f"Mean {role} weight")
    save(fig, "celltype_association")

    fig, ax = plt.subplots(figsize=(8, 5))
    plot_lr_rank(X, component, ax, 10, False, 10, (style.COLORS["emphasis"], "grey"))
    save(fig, "lr_rank")

    ligand, receptor = top_single_gene_pair(X, component)
    sender, receiver = (
        celltype_component_association(X, role, CELLTYPE_COLUMN, "mean")[
            component
        ].idxmax()
        for role in ("sender", "receiver")
    )
    fig, ax = plt.subplots(figsize=(5, 5))
    plot_interaction_heatmap(
        X, component, ligand, receptor, ax, sender, receiver, CELLTYPE_COLUMN
    )
    save(fig, "expression_product")


if __name__ == "__main__":
    main()
