"""Run the tutorial's code and save its figures.

Each block of `main` mirrors a code block in `tutorial.rst`. By default, the
script runs on the full ALAD cohort. Pass `--subset` to run on the subset
that `generate_tutorial_subset.py` builds.
"""

import argparse
import time
from pathlib import Path
from typing import Any

import anndata
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tutorial_plotting as plotting
import tutorial_style as style
from generate_tutorial_subset import CONDITION_COLUMN, FULL_DATA_PATH, SUBSET_PATH
from scrise.rank_selection import bicv
from tutorial_plotting import (
    pacmap_axes,
    plot_categorical_scatter,
    plot_celltype_association,
    plot_celltype_points,
    plot_cpd_factor_heatmaps,
    plot_lr_rank,
    plot_value_pacmap,
)

from cccrise import run_ccc_rise_workflow
from cccrise.anova import run_saved_factors_anova
from cccrise.ccc_rise import (
    RISE_COMPRESSION_OPTIONS,
    RISE_FIT_OPTIONS,
    calculate_interaction_tensor,
    fit_rise,
)
from cccrise.import_data import (
    import_ligand_receptor_pairs,
    prepare_dataset,
)
from cccrise.rank_selection import distinct_minima, per_component_fms, start_sweep
from cccrise.runners.cohorts import import_alad
from cccrise.validation.stability import (
    jackknife_units,
    leave_out_patient,
    replicate_seed,
)

OUTPUT_DIR = Path(__file__).parent / "_static" / "tutorial_images"
SEED = 42
#: RISE ranks to sweep. The paper's sweep (`cccrise-riserank`) covers ranks
#: 1-50, but fits above rank 25 take hours and lie well past the BiCV peak.
RISE_RANKS = list(range(1, 26))
BICV_REPEATS = 10
#: Seeds of the ten starts at each CPD rank, as in the paper's sweep
#: (`cccrise-cpdrank`). The sweep covers ranks 1 to the RISE rank.
CPD_SEEDS = list(range(SEED, SEED + 10))
#: Largest |cosine| between two components' LR pair factors that still counts
#: as distinct components.
MAX_LR_COSINE = 0.9
FIT_OPTIONS: dict[str, Any] = {
    "rise_n_iter_max": 300,
    "cpd_n_iter_max": 4000,
    "rise_tol": 1e-8,
    "cpd_tol": 1e-12,
}
STATUS = "ALADstatus"
#: Outcome the components are tested against, the paper's main association
OUTCOME = "6monthcondition"
#: Fewest samples an outcome group needs to be tested
MIN_GROUP_SAMPLES = 2
CELLTYPE_COLUMN = "broad_cell_type"
PATIENT_COLUMN = "patient_id"
#: Refits per stability axis. The paper uses 100 seed refits and leaves out
#: every patient once.
N_REPLICATES = 5
#: Factor modes left out of each model's FMS on each stability axis. The
#: eigen-state modes are always left out because each fit has its own RISE
#: basis. The condition mode is also left out when a patient is left out,
#: because the conditions differ.
SKIP_MODES = {
    ("RISE", "seed_only"): (1,),
    ("CPD", "seed_only"): (1, 2),
    ("RISE", "jackknife"): (0, 1),
    ("CPD", "jackknife"): (0, 1, 2),
}


def save(fig, name: str) -> None:
    fig.savefig(OUTPUT_DIR / f"{name}.png", dpi=style.SAVE_DPI, bbox_inches="tight")
    plt.close(fig)


def select_cpd_rank(cpd_sweep, minima) -> int:
    """Choose the CPD rank by the paper's rule.

    The rule picks the largest rank whose starts all reach one solution. It
    considers only ranks below the first rank at which any start has two
    components with collinear LR pair factors, i.e., |cosine| of at least
    `MAX_LR_COSINE`.
    """
    agree = minima.query("Order == 1").set_index("Rank")["Starts"] == len(CPD_SEEDS)
    collinear = cpd_sweep.groupby("Rank")["MaxCosD"].max().fillna(0) >= MAX_LR_COSINE
    first_collinear = collinear.index[collinear].min() if collinear.any() else np.inf
    return int(agree.index[agree & (agree.index < first_collinear)].max())


def model_factors(adata: anndata.AnnData, fit: dict) -> dict[str, list]:
    """Collect the RISE and CPD factors of one CCC-RISE fit."""
    rise = [adata.uns["Pf2_A"], adata.uns["Pf2_B"], np.asarray(adata.varm["Pf2_C"])]
    return {"RISE": rise, "CPD": fit["cpd_factors"]}


def stability_fms(X, fit, rise_rank, cpd_rank, lr_pairs) -> pd.DataFrame:
    """Compute the per-component FMS between `fit` and its refits.

    Each stability axis has `N_REPLICATES` refits. The 'seed_only' refits
    start from other seeds. Each 'jackknife' refit leaves out a different
    random patient.
    """
    reference = model_factors(X, fit)
    rng = np.random.default_rng(SEED)
    left_out = rng.choice(jackknife_units(X, PATIENT_COLUMN), N_REPLICATES, False)
    rows = []
    for axis in ("seed_only", "jackknife"):
        for replicate in range(N_REPLICATES):
            if axis == "seed_only":
                data = X.copy()
            else:
                data = leave_out_patient(X, PATIENT_COLUMN, left_out[replicate])
            refit = run_ccc_rise_workflow(
                adata=data,
                rise_rank=rise_rank,
                cpd_rank=cpd_rank,
                lr_pairs=lr_pairs,
                condition_column=CONDITION_COLUMN,
                random_state=replicate_seed(SEED, replicate),
                **FIT_OPTIONS,
            )
            for model, factors in model_factors(refit["adata"], refit).items():
                match = per_component_fms(
                    reference[model], factors, skip_modes=SKIP_MODES[model, axis]
                )
                rows.append(match.assign(Model=model, Axis=axis, Replicate=replicate))
    return pd.concat(rows, ignore_index=True)


def load_data(subset: bool) -> anndata.AnnData:
    """Load and prepare the tutorial data.

    The subset's raw counts go through `prepare_dataset`, and the full cohort
    goes through `import_alad`.
    """
    if subset:
        X = anndata.read_h5ad(SUBSET_PATH)
        return prepare_dataset(
            X, CONDITION_COLUMN, gene_threshold=0.001, normalize=True
        )
    return import_alad(FULL_DATA_PATH)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--subset", action="store_true", help="Run on the faster ALAD subset."
    )
    subset = parser.parse_args().subset
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    style.apply_style()
    began = time.perf_counter()

    X = load_data(subset)
    lr_pairs = import_ligand_receptor_pairs()

    rise_sweep = bicv(
        X,
        ranks=RISE_RANKS,
        n_repeats=BICV_REPEATS,
        random_state=SEED,
        tolerance=FIT_OPTIONS["rise_tol"],
        max_iter=FIT_OPTIONS["rise_n_iter_max"],
        compress=True,
        compression_kwarg=RISE_COMPRESSION_OPTIONS,
        parafac2_kwarg=RISE_FIT_OPTIONS,
        condition_key=CONDITION_COLUMN,
    )
    print(f"RISE rank sweep done after {time.perf_counter() - began:.0f} s", flush=True)
    held_out = rise_sweep.query("Metric == 'BiCV R2X'").groupby("Rank")["R2X"].mean()
    rise_rank = int(held_out.idxmax())
    fig, ax = plotting.subplots(1, "square")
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
    cpd_sweep, start_fms = start_sweep(
        tensor,
        list(range(1, rise_rank + 1)),
        CPD_SEEDS,
        n_iter_max=FIT_OPTIONS["cpd_n_iter_max"],
        tol=FIT_OPTIONS["cpd_tol"],
    )
    print(f"CPD rank sweep done after {time.perf_counter() - began:.0f} s", flush=True)
    minima = distinct_minima(start_fms, cpd_sweep.set_index(["Rank", "Seed"])["FitR2X"])
    cpd_rank = select_cpd_rank(cpd_sweep, minima)
    fig, ax = plotting.subplots(3, "square")
    plotting.plot_cpd_fit_r2x(plotting.production_fits(cpd_sweep), ax[0], rank=cpd_rank)
    plotting.plot_start_boxes(
        ax[1], cpd_sweep.query("Rank > 1"), "MaxCosD", minima, rank=cpd_rank
    )
    ax[1].set_ylabel("LR pair max |cosine|")
    plotting.plot_minima_table(ax[2], minima, rank=cpd_rank)
    save(fig, "cpd_rank")

    fit = run_ccc_rise_workflow(
        adata=X,
        rise_rank=rise_rank,
        cpd_rank=cpd_rank,
        lr_pairs=lr_pairs,
        condition_column=CONDITION_COLUMN,
        random_state=SEED,
        do_embedding=True,
        **FIT_OPTIONS,
    )
    X = fit["adata"]
    print(
        f"RISE rank {rise_rank}, CPD rank {cpd_rank}, CPD R²X {fit['r2x_cpd']:.3f}. "
        f"CCC-RISE fit done after {time.perf_counter() - began:.0f} s"
    )

    fms = stability_fms(X, fit, rise_rank, cpd_rank, lr_pairs)
    print(
        f"Stability refits done after {time.perf_counter() - began:.0f} s", flush=True
    )
    fig, axes = plotting.subplots(3, "square")
    plotting.plot_component_fms(axes[0], fms, "RISE", "jackknife")
    plotting.plot_component_fms(axes[1], fms, "CPD", "jackknife")
    plotting.plot_aggregate_fms(axes[2], fms)
    save(fig, "factor_stability")

    fig, axes = plotting.subplots(4, "tall")
    plot_cpd_factor_heatmaps(X, axes, condition_col=CONDITION_COLUMN, lr_weight=0.15)
    for ax, title in zip(axes, ["Condition", "Sender", "Receiver", "LR pair"]):
        ax.set_title(f"{title} factor")
    save(fig, "cpd_factors")

    fig, axes = plotting.subplots(2, "pacmap")
    points = np.asarray(X.obsm["PaCMAP"])
    plot_celltype_points(axes[0], X, "alad", "broad_cell_type", points)
    outcome = X.obs[STATUS].astype(str).to_numpy()
    colors = dict(zip(sorted(set(outcome)), style.CATEGORICAL, strict=False))
    plot_categorical_scatter(axes[1], points, outcome, colors)
    for ax, title in zip(axes, ["Cell type", "ALAD status"]):
        pacmap_axes(ax)
        ax.set_title(title)
    save(fig, "pacmap")

    samples = X.obs.drop_duplicates(CONDITION_COLUMN)[OUTCOME].value_counts()
    levels = list(samples.index[samples >= MIN_GROUP_SAMPLES])
    anova = run_saved_factors_anova(
        X, group_column=OUTCOME, condition_column=CONDITION_COLUMN, levels=levels
    )
    component = int(anova.loc[anova["P"].idxmin(), "Component"])
    print(anova[["Component", "F", "P", "PAdj", "EtaSquared"]].to_string(index=False))
    fig, axes = plotting.subplots(2, "square")
    plotting.plot_association_effect_sizes(
        anova, axes[0], highlight_component=component
    )
    plotting.plot_category_component_weights(
        X,
        component,
        OUTCOME,
        axes[1],
        anova_df=anova,
        patient_column="patient_id",
        xlabel="Six-month outcome",
        levels=levels,
    )
    save(fig, "outcome_association")

    fig, axes = plotting.subplots(3, "square", colorbars=True)
    for ax, key, role in zip(axes, ["sc_B", "rc_C"], ["Sender", "Receiver"]):
        values = X.obsm[key][:, component - 1]
        plot_value_pacmap(X, values, ax, f"Cmp. {component} {role} Cells", "Weight", 99)
    eigenstate = int(np.argmax(np.abs(X.uns["B"][:, component - 1]))) + 1
    plotting.plot_sender_receiver_scatter(axes[2], X, component, eigenstate)
    save(fig, "component_pacmap")

    fig, axes = plotting.subplots(2, "rect")
    for ax, role in zip(axes, ["sender", "receiver"]):
        plot_celltype_association(X, ax, role, CELLTYPE_COLUMN, "mean", 10)
        ax.set_title(f"Mean {role} weight")
    save(fig, "celltype_association")

    fig, ax = plotting.subplots(1, "narrow_rect")
    plot_lr_rank(X, component, ax, 10, False, 10, (style.COLORS["emphasis"], "grey"))
    save(fig, "lr_rank")


if __name__ == "__main__":
    main()
