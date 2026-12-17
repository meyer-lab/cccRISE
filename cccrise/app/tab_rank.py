"""Server handlers for the Rank Selection tab of the CCC-RISE Explorer."""

from typing import cast

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator
from shiny import render, ui

from cccrise.app.data import load_rank_selection
from cccrise.app.plots import (
    plot_collinearity_median_bands,
    plot_cpd_fit_r2x,
    plot_cpd_imputation_r2x,
    plot_minima_table,
    plot_rise_rank,
)
from cccrise.app.ui_helpers import (
    RANK_SELECTION_PX,
    mark_selected_rank,
    scrollable_plot,
    styled_figure,
)


def register_rank_tab(dataset, rise_rank, cpd_rank) -> None:
    """Register Rank Selection tab outputs on the active Shiny session."""

    @render.ui
    def rank_selection_body():
        sweeps = load_rank_selection(dataset().spec.key)
        if sweeps.rise is None and sweeps.cpd is None:
            return ui.markdown(
                "This dataset has no rank-selection sweeps. Save them with "
                "`cccrise.rank_selection.save_rank_sweep`, then set the "
                "dataset's `rise_rank_file` and `cpd_rank_file` to the files."
            )
        middle = (
            "CPD fit R²X and k-fold imputation R²X."
            if sweeps.cpd_imputation is not None
            else "CPD fit R²X. This dataset has no imputation sweep."
        )
        minima = (
            "the number of seeded starts reaching each distinct solution, "
            "where two starts reach the same solution if their factor match "
            "score (FMS) is at least 0.95. Blue marks the solution reached "
            "by most starts."
            if sweeps.cpd_minima is not None
            else "the distinct solutions of the starts. This dataset has no "
            "start FMS table."
        )
        notes = [
            (
                "Top left: RISE R²X of the fit on all data, and "
                "bi-cross-validation (BiCV) R²X of the training block (train) "
                f"and the held-out block (test). Top right: {middle} Bottom "
                "left: the largest absolute cosine between two CPD components "
                "of each factor, as the median and interquartile range over "
                f"seeded starts. Bottom right: {minima} Dashed lines mark the "
                f"RISE rank (**{rise_rank()}**) and CPD rank "
                f"(**{cpd_rank()}**) of the loaded factors. The other tabs "
                "show these factors."
            )
        ]
        if sweeps.cpd_rise_rank is not None and sweeps.cpd_rise_rank != rise_rank():
            notes.append(
                f"The CPD sweep used a communication tensor built at RISE "
                f"rank {sweeps.cpd_rise_rank}. The loaded factors use RISE "
                f"rank {rise_rank()}."
            )
        return ui.TagList(
            ui.markdown("\n\n".join(notes)),
            scrollable_plot("rank_selection_plot", *RANK_SELECTION_PX),
        )

    @render.plot
    @styled_figure()
    def rank_selection_plot():
        sweeps = load_rank_selection(dataset().spec.key)
        width_px, height_px = RANK_SELECTION_PX
        fig, axes = plt.subplots(
            2, 2, figsize=(width_px / 100, height_px / 100), layout="tight"
        )
        axes = axes.ravel()

        if sweeps.rise is None:
            axes[0].axis("off")
            axes[0].text(0.5, 0.5, "No cached RISE BiCV sweep", ha="center")
        else:
            plot_rise_rank(sweeps.rise, axes[0])
            axes[0].set_title("RISE BiCV Rank Selection")
            mark_selected_rank(axes[0], rise_rank())

        if sweeps.cpd is None:
            for ax in axes[1:]:
                ax.axis("off")
                ax.text(0.5, 0.5, "No cached CPD sweep", ha="center")
        else:
            plot_cpd_fit_r2x(sweeps.cpd, axes[1])
            if sweeps.cpd_imputation is not None:
                plot_cpd_imputation_r2x(sweeps.cpd_imputation, axes[1])
                axes[1].set_title("CPD Fit and Imputation $R^2X$")
            else:
                axes[1].set_title("CPD Fit $R^2X$")
            starts = cast(pd.DataFrame, sweeps.cpd_starts)  # set whenever `cpd` is
            plot_collinearity_median_bands(axes[2], starts.query("Rank > 1"))
            n_starts = starts["Start"].nunique()
            axes[2].set_title(f"CPD Collinearity by Mode ({n_starts} Seeded Starts)")
            if sweeps.cpd_minima is None:
                axes[3].axis("off")
                axes[3].text(0.5, 0.5, "No cached start FMS table", ha="center")
            else:
                plot_minima_table(axes[3], sweeps.cpd_minima)
                axes[3].set_title("CPD Solutions Reached by Seeded Starts")
            for ax in axes[1:]:
                if ax.axison:
                    mark_selected_rank(ax, cpd_rank())
        for ax in axes:
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            if ax.get_legend_handles_labels()[0]:
                # Long enough handles for the dashed selected-rank line to read
                ax.legend(handlelength=2)
        return fig
