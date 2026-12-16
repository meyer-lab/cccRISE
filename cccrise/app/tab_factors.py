"""Server handlers for the RISE and CPD Factor Matrix tabs."""

import matplotlib.pyplot as plt
import numpy as np
from shiny import reactive, render

from cccrise.app.data import condition_groups, load_factors
from cccrise.app.plots import (
    dominant_order,
    factor_colorbar,
    plot_condition_factor,
    plot_factor_panel,
)
from cccrise.app.ui_helpers import (
    condition_strips,
    factor_figure,
    figure_plot,
    reset_dpi,
)


def register_factors_tab(input, dataset) -> None:
    """Register RISE and CPD factor heatmap outputs on the active Shiny session."""

    def condition_panel(ax: plt.Axes, loadings, xlabel: str) -> None:
        ds = dataset()
        strips = condition_strips(ds)
        conditions = load_factors(ds.spec.key).coords["condition"].values.astype(str)
        plot_condition_factor(
            ax,
            loadings,
            conditions,
            condition_groups(ds, strips),
            strips,
            "Condition Factor (A)",
            xlabel,
        )

    def eigenstate_panel(ax: plt.Axes, loadings, title: str, xlabel: str) -> None:
        rows = list(range(1, len(loadings) + 1))
        plot_factor_panel(ax, loadings, rows, title, xlabel)
        ax.set_ylabel("RISE eigen-state")

    @render.ui
    def rise_factor_ui():
        return figure_plot("rise_factor_heatmaps", rise_factor_figure())

    @render.plot
    def rise_factor_heatmaps():
        return reset_dpi(rise_factor_figure())

    @render.ui
    def factor_ui():
        return figure_plot("factor_heatmaps", cpd_factor_figure())

    @render.plot
    def factor_heatmaps():
        return reset_dpi(cpd_factor_figure())

    @reactive.calc
    def rise_factor_figure():
        factors = load_factors(dataset().spec.key)
        xlabel = "RISE component"

        def draw(axes):
            condition_panel(axes[0], factors["pf2_A"].values, xlabel)
            genes = factors.coords["gene"].values.astype(str)
            C = factors["pf2_C"].values
            top = np.argsort(-np.abs(C).max(axis=1))[: input.n_genes()]
            top = top[dominant_order(C[top])]
            image = plot_factor_panel(
                axes[1], C[top], genes[top], "Gene Factor (C)", xlabel
            )
            factor_colorbar(axes[1], image)
            return [axes[0]]

        return factor_figure(2, draw)

    @reactive.calc
    def cpd_factor_figure():
        factors = load_factors(dataset().spec.key)
        xlabel = "CPD component"

        def draw(axes):
            condition_panel(axes[0], factors["cpd_A"].values, xlabel)
            for ax, key, role in zip(
                axes[1:3], ("cpd_B", "cpd_C"), ("Sender", "Receiver"), strict=True
            ):
                title = f"{role} Eigen-state Factor ({key[-1]})"
                eigenstate_panel(ax, factors[key].values, title, xlabel)
            D = factors["cpd_D"].values
            names = factors.coords["lr_pair"].values.astype(str)
            kept = np.flatnonzero(np.abs(D).max(axis=1) > input.lr_weight())
            if kept.size == 0:
                axes[3].text(
                    0.5,
                    0.5,
                    "No LR pairs exceed weight threshold",
                    ha="center",
                    va="center",
                    transform=axes[3].transAxes,
                )
                axes[3].set_title("Ligand–Receptor Factor (D)")
                axes[3].set_axis_off()
            else:
                kept = kept[dominant_order(D[kept])]
                image = plot_factor_panel(
                    axes[3], D[kept], names[kept], "Ligand–Receptor Factor (D)", xlabel
                )
                factor_colorbar(axes[3], image)
            return [axes[0]]

        return factor_figure(4, draw)
