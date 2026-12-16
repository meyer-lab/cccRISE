"""Server handlers for the Component Explorer tab of the CCC-RISE Explorer."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from shiny import reactive, render, ui

from cccrise.anova import run_saved_factors_anova
from cccrise.app import style
from cccrise.app.data import LoadedDataset, read_depth_corrected
from cccrise.app.plots import (
    SATURATION_PERCENTILE,
    celltype_grid_shape,
    enlarge_points,
    pacmap_axes,
    plot_association_effect_sizes,
    plot_categorical_scatter,
    plot_category_component_weights,
    plot_celltype_association,
    plot_celltype_points,
    plot_lr_rank,
    plot_value_pacmap,
    plot_weight_boxplot,
    plot_weight_histogram_grid,
)
from cccrise.app.registry import DATASETS
from cccrise.app.ui_helpers import (
    ASSOC_STAT_CHOICES,
    COMPARISON_COMPONENT_INPUTS,
    DATASET_COMPARISONS,
    DEFAULT_COMPARISON_COMPONENTS,
    EIGENSTATE_HEATMAP_PX,
    LR_HIGHLIGHT_CHOICES,
    NO_CELLS_NOTE,
    PACMAP_ROW_PX,
    PLOT_ROW_CSS,
    ROLE_WEIGHT_KEYS,
    SCATTER_GRID_PX,
    SCATTER_PX,
    STRENGTH_CATEGORY_COLORS,
    STRENGTH_PACMAP_PX,
    THRESHOLD_LINE,
    TOP_PERC_STATS,
    celltype_select,
    help_text,
    plot_celltype_pacmap,
    point_size_slider,
    scrollable_plot,
    styled_figure,
    top_perc_slider,
)
from cccrise.utils import celltype_component_association


def register_explorer_tab(input, dataset, rise_rank, cpd_rank) -> None:
    """Register Component Explorer tab outputs on the active Shiny session."""

    @reactive.calc
    def patient_status_result():
        ds = dataset()
        comparisons = DATASET_COMPARISONS.get(ds.spec.key, {})
        name = input.patient_status_comparison()
        cfg = comparisons.get(name)
        if cfg is None:
            return None, None, "no comparison selected."
        if not ds.has_projections:
            return None, None, NO_CELLS_NOTE
        try:
            df = run_saved_factors_anova(
                factors=read_depth_corrected(ds.adata),
                read_depth_correct=False,
                condition_column=ds.spec.condition_col,
                group_column=cfg["group_column"],
                control_label=cfg.get("control_label"),
                other_label=cfg.get("other_label"),
                levels=cfg.get("levels"),
                mapping=cfg.get("mapping"),
                correction="fdr_bh",
                association_name=name,
            )
        except ValueError as exc:
            return None, None, str(exc)
        return df, cfg, None

    @render.ui
    def patient_status_ui():
        _, _, error = patient_status_result()
        if error is not None:
            return ui.markdown(f"_Condition association unavailable: {error}_")
        return scrollable_plot("patient_status_plot", 1200, 500)

    @render.plot
    @styled_figure()
    def patient_status_plot():
        df, cfg, error = patient_status_result()
        if error is not None:
            return None
        cmp = input.component()
        name = input.patient_status_comparison()
        patient_column = DATASETS[input.dataset()].patient_col

        fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="tight")
        plot_association_effect_sizes(
            df,
            axes[0],
            highlight_component=cmp,
            emphasis_color=style.HIGHLIGHT,
            muted_color=style.MUTED,
        )
        plot_category_component_weights(
            read_depth_corrected(dataset().adata),
            component=cmp,
            group_column=cfg["group_column"],
            mapping=cfg.get("mapping"),
            levels=cfg.get("levels"),
            control_label=cfg.get("control_label"),
            other_label=cfg.get("other_label"),
            ax=axes[1],
            anova_df=df,
            patient_column=patient_column,
            condition_column=DATASETS[input.dataset()].condition_col,
            palette=style.categorical_colors(8),
        )
        axes[1].set_title(name)
        return fig

    @render.ui
    def explorer_body():
        ds = dataset()
        comparisons = DATASET_COMPARISONS.get(ds.spec.key, {})
        sections = [
            ui.h4("Condition Associations"),
            help_text(
                "A one-way ANOVA tests the condition loadings of each CPD "
                "component against the chosen comparison. The loadings are "
                "first corrected for read depth. Left: the effect size (η²) of "
                "every component, starred where the FDR-adjusted p < 0.05. "
                "Right: the condition loadings of the sidebar component in each"
                " group. [[Comparison]] selects the sample label to test."
            ),
            ui.input_select(
                "patient_status_comparison",
                "Comparison",
                choices=list(comparisons),
                selected=ds.spec.default_comparison,
            ),
            ui.output_ui("patient_status_ui"),
            ui.hr(),
            ui.h4("Ligand–Receptor Pairs"),
            help_text(
                "The loading of every ligand–receptor (LR) pair on the sidebar "
                "component, ranked from highest to lowest. [[Highlight Rule]] "
                "sets which pairs are marked and labeled. [[Include Negative "
                "Tail]] marks the lowest pairs by the same rule. [[Max Callout "
                "Labels]] caps the labels on each tail."
            ),
            ui.row(
                ui.column(
                    4,
                    ui.input_select(
                        "lr_highlight_mode",
                        "Highlight Rule",
                        choices=LR_HIGHLIGHT_CHOICES,
                        selected="5",
                    ),
                ),
                ui.column(
                    4,
                    ui.input_checkbox(
                        "lr_include_negative",
                        "Include Negative Tail",
                        value=False,
                    ),
                ),
                ui.column(
                    4,
                    ui.input_numeric(
                        "lr_max_labels",
                        "Max Callout Labels",
                        value=10,
                        min=1,
                        max=30,
                    ),
                ),
            ),
            scrollable_plot("lr_rank_curve_plot", 750, 450),
            ui.hr(),
        ]
        if not ds.has_projections:
            sections.append(
                ui.markdown(f"Per-cell views are unavailable: {NO_CELLS_NOTE}")
            )
            return ui.TagList(*sections)
        return ui.TagList(*sections, *cell_sections(ds))

    def cell_sections(ds: LoadedDataset) -> list:
        """The Component Explorer's per-cell sections; PaCMAPs only where the
        factors file stores one."""
        celltypes = sorted(ds.adata.obs[ds.spec.celltype_col].unique().tolist())
        component_choices = [str(i) for i in range(1, cpd_rank() + 1)]
        no_pacmap = ui.markdown(
            "_PaCMAP coordinates are unavailable. Fit with "
            "`do_embedding=True`, then run `cccrise-explorer-build`._"
        )
        width, per_eigenstate, height = EIGENSTATE_HEATMAP_PX
        cap = ds.spec.max_cells_per_condition
        subset_note = (
            []
            if cap is None
            else [
                ui.markdown(
                    f"_Per-cell views below show a random subset of at most "
                    f"{cap} cells per condition ({ds.adata.n_obs:,} cells). "
                    "Their RISE projections come from the fit on all cells._"
                )
            ]
        )
        return [
            *subset_note,
            ui.h4("Cell-Type–Eigen-state Associations"),
            ui.markdown(
                "These views show which eigen-states each cell type occupies. "
                "PaCMAP embeds the RISE projections of every cell in two "
                "dimensions. The heatmap shows how strongly each cell type "
                "associates with each eigen-state."
            ),
            *(
                [
                    ui.h6("Eigen-state Projections, Cell Types, and Groups"),
                    help_text(
                        "Three PaCMAPs of the cells. The first is colored by "
                        "the projection of each cell onto one eigen-state. "
                        "Positive and negative projections mark different "
                        "cells. The second is colored by cell type, and the "
                        "third by condition group. "
                        "[[Color Scale Cap]] sets the percentile "
                        "of |projection| at which the colors saturate."
                    ),
                    ui.row(
                        ui.column(
                            6,
                            ui.input_slider(
                                "eigenstate",
                                "Eigen-state",
                                min=1,
                                max=rise_rank(),
                                value=1,
                                step=1,
                            ),
                        ),
                        ui.column(
                            6,
                            ui.input_slider(
                                "eig_span_percentile",
                                "Color Scale Cap (|projection| percentile)",
                                min=90,
                                max=100,
                                value=99,
                                step=0.5,
                            ),
                        ),
                    ),
                    scrollable_plot("eigenstate_pacmap_plot", *PACMAP_ROW_PX),
                ]
                if ds.has_pacmap
                else [no_pacmap]
            ),
            ui.h6("Cell Type Association with Eigen-states"),
            help_text(
                "How strongly each cell type associates with each eigen-state, "
                "computed from the RISE projections. [[Association Heatmap "
                "Stat]] selects the statistic. For log2 Enrichment and % in Top"
                " Percentile, [[Top Cell % Threshold]] sets the percentile. "
                "Both count only the positive tail."
            ),
            ui.row(
                ui.column(
                    4,
                    ui.input_select(
                        "eig_assoc_stat",
                        "Association Heatmap Stat",
                        choices=ASSOC_STAT_CHOICES,
                        selected="mean",
                    ),
                ),
                ui.column(
                    4,
                    ui.panel_conditional(
                        f"{list(TOP_PERC_STATS)}.includes(input.eig_assoc_stat)",
                        top_perc_slider("eig_top_perc"),
                    ),
                ),
            ),
            scrollable_plot(
                "eigenstate_assoc_plot", width + per_eigenstate * rise_rank(), height
            ),
            ui.hr(),
            ui.h4("Sender/Receiver Cells"),
            help_text(
                "These views show which cell types send and receive each "
                "component. The heatmaps cover every component. The PaCMAPs "
                "and distributions show the per-cell weights on the sidebar "
                "component."
            ),
            *(
                [
                    ui.h6("Component Weights and Cell Types"),
                    help_text(
                        "The PaCMAP colored by the sender or receiver weight "
                        "of each cell on the selected component, beside the "
                        "cell type PaCMAP. [[Cell Weight Source]] switches "
                        "between sender and receiver weights."
                    ),
                    ui.input_radio_buttons(
                        "weight_source",
                        "Cell Weight Source",
                        choices={"sender": "Sender (B)", "receiver": "Receiver (C)"},
                        selected="sender",
                        inline=True,
                    ),
                    scrollable_plot("weight_pacmap_plot", 1300, 550),
                ]
                if ds.has_pacmap
                else [no_pacmap]
            ),
            ui.h6("Cell Type Association with Components"),
            help_text(
                "How strongly each cell type associates with each component, as"
                " sender and as receiver. Both heatmaps share one color scale. "
                "[[Association Heatmap Stat]] selects the statistic. For log2 "
                "Enrichment and % in Top Percentile, [[Top Cell % Threshold]] "
                "sets the percentile."
            ),
            ui.row(
                ui.column(
                    4,
                    ui.input_select(
                        "assoc_stat",
                        "Association Heatmap Stat",
                        choices=ASSOC_STAT_CHOICES,
                        selected="mean",
                    ),
                ),
                ui.column(4, top_perc_slider("assoc_top_perc")),
            ),
            scrollable_plot("assoc_heatmap_plot", 1300, 500),
            ui.h6("Weight Distributions by Cell Type"),
            help_text(
                "Sender and receiver weights on the selected component, by cell"
                " type. [[View Type]] switches between a histogram grid and "
                "boxplots. The grid has one panel per cell type, with sender "
                "and receiver overlaid. [[Log-scale Y Axis]] and [[Top Cell % "
                "Threshold]] apply to the histograms only. Dashed lines mark "
                "the top-percentile thresholds over all cells."
            ),
            ui.row(
                ui.column(
                    4,
                    ui.input_radio_buttons(
                        "dist_view_mode",
                        "View Type",
                        choices={
                            "hist": "Histogram Grid (Sender & Receiver Overlaid)",
                            "box": "Boxplots",
                        },
                        selected="hist",
                    ),
                ),
                ui.column(
                    4,
                    ui.input_checkbox(
                        "dist_log_y", "Log-scale Y Axis (Histograms)", value=True
                    ),
                ),
                ui.column(4, top_perc_slider("dist_top_perc")),
            ),
            scrollable_plot("distributions_plot", 1300, 650),
            ui.hr(),
            ui.h4("Sender/Receiver Classification"),
            help_text(
                "A cell is a strong sender if its sender weight on the selected"
                " component is at or above the chosen percentile over all "
                "cells. Strong receivers are defined the same way. Left: sender"
                " against receiver weight for every cell, colored by cell type,"
                " with dashed lines at the thresholds. Right: the PaCMAP "
                "colored by strength category, beside the cell type PaCMAP. "
                "Below: counts of the selected cell type in each category, with"
                " totals. [[Cell Type]] selects the cell type to count and "
                "enlarge. [[Strength Threshold]] sets the percentile. "
                "[[Selected Cell Type Point Size]] sets how much larger that "
                "cell type's points are drawn."
            ),
            ui.row(
                ui.column(
                    4,
                    celltype_select("tt_celltype", celltypes),
                ),
                ui.column(
                    4,
                    ui.input_slider(
                        "tt_percentile",
                        "Strength Threshold (percentile)",
                        min=50,
                        max=99,
                        value=90,
                        step=1,
                    ),
                ),
                ui.column(
                    4,
                    point_size_slider("tt_point_size"),
                ),
            ),
            ui.div(
                scrollable_plot("sender_receiver_scatter_plot", *SCATTER_PX),
                (
                    scrollable_plot(
                        "strength_category_pacmap_plot", *STRENGTH_PACMAP_PX
                    )
                    if ds.has_pacmap
                    else no_pacmap
                ),
                style=PLOT_ROW_CSS,
            ),
            ui.output_data_frame("truth_table"),
            ui.hr(),
            ui.h4("Cross-component Comparison"),
            help_text(
                "Per-cell weights on one component against another, colored by "
                "cell type. The sidebar component does not apply here. Each row"
                " plots a sender or receiver weight of [[Component X]] on the x"
                " axis. Each column plots a sender or receiver weight of "
                "[[Component Y]] on the y axis. [[Cell Type]] selects the cell "
                "type to enlarge, and [[Selected Cell Type Point Size]] sets by"
                " how much."
            ),
            ui.row(
                *(
                    ui.column(
                        3,
                        ui.input_select(
                            input_id,
                            label,
                            choices=component_choices,
                            selected=str(min(default, cpd_rank())),
                        ),
                    )
                    for (input_id, label), default in zip(
                        COMPARISON_COMPONENT_INPUTS.items(),
                        ds.spec.default_components or DEFAULT_COMPARISON_COMPONENTS,
                        strict=True,
                    )
                ),
                ui.column(3, celltype_select("comparison_celltype", celltypes)),
                ui.column(3, point_size_slider("comparison_point_size")),
            ),
            scrollable_plot("component_comparison_plot", *SCATTER_GRID_PX),
        ]

    @render.plot
    @styled_figure()
    def lr_rank_curve_plot():
        ds = dataset()
        X = ds.adata
        cmp = input.component()
        highlight_raw = input.lr_highlight_mode()
        highlight: int | str = (
            int(highlight_raw) if highlight_raw.isdigit() else highlight_raw
        )
        include_neg = input.lr_include_negative()
        max_labels = int(input.lr_max_labels() or 10)

        fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="tight")
        plot_lr_rank(
            X,
            cmp,
            ax,
            highlight=highlight,
            include_negative=include_neg,
            max_labels=max_labels,
            colors=(style.ORANGE, style.BLUE),
        )
        return fig

    @render.plot
    @styled_figure()
    def distributions_plot():
        ds = dataset()
        X = ds.adata
        cmp = input.component()
        celltype_col = ds.spec.celltype_col
        view_mode = input.dist_view_mode()
        top_perc = float(input.dist_top_perc())

        if view_mode == "hist":
            nrows, ncols = celltype_grid_shape(X, celltype_col)
            fig, axes = plt.subplots(
                nrows, ncols, figsize=(4.5 * ncols, 3.2 * nrows), layout="tight"
            )
            plot_weight_histogram_grid(
                X,
                cmp,
                axes,
                celltype_col=celltype_col,
                top_perc=top_perc,
                log_y=input.dist_log_y(),
                colors=(style.SENDER, style.RECEIVER),
            )
            return fig

        fig, axes = plt.subplots(1, 2, figsize=(16, 6), layout="tight")
        for ax, role, color in zip(
            axes,
            ("sender", "receiver"),
            (style.SENDER, style.RECEIVER),
            strict=True,
        ):
            plot_weight_boxplot(X, cmp, ax, celltype_col, role, color)
        return fig

    @render.plot
    @styled_figure()
    def assoc_heatmap_plot():
        ds = dataset()
        X = ds.adata
        celltype_col = ds.spec.celltype_col
        stat = input.assoc_stat()
        top_perc = float(input.assoc_top_perc())

        fig, axes = plt.subplots(1, 2, figsize=(16, 6), layout="tight")
        scale = max(
            float(
                np.nanmax(
                    np.abs(
                        celltype_component_association(
                            X,
                            factor_type=ft,
                            celltype_col=celltype_col,
                            stat=stat,
                            top_perc=top_perc,
                        ).to_numpy()
                    )
                )
            )
            for ft in ("sender", "receiver")
        )

        for ax, ft, label in zip(
            axes, ["sender", "receiver"], ["Sender", "Receiver"], strict=True
        ):
            plot_celltype_association(
                X,
                ax,
                factor_type=ft,
                celltype_col=celltype_col,
                stat=stat,
                top_perc=top_perc,
                scale=scale,
                cbar=ft == "receiver",
            )
            ax.set_title(f"{label} Cell Type Association")
        axes[1].tick_params(axis="y", labelleft=False)
        return fig

    def role_weights(role: str, cmp: int) -> np.ndarray:
        return np.asarray(dataset().adata.obsm[ROLE_WEIGHT_KEYS[role]])[:, cmp - 1]

    def strength_threshold(weights: np.ndarray) -> float:
        return float(np.percentile(weights, input.tt_percentile()))

    @reactive.calc
    def strength_categories() -> np.ndarray:
        cmp = input.component()
        is_sender, is_receiver = (
            w >= strength_threshold(w)
            for w in (role_weights(role, cmp) for role in ROLE_WEIGHT_KEYS)
        )
        return np.select(
            [is_sender & is_receiver, is_sender, is_receiver],
            ["Both", "Sender Only", "Receiver Only"],
            "Neither",
        )

    @reactive.calc
    def selected_celltype_mask():
        ds = dataset()
        return ds.adata.obs[ds.spec.celltype_col].to_numpy() == input.tt_celltype()

    @render.data_frame
    def truth_table():
        categories = strength_categories()[selected_celltype_mask()]
        both, sender_only, receiver_only, neither = (
            int(np.sum(categories == c))
            for c in ("Both", "Sender Only", "Receiver Only", "Neither")
        )
        table = pd.DataFrame(
            {
                "": ["Strong Receiver", "Not Strong Receiver", "Total"],
                "Strong Sender": [both, sender_only, both + sender_only],
                "Not Strong Sender": [
                    receiver_only,
                    neither,
                    receiver_only + neither,
                ],
                "Total": [
                    both + receiver_only,
                    sender_only + neither,
                    len(categories),
                ],
            }
        )
        return render.DataGrid(
            table,
            styles=[
                {
                    "cols": [0],
                    "style": {
                        "background-color": "var(--shiny-datagrid-grid-header-bgcolor)",
                        "font-weight": "bold",
                    },
                }
            ],
        )

    @render.plot
    @styled_figure()
    def strength_category_pacmap_plot():
        ds = dataset()
        categories = strength_categories()
        points = np.asarray(ds.adata.obsm["PaCMAP"])
        fig, (ax, celltype_ax) = plt.subplots(1, 2, figsize=(15, 6.5), layout="tight")
        plot_categorical_scatter(ax, points, categories, STRENGTH_CATEGORY_COLORS)
        selected = np.flatnonzero(selected_celltype_mask())
        selected = selected[
            np.argsort(categories[selected] != "Neither", kind="stable")
        ]
        enlarge_points(
            ax,
            points[selected],
            [STRENGTH_CATEGORY_COLORS[c] for c in categories[selected]],
            scale=1 + input.tt_point_size() / 100,
        )
        pacmap_axes(ax)
        ax.set_title("Strength Category")
        plot_celltype_points(
            celltype_ax,
            ds.adata,
            ds.celltype_colors,
            ds.spec.celltype_col,
            points,
            selected=input.tt_celltype(),
            selected_scale=1 + input.tt_point_size() / 100,
        )
        pacmap_axes(celltype_ax)
        celltype_ax.set_title("Cell Type")
        return fig

    @render.plot
    @styled_figure()
    def sender_receiver_scatter_plot():
        cmp = input.component()
        fig, ax = plt.subplots(figsize=(8, 6.5), layout="tight")
        sender, receiver = (role_weights(role, cmp) for role in ROLE_WEIGHT_KEYS)
        plot_weight_scatter(
            ax,
            (cmp, "Sender"),
            (cmp, "Receiver"),
            selected=input.tt_celltype(),
            point_size=input.tt_point_size(),
        )
        ax.axvline(strength_threshold(sender), **THRESHOLD_LINE)
        ax.axhline(strength_threshold(receiver), **THRESHOLD_LINE)
        top = 100 - input.tt_percentile()
        label = f"Sender (vertical) and receiver\n(horizontal) top {top}% thresholds"
        ax.add_artist(
            Legend(ax, [Line2D([], [], **THRESHOLD_LINE)], [label], loc="best")
        )
        return fig

    @render.plot
    @styled_figure()
    def component_comparison_plot():
        x_cmp, y_cmp = (int(input[i]()) for i in COMPARISON_COMPONENT_INPUTS)
        width_px, height_px = SCATTER_GRID_PX
        fig, axes = plt.subplots(
            2, 2, figsize=(width_px / 100, height_px / 100), layout="tight"
        )
        for ax_row, x_role in zip(axes, ROLE_WEIGHT_KEYS, strict=True):
            for ax, y_role in zip(ax_row, ROLE_WEIGHT_KEYS, strict=True):
                plot_weight_scatter(
                    ax,
                    (x_cmp, x_role),
                    (y_cmp, y_role),
                    selected=input.comparison_celltype(),
                    point_size=input.comparison_point_size(),
                )
        for ax in axes.flat[[0, 2, 3]]:
            ax.get_legend().remove()
        return fig

    def plot_weight_scatter(
        ax: plt.Axes,
        x: tuple[int, str],
        y: tuple[int, str],
        selected: str,
        point_size: float,
    ) -> None:
        ds = dataset()
        plot_celltype_points(
            ax,
            ds.adata,
            ds.celltype_colors,
            ds.spec.celltype_col,
            np.column_stack([role_weights(role, cmp) for cmp, role in (x, y)]),
            selected=selected,
            selected_scale=1 + point_size / 100,
        )
        ax.axhline(0, color="0.2", lw=0.8, zorder=0)
        ax.axvline(0, color="0.2", lw=0.8, zorder=0)
        ax.set(xlabel=f"Cmp. {x[0]} {x[1]} Weight", ylabel=f"Cmp. {y[0]} {y[1]} Weight")

    @render.plot
    @styled_figure()
    def eigenstate_pacmap_plot():
        ds = dataset()
        X = ds.adata
        fig, axes = plt.subplots(1, 3, figsize=(19, 6.2), layout="tight")

        eigenstate = input.eigenstate()
        plot_value_pacmap(
            X,
            np.asarray(X.obsm["projections"])[:, eigenstate - 1],
            axes[0],
            f"Eigen-state {eigenstate} Projection",
            "Projection",
            input.eig_span_percentile(),
        )

        plot_celltype_pacmap(ds, axes[1])

        if ds.spec.group_col is not None and ds.spec.group_col in X.obs:
            groups = X.obs[ds.spec.group_col].astype(str).to_numpy()
            levels = np.unique(groups)
            plot_categorical_scatter(
                axes[2],
                np.asarray(X.obsm["PaCMAP"]),
                groups,
                dict(zip(levels, style.categorical_colors(len(levels)), strict=True)),
            )
            pacmap_axes(axes[2])
            axes[2].set_title(ds.spec.group_col)
        else:
            axes[2].axis("off")

        return fig

    @render.plot
    @styled_figure()
    def weight_pacmap_plot():
        ds = dataset()
        cmp = input.component()
        role = input.weight_source().capitalize()
        weights = ds.adata.obsm[ROLE_WEIGHT_KEYS[role]]
        fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), layout="tight")
        plot_value_pacmap(
            ds.adata,
            weights[:, cmp - 1],
            axes[0],
            f"Cmp. {cmp} {role} Weight",
            "Weight",
            SATURATION_PERCENTILE,
        )
        plot_celltype_pacmap(ds, axes[1])
        return fig

    @render.plot
    @styled_figure()
    def eigenstate_assoc_plot():
        ds = dataset()
        fig, ax = plt.subplots(figsize=(16, 6), layout="tight")
        plot_celltype_association(
            ds.adata,
            ax,
            factor_type="eigenstate",
            celltype_col=ds.spec.celltype_col,
            stat=input.eig_assoc_stat(),
            top_perc=float(input.eig_top_perc()),
        )
        ax.set_title("Cell Type Association with Eigen-states")
        return fig
