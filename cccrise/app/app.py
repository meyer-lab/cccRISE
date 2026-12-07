"""Shiny app to explore CCC-RISE fits.

Run it with `cccrise-explorer [--config DATASETS.yaml]`. While developing, run
    [CCCRISE_EXPLORER_DATASETS=DATASETS.yaml] shiny run --reload cccrise/app/app.py
"""

import functools
import re
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.rcsetup import cycler
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator
from shiny import App, reactive, render, ui

from cccrise.anova import run_saved_factors_anova
from cccrise.app import colors
from cccrise.app.data import (
    DATASETS,
    LoadedDataset,
    condition_groups,
    load_dataset,
    load_factors,
    load_rank_selection,
    read_depth_corrected,
)
from cccrise.app.plots import (
    SATURATION_PERCENTILE,
    celltype_grid_shape,
    dominant_order,
    enlarge_points,
    factor_colorbar,
    fit_heatmap_row,
    ordered_levels,
    pacmap_axes,
    plot_association_effect_sizes,
    plot_categorical_scatter,
    plot_category_component_weights,
    plot_celltype_association,
    plot_celltype_points,
    plot_collinearity_median_bands,
    plot_condition_factor,
    plot_cpd_fit_r2x,
    plot_cpd_imputation_r2x,
    plot_factor_panel,
    plot_lr_rank,
    plot_minima_table,
    plot_rise_rank,
    plot_value_pacmap,
    plot_weight_boxplot,
    plot_weight_histogram_grid,
)
from cccrise.utils import celltype_component_association

DATASET_CHOICES = {key: spec.label for key, spec in DATASETS.items()}

LR_HIGHLIGHT_CHOICES = {
    "5": "Top 5 Pairs",
    "10": "Top 10 Pairs",
    "15": "Top 15 Pairs",
    "tukey": "Tukey Outliers (Q3 + 1.5*IQR)",
    "q3": "Above Q3 (75th Percentile)",
}

# Statistics offered by `celltype_component_association`.
ASSOC_STAT_CHOICES = {
    "mean": "Mean Cell Loading",
    "effect_size": "Cohen's d vs Other Cells",
    "enrichment": "log2 Enrichment",
    "pct_top": "% in Top Percentile",
}
# Association stats that depend on the Top Cell % Threshold.
TOP_PERC_STATS = ("enrichment", "pct_top")

# Multipliers applied to every plot's text by `scale_fonts`, relative to the
# sizes the shared plotting functions set for the paper figures.
TITLE_SCALE = 1.3
AXIS_LABEL_SCALE = 1.3
TICK_LABEL_SCALE = 1.15
CBAR_TICK_LABEL_SCALE = 1.3
TEXT_SCALE = 1.15

# Pixels per inch of the figures `figure_plot` sizes outputs to (Shiny draws at
# matplotlib's default figure dpi, scaled for high-density screens).
FIGURE_DPI = plt.rcParams["figure.dpi"]

# Section headers at 1.5x Bootstrap's h4 (1.5rem) and h6 (1rem), and control
# names in help text (`help_text`) in the system's code font.
APP_CSS = (
    "h4 { font-size: 2.25rem; } h6 { font-size: 1.5rem; } "
    ".tool-name { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, "
    "'Liberation Mono', monospace; font-size: 0.95em; }"
)
#: A control's name in help text, written [[Name]]
TOOL_NAME = re.compile(r"\[\[(.+?)\]\]")

# "Neither" is usually the majority category, so it's muted rather than drawn
# from the same accented palette as the other three.
STRENGTH_CATEGORY_COLORS = {
    "Both": colors.PINK,
    "Neither": colors.LIGHT_GREY,
    "Receiver Only": colors.RECEIVER,
    "Sender Only": colors.SENDER,
}

# Cross-component Comparison's component selects (x and y axes), and their
# defaults for a dataset that sets none.
COMPARISON_COMPONENT_INPUTS = {
    "comparison_x_cmp": "Component X (x axis)",
    "comparison_y_cmp": "Component Y (y axis)",
}
DEFAULT_COMPARISON_COMPONENTS = (1, 2)
ROLE_WEIGHT_KEYS = {"Sender": "sc_B", "Receiver": "rc_C"}
# Dashed strength threshold lines on the sender vs. receiver scatter.
THRESHOLD_LINE: dict[str, Any] = {"color": "0.3", "ls": "--", "lw": 1.0}
# Output sizes (px): the sender vs. receiver scatter and strength category
# PaCMAP side by side, the 2x2 component comparison grid, and the row of
# three PaCMAP embeddings.
SCATTER_PX = (800, 650)
STRENGTH_PACMAP_PX = (1500, 650)
SCATTER_GRID_PX = (1400, 1150)
# The 2x2 grid of rank-selection panels
RANK_SELECTION_PX = (1400, 1050)
PACMAP_ROW_PX = (1900, 620)
# The eigenstate association heatmap: fixed room for its labels and colorbar,
# plus room per eigenstate so its column ticks never collide.
EIGENSTATE_HEATMAP_PX = (450, 24, 500)  # (base width, per eigenstate, height)

# Plots that don't set their own colors draw from the shared palette.
plt.rcParams["axes.prop_cycle"] = cycler(color=colors.categorical_colors(8))

# `figures/common.py` sizes legend handles for 6 pt print figures, and handles
# are fixed at legend creation (`scale_fonts` only enlarges the text), so build
# legends at on-screen size with square color boxes instead.
plt.rcParams.update(
    {
        "legend.fontsize": plt.rcParams["xtick.labelsize"],
        "legend.handlelength": 1.0,
        "legend.handleheight": 1.0,
        "legend.markerscale": 1.0,
    }
)

# Each dataset's comparisons, by name.
DATASET_COMPARISONS: dict[str, dict[str, dict]] = {
    key: {cfg["name"]: cfg for cfg in spec.associations}
    for key, spec in DATASETS.items()
}

NO_CELLS_NOTE = (
    "the per-cell tables of this dataset were not found and could not be "
    "downloaded. Build them with `cccrise-explorer-build`."
)

# Flex row whose plots sit side by side, wrapping when the window narrows.
PLOT_ROW_CSS = "display: flex; flex-wrap: wrap; gap: 1rem; align-items: flex-start;"


def help_text(text: str) -> ui.HTML:
    """`ui.markdown` of `text`, with each `[[control name]]` in the code font."""
    return ui.markdown(TOOL_NAME.sub(r'<span class="tool-name">\1</span>', text))


def scrollable_plot(output_id: str, width_px: int, height_px: int) -> ui.Tag:
    """A plot output pinned to a fixed pixel size, in a horizontally
    scrollable wrapper.

    `ui.output_plot` defaults to a responsive (percentage) width, which
    combined with a fixed pixel height stretches or squashes a
    fixed-aspect-ratio matplotlib figure as its container narrows (e.g. the
    sidebar being toggled) -- heatmap rows compress until their labels
    overlap, or the whole panel shrinks past legibility. Fixing both
    dimensions keeps every panel at a legible, undistorted size regardless
    of viewport width; a narrower window scrolls instead of squishing.
    """
    return ui.div(
        ui.output_plot(output_id, width=f"{width_px}px", height=f"{height_px}px"),
        style="overflow-x: auto; max-width: 100%;",
    )


def figure_plot(output_id: str, fig: Figure) -> ui.Tag:
    """`scrollable_plot` pinned to `fig`'s own size, for figures sized to
    their contents (e.g. `factor_figure`'s); its `render.plot` returns `fig`,
    which Shiny then draws at that same size."""
    width, height = np.ceil(fig.get_size_inches() * FIGURE_DPI).astype(int)
    return scrollable_plot(output_id, width, height)


def reset_dpi(fig: Figure) -> Figure:
    """`fig` at `FIGURE_DPI` again: Shiny raises a figure's dpi to the
    screen's pixel density as it draws it, and then sizes it by that dpi, so a
    figure drawn again (from a calc) would shrink in inches, crowding its
    text."""
    fig.set_dpi(FIGURE_DPI)
    return fig


def factor_figure(n_panels: int, draw) -> Figure:
    """A row of `n_panels` factor matrices: `draw(axes)` draws them,
    returning the axes whose legend is a condition strip key; the fonts are
    then enlarged (`scale_fonts`) and the row sized to fit every label
    (`fit_heatmap_row`)."""
    fig = plt.figure()
    axes = [fig.add_subplot(1, n_panels, i + 1) for i in range(n_panels)]
    keyed = draw(axes)
    scale_fonts(fig, scale_ticks=False)
    fit_heatmap_row(fig, axes, keyed)
    return fig


def scale_fonts(fig: Figure, scale_ticks: bool = True) -> None:
    """Enlarge a figure's text in place, by text category (see `*_SCALE`).
    `scale_ticks=False` leaves non-colorbar tick labels at their size.
    Legends are then set to the figure's tick label size."""

    def grow(text: Text, factor: float) -> None:
        text.set_fontsize(float(text.get_fontsize()) * factor)

    for text in fig.texts:
        grow(text, TEXT_SCALE)
    if (suptitle := getattr(fig, "_suptitle", None)) is not None:
        grow(suptitle, TITLE_SCALE)

    # Inset axes (e.g. a colorbar via `ax.inset_axes`) aren't in `fig.axes`.
    all_axes = [*fig.axes, *(child for ax in fig.axes for child in ax.child_axes)]
    for ax in all_axes:
        grow(ax.title, TITLE_SCALE)
        grow(ax.xaxis.label, AXIS_LABEL_SCALE)
        grow(ax.yaxis.label, AXIS_LABEL_SCALE)
        for text in ax.texts:
            grow(text, TEXT_SCALE)

        if hasattr(ax, "_colorbar"):
            tick_scale = CBAR_TICK_LABEL_SCALE
        else:
            tick_scale = TICK_LABEL_SCALE if scale_ticks else 1.0
        for axis_name, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
            labels = axis.get_ticklabels()
            if labels:
                ax.tick_params(
                    axis=axis_name,
                    labelsize=float(labels[0].get_fontsize()) * tick_scale,
                )

    legend_size = figure_tick_size(fig)
    for legend in figure_legends(fig, all_axes):
        for text in [*legend.get_texts(), legend.get_title()]:
            text.set_fontsize(legend_size)


def figure_legends(fig: Figure, all_axes) -> list[Legend]:
    """Every legend of `fig`: its own, its axes', and those added to axes as
    artists (an axes' second legend)."""
    legends = [*fig.legends, *(ax.get_legend() for ax in all_axes)]
    legends += [a for ax in all_axes for a in ax.artists if isinstance(a, Legend)]
    return [legend for legend in legends if legend is not None]


def figure_tick_size(fig: Figure) -> float:
    """Size of the first visible non-colorbar tick label, else the scaled
    default (PaCMAPs hide their ticks)."""
    for ax in fig.axes:
        if hasattr(ax, "_colorbar") or not ax.get_visible():
            continue
        for axis in (ax.xaxis, ax.yaxis):
            if labels := axis.get_ticklabels():
                return float(labels[0].get_fontsize())
    default = FontProperties(size=plt.rcParams["xtick.labelsize"])
    return default.get_size_in_points() * TICK_LABEL_SCALE


def place_legends(fig: Figure) -> None:
    """Move in-axes legends to matplotlib's least-overlapping spot ("best").
    Legends already anchored elsewhere (e.g. beside a heatmap or a per-cell
    scatter) are left alone."""
    for ax in fig.axes:
        legend = ax.get_legend()
        if legend is None or getattr(legend, "_bbox_to_anchor", None) is not None:
            continue
        legend.set_loc("best")


def styled_figure(scale_ticks: bool = True):
    """Decorator applying `scale_fonts` and `place_legends` to the figure a
    render function returns."""

    def decorator(render_fn):
        @functools.wraps(render_fn)
        def wrapper():
            fig = render_fn()
            if fig is not None:
                scale_fonts(fig, scale_ticks=scale_ticks)
                place_legends(fig)
            return fig

        return wrapper

    return decorator


def mark_selected_rank(ax: plt.Axes, rank: int) -> None:
    """Dashed vertical line at the rank the loaded factors were fit at."""
    ax.axvline(
        rank, color="black", ls="--", lw=1.2, zorder=0, label=f"Loaded rank ({rank})"
    )


def condition_strips(ds: LoadedDataset) -> dict:
    """`ds`'s condition strips (`DatasetSpec.strips`), a strip without set
    colors given categorical ones over its levels in `ordered_levels` order."""
    groups = condition_groups(ds, ds.spec.strips)
    strips = {}
    for column, (title, level_colors) in ds.spec.strips.items():
        if level_colors is None:
            levels = [] if groups is None else ordered_levels(groups[column].dropna())
            level_colors = dict(
                zip(levels, colors.categorical_colors(len(levels)), strict=True)
            )
        strips[column] = (title, level_colors)
    return strips


def plot_celltype_pacmap(ds: LoadedDataset, ax: plt.Axes) -> None:
    plot_celltype_points(
        ax,
        ds.adata,
        ds.celltype_colors,
        ds.spec.celltype_col,
        np.asarray(ds.adata.obsm["PaCMAP"]),
    )
    pacmap_axes(ax)
    ax.set_title("Cell Type")


def celltype_select(input_id: str, celltypes: list[str]) -> ui.Tag:
    return ui.input_select(input_id, "Cell Type", choices=celltypes)


def point_size_slider(input_id: str) -> ui.Tag:
    return ui.input_slider(
        input_id,
        "Selected Cell Type Point Size (% increase)",
        min=100,
        max=300,
        value=250,
        step=10,
    )


def top_perc_slider(input_id: str) -> ui.Tag:
    return ui.input_slider(
        input_id, "Top Cell % Threshold", min=1, max=50, value=10, step=1
    )


app_ui = ui.page_sidebar(
    ui.sidebar(
        ui.input_select("dataset", "Dataset", choices=DATASET_CHOICES),
        ui.input_slider("component", "CPD Component", min=1, max=1, value=1, step=1),
        ui.output_ui("projections_notice"),
        width=300,
    ),
    ui.tags.style(APP_CSS),
    ui.navset_tab(
        ui.nav_panel(
            "Rank Selection",
            ui.output_ui("rank_selection_body"),
        ),
        ui.nav_panel(
            "RISE Factors",
            help_text(
                "Heatmaps of the RISE condition (A) and gene (C) factors. Each "
                "component is divided by its largest absolute loading. "
                "Conditions are grouped by the color strips, then ordered by "
                "their most heavily loaded component. [[Genes Shown]] sets how many genes appear. The panel keeps the genes "
                "with the largest absolute loading on any component."
            ),
            ui.input_slider(
                "n_genes", "Genes Shown", min=10, max=200, value=50, step=5
            ),
            ui.output_ui("rise_factor_ui"),
        ),
        ui.nav_panel(
            "CPD Factors",
            help_text(
                "Heatmaps of the CPD condition (A), sender eigen-state (B), "
                "receiver eigen-state (C), and ligand–receptor (LR) pair (D) "
                "factors. Each component is divided by its largest absolute "
                "loading. Conditions are grouped by the color strips, then "
                "ordered by their most heavily loaded component. [[LR Factor "
                "Trim Threshold]] hides LR pairs whose largest absolute loading"
                " does not exceed it."
            ),
            ui.input_slider(
                "lr_weight",
                "LR Factor Trim Threshold (min |loading|)",
                min=0.02,
                max=0.3,
                value=0.06,
                step=0.01,
            ),
            ui.output_ui("factor_ui"),
        ),
        ui.nav_panel(
            "Component Explorer",
            ui.output_ui("explorer_body"),
        ),
        ui.nav_panel(
            "Summary Tables",
            ui.output_ui("summary_tables_body"),
        ),
    ),
    title="CCC-RISE Explorer",
)


def server(input, output, session):
    @reactive.calc
    def dataset():
        return load_dataset(input.dataset())

    @reactive.calc
    def cpd_rank():
        return int(dataset().adata.uns["A"].shape[1])

    @reactive.effect
    @reactive.event(cpd_rank)
    def _sync_component_slider():
        # Gated on cpd_rank (only changes when the dataset does) rather than
        # running on every component-slider tick: re-issuing update_slider
        # on each tick raced with the slider's own client-side updates while
        # dragging, producing the reported jumping between low and high
        # values near the top of the range.
        rank = cpd_rank()
        with reactive.isolate():
            current = input.component()
        ui.update_slider(
            "component",
            max=rank,
            value=min(current, rank) if current else 1,
        )

    @render.ui
    def projections_notice():
        if not dataset().has_projections:
            return ui.markdown(
                f"Per-cell data are unavailable: {NO_CELLS_NOTE} "
                "Per-cell views are hidden."
            )
        return None

    # ------------------------------------------------------------------
    # Rank Selection
    # ------------------------------------------------------------------
    @reactive.calc
    def rise_rank():
        return int(dataset().adata.uns["B"].shape[0])

    @render.ui
    def rank_selection_body():
        sweeps = load_rank_selection(input.dataset())
        if sweeps.rise is None and sweeps.cpd is None:
            return ui.markdown(
                "This dataset has no rank-selection sweeps. Run "
                "`cccrise-riserank` and `cccrise-cpdrank`, then set the "
                "dataset's `rise_rank_file` and `cpd_rank_file` to their output."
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
        sweeps = load_rank_selection(input.dataset())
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

    # ------------------------------------------------------------------
    # Factor matrices (RISE and CPD), sized to fit their labels
    # ------------------------------------------------------------------
    def condition_panel(ax: plt.Axes, loadings, xlabel: str) -> None:
        """The loaded fit's condition factor `loadings` (rows in the factors
        file's condition order) on `ax`, grouped by the dataset's strips."""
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

    # Each factor figure is built once per input change, in a calc: its size,
    # known only once built, sets its output's size (`figure_plot`), and the
    # plot then returns it.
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
        factors = load_factors(input.dataset())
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
        factors = load_factors(input.dataset())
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
            kept = kept[dominant_order(D[kept])]
            image = plot_factor_panel(
                axes[3], D[kept], names[kept], "Ligand–Receptor Factor (D)", xlabel
            )
            factor_colorbar(axes[3], image)
            return [axes[0]]

        return factor_figure(4, draw)

    # ------------------------------------------------------------------
    # Component Explorer: condition associations, LR pairs, and per-cell
    # views, all keyed on the sidebar's dataset/component selections
    # ------------------------------------------------------------------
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
            emphasis_color=colors.HIGHLIGHT,
            muted_color=colors.MUTED,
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
            palette=colors.categorical_colors(8),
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
            "_PaCMAP coordinates are unavailable. Fit with `cccrise-run` "
            "without `--no-embedding`, then run `cccrise-explorer-build`._"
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
            colors=(colors.ORANGE, colors.BLUE),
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
                colors=(colors.SENDER, colors.RECEIVER),
            )
            return fig

        else:
            fig, axes = plt.subplots(1, 2, figsize=(16, 6), layout="tight")
            for ax, role, color in zip(
                axes,
                ("sender", "receiver"),
                (colors.SENDER, colors.RECEIVER),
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
        # Both panels share rows and a color scale: label rows once, on the left
        axes[1].tick_params(axis="y", labelleft=False)
        return fig

    # ------------------------------------------------------------------
    # Sender/receiver classification and component comparison
    # ------------------------------------------------------------------
    def role_weights(role: str, cmp: int) -> np.ndarray:
        return np.asarray(dataset().adata.obsm[ROLE_WEIGHT_KEYS[role]])[:, cmp - 1]

    def strength_threshold(weights: np.ndarray) -> float:
        return float(np.percentile(weights, input.tt_percentile()))

    @reactive.calc
    def strength_categories() -> np.ndarray:
        """Each cell's strength category for the selected component."""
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
        # Style the row labels like the header row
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
        # Strong senders/receivers drawn last, over the "Neither" majority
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
        # Second legend, beside the cell type one `plot_weight_scatter` drew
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
        # One shared cell type legend, on the top-right panel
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
        """Cells' (component, role) weights against each other, colored by
        cell type, the `selected` cell type's points enlarged by `point_size`
        percent (in diameter)."""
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

    # ------------------------------------------------------------------
    # PaCMAP embeddings and eigenstate associations
    # ------------------------------------------------------------------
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
                dict(zip(levels, colors.categorical_colors(len(levels)), strict=True)),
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

    # ------------------------------------------------------------------
    # Summary Tables
    # ------------------------------------------------------------------
    @render.ui
    def summary_tables_body():
        if not dataset().has_projections:
            return ui.markdown(f"Summary tables are unavailable: {NO_CELLS_NOTE}")
        return ui.TagList(
            ui.markdown("#### Cell Type Loadings Summary"),
            help_text(
                "The mean sender and receiver loading of each cell type on the "
                "selected component. The '% of Cells in Top' columns give the "
                "percent of each cell type in the top percentile over all "
                "cells. [[Top Cell % Threshold]] sets that percentile."
            ),
            top_perc_slider("summary_top_perc"),
            ui.output_data_frame("celltype_summary_table"),
            ui.hr(),
            ui.markdown("#### Ranked Ligand–Receptor Pairs"),
            ui.markdown(
                "The loading of every LR pair on the selected component, "
                "ranked from highest to lowest."
            ),
            ui.output_data_frame("lr_ranked_table"),
        )

    @render.data_frame
    def celltype_summary_table():
        ds = dataset()
        X = ds.adata
        cmp = input.component()
        celltype_col = ds.spec.celltype_col
        top_perc = float(input.summary_top_perc())

        stat_labels = {
            "mean": "Mean Loading",
            "pct_top": f"% of Cells in Top {top_perc:g}%",
        }
        summary = pd.concat(
            {
                f"{factor_type.capitalize()} {stat_labels[stat]}": celltype_component_association(
                    X,
                    factor_type=factor_type,
                    celltype_col=celltype_col,
                    stat=stat,
                    top_perc=top_perc,
                )[cmp]
                for factor_type in ("sender", "receiver")
                for stat in ("mean", "pct_top")
            },
            axis=1,
        )
        summary = summary.reset_index().rename(columns={"index": "Cell Type"})
        summary = summary.round(4)
        return render.DataGrid(summary)

    @render.data_frame
    def lr_ranked_table():
        ds = dataset()
        X = ds.adata
        cmp = input.component()
        weights = np.asarray(X.uns["D"], dtype=float)[:, cmp - 1]
        names = np.asarray(X.uns["lr_pairs"]).astype(str)
        order = np.argsort(-weights)
        ranked = pd.DataFrame(
            {
                "Rank": np.arange(1, weights.size + 1),
                "LR Pair": names[order],
                "Loading": weights[order].round(4),
            }
        )
        return render.DataGrid(ranked)


app = App(app_ui, server)
