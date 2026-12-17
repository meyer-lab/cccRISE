"""Shared UI widgets, layout constants, and figure-scaling helpers for the Explorer."""

import functools
import re
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.legend import Legend
from matplotlib.rcsetup import cycler
from matplotlib.text import Text
from shiny import ui

from cccrise.app import style
from cccrise.app.data import LoadedDataset
from cccrise.app.plots import fit_heatmap_row, pacmap_axes, plot_celltype_points
from cccrise.app.registry import DATASETS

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
    "Both": style.PINK,
    "Neither": style.LIGHT_GREY,
    "Receiver Only": style.RECEIVER,
    "Sender Only": style.SENDER,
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
# Output sizes (px)
SCATTER_PX = (800, 650)
STRENGTH_PACMAP_PX = (1500, 650)
SCATTER_GRID_PX = (1400, 1150)
RANK_SELECTION_PX = (1400, 1050)
PACMAP_ROW_PX = (1900, 620)
EIGENSTATE_HEATMAP_PX = (450, 24, 500)  # (base width, per eigenstate, height)

# Each dataset's comparisons, by name.
DATASET_COMPARISONS: dict[str, dict[str, dict]] = {
    key: {cfg["name"]: cfg for cfg in spec.associations}
    for key, spec in DATASETS.items()
}

NO_CELLS_NOTE = (
    "the per-cell tables of this dataset were not found and could not be "
    "downloaded. Build them with `cccrise-explorer-build`."
)

PLOT_ROW_CSS = "display: flex; flex-wrap: wrap; gap: 1rem; align-items: flex-start;"


def configure_matplotlib() -> None:
    """Apply the Explorer's shared matplotlib rcParams."""
    plt.rcParams["axes.prop_cycle"] = cycler(color=style.categorical_colors(8))
    plt.rcParams.update(
        {
            "legend.fontsize": plt.rcParams["xtick.labelsize"],
            "legend.handlelength": 1.0,
            "legend.handleheight": 1.0,
            "legend.markerscale": 1.0,
        }
    )


def help_text(text: str) -> ui.HTML:
    """`ui.markdown` of `text`, with each `[[control name]]` in the code font."""
    return ui.markdown(TOOL_NAME.sub(r'<span class="tool-name">\1</span>', text))


def scrollable_plot(output_id: str, width_px: int, height_px: int) -> ui.Tag:
    """A plot output pinned to a fixed pixel size, in a horizontally scrollable wrapper."""
    return ui.div(
        ui.output_plot(output_id, width=f"{width_px}px", height=f"{height_px}px"),
        style="overflow-x: auto; max-width: 100%;",
    )


def figure_plot(output_id: str, fig: Figure) -> ui.Tag:
    """`scrollable_plot` pinned to `fig`'s own size."""
    width, height = np.ceil(fig.get_size_inches() * FIGURE_DPI).astype(int)
    return scrollable_plot(output_id, width, height)


def reset_dpi(fig: Figure) -> Figure:
    """Restore `fig` to `FIGURE_DPI` before Shiny redraws a cached figure."""
    fig.set_dpi(FIGURE_DPI)
    return fig


def factor_figure(n_panels: int, draw) -> Figure:
    """Build a row of `n_panels` factor matrices, scale fonts, and fit labels."""
    fig = plt.figure()
    axes = [fig.add_subplot(1, n_panels, i + 1) for i in range(n_panels)]
    keyed = draw(axes)
    scale_fonts(fig, scale_ticks=False)
    fit_heatmap_row(fig, axes, keyed)
    return fig


def _grow_text(text: Text, factor: float) -> None:
    text.set_fontsize(float(text.get_fontsize()) * factor)


def _scale_axis_fonts(ax: Any, scale_ticks: bool) -> None:
    """Scale title, axis labels, text annotations, and ticks on one axes."""
    _grow_text(ax.title, TITLE_SCALE)
    _grow_text(ax.xaxis.label, AXIS_LABEL_SCALE)
    _grow_text(ax.yaxis.label, AXIS_LABEL_SCALE)
    for text in ax.texts:
        _grow_text(text, TEXT_SCALE)

    tick_scale = (
        CBAR_TICK_LABEL_SCALE
        if hasattr(ax, "_colorbar")
        else (TICK_LABEL_SCALE if scale_ticks else 1.0)
    )
    for axis_name, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
        labels = axis.get_ticklabels()
        if labels:
            ax.tick_params(
                axis=axis_name,
                labelsize=float(labels[0].get_fontsize()) * tick_scale,
            )


def scale_fonts(fig: Figure, scale_ticks: bool = True) -> None:
    """Enlarge a figure's text in place, by text category (see `*_SCALE`).

    `scale_ticks=False` leaves non-colorbar tick labels at their size.
    Legends are then set to the figure's tick label size.
    """
    for text in fig.texts:
        _grow_text(text, TEXT_SCALE)
    if (suptitle := getattr(fig, "_suptitle", None)) is not None:
        _grow_text(suptitle, TITLE_SCALE)

    # Inset axes (e.g. a colorbar via `ax.inset_axes`) aren't in `fig.axes`.
    all_axes = [*fig.axes, *(child for ax in fig.axes for child in ax.child_axes)]
    for ax in all_axes:
        _scale_axis_fonts(ax, scale_ticks)

    legend_size = figure_tick_size(fig)
    for legend in figure_legends(fig, all_axes):
        for text in [*legend.get_texts(), legend.get_title()]:
            text.set_fontsize(legend_size)


def figure_legends(fig: Figure, all_axes) -> list[Legend]:
    """Every legend of `fig`: its own, its axes', and those added as artists."""
    legends = list(fig.legends)
    for ax in all_axes:
        if (legend := ax.get_legend()) is not None:
            legends.append(legend)
        legends.extend(a for a in ax.artists if isinstance(a, Legend))
    return legends


def figure_tick_size(fig: Figure) -> float:
    """Current font size (pt) of the figure's non-colorbar tick labels."""
    for ax in fig.axes:
        if hasattr(ax, "_colorbar"):
            continue
        for axis in (ax.xaxis, ax.yaxis):
            labels = axis.get_ticklabels()
            if labels:
                return float(labels[0].get_fontsize())
    return FontProperties(size=plt.rcParams["xtick.labelsize"]).get_size_in_points()


def place_legends(fig: Figure) -> None:
    """Position outside legends below their axes, and make room for them."""
    for ax in fig.axes:
        legend = ax.get_legend()
        if legend is None:
            continue
        if getattr(legend, "_bbox_to_anchor", None) is not None:
            legend.set_loc("upper center")
            legend.set_bbox_to_anchor((0.5, -0.15), transform=ax.transAxes)
    if (engine := fig.get_layout_engine()) is not None:
        engine.execute(fig)


def styled_figure(scale_ticks: bool = True):
    """Wrap a plot function to enlarge its text and position outside legends."""

    def decorator(render_fn):
        @functools.wraps(render_fn)
        def wrapped(*args, **kwargs):
            fig = render_fn(*args, **kwargs)
            if fig is not None:
                scale_fonts(fig, scale_ticks=scale_ticks)
                place_legends(fig)
            return fig

        return wrapped

    return decorator


def mark_selected_rank(ax: plt.Axes, rank: int) -> None:
    """Mark the loaded fit's `rank` with a dashed vertical line."""
    ax.axvline(
        rank, color="0.2", ls="--", lw=1.2, label=f"Selected rank ({rank})", zorder=4
    )


def _auto_strip_colors(obs: Any, col: str) -> dict[str, str]:
    levels = sorted(
        obs[col].dropna().astype(str).unique()  # ty: ignore[missing-argument]
    )
    return dict(zip(levels, style.categorical_colors(len(levels)), strict=True))


def condition_strips(ds: LoadedDataset) -> dict:
    """Color strips for `ds`'s condition factor matrix: those configured on
    `ds`, or one strip for `ds.spec.group_col` if it has one."""
    if ds.spec.condition_strips is not None:
        resolved: dict[str, tuple[str, dict[str, str]]] = {}
        for col, (title, colors) in ds.spec.condition_strips.items():
            if colors is not None:
                resolved[col] = (title, dict(colors))
            elif col in ds.adata.obs:
                resolved[col] = (title, _auto_strip_colors(ds.adata.obs, col))
        return resolved
    group_col = ds.spec.group_col
    if group_col is None or group_col not in ds.adata.obs:
        return {}
    return {group_col: (group_col, _auto_strip_colors(ds.adata.obs, group_col))}


def plot_celltype_pacmap(ds: LoadedDataset, ax: plt.Axes) -> None:
    """The cell-type PaCMAP of `ds` on `ax`."""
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
        "Selected Cell Type Point Size (% larger)",
        min=0,
        max=300,
        value=0,
        step=25,
    )


def top_perc_slider(input_id: str) -> ui.Tag:
    return ui.input_slider(
        input_id,
        "Top Cell % Threshold",
        min=1,
        max=50,
        value=10,
        step=1,
    )
