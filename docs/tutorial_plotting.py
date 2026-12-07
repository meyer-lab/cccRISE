"""Plotting functions for the tutorial.

These functions copy the paper's and the Explorer's figure functions. The
tutorial keeps its own copies so that each can change separately.
`tutorial.rst` imports them from here.
"""

from collections.abc import Sequence
from typing import Any, cast

import anndata
import numpy as np
import pandas as pd
import seaborn as sns
import tutorial_style as style
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.typing import LegendLocType

from cccrise.anova import get_sample_to_group, prepare_group_labels
from cccrise.utils import (
    celltype_component_association,
    correct_conditions,
)


def subplots(ncols: int = 1, shape: str = "square", colorbars: bool = False, **kwargs):
    """Make a figure of `ncols` axes side by side.

    Each axes has the paper's print size for `shape`, as listed in
    `style.AXIS_SIZE`, and constrained layout arranges them. Pass
    `colorbars=True` to leave room beside each axes for an `inset_colorbar`,
    which the layout does not account for. Other keyword arguments go to
    `plt.subplots` (e.g., `width_ratios`).
    """
    width, height = style.AXIS_SIZE[shape]
    margin_x, margin_y = style.AXIS_MARGIN
    if colorbars:
        margin_x += style.COLORBAR_ROOM
    fig, axes = plt.subplots(
        1,
        ncols,
        figsize=(ncols * (width + margin_x), height + margin_y),
        layout="constrained",
        **kwargs,
    )
    if colorbars:
        fig.get_layout_engine().set(wspace=style.COLORBAR_WSPACE)
    return fig, axes


def inset_colorbar(ax: plt.Axes, mappable, label: str) -> None:
    """Add a colorbar just right of `ax`, as tall as its box.

    The colorbar sits outside the layout, so axes with and without one keep
    the same size.
    """
    plt.colorbar(mappable, cax=ax.inset_axes((1.04, 0.0, 0.05, 1.0)), label=label)


def centered_legend(
    ax: plt.Axes, handles=None, above: bool = True, ncol=None, **kwargs
):
    """Add a frameless legend centered above or below `ax`.

    The entries sit in one row unless `ncol` is given.
    """
    handles = handles if handles is not None else ax.get_legend_handles_labels()[0]
    ax.legend(
        handles=handles,
        loc="lower center" if above else "upper center",
        bbox_to_anchor=(0.5, 1.02) if above else (0.5, -0.3),
        ncol=ncol or len(handles),
        frameon=False,
        columnspacing=1.0,
        **kwargs,
    )


def production_fits(sweep: pd.DataFrame) -> pd.DataFrame:
    """Select the production fit (start 0) at each rank of a `start_sweep` table."""
    return sweep[sweep["Start"] == 0]


#: Percentile of |value| at which the color scale of `plot_value_scatter`
#: saturates.
SATURATION_PERCENTILE = 99


def plot_value_scatter(
    ax, x, y, values, saturation_percentile: float = SATURATION_PERCENTILE
):
    """Plot cells colored by `values` on the diverging scale.

    The color scale saturates at `saturation_percentile` of |values|. The
    largest magnitudes are drawn on top.
    """
    vmax = float(np.percentile(np.abs(values), saturation_percentile))
    order = np.argsort(np.abs(values))
    return ax.scatter(
        x[order],
        y[order],
        c=values[order],
        cmap=style.CMAPS["diverging"],
        vmin=-vmax,
        vmax=vmax,
        s=style.POINT_SIZE_CELL,
        linewidths=0,
        rasterized=True,
    )


SIG_ALPHA = 0.05


#: Seed for the jitter of every `stripplot`.
JITTER_SEED = 0


RANK_LINE: dict[str, Any] = {
    "color": style.COLORS["reference"],
    "linestyle": style.LINE_STYLE_REFERENCE,
    "linewidth": style.LINE_WIDTH_THIN,
}


def stripplot(**kwargs):
    """Draw `sns.stripplot` with its jitter seeded by `JITTER_SEED`.

    Seeding makes each build draw the same points. Seaborn jitters from
    NumPy's global random state, which this function restores afterwards.
    """
    state = np.random.get_state()
    np.random.seed(JITTER_SEED)
    try:
        return sns.stripplot(**kwargs)
    finally:
        np.random.set_state(state)


def mark_rank(ax: plt.Axes, rank: int | None, top: float = 1) -> None:
    """Draw a vertical reference line at the selected `rank`.

    The line runs up to `top`, an axes fraction, to leave room for a legend
    above it.
    """
    if rank is not None:
        ax.axvline(rank, ymax=top, zorder=0, **RANK_LINE)


def reference_line(
    ax: plt.Axes,
    value: float,
    horizontal: bool = True,
    linestyle: str = style.LINE_STYLE_REFERENCE,
    label: str | None = None,
):
    """Draw a null, chance, or threshold line in the shared reference style."""
    return (ax.axhline if horizontal else ax.axvline)(
        value,
        color=style.COLORS["reference"],
        linestyle=linestyle,
        linewidth=style.LINE_WIDTH_THIN,
        label=label,
    )


def plot_rise_rank(sweep: pd.DataFrame, ax: plt.Axes, rank: int | None = None):
    """Plot R²X against RISE rank from a bi-cross-validation (BiCV) sweep.

    `sweep` is the table from `bicv` or `cccrise-riserank`. The panel shows
    three lines: the R²X of the fit to all data, and the BiCV R²X of the
    training block and of the held-out block. The BiCV lines show the
    mean +/- SD over repeats. Held-out R²X peaks or plateaus near the rank
    that generalizes to unseen cells and genes. Returns the three lines.
    """
    full = sweep[sweep["Metric"] == "Fit R2X"].groupby("Rank")["R2X"].mean()
    lines = ax.plot(full.index, full, color=style.COLORS["fit_full"], label="Fit")
    repeats = sweep[sweep["Metric"] == "BiCV R2X"].groupby("Rank")
    for column, label, color in (
        ("Train Block R2X", "BiCV train", style.COLORS["fit"]),
        ("R2X", "BiCV test", style.COLORS["heldout"]),
    ):
        mean, sd = repeats[column].mean(), repeats[column].std().fillna(0)
        lines.append(plot_mean_sd(ax, mean.index, mean, sd, color, label))
    mark_rank(ax, rank)
    ax.set_xlabel("RISE rank")
    ax.set_ylabel("R²X")
    centered_legend(ax, lines)
    return lines


def plot_mean_sd(ax: plt.Axes, x, mean, sd, color: str, label: str, **kwargs):
    """Plot `mean` against `x` with a band of +/- `sd`. Return the mean line."""
    return plot_band(ax, x, mean, mean - sd, mean + sd, color, label, **kwargs)


def plot_band(ax: plt.Axes, x, center, lower, upper, color: str, label: str, **kwargs):
    """Plot `center` against `x` with a shaded band from `lower` to `upper`.

    Thin lines outline the band. Keyword arguments go to the center line,
    which is returned.
    """
    (line,) = ax.plot(x, center, color=color, label=label, **kwargs)
    for bound in (lower, upper):
        ax.plot(x, bound, color=color, linewidth=style.LINE_WIDTH_THIN)
        ax.fill_between(x, center, bound, color=color, alpha=0.25, lw=0)
    return line


def plot_cpd_fit_r2x(
    sweep: pd.DataFrame,
    ax: plt.Axes,
    rank: int | None = None,
    color: str = style.COLORS["fit"],
    marker: str | None = "o",
):
    """Plot the R²X of the CPD fit against CPD rank.

    `sweep` holds one fit per rank, e.g., `production_fits` of a
    `start_sweep` table.
    """
    ax.plot(sweep["Rank"], sweep["FitR2X"], marker=marker, color=color, label="Fit")
    mark_rank(ax, rank)
    rank_axis(ax, sweep["Rank"])
    ax.set_ylabel("Fit R²X")


#: Color and label of starts that reach (True) or miss (False) their rank's
#: most common solution
SOLUTION_COLORS = {True: style.CATEGORICAL[0], False: style.COLORS["muted"]}


SOLUTION_LABELS = {True: "Most common solution", False: "Other solutions"}


COLLINEARITY_BOX_COLOR = "0.9"


def rank_axis(ax: plt.Axes, ranks) -> None:
    ranks = np.asarray(ranks)
    ax.set_xticks(ranks[ranks % 2 == 1] if ranks.max() > 10 else ranks)
    ax.set_xlim(0.4, ranks.max() + 0.6)
    ax.set_xlabel("CPD rank")


def plot_start_boxes(
    ax: plt.Axes,
    sweep: pd.DataFrame,
    column: str,
    minima: pd.DataFrame,
    rank: int | None = None,
    wrap_key: bool = False,
    key_loc: LegendLocType | None = "lower right",
) -> None:
    """Plot `column` of a CPD start sweep as one box per rank.

    `sweep` has one row per start, with 'Rank' and 'Seed' columns. Each start
    is overlaid as a point, colored by whether it reaches its rank's most
    common solution in `minima`, the table from `distinct_minima`. Pass
    `key_loc=None` to omit the legend. Any other value draws it centered
    above the axes. `wrap_key` puts each legend word on its own line.
    """
    common_seeds = minima.query("Order == 1").set_index("Rank")["Seeds"]
    sweep = sweep.assign(
        Common=[s in common_seeds[r] for r, s in zip(sweep["Rank"], sweep["Seed"])]
    ).sort_values("Common", ascending=False, kind="stable")  # other solutions on top
    kw = {"data": sweep, "x": "Rank", "y": column, "native_scale": True, "ax": ax}
    sns.boxplot(
        **kw,
        color=COLLINEARITY_BOX_COLOR,
        width=0.7,
        showfliers=False,
        linewidth=style.LINE_WIDTH_THIN,
    )
    stripplot(
        **kw,
        hue="Common",
        hue_order=[True, False],
        palette=SOLUTION_COLORS,
        legend=False,
        jitter=0.2,
        size=1.8,
        edgecolor=style.COLORS["ink"],
        linewidth=style.LINE_WIDTH_MIN,
    )
    _collinearity_axes(ax, sweep, rank)
    if key_loc is None:
        return
    handles = [
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            markersize=style.MARKER_SIZE,
            color=SOLUTION_COLORS[c],
            label=SOLUTION_LABELS[c].replace(" ", "\n" if wrap_key else " "),
        )
        for c in (True, False)
    ]
    centered_legend(ax, handles, handlelength=0.5, handletextpad=0.3)


def _collinearity_axes(ax: plt.Axes, sweep: pd.DataFrame, rank: int | None) -> None:
    mark_rank(ax, rank)
    rank_axis(ax, np.arange(1, sweep["Rank"].max() + 1))
    ax.set_ylim(0, 1.05)


#: Outcome levels in reading order, healthy or control first. Unlisted levels
#: follow in alphabetical order.
LEVEL_ORDER = [
    "Healthy",
    "CD_uninflamed",
    "CD_inflamed",
    "control",
    "declined",
    "recovered",
    "No CLAD/Stable",
    "No CLAD/Recovered",
    "Stable/Recovered",
    "No CLAD",
    "CLAD",
    "CLAD/Declined",
    "CLAD/Stable",
    "CLAD/Died",
    "Alive",
    "Died",
    "no",
    "yes",
    "stable",
    "improved",
    "ILD",
    "Other",
    "IgG-",
    "IgG+",
    "female",
    "male",
]


def plot_association_effect_sizes(
    table: pd.DataFrame,
    ax: plt.Axes,
    highlight_component: int | None = None,
    emphasis_color: str = style.COLORS["emphasis"],
    muted_color: str = style.COLORS["muted"],
) -> None:
    """Plot the eta-squared of each CPD component for one association.

    `table` is the output of `run_saved_factors_anova`. A star marks each
    component whose adjusted p-value is below `SIG_ALPHA`. Without a 'PAdj'
    column, the raw p-value is used. Significant bars are emphasized, or only
    `highlight_component` when given.
    """
    rows = table.sort_values("Component")
    components = rows["Component"].astype(int).to_numpy()
    p_values = rows["PAdj" if "PAdj" in rows else "P"].to_numpy(dtype=float)
    significant = p_values < SIG_ALPHA
    emphasized = (
        significant
        if highlight_component is None
        else components == highlight_component
    )
    values = rows["EtaSquared"].to_numpy(dtype=float)
    x = np.arange(len(components))
    ax.bar(x, values, color=np.where(emphasized, emphasis_color, muted_color))
    for xi, value in zip(x[significant], values[significant], strict=True):
        ax.text(xi, value, "*", ha="center", va="bottom", fontweight="bold")
    ax.set_xticks(x, components)
    ax.set_xlabel("CPD component")
    ax.set_ylabel(r"$\eta^2$")
    ax.set_ylim(0, np.nanmax(values) * 1.2)
    if "Association" in rows:
        ax.set_title(str(rows["Association"].iloc[0]))


def group_loadings(
    adata: anndata.AnnData,
    component: int,
    group_column: str,
    condition_column: str,
    read_depth_correct: bool = True,
    **regrouping,
) -> pd.DataFrame:
    """Return each condition's loading on one component, with its outcome level.

    Loadings come from the condition factor (`uns["A"]`), corrected for read
    depth unless `read_depth_correct` is False. `regrouping` goes to
    `anova.prepare_group_labels`. Conditions without a level are dropped.
    """
    labels = prepare_group_labels(
        get_sample_to_group(adata, condition_column, group_column), **regrouping
    )
    loadings = correct_conditions(adata) if read_depth_correct else adata.uns["A"]
    return pd.DataFrame(
        {
            "Condition": labels.index,
            "Status": labels.to_numpy(),
            "Loading": loadings[:, component - 1],
        }
    ).dropna(subset=["Status"])


#: Display names of outcome levels in figures and the Explorer. The source
#: data keep the original labels.
LEVEL_LABELS = {
    "No CLAD/Stable": "Stable",
    "No CLAD/Recovered": "Recovered",
    "CD_uninflamed": "CD uninflamed",
    "CD_inflamed": "CD inflamed",
}


def level_label(level) -> str:
    return LEVEL_LABELS.get(str(level), str(level))


def ordered_levels(levels) -> list:
    """Sort the distinct `levels` by `LEVEL_ORDER`, then unlisted ones by name."""
    rank = {level: i for i, level in enumerate(LEVEL_ORDER)}
    return sorted(set(levels), key=lambda level: (rank.get(level, len(rank)), level))


def _join_patients(ax, points, adata, condition_column, patient_column) -> None:
    """Join the points of conditions from the same patient with a line."""
    patient = get_sample_to_group(adata, condition_column, patient_column)
    points = points.assign(Patient=patient.loc[points["Condition"]].to_numpy())
    for _, samples in points.groupby("Patient"):
        if len(samples) > 1:
            ax.plot(
                samples["x"],
                samples["Loading"],
                color=style.COLORS["reference"],
                linewidth=style.LINE_WIDTH_THIN,
                zorder=2,
            )


def plot_category_component_weights(
    adata: anndata.AnnData,
    component: int,
    group_column: str,
    ax: plt.Axes,
    xlabel: str | None = None,
    anova_df: pd.DataFrame | None = None,
    patient_column: str | None = None,
    condition_column: str = "dsco_id",
    palette: Sequence[str] = style.CATEGORICAL,
    read_depth_correct: bool = True,
    show_counts: bool = True,
    **regrouping,
) -> None:
    """Plot one component's condition loadings as a box per outcome level.

    Each condition is a jittered point. With `patient_column`, lines join the
    conditions of each patient. `regrouping` (`mapping`, `levels`,
    `control_label`, or `other_label`) goes to `anova.prepare_group_labels`.
    `anova_df` adds the component's F, adjusted p-value, and eta-squared in
    the corner. `xlabel` names the outcome axis and defaults to
    `group_column`. Pass "" for no label. `show_counts` adds each level's
    sample count to its tick label.
    """
    points = group_loadings(
        adata,
        component,
        group_column,
        condition_column,
        read_depth_correct,
        **regrouping,
    )
    levels = ordered_levels(points["Status"])
    counts = points["Status"].value_counts()
    sns.boxplot(
        data=points,
        x="Status",
        y="Loading",
        order=levels,
        hue="Status",
        hue_order=levels,
        palette=list(palette[: len(levels)]),
        legend=False,
        width=0.5,
        fliersize=0,
        linewidth=style.LINE_WIDTH_THIN,
        boxprops={"alpha": 0.8},
        ax=ax,
    )
    # Jittered by hand so patient lines can run through the exact points.
    rng = np.random.default_rng(0)
    points["x"] = points["Status"].map({level: i for i, level in enumerate(levels)})
    points["x"] += rng.uniform(-0.2, 0.2, len(points))
    ax.scatter(
        points["x"],
        points["Loading"],
        color=style.COLORS["ink"],
        s=style.POINT_SIZE,
        zorder=3,
    )
    if patient_column is not None:
        _join_patients(ax, points, adata, condition_column, patient_column)

    # Wrapped at "/" rather than rotated, so long levels stay legible.
    labels = [level_label(level).replace("/", "/\n") for level in levels]
    if show_counts:
        labels = [
            f"{t}\n(n={counts[lv]})" for t, lv in zip(labels, levels, strict=True)
        ]
    ax.set_xticks(range(len(levels)), labels)
    if len(levels) > 3:  # angled, so the labels of many groups don't collide
        ax.tick_params(axis="x", labelrotation=45)
        for label in ax.get_xticklabels():
            label.set_ha("right")
    ax.set_xlabel(group_column if xlabel is None else xlabel)
    ax.set_ylabel(f"Component {component} loading")
    ax.text(
        0.03,
        0.97,
        _anova_stats(anova_df, component),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=style.FONT_SIZE_LABEL,
    )


def _anova_stats(anova_df: pd.DataFrame | None, component: int) -> str:
    """Format one component's F, adjusted p-value, and eta-squared as text."""
    if anova_df is None:
        return ""
    row = anova_df[anova_df["Component"] == component]
    if row.empty:
        return ""
    f, padj, eta = (float(row[c].iloc[0]) for c in ("F", "PAdj", "EtaSquared"))
    return f"$F$ = {f:.2f}\n$p_{{adj}}$ = {padj:.2g}\n$\\eta^2$ = {eta:.2f}"


STRONG_CELL_PERCENTILE = 90  # the Explorer's default Strength Threshold


def plot_celltype_scatter(
    adata: anndata.AnnData,
    dataset: str,
    celltype_column: str,
    x: np.ndarray,
    y: np.ndarray,
    ax: plt.Axes,
    highlight: Sequence[str] = (),
    thresholds: bool = True,
) -> None:
    """Plot per-cell `x` against `y`, colored by `dataset`'s cell types.

    Cell types come from `obs[celltype_column]`. The most abundant types are
    drawn beneath, and the `highlight` cell types are redrawn larger on top.
    With `thresholds`, dashed lines mark the `STRONG_CELL_PERCENTILE` of each
    axis.
    """
    celltypes = adata.obs[celltype_column].astype(str).to_numpy()
    colors = style.CELL_TYPE_COLORS[dataset]
    counts = pd.Series(celltypes).value_counts()
    order = np.argsort(-counts[celltypes].to_numpy(), kind="stable")
    ax.scatter(
        x[order],
        y[order],
        c=[colors[c] for c in celltypes[order]],
        s=style.POINT_SIZE_CELL,
        linewidths=0,
        rasterized=True,
    )
    for celltype in highlight:
        is_highlight = celltypes == celltype
        ax.scatter(
            x[is_highlight],
            y[is_highlight],
            c=colors[celltype],
            s=style.POINT_SIZE_BACKGROUND,
            linewidths=0,
            rasterized=True,
        )
    if not thresholds:
        return
    for values, line in ((x, ax.axvline), (y, ax.axhline)):
        line(
            np.percentile(values, STRONG_CELL_PERCENTILE),
            color=style.COLORS["reference"],
            linestyle=style.LINE_STYLE_REFERENCE,
            linewidth=style.LINE_WIDTH_THIN,
        )


def celltype_handles(dataset: str) -> list[Patch]:
    """Make legend handles for `dataset`'s cell type colors."""
    return [
        Patch(color=color, label=celltype)
        for celltype, color in style.CELL_TYPE_COLORS[dataset].items()
    ]


def plot_factor_heatmap(ax: plt.Axes, loadings: np.ndarray, xlabel: str):
    """Plot a factor matrix as a heatmap on the diverging scale.

    Rows keep their given order. Each component is divided by its largest
    magnitude, so signs are kept. Returns the image for a shared colorbar.
    """
    image = ax.imshow(
        loadings / np.abs(loadings).max(axis=0),
        cmap=style.CMAPS["diverging"],
        vmin=-1,
        vmax=1,
        aspect="auto",
        interpolation="nearest",
    )
    ax.autoscale(False)  # so overlaid labels and leader lines can't shrink it
    components = np.arange(loadings.shape[1])
    ax.set_xticks(components, components + 1)
    ax.set_xlabel(xlabel)
    return image


def dominant_order(loadings: np.ndarray) -> np.ndarray:
    """Order rows by their largest-magnitude component, then by that magnitude."""
    dominant = np.abs(loadings).argmax(axis=1)
    value = np.abs(loadings[np.arange(len(loadings)), dominant])
    return np.lexsort((-value, dominant))


def plot_ranked_loadings(
    ax: plt.Axes,
    loadings: np.ndarray,
    n_marked: int,
    point_size: float = style.POINT_SIZE_BACKGROUND,
) -> None:
    """Plot one component's loadings against their rank, largest first.

    The result is the Explorer's S-shaped rank curve with a steep head. The
    `n_marked` largest loadings are marked.
    """
    order = np.argsort(-loadings)
    ranks = np.arange(1, len(order) + 1)
    ax.plot(ranks, loadings[order], color=style.COLORS["ink"], lw=style.LINE_WIDTH)
    reference_line(ax, 0)
    ax.scatter(
        ranks[:n_marked],
        loadings[order[:n_marked]],
        color=style.COLORS["emphasis"],
        s=point_size,
        linewidths=0,
        zorder=3,
        clip_on=False,
    )
    low, high = float(loadings.min()), float(loadings.max())
    ax.set_ylim(low - 0.05 * (high - low), high + 0.05 * (high - low))
    ax.set_xlim(0, len(order) + 1)


def plot_cpd_factor_heatmaps(
    adata: anndata.AnnData, axes, condition_col: str, lr_weight: float
) -> None:
    """Plot the condition, sender, receiver, and LR pair factors as heatmaps.

    `axes` holds one axes per factor. Condition and LR pair rows are grouped
    by their dominant component, while eigen-state rows keep their order.
    Only LR pairs whose largest |loading| exceeds `lr_weight` are shown.
    `condition_col` names the condition rows.
    """
    conditions = (
        cast(pd.DataFrame, adata.obs)
        .drop_duplicates("condition_unique_idxs")
        .set_index("condition_unique_idxs")[condition_col]
        .sort_index()
        .to_numpy()
    )
    D = np.asarray(adata.uns["D"], dtype=float)
    kept = np.abs(D).max(axis=1) > lr_weight
    rows = {
        "A": (np.asarray(adata.uns["A"], dtype=float), conditions, True),
        "B": (np.asarray(adata.uns["B"], dtype=float), None, False),
        "C": (np.asarray(adata.uns["C"], dtype=float), None, False),
        "D": (D[kept], np.asarray(adata.uns["lr_pairs"])[kept], True),
    }
    for ax, (loadings, names, ordered) in zip(axes, rows.values(), strict=True):
        order = dominant_order(loadings) if ordered else np.arange(len(loadings))
        image = plot_factor_heatmap(ax, loadings[order], "CPD component")
        names = np.arange(1, len(loadings) + 1) if names is None else names[order]
        ax.set_yticks(range(len(names)), names)
        # Shrink the labels of long factors (samples, LR pairs) so they don't collide
        ax.tick_params(
            axis="y",
            labelsize=float(np.clip(200 / len(names), 4, style.FONT_SIZE_DENSE)),
        )
    plt.colorbar(image, ax=axes[-1], label="Loading / max |loading|")


STAT_LABELS = {
    "mean": "Mean Cell Loading",
    "effect_size": "Cohen's $d$ vs. Other Cells",
    "enrichment": "log$_2$ Enrichment in Top {top_perc:g}% of Cells",
    "pct_top": "% of Cells in Top {top_perc:g}%",
}


def plot_celltype_association(
    adata: anndata.AnnData,
    ax: plt.Axes,
    factor_type: str,
    celltype_col: str,
    stat: str,
    top_perc: float,
    scale: float | None = None,
    cbar: bool = True,
) -> None:
    """Plot a cell type by component heatmap of one association statistic.

    `celltype_component_association` computes `stat` from the per-cell
    weights of `factor_type` ('sender', 'receiver', or 'eigenstate'). Values
    are divided by `scale`, which defaults to their largest magnitude. Pass
    one `scale` to several panels to share their color scale.
    """
    df = celltype_component_association(
        adata,
        factor_type=factor_type,
        celltype_col=celltype_col,
        stat=stat,
        top_perc=top_perc,
    )
    values = df.to_numpy(dtype=float)
    values = values / (float(np.nanmax(np.abs(values))) if scale is None else scale)
    counts = adata.obs[celltype_col].astype(str).value_counts()
    sns.heatmap(
        data=values,
        xticklabels=df.columns.to_numpy(),
        yticklabels=[f"{name} (n={counts[name]})" for name in df.index],
        ax=ax,
        center=0,
        cmap=style.CMAPS["diverging"],
        vmin=-1,
        vmax=1,
        cbar=cbar,
        cbar_kws={
            "label": f"{STAT_LABELS[stat].format(top_perc=top_perc)} (Normalized)"
        },
    )
    ax.tick_params(axis="y", rotation=0)
    ax.set(xlabel=df.columns.name, ylabel="")


def plot_lr_rank(
    adata: anndata.AnnData,
    cmp: int,
    ax: plt.Axes,
    highlight: int | str,
    include_negative: bool,
    max_labels: int,
    colors: tuple[str, str],
) -> None:
    """Plot every LR pair's loading on component `cmp` against its rank.

    `highlight` chooses the pairs to mark. An integer N marks the top N
    pairs, 'q3' marks pairs above the third quartile, and 'tukey' marks pairs
    above Tukey's upper fence. With `include_negative`, the same rule marks
    the negative tail. `colors` holds the colors of the top and negative
    tails. Up to `max_labels` pairs per tail are named in a column of labels.
    """
    weights = np.asarray(adata.uns["D"], dtype=float)[:, cmp - 1]
    plot_ranked_loadings(ax, weights, 0)
    order = np.argsort(-weights)
    ranked = pd.DataFrame(
        {
            "lr_pair": np.asarray(adata.uns["lr_pairs"]).astype(str)[order],
            "weight": weights[order],
            "rank": np.arange(1, weights.size + 1),
        }
    )
    top = _highlight_mask(ranked["weight"].to_numpy(), highlight)
    bottom = np.zeros_like(top)
    if include_negative:
        # Mirror the rule by ranking the flipped weights, then flipping back
        bottom = _highlight_mask(-ranked["weight"].to_numpy()[::-1], highlight)[::-1]
    for mask, color, from_top in ((top, colors[0], True), (bottom, colors[1], False)):
        selected = ranked[mask]
        if selected.empty:
            continue
        ax.scatter(
            selected["rank"],
            selected["weight"],
            s=style.POINT_SIZE,
            color=color,
            zorder=3,
            clip_on=False,
        )
        labeled = selected.head(max_labels) if from_top else selected.tail(max_labels)
        _annotate_callouts(ax, selected, labeled, color, from_top)
    ax.set(
        xlabel="LR pair rank",
        ylabel=f"Cmp. {cmp} weight",
        title=f"Cmp. {cmp} LR pairs",
    )


def _highlight_mask(weights: np.ndarray, highlight: int | str) -> np.ndarray:
    """Mask the pairs to mark, given `weights` in descending order."""
    if isinstance(highlight, int):
        return np.arange(weights.size) < highlight
    q1, q3 = np.percentile(weights, [25, 75])
    threshold = {"tukey": q3 + 1.5 * (q3 - q1), "q3": q3}[highlight]
    return weights > threshold


def _annotate_callouts(
    ax: plt.Axes, selected: pd.DataFrame, labeled: pd.DataFrame, color, from_top: bool
) -> None:
    """Label marked points in a column just beyond the last marked rank.

    The head of a sparse factor packs its loadings too tightly to label in
    place. So each label sits at least one label height from the previous
    one, and the y-axis extends if the column overruns it.
    """
    x0, x1 = ax.get_xlim()
    lo, hi = ax.get_ylim()
    gap = 0.07 * (hi - lo)
    labeled = labeled if from_top else labeled.iloc[::-1]
    positions = _stack_labels(labeled["weight"].to_numpy(), gap, from_top)
    if from_top and positions[-1] < lo:
        ax.set_ylim(bottom=positions[-1] - 0.04 * (hi - lo))
    elif not from_top and positions[-1] > hi:
        ax.set_ylim(top=positions[-1] + 0.04 * (hi - lo))

    offset = 0.03 * (x1 - x0)
    label_x = (
        selected["rank"].max() + offset if from_top else selected["rank"].min() - offset
    )
    for (name, weight, rank), position in zip(
        labeled[["lr_pair", "weight", "rank"]].itertuples(index=False),
        positions,
        strict=True,
    ):
        ax.annotate(
            name,
            xy=(rank, weight),
            xytext=(label_x, position),
            fontsize=style.FONT_SIZE_DENSE,
            va="center",
            ha="left" if from_top else "right",
            color=color,
            # Keeps the flat middle of the curve from striking through a label
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 0.8},
            arrowprops={"arrowstyle": "-", "lw": 0.4, "color": "0.55"},
        )


def _stack_labels(weights: np.ndarray, gap: float, from_top: bool) -> np.ndarray:
    """Place labels at `weights`, each at least `gap` past the previous one.

    Labels stack downward for the top tail and upward for the negative tail.
    """
    sign = 1 if from_top else -1
    positions = sign * weights.astype(float)
    for i in range(1, len(positions)):
        positions[i] = min(positions[i], positions[i - 1] - gap)
    return sign * positions


def pacmap_axes(ax: plt.Axes) -> None:
    """Format axes for a PaCMAP embedding.

    PaCMAP coordinates have no units, so the axes have no ticks. The aspect is
    equal, and the data limits widen so that the axes stay square.
    """
    ax.set(xlabel="PaCMAP1", ylabel="PaCMAP2", xticks=[], yticks=[])
    ax.set_box_aspect(1)
    ax.set_aspect("equal", adjustable="datalim")


def plot_value_pacmap(
    adata: anndata.AnnData,
    values: np.ndarray,
    ax: plt.Axes,
    title: str,
    cbar_label: str,
    saturation_percentile: float,
) -> None:
    """Plot cells on the PaCMAP embedding, colored by `values`.

    The color scale saturates at `saturation_percentile` of |values|.
    """
    x, y = np.asarray(adata.obsm["PaCMAP"]).T
    points = plot_value_scatter(ax, x, y, values, saturation_percentile)
    pacmap_axes(ax)
    inset_colorbar(ax, points, cbar_label)
    ax.set_title(title)


def plot_categorical_scatter(
    ax: plt.Axes, points: np.ndarray, labels: np.ndarray, colors: dict[str, str]
) -> None:
    """Plot cells colored by `labels`, with `colors` mapping label to color.

    Cells are drawn in random order so that no label hides the others. The
    legend sits below the axes.
    """
    order = np.random.default_rng(0).permutation(len(labels))
    ax.scatter(
        *points[order].T,
        c=[colors[label] for label in labels[order]],
        s=style.POINT_SIZE_CELL,
        linewidths=0,
        rasterized=True,
    )
    present = set(labels)
    centered_legend(
        ax,
        [Patch(color=c, label=k) for k, c in colors.items() if k in present],
        above=False,
        ncol=2,
    )


def plot_celltype_points(
    ax: plt.Axes,
    adata: anndata.AnnData,
    dataset: str,
    celltype_column: str,
    points: np.ndarray,
    selected: str | None = None,
    selected_scale: float = 1.0,
) -> None:
    """Plot cells colored by `dataset`'s cell types from `obs[celltype_column]`.

    The `selected` cell type is redrawn on top at `selected_scale` times its
    diameter. The cell type legend sits below the axes.
    """
    x, y = points.T
    plot_celltype_scatter(adata, dataset, celltype_column, x, y, ax, thresholds=False)
    if selected is not None:
        celltypes = adata.obs[celltype_column].to_numpy()
        enlarge_points(
            ax,
            points[celltypes == selected],
            style.CELL_TYPE_COLORS[dataset][selected],
            selected_scale,
        )
    centered_legend(ax, celltype_handles(dataset), above=False, ncol=2)


def enlarge_points(ax: plt.Axes, points: np.ndarray, colors, scale: float) -> None:
    """Redraw `points` on top at `scale` times a cell's diameter."""
    ax.scatter(
        *points.T,
        c=colors,
        s=scale**2 * style.POINT_SIZE_CELL,
        linewidths=0,
        rasterized=True,
    )


# =============================================================================
# CPD rank selection (Figure 2)
# =============================================================================

#: Marker above the selected rank's bar in `plot_minima_table`
RANK_MARKER: dict[str, Any] = {
    "marker": "v",
    "color": style.COLORS["reference"],
    "markersize": 1.3 * style.MARKER_SIZE,
    "linestyle": "",
}


def plot_minima_table(ax: plt.Axes, table: pd.DataFrame, rank: int | None = None):
    """Plot how many starts reach each distinct solution at each CPD rank.

    `table` is the output of `distinct_minima`. Each rank's bar stacks its
    solutions from the bottom, starting with the one most starts reach, in
    blue. Of two tied solutions, the one with the higher R²X comes first. The
    other solutions are grey, matching the legend of `plot_start_boxes`. A
    marker above the bars shows `rank`.
    """
    for _, g in table.groupby("Rank"):
        ax.bar(
            g["Rank"],
            g["Starts"],
            bottom=g["Starts"].cumsum() - g["Starts"],
            width=0.72,
            color=[SOLUTION_COLORS[o == 1] for o in g["Order"]],
            edgecolor="white",
            lw=0.6,
        )
    n_starts = int(table.groupby("Rank")["Starts"].sum().max())
    if rank is not None:
        ax.plot(rank, 1.07 * n_starts, clip_on=False, **RANK_MARKER)
    ax.set_ylim(0, n_starts)
    ax.set_yticks(np.arange(0, n_starts + 1, max(n_starts // 2, 1)))
    ax.set_ylabel("Number of starts\nreaching each solution")
    rank_axis(ax, table["Rank"].unique())


# =============================================================================
# Factor stability (Figure 2 and its cohort supplement)
# =============================================================================

STABILITY_JITTER = 0.25  # half-width, in slots
REPLICATE_ALPHA = 0.5
ERRORBAR_CAPSIZE = 2  # pt


def plot_component_fms(ax: plt.Axes, fms: pd.DataFrame, model: str, axis: str):
    """Plot each component's factor match score (FMS) as a box over replicates.

    `model` is 'RISE' or 'CPD', and `axis` is 'jackknife' or 'seed_only'.
    `fms` has columns 'Model', 'Axis', 'Replicate', 'Component', and 'FMS'.
    """
    rows = fms[(fms["Model"] == model) & (fms["Axis"] == axis)]
    sns.boxplot(
        data=rows,
        x="Component",
        y="FMS",
        color=style.STABILITY_AXIS_COLORS[axis],
        fliersize=1,
        linewidth=style.LINE_WIDTH_THIN,
        ax=ax,
    )
    ax.set_ylim(0, 1.02)
    if len(ax.get_xticks()) > 10:  # hide every other label so they don't collide
        for label in ax.get_xticklabels()[1::2]:
            label.set_visible(False)
    ax.set_xlabel(f"{model} component")
    ax.set_ylabel("FMS")


def plot_aggregate_fms(ax: plt.Axes, fms: pd.DataFrame) -> None:
    """Plot the aggregate FMS of each model and stability axis.

    A replicate's aggregate FMS is its mean FMS over components. Each group
    shows the mean +/- SD over replicates, with each replicate as a jittered
    point.
    """
    aggregate = fms.groupby(["Model", "Axis", "Replicate"], as_index=False)[
        "FMS"
    ].mean()
    models, axes = ("RISE", "CPD"), tuple(style.STABILITY_AXIS_COLORS)
    slots = len(axes) + 1  # a blank slot between models
    rng = np.random.default_rng(JITTER_SEED)
    for i, model in enumerate(models):
        for j, axis in enumerate(axes):
            values = aggregate.query("Model == @model and Axis == @axis")["FMS"]
            _mean_sd(ax, i * slots + j, values, style.STABILITY_AXIS_COLORS[axis], rng)
    ax.set_xticks(np.arange(len(models)) * slots + (slots - 2) / 2, models)
    ax.set_xlim(-0.75, len(models) * slots - 1.25)
    centered_legend(
        ax,
        [
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                color=style.STABILITY_AXIS_COLORS[a],
                label=style.STABILITY_AXIS_LABELS[a],
            )
            for a in axes
        ],
    )
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Aggregate FMS")


def _mean_sd(ax, x, values, color, rng) -> None:
    """Draw the mean of `values` at `x` with SD error bars over jittered values."""
    ax.scatter(
        x + rng.uniform(-STABILITY_JITTER, STABILITY_JITTER, len(values)),
        values,
        color=color,
        s=style.POINT_SIZE_BACKGROUND,
        alpha=REPLICATE_ALPHA,
        linewidths=0,
        zorder=2,
    )
    ax.errorbar(
        x,
        values.mean(),
        yerr=values.std(),
        fmt="none",
        ecolor=style.COLORS["ink"],
        elinewidth=style.LINE_WIDTH_THIN,
        capsize=ERRORBAR_CAPSIZE,
        zorder=3,
    )
    ax.scatter(
        x,
        values.mean(),
        color=color,
        s=style.POINT_SIZE_FOREGROUND,
        edgecolors=style.COLORS["ink"],
        linewidths=style.LINE_WIDTH_THIN,
        zorder=4,
        clip_on=False,
    )


# =============================================================================
# Sender against receiver weight (Figures 2 and 3)
# =============================================================================


def plot_sender_receiver_scatter(
    ax: plt.Axes, adata: anndata.AnnData, component: int, eigenstate: int
) -> None:
    """Plot each cell's sender weight against its receiver weight on `component`.

    Cells are colored by their RISE projection onto `eigenstate`. The corner
    shows the squared Pearson correlation of the two weights across cells.
    """
    sender = adata.obsm["sc_B"][:, component - 1]
    receiver = adata.obsm["rc_C"][:, component - 1]
    projection = adata.obsm["projections"][:, eigenstate - 1]
    points = plot_value_scatter(ax, sender, receiver, projection)
    ax.set_box_aspect(1)
    inset_colorbar(ax, points, f"Eigen-state {eigenstate} projection")
    r2 = np.corrcoef(sender, receiver)[0, 1] ** 2
    ax.text(0.03, 0.97, f"$R^2$ = {r2:.2f}", transform=ax.transAxes, va="top")
    ax.set(
        xlabel=f"Cmp. {component} sender weight",
        ylabel=f"Cmp. {component} receiver weight",
    )
