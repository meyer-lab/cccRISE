"""The explorer app's plots, including its own copies of the paper's
figure helpers (rank selection, ANOVA, factor heatmaps, per-cell embeddings),
so the app's plots can change without touching the paper's figures."""

import math
from collections.abc import Sequence
from typing import Any

import anndata
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.layout_engine import PlaceHolderLayoutEngine
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import ScaledTranslation, blended_transform_factory

from cccrise.anova import get_sample_to_group, prepare_group_labels
from cccrise.app import style
from cccrise.utils import celltype_component_association, correct_conditions

FACTOR_KEYS = {"sender": "sc_B", "receiver": "rc_C"}

# =============================================================================
# Per-cell weight distributions by cell type
# =============================================================================


def celltype_grid_shape(
    adata: anndata.AnnData, celltype_col: str, ncols: int = 4
) -> tuple[int, int]:
    """Rows and columns giving every cell type its own panel."""
    n_celltypes = adata.obs[celltype_col].nunique()
    ncols = min(ncols, n_celltypes)
    return math.ceil(n_celltypes / ncols), ncols


def plot_weight_histogram_grid(
    adata: anndata.AnnData,
    cmp: int,
    axes,
    celltype_col: str,
    top_perc: float,
    log_y: bool,
    colors: tuple[str, str],
) -> None:
    """One panel per cell type of its cells' `cmp` sender and receiver weight
    histograms (as fractions of its cells), with bins, limits, and the dashed
    top-`top_perc`% thresholds taken from all cells so panels compare. Shows
    the shapes behind the association heatmap's summaries, e.g. a bimodal
    population whose halves cancel to a mean near zero."""
    labels = adata.obs[celltype_col].astype(str).to_numpy()
    weights = {
        role: np.asarray(adata.obsm[key], dtype=float)[:, cmp - 1]
        for role, key in FACTOR_KEYS.items()
    }
    lo = min(float(w.min()) for w in weights.values())
    hi = max(float(w.max()) for w in weights.values())
    edges = np.linspace(lo, hi, 51).tolist()
    axes = np.asarray(axes).ravel()
    for ax, celltype in zip(axes, np.unique(labels), strict=False):
        mask = labels == celltype
        ax.axvline(0.0, color="0.6", lw=0.6, zorder=0)
        for (role, values), color in zip(weights.items(), colors, strict=True):
            subset = values[mask]
            ax.hist(
                subset,
                bins=edges,
                weights=np.full(subset.size, 1 / subset.size),
                histtype="stepfilled",
                alpha=0.45,
                color=color,
                edgecolor=color,
                lw=0.8,
                label=role.capitalize(),
            )
            ax.axvline(
                np.percentile(values, 100 - top_perc), color=color, ls="--", lw=0.8
            )
        if log_y:
            ax.set_yscale("log")
        # Headroom so the legend clears the tallest bin
        ax.set_ylim(top=ax.get_ylim()[1] * (8 if log_y else 1.6))
        ax.set_xlim(lo, hi)
        ax.set(xlabel=f"Cmp. {cmp} Weight", ylabel="Fraction of Cells")
        ax.set_title(f"{celltype} (n={int(mask.sum())})")
        ax.legend(loc="upper right")
    for ax in axes[len(np.unique(labels)) :]:
        ax.axis("off")


def plot_weight_boxplot(
    adata: anndata.AnnData, cmp: int, ax: plt.Axes, celltype_col: str, role: str, color
) -> None:
    """Box plot (outliers hidden) of each cell type's `cmp` `role` weights."""
    df = pd.DataFrame(
        {
            "weight": adata.obsm[FACTOR_KEYS[role]][:, cmp - 1],
            "Cell Type": adata.obs[celltype_col].to_numpy(),
        }
    )
    sns.boxplot(
        data=df, x="weight", y="Cell Type", showfliers=False, color=color, ax=ax
    )
    limit = np.max(np.abs(ax.get_xticks()))
    ax.set(xticks=np.linspace(-limit, limit, num=5), xlabel="Cell Weight")
    ax.set_title(f"Cmp. {cmp} {role.capitalize()} Weight by Cell Type")


#: Values beyond this percentile of |value| saturate `plot_value_scatter`'s
#: color scale.
SATURATION_PERCENTILE = 99


def plot_value_scatter(
    ax, x, y, values, saturation_percentile: float = SATURATION_PERCENTILE
):
    """Cells colored by `values` on the diverging scale, saturating at
    `saturation_percentile`, the largest magnitudes drawn on top."""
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


RANK_LINE: dict[str, Any] = {
    "color": style.COLORS["reference"],
    "linestyle": style.LINE_STYLE_REFERENCE,
    "linewidth": style.LINE_WIDTH_THIN,
}


def mark_rank(ax: plt.Axes, rank: int | None, top: float = 1) -> None:
    """Vertical reference line at the rank the canonical fit uses, up to `top`
    (axes fraction) to leave room for a key above it."""
    if rank is not None:
        ax.axvline(rank, ymax=top, zorder=0, **RANK_LINE)


def reference_line(
    ax: plt.Axes,
    value: float,
    horizontal: bool = True,
    linestyle: str = style.LINE_STYLE_REFERENCE,
    label: str | None = None,
):
    """Null, chance, or threshold line in the shared reference style."""
    return (ax.axhline if horizontal else ax.axvline)(
        value,
        color=style.COLORS["reference"],
        linestyle=linestyle,
        linewidth=style.LINE_WIDTH_THIN,
        label=label,
    )


def plot_rise_rank(sweep: pd.DataFrame, ax: plt.Axes, rank: int | None = None):
    """In-sample R2X of the full-data fit, and in-sample (training block) and
    held-out BiCV R2X as mean +/- SD over the BiCV repeats, against RISE
    rank, from `cccrise-riserank`. BiCV peaks or plateaus near the rank that
    generalizes to unseen cells and genes. Returns the three mean lines."""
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
    ax.legend(handles=lines)
    return lines


def plot_mean_sd(ax: plt.Axes, x, mean, sd, color: str, label: str, **kwargs):
    """`mean` against `x` with a +/- `sd` `plot_band`; returns the mean line."""
    return plot_band(ax, x, mean, mean - sd, mean + sd, color, label, **kwargs)


def plot_band(ax: plt.Axes, x, center, lower, upper, color: str, label: str, **kwargs):
    """`center` against `x` with a shaded, thinly outlined band from `lower`
    to `upper`; `kwargs` go to the center line, which is returned."""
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
    """Full-tensor CPD fit R2X against CPD rank, from `cccrise-cpdrank`."""
    ax.plot(sweep["Rank"], sweep["FitR2X"], marker=marker, color=color, label="Fit")
    mark_rank(ax, rank)
    ax.set_xlabel("CPD rank")
    ax.set_ylabel("Fit R²X")


def plot_cpd_imputation_r2x(repeats: pd.DataFrame, ax: plt.Axes):
    """Overlay k-fold imputation R2X (mean +/- SD over fold splits) on a
    `plot_cpd_fit_r2x` axis, from `load_cpd_imputation`."""
    by_rank = repeats.groupby("Rank")["ImputationR2X"]
    mean, sd = by_rank.mean(), by_rank.std().fillna(0)
    plot_mean_sd(ax, mean.index, mean, sd, style.COLORS["heldout"], "Imputation")
    ax.set_ylabel("R²X")
    ax.set_ylim(0, 1.05 * ax.dataLim.y1)
    ax.legend(loc="lower right", borderaxespad=0.1)


CPD_MODES = {"A": "Condition", "B": "Sender", "C": "Receiver", "D": "LR pair"}


def rank_axis(ax: plt.Axes, ranks) -> None:
    ranks = np.asarray(ranks)
    ax.set_xticks(ranks[ranks % 2 == 1] if ranks.max() > 10 else ranks)
    ax.set_xlim(0.4, ranks.max() + 0.6)
    ax.set_xlabel("CPD rank")


def plot_collinearity_median_bands(
    ax: plt.Axes,
    sweep: pd.DataFrame,
    modes: Sequence[str] = tuple(CPD_MODES),
    rank: int | None = None,
    key_rank: bool = True,
) -> None:
    """Per CPD rank and mode in `modes` (`CPD_MODES` keys) of a seeded-start CPD
    `sweep` from rank 2, the largest |cosine| between two components: the
    median over the starts in an interquartile-range band, keyed at the lower
    right with `rank`'s line if `key_rank`."""
    handles = []
    for mode in modes:
        by_rank = sweep.groupby("Rank")[f"MaxCos{mode}"]
        median = by_rank.median()
        line = plot_band(
            ax,
            median.index,
            median,
            by_rank.quantile(0.25),
            by_rank.quantile(0.75),
            style.CATEGORICAL[list(CPD_MODES).index(mode)],
            CPD_MODES[mode],
            marker="o",
            markersize=style.MARKER_SIZE,
        )
        handles.append(line)
    _collinearity_axes(ax, sweep, rank)
    ax.set_ylabel("Max |cosine|")
    if rank is not None and key_rank:
        handles.append(Line2D([], [], label="Selected rank", **RANK_LINE))
    ax.legend(handles=handles, loc="lower right", fontsize=style.FONT_SIZE_DENSE)


def _collinearity_axes(ax: plt.Axes, sweep: pd.DataFrame, rank: int | None) -> None:
    mark_rank(ax, rank)
    rank_axis(ax, np.arange(1, sweep["Rank"].max() + 1))
    ax.set_ylim(0, 1.05)


#: Outcome levels in reading order (healthy/control first); unlisted levels
#: follow alphabetically.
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
    """Eta-squared per CPD component for one association, starred where the
    adjusted p is below `SIG_ALPHA`. Significant bars are emphasized, or only
    `highlight_component` when given."""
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
    """Loading (`uns["A"]`, read-depth-corrected unless `read_depth_correct`
    is False) of one component per condition, with its (regrouped, see
    `anova.prepare_group_labels`) outcome level; conditions without a level
    are dropped."""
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


#: Outcome levels as figures and the app display them; the source data keep
#: the original labels.
LEVEL_LABELS = {
    "No CLAD/Stable": "Stable",
    "No CLAD/Recovered": "Recovered",
    "CD_uninflamed": "CD uninflamed",
    "CD_inflamed": "CD inflamed",
}


def level_label(level) -> str:
    return LEVEL_LABELS.get(str(level), str(level))


def ordered_levels(levels) -> list:
    """Distinct `levels` in `LEVEL_ORDER`, unlisted ones after alphabetically."""
    rank = {level: i for i, level in enumerate(LEVEL_ORDER)}
    return sorted(set(levels), key=lambda level: (rank.get(level, len(rank)), level))


def _join_patients(ax, points, adata, condition_column, patient_column) -> None:
    """Line through the points of conditions that share a patient."""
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
    """Box plot of one component's condition loadings per outcome level,
    with the conditions as jittered points, joined per patient when
    `patient_column` is given. `regrouping` (mapping / levels /
    control_label / other_label) is passed to `anova.prepare_group_labels`;
    `anova_df` adds the component's F, adjusted p, and eta-squared in the
    corner; `xlabel` (default `group_column`, "" for none) names the outcome;
    `show_counts` adds each level's sample count to its tick label."""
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
    """Title suffix with one component's F, adjusted p, and eta-squared."""
    if anova_df is None:
        return ""
    row = anova_df[anova_df["Component"] == component]
    if row.empty:
        return ""
    f, padj, eta = (float(row[c].iloc[0]) for c in ("F", "PAdj", "EtaSquared"))
    return f"$F$ = {f:.2f}\n$p_{{adj}}$ = {padj:.2g}\n$\\eta^2$ = {eta:.2f}"


STRONG_CELL_PERCENTILE = 90  # Shiny explorer's default Strength Threshold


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
    """Per-cell `x` vs. `y` colored by `dataset`'s cell types
    (`obs[celltype_column]`), the most abundant types drawn beneath, the
    `highlight` cell types enlarged on top, and, with `thresholds`, dashed
    lines at each axis's `STRONG_CELL_PERCENTILE`."""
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


def celltype_handles(dataset: str, present) -> list[Patch]:
    """Legend handles of `dataset`'s cell type colors, of those `present`
    (e.g. not a lineage the dataset's loader excludes)."""
    return [
        Patch(color=color, label=celltype)
        for celltype, color in style.CELL_TYPE_COLORS[dataset].items()
        if celltype in set(present)
    ]


def plot_factor_heatmap(ax: plt.Axes, loadings: np.ndarray, xlabel: str):
    """A factor matrix (rows x components, in the given row order), each
    component divided by its largest magnitude (keeping sign), on the
    diverging scale; returns the image for a shared colorbar."""
    image = ax.imshow(
        loadings / np.abs(loadings).max(axis=0),
        cmap=style.CMAPS["diverging"],
        vmin=-1,
        vmax=1,
        aspect="auto",
        interpolation="nearest",
    )
    ax.autoscale(False)  # overlaid labels and leaders never shrink the matrix
    components = np.arange(loadings.shape[1])
    ax.set_xticks(components, components + 1)
    ax.set_xlabel(xlabel)
    return image


def dominant_order(loadings: np.ndarray) -> np.ndarray:
    """Rows grouped by their largest-magnitude component, then by that loading."""
    dominant = np.abs(loadings).argmax(axis=1)
    value = np.abs(loadings[np.arange(len(loadings)), dominant])
    return np.lexsort((-value, dominant))


def plot_ranked_loadings(
    ax: plt.Axes,
    loadings: np.ndarray,
    n_marked: int,
    point_size: float = style.POINT_SIZE_BACKGROUND,
) -> None:
    """One component's loadings against their rank (largest first): the
    S-shaped curve with a steep head (the Shiny explorer's rank curve), the
    `n_marked` largest marked."""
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


# =============================================================================
# Factor matrices, laid out at a size that fits every label
# =============================================================================

#: Condition group strips left of a condition factor matrix (in)
STRIP_WIDTH = 0.14
STRIP_GAP = 0.04
#: Colorbar right of the last factor matrix (in)
COLORBAR_PAD = 0.12
COLORBAR_WIDTH = 0.18
#: `fit_heatmap_row`'s sizing (in, except the label spacing factors): each
#: column at least `MIN_COLUMN_WIDTH` and `COLUMN_SPACING` x its widest tick
#: label, each labeled row `ROW_SPACING` x its tallest tick label, each panel at
#: least `MIN_PANEL_SIZE`, `PANEL_GAP` between panels' decorations, and
#: `FIGURE_MARGIN` around them all
MIN_COLUMN_WIDTH = 0.22
COLUMN_SPACING = 1.5
ROW_SPACING = 1.25
MIN_PANEL_SIZE = (1.6, 5.5)
PANEL_GAP = 0.3
FIGURE_MARGIN = 0.15
LEGEND_PAD = 0.1


def plot_condition_factor(
    ax: plt.Axes,
    loadings: np.ndarray,
    conditions: np.ndarray,
    groups: pd.DataFrame | None,
    strips: dict,
    title: str,
    xlabel: str,
):
    """A condition factor matrix as the paper draws it: conditions grouped by
    each `strips` column of `groups` (obs indexed by condition, None to only
    order them) in turn, within a group ordered by their most heavily loaded
    component, then by that loading, with a color strip per grouping and its
    legend left of the matrix (placed by `fit_heatmap_row`)."""
    order = dominant_order(loadings)
    if groups is not None:
        groups = groups.loc[conditions]
        order = group_conditions(groups, order, strips)
    image = plot_factor_panel(ax, loadings[order], None, title, xlabel)
    ax.set_ylabel(f"Conditions (n={len(conditions)})")
    if groups is not None:
        condition_strips(ax, groups.iloc[order], strips)
    return image


def plot_factor_panel(
    ax: plt.Axes,
    loadings: np.ndarray,
    row_labels: Sequence | None,
    title: str,
    xlabel: str,
):
    """`plot_factor_heatmap` of `loadings` (in drawn row order), its rows
    named by `row_labels` (None: unlabeled), titled `title`."""
    image = plot_factor_heatmap(ax, loadings, xlabel)
    if row_labels is None:
        ax.set_yticks([])
    else:
        ax.set_yticks(range(len(row_labels)), row_labels)
    ax.set_title(title)
    return image


def group_conditions(
    groups: pd.DataFrame, order: np.ndarray, strips: dict
) -> np.ndarray:
    """Conditions (rows of `groups`) in `order` regrouped by each `strips`
    column in turn, levels in its order."""
    ranks = [
        groups[column].map({level: i for i, level in enumerate(colors)}).to_numpy()
        for column, (_, colors) in strips.items()
    ]
    return np.lexsort((np.argsort(order), *ranks[::-1]))


def condition_strips(ax: plt.Axes, groups: pd.DataFrame, strips: dict) -> None:
    """A color strip per `strips` column ({obs column: (title, {level:
    color})}) left of a condition factor matrix (rows in `groups`' order),
    the y label moved left of them, and their legend, titled per strip."""
    step = STRIP_WIDTH + STRIP_GAP
    for i, (column, (_, colors)) in enumerate(reversed(strips.items())):
        strip = inch_inset(ax, -(i + 1) * step, STRIP_WIDTH, right=False)
        rgb = [to_rgb(colors[level]) for level in groups[column]]
        strip.imshow(np.array(rgb)[:, None], aspect="auto", interpolation="nearest")
        strip.set(xticks=[], yticks=[])
        strip.spines[:].set_visible(False)
    ax.yaxis.labelpad = len(strips) * step * 72 + 4
    handles = [
        handle
        for title, colors in strips.values()
        for handle in [
            Patch(color="none", label=title),
            *(
                Patch(color=c, label=_sentence_case(level_label(level)))
                for level, c in colors.items()
            ),
        ]
    ]
    key = ax.legend(handles=handles, loc="center right", handlelength=0.8)
    titles = {title for title, _ in strips.values()}
    for text in key.get_texts():
        if text.get_text() in titles:
            text.set_fontweight("bold")


def _sentence_case(label: str) -> str:
    return label[0].upper() + label[1:]


def factor_colorbar(ax: plt.Axes, image) -> None:
    """The shared factor matrix colorbar, right of `ax`."""
    cax = inch_inset(ax, COLORBAR_PAD, COLORBAR_WIDTH)
    ax.figure.colorbar(image, cax=cax, label="Loading / max |loading|")


def inch_inset(ax: plt.Axes, x: float, width: float, right: bool = True):
    """An inset spanning `ax`'s height, `width` in wide, `x` in from its right
    (or left) edge, so it keeps its size however `ax` is resized."""
    edge = ax.figure.dpi_scale_trans + ScaledTranslation(
        1 if right else 0, 0, ax.transAxes
    )
    return ax.inset_axes(
        (x, 0, width, 1), transform=blended_transform_factory(edge, ax.transAxes)
    )


def fit_heatmap_row(
    fig: Figure, axes: Sequence[plt.Axes], keyed: Sequence[plt.Axes] = ()
) -> None:
    """Size each of a row of heatmap `axes` to fit its labels at their
    current font sizes -- every column its widest x tick label, every labeled
    row its tallest y tick label, the panel its title and x label -- then lay
    them out left to right, top-aligned, clear of each other's decorations,
    and size `fig` to fit. The legends of `keyed` axes (condition strip keys)
    move left of their axes' other decorations. Run once the figure's
    text is final; the layout is fixed, so Shiny should render it at its
    own size."""
    fig.set_layout_engine(PlaceHolderLayoutEngine(True, False))
    renderer = fig.canvas.get_renderer()
    sizes = [_panel_size(ax, renderer) for ax in axes]
    # Place at final size first: legends and decorations are then measured
    # in place, and only move with their axes afterward
    fig.set_size_inches(sum(w for w, _ in sizes) + 10, max(h for _, h in sizes) + 10)
    _place(fig, axes, sizes, [(5.0, 5.0)] * len(axes))
    for ax in keyed:
        if (legend := ax.get_legend()) is not None:
            _left_of_decorations(ax, legend, renderer)
    dpi = fig.dpi
    decorations = []
    for ax in axes:
        tight, box = ax.get_tightbbox(renderer), ax.get_window_extent(renderer)
        decorations.append(
            (
                (box.x0 - tight.x0) / dpi,
                (tight.x1 - box.x1) / dpi,
                (tight.y1 - box.y1) / dpi,
                (box.y0 - tight.y0) / dpi,
            )
        )
    lefts, rights, tops, bottoms = np.array(decorations).T
    width = sum(w for w, _ in sizes) + lefts.sum() + rights.sum()
    width += PANEL_GAP * (len(axes) - 1) + 2 * FIGURE_MARGIN
    top = tops.max() + FIGURE_MARGIN
    height = top + max(h + b for (_, h), b in zip(sizes, bottoms, strict=True))
    fig.set_size_inches(width, height + FIGURE_MARGIN)
    x, origins = FIGURE_MARGIN, []
    for (w, _), left, right in zip(sizes, lefts, rights, strict=True):
        origins.append((x + left, top))
        x += left + w + right + PANEL_GAP
    _place(fig, axes, sizes, origins)


def _panel_size(ax: plt.Axes, renderer) -> tuple[float, float]:
    """(width, height) in of a heatmap panel fitting its labels."""
    dpi = ax.figure.dpi

    def extent(texts) -> tuple[float, float]:
        boxes = [t.get_window_extent(renderer) for t in texts if t.get_text()]
        if not boxes:
            return 0.0, 0.0
        return max(b.width for b in boxes) / dpi, max(b.height for b in boxes) / dpi

    tick_width, _ = extent(ax.get_xticklabels())
    _, tick_height = extent(ax.get_yticklabels())
    column = max(MIN_COLUMN_WIDTH, COLUMN_SPACING * tick_width)
    text_width, _ = extent([ax.title, ax.xaxis.label])
    width = max(MIN_PANEL_SIZE[0], len(ax.get_xticks()) * column, 1.05 * text_width)
    rows = sum(bool(t.get_text()) for t in ax.get_yticklabels())
    height = max(MIN_PANEL_SIZE[1], rows * ROW_SPACING * tick_height)
    return width, height


def _place(fig: Figure, axes, sizes, origins) -> None:
    """Each of `axes` at its (width, height) `sizes`, its top left at
    `origins` ((x, y from the top), in)."""
    fig_w, fig_h = fig.get_size_inches()
    for ax, (w, h), (x, top) in zip(axes, sizes, origins, strict=True):
        ax.set_position((x / fig_w, (fig_h - top - h) / fig_h, w / fig_w, h / fig_h))


def _left_of_decorations(ax: plt.Axes, legend, renderer) -> None:
    """Anchor `legend` ("center right") left of `ax`'s other decorations."""
    legend.set_visible(False)
    tight, box = ax.get_tightbbox(renderer), ax.get_window_extent(renderer)
    legend.set_visible(True)
    x = (tight.x0 - LEGEND_PAD * ax.figure.dpi - box.x0) / box.width
    legend.set_bbox_to_anchor((x, 0.5), transform=ax.transAxes)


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
    """Cell type x component heatmap of `celltype_component_association`'s
    `stat`, divided by `scale` (default: its own largest magnitude); pass one
    `scale` to several panels to share their color scale."""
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
    """Every LR pair's `cmp` loading against its rank, the `highlight`ed pairs
    (top N, or above Q3 / Tukey's upper fence; mirrored on the negative tail
    with `include_negative`) marked in `colors` (top, negative), and up to
    `max_labels` per tail named in a callout column."""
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
            s=20,
            color=color,
            zorder=3,
            clip_on=False,
        )
        labeled = selected.head(max_labels) if from_top else selected.tail(max_labels)
        _annotate_callouts(ax, selected, labeled, color, from_top)
    ax.set(
        xlabel="LR Pair Rank",
        ylabel=f"Cmp. {cmp} Weight",
        title=f"Cmp. {cmp} Ligand-Receptor Pair Weights by Rank",
    )


def _highlight_mask(weights: np.ndarray, highlight: int | str) -> np.ndarray:
    """Mask over descending `weights` of the pairs to mark."""
    if isinstance(highlight, int):
        return np.arange(weights.size) < highlight
    q1, q3 = np.percentile(weights, [25, 75])
    threshold = {"tukey": q3 + 1.5 * (q3 - q1), "q3": q3}[highlight]
    return weights > threshold


def _annotate_callouts(
    ax: plt.Axes, selected: pd.DataFrame, labeled: pd.DataFrame, color, from_top: bool
) -> None:
    """Label marked points in a column just beyond the last marked rank, each
    label at least a label height from the previous one (a sparse factor's
    head packs its weights too tightly to label in place), extending the
    axis if the column overruns it."""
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
            f"{name} ({weight:+.3f})",
            xy=(rank, weight),
            xytext=(label_x, position),
            fontsize=9,
            va="center",
            ha="left" if from_top else "right",
            color=color,
            # So the flat middle of the curve does not strike through a label
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 0.8},
            # Leader from the label box's edge facing the point, not its center
            arrowprops={
                "arrowstyle": "-",
                "lw": 0.4,
                "color": "0.55",
                "relpos": (0, 0.5) if from_top else (1, 0.5),
            },
        )


def _stack_labels(weights: np.ndarray, gap: float, from_top: bool) -> np.ndarray:
    """Label heights at `weights`, each pushed at least `gap` beyond the
    previous one: downward from the top tail, upward from the negative."""
    sign = 1 if from_top else -1
    positions = sign * weights.astype(float)
    for i in range(1, len(positions)):
        positions[i] = min(positions[i], positions[i - 1] - gap)
    return sign * positions


def pacmap_axes(ax: plt.Axes) -> None:
    """PaCMAP coordinates have no units: no ticks, equal aspect."""
    ax.set(xlabel="PaCMAP1", ylabel="PaCMAP2", xticks=[], yticks=[], aspect="equal")


def plot_value_pacmap(
    adata: anndata.AnnData,
    values: np.ndarray,
    ax: plt.Axes,
    title: str,
    cbar_label: str,
    saturation_percentile: float,
) -> None:
    """Cells on the PaCMAP colored by `values`, saturating at
    `saturation_percentile` of |values|."""
    x, y = np.asarray(adata.obsm["PaCMAP"]).T
    points = plot_value_scatter(ax, x, y, values, saturation_percentile)
    pacmap_axes(ax)
    # An inset follows the equal-aspect box rather than the full axes slot
    plt.colorbar(points, cax=ax.inset_axes((1.03, 0.0, 0.04, 1.0)), label=cbar_label)
    ax.set_title(title)


def plot_categorical_scatter(
    ax: plt.Axes, points: np.ndarray, labels: np.ndarray, colors: dict[str, str]
) -> None:
    """Cells colored by `labels` ({label: color}), drawn in random order so no
    label hides the others, with a legend outside the axes."""
    order = np.random.default_rng(0).permutation(len(labels))
    ax.scatter(
        *points[order].T,
        c=[colors[label] for label in labels[order]],
        s=style.POINT_SIZE_CELL,
        linewidths=0,
        rasterized=True,
    )
    present = set(labels)
    ax.legend(
        handles=[Patch(color=c, label=k) for k, c in colors.items() if k in present],
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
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
    """Cells colored by `dataset`'s cell types (`obs[celltype_column]`; the
    manuscript's `plot_celltype_scatter`), the `selected` cell type's points
    drawn on top `selected_scale` times their diameter, with the cell type
    legend outside the axes."""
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
    ax.legend(
        handles=celltype_handles(dataset, adata.obs[celltype_column].unique()),
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
    )


def enlarge_points(ax: plt.Axes, points: np.ndarray, colors, scale: float) -> None:
    """Redraw `points` on top at `scale` times a cell's diameter."""
    ax.scatter(
        *points.T,
        c=colors,
        s=scale**2 * style.POINT_SIZE_CELL,
        linewidths=0,
        rasterized=True,
    )
