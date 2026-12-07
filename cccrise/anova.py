"""Test each CPD component's condition loadings against sample metadata.

A one-way ANOVA compares the condition loadings of a component across groups
of conditions, such as ALAD status or six-month outcome. The groups can be all
levels of an ``obs`` column, a subset of them, recoded levels, or two
collapsed groups. P-values are corrected for multiple testing across
components.
"""

import copy
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import anndata
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import f_oneway, false_discovery_control

from .utils import correct_conditions


def get_sample_to_group(
    X: anndata.AnnData, condition_column: str, group_col: str
) -> pd.Series:
    """Map each condition to its group label, in sorted condition order."""
    sample_to_group = (
        cast(pd.DataFrame, X.obs)
        .drop_duplicates(subset=[condition_column, group_col])
        .set_index(condition_column)[group_col]
    )
    return sample_to_group.loc[np.unique(X.obs[condition_column])]


def collapse_group(
    sample_to_group: pd.Series, match_value: str, match_name: str, other_name: str
) -> pd.Series:
    """Collapse a group Series into two named categories, keeping the names.

    The names, rather than codes, are what a test that reports per-group
    statistics needs -- an ANOVA has to be able to say which group loaded
    higher.
    """
    return sample_to_group.map(lambda x: match_name if x == match_value else other_name)


def adjust_pvalues(
    p_values: Sequence[float] | np.ndarray,
    method: str | None = "fdr_bh",
) -> np.ndarray:
    """Correct p-values for multiple testing.

    Parameters
    ----------
    p_values : Sequence[float] | np.ndarray
        Raw p-values.
    method : str | None, default="fdr_bh"
        Correction method:
        - "fdr_bh" / "bh" / "fdr" / "benjamini_hochberg": Benjamini–Hochberg FDR
        - "fdr_by" / "by" / "benjamini_yekutieli": Benjamini–Yekutieli FDR
        - "bonferroni" / "bonf": Bonferroni family-wise error rate correction
        - "holm" / "holm_bonferroni": Holm-Bonferroni step-down correction
        - None / "none" / "raw": No correction (returns raw p-values)

    Returns
    -------
    np.ndarray
        Adjusted p-values. Non-finite inputs become NaN and are left out of
        the correction.
    """
    ps = np.asarray(p_values, dtype=float)
    if method is None or str(method).lower() in ("none", "raw"):
        return ps.copy()

    method_key = str(method).lower().replace("-", "_")
    finite_mask = np.isfinite(ps)
    if not np.any(finite_mask):
        return ps.copy()

    finite_ps = ps[finite_mask]
    n_finite = len(finite_ps)

    if method_key in ("fdr_bh", "bh", "fdr", "benjamini_hochberg"):
        adjusted_finite = np.asarray(
            false_discovery_control(finite_ps, method="bh"), dtype=float
        )
    elif method_key in ("fdr_by", "by", "benjamini_yekutieli"):
        adjusted_finite = np.asarray(
            false_discovery_control(finite_ps, method="by"), dtype=float
        )
    elif method_key in ("bonferroni", "bonf"):
        adjusted_finite = np.clip(finite_ps * n_finite, 0.0, 1.0)
    elif method_key in ("holm", "holm_bonferroni"):
        order = np.argsort(finite_ps)
        sorted_ps = finite_ps[order]
        holm_adj = np.empty(n_finite, dtype=float)
        running_max = 0.0
        for i in range(n_finite):
            val = (n_finite - i) * sorted_ps[i]
            running_max = max(running_max, val)
            holm_adj[i] = min(running_max, 1.0)
        adjusted_finite = np.empty(n_finite, dtype=float)
        adjusted_finite[order] = holm_adj
    else:
        raise ValueError(
            f"Unknown multiple test correction method: {method!r}. "
            "Supported methods: 'fdr_bh', 'fdr_by', 'bonferroni', 'holm', 'none'."
        )

    out = np.full_like(ps, np.nan, dtype=float)
    out[finite_mask] = adjusted_finite
    return out


def prepare_group_labels(
    sample_to_group: pd.Series,
    levels: Sequence[str] | None = None,
    mapping: Mapping[str, str] | None = None,
    control_label: str | None = None,
    other_label: str | None = None,
    condition_order: Sequence[str] | None = None,
) -> pd.Series:
    """Recode, filter, or collapse the group label of each condition.

    The steps run in order. `mapping` renames the labels first. `levels` then
    keeps a subset of the renamed labels. Finally, `control_label` and
    `other_label` collapse the labels into two groups.

    Parameters
    ----------
    sample_to_group : pd.Series
        Group label of each condition, indexed by condition.
    levels : Sequence[str], optional
        Labels to keep. The other conditions get NaN.
    mapping : Mapping[str, str], optional
        New label for each original label. Labels missing from it become NaN.
    control_label, other_label : str, optional
        Pass both to collapse the labels into two groups. `control_label`
        stays, and every other label becomes `other_label`. Missing labels,
        including those removed by `levels`, also become `other_label`.
    condition_order : Sequence[str], optional
        Condition order to align the labels to.

    Returns
    -------
    pd.Series
        Processed group labels aligned to conditions.
    """
    s = sample_to_group.copy()
    if condition_order is not None and s.index.size > 0:
        s = s.reindex(condition_order)

    if mapping is not None:
        s = s.map(mapping)

    if levels is not None:
        level_set = set(levels)
        s = s.where(s.isin(level_set))

    if control_label is not None and other_label is not None:
        s = collapse_group(s, control_label, control_label, other_label)
    elif control_label is None and other_label is not None:
        raise ValueError(
            "Pass both control_label and other_label to collapse to binary levels."
        )

    return s


def prepare_anova_inputs(
    adata: anndata.AnnData,
    factors: list[np.ndarray],
    condition_column: str,
    group_column: str,
    control_label: str | None = None,
    other_label: str | None = None,
    levels: Sequence[str] | None = None,
    mapping: Mapping[str, str] | None = None,
) -> tuple[anndata.AnnData, pd.Series]:
    """Prepare one CPD fit and its group labels for `anova_component_associations`.

    The factors are stored on a copy of `adata`. The condition loadings in
    ``uns["A"]`` are corrected for read depth (see
    `utils.correct_conditions`).

    Parameters
    ----------
    adata : anndata.AnnData
        The single-cell data the fit was made on, with
        ``obs["condition_unique_idxs"]``.
    factors : list[np.ndarray]
        The condition, sender, receiver, and LR pair factors of the fit.
    condition_column : str
        Column of ``adata.obs`` that holds each cell's condition.
    group_column : str
        Column of ``adata.obs`` that holds each condition's group.
    control_label, other_label, levels, mapping
        How to recode the groups. See `prepare_group_labels`.

    Returns
    -------
    anndata.AnnData
        A copy of `adata` with the factors in ``uns``.
    pd.Series
        The group label of each condition, in the row order of ``uns["A"]``.
    """
    X = adata.copy()
    X.uns["A"], X.uns["B"], X.uns["C"], X.uns["D"] = factors
    X.uns["A"] = correct_conditions(X)

    sample_to_group = get_sample_to_group(X, condition_column, group_column)
    processed_labels = prepare_group_labels(
        sample_to_group,
        levels=levels,
        mapping=mapping,
        control_label=control_label,
        other_label=other_label,
    )
    return X, processed_labels


def anova_component_associations(
    X: anndata.AnnData,
    sample_to_group: pd.Series,
    alpha: float = 0.05,
    control_label: str | None = None,
    correction: str | None = None,
    min_group_size: int = 2,
) -> pd.DataFrame:
    """Test each CPD component's condition loadings across groups by one-way ANOVA.

    Conditions with no group label or a non-finite loading are left out of a
    component's test.

    Parameters
    ----------
    X : anndata.AnnData
        Holds the condition factor in ``uns["A"]``, one row per condition.
    sample_to_group : pd.Series
        Group label of each condition, in the row order of ``uns["A"]``.
    alpha : float, default=0.05
        Significance threshold of the ``Significant`` column.
    control_label : str, optional
        Group that ``GroupMeanDiff`` is measured from. Defaults to the first
        group in sorted order.
    correction : str, optional
        Multiple testing correction across components (see `adjust_pvalues`).
        If None, ``PAdj`` holds the raw p-values.
    min_group_size : int, default=2
        Minimum number of conditions in every group. Below it, the
        component's test is NaN. With 1, a single-condition group adds
        between-group but no within-group degrees of freedom.

    Returns
    -------
    pd.DataFrame
        One row per component, with columns:

        - ``Component``: the component, numbered from 1.
        - ``F`` and ``P``: the F statistic and its raw p-value.
        - ``PAdj``: the corrected p-value.
        - ``EtaSquared``: the effect size, between-group over total sum of
          squares.
        - ``GroupMeanDiff``: the mean of the other group minus the mean of the
          control group, for two groups only.
        - ``Significant``: True when ``PAdj`` is below `alpha`.
        - ``NGroups`` and ``GroupSizes``: the number of groups and the
          conditions in each.
    """
    A = np.asarray(X.uns["A"], dtype=float)
    labels = pd.Series(np.asarray(sample_to_group), dtype=object).reset_index(drop=True)
    if len(labels) != A.shape[0]:
        raise ValueError(
            f"Length of sample_to_group ({len(labels)}) does not match condition "
            f"factor rows in X.uns['A'] ({A.shape[0]})."
        )

    rows = [
        _test_single_component(
            component, A[:, component - 1], labels, min_group_size, control_label
        )
        for component in range(1, A.shape[1] + 1)
    ]
    df = pd.DataFrame(rows)
    adj_p_values = adjust_pvalues(df["P"].to_numpy(), method=correction)
    df["PAdj"] = adj_p_values
    df["Significant"] = np.isfinite(adj_p_values) & (adj_p_values < alpha)

    cols = [
        "Component",
        "F",
        "P",
        "PAdj",
        "EtaSquared",
        "GroupMeanDiff",
        "Significant",
        "NGroups",
        "GroupSizes",
    ]
    return df[cols]


def _test_single_component(
    component: int,
    values: np.ndarray,
    labels: pd.Series,
    min_group_size: int,
    control_label: str | None,
) -> dict[str, Any]:
    """Run one-way ANOVA for a single component's condition loadings."""
    # A missing label or a non-finite loading has no group to sit in; drop
    # that condition rather than let it poison the component's whole test.
    keep = labels.notna().to_numpy() & np.isfinite(values)
    kept_labels = labels[keep].to_numpy()
    kept_values = values[keep]

    level_names = sorted({str(name) for name in kept_labels})
    groups = [kept_values[kept_labels == name] for name in level_names]
    group_sizes = [int(group.size) for group in groups]

    if len(groups) < 2 or any(size < min_group_size for size in group_sizes):
        f_stat = p_value = eta_squared = group_mean_diff = np.nan
    else:
        f_stat, p_value = (float(stat) for stat in f_oneway(*groups))
        eta_squared = _eta_squared(groups)
        group_mean_diff = _group_mean_diff(level_names, groups, control_label)

    return {
        "Component": component,
        "F": f_stat,
        "P": p_value,
        "EtaSquared": eta_squared,
        "GroupMeanDiff": group_mean_diff,
        "NGroups": len(groups),
        "GroupSizes": group_sizes,
    }


def _eta_squared(groups: list[np.ndarray]) -> float:
    """Fraction of a loading's total variance the grouping explains,
    ``SS_between / SS_total``.

    The effect size, not the p-value, is what the stability replicates carry: it is a
    variance ratio, so it does not move with a replicate's sample count the
    way a p-value does.
    """
    values = np.concatenate(groups)
    grand_mean = float(values.mean())
    ss_total = float(((values - grand_mean) ** 2).sum())
    ss_between = float(
        sum(group.size * (float(group.mean()) - grand_mean) ** 2 for group in groups)
    )
    return ss_between / ss_total if ss_total > 0 else np.nan


def _group_mean_diff(
    level_names: list[str], groups: list[np.ndarray], control_label: str | None
) -> float:
    """Signed ``mean(other) - mean(control)`` when there are exactly two
    levels; NaN otherwise.

    This is the only sign-bearing quantity the ANOVA reports, and so the one
    that carries direction -- which group loads higher -- through the
    stability replicates' sign correction, exactly as the logistic regression weight
    did. F, P and eta-squared are sign-invariant by construction.
    """
    if len(groups) != 2:
        return np.nan
    control_index = (
        level_names.index(control_label) if control_label in level_names else 0
    )
    control = groups[control_index]
    other = groups[1 - control_index]
    return float(other.mean() - control.mean())


def _load_registered_dataset(
    ds_name: str,
    condition_column: str | None,
    group_column: str | None,
) -> tuple[anndata.AnnData, str | None, str | None]:
    """Load a registered dataset by name, falling back to unnormalized counts."""
    from .runners.datasets import DATASETS

    spec = DATASETS[ds_name]
    try:
        adata = spec.load()
    except Exception:
        try:
            adata = spec.loader(filename=str(spec.source_file), normalize=False)
        except Exception as err:
            raise RuntimeError(
                f"Could not automatically load dataset {ds_name!r}: {err}. "
                "Provide `adata` directly."
            ) from err
    return (
        adata,
        condition_column or spec.condition_column,
        group_column or spec.group_column,
    )


def _resolve_factors_and_metadata(
    factors: str | Path | xr.Dataset | anndata.AnnData,
    adata: anndata.AnnData | None = None,
    condition_column: str | None = None,
    group_column: str | None = None,
) -> tuple[anndata.AnnData, str, str]:
    """Resolve factor matrices and AnnData metadata annotations."""
    from .factors import load_factors_netcdf, load_factors_to_anndata
    from .runners.datasets import DATASETS

    if isinstance(factors, anndata.AnnData):
        factors_adata = factors
        cond_col = condition_column or "sample"
    elif isinstance(factors, (str, Path, xr.Dataset)):
        factors_ds = (
            load_factors_netcdf(factors)
            if isinstance(factors, (str, Path))
            else factors
        )
        ds_name = str(
            factors_ds.attrs.get("dataset_name", factors_ds.attrs.get("dataset", ""))
        )
        if adata is None and ds_name in DATASETS:
            adata, condition_column, group_column = _load_registered_dataset(
                ds_name, condition_column, group_column
            )
        cond_col = condition_column or str(
            factors_ds.attrs.get("condition_key", "sample")
        )
        factors_adata = load_factors_to_anndata(
            factors_ds, adata=adata, condition_column=cond_col
        )
    else:
        raise TypeError(f"Unsupported factors type: {type(factors)}")

    grp_col = group_column or (
        "ALADstatus" if "ALADstatus" in factors_adata.obs.columns else ""
    )
    return factors_adata, cond_col, grp_col


def read_depth_corrected(adata: anndata.AnnData) -> anndata.AnnData:
    """Return a shallow copy of `adata` with read-depth corrected condition loadings.

    The correction is `utils.correct_conditions`.
    """
    corrected = copy.copy(adata)
    corrected.uns = {**adata.uns, "A": correct_conditions(adata)}
    return corrected


def run_saved_factors_anova(
    factors: str | Path | xr.Dataset | anndata.AnnData,
    adata: anndata.AnnData | None = None,
    sample_to_group: pd.Series | None = None,
    group_column: str | None = None,
    condition_column: str | None = None,
    control_label: str | None = None,
    other_label: str | None = None,
    levels: Sequence[str] | None = None,
    mapping: Mapping[str, str] | None = None,
    alpha: float = 0.05,
    correction: str | None = "fdr_bh",
    association_name: str | None = None,
    read_depth_correct: bool = True,
) -> pd.DataFrame:
    """Test every CPD component of a saved fit against one grouping of the conditions.

    Each component's condition loadings are compared across the groups by
    one-way ANOVA (see `anova_component_associations`). When `factors` is a
    file or Dataset of a registered dataset and `adata` is None, the
    single-cell data are loaded automatically.

    Parameters
    ----------
    factors : str, Path, xr.Dataset, or anndata.AnnData
        A factors file or Dataset, or an AnnData with the factors in ``uns``.
    adata : anndata.AnnData, optional
        The single-cell data the fit was made on, with the condition and
        group columns in ``obs``.
    sample_to_group : pd.Series, optional
        Group label of each condition, used instead of `group_column`.
    group_column : str, optional
        Column of ``adata.obs`` that holds each condition's group. Defaults to
        the dataset's group column, or ``ALADstatus`` when it exists.
    condition_column : str, optional
        Column of ``adata.obs`` that holds each cell's condition. Defaults to
        the column recorded in the factors file.
    control_label, other_label, levels, mapping
        How to recode the groups. See `prepare_group_labels`.
    alpha : float, default=0.05
        Significance threshold of the ``Significant`` column.
    correction : str, optional, default="fdr_bh"
        Multiple testing correction across components (see `adjust_pvalues`).
    association_name : str, optional
        Name to record in an ``Association`` column, alongside a
        ``GroupColumn`` column.
    read_depth_correct : bool, default=True
        Test the condition loadings after read-depth correction (see
        `utils.correct_conditions`). This needs the single-cell data. If
        False, test ``uns["A"]`` as it is.

    Returns
    -------
    pd.DataFrame
        One row per component, as returned by `anova_component_associations`.
    """
    factors_adata, cond_col, grp_col = _resolve_factors_and_metadata(
        factors,
        adata=adata,
        condition_column=condition_column,
        group_column=group_column,
    )
    if read_depth_correct:
        factors_adata = read_depth_corrected(factors_adata)

    if sample_to_group is None:
        target_grp_col = group_column or grp_col
        if not target_grp_col:
            raise ValueError(
                "group_column must be specified if sample_to_group is not provided."
            )
        sample_to_group = get_sample_to_group(factors_adata, cond_col, target_grp_col)

    processed_labels = prepare_group_labels(
        sample_to_group,
        levels=levels,
        mapping=mapping,
        control_label=control_label,
        other_label=other_label,
    )

    df = anova_component_associations(
        factors_adata,
        processed_labels,
        alpha=alpha,
        control_label=control_label,
        correction=correction,
    )
    if association_name is not None:
        df["Association"] = association_name
        df["GroupColumn"] = group_column or grp_col
    return df


def run_multiple_factors_anova(
    factors: str | Path | xr.Dataset | anndata.AnnData,
    associations: Sequence[dict[str, Any] | str],
    adata: anndata.AnnData | None = None,
    condition_column: str | None = None,
    alpha: float = 0.05,
    correction: str | None = "fdr_bh",
    global_correction: bool = False,
    read_depth_correct: bool = True,
) -> pd.DataFrame:
    """Test every CPD component of a saved fit against several groupings.

    Each association runs the test of `run_saved_factors_anova` on the same
    fit.

    Parameters
    ----------
    factors : str, Path, xr.Dataset, or anndata.AnnData
        A factors file or Dataset, or an AnnData with the factors in ``uns``.
    associations : Sequence[dict[str, Any] | str]
        The groupings to test. A string names an ``adata.obs`` column to test
        across all its levels. A dict needs a ``group_column`` key and can set
        ``name``, ``levels``, ``mapping``, ``control_label``, ``other_label``,
        ``alpha``, and ``correction``.
    adata : anndata.AnnData, optional
        The single-cell data the fit was made on.
    condition_column : str, optional
        Column of ``adata.obs`` that holds each cell's condition.
    alpha : float, default=0.05
        Significance threshold for associations that set none.
    correction : str, optional, default="fdr_bh"
        Multiple testing correction for associations that set none.
    global_correction : bool, default=False
        Correct across all associations and components together, with
        `correction` and `alpha`.
    read_depth_correct : bool, default=True
        Test read-depth corrected condition loadings. See
        `run_saved_factors_anova`.

    Returns
    -------
    pd.DataFrame
        One row per association and component, with ``Association`` and
        ``GroupColumn`` columns.
    """
    factors_adata, cond_col, _ = _resolve_factors_and_metadata(
        factors,
        adata=adata,
        condition_column=condition_column,
    )
    if read_depth_correct:
        factors_adata = read_depth_corrected(factors_adata)

    dfs: list[pd.DataFrame] = []
    for item in associations:
        if isinstance(item, str):
            assoc_dict: dict[str, Any] = {
                "name": item,
                "group_column": item,
                "alpha": alpha,
                "correction": correction,
            }
        elif isinstance(item, dict):
            assoc_dict = {
                "name": item.get("name", item["group_column"]),
                "group_column": item["group_column"],
                "levels": item.get("levels"),
                "mapping": item.get("mapping"),
                "control_label": item.get("control_label"),
                "other_label": item.get("other_label"),
                "alpha": item.get("alpha", alpha),
                "correction": item.get("correction", correction),
            }
        else:
            raise TypeError(f"Unsupported association item type: {type(item)}")

        sample_to_group = get_sample_to_group(
            factors_adata, cond_col, assoc_dict["group_column"]
        )
        processed_labels = prepare_group_labels(
            sample_to_group,
            levels=assoc_dict.get("levels"),
            mapping=assoc_dict.get("mapping"),
            control_label=assoc_dict.get("control_label"),
            other_label=assoc_dict.get("other_label"),
        )
        corr_to_use = None if global_correction else assoc_dict.get("correction")
        res = anova_component_associations(
            factors_adata,
            processed_labels,
            alpha=float(assoc_dict["alpha"])
            if assoc_dict.get("alpha") is not None
            else alpha,
            control_label=assoc_dict.get("control_label"),
            correction=corr_to_use,
        )
        res["Association"] = assoc_dict["name"]
        res["GroupColumn"] = assoc_dict["group_column"]
        dfs.append(res)

    combined_df = pd.concat(dfs, ignore_index=True)

    if global_correction:
        global_adj = adjust_pvalues(combined_df["P"].to_numpy(), method=correction)
        combined_df["PAdj"] = global_adj
        combined_df["Significant"] = [
            bool(padj < alpha) if np.isfinite(padj) else False for padj in global_adj
        ]

    return combined_df
