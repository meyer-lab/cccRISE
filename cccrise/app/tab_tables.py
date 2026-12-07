"""Server handlers for the Summary Tables tab of the CCC-RISE Explorer."""

import numpy as np
import pandas as pd
from shiny import render, ui

from cccrise.app.ui_helpers import NO_CELLS_NOTE, help_text, top_perc_slider
from cccrise.utils import celltype_component_association


def register_tables_tab(input, dataset) -> None:
    """Register Summary Tables tab outputs on the active Shiny session."""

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
