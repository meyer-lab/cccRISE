"""Shiny app to explore CCC-RISE fits.

Run it with `cccrise-explorer [--config DATASETS.yaml]`. While developing, run
    [CCCRISE_EXPLORER_DATASETS=DATASETS.yaml] shiny run --reload cccrise/app/app.py
"""

from shiny import App, reactive, render, ui
from shiny.types import SilentException

from cccrise.app.data import load_dataset
from cccrise.app.tab_explorer import register_explorer_tab
from cccrise.app.tab_factors import register_factors_tab
from cccrise.app.tab_rank import register_rank_tab
from cccrise.app.tab_tables import register_tables_tab
from cccrise.app.ui_helpers import (
    APP_CSS,
    DATASET_CHOICES,
    NO_CELLS_NOTE,
    configure_matplotlib,
    help_text,
)

configure_matplotlib()

app_ui = ui.page_sidebar(
    ui.sidebar(
        ui.input_select(
            "dataset",
            "Dataset",
            choices=DATASET_CHOICES,
            selected="alad"
            if "alad" in DATASET_CHOICES
            else next(iter(DATASET_CHOICES), None),
        ),
        ui.input_slider("component", "CPD Component", min=1, max=6, value=1, step=1),
        ui.output_ui("projections_notice"),
        width=280,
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
                "Condition loadings (A) and top gene loadings (C) of the RISE "
                "fit. Conditions are grouped by their labels in the colored "
                "strips, and genes by the eigen-state on which they load most "
                "strongly. [[Top Genes]] sets how many genes are shown."
            ),
            ui.input_slider(
                "n_genes",
                "Top Genes (by max |loading|)",
                min=20,
                max=150,
                value=50,
                step=10,
            ),
            ui.output_ui("rise_factor_ui"),
        ),
        ui.nav_panel(
            "CPD Factors",
            help_text(
                "Condition (A), sender eigen-state (B), receiver eigen-state "
                "(C), and ligand–receptor (LR) pair (D) loadings of the CPD "
                "fit. Rows are grouped by the component on which they load "
                "most strongly. [[LR Factor Trim Threshold]] hides pairs whose "
                "largest absolute loading does not exceed it."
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


def server(input):
    @reactive.calc
    def dataset():
        try:
            return load_dataset(input.dataset())
        except FileNotFoundError as exc:
            ui.notification_show(str(exc), type="error", duration=None)
            # Blanks every output that needs the dataset
            raise SilentException from exc

    @reactive.calc
    def rise_rank():
        return int(dataset().adata.uns["B"].shape[0])

    @reactive.calc
    def cpd_rank():
        return int(dataset().adata.uns["A"].shape[1])

    @reactive.effect
    @reactive.event(cpd_rank)
    def _sync_component_slider():
        # Gated on cpd_rank (only changes when the dataset does) rather than
        # running on every component-slider tick to avoid client-side racing.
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

    register_rank_tab(dataset, rise_rank, cpd_rank)
    register_factors_tab(input, dataset)
    register_explorer_tab(input, dataset, rise_rank, cpd_rank)
    register_tables_tab(input, dataset)


app = App(app_ui, server)
