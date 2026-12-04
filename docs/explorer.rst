The CCC-RISE Explorer
=====================

The CCC-RISE Explorer is a Shiny app for interactively browsing the fits published in the CCC-RISE paper (see :doc:`references`): the acute lung allograft dysfunction (ALAD) cohort and the IBDverse Crohn's disease terminal ileum cohort. Where the :doc:`tutorial` fits a model and shows one view of each step, the Explorer lets you change the component, cell type, comparison, and display settings of every view on the paper's own fits.

Running the Explorer
--------------------

Install cccRISE with its dependencies (``shiny`` is among them), then launch the app from the root of the repository::

    git clone https://github.com/meyer-lab/cccRISE.git
    cd cccRISE
    uv sync
    uv run shiny run cccrise/app/app.py

Open http://127.0.0.1:8000 in a browser. ``--port`` serves on another port, and ``--reload`` restarts the app whenever its code changes, for development::

    uv run shiny run --reload --port 8050 cccrise/app/app.py

The app loads a cohort's per-cell tables the first time you select it, which takes a few seconds.

The app reads the paper's fitted factors and rank-selection sweeps from the paper's results directory, ``cccrise/data``. To read them from another checkout laid out the same way, set ``CCCRISE_RESULTS_DIR``::

    CCCRISE_RESULTS_DIR=/path/to/paper/cccrise/data uv run shiny run cccrise/app/app.py

Using the Explorer
------------------

The sidebar chooses the **Dataset** (the ALAD or IBD cohort) and the **CPD Component** that every per-component view shows. The tabs follow the workflow of the tutorial:

- **Rank Selection**: the RISE BiCV and CPD rank sweeps.
- **RISE Factors**: the RISE condition, eigen-state, and gene factor matrices.
- **CPD Factors**: the condition, sender, receiver, and LR pair factor matrices.
- **Component Explorer**: Interpretation steps to understand the communication represented by a component.
- **Summary Tables**: each cell type's mean sender and receiver loading on the component, and its LR pairs ranked by weight, as sortable tables.
