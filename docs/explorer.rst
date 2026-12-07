The CCC-RISE Explorer
=====================

The CCC-RISE Explorer is a Shiny app for browsing CCC-RISE fits. It shows the two fits from the CCC-RISE paper (see :doc:`references`): the acute lung allograft dysfunction (ALAD) cohort and the IBDverse Crohn's disease terminal ileum cohort. It can also show your own fits (see `Exploring your own results`_). The Explorer lets you change the component, cell type, comparison, and display settings of every view.

Running the Explorer
--------------------

Install cccRISE, which includes ``shiny``, and launch the app::

    pip install git+https://github.com/meyer-lab/cccRISE.git@main
    cccrise-explorer

Then open http://127.0.0.1:8000 in a browser. Use ``--port`` to serve on another port, or ``--host 0.0.0.0`` to serve to other machines on your network. The first time you select a dataset, the app takes a few seconds to load its per-cell tables.

From a clone of the repository, run the same command through ``uv``. To restart the app whenever its code changes, run it with ``shiny run --reload`` instead::

    git clone https://github.com/meyer-lab/cccRISE.git
    cd cccRISE
    uv sync
    uv run cccrise-explorer
    uv run shiny run --reload --port 8050 cccrise/app/app.py

The paper's results
-------------------

The paper's factors and rank-selection sweeps ship with the package in ``cccrise/data``. To read them from another checkout with the same layout, set ``CCCRISE_RESULTS_DIR``::

    CCCRISE_RESULTS_DIR=/path/to/paper/cccrise/data cccrise-explorer

The paper's per-cell tables hold the condition, cell type, RISE projections, and PaCMAP coordinates of each cell. They are too large to ship with the package:

- A clone reads them from the ``app-data/`` directory of the repository.
- An installed package downloads them from GitHub the first time you select a dataset. It downloads the release that matches the installed version and caches it in ``~/.cache/cccrise/``, or in ``$XDG_CACHE_HOME/cccrise/`` if that is set. Later sessions read the cache.
- If the download fails, for example when offline, the app shows only the factor matrices of that dataset and adds a notice to the sidebar.

To delete all downloaded tables, run::

    cccrise-prune-cache

The app downloads the tables again the next time it needs them. Pruning does not touch ``app-data/`` in a clone or the tables of your own datasets.

To rebuild the paper's tables in ``app-data/`` from the paper's single-cell data, run ``uv run cccrise-explorer-build`` from a clone. Add ``--dataset alad`` or ``--dataset ibd`` to rebuild only one of the datasets.

Exploring your own results
--------------------------

A datasets config file describes your fit. Download the example config, :download:`explorer_datasets.yaml`, which documents every field, and edit it to describe your data. Then:

1. Fit CCC-RISE as in the :doc:`tutorial`. Save the prepared cells and the fit::

       adata = prepare_dataset(adata, condition_name="sample", ...)
       adata.write_h5ad("results/my_cohort.h5ad")
       fit = run_ccc_rise_workflow(adata, ..., condition_column="sample", doEmbedding=True)
       save_ccc_rise_fit("results/my_cohort_factors.nc", adata, fit, "sample")

   The ``.h5ad`` must hold exactly the cells, genes, and pre-processing that the fit used. ``doEmbedding=True`` stores the PaCMAP embedding drawn by the Component Explorer tab. To show rank selection on the Rank Selection tab, save the sweeps as in the :doc:`tutorial` and name them in the config (``rise_rank_file`` and ``cpd_rank_file``)::

       save_rank_sweep("results/rise_rank.parquet", rise_sweep)
       save_rank_sweep("results/cpd_rank.parquet", cp_sweep, rise_rank=rise_rank)

2. Build the per-cell tables that the app reads. Do this once per fit. The app does not need the ``.h5ad`` afterward::

       cccrise-explorer-build --config explorer_datasets.yaml

3. Launch the app with the config::

       cccrise-explorer --config explorer_datasets.yaml

From a clone, prefix these commands with ``uv run``.

**The config file.** Each top-level key names one dataset, so one file can describe several sets of results. ``--dataset`` builds only the datasets you name. Each dataset needs a ``label``, a ``factors_file``, an ``adata_file``, a ``condition_col``, and a ``celltype_col``. All other fields are optional. They set condition groups and the associations to test, color strips, cell type colors, per-cell subsampling, default selections, and rank-selection sweeps. Paths are relative to the config file. The app writes the per-cell tables to an ``app-data/`` directory next to the config, or to ``app_data_dir`` if set. A dataset with the key ``alad`` or ``ibd`` replaces the paper's dataset.

**What is optional.** The app needs only the factors file to start. It can be run without the per-cell tables, the PaCMAP embedding, or the rank-selection sweeps.

Using the Explorer
------------------

The sidebar selects the **Dataset** and the **CPD Component** shown by every per-component view. The tabs follow the steps of the tutorial:

- **Rank Selection**: the RISE bi-cross-validation (BiCV) and CPD rank sweeps.
- **RISE Factors**: the RISE condition, eigen-state, and gene factors.
- **CPD Factors**: the condition, sender, receiver, and ligand–receptor (LR) pair factors.
- **Component Explorer**: views for interpreting the communication program of one component.
- **Summary Tables**: sortable tables of the mean sender and receiver weight of each cell type, and of the LR pairs ranked by loading.
