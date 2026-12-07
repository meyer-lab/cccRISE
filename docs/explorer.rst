The CCC-RISE Explorer
=====================

The CCC-RISE Explorer is a Shiny app for interactively browsing CCC-RISE fits: your own (see `Exploring your own results`_) and those published in the CCC-RISE paper (see :doc:`references`): the acute lung allograft dysfunction (ALAD) cohort and the IBDverse Crohn's disease terminal ileum cohort. Where the :doc:`tutorial` fits a model and shows one view of each step, the Explorer lets you change the component, cell type, comparison, and display settings of every view on any of these fits.

Running the Explorer
--------------------

Install cccRISE (``shiny`` is among its dependencies) and launch the app::

    pip install cccrise
    cccrise-explorer

Open http://127.0.0.1:8000 in a browser. ``--port`` serves on another port, and ``--host 0.0.0.0`` serves to other machines on your network. The app loads a dataset's per-cell tables the first time you select it, which takes a few seconds.

From a clone of the repository, run the same command through ``uv``, or run the app with ``shiny`` directly, whose ``--reload`` restarts it whenever its code changes::

    git clone https://github.com/meyer-lab/cccRISE.git
    cd cccRISE
    uv sync
    uv run cccrise-explorer
    uv run shiny run --reload --port 8050 cccrise/app/app.py

The paper's results
-------------------

The paper's fitted factors and rank-selection sweeps ship with the package, in ``cccrise/data``. To read them from another checkout laid out the same way, set ``CCCRISE_RESULTS_DIR``::

    CCCRISE_RESULTS_DIR=/path/to/paper/cccrise/data cccrise-explorer

The paper's per-cell tables (each cell's condition, cell type, RISE projections, and PaCMAP coordinates) are kept out of the package to keep it small. A clone reads them from the repository's ``app-data/`` directory. An installed package downloads them from the repository the first time a dataset is selected, at the release matching the installed version, and caches them in ``~/.cache/cccrise/`` (``$XDG_CACHE_HOME/cccrise/`` if set), one subdirectory per release; later sessions read the cache. If a download fails (for example, offline), the app shows that dataset's factor matrices only, with a notice in the sidebar.

To delete every downloaded table, for all releases, run::

    cccrise-prune-cache

The tables are downloaded again the next time they are needed. Pruning never touches a clone's ``app-data/`` or the tables of your own datasets.

From a clone with the paper's single-cell data, ``uv run cccrise-explorer-build`` rebuilds the paper's tables in ``app-data/`` (``--dataset alad`` or ``--dataset ibd`` rebuilds one).

Exploring your own results
--------------------------

The Explorer shows any CCC-RISE fit beside the paper's, described in a datasets config file. Download the example config, :download:`explorer_datasets.yaml`, which documents every field, and edit it to describe your data. Then:

1. Fit CCC-RISE as in the :doc:`tutorial`, saving the prepared cells it is fit on and the fit::

       adata = prepare_dataset(adata, condition_name="sample", ...)
       adata.write_h5ad("results/my_cohort.h5ad")
       fit = run_ccc_rise_workflow(adata, ..., condition_column="sample", doEmbedding=True)
       save_ccc_rise_fit("results/my_cohort_factors.nc", adata, fit, "sample")

   ``doEmbedding=True`` stores the PaCMAP embedding of each cell the Component Explorer draws. The ``.h5ad`` must hold exactly the cells, genes, and preprocessing the fit was made on. To show the rank-selection sweeps on the Rank Selection tab, save them as the :doc:`tutorial` does when choosing the ranks, and name them in the config (``rise_rank_file``, ``cpd_rank_file``)::

       save_rank_sweep("results/rise_rank.parquet", rise_sweep)
       save_rank_sweep("results/cpd_rank.parquet", cp_sweep, rise_rank=rise_rank)

2. Build the per-cell tables the app reads (once per fit; the app then no longer needs the ``.h5ad``)::

       cccrise-explorer-build --config explorer_datasets.yaml

3. Launch the app with the config::

       cccrise-explorer --config explorer_datasets.yaml

From a clone, prefix the commands with ``uv run``, or set ``CCCRISE_EXPLORER_DATASETS=explorer_datasets.yaml`` before ``shiny run``.

**The config file.** Each top-level key names one dataset, so one file can describe several; ``--dataset`` builds only the named ones. A dataset needs a ``label``, its ``factors_file`` and ``adata_file``, and its ``condition_col`` and ``celltype_col``; the rest (condition groupings and associations to test, color strips, cell type colors, per-cell subsampling, default selections, rank-selection sweeps) are optional. Relative paths are relative to the config file, and the per-cell tables are written to an ``app-data/`` directory beside it (``app_data_dir`` changes it). Your tables are only ever read from there, never downloaded. A dataset keyed ``alad`` or ``ibd`` replaces the paper's.

**What is optional.** The factors file and the two per-cell tables are all the app requires. Without the tables, it shows the factor matrices only; without a PaCMAP embedding, the Component Explorer leaves out its PaCMAP views; without sweeps, the Rank Selection tab says so. If the CPD sweep was run on a tensor built at a different RISE rank than the fit's, the tab warns. After refitting, re-run ``cccrise-explorer-build``.

Using the Explorer
------------------

The sidebar chooses the **Dataset** (the paper's ALAD and IBD cohorts, and any from your config) and the **CPD Component** that every per-component view shows. The tabs follow the workflow of the tutorial:

- **Rank Selection**: the RISE BiCV and CPD rank sweeps.
- **RISE Factors**: the RISE condition, eigen-state, and gene factor matrices.
- **CPD Factors**: the condition, sender, receiver, and LR pair factor matrices.
- **Component Explorer**: Interpretation steps to understand the communication represented by a component.
- **Summary Tables**: each cell type's mean sender and receiver loading on the component, and its LR pairs ranked by weight, as sortable tables.
