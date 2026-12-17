CCC-RISE Tutorial
=================

This tutorial runs the full CCC-RISE workflow on single-cell RNA sequencing (scRNA-seq) data, from raw counts to the interpretation. It uses the acute lung allograft dysfunction (ALAD) cohort from the CCC-RISE publication (see :doc:`references`). Each condition is one bronchoalveolar lavage (BAL) sample from a lung transplant recipient, and each sample is annotated with its ALAD status and six-month outcome.

The code blocks run in order. ``docs/generate_tutorial_figures.py`` runs each block and produces every figure on this page.

Installation
------------

Install cccRISE from GitHub::

    pip install git+https://github.com/meyer-lab/cccRISE.git@main

The cccRISE package is all you need to run CCC-RISE on your own data.

Pre-processing the Dataset
--------------------------

Input Requirements
^^^^^^^^^^^^^^^^^^

cccRISE takes an AnnData object with:

1. **Raw counts** in a sparse matrix, in ``X`` or ``raw.X``. Remove doublets and low-quality cells first. ``prepare_dataset`` (below) filters genes and normalizes the counts.
2. **A condition column** in ``obs`` that names the condition (e.g., the sample) of each cell. ``prepare_dataset`` converts it to the 0-indexed ``obs["condition_unique_idxs"]`` column used by RISE.

Import and Prepare the Dataset
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``prepare_dataset`` filters and normalizes raw counts. It takes parameters:

- ``X``: AnnData object containing raw count data in sparse matrix format
- ``condition_name``: Name of the column in ``X.obs`` that specifies experimental conditions for each cell
- ``gene_threshold``: Minimum mean expression threshold for gene filtering (genes with mean expression at or below this value are removed)
- ``normalize``: If True, normalizes and log-transforms the counts (default: False)

It then:

- Removes cells with 10 or fewer total counts.
- Removes genes whose mean count is at or below ``gene_threshold``.
- With ``normalize=True``, scales each cell to the median total count, scales each gene by its total, and applies log₁₀(1000x + 1).
- Adds ``obs["condition_unique_idxs"]`` and stores each gene's mean in ``var["means"]``.

Load the tutorial data with each BAL sample (``dsco_id``) as a condition::

    import anndata
    import pandas as pd
    from cccrise.import_data import (
        import_ligand_receptor_pairs,
        prepare_dataset,
    )

    SUBSET = False  # see Running the Tutorial Code

    path = "data/alad_tutorial_subset.h5ad" if SUBSET else "data/BAL-scRNAseq.raw.h5ad"
    X = anndata.read_h5ad(path)
    if "broad_cell_type" not in X.obs:
        celltypes = pd.read_parquet("data/alad_celltypes.parquet")
        X.obs["broad_cell_type"] = celltypes["broad_cell_type"].reindex(X.obs_names).to_numpy()
    X = prepare_dataset(X, condition_name="dsco_id", gene_threshold=0.001, normalize=True)
    X_raw = X.copy()  # the prepared cells, before any fit
    lr_pairs = import_ligand_receptor_pairs()

For your own data, read your raw counts and pass your condition column to ``prepare_dataset``.

Ligand–Receptor Pairs
^^^^^^^^^^^^^^^^^^^^^^

CCC-RISE scores interactions between the ligand–receptor (LR) pairs listed in a DataFrame. ``import_ligand_receptor_pairs()`` loads the human CellChat database (CellChatDB) used by the CCC-RISE publication (see :doc:`references`). You can also pass your own DataFrame, so long as it contains these columns:

- ``ligand`` and ``receptor``: gene names that match ``var_names`` in your AnnData. Join the subunits of a protein complex with ``&`` (e.g., ``ITGA4&ITGB7``).
- ``interaction_symbol``: a unique name for each pair. CCC-RISE stores it in ``uns["lr_pairs"]``.

For example::

    ligand        receptor   interaction_symbol
    GZMA          F2R        GZMA^F2R
    CD70          CD27       CD70^CD27
    ITGA4&ITGB7   VCAM1      ITGA4&ITGB7^VCAM1

Choosing the Rank
------------------

CCC-RISE fits two factorizations in sequence, and each needs a rank:

1. **RISE rank:** the number of eigen-states extracted from the expression data.
2. **CPD rank:** the number of components extracted from the communication tensor.

The variance explained (R²X) of a fit rises with every added component, so R²X alone cannot dictate rank. Instead, choose the RISE rank by how well a fit predicts held-out data, and the CPD rank by whether its components stay distinct and reproducible.

RISE Rank Selection
^^^^^^^^^^^^^^^^^^^

**What is RISE?**

RISE (Reduction and Insight in Single-cell Exploration) is an unsupervised, tensor-based computational method designed for the integrative analysis of scRNA-seq data across multiple experimental conditions, such as drug treatments, patient cohorts, or time points. Built upon the PARAFAC2 tensor decomposition framework, RISE preserves the inherent three-dimensional structure of multi-condition single-cell data—conditions by cells by genes—instead of flattening it into a conventional two-dimensional matrix. The RISE rank determines how many latent patterns (eigen-states) are extracted before computing CCC scores.

**Evaluate RISE Ranks**

Compare RISE ranks by bi-cross-validation (BiCV). Each BiCV repeat holds out half of the cells and half of the genes, fits RISE to the rest, and scores the prediction of the held-out block. The tutorial uses the published settings: ten repeats per rank, with each fit compressed to a subspace sized for the largest rank. The tutorial stops at 25, because higher ranks take hours and lie well past the peak. Choose the rank at which the held-out R²X peaks::

    import matplotlib.pyplot as plt
    import numpy as np
    from scrise.rank_selection import bicv
    from cccrise.ccc_rise import RISE_COMPRESSION_OPTIONS, RISE_FIT_OPTIONS
    from cccrise.rank_selection import save_rank_sweep
    import tutorial_plotting as plotting
    import tutorial_style as style

    style.apply_style()

    rise_sweep = bicv(
        X,
        ranks=list(range(1, 26)),
        n_repeats=10,
        random_state=42,
        tolerance=1e-8,
        max_iter=300,
        compress=True,
        compression_kwarg=RISE_COMPRESSION_OPTIONS,
        parafac2_kwarg=RISE_FIT_OPTIONS,
        condition_key="dsco_id",
    )
    held_out = rise_sweep.query("Metric == 'BiCV R2X'").groupby("Rank")["R2X"].mean()
    rise_rank = int(held_out.idxmax())
    save_rank_sweep("rise_rank.parquet", rise_sweep)

    fig, ax = plotting.subplots(1, "square")
    plotting.plot_rise_rank(rise_sweep, ax, rank=rise_rank)
    plt.show()

.. image:: _static/tutorial_images/rise_rank.png
   :width: 237px
   :align: center

**Interpretation**:

- **Fit and BiCV train R²X** rise with every added eigen-state, so they cannot dictate the choice of rank.
- **BiCV test R²X** measures the prediction of held-out cells and genes. It peaks or plateaus near the rank that generalizes, then falls once additional eigen-states fit noise. The dashed line marks the chosen rank.

CPD Rank Selection
^^^^^^^^^^^^^^^^^^

**Input Data**

For every condition and LR pair, CCC-RISE scores communication pairwise between all eigen-states. LR interactions are scored by the product of the sender's ligand expression and the receiver's receptor expression. These scores form the input for CPD: a four-dimensional communication tensor with modes conditions by sender eigen-states by receiver eigen-states by LR pairs.

**What is CPD?**

Canonical Polyadic Decomposition (CPD) is a dimensionality reduction technique analogous to Principal Component Analysis (PCA), but instead of decomposing matrices into principal components, CPD decomposes higher-order tensors into rank-one tensors. Each rank-one tensor is a component that represents a pattern of variation across the modes of the tensor.

CCC-RISE uses CPD to decompose the 4D communication tensor into components that describe variation across conditions, sender eigen-states, receiver eigen-states, and LR pairs. Each component thus represents a single communication pattern. The CPD rank sets the number of components/communication patterns extracted from the communication tensor.

**Evaluate CPD Ranks**

Fit RISE at the chosen rank and build the communication tensor. Then, fit CPD at every rank up to the RISE rank from ten seeded starts. For each start, ``start_sweep`` records the fit R²X and the largest cosine similarity between the LR pair factors of any two components. ``distinct_minima`` groups these fits that reach the same solution, defined as a factor match score (FMS) of at least 0.95::

    from cccrise.ccc_rise import calculate_interaction_tensor, fit_rise
    from cccrise.rank_selection import distinct_minima, start_sweep

    X, _ = fit_rise(X, rise_rank, n_iter_max=300, tolerance=1e-8, random_state=42)
    tensor, _ = calculate_interaction_tensor(X, lr_pairs)
    cpd_sweep, start_fms = start_sweep(
        tensor, list(range(1, rise_rank + 1)), list(range(42, 52)), n_iter_max=4000, tol=1e-12
    )
    minima = distinct_minima(start_fms, cpd_sweep.set_index(["Rank", "Seed"])["FitR2X"])

Two conditions dictate the optimal rank. First, the LR pair factors of two components should not be collinear (\|cosine\| of 0.9 or more). Second, every start should reach the same solution. Choose the largest rank that meets both and lies below the first collinear rank::

    agree = minima.query("Order == 1").set_index("Rank")["Starts"] == 10
    collinear = cpd_sweep.groupby("Rank")["MaxCosD"].max().fillna(0) >= 0.9
    first_collinear = collinear.index[collinear].min() if collinear.any() else np.inf
    cpd_rank = int(agree.index[agree & (agree.index < first_collinear)].max())
    save_rank_sweep("cpd_rank.parquet", cpd_sweep, rise_rank=rise_rank, start_fms=start_fms)

    fig, ax = plotting.subplots(3, "square")
    plotting.plot_cpd_fit_r2x(plotting.production_fits(cpd_sweep), ax[0], rank=cpd_rank)
    plotting.plot_start_boxes(ax[1], cpd_sweep.query("Rank > 1"), "MaxCosD", minima, rank=cpd_rank)
    plotting.plot_minima_table(ax[2], minima, rank=cpd_rank)
    plt.show()

.. image:: _static/tutorial_images/cpd_rank.png
   :width: 666px
   :align: center

**Interpretation**:

- **Fit R²X** (left) rises with every added component, so it cannot dictate the choice of rank.
- **LR pair collinearity** (middle) shows the largest \|cosine\| between the LR pair factors of two components. Close to 1, two components are near-duplicates, so additional components split existing programs instead of finding new ones.
- **Agreement between starts** (middle and right) colors each start by whether it reaches its rank's most common solution. Where starts disagree, the solution depends on the initialization, so its components are not reproducible.
- **Starts reaching each solution** (right) counts the starts that reach each distinct solution. The most common solution is blue, and the others are stacked above it in grey. The triangle marks the chosen rank.


Running the Factorization
--------------------------

With both ranks chosen, run the full workflow. ``run_ccc_rise_workflow`` fits RISE to the expression data, builds the communication tensor, and fits CPD to the tensor::

    from cccrise import run_ccc_rise_workflow

    fit = run_ccc_rise_workflow(
        adata=X,
        rise_rank=rise_rank,
        cpd_rank=cpd_rank,
        lr_pairs=lr_pairs,
        rise_n_iter_max=300,
        cpd_n_iter_max=4000,
        rise_tol=1e-8,
        cpd_tol=1e-12,
        condition_column="dsco_id",
        random_state=42,
        do_embedding=True,
    )
    X, r2x = fit["adata"], fit["r2x_cpd"]

    print(f"Variance Explained (R²X): {r2x:.4f}")

**Parameters**

- ``adata``: the prepared AnnData.
- ``rise_rank``, ``cpd_rank``: the RISE and CPD ranks. ``cpd_rank`` defaults to ``rise_rank``.
- ``lr_pairs``: the LR pairs to score.
- ``condition_column``: the condition column in ``obs`` (default ``"sample"``).
- ``rise_n_iter_max``, ``cpd_n_iter_max``, ``rise_tol``, ``cpd_tol``: the iteration limits and convergence tolerances of the two fits (keyword-only, with defaults ``300``, ``4000``, ``1e-8``, and ``1e-12``).
- ``random_state``: the seed for RISE, CPD, and PaCMAP (default None).
- ``communication_score``, ``hill_k``: the LR scoring function (default ``"expression_product"``) and the constant of the Hill score (used only for ``"expression_hill"``; default 0.5).
- ``complex_sep``: the separator of complex subunits in ``lr_pairs`` (default ``"&"``).
- ``do_embedding``: compute a PaCMAP embedding of the RISE projections for plotting (default False).
- ``backend``: the RISE backend, ``"cpu"``, ``"cupy"``, or ``"mlx"``. The default (None) detects one.
- ``compress``: fit RISE in a compressed subspace of genes and cells (default False). CPD is never compressed.
- ``cpd_device``, ``cpd_dtype``: the device and precision of the CPD fit. The default uses the GPU if there is one, in float32.
- ``keep_tensor``: return the communication tensor (default False).

**Outputs**

The function returns a dict with the keys ``adata``, ``tensor`` (None unless ``keep_tensor``), ``filtered_lr_pairs``, ``cpd_weights``, ``cpd_factors``, ``r2x_rise``, ``r2x_cpd``, and ``diagnostics``. The diagnostics report the collinearity of the CPD components. The AnnData stores the factors in ``uns`` and the per-cell results in ``obsm``:

- ``uns["A"]``: condition factor (conditions by components).
- ``uns["B"]``, ``uns["C"]``: sender and receiver eigen-state factors (eigen-states by components).
- ``uns["D"]``: LR pair factor (LR pairs by components).
- ``uns["weights"]``: component weights.
- ``uns["lr_pairs"]``: names of the LR pairs that were scored.
- ``uns["r2x"]``: R²X of the CPD fit.
- ``obsm["projections"]``: RISE projections of each cell (cells by eigen-states).
- ``obsm["sc_B"]``, ``obsm["rc_C"]``: per-cell sender and receiver weights (cells by components).
- ``obsm["PaCMAP"]``: PaCMAP embedding (cells by 2), added only when ``do_embedding=True``.

Saving and Loading Factor Models with NetCDF
--------------------------------------------

Instead of saving the full AnnData, which can take several gigabytes, save the RISE and CPD factors to a NetCDF file of a few megabytes. The file also records a fingerprint of the fit's cells. To load it, pass the same prepared cells, and ``load_factors_to_anndata`` recomputes the RISE projections and per-cell weights::

    from cccrise.factors import load_factors_to_anndata, save_ccc_rise_fit

    save_ccc_rise_fit("study_factors.nc", X, fit, condition_column="dsco_id")

    X_projected = load_factors_to_anndata(
        "study_factors.nc", adata=X_raw, condition_column="dsco_id", do_embedding=True
    )

Evaluating Factor Stability
---------------------------

There are many ways to evaluate a fit's robustness, which are described in the publication (see :doc:`references`). The first step is to check that the factors are stable under different initialization seeds. **Seed refits** fit the same data from another random seed, measuring how far components move under the fitting algorithm's own randomness. Each refit's components are matched to the original fit's by the factor match score (FMS): the product, over the compared factor modes, of the cosine between matched components. Similarly, **jackknife refits** leave one patient out and refit RISE and CPD. While some patient-dependence is expected, this analysis can guide interpretation by measuring how much any one patient shapes each component. Each analysis leaves out certain modes that will necessarily change from fit to fit. Seed refits leave out eigen-states, and jackknife refits leave out eigen-states and conditions. The paper refits 100 times from new seeds and leaves out every patient in turn; for the tutorial, five refits of each kind keep the run short::

    import pandas as pd
    from cccrise.rank_selection import per_component_fms
    from cccrise.resampling import (
        jackknife_units,
        leave_out_patient,
        replicate_seed,
    )

    def model_factors(adata, fit):
        rise = [adata.uns["Pf2_A"], adata.uns["Pf2_B"], np.asarray(adata.varm["Pf2_C"])]
        return {"RISE": rise, "CPD": fit["cpd_factors"]}

    # Factor modes left out of each model's comparison on each kind of refit
    skip_modes = {
        ("RISE", "seed_only"): (1,),
        ("CPD", "seed_only"): (1, 2),
        ("RISE", "jackknife"): (0, 1),
        ("CPD", "jackknife"): (0, 1, 2),
    }
    reference = model_factors(X, fit)
    left_out = np.random.default_rng(42).choice(jackknife_units(X, "patient_id"), 5, False)
    rows = []
    for axis in ("seed_only", "jackknife"):
        for replicate in range(5):
            if axis == "seed_only":
                data = X.copy()
            else:
                data = leave_out_patient(X, "patient_id", left_out[replicate])
            refit = run_ccc_rise_workflow(
                adata=data,
                rise_rank=rise_rank,
                cpd_rank=cpd_rank,
                lr_pairs=lr_pairs,
                rise_n_iter_max=300,
                cpd_n_iter_max=4000,
                rise_tol=1e-8,
                cpd_tol=1e-12,
                condition_column="dsco_id",
                random_state=replicate_seed(42, replicate),
            )
            for model, factors in model_factors(refit["adata"], refit).items():
                match = per_component_fms(
                    reference[model], factors, skip_modes=skip_modes[model, axis]
                )
                rows.append(match.assign(Model=model, Axis=axis, Replicate=replicate))
    fms = pd.concat(rows, ignore_index=True)

    fig, axes = plotting.subplots(3, "square")
    plotting.plot_component_fms(axes[0], fms, "RISE", "jackknife")
    plotting.plot_component_fms(axes[1], fms, "CPD", "jackknife")
    plotting.plot_aggregate_fms(axes[2], fms)
    plt.show()

.. image:: _static/tutorial_images/factor_stability.png
   :width: 666px
   :align: center

**Interpretation**:

- **Per-component FMS** (left, RISE; center, CPD) shows how well each component matches across the jackknife refits. A component near 1 does not depend on which patients are included.
- **Aggregate FMS** (right) shows the mean FMS over components for each seed and jackknife refit. Low FMS across seed refits points to overfitting (see `CPD Rank Selection`_).

Visualizing the Factors
------------------------

Overview of the Four Factors
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

CCC-RISE decomposes CCC into four factor matrices, each revealing different aspects of each communication pattern.

1. **Factor A (Condition)**: shows how each experimental condition (e.g., patient sample, time point) contributes to each component.
2. **Factor B (Sender Cell Eigen-state)**: represents sender cell patterns in the latent RISE space.
3. **Factor C (Receiver Cell Eigen-state)**: represents receiver cell patterns in the latent RISE space.
4. **Factor D (LR Pairs)**: shows which LR pairs drive each communication pattern.

Visualize the Factors
^^^^^^^^^^^^^^^^^^^^^

Plot each factor matrix with each component divided by its largest magnitude, keeping only the LR pairs whose largest loading exceeds ``lr_weight``::

    from tutorial_plotting import plot_cpd_factor_heatmaps

    fig, axes = plotting.subplots(4, "tall")
    plot_cpd_factor_heatmaps(X, axes, condition_col="dsco_id", lr_weight=0.15)
    plt.show()

.. image:: _static/tutorial_images/cpd_factors.png
   :width: 732px
   :align: center

Interpret the Factors
^^^^^^^^^^^^^^^^^^^^^

- **Factor A (Condition)**: Rows are samples, grouped by the component they load most heavily on. High values indicate which samples are enriched in each communication pattern.

- **Factor B (Sender Eigen-state)**: Each row is a RISE eigen-state, each column a CPD component, showing which latent sender cell states participate in each component.

- **Factor C (Receiver Eigen-state)**: Similar to Factor B but for receiver cells.

- **Factor D (LR Pairs)**: Shows which LR interactions drive each component. Only top-weighted pairs are displayed for clarity.

Visualize Cell Projections with PaCMAP
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The RISE projections place the cells of every condition in one shared space. Embed them in two dimensions with PaCMAP and color the cells by cell type and by ALAD status::

    from tutorial_plotting import pacmap_axes, plot_categorical_scatter, plot_celltype_points

    fig, axes = plotting.subplots(2, "pacmap")
    points = np.asarray(X.obsm["PaCMAP"])
    plot_celltype_points(axes[0], X, "alad", "broad_cell_type", points)
    outcome = X.obs["ALADstatus"].astype(str).to_numpy()
    colors = dict(zip(sorted(set(outcome)), style.CATEGORICAL))
    plot_categorical_scatter(axes[1], points, outcome, colors)
    for ax in axes:
        pacmap_axes(ax)
    plt.show()

.. image:: _static/tutorial_images/pacmap.png
   :width: 496px
   :align: center

Interpreting a Component
-------------------------

Associate Components with Outcome
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The condition loadings of a component describe each sample's involvement in that communication program. These sample loadings are the unit for testing associations with a phenotype. ``run_saved_factors_anova`` first corrects each loading for the total normalized expression of its sample. It then tests each component against six-month outcome (stable, ALAD-recovered, chronic lung allograft dysfunction (CLAD), or died) by one-way ANOVA, with Benjamini–Hochberg correction across components::

    from cccrise.anova import run_saved_factors_anova

    samples = X.obs.drop_duplicates("dsco_id")["6monthcondition"].value_counts()
    levels = list(samples.index[samples >= 2])  # testable outcome groups
    anova = run_saved_factors_anova(
        X, group_column="6monthcondition", condition_column="dsco_id", levels=levels
    )
    component = int(anova.loc[anova["P"].idxmin(), "Component"])

    fig, axes = plotting.subplots(2, "square")
    plotting.plot_association_effect_sizes(anova, axes[0], highlight_component=component)
    plotting.plot_category_component_weights(
        X, component, "6monthcondition", axes[1], xlabel="Six-month outcome",
        levels=levels, anova_df=anova, patient_column="patient_id"
    )
    plt.show()

.. image:: _static/tutorial_images/outcome_association.png
   :width: 448px
   :align: center

**Interpretation**:

- **Effect sizes** (left) show η² for each component, the fraction of variance in its loadings explained by outcome. A star marks an adjusted p below 0.05.
- **Loadings by outcome** (right) show the loading of the highlighted component in each sample. A shift between groups means the program rises or falls with outcome.

The highlighted component is used below as a model to demonstrate how a component is interpreted.

Visualize Per-Cell Weights
^^^^^^^^^^^^^^^^^^^^^^^^^^

Multiplying the RISE projections of a cell by the sender or receiver eigen-state factor of a component gives the per-cell sender or receiver weight. Overlaying these weights onto the single-cell PaCMAP embeddings shows which cells are participating as senders or receivers. Plotting the sender and receiver weights of a component against each other quantifies the relationship between the sender and receiver cells::

    from tutorial_plotting import plot_value_pacmap

    fig, axes = plotting.subplots(3, "square", colorbars=True)
    for ax, key, role in zip(axes, ["sc_B", "rc_C"], ["Sender", "Receiver"]):
        values = X.obsm[key][:, component - 1]
        plot_value_pacmap(X, values, ax, f"Cmp. {component} {role} Cells", "Weight", 99)
    eigenstate = int(np.argmax(np.abs(X.uns["B"][:, component - 1]))) + 1
    plotting.plot_sender_receiver_scatter(axes[2], X, component, eigenstate)
    plt.show()

.. image:: _static/tutorial_images/component_pacmap.png
   :width: 828px
   :align: center

**Interpretation**:

- **Sender and receiver weights** (left, center): red cells send or receive the signals of the component most strongly.
- **Sender against receiver weight** (right): cells along the diagonal both send and receive, which suggests signaling within one population. Cells high on only one axis mark separate sender and receiver populations. The model component exhibits near-perfect linear correlation between senders and receivers, suggesting that the same cells participate in both roles.

Component Weights by Cell Type
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Summarize the per-cell weights within each annotated cell type, here as their mean (``cccrise.utils.celltype_component_association`` also offers effect sizes and enrichment among the most heavily weighted cells)::

    from tutorial_plotting import plot_celltype_association

    fig, axes = plotting.subplots(2, "rect")
    for ax, role in zip(axes, ["sender", "receiver"]):
        plot_celltype_association(X, ax, role, "broad_cell_type", "mean", 10)
    plt.show()

.. image:: _static/tutorial_images/celltype_association.png
   :width: 599px
   :align: center

**Interpretation**: the heatmaps show the mean sender (left) and receiver (right) weight of each cell type on every component, scaled to the largest absolute value across the matrix. Red cell types are the main senders and receivers of a component. Cell types are only a summary, because the weights vary from cell to cell within each type.

Analyze Top LR Pairs per Component
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Rank the LR pairs by their loading on the component and label the top pairs::

    from tutorial_plotting import plot_lr_rank

    fig, ax = plotting.subplots(1, "narrow_rect")
    plot_lr_rank(X, component, ax, 10, False, 10, (style.COLORS["emphasis"], "grey"))
    plt.show()

.. image:: _static/tutorial_images/lr_rank.png
   :width: 269px
   :align: center

**Interpretation**: the plot shows the loading of every LR pair, sorted from largest to smallest. A steep head and a long flat tail mean that a few LR pairs define the component.

Taken together, the condition associations, single-cell distributions, and top LR pairs define each communication program.

The published work gives further examples of interpretation (see :doc:`references`). These include defining sender and receiver groups by thresholding their weights, comparing the gene expression of the groups, and testing whether the top LR pairs of a component co-vary across samples.

Running the Tutorial Code
-------------------------

The tutorial uses the ALAD cohort of the CCC-RISE paper. It contains scRNA-seq of 47 BAL samples from 45 lung transplant recipients, about 51,000 cells after filtering. Each sample is annotated with its ALAD status and six-month outcome, and each cell with its type.

**Downloading the data.** The data will be deposited in the Gene Expression Omnibus (GEO) under accession `GSETBD <https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSETBD>`_ (placeholder: not yet public). Download the count matrix, ``BAL-scRNAseq.raw.h5ad``, and move it to ``docs/data/`` in your copy of the repository::

    git clone https://github.com/meyer-lab/cccRISE.git
    mkdir -p cccRISE/docs/data
    mv BAL-scRNAseq.raw.h5ad cccRISE/docs/data/

**Building the tutorial.** The tutorial code needs plotting and rank-selection packages that cccRISE does not install by default. From your copy of the repository, install cccRISE with its ``tutorial`` extra, which adds them::

    cd cccRISE
    uv sync --extra tutorial

On a machine with an NVIDIA GPU, run ``uv sync --extra tutorial --extra gpu``. Then, run the tutorial from ``docs/``, so that Python finds ``tutorial_plotting.py`` and ``tutorial_style.py``::

    cd docs
    uv run python generate_tutorial_figures.py

The script runs every code block in order and saves the figures to ``docs/_static/tutorial_images/``.

**Subsetting the data.** By default, the tutorial runs on the full cohort, so its fit matches the paper's. However, rank selection and the stability refits are then slow. Alternatively, the tutorial can be run using a subset of the ALAD cohort. The subset takes the first sample of each patient and keeps it if it has at least 700 cells. This leaves 25 samples (10 control, 7 ALAD-recovered, and 8 ALAD-declined). It draws 700 random cells from each sample. It keeps the 2,000 most variable genes plus every gene in CellChatDB, 2,333 genes in all. The tutorial runs much faster on the subset, but its ranks, components, and associations differ from the paper's. For a faster run, build the subset once from ``docs/`` and re-build the tutorial figures (this writes ``docs/data/alad_tutorial_subset.h5ad``, about 9 MB)::

    uv run python generate_tutorial_subset.py
    uv run python generate_tutorial_figures.py --subset

Next Steps
----------

The CCC-RISE publication (see :doc:`references`) describes the method in detail and applies it to a second cohort. The CCC-RISE Explorer (see :doc:`explorer`) lets you browse fits interactively.
