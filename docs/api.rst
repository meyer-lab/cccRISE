API Reference
=============

This page lists the public functions of cccRISE and its command-line runners. See :doc:`tutorial` for how the functions fit together.

Core Functions
--------------

Pre-processing
~~~~~~~~~~~~~~

.. py:module:: cccrise.import_data

.. py:function:: prepare_dataset(X: anndata.AnnData, condition_name: str, geneThreshold: float, normalize: bool = False)
   :module: cccrise.import_data

   Filter and normalize raw counts for CCC-RISE.

   The counts come from ``X.raw.X`` when ``X`` has a raw layer, and from ``X.X`` otherwise. The function keeps cells with more than 10 total counts and genes whose mean count is above ``geneThreshold``. It replaces ``X.X`` on the object you pass in, so keep a copy if you still need the input.

   :param X: Single-cell data with non-negative counts in a sparse matrix.
   :type X: anndata.AnnData
   :param condition_name: Column of ``X.obs`` that holds each cell's condition.
   :type condition_name: str
   :param geneThreshold: Minimum mean count of a gene across cells. Genes at or below it are removed.
   :type geneThreshold: float
   :param normalize: Scale each cell to the median total count, divide each gene by its total, and apply log₁₀(1000x + 1). If False (the default), keep the filtered counts.
   :type normalize: bool, optional
   :returns: The filtered data, with ``obs["condition_unique_idxs"]`` (see ``add_cond_idxs``) and the gene means in ``var["means"]``.
   :rtype: anndata.AnnData

.. py:function:: import_ligand_receptor_pairs(filename: str | Path = LR_PAIRS_PATH, update_interaction_names: bool = True)
   :module: cccrise.import_data

   Load the ligand–receptor (LR) pairs scored by CCC-RISE.

   The default file is the human CellChatDB resource bundled with cccRISE. Each complex lists its subunits joined by ``&`` (e.g., ``CD74&CD44``). Results are cached, so every call with the same arguments returns the same DataFrame. Copy it before you edit it.

   :param filename: Parquet file of LR pairs. Defaults to the bundled CellChatDB file.
   :type filename: str or Path, optional
   :param update_interaction_names: Fill the ``ligand`` and ``receptor`` columns with uppercase gene symbols (default True).
   :type update_interaction_names: bool, optional
   :returns: One row per LR pair, with the gene symbols in ``ligand`` and ``receptor``.
   :rtype: pd.DataFrame

.. py:function:: add_cond_idxs(X: anndata.AnnData, condition_key: str)
   :module: cccrise.import_data

   Number the conditions of an AnnData from 0, in sorted label order.

   RISE and CPD order their condition mode by these indices. ``X`` is modified in place.

   :param X: Single-cell data.
   :type X: anndata.AnnData
   :param condition_key: Column of ``X.obs`` that holds each cell's condition.
   :type condition_key: str
   :returns: ``X``, with the index of each cell's condition in ``obs["condition_unique_idxs"]``.
   :rtype: anndata.AnnData

Factor Storage & Reconstruction (xarray / NetCDF)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. py:module:: cccrise.factors

.. py:function:: factors_to_xarray(cpd_factors: list[np.ndarray], cpd_weights: np.ndarray, filtered_lr_pairs: pd.DataFrame | list[str] | np.ndarray, condition_names: list[str] | np.ndarray, gene_names: list[str] | np.ndarray | None = None, pf2_factors: list[np.ndarray] | None = None, pf2_weights: np.ndarray | None = None, r2x_cp: float | None = None, r2x_pf2: float | None = None, attrs: dict | None = None)
   :module: cccrise.factors

   Collect the RISE and CPD factors of a fit in an xarray Dataset.

   Each factor is labeled by its conditions, eigen-states, components, LR pairs, and genes. Most users should call ``save_ccc_rise_fit``, which builds this Dataset from a fit and saves it.

   :param cpd_factors: The condition, sender, receiver, and LR pair factors of the CPD fit.
   :param cpd_weights: CPD component weights.
   :param filtered_lr_pairs: Labels of the LR pairs, in the order of the LR pair factor.
   :param condition_names: Labels of the conditions, in the order of the condition factor.
   :param gene_names: Gene labels. The RISE gene factor is stored only when they are given.
   :param pf2_factors: The RISE factors ``Pf2_A``, ``Pf2_B``, and ``Pf2_C``.
   :param pf2_weights: RISE component weights.
   :param r2x_cp: R²X of the CPD fit.
   :param r2x_pf2: R²X of the RISE fit.
   :param attrs: Extra attributes to store, e.g., the dataset name.
   :returns: The factors as float32 arrays, with the ranks and R²X values in ``attrs``.
   :rtype: xr.Dataset

.. py:function:: save_factors_netcdf(ds: xr.Dataset, filepath: str | Path)
   :module: cccrise.factors

   Save a factors Dataset to a NetCDF file of a few MB. Float arrays are stored as float32, except float16 arrays such as the stored PaCMAP embedding.

.. py:function:: save_ccc_rise_fit(path: str | Path, adata: anndata.AnnData, cp_fit: dict, condition_column: str, attrs: dict | None = None)
   :module: cccrise.factors

   Save a CCC-RISE fit to a NetCDF factors file. Pass the AnnData the fit was made on and the dict returned by ``run_ccc_rise_workflow``. Load the file with ``load_factors_to_anndata``.

   The file does not store the RISE projections. Instead, it records a fingerprint of the cells and gene means of the fit, and ``compute_cell_projections`` recomputes the projections from the same data. The PaCMAP embedding cannot be recomputed exactly, so it is stored in float16 when ``adata`` has one.

.. py:module:: cccrise.rank_selection

.. py:function:: save_rank_sweep(path: str | Path, sweep: pd.DataFrame, rise_rank: int | None = None, attrs: dict | None = None)
   :module: cccrise.rank_selection

   Save a rank-selection sweep to the parquet file the CCC-RISE Explorer reads (see :doc:`explorer`). The sweep is a RISE ``bicv`` table or the first table ``start_sweep`` returns. For a CPD sweep, pass the RISE rank of the communication tensor as ``rise_rank``. Read it and any extra ``attrs`` back with ``pd.read_parquet(path).attrs``.

.. py:function:: compute_cell_projections(factors_ds: xr.Dataset, adata: anndata.AnnData)
   :module: cccrise.factors

   Recompute the RISE projections of each cell from a stored RISE fit. ``adata`` must be the data the fit was made on, which is checked against the fingerprint in the file. A sparse ``adata.X`` is never made dense.

.. py:function:: add_fit_fingerprint(ds: xr.Dataset, adata: anndata.AnnData)
   :module: cccrise.factors

   Record which data a RISE fit was made on in its factors Dataset. The fingerprint is a hash of the cell IDs and the gene means. ``compute_cell_projections`` requires both and checks them against its input.

.. py:function:: load_factors_netcdf(filepath: str | Path)
   :module: cccrise.factors

   Load a factors Dataset from a NetCDF file into memory.

.. py:function:: load_factors_to_anndata(factors_ds: xr.Dataset | str | Path, adata: anndata.AnnData | None = None, condition_column: str | None = None, do_embedding: bool = False, random_state: int | None = 42)
   :module: cccrise.factors

   Load a CCC-RISE fit into an AnnData.

   The CPD factors go to ``uns`` as ``A`` to ``D``, with ``weights``, ``lr_pairs``, and the CPD R²X as ``r2x``. If you pass the single-cell data the fit was made on, the function copies it and adds the RISE projections (``obsm["projections"]``) and the per-cell sender and receiver weights (``obsm["sc_B"]`` and ``obsm["rc_C"]``). If you pass no data, it returns a small AnnData with one row per condition, which holds only the factors.

   :param factors_ds: A factors Dataset, or the path of a factors file.
   :param adata: The data the fit was made on, prepared the same way.
   :param condition_column: Column of ``adata.obs`` that holds each cell's condition. If None, the column recorded in the file is used.
   :param do_embedding: Fit a PaCMAP embedding of the RISE projections when the file stores none. A stored embedding is always loaded.
   :param random_state: Seed of the PaCMAP embedding.
   :returns: The factors, with the per-cell values in ``obsm`` if ``adata`` was given.
   :rtype: anndata.AnnData


Factorization
~~~~~~~~~~~~~

.. py:module:: cccrise.ccc_rise

.. py:function:: run_ccc_rise_workflow(adata: anndata.AnnData, rise_rank: int, lr_pairs: pd.DataFrame, cp_rank: int | None = None, condition_column: str = "sample", random_state: int | None = None, complex_sep: str | None = "&", communication_score: str = "expression_product", hill_k: float = 0.5, backend: str | None = None, compress: bool = False, cp_device: str | None = None, cp_dtype: str = "float32", doEmbedding: bool = False, keep_tensor: bool = False, *, rise_n_iter_max: int, cp_n_iter_max: int, rise_tol: float, cp_tol: float)
   :module: cccrise.ccc_rise

   Run CCC-RISE on prepared single-cell data.

   RISE projects the cells onto eigen-states. The function then scores LR communication between eigen-states to build the communication tensor. Finally, Canonical Polyadic Decomposition (CPD) decomposes the tensor into components, each with a condition, sender, receiver, and LR pair factor.

   The results are written into ``adata``, so pass a copy to keep the input unchanged.

   :param adata: Prepared single-cell data, e.g., from ``prepare_dataset``.
   :type adata: anndata.AnnData
   :param rise_rank: Number of eigen-states. Choose it by bi-cross-validation (BiCV).
   :type rise_rank: int
   :param lr_pairs: LR pairs to score, with ``ligand`` and ``receptor`` columns.
   :type lr_pairs: pd.DataFrame
   :param cp_rank: Number of CPD components. Defaults to ``rise_rank``.
   :type cp_rank: int, optional
   :param condition_column: Column of ``adata.obs`` that holds each cell's condition.
   :type condition_column: str, optional
   :param random_state: Seed for the RISE fit, the CPD fit, and PaCMAP.
   :type random_state: int, optional
   :param complex_sep: Separator between the subunits of a complex.
   :type complex_sep: str, optional
   :param communication_score: How ligand and receptor expression combine into a score. See ``calculate_interaction_tensor``.
   :type communication_score: str, optional
   :param hill_k: Half-saturation constant of the ``'expression_hill'`` score.
   :type hill_k: float, optional
   :param backend: RISE backend (``'cpu'``, ``'cupy'``, or ``'mlx'``). If None, it is chosen automatically.
   :type backend: str, optional
   :param compress: Fit RISE in a compressed gene and cell subspace. The replicate runners compress, and the core runner does not. CPD is never compressed.
   :type compress: bool, optional
   :param cp_device: Device of the CPD fit (``'gpu'`` or ``'cpu'``). If None, the GPU is used when there is one.
   :type cp_device: str, optional
   :param cp_dtype: Precision of the CPD fit (``'float32'`` or ``'float64'``).
   :type cp_dtype: str, optional
   :param doEmbedding: Fit a PaCMAP embedding of the RISE projections and store it in ``adata.obsm["PaCMAP"]``.
   :type doEmbedding: bool, optional
   :param keep_tensor: Return the communication tensor.
   :type keep_tensor: bool, optional
   :param rise_n_iter_max: Maximum iterations of the RISE fit.
   :type rise_n_iter_max: int
   :param cp_n_iter_max: Maximum iterations of the CPD fit.
   :type cp_n_iter_max: int
   :param rise_tol: Convergence tolerance of the RISE fit.
   :type rise_tol: float
   :param cp_tol: Convergence tolerance of the CPD fit.
   :type cp_tol: float
   :returns: The fit, with keys ``adata``, ``tensor`` (None unless ``keep_tensor``), ``filtered_lr_pairs``, ``cp_weights``, ``cp_factors``, ``r2x_rise``, ``r2x_cp``, and ``diagnostics``. ``diagnostics`` reports CPD component collinearity.
   :rtype: dict

.. py:function:: calculate_interaction_tensor(adata: anndata.AnnData, lr_pairs: pd.DataFrame, complex_sep: str | None = "&", communication_score: str = "expression_product", hill_k: float = 0.5)
   :module: cccrise.ccc_rise

   Build the communication tensor from data fit by ``fit_rise``.

   The RISE projections in ``adata.obsm["projections"]`` map each condition's expression to eigen-state expression. The function then scores LR communication between every pair of sender and receiver eigen-states. The tensor is condition by sender eigen-state by receiver eigen-state by LR pair.

   :param adata: Data fit by ``fit_rise``, with ``obsm["projections"]``.
   :type adata: anndata.AnnData
   :param lr_pairs: LR pairs to score, with ``ligand`` and ``receptor`` columns.
   :type lr_pairs: pd.DataFrame
   :param complex_sep: Separator between the subunits of a complex (default ``"&"``).
   :type complex_sep: str, optional
   :param communication_score: How ligand and receptor expression combine into a score (``'expression_product'``, ``'expression_mean'``, ``'expression_gmean'``, or ``'expression_hill'``).
   :type communication_score: str, optional
   :param hill_k: Half-saturation constant of the ``'expression_hill'`` score (default 0.5).
   :type hill_k: float, optional
   :returns: The communication tensor, and the rows of ``lr_pairs`` kept along its last mode.
   :rtype: tuple[np.ndarray, pd.DataFrame]


Analysis Functions
~~~~~~~~~~~~~~~~~~

.. py:module:: cccrise.utils

.. py:function:: expression_product_matrix(X1: anndata.AnnData, X2: anndata.AnnData, ligand: str, receptor: str)
   :module: cccrise.utils

   Compute the ligand–receptor expression product for every pair of cells.

   Each entry is the ligand expression of a sender cell times the receptor expression of a receiver cell. The matrix has one entry per pair, so for large groups use ``binned_expression_product_matrix`` instead.

   :param X1: Sender cells.
   :type X1: anndata.AnnData
   :param X2: Receiver cells.
   :type X2: anndata.AnnData
   :param ligand: Ligand gene, which must be in ``X1.var_names``.
   :type ligand: str
   :param receptor: Receptor gene, which must be in ``X2.var_names``.
   :type receptor: str
   :returns: The products, with sender cells as rows and receiver cells as columns.
   :rtype: pd.DataFrame

.. py:function:: binned_expression_product_matrix(X1: anndata.AnnData, X2: anndata.AnnData, ligand: str, receptor: str, n_bins: int = 10)
   :module: cccrise.utils

   Compute the ligand–receptor expression product, averaged in blocks of cells.

   The senders and receivers are each split into ``n_bins`` contiguous blocks in their given order. Each entry is the mean of ``expression_product_matrix`` over one sender block and one receiver block. That mean equals the mean ligand expression of the block times the mean receptor expression, so the full matrix is never built.

   :param X1: Sender cells, in the order to bin them.
   :type X1: anndata.AnnData
   :param X2: Receiver cells, in the order to bin them.
   :type X2: anndata.AnnData
   :param ligand: Ligand gene, which must be in ``X1.var_names``.
   :type ligand: str
   :param receptor: Receptor gene, which must be in ``X2.var_names``.
   :type receptor: str
   :param n_bins: Number of blocks along each axis.
   :type n_bins: int
   :returns: The ``n_bins`` by ``n_bins`` block means, with sender blocks as rows.
   :rtype: pd.DataFrame

Association Testing
~~~~~~~~~~~~~~~~~~~

These functions test each CPD component's condition loadings against sample metadata, such as ALAD status or six-month outcome, by one-way ANOVA.

.. py:module:: cccrise.anova

.. py:function:: run_saved_factors_anova(factors: str | Path | xr.Dataset | anndata.AnnData, adata: anndata.AnnData | None = None, sample_to_group: pd.Series | None = None, group_column: str | None = None, condition_column: str | None = None, control_label: str | None = None, other_label: str | None = None, levels: Sequence[str] | None = None, mapping: Mapping[str, str] | None = None, alpha: float = 0.05, correction: str | None = "fdr_bh", association_name: str | None = None, read_depth_correct: bool = True)
   :module: cccrise.anova

   Test every CPD component of a saved fit against one grouping of the conditions.

   :param factors: A factors file or Dataset, or an AnnData with the factors in ``uns``.
   :param adata: The single-cell data the fit was made on, with the condition and group columns in ``obs``.
   :param sample_to_group: Group label of each condition, used instead of ``group_column``.
   :param group_column: Column of ``adata.obs`` that holds each condition's group.
   :param condition_column: Column of ``adata.obs`` that holds each cell's condition.
   :param control_label: With ``other_label``, collapses the groups into two. See ``prepare_group_labels``.
   :param levels: Group labels to keep.
   :param mapping: New label for each original label.
   :param alpha: Significance threshold of the ``Significant`` column.
   :param correction: Multiple testing correction across components (``'fdr_bh'``, ``'fdr_by'``, ``'bonferroni'``, ``'holm'``, or None).
   :param association_name: Name to record in an ``Association`` column.
   :param read_depth_correct: Test the condition loadings after read-depth correction. This needs the single-cell data. If False, test ``uns["A"]`` as it is.
   :returns: One row per component, with ``F``, ``P``, ``PAdj``, ``EtaSquared``, ``GroupMeanDiff``, and ``Significant``.
   :rtype: pd.DataFrame

.. py:function:: run_multiple_factors_anova(factors: str | Path | xr.Dataset | anndata.AnnData, associations: Sequence[dict[str, Any] | str], adata: anndata.AnnData | None = None, condition_column: str | None = None, alpha: float = 0.05, correction: str | None = "fdr_bh", global_correction: bool = False, read_depth_correct: bool = True)
   :module: cccrise.anova

   Test every CPD component of a saved fit against several groupings. Each association is the name of an ``adata.obs`` column to test across all its levels, or a dict. A dict needs a ``group_column`` key and can set ``name``, ``levels``, ``mapping``, ``control_label``, ``other_label``, ``alpha``, and ``correction``. With ``global_correction``, the correction runs across all associations and components together. The function returns one table with ``Association`` and ``GroupColumn`` columns.

.. py:function:: prepare_anova_inputs(adata: anndata.AnnData, factors: list[np.ndarray], condition_column: str, group_column: str, control_label: str | None = None, other_label: str | None = None, levels: Sequence[str] | None = None, mapping: Mapping[str, str] | None = None)
   :module: cccrise.anova

   Prepare one CPD fit and its group labels for ``anova_component_associations``. The factors are stored on a copy of ``adata``, with the condition loadings in ``uns["A"]`` corrected for read depth. The function returns the copy and the group label of each condition, in the row order of ``uns["A"]``.

.. py:function:: prepare_group_labels(sample_to_group: pd.Series, levels: Sequence[str] | None = None, mapping: Mapping[str, str] | None = None, control_label: str | None = None, other_label: str | None = None, condition_order: Sequence[str] | None = None)
   :module: cccrise.anova

   Recode, filter, or collapse the group label of each condition. The steps run in order. ``mapping`` renames the labels first. ``levels`` then keeps a subset, and the other conditions get NaN. Finally, ``control_label`` and ``other_label`` collapse the labels into two groups. Every label other than ``control_label``, including NaN, becomes ``other_label``. The labels are aligned to ``condition_order`` when it is given.

.. py:function:: anova_component_associations(X: anndata.AnnData, sample_to_group: pd.Series, alpha: float = 0.05, control_label: str | None = None, correction: str | None = None, min_group_size: int = 2)
   :module: cccrise.anova

   Test each CPD component's condition loadings (``X.uns["A"]``) across groups by one-way ANOVA. A component's test is NaN when any group has fewer than ``min_group_size`` conditions. The function returns one row per component, numbered from 1, with ``Component``, ``F``, ``P``, ``PAdj``, ``EtaSquared``, ``GroupMeanDiff``, ``Significant``, ``NGroups``, and ``GroupSizes``.

.. py:function:: adjust_pvalues(p_values: Sequence[float] | np.ndarray, method: str | None = "fdr_bh")
   :module: cccrise.anova

   Correct p-values for multiple testing. The methods are Benjamini–Hochberg (``'fdr_bh'``), Benjamini–Yekutieli (``'fdr_by'``), Bonferroni (``'bonferroni'``), and Holm (``'holm'``). None returns the raw values. Non-finite inputs become NaN and are left out of the correction.

Utilities
~~~~~~~~~

.. py:function:: clean_memory()
   :module: cccrise.factors

   Run garbage collection and free the CuPy GPU and pinned memory pools.

``cccrise.ALAD_FACTORS_PATH`` is the path of the canonical ALAD factors file, ``cccrise/data/factors/bal_alad_factors.nc``.

Command-Line Runners
--------------------

Each runner is installed as a console script. Run it with ``uv run <script>``. Runners that take ``--dataset`` use the datasets registered in ``cccrise.runners.datasets.DATASETS``, ``alad`` and ``ibd``. They write their results under ``cccrise/data/``, each with a provenance file.

.. list-table::
   :header-rows: 1
   :widths: 30 25 45

   * - Script
     - Module
     - Purpose
   * - ``cccrise-run``
     - ``cccrise.runners.run_ccc_rise``
     - Run the full CCC-RISE pipeline and save the dataset's canonical factors file.
   * - ``cccrise-riserank``
     - ``cccrise.runners.run_rise_rank``
     - Choose the RISE rank by bi-cross-validation (BiCV).
   * - ``cccrise-cpdrank``
     - ``cccrise.runners.run_cpd_rank``
     - Choose the CPD rank on the communication tensor.
   * - ``cccrise-reduced-rise``
     - ``cccrise.runners.run_reduced_rise``
     - Refit CCC-RISE at a lower RISE rank for the label-sensitivity panels.
   * - ``cccrise-stability``
     - ``cccrise.runners.run_stability``
     - Measure each component's stability under patient jackknife and seed refits.
   * - ``cccrise-significance``
     - ``cccrise.runners.run_significance``
     - Test communication for significance by permuting cells.
   * - ``cccrise-nichenet``
     - ``cccrise.runners.run_nichenet``
     - Test CPD components against NicheNet downstream targets.
   * - ``cccrise-altcommscore``
     - ``cccrise.runners.run_alt_comm_score``
     - Fit CPD with each of the four communication scores on one RISE fit.
   * - ``cccrise-cohort``
     - ``cccrise.runners.run_cohort``
     - Summarize the cohort of a fit by sample and by cell type.
   * - ``cccrise-alad-programs``, ``cccrise-ibd-programs``
     - ``cccrise.runners.run_alad_programs``, ``cccrise.runners.run_ibd_programs``
     - Build the tables behind the ALAD and IBD program analyses from the final fit.
   * - ``cccrise-comparators``
     - ``cccrise.runners.run_comparators``
     - Choose ranks for and fit the comparator methods, which pool cells by annotation.
   * - ``cccrise-comparator-scores``
     - ``cccrise.runners.run_comparator_scores``
     - Compare the components of CCC-RISE with those of the comparators.
   * - ``cccrise-comparator-nichenet``
     - ``cccrise.runners.run_comparator_nichenet``
     - Run the NicheNet tests on the LR pairs of CCC-RISE and of every comparator.
   * - ``cccrise-niches``
     - ``cccrise.runners.run_niches``
     - Run NICHES on a dataset's production fit and compare it with the cell populations of CCC-RISE.
   * - ``cccrise-scriabin-seeds``, ``cccrise-scriabin-reproduction``
     - ``cccrise.runners.run_scriabin_seeds``, ``cccrise.runners.run_scriabin_reproduction``
     - Test how reproducible Scriabin is.
   * - ``cccrise-fbuild``
     - ``cccrise.figures.common``
     - Build the manuscript figures.
   * - ``cccrise-sourcedata``
     - ``cccrise.figures.source_data``
     - Build the source data files for the figures.
