API Reference
=============

This page lists the public functions of cccRISE and its command-line runners. See :doc:`tutorial` for how the functions fit together.

Core Functions
--------------

Pre-processing
~~~~~~~~~~~~~~

.. autofunction:: cccrise.import_data.prepare_dataset

.. autofunction:: cccrise.import_data.import_ligand_receptor_pairs

.. autofunction:: cccrise.import_data.add_cond_idxs

Factor Storage & Reconstruction (xarray / NetCDF)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: cccrise.factors.factors_to_xarray

.. autofunction:: cccrise.factors.save_factors_netcdf

.. autofunction:: cccrise.factors.save_ccc_rise_fit

.. autofunction:: cccrise.rank_selection.save_rank_sweep

.. autofunction:: cccrise.factors.compute_cell_projections

.. autofunction:: cccrise.factors.add_fit_fingerprint

.. autofunction:: cccrise.factors.load_factors_netcdf

.. autofunction:: cccrise.factors.load_factors_to_anndata

.. autofunction:: cccrise.factors.load_rise_reference

Factorization
~~~~~~~~~~~~~

.. autofunction:: cccrise.ccc_rise.run_ccc_rise_workflow

.. autofunction:: cccrise.ccc_rise.fit_rise

.. autofunction:: cccrise.ccc_rise.fit_ccc_cpd

.. autofunction:: cccrise.ccc_rise.fit_cpd

.. autofunction:: cccrise.ccc_rise.calculate_interaction_tensor

Rank Selection & Model Comparison
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: cccrise.rank_selection.start_sweep

.. autofunction:: cccrise.rank_selection.distinct_minima

.. autofunction:: cccrise.rank_selection.per_component_fms

Resampling
~~~~~~~~~~

These functions set up the refits that test a CCC-RISE model's stability. See the :doc:`tutorial` for an example.

.. autofunction:: cccrise.resampling.jackknife_units

.. autofunction:: cccrise.resampling.leave_out_patient

.. autofunction:: cccrise.resampling.replicate_seed

Association Testing
~~~~~~~~~~~~~~~~~~~

These functions test each CPD component's condition loadings against sample metadata, such as ALAD status or six-month outcome, by one-way ANOVA.

.. autofunction:: cccrise.anova.run_saved_factors_anova

.. autofunction:: cccrise.anova.run_multiple_factors_anova

.. autofunction:: cccrise.anova.prepare_anova_inputs

.. autofunction:: cccrise.anova.prepare_group_labels

.. autofunction:: cccrise.anova.anova_component_associations

.. autofunction:: cccrise.anova.adjust_pvalues

Utilities
~~~~~~~~~

.. autofunction:: cccrise.utils.celltype_component_association

.. autofunction:: cccrise.utils.correct_conditions

.. autofunction:: cccrise.utils.clean_memory

Command-Line Runners
--------------------

Each runner is installed as a console script. Run it with ``uv run <script>``. Runners that take ``--dataset`` use the datasets registered in ``cccrise.runners.datasets.DATASETS``, ``alad`` and ``ibd``. They write their results under ``cccrise/data/``, each with a provenance file. Explorer console scripts (``cccrise-explorer``, ``cccrise-explorer-build``, and ``cccrise-prune-cache``) are documented in :doc:`explorer`.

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
