API Reference
=============

This page lists the public functions of cccRISE. See :doc:`tutorial` for how the functions fit together. The commands of the CCC-RISE Explorer are documented in :doc:`explorer`.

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

.. autofunction:: cccrise.rank_selection.cpd_imputation_sweep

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

.. autofunction:: cccrise.anova.prepare_group_labels

.. autofunction:: cccrise.anova.anova_component_associations

.. autofunction:: cccrise.anova.adjust_pvalues

Utilities
~~~~~~~~~

.. autofunction:: cccrise.utils.celltype_component_association

.. autofunction:: cccrise.utils.correct_conditions
