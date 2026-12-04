.. cccRISE documentation master file

Welcome to cccRISE's documentation!
====================================

Overview
--------

CCC-RISE (Cell–Cell Communication with Reduction and Insight in Single-cell Exploration) is an unsupervised, tensor-based computational method designed for the integrative analysis of CCC in single-cell RNA sequencing (scRNA-seq) data across multiple experimental conditions, such as drug treatments, patient cohorts, or time points. Built upon the Canonical Polyadic Decomposition (CPD) tensor decomposition framework combined with PARAFAC2, CCC-RISE preserves the four-dimensional structure of multi-condition CCC data—conditions by sender cells by receiver cells by ligand–receptor (LR) pairs—instead of flattening it into conventional matrices.

CCC-RISE decomposes variation into distinct, interpretable patterns associated with experimental conditions, sender cells, receiver cells, and specific LR interactions, providing a more nuanced and biologically meaningful analysis of intercellular communication dynamics. This approach enables the identification of coordinated signaling programs that change across conditions, offering insights into how cellular communication networks respond to different experimental perturbations and disease states.

CCC-RISE does not require prior cell-type labels or clustering, which reduces bias and enables discovery of novel communication patterns, while maintaining high resolution to identify condition-specific signaling subpopulations missed by pseudobulk or clustering-based approaches. Each resulting component is directly linked to specific conditions, sender cells, receiver cells, and LR pairs, making the results biologically tractable.

.. toctree::
   :maxdepth: 1
   :caption: Contents:

   tutorial
   explorer
   api
   references

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
