.. cccRISE documentation master file

cccRISE
=======

CCC-RISE infers cell–cell communication (CCC) from single-cell RNA sequencing (scRNA-seq) data collected across many conditions, such as patients, treatments, or time points. It finds communication programs that change across conditions without requiring cell-type labels.

CCC-RISE works in two steps. First, RISE (Reduction and Insight in Single-cell Exploration) uses PARAFAC2 to project the cells of every condition onto a shared set of eigen-states, which are gene expression programs common to all samples. Second, CCC-RISE scores each ligand–receptor (LR) pair between every pair of eigen-states. This gives a four-dimensional communication tensor of conditions by sender eigen-states by receiver eigen-states by LR pairs. Canonical Polyadic Decomposition (CPD) then splits this tensor into components. Each component is one communication program, described by its loadings on conditions, sender eigen-states, receiver eigen-states, and LR pairs.

By decomposing variation into distinct, interpretable patterns associated with experimental conditions, sender cells, receiver cells, and specific LR interactions, CCC-RISE provides a more nuanced and biologically meaningful analysis of intercellular communication dynamics. This approach enables the identification of coordinated signaling programs that change across conditions, offering insights into how cellular communication networks respond to different experimental perturbations and disease states.

CCC-RISE does not require prior cell-type labels or clustering, which reduces bias and enables discovery of novel communication patterns, while maintaining high resolution to identify condition-specific signaling subpopulations missed by pseudobulk or clustering-based approaches. Each resulting component is directly linked to specific conditions, sender cells, receiver cells, and LR pairs, making the results biologically tractable.

- :doc:`tutorial` runs the full workflow on a lung transplant cohort.
- :doc:`explorer` describes the interactive app for browsing fits.
- :doc:`api` lists the public functions and command-line tools.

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
