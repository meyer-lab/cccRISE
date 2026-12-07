.. cccRISE documentation master file

cccRISE
=======

CCC-RISE infers cell–cell communication (CCC) from single-cell RNA sequencing (scRNA-seq) data collected across conditions, such as patients, treatments, or time points. It bridges the gap between multi-condition CCC inference and single-cell interaction scoring to find communication programs that change across conditions without requiring cell-type labels.

CCC-RISE works in three steps. First, RISE (Reduction and Insight in Single-cell Exploration) uses PARAFAC2 to project the cells of every condition onto a shared set of eigen-states, which are gene expression programs common to all samples. Second, communication is scored for each ligand–receptor (LR) pair between every pair of eigen-states. This gives a four-dimensional communication tensor of conditions by sender eigen-states by receiver eigen-states by LR pairs. Third, Canonical Polyadic Decomposition (CPD) splits this tensor into components that each represent one communication program, described by its loadings on conditions, sender eigen-states, receiver eigen-states, and LR pairs.

CCC-RISE provides a more nuanced and biologically meaningful analysis of intercellular communication dynamics by decomposing variation into distinct, interpretable patterns across conditions, cells, and LR pairs. This approach enables the identification of coordinated signaling programs that change across conditions, offering insights into how cellular communication networks respond to different experimental perturbations and disease states. Further, CCC-RISE does not require prior cell-type labels or clustering, which reduces bias and enables discovery of novel communication patterns. By scoring communication directly between unsupervised eigen-states, CCC-RISE maintains single-cell resolution and identifies signaling subpopulations obscured by pseudobulk or clustering-based approaches.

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
