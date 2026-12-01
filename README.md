# cccRISE - Cell–Cell Communication with RISE

CCC-RISE (Cell–Cell Communication with Reduction and Insight in Single-cell Exploration) is an unsupervised, tensor-based computational method designed for the integrative analysis of CCC in single-cell RNA sequencing (scRNA-seq) data across multiple experimental conditions. Built upon the Canonical Polyadic Decomposition (CPD) tensor decomposition framework combined with PARAFAC2, CCC-RISE preserves the four-dimensional structure of multi-condition CCC data—conditions by sender cells by receiver cells by ligand–receptor (LR) pairs—instead of flattening it into conventional matrices.

CCC-RISE decomposes variation into distinct, interpretable patterns associated with experimental conditions, sender cells, receiver cells, and specific LR interactions, providing a more nuanced and biologically meaningful analysis of intercellular communication dynamics. This approach enables the identification of coordinated signaling programs that change across conditions, offering insights into how cellular communication networks respond to different experimental perturbations and disease states.

CCC-RISE does not require prior cell-type labels or clustering, which reduces bias and enables discovery of novel communication patterns, while maintaining high resolution to identify condition-specific signaling subpopulations missed by pseudobulk or clustering-based approaches. Each resulting component is directly linked to specific conditions, sender cells, receiver cells, and LR pairs, making the results biologically tractable.

- **Read the documentation** at [cccRISE Documentation](https://meyer-lab.github.io/cccRISE/).
- cccRISE uses the [AnnData](https://anndata.readthedocs.io/) format for handling single-cell data matrices.

## Installation

To add cccRISE to your Python environment, you can install it directly from GitHub:

```bash
pip install git+https://github.com/meyer-lab/cccRISE.git@main
```

Or add the following line to your `requirements.txt`:

```
git+https://github.com/meyer-lab/cccRISE.git@main
```

## Quick Start

cccRISE works with pre-processed AnnData objects containing scRNA-seq data:

```python
from cccrise import run_ccc_rise_workflow
import pandas as pd

# Load your LR pairs database
lr_pairs = pd.read_csv(
    "lr_pairs.csv"
)  # Should contain LR interaction information

# Perform CCC-RISE tensor decomposition
fit = run_ccc_rise_workflow(
    adata=adata,
    rise_rank=20,
    lr_pairs=lr_pairs,
    rise_n_iter_max=300,
    cp_n_iter_max=4000,
    rise_tol=1e-8,
    cp_tol=1e-12,
    condition_column="sample",
    doEmbedding=True,
    random_state=42,
)
adata, r2x = fit["adata"], fit["r2x_cp"]

# `fit` also holds the CPD factors, the RISE R2X and CPD diagnostics.
# Results are stored in the AnnData object:
# - adata.uns["weights"]: Component weights
# - adata.uns["A"]: Condition factors
# - adata.uns["B"]: Sender cell factors
# - adata.uns["C"]: Receiver cell factors
# - adata.uns["D"]: LR pair factors
# - adata.uns["lr_pairs"]: Filtered LR pairs
# - adata.uns["r2x"]: Variance explained by the decomposition
# - adata.obsm["projections"]: Cell projections
# - adata.obsm["sc_B"]: Sender cell embeddings
# - adata.obsm["rc_C"]: Receiver cell embeddings
# - adata.obsm["PaCMAP"]: PaCMAP embeddings (if doEmbedding=True)
```

See the [tutorial](https://meyer-lab.github.io/cccRISE/tutorial.html) for a complete workflow including pre-processing, rank selection, visualization, and interpretation.

## Key Features

- **4D Tensor decomposition**: Preserves the full structure of CCC data (conditions by sender cells by receiver cells by LR pairs)
- **Unsupervised analysis**: No prior cell-type labels or clustering required
- **Integrated communication analysis**: Simultaneously analyzes sender cells, receiver cells, and specific LR interactions
- **High resolution**: Identifies communication patterns and condition-specific signaling subpopulations
- **Interpretable results**: Components directly linked to conditions, sender/receiver cells, and LR pairs
- **Condition-aware**: Captures how communication networks change across experimental conditions
- **Integrated workflow**: Built-in pre-processing, visualization, and interpretation tools

## Citation

If you use cccRISE in your work, please cite the CCC-RISE publication as follows:

**CCC-RISE resolves cellular communication across conditions at single-cell resolution**

Samuel Amidon\*, Ethan Hurt\*, Andrew Ramirez, Nathaniel Thomas, Daniel R. Calabrese, John R. Greenland, Aaron S. Meyer (\*equal contribution)

*Under revision at Molecular Systems Biology*, 2026.