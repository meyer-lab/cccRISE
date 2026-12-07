# cccRISE: Cell–Cell Communication with RISE

CCC-RISE infers cell–cell communication (CCC) from single-cell RNA sequencing (scRNA-seq) data collected across many conditions, such as patients, treatments, or time points. It finds communication programs that change across conditions without requiring cell-type labels.

CCC-RISE works in two steps. First, RISE (Reduction and Insight in Single-cell Exploration) uses PARAFAC2 to project the cells of every condition onto a shared set of eigen-states, which are gene expression programs common to all samples. Second, CCC-RISE scores each ligand–receptor (LR) pair between every pair of eigen-states. This gives a four-dimensional communication tensor of conditions by sender eigen-states by receiver eigen-states by LR pairs. Canonical Polyadic Decomposition (CPD) then splits this tensor into components. Each component is one communication program, described by its loadings on conditions, sender eigen-states, receiver eigen-states, and LR pairs.

By decomposing variation into distinct, interpretable patterns associated with experimental conditions, sender cells, receiver cells, and specific LR interactions, CCC-RISE provides a more nuanced and biologically meaningful analysis of intercellular communication dynamics. This approach enables the identification of coordinated signaling programs that change across conditions, offering insights into how cellular communication networks respond to different experimental perturbations and disease states.

CCC-RISE does not require prior cell-type labels or clustering, which reduces bias and enables discovery of novel communication patterns, while maintaining high resolution to identify condition-specific signaling subpopulations missed by pseudobulk or clustering-based approaches. Each resulting component is directly linked to specific conditions, sender cells, receiver cells, and LR pairs, making the results biologically tractable.

- **Documentation:** [meyer-lab.github.io/cccRISE](https://meyer-lab.github.io/cccRISE/)
- cccRISE reads and writes [AnnData](https://anndata.readthedocs.io/) objects.

## Installation

Install cccRISE from GitHub:

```bash
pip install git+https://github.com/meyer-lab/cccRISE.git@main
```

To add it to a `requirements.txt`, use the same URL:

```
git+https://github.com/meyer-lab/cccRISE.git@main
```

## Quick start

cccRISE takes raw counts with a column in `obs` that names each cell's condition. `prepare_dataset` filters and normalizes the counts:

```python
from cccrise import run_ccc_rise_workflow
from cccrise.import_data import import_ligand_receptor_pairs, prepare_dataset

adata = prepare_dataset(
    adata, condition_name="sample", geneThreshold=0.001, normalize=True
)
lr_pairs = import_ligand_receptor_pairs()  # CellChatDB LR pairs

fit = run_ccc_rise_workflow(
    adata=adata,
    rise_rank=20,
    cp_rank=6,
    lr_pairs=lr_pairs,
    condition_column="sample",
    rise_n_iter_max=300,
    cp_n_iter_max=4000,
    rise_tol=1e-8,
    cp_tol=1e-12,
    doEmbedding=True,
    random_state=42,
)
adata = fit["adata"]
```

`fit` also holds the CPD factors, the R²X of both fits, and CPD diagnostics. The results are stored in `adata`:

| Key | Contents |
|---|---|
| `uns["A"]` | Condition factor (conditions × components) |
| `uns["B"]`, `uns["C"]` | Sender and receiver eigen-state factors (eigen-states × components) |
| `uns["D"]` | LR pair factor (LR pairs × components) |
| `uns["weights"]` | Component weights |
| `uns["lr_pairs"]` | Names of the LR pairs that were scored |
| `uns["r2x"]` | Variance explained (R²X) by CPD |
| `obsm["projections"]` | RISE projections of each cell onto the eigen-states |
| `obsm["sc_B"]`, `obsm["rc_C"]` | Per-cell sender and receiver weights on each component |
| `obsm["PaCMAP"]` | 2D PaCMAP embedding of the RISE projections (with `doEmbedding=True`) |

The [tutorial](https://meyer-lab.github.io/cccRISE/tutorial.html) covers the full workflow: pre-processing, rank selection, stability checks, and interpretation of a component.

## Features

- **4D Tensor decomposition**: Preserves the full structure of CCC data (conditions by sender cells by receiver cells by LR pairs)
- **Condition-aware**: Captures how communication networks change across experimental conditions
- **No cell-type labels:** eigen-states replace pseudobulked cell types, so results do not depend on annotation.
- **Single-cell resolution:** per-cell sender and receiver weights map each component back to individual cells.
- **Interpretable components:** each component links a set of conditions, sender cells, receiver cells, and LR pairs.
- **Explorer app:** `cccrise-explorer` opens an interactive browser for your fits and the paper's.

## Citation

If you use cccRISE in your work, please cite the CCC-RISE publication as follows:

**CCC-RISE resolves cellular communication across conditions at single-cell resolution**

Samuel Amidon\*, Ethan Hurt\*, Andrew Ramirez, Nathaniel Thomas, Daniel R. Calabrese, John R. Greenland, Aaron S. Meyer (\*equal contribution)

*Under revision at Molecular Systems Biology*, 2026.
