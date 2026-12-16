# cccRISE: Cell–Cell Communication with RISE

CCC-RISE infers cell–cell communication (CCC) from single-cell RNA sequencing (scRNA-seq) data collected across conditions, such as patients, treatments, or time points. It bridges the gap between multi-condition CCC inference and single-cell interaction scoring to find communication programs that change across conditions without requiring cell-type labels.

CCC-RISE works in three steps. First, RISE (Reduction and Insight in Single-cell Exploration) uses PARAFAC2 to project the cells of every condition onto a shared set of eigen-states, which are gene expression programs common to all samples. Second, communication is scored for each ligand–receptor (LR) pair between every pair of eigen-states. This gives a four-dimensional communication tensor of conditions by sender eigen-states by receiver eigen-states by LR pairs. Third, Canonical Polyadic Decomposition (CPD) splits this tensor into components that each represent one communication program, described by its loadings on conditions, sender eigen-states, receiver eigen-states, and LR pairs.

CCC-RISE provides a more nuanced and biologically meaningful analysis of intercellular communication dynamics by decomposing variation into distinct, interpretable patterns across conditions, cells, and LR pairs. This approach enables the identification of coordinated signaling programs that change across conditions, offering insights into how cellular communication networks respond to different experimental perturbations and disease states. Further, CCC-RISE does not require prior cell-type labels or clustering, which reduces bias and enables discovery of novel communication patterns. By scoring communication directly between unsupervised eigen-states, CCC-RISE maintains single-cell resolution and identifies signaling subpopulations obscured by pseudobulk or clustering-based approaches.

- **Documentation:** [meyer-lab.github.io/cccRISE](https://meyer-lab.github.io/cccRISE/)
- **Paper:** [`paper/`](https://github.com/meyer-lab/cccRISE/tree/main/paper) holds the analyses, figures, and manuscript of the CCC-RISE paper.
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

Optional extras add the packages for the [Explorer](https://meyer-lab.github.io/cccRISE/explorer.html) app (`explorer`), the [tutorial](https://meyer-lab.github.io/cccRISE/tutorial.html) (`tutorial`), and NVIDIA GPU support (`gpu`). For example:

```bash
pip install "cccrise[explorer] @ git+https://github.com/meyer-lab/cccRISE.git@main"
```

## Quick start

cccRISE takes raw counts with a column in `obs` that names each cell's condition. `prepare_dataset` filters and normalizes the counts:

```python
from cccrise import run_ccc_rise_workflow
from cccrise.import_data import import_ligand_receptor_pairs, prepare_dataset

adata = prepare_dataset(
    adata, condition_name="sample", gene_threshold=0.001, normalize=True
)
lr_pairs = import_ligand_receptor_pairs()  # CellChatDB LR pairs

fit = run_ccc_rise_workflow(
    adata=adata,
    rise_rank=20,
    cpd_rank=6,
    lr_pairs=lr_pairs,
    condition_column="sample",
    rise_n_iter_max=300,
    cpd_n_iter_max=4000,
    rise_tol=1e-8,
    cpd_tol=1e-12,
    do_embedding=True,
    random_state=42,
)
adata = fit["adata"]
```

`fit` also holds the CPD factors, the R²X of both fits, and CPD diagnostics. The results are stored in `adata`:

| Key                            | Contents                                                              |
| ------------------------------ | --------------------------------------------------------------------- |
| `uns["A"]`                     | Condition factor (conditions by components)                           |
| `uns["B"]`, `uns["C"]`         | Sender and receiver eigen-state factors (eigen-states by components)  |
| `uns["D"]`                     | LR pair factor (LR pairs by components)                               |
| `uns["weights"]`               | Component weights                                                     |
| `uns["lr_pairs"]`              | Names of the LR pairs that were scored                                |
| `uns["r2x"]`                   | Variance explained (R²X) by CPD                                       |
| `obsm["projections"]`          | RISE projections of each cell onto the eigen-states                   |
| `obsm["sc_B"]`, `obsm["rc_C"]` | Per-cell sender and receiver weights on each component                |
| `obsm["PaCMAP"]`               | 2D PaCMAP embedding of the RISE projections (with `do_embedding=True`) |

The [tutorial](https://meyer-lab.github.io/cccRISE/tutorial.html) covers the full workflow: pre-processing, rank selection, stability checks, and interpretation of a component.

## Features

- **4D Tensor decomposition**: CCC-RISE preserves the full structure of CCC data (conditions by sender cells by receiver cells by LR pairs).
- **Condition-aware**: CCC-RISE captures how communication networks change across experimental conditions.
- **No cell-type labels:** eigen-states replace pseudobulked cell types, so results do not depend on annotation.
- **Single-cell resolution:** per-cell sender and receiver weights map each component back to individual cells.
- **Interpretable components:** each component links a set of conditions, sender cells, receiver cells, and LR pairs.

## Citation

If you use cccRISE in your work, please cite the CCC-RISE publication as follows:

**CCC-RISE resolves cellular communication across conditions at single-cell resolution**

Samuel Amidon\*, Ethan Hurt\*, Andrew Ramirez, Nathaniel Thomas, Daniel R. Calabrese, John R. Greenland, Aaron S. Meyer (\*equal contribution)

_Under revision at Molecular Systems Biology_, 2026.
