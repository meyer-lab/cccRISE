# CCC-RISE paper

This repository holds the analyses, figures, and manuscript of the CCC-RISE paper:

| Path                         | Contents                                                             |
| ---------------------------- | -------------------------------------------------------------------- |
| `cccrise_paper/runners/`     | Commands that fit the models and compute the results                 |
| `cccrise_paper/comparators/` | Comparator methods, including the R scripts for Scriabin and NICHES  |
| `cccrise_paper/validation/`  | Stability, significance, and NicheNet analyses                       |
| `cccrise_paper/figures/`     | Scripts for generating figure visuals                                |
| `cccrise_paper/data/`        | Committed results, with their documentation                          |
| `app_data/`                  | Pre-built per-cell tables for the CCC-RISE Explorer                  |
| `manuscript/`                | Quarto source of the manuscript, appendix, and response to reviewers |

## Setup

Clone the repository:

```bash
git clone https://github.com/meyer-lab/cccRISE-paper.git
```

The raw data of the acute lung allograft dysfunction (ALAD) and inflammatory bowel disease (IBD) cohorts are or will be publicly available. These are needed for certain runners and figures that require single-cell information.

The ALAD data will be deposited in the Gene Expression Omnibus (GEO) under accession [GSETBD](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSETBD) (placeholder: not yet public). The IBD data are available through ArrayExpress under accession [E-MTAB-16986](https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-16986). Download the count matrices and move them to `cccrise_paper/data/raw/` in your copy of the repository, named `BAL-scRNAseq.raw.h5ad` (ALAD) and `full_IBD_cohort.ivcsc.h5ad` (IBD).

Then, run every command from `paper/`:

```bash
cd paper
uv sync
```

On a machine with an NVIDIA GPU, run `uv sync --extra gpu`, which adds CuPy.

## Generating the figures

Build one figure or a single panel from one figure:

```bash
uv run cccrise-fbuild 2                      # output/figure2/figure2.svg
uv run cccrise-fbuild 2 rise_rank_selection  # one panel
uv run cccrise-fbuild S_alad_cohort          # a supplementary figure
```

Figures are saved as SVG by default. Add `--png` or `--pdf` for alternative image formats.

Build and save all figures and tables to `output/` with:

```bash
make figures
make tables
```

## Generating the manuscript

Render the Quarto manuscript after building all figures and tables with:

```bash
make manuscript
```

Generate and save the source data associated with the figures to `output/source_data/` using:

```bash
make source_data
```

## Commands

Individual analyses can each be performed using a command with `uv run <command>`. The runners print their options with `--help` and write their results under `cccrise_paper/data/`. Each runner takes an argument `--dataset`, either `alad` or `ibd`.

| Command                         | Module                                            | Purpose                                                                                            |
| ------------------------------- | ------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| `cccrise-run`                   | `cccrise_paper.runners.run_ccc_rise`              | Run the full CCC-RISE pipeline and save the RISE and CPD factor matrices.                          |
| `cccrise-riserank`              | `cccrise_paper.runners.run_rise_rank`             | Run the bi-cross-validation (BiCV) rank sweep across RISE ranks.                                   |
| `cccrise-cpdrank`               | `cccrise_paper.runners.run_cpd_rank`              | Run the CPD rank selection sweeps.                                                                 |
| `cccrise-reduced-rise`          | `cccrise_paper.runners.run_reduced_rise`          | Refit CCC-RISE at a reduced RISE rank.                                                             |
| `cccrise-stability`             | `cccrise_paper.runners.run_stability`             | Measure each component's stability under patient jackknife and seed refits.                        |
| `cccrise-significance`          | `cccrise_paper.runners.run_significance`          | Test communication for significance by permuting cells.                                            |
| `cccrise-nichenet`              | `cccrise_paper.runners.run_nichenet`              | Test CPD components against NicheNet downstream gene targets.                                      |
| `cccrise-altcommscore`          | `cccrise_paper.runners.run_alt_comm_score`        | Fit CPD with each of the four alternative communication scores on one RISE fit.                    |
| `cccrise-cohort`                | `cccrise_paper.runners.run_cohort`                | Summarize the cohort of a fit by sample and by cell type.                                          |
| `cccrise-alad-programs`         | `cccrise_paper.runners.run_alad_programs`         | Build the tables behind the ALAD program analyses from the final fit. Takes only `--dataset alad`. |
| `cccrise-ibd-programs`          | `cccrise_paper.runners.run_ibd_programs`          | Build the tables behind the IBD program analyses from the final fit. Takes only `--dataset ibd`.   |
| `cccrise-comparators`           | `cccrise_paper.runners.run_comparators`           | Choose ranks for and fit the comparator methods.                                                   |
| `cccrise-comparator-scores`     | `cccrise_paper.runners.run_comparator_scores`     | Compare the components of CCC-RISE with those of the comparator methods.                           |
| `cccrise-comparator-nichenet`   | `cccrise_paper.runners.run_comparator_nichenet`   | Run the NicheNet tests on the LR pairs of CCC-RISE and of every comparator method.                 |
| `cccrise-niches`                | `cccrise_paper.runners.run_niches`                | Run NICHES on a dataset's production fit and compare it with the cell populations of CCC-RISE.     |
| `cccrise-scriabin-seeds`        | `cccrise_paper.runners.run_scriabin_seeds`        | Test whether Scriabin's programs and CCC-RISE's LR sets are reproducible across random seeds.      |
| `cccrise-scriabin-reproduction` | `cccrise_paper.runners.run_scriabin_reproduction` | Summarize a rerun of the Scriabin paper's technical-noise analysis.                                |
| `cccrise-fbuild`                | `cccrise_paper.figures.common`                    | Build a figure or one of its panels.                                                               |
| `cccrise-sourcedata`            | `cccrise_paper.figures.source_data`               | Package the source data of the figures already built.                                              |

To rebuild the Explorer's per-cell tables in `app_data/` from the raw single-cell cohorts:

```bash
uv run python -m cccrise_paper.runners.build_app_data [--dataset alad ibd]
```
