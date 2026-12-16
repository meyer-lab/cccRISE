# CCC-RISE paper

This folder holds the analyses, figures, and manuscript of the CCC-RISE paper. It is a separate [uv](https://docs.astral.sh/uv/) project, `cccRISE-paper` (import name `cccrise_paper`), and installs the `cccrise` package from the parent folder.

| Path                         | Contents                                                             |
| ---------------------------- | -------------------------------------------------------------------- |
| `cccrise_paper/runners/`     | Commands that fit the models and compute the results                 |
| `cccrise_paper/comparators/` | Comparator methods, including the R scripts for Scriabin and NICHES  |
| `cccrise_paper/validation/`  | Stability, significance, and NicheNet analyses                       |
| `cccrise_paper/figures/`     | One package per figure, with one module per panel                    |
| `cccrise_paper/data/`        | Committed results, with their provenance                             |
| `manuscript/`                | Quarto source of the manuscript, appendix, and response to reviewers |

## Setup

Run every command from `paper/`:

```bash
cd paper
uv sync
```

On a machine with an NVIDIA GPU, run `uv sync --extra gpu` instead, which adds CuPy. Always pass `--extra gpu` there, because plain `uv sync` removes CuPy again.

The raw data of the acute lung allograft dysfunction (ALAD) and IBDverse (IBD) cohorts are on the lab server, under `/opt/IVCSC/`. The runners that load cells, and some figures, need them.

## Figures and manuscript

Build one figure, or one of its panels:

```bash
uv run cccrise-fbuild 2                      # output/figure2/figure2.svg
uv run cccrise-fbuild 2 rise_rank_selection  # one panel
uv run cccrise-fbuild S_alad_cohort          # a supplementary figure
```

A panel's name is its module's name in the figure's package. Add `--png` to save a PNG instead, or `--pdf` to save a PDF beside the SVG.

| Target                   | Does                                                                                                                        |
| ------------------------ | --------------------------------------------------------------------------------------------------------------------------- |
| `make figures`           | Build the manuscript's figures whose code changed, into `output/`                                                           |
| `make source_data`       | Build the figures, then package their source data into `output/source_data/`. Updates `manuscript/source_data_manifest.md`. |
| `make source_data_check` | Rebuild every figure and check that its source data is unchanged                                                            |
| `make tables`            | Build the appendix tables into `output/tables/`                                                                             |
| `make manuscript`        | Build the tables and render the manuscript. Needs Quarto. Run `make figures` first.                                         |
| `make test`              | Run the tests. Some are skipped without the raw data.                                                                       |
| `make ty`                | Run the type checker                                                                                                        |

## Commands

Run a command with `uv run <command>`. The runners print their options with `--help`. They write their results under `cccrise_paper/data/`, with provenance. `--dataset` takes `alad` or `ibd`, the datasets registered in `cccrise_paper.runners.datasets.DATASETS`. In the table, CPD is Canonical Polyadic Decomposition and LR is ligand–receptor.

| Command                         | Module                                            | Purpose                                                                                            |
| ------------------------------- | ------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| `cccrise-run`                   | `cccrise_paper.runners.run_ccc_rise`              | Run the full CCC-RISE pipeline and save the dataset's canonical factors file.                      |
| `cccrise-riserank`              | `cccrise_paper.runners.run_rise_rank`             | Choose the RISE rank by bi-cross-validation (BiCV).                                                |
| `cccrise-cpdrank`               | `cccrise_paper.runners.run_cpd_rank`              | Choose the CPD rank on the communication tensor.                                                   |
| `cccrise-reduced-rise`          | `cccrise_paper.runners.run_reduced_rise`          | Refit CCC-RISE at a lower RISE rank for the label-sensitivity panels.                              |
| `cccrise-stability`             | `cccrise_paper.runners.run_stability`             | Measure each component's stability under patient jackknife and seed refits.                        |
| `cccrise-significance`          | `cccrise_paper.runners.run_significance`          | Test communication for significance by permuting cells.                                            |
| `cccrise-nichenet`              | `cccrise_paper.runners.run_nichenet`              | Test CPD components against NicheNet downstream targets.                                           |
| `cccrise-altcommscore`          | `cccrise_paper.runners.run_alt_comm_score`        | Fit CPD with each of the four communication scores on one RISE fit.                                |
| `cccrise-cohort`                | `cccrise_paper.runners.run_cohort`                | Summarize the cohort of a fit by sample and by cell type.                                          |
| `cccrise-alad-programs`         | `cccrise_paper.runners.run_alad_programs`         | Build the tables behind the ALAD program analyses from the final fit. Takes only `--dataset alad`. |
| `cccrise-ibd-programs`          | `cccrise_paper.runners.run_ibd_programs`          | Build the tables behind the IBD program analyses from the final fit. Takes only `--dataset ibd`.   |
| `cccrise-comparators`           | `cccrise_paper.runners.run_comparators`           | Choose ranks for and fit the comparator methods, which pool cells by annotation.                   |
| `cccrise-comparator-scores`     | `cccrise_paper.runners.run_comparator_scores`     | Compare the components of CCC-RISE with those of the comparators.                                  |
| `cccrise-comparator-nichenet`   | `cccrise_paper.runners.run_comparator_nichenet`   | Run the NicheNet tests on the LR pairs of CCC-RISE and of every comparator.                        |
| `cccrise-niches`                | `cccrise_paper.runners.run_niches`                | Run NICHES on a dataset's production fit and compare it with the cell populations of CCC-RISE.     |
| `cccrise-scriabin-seeds`        | `cccrise_paper.runners.run_scriabin_seeds`        | Test whether Scriabin's programs and CCC-RISE's LR sets reproduce between random seeds.            |
| `cccrise-scriabin-reproduction` | `cccrise_paper.runners.run_scriabin_reproduction` | Summarize a rerun of the Scriabin paper's technical-noise analysis.                                |
| `cccrise-fbuild`                | `cccrise_paper.figures.common`                    | Build a figure or one of its panels.                                                               |
| `cccrise-sourcedata`            | `cccrise_paper.figures.source_data`               | Package the source data of the figures already built.                                              |

NICHES and Scriabin run in R, outside the uv environment. `cccrise-niches` needs a clone of NICHES and an R library with Seurat. The Scriabin commands read the output of the R scripts in `cccrise_paper/comparators/scriabin/`.
