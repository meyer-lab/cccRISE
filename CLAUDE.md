# CLAUDE.md

Guidance for AI coding agents (and human contributors) working in this repository.

## Maintainability checks for new/changed code

This project's dev dependency group (`uv sync --group dev`) includes several
static-analysis tools that are not wired into pre-commit/CI, so they won't
run automatically. Whenever you add or substantially modify Python code in
`cccrise/`, run the relevant tool(s) below yourself and address anything they
flag before considering the change done.

### Dead code -- vulture

```sh
uv run vulture cccrise/
```

Flags functions, variables, and imports that appear to be unused. Before
deleting a reported item, confirm with `grep`/`git grep` that it really has
no callers (vulture's confidence score is a heuristic, and a few things --
e.g. manually-invoked one-off scripts/cache builders -- are meant to have no
in-repo callers). If something is a deliberate exception, prefer leaving a
short comment explaining why over silencing the tool.

### Duplicated code -- jscpd

```sh
npx jscpd cccrise/ --min-lines 5 --min-tokens 50
```

(No install needed beyond Node/npx; jscpd is not a Python dependency.) Flags
copy-pasted blocks. Most relevant here: repeated statistics/plotting logic
across `figures/*.py` scripts, and repeated pipeline logic across
`validation/*.py`. If a new figure script or pipeline function duplicates an
existing block of 10+ lines, prefer extracting a shared helper (see
`figures/common.py` and `ccc_rise.run_ccc_rise_workflow` for
examples of helpers extracted this way) instead of copy-pasting.

### Cyclomatic complexity -- radon + xenon

```sh
uv run radon cc cccrise/ -n C -s   # list functions ranked C or worse
uv run radon mi cccrise/ -s        # maintainability index per file
uv run xenon --max-absolute B --max-modules A --max-average A cccrise/
```

`xenon` exits non-zero and prints every function/module exceeding the given
rank thresholds (A best -- F worst). Treat a new function ranked C or worse
as a signal to break it up: extract the branchy/loop-heavy interior into one
or more named helper functions (as opposed to introducing more parameters or
flags to the same function). A handful of pre-existing functions still
exceed these thresholds; it's fine to leave those alone unless you're
already modifying them, but don't add new ones.

## Why these aren't pre-commit hooks

`ruff`, `panache`, and `vale` (already in `.pre-commit-config.yaml`) are fast
and have an unambiguous pass/fail; they run on every commit. `vulture`,
`jscpd`, and `xenon` are noisier and require judgment calls (a flagged
function may be an intentional exception), so they're kept as tools to run
and reason about manually rather than hard commit gates.

## Writing style for user-facing text

Applies to the README, `docs/`, the Explorer app's text, CLI help, and the
docstrings of public functions. The style follows the manuscript's
introduction, results, and discussion, made shorter and plainer, as in
standard Python package docs.

**Sentences**

- One idea per sentence. Split a sentence that needs more than one comma
  clause or parenthetical to read.
- Put the actor first and use an active verb: "RISE projects cells onto
  eigen-states", "CPD decomposes the communication tensor". In instructions,
  address the reader with an imperative: "Load the data", "Choose the rank".
- Make the logic explicit with plain connectives at the start of a sentence:
  "So", "Thus", "Because", "However", "Instead", "Finally".
- State results and interpretation separately: what a plot or value shows,
  then what it means ("... rises with every rank, so it cannot choose a rank
  on its own").
- Use plain words: "use", not "leverage"; "shows", not "is indicative of".
  No marketing adjectives ("powerful", "nuanced", "biologically meaningful",
  "seamless").
- Prefer present tense. Use "we" only when describing the paper's analyses.

**Avoid**

- Telegraphic noun stacks and chained possessives ("the fit's cells' gene
  centering"). Rewrite with a verb or "of".
- Stacked parentheses, colon chains, and semicolons joining fragments. A
  parenthetical holds one short item: an abbreviation, a default, a unit, or
  an "e.g.,"/"i.e.," example.
- Dangling referents ("which the dataset's file then names"). Name the thing.
- Restating code that is shown directly beneath the text.

**Terms**

- Define an abbreviation at first use on each page: ligand–receptor (LR),
  bi-cross-validation (BiCV), factor match score (FMS), Canonical Polyadic
  Decomposition (CPD).
- "CCC-RISE" is the method; "cccRISE" is the package.
- Use the manuscript's vocabulary consistently: eigen-states (shared gene
  expression programs from RISE), RISE projections (each cell's projection
  onto the eigen-states), communication tensor (condition by sender eigen-state
  by receiver eigen-state by LR pair), component (one communication program),
  condition/sender/receiver/LR pair factors and their loadings, per-cell
  sender and receiver weights, rank, R²X, starts (seeded initializations).
  Code names such as `calculate_interaction_tensor` keep their names, but
  prose says "communication tensor".
- Write dimensions with "by", not ×: "condition by eigen-state by gene
  tensor", "cells by components".
- Join two names of equal rank with an en dash (–), not a hyphen:
  ligand–receptor, cell–cell, Benjamini–Hochberg, Kruskal–Wallis. Keep
  hyphens in code, identifiers, CLI flags, and compound modifiers
  ("single-cell", "eigen-state", "read-depth").

**Docstrings**

- NumPy style. A one-line summary in the imperative ("Fit RISE to ...").
  Add a short paragraph only when a reader needs it to use the function.
- Each parameter description is a sentence fragment that states what the
  value is and its default behavior. Do not repeat the type in prose.

**Example**

- Before: "Write a CCC-RISE fit (a RISE-fit AnnData and a `fit_ccc_cpd` /
  `run_ccc_rise_workflow` result) as the factors file
  `load_factors_to_anndata` reads."
- After: "Save a CCC-RISE fit to a NetCDF factors file. Pass the AnnData the
  fit was made on and the dict returned by `run_ccc_rise_workflow`. Load the
  file with `load_factors_to_anndata`."
