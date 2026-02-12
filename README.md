# xenium-kidney (Xenium processing scaffold)

This repository is scaffolded from the structure and workflow used in `baloMS`, adapted for processing a new Xenium kidney dataset.

The goal is to keep a similar analysis layout while giving you reusable Xenium utility modules and starter notebooks for kidney analysis.

## Repository layout

- `utils/`
  - `xenium_io.py` — robust loaders to build AnnData from Xenium parquet exports (`transcripts.parquet`, `cells.parquet`), including nucleus-only or nucleus+distance filters.
  - `spatial_utils.py` — plotting and spatial helper functions used by the notebooks.
- `notebooks/notebooks-00/`
  - `00-batch-processing.ipynb` — batch load + QC + clustering scaffold.
  - `02-MANA-kidney.ipynb` — MANA and downstream scoring workflow scaffold.
  - `xenium_qc/` — example QC figures and CSV summaries from the template dataset.
- `notebooks/query.json`
  - metadata template for downstream reporting/export.
- `notebooks/xenium_qc/`
  - location for generated QC plots and CSV summaries.
- `data/`
  - local output location for generated `.h5ad` files (ignored by git).

## Outputs (default naming)

The notebooks now default to names with the `xenium_kidney` prefix, for example:

- `data/xenium_kidney_raw.h5ad`
- `data/xenium_kidney_clustered.h5ad`
- `data/xenium_kidney_clustered_MANA.h5ad`

## Before running

1. Update notebook `base_dir` values to your local Xenium run directory.
2. Verify package availability in your environment (`scanpy`, `anndata`, `squidpy`, `scvi-tools`, `cellcharter`, optional `cytetype`).
3. If using MANA helpers from another repo, update any `sys.path.append(...)` paths accordingly.

## Notes

- Large files (`.h5ad`, parquet, etc.) are intentionally git-ignored.
- This repo is scaffolded from the pancreas project and includes example QC artifacts for reference.
