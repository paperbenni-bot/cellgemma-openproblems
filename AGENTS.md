# Agent notes

This repository is a **feasibility pilot** for using CellGemma Stage-1 output
(`+GENE` / `-GENE` ranked residual DEGs) as input to a custom Stage-2 decoder
for the OpenProblems perturbation-prediction target
`clipped_sign_log10_pval`.

## Hard rules

- The dataset and model weights are read-only and live outside this repo:
  - data: `/home/bioarmbox/stuff/openproblems-data/`
  - CellGemma weights: `/home/bioarmbox/models/cellgemma/weights/`
- Do **not** run the full 545-row generation without explicit approval. The
  committed deliverable is the 30-row pilot.
- Never train on `public_test` or `private_test` labels. `public_test` labels
  are used only for pilot evaluation; `private_test` labels are never touched.
- Stage-1 inference is single-slot: send requests **sequentially**.
- Use `uv` only. No pip, no conda.
- Large files stay out of git (`data/`, `artifacts/` are ignored). Only small
  JSON/CSV summaries under `reports/` are committed.

## Reproduce

```bash
uv sync
uv run cellgemma-pilot prepare
uv run cellgemma-pilot generate
uv run cellgemma-pilot score
uv run cellgemma-pilot decoder
uv run ruff check
uv run ty check
uv run pytest
```

## Environment overrides

- `OPENPROBLEMS_DATA` (default `/home/bioarmbox/stuff/openproblems-data`)
- `CELLGEMMA_WEIGHTS` (default `/home/bioarmbox/models/cellgemma/weights`)
- `CELLGEMMA_BASE_URL` (default `http://127.0.0.1:8081/v1`)
- `CELLGEMMA_MODEL` (default `cellgemma/cellgemma-e4b`)
- `CELLGEMMA_API_KEY` (default `local`)
