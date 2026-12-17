# Agent notes

This repository is a **feasibility pilot** for using CellGemma Stage-1 output
(`+GENE` / `-GENE` ranked residual DEGs) as input to a custom Stage-2 decoder
for the OpenProblems perturbation-prediction target
`clipped_sign_log10_pval`.

## Hard rules

- The dataset and model weights are read-only and live outside this repo:
  - data: `/home/bioarmbox/stuff/openproblems-data/`
  - single-cell public file: `sc_counts_reannotated_with_counts.h5ad`
    (raw counts in `.raw.X`; `X` is already log1p-normalized)
  - CellGemma weights: `/home/bioarmbox/models/cellgemma/weights/`
- Do **not** run the full 545-row generation without explicit approval. The
  committed deliverable is the 30-row pilot.
- Never train on `public_test` or `private_test` labels. `public_test` labels
  are used only for pilot evaluation; `private_test` labels are never touched.
- Stage-1 inference is single-slot: send requests **sequentially**.
- Use `uv` only. No pip, no conda.
- Large files stay out of git (`data/`, `artifacts/` are ignored). Only small
  JSON/CSV summaries under `reports/` are committed.

## Bifrost native fields

Bifrost only forwards llama.cpp-native fields (`grammar`, `logit_bias`, ...)
when the request includes `x-bf-passthrough-extra-params: true`. Both clients
send this header by default; do not remove it.

## Full sparse benchmark

The public_test-only sparse benchmark is pre-registered in
`reports/sparse_benchmark_spec.md`. Do not change the prior, budget (32 per sign
/ 64 total), or metric definitions after seeing results. The full core run uses
576 sequential requests (96 public rows × 2 methods × 3 reps) plus an optional
512-token constrained ablation (96 requests). Verdict is NO-GO: CellGemma loses
to all non-abstaining train-only baselines.

## Bridge-fix pilot

The second pilot uses matched single-cell controls and replicates. Its
pre-registered go criteria are fixed in the task and must not be moved:

- `is_de` residual sign concordance >= 0.55 with bootstrap CI lower bound > 0.50;
- top-k enrichment >= 1.5 with CI excluding 1;
- decoder MRRMSE improvement >= 0.01 over the global-mean baseline.

Do not run the full 545-row generation even if the pilot passes; stop and
recommend the next step.

The constrained pilot uses fixed-k=100 top-k enrichment. It remains NO-GO:
`is_de` residual sign 0.567 [0.322, 0.756], fixed-k=100 top-k 1.620
[0.772, 2.671], decoder improvement -0.00071.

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
