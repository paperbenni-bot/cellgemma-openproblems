# cellgemma-openproblems

Feasibility pilot for a custom **CellGemma Stage-2 decoder** on the
[OpenProblems perturbation-prediction](https://openproblems.bio/) target
`clipped_sign_log10_pval`.

**Status: three pilots plus the full 96-row sparse benchmark complete; all
NO-GO.** CellGemma's raw sparse directional calls do not beat simple train-only
marginals on the derived sparse benchmark. See
[`reports/sparse_benchmark.md`](reports/sparse_benchmark.md) and the prior
pilot reports [`reports/pilot.md`](reports/pilot.md),
[`reports/bridge_pilot.md`](reports/bridge_pilot.md), and
[`reports/bridge_constrained.md`](reports/bridge_constrained.md).

## What this repo does

- Builds an approximate expression-space control from DMSO pseudobulk
  (`log1p(CPM)`), averaged by cell type and mapped to CellGemma's 19,720-gene
  vocabulary.
- Builds a `Mean Global prediction` baseline from the de_train train split:
  `max(0, control + mean_logFC)`.
- Selects a deterministic 30-row pilot (20 train, 10 public test) covering
  B / Myeloid / NK / T cells.
- Runs CellGemma Stage 1 sequentially through the local Bifrost/llama.cpp
  endpoint and caches responses.
- Scores parsed `+GENE` / `-GENE` lists against the signed-significance target,
  both raw and as a residual from the training gene mean.
- Fits a tiny ridge sanity-check decoder and compares it with the global-mean
  baseline on the same pilot rows.
- Estimates full-data generation cost from measured latency.
- The second pilot adds matched single-cell control variants, 3 stochastic
  replicates per row, run-to-run variance, and a fixed-k robustness check.
- The third pilot adds target-gene `logit_bias` through Bifrost's
  `x-bf-passthrough-extra-params` header, with a 100% target-panel precision.

This is **not** a leaderboard submission. Public-test labels are used only for
pilot evaluation; private-test labels are never loaded.

## Quick start

Requirements: `uv`, local data in `/home/bioarmbox/stuff/openproblems-data`,
CellGemma weights in `/home/bioarmbox/models/cellgemma/weights`, and Bifrost at
`http://127.0.0.1:8081/v1`.

```bash
uv sync
uv run cellgemma-pilot prepare      # controls, baseline, pilot rows, prompts
uv run cellgemma-pilot generate     # sequential Stage 1; cached JSONL
uv run cellgemma-pilot score        # raw + residual signal checks
uv run cellgemma-pilot decoder      # tiny ridge sanity check
uv run cellgemma-pilot bootstrap    # row-level 95% CIs
uv run cellgemma-pilot cost         # 128/256/512-token cost projection
uv run cellgemma-pilot publish      # copy small reports into reports/
uv run ruff check && uv run ty check && uv run pytest
```

Generation is cached by `row_id`; rerunning `generate` only fills missing rows.
Use `--limit N` for a smoke test and `--max-tokens` to change the budget.

## Bridge-fix pilot (second pilot)

The second pilot tests matched single-cell controls (variants A/B/C) and
sampling replicates:

```bash
uv run cellgemma-pilot bridge-prepare
uv run cellgemma-pilot bridge-generate
uv run cellgemma-pilot bridge-score
uv run cellgemma-pilot bridge-decoder
uv run cellgemma-pilot bridge-finalize
```

Results and the go/no-go decision are in
[`reports/bridge_pilot.md`](reports/bridge_pilot.md).

## Target-gene-constrained pilot (third pilot)

Bifrost forwards native llama.cpp fields only with the
`x-bf-passthrough-extra-params: true` header. The constrained pilot uses
`logit_bias` over single-token target genes:

```bash
uv run cellgemma-pilot constrained-prepare
uv run cellgemma-pilot constrained-generate --method logit_bias
uv run cellgemma-pilot constrained-score
uv run cellgemma-pilot constrained-decoder
uv run cellgemma-pilot constrained-finalize
```

Results: [`reports/bridge_constrained.md`](reports/bridge_constrained.md).

## Full sparse-direction benchmark (all 96 public_test rows)

The full derived benchmark is pre-registered in
[`reports/sparse_benchmark_spec.md`](reports/sparse_benchmark_spec.md) and
scored at a fixed 32-up/32-down budget with resumable sequential generation:

```bash
uv run cellgemma-pilot sparse-prepare
uv run cellgemma-pilot sparse-generate                 # 576 requests, resumable
uv run cellgemma-pilot sparse-preliminary
uv run cellgemma-pilot sparse-score
uv run cellgemma-pilot sparse-generate --methods constrained_C --reps 1 --max-tokens 512
uv run cellgemma-pilot sparse-score-512                # optional ablation
```

Headline: constrained CellGemma P@64 0.0929 vs combined train-only prior
0.4043; `is_de` residual sign 0.4708 vs 0.9442. Verdict: NO-GO.

## Layout

```
src/cellgemma_openproblems/
  data.py       controls, baseline, gene mapping, prepared arrays
  prompts.py    pure prompt/parse helpers mirrored from CellGemma inference
  pilot.py      deterministic row selection and prompt materialisation
  stage1.py     sequential Bifrost client and JSONL cache
  signal.py     raw/residual sign, enrichment, coverage metrics
  decoder.py    tiny ridge decoder and evaluation
  bootstrap.py  row-level confidence intervals
  bridge.py     control variants A/B/C, bridge rows, replicate generation
  bridge_signal.py  replicate-aware signal and bootstrap metrics
  bridge_decoder.py tiny decoder re-check on the best variant
  constrained.py target-gene token bias, constrained generation and criteria
  sparse_benchmark.py public_test selection, prompts, resumable generation
  sparse_eval.py fixed-k sparse metrics, baselines, bootstrap, scoring
  cli.py        `cellgemma-pilot` entry point
tests/          21 unit tests; no network or large data required
reports/        committed small results (pilot rows, responses, metrics)
artifacts/      local only (ignored): prepared arrays, full caches
```

## Data and target

- `de_train.h5ad`: 402 × 5,317. Target layer
  `clipped_sign_log10_pval` ∈ [-4, 4]; 298 train / 96 public_test / 8 control.
- `de_test.h5ad`: 151 × 5,317 private_test rows (B / Myeloid).
- `pseudobulk.h5ad`: 3,318 × 21,265 raw counts; 288 DMSO controls.
- `sc_counts_reannotated_with_counts.h5ad`: 298,087 × 21,265 single cells;
  raw counts are in `.raw.X` (not a `layers['counts']` entry); 28,452 DMSO
  control cells.
- CellGemma vocabulary: 19,720 genes; 4,995 of 5,317 target genes are present,
  322 are not.

The target is a **signed significance score**, not expression. The prompt's
control/baseline are expression approximations; this mismatch is the central
risk documented in the report.

## Environment variables

| Variable | Default |
| --- | --- |
| `OPENPROBLEMS_DATA` | `/home/bioarmbox/stuff/openproblems-data` |
| `CELLGEMMA_WEIGHTS` | `/home/bioarmbox/models/cellgemma/weights` |
| `CELLGEMMA_BASE_URL` | `http://127.0.0.1:8081/v1` |
| `CELLGEMMA_MODEL` | `cellgemma/cellgemma-e4b` |
| `CELLGEMMA_API_KEY` | `local` |
| `CELLGEMMA_ARTIFACTS` | `./artifacts` |
| `CELLGEMMA_REPORTS` | `./reports` |
