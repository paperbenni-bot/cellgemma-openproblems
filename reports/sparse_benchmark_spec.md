# OpenProblems PBMC Sparse Perturbation-Direction Benchmark — Pre-registered Spec

**Date:** 2026-12-17  
**Status:** Pre-registered before any new full 96-row generation.  
**Scope:** Derived benchmark on the 96 `public_test` rows of `de_train.h5ad`; not an official OpenProblems leaderboard submission.

## 1. Benchmark target

The target layer is `clipped_sign_log10_pval` from `de_train.h5ad`
(shape 402 × 5,317; values in [-4, 4]).

For every gene *g*, define the fixed training prior:

```text
prior[g] = mean over the 298 de_train train rows (split == "train" and not control)
           of clipped_sign_log10_pval[row, g]
```

The benchmark residual target is:

```text
residual[row, g] = clipped_sign_log10_pval[row, g] - prior[g]
```

The prior is computed once from the 298 train rows and is not changed after
looking at public-test results. No public_test labels enter the prior.

`is_de[row, g]` is the existing boolean `is_de` layer of `de_train.h5ad`.

For each row, define the primary directional positive sets:

```text
P+ = { g : is_de[row, g] and residual[row, g] > 0 }
P- = { g : is_de[row, g] and residual[row, g] < 0 }
```

The primary direction label is `sign(residual[row, g])`. A secondary raw
direction label is `sign(clipped_sign_log10_pval[row, g])`; both are reported.
Genes with zero residual (or zero target for the raw view) are excluded from sign
concordance denominators.

**Why this target:** Stage 1 is prompted to predict the residual from a
dataset-wide mean prediction, so `target - mean_target_train` is the closest
target-space analogue of what Stage 1 is asked to produce. The target is a
signed significance score, not expression.

## 2. Prediction format and OOV genes

The prediction is the raw Stage-1 response text, filtered to the 5,317
OpenProblems target genes:

- Tokens are whitespace-split; tokens are `+GENE` / `-GENE` (case-insensitive
  gene symbol, uppercase).
- Genes not in the 5,317 target panel are ignored.
- Only the first occurrence of each target gene is kept; later duplicate or
  opposite-sign occurrences are dropped (official CellGemma parser behavior).
- Calls preserve first-occurrence order within each sign.
- No decoder, no imputation, no fill for unmentioned genes, and no baseline
  fallback inside the model prediction.

The 322 target genes absent from CellGemma's 19,720-gene vocabulary can never be
emitted. Under the constrained logit-bias method, the additional 320 multi-token
target genes cannot be targeted by single-token bias; the constrained method can
reach at most 4,997 / 5,317 target genes (94.0%). Both limitations are reported
as coverage bounds, not hidden.

## 3. Fixed-budget metrics (primary)

**Budget:** `k = 32` calls per sign, `64` calls total. This matches the
128-token generation budget (~64 sign+gene pairs at ~2 tokens per call).

Given the ordered target-panel calls:

```text
calls+ = first min(32, number of + calls) genes, in emission order
calls- = first min(32, number of - calls) genes, in emission order
```

No fill is added when fewer than 32 calls exist. Fixed-budget metrics use the
fixed budget denominator (32 per sign, 64 total), so unfilled slots count as
non-hits. Variable-budget metrics divide by actual emitted calls and are
reported separately.

Primary **directional** hits:

```text
hits+ = |calls+ ∩ P+|
hits- = |calls- ∩ P-|
```

Metrics (combined = both signs; per-sign = 32-call budget):

- `precision@64 = (hits+ + hits-) / 64`
- `recall@64 = (hits+ + hits-) / (|P+| + |P-|)`
- `F1@64 = 2 * precision@64 * recall@64 / (precision@64 + recall@64)`
- `precision@32` / `recall@32` / `F1@32` separately for + and - calls.
- `macro_recall@64 = 0.5 * (hits+/|P+| + hits-/|P-|)`.
- `enrichment@64 = precision@64 / ((|P+| + |P-|) / (2 * 5,317))`.
  The denominator is the chance precision of a random signed call under the
  fixed 32/32 budget; per-sign enrichment@32 uses `precision@32 / (|P±| / 5,317)`.

Secondary fixed-k **magnitude** retrieval enrichment (matching the previous
pilot's fixed-k top-k metric, now with fixed k=64):

```text
top64_true = 64 genes with largest |residual[row, g]|
topk_magnitude_enrichment@64 =
    (# of calls in calls+ ∪ calls- that are in top64_true) / 64
    divided by (64 / 5,317)
```

Variable-budget metrics use all unique target calls: `precision_var`,
`recall_var`, `F1_var`, per-sign variable precision, and
`topk_magnitude_enrichment_var` with `k = number of emitted target calls`
(denominator `k / 5,317`).

Other reported metrics:

- `sign_concordance_emitted_is_de` (residual view): over all unique emitted
  target-panel genes with `is_de == True` and nonzero residual, fraction where
  predicted sign equals `sign(residual)`. Also report the raw-target-sign
  version.
- `sign_concordance` over all emitted target genes with nonzero residual
  (residual and raw views), and on the subsets `|target| >= 2` and
  `|residual| >= 2`.
- `AUROC_is_de` and `AUPRC_is_de`: gene-level relevance `is_de`; emitted genes
  receive rank score `1/(rank+1)` from first-occurrence rank across all target
  calls, non-emitted genes receive 0. Direction is evaluated separately by sign
  concordance; AUROC/AUPRC measure whether the model's sparse ranking finds
  `is_de` genes at all.
- Coverage: target-panel genes emitted, fraction of the 5,317 panel covered,
  fraction of parsed known genes in the target panel, run-to-run SD.

## 4. Bootstrap CIs

All CIs use 5,000 cluster-bootstrap resamples over the 96 public rows with fixed
seed `20261214`:

- Per-row metrics are first averaged over the 3 replicates (for sign
  concordance, weighted by the number of emitted `is_de` observations for that
  row).
- Rows are resampled with replacement; percentile 95% CIs are reported.
- Paired comparisons (constrained minus unconstrained, model minus baseline)
  use the same row resamples.

## 5. Methods

Both methods use control variant C (mean of 100 single DMSO cells in the IQR,
log1p-CPM), the same prompts, `max_new_tokens=128`, temperature 0.7, top-p 0.95,
top-k 64, and 3 stochastic replicates per row.

1. **Variant C unconstrained:** plain Stage-1 generation with Bifrost
   `x-bf-passthrough-extra-params: true`.
2. **Variant C constrained (`logit_bias`):**
   - +50 for the 4,997 single-token target genes;
   - −50 for the 14,725 single-token non-target CellGemma genes;
   - +50 for format tokens `+`, `-`, `▁+`, `▁-`, and space (both signs equally;
     direction is not biased).

The constrained method is a soft token-level constraint, not a grammar; its
realized target-panel precision is reported. The full 5,317-gene GBNF grammar
was tested and rejected as too slow (16 tokens: 47.1 s; 128 tokens: 576.9 s).

## 6. Baselines (no model calls)

All baselines are computed exclusively from the 298 train rows and use the same
residual target, fixed 32-per-sign/64-total budget, and metric functions.

- **`global_gene_prior`**: rank genes by signed `prior[g]` (per-gene train mean
  target); select top 32 highest scores for + calls and bottom 32 lowest scores
  for - calls. This is a gene-level raw-direction prior. Its formal residual
  prediction is zero; a separate `global_residual_abstain` baseline makes no
  calls (precision/recall 0, AUROC 0.5) and is reported for completeness.
- **`mean_across_compounds`**: for each row, compute the mean residual over all
  train rows with the same cell type (i.e., average across compounds for that
  cell type). Select top 32 scores for + and bottom 32 for -.
- **`mean_across_cell_types`**: for each row, compute the mean residual over all
  train rows with the same compound (i.e., average across cell types for that
  compound). Select top 32 scores for + and bottom 32 for -. If a public
  compound has no train rows, fall back to zero predictions.
- **`combined_prior`**: average of the `mean_across_compounds` and
  `mean_across_cell_types` residual scores; top 32 / bottom 32.
- **`zero_residual_abstain`**: no calls (the exact residual of the global mean
  baseline); reported as an abstention reference.

Baselines use deterministic gene-index tie-breaking. Their `AUROC_is_de` /
`AUPRC_is_de` ranking score is `|predicted residual|`.

## 7. Execution plan and sanity checks

1. **Phase 1:** rescore existing 30-row pilot (30 requests), 126-request bridge
   (variant A/B/C), and 42-request constrained responses with these metrics.
   Report a short preliminary table; this is not the main result.
2. **Phase 2 (core):** all 96 `public_test` rows × 2 methods × 3 replicates =
   **576 sequential requests** at 128 tokens. Responses are checkpointed to
   JSONL per response and resumable by `(method, row_id, replicate)`. Verify
   prompt hashes are identical across replicates and methods.
3. **Phase 3 (optional):** if the core run completes cleanly, run a 96-request
   512-token constrained single-replicate ablation on all 96 public rows and
   report sensitivity separately. It will not block the core report.
4. **Phase 4:** score all methods and baselines, produce
   `reports/sparse_benchmark.md`, summary JSON/CSV, per-cell-type and
   per-compound breakdowns, and a clear verdict.

No private-test labels will be loaded or used. No train or private-test
generation beyond the 96 public rows will be run.

## 8. Caveats and derived-benchmark status

This is a **derived benchmark**, not an official OpenProblems leaderboard
evaluation. Key differences:

- The target is residual *direction* on the signed significance score, not the
  final differential-expression direction or a dense expression profile.
- The model produces sparse signed calls; unmentioned genes abstain. Baseline
  dense score vectors are converted to the same sparse top-k format.
- The prior and direction labels are derived from the `clipped_sign_log10_pval`
  and `is_de` layers, which combine magnitude and significance; residual
  direction is not identical to final DE direction for every gene (we report
  both residual and raw sign).
- 322 target genes are outside CellGemma's vocabulary, and 320 multi-token
  target genes are unreachable under the logit-bias constraint.
- Public test has only B cells and Myeloid cells; no T/NK public rows.
- Results are specific to the local Bifrost/llama.cpp serving configuration and
  stochastic decoding with 3 replicates.
