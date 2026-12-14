# Bridge-fix pilot report (second pilot)

**Date:** 2026-12-14  
**Scope:** 14-row bridge-fix pilot, 3 control variants, 3 stochastic replicates  
**Verdict:** **NO-GO** for a full 545-row generation run. Variant C is the
closest, but the pre-registered sign criterion and decoder criterion both fail;
the top-k criterion passes only under the original variable-k definition and is
not robust to a fixed-k check.

No private-test labels were loaded. No full 545-row generation was run.

## 1. What changed from the first pilot

The first pilot's bridge was pseudobulk `log1p(CPM)` control + limma
`mean_logFC`, averaged over six annotated cell types. This pilot adds matched
single-cell controls and controls sampling noise:

| Variant | Control profile |
| --- | --- |
| A | Pseudobulk DMSO average, `log1p(CPM)` (first-pilot baseline) |
| B | One representative DMSO cell per cell type, chosen near median library size, `log1p(CPM)` |
| C | Mean of 100 DMSO cells per cell type (IQR library sizes), each `log1p(CPM)` first |

All variants are mapped to CellGemma's 19,720-gene vocabulary and the 5,317
target genes. The prompt and `Mean Global prediction = max(0, control +
mean_logFC)` construction are otherwise held fixed, so the comparison isolates
the control profile. Prompts were hashed and verified identical across the three
replicates of each (row, variant).

### Data note

The public single-cell file is 298,087 × 21,265. It did **not** contain a
`layers['counts']` entry; raw counts live in `.raw.X`. `X` is already
`log1p`-normalized. The pilot uses `.raw.X` for normalization and records
`counts_source: raw.X` in `reports/bridge_controls_metadata.json`. The
single-cell `cell_type` field is already collapsed to B / Myeloid / NK / T
cells, so the six-to-four mapping was only needed for the old pseudobulk file.

There were 28,452 DMSO control cells across the four types. Median library size
was 5,432 counts. Variant B is intentionally sparse (1,353–3,982 positive
vocab genes); variant C retains 9,776–11,427 positive genes and overlaps
variant A's top-1,000 source genes by 88–96% (B: 45–66%).

## 2. Pilot design and cost

- **14 rows:** 8 train (2 each of B / Myeloid / NK / T) and 6 public test
  (3 B, 3 M). Public test has no NK/T rows.
- **3 variants × 3 replicates × 14 rows = 126 sequential Stage-1 requests.**
- `max_new_tokens=128`, temperature 0.7, top-p 0.95, top-k 64, stop
  `<turn|>` / `<eos>`, seeds varied per replicate.
- Mean prompt size 4,142 tokens; mean generation 122 completion tokens;
  mean wall-clock **9.3 s/request**; total generation **19.2 min**.
- 10 short generations stopped before 128 tokens; all responses are retained.

Rows and exact prompts/responses:

- `reports/bridge_rows.csv`
- `reports/bridge_stage1_responses.json`
- `reports/bridge_signal_metrics.json`
- `reports/bridge_decoder_metrics.json`
- `reports/bridge_pilot_metrics.json`

Commands:

```bash
uv run cellgemma-pilot bridge-prepare
uv run cellgemma-pilot bridge-generate
uv run cellgemma-pilot bridge-score
uv run cellgemma-pilot bridge-decoder
uv run cellgemma-pilot bridge-finalize
uv run ruff check && uv run ty check && uv run pytest
```

## 3. Coverage

| Variant | Target genes / response | Parsed genes in target panel | Target-panel coverage | Run-to-run SD of target genes |
| --- | ---: | ---: | ---: | ---: |
| A | 35.3 | 56.2% | 0.66% | 6.25 |
| B | 39.9 | 66.4% | 0.75% | 9.60 |
| C | 37.5 | 59.7% | 0.70% | 9.23 |

Single-cell controls increase the fraction of emitted genes that are in the
OpenProblems panel, especially B (+10.2 points), but coverage remains below 1%
of the 5,317 genes. The decoder still has to supply almost all gene predictions
from a prior or gene representation.

## 4. Signal against the pre-registered criteria

All metrics are over parsed target-panel genes. The residual view compares to
`target - gene_prior`, where `gene_prior` is the mean target over all 298 train
rows (leave-one-row-out for train rows). "Top-k" follows the first pilot's
definition: `k = number of emitted target genes` for that response.

### Criterion 1 — `is_de` residual sign concordance ≥ 0.55 with CI lower > 0.50

| Variant | Estimate (gene-weighted) | 95% cluster-bootstrap CI | Row mean | Pass |
| --- | ---: | ---: | ---: | :---: |
| A | 0.520 | [0.314, 0.690] | 0.497 | **FAIL** |
| B | 0.480 | [0.263, 0.640] | 0.381 | **FAIL** |
| C | **0.582** | **[0.339, 0.771]** | 0.567 | **FAIL** |

Variant C is the only variant whose point estimate exceeds 0.55, but its CI
lower bound is 0.339, far below the required > 0.50. The estimate is also
split-dependent: C is **0.398 on train** (n=206 is_de observations) and **0.771
on public test** (n=201). A leave-one-row-out check ranges from **0.478**
(removing public row `public_test-95`, which alone has 93 is_de observations at
0.935 concordance) to **0.646** (removing `train-166`). C is not a stable
>0.55 signal.

Paired row comparisons:

- C − A: **+0.036** [−0.083, +0.142], not significant.
- C − B: **+0.186** [+0.052, +0.343].
- B − A: **−0.164** [−0.339, −0.028]; the single-cell representative is
  significantly worse than pseudobulk.

### Criterion 2 — top-k enrichment ≥ 1.5 with CI excluding 1

| Variant | Variable-k enrichment | 95% CI | Pass | Fixed k=100 | 95% CI | Robust? |
| --- | ---: | ---: | :---: | ---: | ---: | :---: |
| A | 3.313 | [1.236, 6.406] | **PASS** | 1.139 | [0.607, 1.836] | no |
| B | 3.409 | [1.428, 5.865] | **PASS** | 1.241 | [0.519, 2.241] | no |
| C | 3.501 | [1.452, 6.093] | **PASS** | 1.291 | [0.506, 2.304] | no |

The pre-registered variable-k criterion passes for all variants, but it is
fragile: with only ~35–40 emitted target genes, a single hit in the top-k set
moves the enrichment by several units. The run-to-run SD is 1.7–3.0. A post-hoc
fixed-k=100 check gives only 1.1–1.3× with CIs including 1. This is not robust
evidence of a real top-of-list signal. The formal criterion is still reported as
PASS, but it does not rescue the overall decision.

### Criterion 3 — decoder MRRMSE improvement ≥ 0.01

Best variant C, 24 train replicate rows (8 rows × 3 reps), 18 test replicate
rows (6 public rows × 3 reps), predictions averaged across replicates. Gene
prior uses all 298 train rows; decoder is a ridge on residual features.

| Model | MRRMSE | MAE | Pearson | Spearman |
| --- | ---: | ---: | ---: | ---: |
| Global mean, all 298 train rows | **1.2342** | 0.9224 | 0.2020 | 0.2012 |
| Global mean, bridge train rows | 1.2918 | 0.9887 | 0.1564 | 0.1607 |
| Scalar train mean | 1.2524 | 0.9262 | n/a | n/a |
| Zero | 1.2540 | 0.9258 | n/a | n/a |
| Ridge, prior only | 1.2348 | 0.9225 | 0.2014 | 0.2005 |
| Ridge, LLM output only | 1.2339 | 0.9218 | 0.2042 | 0.2026 |
| **Ridge, prior + LLM output** | **1.2345** | 0.9221 | 0.2018 | 0.2009 |
| Ridge, full, replicate 0 only | 1.2353 | 0.9232 | 0.2004 | 0.2000 |

- Full decoder improvement over global mean: **−0.00032**
  [95% CI −0.00165, +0.00102]. **FAIL** (needs +0.01).
- LLM-only decoder improvement: **+0.00034** [−0.00016, +0.00093].
  Statistically indistinguishable from zero and far below +0.01.
- Replicate averaging does not rescue the decoder.

The 6 public rows used here are harder than the full public set: their global
mean MRRMSE is 1.234 versus 0.999 on all 96 public rows, so absolute values are
not comparable to the published baseline, but the paired comparison is valid.

## 5. Grammar / logit-bias probe

A cheap three-request probe was run against Bifrost/llama.cpp:

- Baseline: normal `+GENE/-GENE` output.
- `grammar: root ::= "+A"` was accepted with HTTP 200 but the output was normal
  unconstrained genes, not `+A`.
- `logit_bias` was accepted with HTTP 200 but produced a normal gene list; there
  was no evidence it was applied.

Target-gene-constrained decoding is therefore **not available through this
Bifrost path as used**, and was not part of the pilot. A direct llama.cpp
grammar endpoint or a custom constrained sampler would be needed.

## 6. Verdict

**NO-GO.** The pre-registered GO condition requires all three criteria. Results:

1. `is_de` residual sign: **FAIL** for A/B/C. C is closest at 0.582, but its CI
   lower bound is 0.339 and its train/public split is 0.398/0.771.
2. Top-k enrichment: **PASS** under the original variable-k definition for all
   variants, but **not robust** to fixed-k=100 and has very large run-to-run
   variance.
3. Decoder improvement: **FAIL**; best improvement is +0.00034, not +0.01.

The single-cell controls did change the output distribution: B increased
target-panel precision but lowered sign concordance; C improved the public-test
point estimate without a stable overall effect. Neither is a reliable bridge
fix. Do **not** run the full 545-row generation.

## 7. Closest variant and cheapest next experiment

Variant C is the only variant close to the sign threshold on the weighted point
estimate (0.582 vs 0.55), but the evidence is too unstable to proceed. The
cheapest informative next experiment is:

- **C only**, 30–40 additional public-test rows (balanced B/Myeloid) plus
  10–20 train rows, 3 replicates each (~120–180 requests, ~20–30 min).
- Pre-register **fixed-k=100** top-k enrichment and a row-level (not
  gene-weighted) sign endpoint before running.
- Require the public-test `is_de` residual sign CI lower bound > 0.50 and a
  decoder improvement ≥ 0.01 on held-out rows before generating the 298 train
  rows.

If C's public-test advantage collapses when more rows are added, the bridge is
not the remaining blocker. A full 545-row run would cost only ~2 h at 128
tokens, but the pilot does not justify spending it.

## 8. Unknowns

- Only 14 rows (6 public), so CIs are wide; the C public estimate is driven by
  two rows with many is_de observations.
- One generation per replicate (3 per row/variant); 10/126 responses stopped
  before 128 tokens.
- No target-gene-constrained decoding; no official CellGemma Stage-2 decoder.
- The target is signed significance, not expression; this bridge still uses an
  expression-space control and mean logFC.
- Private-test labels were never loaded or used.
- The public single-cell file's layout differs from the task description
  (`raw.X` rather than `layers['counts']`); this is documented in the metadata.
