# CellGemma × OpenProblems pilot report

**Date:** 2026-12-14  
**Scope:** 30-row feasibility pilot, not a benchmark submission  
**Verdict:** **No-go for a full 545-row generation run on the current data/prompt
bridge.** Stage-1 output has little usable sign signal on genes that matter, only
covers ~0.7% of the 5,317 target genes per row at 128 tokens, and the tiny
Stage-2 decoder does not beat the global-mean baseline.

## 1. What was run

The pilot used the local CellGemma E4B endpoint (Bifrost / llama.cpp,
`cellgemma/cellgemma-e4b`) sequentially, one request at a time, with
`max_new_tokens=128`, temperature 0.7, top-p 0.95, top-k 64, stop
`<turn|>` / `<eos>`. Prompts follow the official CellGemma format, with a
4,144-token prompt on average (1,000-gene `Source:` and `Mean Global prediction:`
lists).

Pilot rows: **20 train + 10 public_test**, deterministic selection with seed
`20261214`, five train rows per cell type (B, Myeloid, NK, T) and five
public-test rows each for B and Myeloid. Public test has no NK/T rows. Full row
list: [`pilot_rows.csv`](pilot_rows.csv). Raw responses:
[`stage1_responses.json`](stage1_responses.json).

Reproduce:

```bash
uv sync
uv run cellgemma-pilot prepare
uv run cellgemma-pilot generate
uv run cellgemma-pilot score
uv run cellgemma-pilot decoder
uv run cellgemma-pilot bootstrap
uv run cellgemma-pilot cost
uv run cellgemma-pilot publish
```

## 2. Data bridge (important approximation)

- DMSO pseudobulk controls (288 rows) were normalised per sample as
  `log1p(counts / total * 1e4)`, averaged by mapped cell type
  (T CD4+/CD8+/Treg → T cells; NK/B/Myeloid kept), and mapped to CellGemma's
  19,720-gene vocabulary (uppercase; missing = 0).
- `Mean Global prediction` = `max(0, control + mean_logFC)`, where `mean_logFC`
  is the per-gene mean over the 298 de_train train rows.
- **This is not a calibrated expression model.** The control is pseudobulk while
  the target comes from single-cell DE; `mean_logFC` (limma log2 scale) is added
  to a log1p-CPM vector; and the OpenProblems target is a **signed significance
  score**, not expression. The pilot tests this bridge, not an oracle bridge.
- Gene overlap: 4,995 / 5,317 target genes are in the CellGemma vocabulary; 322
  can never be emitted.
- Dose map was joined from pseudobulk. Belinostat maps to 0.1 µM, but Belinostat
  appears only in de_train's `control` split, so no perturbed pilot row used it;
  all pilot perturbations used 1.0 µM.

## 3. Generation measurements

| Metric | Value |
| --- | ---: |
| Rows generated | 30 |
| Mean prompt tokens | 4,144 |
| Mean completion tokens | 119.7 |
| Mean wall-clock latency | 11.31 s |
| Completion throughput | 10.58 tok/s |
| Total measured generation time | 339.4 s (5.7 min) |
| `finish_reason=length` | 25 / 30 |
| `finish_reason=stop` | 5 / 30 (17–113 tokens) |

Parsing/coverage:

| Metric | Value |
| --- | ---: |
| Parsed gene tokens that are in CellGemma vocabulary | 99.8% |
| Parsed known genes that are in the 5,317 target panel | 56.7% |
| Target genes emitted per row | mean 35.0, median 38.5, range 1–62 |
| Mean fraction of the 5,317 target genes covered per row | 0.66% |
| Mean target-panel up / down genes per row | 13.6 / 21.4 |

The 19,720-gene vocabulary is much larger than the target panel, so ~43% of
emitted genes are unusable for direct scoring. Even at 512 tokens the expected
coverage is only a few percent of the target panel; this is a structural
constraint for any decoder.

## 4. Stage-1 signal

Two views are reported:

- **raw**: predict the sign of `clipped_sign_log10_pval`;
- **residual**: predict the sign of `target - gene_prior`, where `gene_prior` is
  the per-gene mean target over the 298 train rows (leave-one-row-out for train
  rows). This is the closest target-space analogue of the residual Stage 1 is
  asked to predict.

Sign concordance is computed only for parsed genes that are in the 5,317-gene
target panel. The constant-up baseline predicts `+` for every emitted gene.

| Metric | Raw | Residual |
| --- | ---: | ---: |
| Weighted sign concordance (n=1,049 gene observations) | **0.408** | **0.535** |
| Mean row sign concordance ± SEM | 0.443 ± 0.037 | 0.540 ± 0.033 |
| Row-bootstrap 95% CI of row mean | [0.374, 0.521] | [0.480, 0.603] |
| Rows above chance (0.5) | 10 / 30 | 17 / 30 |
| Constant-up baseline | 0.509 | 0.516 |
| Wilcoxon p vs chance (row means) | 0.086 | 0.247 |
| Sign concordance, `|target| >= 1` | 0.475 (n=255) | 0.518 (n=249) |
| Sign concordance, `|target| >= 2` | 0.449 (n=107) | 0.500 (n=110) |
| Sign concordance, `is_de` genes | 0.469 (n=194) | 0.469 (n=194) |
| Mean absolute-target enrichment | 1.196 [1.03, 1.37] | 1.172 [1.03, 1.32] |
| Top-k enrichment | 1.189 [0.35, 2.22] | 1.379 [0.60, 2.28] |

By split (residual view): train weighted 0.547 (row mean 0.553 ± 0.042),
public_test weighted 0.514 (row mean 0.515 ± 0.050). Neither is significantly
above chance.

**Interpretation.** The residual view is above 0.5 overall (0.535), but the
effect is weak, not statistically stable at the row level (95% CI includes 0.5),
and disappears on the genes that matter: for `is_de` genes the residual sign
concordance is 0.469, and for `|target| >= 2` it is 0.500. The raw view is below
chance, which can happen because the gene-level training mean carries its own
direction; that is expected for a residual predictor, but it is not rescued by
the residual view. The model does emit genes with somewhat larger absolute
target values (enrichment 1.17–1.20), but it does not reliably get their
direction right. Top-k enrichment is too noisy to claim a real effect (95% CI
includes 1).

## 5. Tiny Stage-2 decoder sanity check

Features per (row, gene): `is_up`, `is_down`, `in_output`, up/down rank and
rank fraction, list lengths, control expression, control-positive indicator,
training gene mean-absolute target, training `is_de` frequency, and cell-type
one-hot. The ridge target is the **residual** `target - gene_prior`; the prior is
added back before evaluation. Gene priors use all 298 train rows (LOO for pilot
train rows). Ridge is fit only on the 20 pilot train rows; evaluation is on the
10 pilot public-test rows. `alpha=1`, no intercept.

| Model | MRRMSE | MAE | Pearson | Spearman |
| --- | ---: | ---: | ---: | ---: |
| Global mean (20 pilot train rows) | 1.0736 | 0.7689 | 0.2455 | 0.2214 |
| **Global mean (all 298 train rows)** | **1.0616** | **0.7374** | **0.2296** | **0.2143** |
| Scalar train mean | 1.0883 | 0.7458 | n/a | n/a |
| Zero | 1.0885 | 0.7426 | n/a | n/a |
| Ridge, prior only | 1.0615 | 0.7377 | 0.2301 | 0.2146 |
| Ridge, LLM output only | 1.0636 | 0.7404 | 0.2294 | 0.2146 |
| **Ridge, prior + LLM output** | **1.0636** | **0.7404** | **0.2292** | **0.2143** |

Paired row bootstrap (10 public rows):

- `ridge_full` minus `global_mean_full` MRRMSE: **+0.00205**
  [95% CI +0.00034, +0.00408] — the decoder is slightly **worse**.
- Pearson difference: −0.00041 [−0.00141, +0.00073] — no change.
- `ridge_full` vs `ridge_prior_only`: +0.00209 MRRMSE — LLM features add nothing.

The tiny decoder beats the 20-row pilot prior (1.064 vs 1.074), but that is just
because the 298-row gene prior is better. It does **not** beat the proper
global-mean baseline and does not benefit from Stage-1 output.

Sanity check of the metric implementation: the same global-mean baseline on all
96 public-test rows reproduces the supplied reference exactly:
MRRMSE 0.99897, MAE 0.70451, Pearson 0.18372, Spearman 0.17035.

## 6. Full-data cost projection

Measured 10.58 completion tok/s, linear token scaling, 545 rows
(298 train + 96 public_test + 151 private_test), sequential single slot:

| Max new tokens | Seconds / row | Hours for 545 rows |
| ---: | ---: | ---: |
| 128 | 12.10 | **1.83** |
| 256 | 24.20 | **3.66** |
| 512 | 48.40 | **7.33** |

The 256/512 estimates are conservative because prompt prefill is fixed and is
being scaled with generation. Cost is not the blocker; the signal is.

## 7. Decoder architecture needed for a real submission

The pilot suggests the decoder cannot be a thin calibration layer over a sparse
128-token list. A real decoder would need:

1. **Full 5,317-gene output.** Predict a score for every panel gene, not only
   emitted genes. Use a gene-level prior for all genes and let Stage 1 features
   modify only the ~35–150 genes it emits.
2. **Gene identity representation.** A learnable gene embedding, or external
   embeddings (ESM2 / Geneformer / chromatin accessibility / STRING), so the
   model can generalize to genes never emitted. A per-gene train mean alone is
   noisy with 298 rows but is the right fallback.
3. **Residual parameterization.** Train on `target - gene_prior`, as in this
   pilot. Stage 1 predicts a residual; interpreting `+GENE` as absolute
   up-regulation is wrong when the gene-level mean itself has a direction.
4. **Compound and cell-type context.** SMILES fingerprint / learned compound
   embedding and cell-type embedding, because Stage 1 is stochastic and the
   same compound appears across cell types.
5. **Sparse-list encoder.** Features such as is-up/is-down, reciprocal rank,
   rank fraction, list lengths, and interactions with gene prior magnitude.
   A set transformer over emitted genes is a reasonable next step.
6. **Two-part / calibrated head.** The target is clipped to [-4, 4] and is
   sign-dominated. A sign classifier plus magnitude regressor (or a
   hurdle/zero-inflated model) is likely better than plain MSE.
7. **Handling the 322 missing genes.** They cannot be emitted by CellGemma
   (not in its vocabulary). Predict them from the gene prior/embedding only,
   and never assign them a fake Stage-1 token. Report metrics separately for
   the 4,995 emittable and 322 non-emittable genes.
8. **Handling genes absent from the output.** Same fallback: prior + gene
   embedding + compound/cell-type effect, with an explicit `in_output=0`
   indicator. Do not treat absent as zero effect.
9. **Proper validation.** Compound-held-out and cell-type-held-out splits;
   public_test is only B/Myeloid, so NK/T transfer must be validated on train
   folds. Train on 298 rows only after the bridge shows signal.

## 8. Unknowns / what would change the verdict

Unknown or untested:

- Whether the weak signal is caused by the pseudobulk/log1p/log2 bridge, the
  PBMC cell types being out of CellGemma's Tahoe distribution, or the model
  genuinely lacking compound-specific direction.
- Stochastic noise: one sample per row at temperature 0.7; 5/30 rows stopped
  early. No replicate variance estimate.
- Only 30 rows (10 public), so confidence intervals are wide.
- No prompt engineering, no target-gene-constrained decoding, no drug
  mechanism features, no official CellGemma Stage-2 decoder evaluation.
- The target is signed significance; no calibration from expression residual to
  significance was learned or validated.
- Private-test labels were not loaded or used.

A **conditional go** would require a second small bridge pilot that fixes the
expression-space control/baseline (matched single-cell control, consistent
log scale, or official CellGemma control/decoder baseline), adds 2–3 stochastic
replicates on ~10 rows, and constrains output to the 5,317 target genes if the
serving stack supports logit bias/grammar. Pre-registered go criteria:

- residual sign concordance on `is_de` genes ≥ 0.55 with 95% CI lower bound > 0.50;
- top-k enrichment ≥ 1.5 with 95% CI excluding 1.0;
- decoder MRRMSE improvement ≥ 0.01 over the full-train global mean on held-out
  compounds.

If those pass, generate the 298 train rows (~1 h at 128 tokens), train the real
decoder, then generate public/private rows. If they do not pass, the
Stage-1-to-OpenProblems bridge is not worth the 545-row run.

## 9. Committed artifacts

- `pilot_rows.csv` — selected rows and doses.
- `stage1_responses.json` — 30 cached responses with token/latency metadata.
- `signal_metrics.json` — per-row and aggregate raw/residual signal metrics.
- `decoder_metrics.json` — tiny decoder and baseline metrics, per-row details.
- `bootstrap.json` — row-level 95% confidence intervals.
- `cost_estimate.json` — measured throughput and 128/256/512-token projections.

Large prepared arrays and full prompts stay in `artifacts/` (gitignored).
