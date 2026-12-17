# OpenProblems PBMC Sparse Perturbation-Direction Benchmark

**Date:** 2026-12-17  
**Scope:** Derived benchmark on all 96 `public_test` rows of `de_train.h5ad`; not an official OpenProblems leaderboard submission. No private-test labels were used.

**Pre-registered spec:** [`sparse_benchmark_spec.md`](sparse_benchmark_spec.md)

## 1. Benchmark summary and caveats

- **Target:** `residual = clipped_sign_log10_pval - prior`, with `prior` fixed as the per-gene mean over the 298 train rows. Positives are `is_de`; primary direction is `sign(residual)`. Secondary raw direction is `sign(clipped_sign_log10_pval)`.
- **Prediction:** raw Stage-1 `+GENE` / `-GENE` tokens filtered to the 5,317 target-panel genes, first occurrence per gene, no decoder, no fill for unmentioned genes.
- **Budget:** fixed `k=32` calls per sign, 64 total. Primary metrics: precision@64, recall@64, F1@64, per-sign precision/recall/F1@32, enrichment@64, macro recall, and fixed-k=64 magnitude top-k enrichment. Variable-k metrics are secondary. Bootstrap CIs use 5,000 row resamples with seed `20261214`.
- **Methods:** variant C control; unconstrained Stage 1 vs `logit_bias` target-gene constrained Stage 1; 128 tokens, 3 replicates per row.
- **Baselines:** `global_gene_prior` (train mean target direction), `mean_across_compounds` (cell-type marginal residual mean), `mean_across_cell_types` (compound marginal residual mean), `combined_prior` (average of those two marginals), and `global_residual_abstain` (zero residual; no calls). All baselines are train-only and use the same 32/64 budget.
- **Caveats:** This is a derived benchmark. Residual direction is not identical to final DE direction; the target is a signed significance score; predictions are sparse and abstain on unmentioned genes; 322 target genes are outside CellGemma's vocabulary, and 320 multi-token target genes cannot be reached by the constrained single-token logit bias. Public test contains only B cells and Myeloid cells. Results are specific to the local Bifrost/llama.cpp serving configuration.

## 2. Phase 1 preliminary rescore (existing data)

Rescored with the new fixed-k=32/64 metrics before the full run. These are public-test rows only and are **not** the main result. Values are row means under the new spec; this explains small differences from earlier gene-weighted reports (per-row values match).

| Existing source | Public rows / responses | P@64 | R@64 | F1@64 | Enrich@64 | Mag-top64@64 | `is_de` residual sign |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First pilot (variant A, 1 rep) | 10 / 10 | 0.0672 | 0.00432 | 0.00794 | 0.718 | 0.909 | 0.443 |
| Bridge A (3 reps) | 6 / 18 | 0.0938 | 0.00510 | 0.00890 | 0.845 | 1.442 | 0.562 |
| Bridge B (3 reps) | 6 / 18 | 0.1042 | 0.00380 | 0.00680 | 0.623 | 2.740 | 0.341 |
| Bridge C (3 reps) | 6 / 18 | 0.1345 | 0.00590 | 0.01060 | 0.975 | 1.947 | 0.721 |
| Constrained C (3 reps) | 6 / 18 | 0.1866 | 0.00620 | 0.01160 | 1.036 | 2.524 | 0.546 |

The preliminary pattern matches the earlier pilots: constraint raises P@64 and fixed-k magnitude enrichment, while `is_de` sign remains noisy. The full 96-row run is required for stable estimates.

## 3. Core run (576 sequential requests)

- All 96 `public_test` rows, 2 methods, 3 replicates = **576 sequential requests** (288 per method), `max_new_tokens=128`.
- **Prompt verification:** all 96 rows have one prompt hash per method and the hash sets are identical between unconstrained and constrained; `sparse-score` verifies this before scoring.
- **Runtime:** summed request latency **1.46 h**; mean latency **9.13 s/request**; mean prompt 4,140 tokens; mean completion **125.7 tokens**; 556/576 responses reached the 128-token limit and 20 stopped early.
- **Resumability:** every response is checkpointed as a JSONL line keyed by method, row, and replicate; the full run resumed through the same cache and no concurrent requests were sent.
- **No private labels:** only `de_train` public_test labels were read for scoring.

Raw caches live in `artifacts/sparse_benchmark/` and are gitignored. Summary files are in `reports/sparse_benchmark_metrics.json`, `reports/sparse_benchmark_preliminary.json`, and `reports/sparse_benchmark_by_compound.csv`.

## 4. Full results (96 public rows)

Values are row means with 95% row-bootstrap CIs in brackets. Baselines are train-only. The primary comparison is directed `is_de` match at the fixed 32-up/32-down budget.

### 4.1 Primary directional metrics

| Method | P@64 | R@64 | F1@64 | Enrich@64 | `is_de` residual sign |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unconstrained C | 0.0680 [0.0520, 0.0853] | 0.0051 [0.0041, 0.0064] | 0.0092 [0.0073, 0.0114] | 0.849 [0.675, 1.068] | 0.5069 [0.4443, 0.5680] |
| Constrained C | 0.0929 [0.0719, 0.1155] | 0.0068 [0.0056, 0.0084] | 0.0123 [0.0100, 0.0150] | 1.137 [0.924, 1.395] | 0.4708 [0.4128, 0.5292] |
| Global gene prior | 0.2726 [0.2279, 0.3166] | 0.0239 [0.0202, 0.0276] | 0.0427 [0.0360, 0.0492] | 3.973 [3.350, 4.591] | 0.8024 [0.7495, 0.8521] |
| Mean across compounds | 0.3146 [0.2712, 0.3577] | 0.0304 [0.0264, 0.0345] | 0.0537 [0.0468, 0.0609] | 5.047 [4.392, 5.728] | 0.7943 [0.7432, 0.8409] |
| Mean across cell types | 0.3311 [0.2819, 0.3817] | 0.0273 [0.0240, 0.0307] | 0.0488 [0.0431, 0.0549] | 4.529 [3.994, 5.109] | 0.9070 [0.8765, 0.9337] |
| Combined prior | **0.4043 [0.3527, 0.4565]** | **0.0353 [0.0321, 0.0388]** | **0.0630 [0.0571, 0.0691]** | **5.873 [5.336, 6.445]** | **0.9442 [0.9230, 0.9623]** |
| Global residual abstain | 0.0000 | 0.0000 | 0.0000 | 0.000 | n/a |

### 4.2 Retrieval, ranking, and coverage

| Method | Mag-top64@64 | AUROC(`is_de`) | AUPRC(`is_de`) | Target calls/row | Target-panel precision | Variable P |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unconstrained C | 1.330 [0.987, 1.726] | 0.5011 [0.5005, 0.5018] | 0.1505 [0.1281, 0.1749] | 41.1 [39.1, 43.1] | 65.9% | 0.1017 [0.0790, 0.1263] |
| Constrained C | 1.884 [1.433, 2.393] | 0.5016 [0.5007, 0.5025] | 0.1513 [0.1288, 0.1756] | 63.9 [63.9, 64.0] | 100.0% | 0.0938 [0.0728, 0.1165] |
| Global gene prior | 2.880 [2.191, 3.624] | 0.5412 [0.5324, 0.5504] | 0.1927 [0.1660, 0.2197] | 64.0 | 100.0% | 0.2726 [0.2279, 0.3166] |
| Mean across compounds | 7.167 [5.855, 8.559] | 0.5702 [0.5618, 0.5791] | 0.2110 [0.1848, 0.2375] | 64.0 | 100.0% | 0.3146 [0.2712, 0.3577] |
| Mean across cell types | 6.315 [4.922, 7.951] | 0.5658 [0.5540, 0.5786] | 0.2136 [0.1814, 0.2478] | 64.0 | 100.0% | 0.3311 [0.2819, 0.3817] |
| Combined prior | **7.586 [6.518, 8.695]** | **0.5992 [0.5874, 0.6113]** | **0.2405 [0.2070, 0.2748]** | 64.0 | 100.0% | **0.4043 [0.3527, 0.4565]** |
| Global residual abstain | 0.000 | 0.5000 | 0.1490 | 0.0 | 0.0% | 0.0000 |

### 4.3 Per-sign and variable-budget metrics

| Method | P@32+ | P@32- | R@32+ | R@32- | F1@32+ | F1@32- | P_var | R_var | F1_var | Mag-topk var |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unconstrained C | 0.0486 | 0.0873 | 0.0034 | 0.0070 | 0.0061 | 0.0125 | 0.1017 | 0.0051 | 0.0095 | 2.657 |
| Constrained C | 0.0871 | 0.0986 | 0.0060 | 0.0076 | 0.0108 | 0.0136 | 0.0938 | 0.0069 | 0.0125 | 1.902 |
| Global gene prior | 0.2100 | 0.3353 | 0.0151 | 0.0354 | 0.0275 | 0.0616 | 0.2726 | 0.0239 | 0.0427 | 2.880 |
| Mean across compounds | 0.3096 | 0.3197 | 0.0259 | 0.0367 | 0.0466 | 0.0630 | 0.3146 | 0.0304 | 0.0537 | 7.167 |
| Mean across cell types | 0.3327 | 0.3294 | 0.0249 | 0.0294 | 0.0450 | 0.0521 | 0.3311 | 0.0273 | 0.0488 | 6.315 |
| Combined prior | **0.4056** | **0.4030** | **0.0313** | **0.0399** | **0.0567** | **0.0697** | **0.4043** | **0.0353** | **0.0630** | **7.586** |

### 4.4 Sign concordance

| Method | Residual all | Residual `is_de` | Residual `|target|>=2` | Residual `|residual|>=2` | Raw all | Raw `is_de` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unconstrained C | 0.5694 | 0.5069 | 0.5380 | 0.5960 | 0.4486 | 0.5069 |
| Constrained C | 0.5597 | 0.4708 | 0.4981 | 0.5679 | 0.4282 | 0.4699 |
| Global gene prior | 0.3579 | 0.8024 | 0.8430 | 0.5787 | 0.7103 | 0.8080 |
| Mean across compounds | 0.6838 | 0.7943 | 0.7976 | 0.7954 | 0.7127 | 0.7943 |
| Mean across cell types | 0.7370 | 0.9070 | 0.9179 | 0.9244 | 0.7508 | 0.9075 |
| Combined prior | **0.8223** | **0.9442** | **0.9711** | **0.9708** | **0.8164** | **0.9444** |

Run-to-run SD (across the 3 replicates, averaged over rows): unconstrained vs constrained is 8.37 vs 0.13 target calls, 0.0275 vs 0.0326 precision@64, and 0.1767 vs 0.1568 `is_de` residual sign. Constraint removes target-set variability but not stochastic direction noise.

### 4.5 Paired comparisons

Positive values mean the first method is higher.

| Comparison | ΔP@64 [CI] | ΔF1@64 [CI] | Δ`is_de` sign [CI] | ΔMag@64 [CI] |
| --- | ---: | ---: | ---: | ---: |
| Constrained C − Unconstrained C | +0.0249 [+0.0149, +0.0352] | +0.0032 [+0.0018, +0.0045] | −0.0390 [−0.0912, +0.0131] | +0.5544 [+0.2975, +0.8384] |
| Constrained C − Global gene prior | −0.1797 [−0.2269, −0.1356] | −0.0304 [−0.0382, −0.0227] | −0.3326 [−0.4229, −0.2365] | −0.9961 [−1.767, −0.234] |
| Constrained C − Mean across compounds | −0.2217 [−0.2676, −0.1776] | −0.0414 [−0.0501, −0.0332] | −0.3260 [−0.4161, −0.2342] | −5.2825 [−6.815, −3.863] |
| Constrained C − Mean across cell types | −0.2382 [−0.2801, −0.1981] | −0.0365 [−0.0424, −0.0308] | −0.4320 [−0.5017, −0.3624] | −4.4307 [−5.923, −3.070] |
| Combined prior − Constrained C | +0.3114 [+0.2665, +0.3578] | +0.0506 [+0.0445, +0.0570] | +0.4748 [+0.4104, +0.5384] | +5.7017 [+4.566, +6.865] |

## 5. Per-cell-type and per-compound breakdown

| Method | B cells P@64 | B cells `is_de` sign | Myeloid P@64 | Myeloid `is_de` sign |
| --- | ---: | ---: | ---: | ---: |
| Unconstrained C | 0.0419 | 0.3920 | 0.0952 | 0.6242 |
| Constrained C | 0.0645 | 0.4154 | 0.1225 | 0.5286 |
| Global gene prior | 0.3300 | 0.8389 | 0.2128 | 0.7626 |
| Mean across compounds | 0.3077 | 0.7970 | 0.3218 | 0.7914 |
| Mean across cell types | 0.3600 | 0.9082 | 0.3009 | 0.9058 |
| Combined prior | **0.4330** | **0.9522** | **0.3743** | **0.9357** |

Both cell types show the same ranking: CellGemma is far below every non-abstaining train-only baseline. The per-compound table (49 compounds, all with train rows) is in `reports/sparse_benchmark_by_compound.csv`; the best constrained compound by F1@64 is Methotrexate (0.071, `is_de` sign 0.964), and the worst include RG7090, Ricolinostat, PF-04691502, Oxybenzone, and Quizartinib (F1 ≤ 0.004). No compound-level reversal changes the overall verdict.

## 6. Optional 512-token ablation (constrained C, 1 rep)

Completed after the core run: 96 rows × 1 constrained replicate at 512 tokens
= **96 sequential requests**, **0.93 h** summed latency, mean 34.82 s/request,
all 512 tokens generated, identical prompt hashes. Full summary:
`reports/sparse_benchmark_512_metrics.json`.

| Metric | Constrained 128 (3 reps) | Constrained 512 (1 rep) |
| --- | ---: | ---: |
| Target calls / row | 63.9 | 253.6 |
| Target-panel coverage | 1.20% | 4.77% |
| Target-panel precision | 100.0% | 100.0% |
| P@64 | 0.0929 [0.0719, 0.1155] | 0.0999 [0.0765, 0.1258] |
| R@64 | 0.0068 [0.0056, 0.0084] | 0.0074 [0.0059, 0.0091] |
| F1@64 | 0.0123 [0.0100, 0.0150] | 0.0134 [0.0107, 0.0163] |
| Enrichment@64 | 1.137 [0.924, 1.395] | 1.235 [0.984, 1.510] |
| Mag-top64@64 | 1.884 [1.433, 2.393] | 1.704 [1.190, 2.272] |
| `is_de` residual sign | 0.4708 [0.4128, 0.5292] | 0.5022 [0.4444, 0.5587] |
| AUROC(`is_de`) | 0.5016 | 0.5061 |
| AUPRC(`is_de`) | 0.1513 | 0.1543 |
| Variable P / R / F1 | 0.0938 / 0.0069 / 0.0125 | 0.0995 / 0.0289 / 0.0413 |
| Variable magnitude top-k | 1.902 | 1.467 |

A 4× token budget increases target coverage 4× and variable recall, raises
P@64 by only +0.007 and F1@64 by +0.001, and moves `is_de` residual sign to
0.502. It remains far below the combined-prior baseline (P@64 0.404, `is_de`
sign 0.944; baseline minus 512 P@64 +0.304 [0.259, 0.352], sign +0.448
[0.383, 0.511]). Longer generation does not rescue the sparse-direction result.

## 7. Verdict

**NO-GO for the CellGemma sparse-direction bridge on this derived benchmark.** CellGemma does **not** beat the simple baselines; every non-abstaining train-only baseline beats both CellGemma variants by large, statistically clear margins on precision@64, recall@64, F1@64, enrichment@64, fixed-k magnitude enrichment, `is_de` sign concordance, AUROC, and AUPRC. The strongest baseline, `combined_prior`, reaches P@64 0.404 and `is_de` residual sign 0.944, versus 0.093 and 0.471 for constrained CellGemma.

The logit-bias constraint clearly helps **gene selection**: constrained P@64 is +0.025 over unconstrained (CI +0.015 to +0.035), F1@64 is +0.0032, target-panel precision goes from 65.9% to 100%, and fixed-k magnitude enrichment rises from 1.33 to 1.88. But it does not improve sign direction on `is_de` genes (−0.039, CI includes 0); the constrained model is below 0.5 on `is_de` residual sign (0.471, CI 0.413–0.529), and its AUROC is essentially 0.50. The derived benchmark is useful as a reproducible **negative diagnostic** and stress test, but it is not worth continuing as a CellGemma benchmark in this form without a much stronger target-direction mechanism.

Leaderboard dense predictions were not available locally; a future comparison could binarize public dense method predictions to the same 32/64 budget, but the present result already loses to trivial train-only marginals.

## 8. Reproduction

```bash
uv sync
uv run cellgemma-pilot sparse-prepare
uv run cellgemma-pilot sparse-generate                 # 576 requests, resumable
uv run cellgemma-pilot sparse-preliminary               # Phase 1 rescore
uv run cellgemma-pilot sparse-score                     # core scoring
uv run cellgemma-pilot sparse-generate --methods constrained_C --reps 1 --max-tokens 512
uv run cellgemma-pilot sparse-score-512                 # optional ablation
uv run ruff check
uv run ty check
uv run pytest
```

Pre-registered protocol: `reports/sparse_benchmark_spec.md`.
