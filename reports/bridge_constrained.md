# Target-gene-constrained bridge pilot report

**Date:** 2026-12-14  
**Scope:** Variant C, 14 rows, 3 constrained replicates, 128 tokens  
**Verdict:** **NO-GO.** Constrained decoding increased target-panel precision
to 100% and roughly doubled target-gene coverage, but the `is_de` sign and
decoder criteria still fail. Fixed-k=100 top-k enrichment improved but its
bootstrap CI still includes 1.0.

No private-test labels were loaded. No full 545-row generation was run.

## 1. Bifrost passthrough fix

Bifrost forwards llama.cpp-native fields only when the request contains:

```http
x-bf-passthrough-extra-params: true
```

The header is now sent by default in both Bifrost clients
(`stage1.py` and `bridge.py`), and a mock-transport test verifies it. It is
harmless for ordinary requests.

## 2. Tokenization and constraint construction

Target genes: 5,317 symbols from `de_train.var_names`.

Tokenizer probe (`tokenizers.Tokenizer.from_file`):

| Text | Tokens | IDs |
| --- | --- | --- |
| `+HSP90AA1` | `['+', 'HSP90AA1']` | `[236862, 277136]` |
| `-MDM2` | `['-', 'MDM2']` | `[236772, 263701]` |
| `HSP90AA1` | `['HSP90AA1']` | `[277136]` |
| `MDM2` | `['MDM2']` | `[263701]` |
| space | `['▁']` | `[236743]` |
| space + sign | `['▁-']` | `[753]` |

- 4,997 / 5,317 target genes are a single token.
- 320 target genes are multi-token, mostly clone-style names such as
  `AC004687.1`, `AC004865.2`, etc. They cannot be targeted by a single-token
  bias and are not emitted under the chosen constraint.

### GBNF grammar attempt

Built the full grammar:

```text
root ::= genetoken (" " genetoken)*
genetoken ::= ("+" | "-") gene
gene ::= "AAK1" | "AAMP" | ... | "ZZZ3"
```

Size: **55,351 characters** for 5,317 alternatives. Note that GBNF rule names
with an underscore (`gene_token`) are rejected by this llama.cpp build; using
`genetoken` parses.

With the passthrough header, the grammar works (example output:
`+BHLHE40 -NAA38 +EEF1A1 -PRDX5 +PRKD3 -SRSF11 +CAPZB -DDX3Y`), but it is far
too slow:

| Max tokens | Latency |
| ---: | ---: |
| 16 | 47.1 s |
| 128 | **576.9 s** |

A 42-request constrained pilot would take many hours, so the full grammar was
not used for generation.

### logit_bias constraint used for the pilot

Because the grammar is too slow, the pilot uses `logit_bias`:

- **+50** for 4,997 single-token target genes.
- **−50** for 14,725 single-token non-target CellGemma genes.
- **+50** for format tokens: `+`, `-`, `▁+`, `▁-`, and space. Both sign forms
  get the same bias, so up/down direction is not favored; this only preserves
  the `+GENE` / `-GENE` format.
- 19,727 bias entries, ~330 KB JSON.

Gene-only bias without format bias produced concatenated gene symbols with no
signs or spaces, so the format tokens are required for a usable parser. Probe
with 64 tokens: all four tested scales (+10, +20, +50, +100 with matching
negative/format biases) produced **64/64 target-panel genes**, so the +50
setting was used. Both sign tokens receive the same bias; direction is not
favored.

Full bias metadata: `reports/constrained_tokenization.json`.

## 3. Constrained pilot

Variant C control, same 14 rows as the bridge pilot (8 train, 6 public test),
3 replicates each, 128 tokens:

- **42 constrained requests**
- All 42 returned 128 tokens
- Mean latency **10.2 s**
- Total constrained generation **7.1 min**
- Unconstrained comparison: the 3 existing variant-C replicates per row from
  `artifacts/bridge/stage1_responses.jsonl`; no new unconstrained requests.

Commands:

```bash
uv run cellgemma-pilot constrained-prepare
uv run cellgemma-pilot constrained-generate --method logit_bias
uv run cellgemma-pilot constrained-score
uv run cellgemma-pilot constrained-decoder
uv run cellgemma-pilot constrained-finalize
uv run ruff check
uv run ty check
uv run pytest
```

## 4. Coverage and precision

| Metric | Constrained C | Unconstrained C |
| --- | ---: | ---: |
| Parsed genes in target panel | **100.0%** | 59.7% |
| Target genes per response | **63.8** | 37.5 |
| Target-panel coverage | **1.20%** | 0.70% |
| Run-to-run SD of target genes | 0.29 | 9.23 |

All 42 constrained responses parsed entirely into target-panel genes. The
constraint nearly doubled the number of usable target genes per response and
removed the run-to-run variation in panel membership. Coverage is still only
1.2% of 5,317 genes, and 320 multi-token target genes remain unreachable.

## 5. Signal against the fixed-k criteria

Metrics are computed only on parsed target-panel genes. Residual sign compares
to `target - gene_prior` (298-row train prior, LOO for train rows). The
pre-registered top-k metric is **fixed k=100**.

| Criterion | Constrained C | Pass |
| --- | ---: | :---: |
| `is_de` residual sign, estimate [95% CI] | **0.567** [0.322, 0.756] | **FAIL** |
| Fixed-k=100 top-k enrichment [95% CI] | **1.620** [0.772, 2.671] | **FAIL** |
| Decoder MRRMSE improvement over global mean | **−0.00071** | **FAIL** |

Signal details:

| Metric | Constrained C | Unconstrained C |
| --- | ---: | ---: |
| Residual sign, all genes | 0.546 | 0.537 |
| Residual sign, `is_de` | 0.567 | 0.582 |
| Residual sign, `|target| >= 2` | 0.706 | 0.715 |
| Fixed-k=100 top-k | 1.620 | 1.291 |
| Variable-k top-k | 2.946 | 3.501 |
| Mean absolute-target enrichment | 1.163 | 1.241 |
| Run-to-run SD, `is_de` sign | 0.176 | 0.168 |
| Run-to-run SD, fixed-k=100 top-k | 0.762 | 0.704 |

Constrained minus unconstrained, paired by row:

- `is_de` residual sign: **−0.063** [−0.156, +0.033] — no improvement.
- Fixed-k=100 top-k: **+0.329** [+0.076, +0.620] — consistent with a modest
  ranking improvement.
- Target genes per response: **+26.3**.

By split, constrained C is still unstable: train `is_de` **0.416**
[0.194, 0.679], public test **0.727** [0.225, 0.878]. Public top-k is 1.566,
train 1.662.

The constraint clearly fixes **which genes** can be emitted, and it improves
target coverage and top-of-list enrichment. It does **not** fix the sign
direction on `is_de` genes, which remains the central failure.

## 6. Tiny decoder

Same ridge decoder, variant C control, 24 train replicate rows, 18 public-test
replicate rows, predictions averaged across replicates.

| Model | MRRMSE | MAE | Pearson | Spearman |
| --- | ---: | ---: | ---: | ---: |
| Global mean, 298 train rows | **1.2342** | 0.9224 | 0.2020 | 0.2012 |
| Global mean, bridge train rows | 1.2918 | 0.9887 | 0.1564 | 0.1607 |
| Ridge, prior only | 1.2348 | 0.9225 | 0.2014 | 0.2005 |
| Ridge, LLM only | 1.2342 | 0.9222 | 0.2042 | 0.2022 |
| **Ridge, prior + LLM** | **1.2349** | 0.9225 | 0.2016 | 0.2003 |
| Ridge, replicate 0 only | 1.2356 | 0.9220 | 0.2015 | 0.2001 |

Full decoder improvement over global mean: **−0.00071**
[95% CI −0.00257, +0.00116]. The LLM-only model is essentially identical to
global mean. Constrained features still do not produce the ≥0.01 gain needed
for a real decoder.

## 7. Verdict

**NO-GO.** The constrained decoder solves a real engineering problem — target
panel precision goes to 100%, target genes per response go from 37.5 to 63.8,
and fixed-k=100 enrichment improves by +0.33. But the pre-registered GO
condition requires all three criteria, and all three still fail:

1. `is_de` residual sign is 0.567, but the CI lower bound is 0.322.
2. Fixed-k=100 top-k is 1.620, but the CI lower bound is 0.772.
3. Decoder MRRMSE improvement is −0.00071, not +0.01.

Constrained decoding **helped coverage and ranking**, but not sign accuracy or
decoder performance. The 320 multi-token target genes are also still
unreachable, so even a perfect single-token constraint cannot cover the full
panel.

## 8. Next cheapest experiment

If the question is pursued, the next experiment should target sign accuracy,
not gene selection:

- Add **GBNF grammar over a reduced gene set** (e.g., top 500–1,000 target genes
  by training |target| frequency) and measure latency; this may be fast enough
  to hard-constrain without logit bias.
- Or generate multiple shorter constrained chunks per row (e.g., 5 × 256
  tokens with disjoint gene subsets) and merge, but this multiplies cost.
- Add **replicate-level sign aggregation** (e.g., majority sign per gene across
  replicates) and retest `is_de` concordance and decoder improvement.
- Increase the constrained pilot to 30–40 public rows to narrow the CI; the
  point estimate 0.567 is above 0.55 but not stable.

Do not run the 545-row generation: the constrained pilot still does not meet
the sign or decoder criteria.
