"""Stage-1 signal checks against the OpenProblems signed-significance target.

Stage 1 is trained to predict a *residual* from a dataset-wide mean prediction.
We therefore report two views:

* ``raw``: sign agreement with ``clipped_sign_log10_pval`` itself, as requested;
* ``residual``: sign agreement with ``target - mean_target_train``, which is the
  quantity Stage 1 is actually asked to predict.

The raw view can look anti-correlated even for a useful residual predictor,
because the gene-level training mean carries its own direction.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

from cellgemma_openproblems import config
from cellgemma_openproblems.data import PreparedData
from cellgemma_openproblems.pilot import PilotRow
from cellgemma_openproblems.prompts import parse_output_sentence
from cellgemma_openproblems.stage1 import Stage1Result


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def target_metrics(
    full_target: np.ndarray,
    idx: list[int],
    pred_sign: np.ndarray,
    is_de: np.ndarray,
    auroc_threshold: float,
) -> dict[str, Any]:
    """Sign, magnitude-enrichment and AUROC metrics for a set of emitted genes."""
    t = full_target[idx].astype(np.float64)
    nz = t != 0
    t_nz = t[nz]
    pred_nz = pred_sign[nz]
    n_emitted = len(idx)
    abs_all = np.abs(full_target)
    metrics: dict[str, Any] = {
        "n_sign_observations": int(nz.sum()),
        "sign_concordance": None,
        "constant_up_concordance": None,
        "model_minus_constant_up": None,
        "shuffled_expected_concordance": None,
        "shuffled_p_value": None,
        "up_mean_target": None,
        "down_mean_target": None,
        "up_minus_down": None,
        "mean_abs_target_emitted": None,
        "mean_abs_target_all": float(abs_all.mean()),
        "abs_enrichment": None,
        "auroc_abs_threshold": None,
        "auroc_is_de": None,
        "topk_precision": None,
        "topk_random_precision": None,
        "topk_enrichment": None,
        "n_sign_abs_ge_1": 0,
        "sign_concordance_abs_ge_1": None,
        "n_sign_abs_ge_2": 0,
        "sign_concordance_abs_ge_2": None,
        "n_sign_is_de": 0,
        "sign_concordance_is_de": None,
    }
    if len(t_nz) == 0:
        return metrics

    concordance = float(np.mean(pred_nz == np.sign(t_nz)))
    constant_up = float(np.mean(t_nz > 0))
    n_pos = int((t_nz > 0).sum())
    n_up = int((pred_nz > 0).sum())
    n_obs = len(t_nz)
    expected = (n_up * n_pos + (n_obs - n_up) * (n_obs - n_pos)) / n_obs
    n_up_correct = int(((pred_nz > 0) & (t_nz > 0)).sum())
    p_value = float(stats.hypergeom.sf(n_up_correct - 1, n_obs, n_pos, n_up))

    up_values = t_nz[pred_nz > 0]
    down_values = t_nz[pred_nz < 0]
    up_mean = float(up_values.mean()) if len(up_values) else float("nan")
    down_mean = float(down_values.mean()) if len(down_values) else float("nan")

    mean_abs_emitted = float(np.abs(t).mean())
    mean_abs_all = float(abs_all.mean())
    abs_enrichment = mean_abs_emitted / mean_abs_all if mean_abs_all else float("nan")

    k = max(1, min(n_emitted, len(abs_all)))
    top_idx = np.argsort(abs_all)[::-1][:k]
    top_set = set(top_idx.tolist())
    topk_precision = sum(i in top_set for i in idx) / k
    topk_random = k / len(abs_all)

    labels = (abs_all > auroc_threshold).astype(int)
    membership = np.zeros(len(abs_all), dtype=float)
    membership[idx] = 1.0
    auroc_threshold_value = (
        float(roc_auc_score(labels, membership)) if 0 < labels.sum() < len(labels) else float("nan")
    )
    de_labels = is_de.astype(int)
    auroc_de = (
        float(roc_auc_score(de_labels, membership))
        if 0 < de_labels.sum() < len(de_labels)
        else float("nan")
    )

    metrics.update(
        {
            "sign_concordance": concordance,
            "constant_up_concordance": constant_up,
            "model_minus_constant_up": concordance - constant_up,
            "shuffled_expected_concordance": float(expected),
            "shuffled_p_value": p_value,
            "up_mean_target": up_mean,
            "down_mean_target": down_mean,
            "up_minus_down": up_mean - down_mean,
            "mean_abs_target_emitted": mean_abs_emitted,
            "mean_abs_target_all": mean_abs_all,
            "abs_enrichment": abs_enrichment,
            "auroc_abs_threshold": auroc_threshold_value,
            "auroc_is_de": auroc_de,
            "topk_precision": topk_precision,
            "topk_random_precision": topk_random,
            "topk_enrichment": topk_precision / topk_random if topk_random else float("nan"),
        }
    )

    def subset_concordance(mask: np.ndarray) -> tuple[int, float | None]:
        n = int(mask.sum())
        if n == 0:
            return 0, None
        return n, float(np.mean(pred_nz[mask] == np.sign(t_nz[mask])))

    for label, mask in (
        ("abs_ge_1", np.abs(t_nz) >= 1.0),
        ("abs_ge_2", np.abs(t_nz) >= 2.0),
    ):
        n, value = subset_concordance(mask)
        metrics[f"n_sign_{label}"] = n
        metrics[f"sign_concordance_{label}"] = value
    de_mask = is_de[idx][nz].astype(bool)
    n, value = subset_concordance(de_mask)
    metrics["n_sign_is_de"] = n
    metrics["sign_concordance_is_de"] = value
    return metrics


def train_gene_prior(prepared: PreparedData, row: PilotRow) -> np.ndarray:
    """Mean target per gene over the 298 train rows, leave-one-row-out for train rows."""
    obs = prepared.obs
    train_mask = (obs["split"] == "train").to_numpy() & ~obs["control"].astype(bool).to_numpy()
    train_target = prepared.target[train_mask].astype(np.float64)
    n_train = len(train_target)
    prior = train_target.sum(axis=0) / n_train
    if row.split == "train":
        prior = (prior * n_train - prepared.target[row.row_index]) / (n_train - 1)
    return prior


def score_row(
    row: PilotRow,
    result: Stage1Result,
    prepared: PreparedData,
    known_index: dict[str, int],
    target_index: dict[str, int],
    gene_prior: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute parse, raw-sign and residual-sign metrics for one generated row."""
    tokens = result.response_text.split()
    raw_gene_tokens = [t for t in tokens if len(t) >= 2 and t[0] in "+-"]
    up, down = parse_output_sentence(result.response_text, known_index)

    parsed = up + down
    up_target = [g for g in up if g in target_index]
    down_target = [g for g in down if g in target_index]
    idx = [target_index[g] for g in up_target + down_target]
    pred_sign = np.array([1.0] * len(up_target) + [-1.0] * len(down_target))

    target = prepared.target[row.row_index].astype(np.float64)
    prior = train_gene_prior(prepared, row) if gene_prior is None else gene_prior
    residual = target - prior

    raw = target_metrics(target, idx, pred_sign, prepared.is_de[row.row_index], auroc_threshold=2.0)
    residual_metrics = target_metrics(
        residual, idx, pred_sign, prepared.is_de[row.row_index], auroc_threshold=1.0
    )

    metrics: dict[str, Any] = {
        "row_id": row.row_id,
        "row_index": row.row_index,
        "split": row.split,
        "cell_type": row.cell_type,
        "sm_name": row.sm_name,
        "n_output_gene_tokens": len(raw_gene_tokens),
        "n_parsed_known": len(parsed),
        "n_parsed_target": len(idx),
        "n_up": len(up),
        "n_down": len(down),
        "frac_output_tokens_known": len(parsed) / max(len(raw_gene_tokens), 1),
        "frac_parsed_in_target": len(idx) / max(len(parsed), 1),
        "target_coverage": len(idx) / len(prepared.target_genes),
        "n_sign_observations": raw["n_sign_observations"],
        "prior_mean": float(prior.mean()),
        "prior_std": float(prior.std()),
        "raw": raw,
        "residual": residual_metrics,
    }
    return metrics


def _mean_sem(values: list[float]) -> tuple[float, float]:
    x = np.array([v for v in values if v is not None and math.isfinite(v)], dtype=np.float64)
    if len(x) == 0:
        return float("nan"), float("nan")
    sem = float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else float("nan")
    return float(x.mean()), sem


def _aggregate_block(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    valid = [r for r in rows if r["n_sign_observations"] > 0]
    n = len(valid)
    if n == 0:
        return {"n_rows": 0}
    block = [r[key] for r in valid]

    def values(name: str) -> list[float]:
        return [r[name] for r in block if r[name] is not None]

    weights = np.array([r["n_sign_observations"] for r in valid], dtype=np.float64)
    conc = np.array([r["sign_concordance"] for r in block], dtype=np.float64)
    const = np.array([r["constant_up_concordance"] for r in block], dtype=np.float64)
    weighted_conc = float(np.average(conc, weights=weights))
    weighted_const = float(np.average(const, weights=weights))
    diff = conc - const
    if np.any(diff != 0) and len(diff) >= 3:
        wilcoxon_p = float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
    else:
        wilcoxon_p = float("nan")
    chance_diff = conc - 0.5
    if np.any(chance_diff != 0) and len(chance_diff) >= 3:
        chance_p = float(stats.wilcoxon(chance_diff, alternative="two-sided").pvalue)
    else:
        chance_p = float("nan")
    up = np.array(values("up_mean_target"), dtype=np.float64)
    down = np.array(values("down_mean_target"), dtype=np.float64)
    updown = values("up_minus_down")
    updown_p = (
        float(stats.mannwhitneyu(up, down, alternative="two-sided").pvalue)
        if len(up) and len(down)
        else float("nan")
    )
    mean_row_conc, sem_row_conc = _mean_sem([float(x) for x in conc])

    def subset_summary(label: str) -> dict[str, Any]:
        pairs = [
            (r[f"n_sign_{label}"], r[f"sign_concordance_{label}"])
            for r in block
            if r[f"sign_concordance_{label}"] is not None and r[f"n_sign_{label}"] > 0
        ]
        if not pairs:
            return {
                f"n_sign_{label}": 0,
                f"weighted_sign_concordance_{label}": None,
                f"mean_row_sign_concordance_{label}": None,
            }
        weights_sub = np.array([p[0] for p in pairs], dtype=np.float64)
        values_sub = np.array([p[1] for p in pairs], dtype=np.float64)
        return {
            f"n_sign_{label}": int(weights_sub.sum()),
            f"weighted_sign_concordance_{label}": float(
                np.average(values_sub, weights=weights_sub)
            ),
            f"mean_row_sign_concordance_{label}": float(values_sub.mean()),
        }

    subset_fields: dict[str, Any] = {}
    for label in ("abs_ge_1", "abs_ge_2", "is_de"):
        subset_fields.update(subset_summary(label))
    return {
        "n_rows": n,
        "n_sign_observations": int(weights.sum()),
        "weighted_sign_concordance": weighted_conc,
        "weighted_constant_up_concordance": weighted_const,
        "weighted_model_minus_constant_up": weighted_conc - weighted_const,
        "mean_row_sign_concordance": mean_row_conc,
        "sem_row_sign_concordance": sem_row_conc,
        "mean_row_constant_up_concordance": float(const.mean()),
        "mean_shuffled_expected_concordance": float(
            np.mean(values("shuffled_expected_concordance"))
        ),
        "n_rows_model_above_constant_up": int((conc > const).sum()),
        "n_rows_model_above_chance": int((conc > 0.5).sum()),
        "wilcoxon_p_vs_constant_up": wilcoxon_p,
        "wilcoxon_p_vs_chance": chance_p,
        "mean_up_target": float(up.mean()) if len(up) else float("nan"),
        "mean_down_target": float(down.mean()) if len(down) else float("nan"),
        "mean_up_minus_down": float(np.mean(updown)) if updown else float("nan"),
        "mannwhitney_p_up_vs_down": updown_p,
        "mean_abs_target_emitted": float(np.mean(values("mean_abs_target_emitted"))),
        "mean_abs_target_all": float(np.mean(values("mean_abs_target_all"))),
        "mean_abs_enrichment": float(np.mean(values("abs_enrichment"))),
        "mean_auroc_abs_threshold": float(np.mean(values("auroc_abs_threshold"))),
        "mean_auroc_is_de": float(np.mean(values("auroc_is_de"))),
        "mean_topk_precision": float(np.mean(values("topk_precision"))),
        "mean_topk_random_precision": float(np.mean(values("topk_random_precision"))),
        "mean_topk_enrichment": float(np.mean(values("topk_enrichment"))),
        **subset_fields,
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [r for r in rows if r["n_sign_observations"] > 0]
    n = len(valid)
    if n == 0:
        return {"n_rows": 0}
    return {
        "n_rows": n,
        "n_sign_observations": int(sum(r["n_sign_observations"] for r in valid)),
        "mean_genes_emitted": float(np.mean([r["n_parsed_target"] for r in valid])),
        "mean_frac_output_tokens_known": float(
            np.mean([r["frac_output_tokens_known"] for r in valid])
        ),
        "mean_frac_parsed_in_target": float(np.mean([r["frac_parsed_in_target"] for r in valid])),
        "mean_target_coverage": float(np.mean([r["target_coverage"] for r in valid])),
        "mean_prompt_tokens": float(np.mean([r["prompt_tokens"] for r in rows])),
        "mean_completion_tokens": float(np.mean([r["completion_tokens"] for r in rows])),
        "mean_latency_s": float(np.mean([r["latency_s"] for r in rows])),
        "raw": _aggregate_block(rows, "raw"),
        "residual": _aggregate_block(rows, "residual"),
    }


def score_pilot(
    prepared: PreparedData,
    rows: list[PilotRow],
    results: list[Stage1Result],
    output_path: Path | None = None,
) -> dict[str, Any]:
    output_path = output_path or (config.PILOT_DIR / "signal_metrics.json")
    known_index = {g: i for i, g in enumerate([*prepared.vocab_genes, *prepared.target_genes])}
    target_index = {g: i for i, g in enumerate(prepared.target_genes)}
    by_id = {r.row_id: r for r in results}
    per_row: list[dict[str, Any]] = []
    for row in rows:
        result = by_id.get(row.row_id)
        if result is None:
            continue
        metrics = score_row(
            row,
            result,
            prepared,
            known_index,
            target_index,
            gene_prior=train_gene_prior(prepared, row),
        )
        metrics["prompt_tokens"] = result.prompt_tokens
        metrics["completion_tokens"] = result.completion_tokens
        metrics["latency_s"] = result.latency_s
        per_row.append(metrics)

    summary: dict[str, Any] = {
        "n_rows_expected": len(rows),
        "n_rows_scored": len(per_row),
        "overall": _aggregate(per_row),
        "by_split": {
            split: _aggregate([r for r in per_row if r["split"] == split])
            for split in ("train", "public_test")
        },
        "by_cell_type": {
            cell_type: _aggregate([r for r in per_row if r["cell_type"] == cell_type])
            for cell_type in config.CELL_TYPES
        },
        "per_row": per_row,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(_json_safe(summary), indent=2) + "\n", encoding="utf-8")
    return summary
