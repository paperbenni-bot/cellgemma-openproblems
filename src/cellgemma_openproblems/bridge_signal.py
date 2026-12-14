"""Signal scoring for the bridge-fix pilot (control variants + replicates)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from cellgemma_openproblems import config
from cellgemma_openproblems.bridge import BridgeResult
from cellgemma_openproblems.data import PreparedData
from cellgemma_openproblems.pilot import PilotRow
from cellgemma_openproblems.prompts import parse_output_sentence
from cellgemma_openproblems.signal import target_metrics, train_gene_prior

BOOTSTRAP_DRAWS = 5000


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


def _bootstrap(values: np.ndarray, weights: np.ndarray | None = None) -> list[float]:
    rng = np.random.default_rng(config.BRIDGE_SEED)
    if len(values) == 0:
        return [float("nan")] * 3
    if weights is None:
        weights = np.ones(len(values), dtype=np.float64)
    draws = np.empty(BOOTSTRAP_DRAWS, dtype=np.float64)
    for i in range(BOOTSTRAP_DRAWS):
        idx = rng.integers(0, len(values), len(values))
        draws[i] = np.average(values[idx], weights=weights[idx])
    low, mid, high = np.percentile(draws, [2.5, 50.0, 97.5])
    return [float(low), float(mid), float(high)]


def _topk_enrichment_at_k(full_target: np.ndarray, idx: list[int], k: int) -> float | None:
    if not idx:
        return None
    k = min(k, len(full_target))
    top = set(np.argsort(np.abs(full_target))[::-1][:k].tolist())
    precision = sum(i in top for i in idx) / k
    return precision / (k / len(full_target))


def score_response(
    row: PilotRow,
    result: BridgeResult,
    prepared: PreparedData,
    known_index: dict[str, int],
    target_index: dict[str, int],
    gene_prior: np.ndarray,
) -> dict[str, Any]:
    tokens = result.response_text.split()
    raw_gene_tokens = [t for t in tokens if len(t) >= 2 and t[0] in "+-"]
    up, down = parse_output_sentence(result.response_text, known_index)
    parsed = up + down
    up_target = [g for g in up if g in target_index]
    down_target = [g for g in down if g in target_index]
    idx = [target_index[g] for g in up_target + down_target]
    pred_sign = np.array([1.0] * len(up_target) + [-1.0] * len(down_target))
    target = prepared.target[row.row_index].astype(np.float64)
    residual = target - gene_prior
    raw = target_metrics(target, idx, pred_sign, prepared.is_de[row.row_index], auroc_threshold=2.0)
    res = target_metrics(
        residual, idx, pred_sign, prepared.is_de[row.row_index], auroc_threshold=1.0
    )
    raw["topk_enrichment_100"] = _topk_enrichment_at_k(target, idx, 100)
    res["topk_enrichment_100"] = _topk_enrichment_at_k(residual, idx, 100)
    return {
        "row_id": row.row_id,
        "row_index": row.row_index,
        "split": row.split,
        "cell_type": row.cell_type,
        "sm_name": row.sm_name,
        "variant": result.variant,
        "replicate": result.replicate,
        "prompt_sha256": result.prompt_sha256,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "latency_s": result.latency_s,
        "finish_reason": result.finish_reason,
        "n_output_gene_tokens": len(raw_gene_tokens),
        "n_parsed_known": len(parsed),
        "n_parsed_target": len(idx),
        "frac_output_tokens_known": len(parsed) / max(len(raw_gene_tokens), 1),
        "frac_parsed_in_target": len(idx) / max(len(parsed), 1),
        "target_coverage": len(idx) / len(prepared.target_genes),
        "raw": raw,
        "residual": res,
    }


def _group_by_row(responses: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for response in responses:
        groups.setdefault(str(response["row_id"]), []).append(response)
    return groups


def _row_value(
    responses: list[dict[str, Any]], view: str, metric: str, count_key: str | None = None
) -> float:
    values = []
    weights = []
    for response in responses:
        value = response[view][metric]
        if value is None:
            continue
        values.append(float(value))
        weights.append(float(response[view][count_key]) if count_key else 1.0)
    if not values:
        return float("nan")
    return float(np.average(values, weights=weights))


def _metric_summary(
    responses: list[dict[str, Any]],
    view: str,
    metric: str,
    count_key: str | None = None,
) -> dict[str, Any]:
    groups = _group_by_row(responses)
    row_values: dict[str, float] = {}
    row_weights: dict[str, float] = {}
    row_sds: list[float] = []
    for row_id, reps in groups.items():
        value = _row_value(reps, view, metric, count_key)
        if math.isfinite(value):
            row_values[row_id] = value
            row_weights[row_id] = (
                sum(float(r[view][count_key]) for r in reps if r[view][count_key])
                if count_key
                else 1.0
            )
        if len(reps) >= 2:
            rep_values = [float(r[view][metric]) for r in reps if r[view][metric] is not None]
            if len(rep_values) >= 2:
                row_sds.append(float(np.std(rep_values, ddof=1)))
    if not row_values:
        return {"estimate": None, "ci95": [None, None, None], "n_rows": 0, "run_sd": None}
    ids = list(row_values)
    values = np.array([row_values[i] for i in ids], dtype=np.float64)
    weights = np.array([row_weights[i] for i in ids], dtype=np.float64)
    return {
        "estimate": float(np.average(values, weights=weights)),
        "row_mean": float(values.mean()),
        "ci95": _bootstrap(values, weights),
        "row_mean_ci95": _bootstrap(values),
        "n_rows": len(ids),
        "run_sd": float(np.mean(row_sds)) if row_sds else None,
    }


def _view_summary(responses: list[dict[str, Any]], view: str) -> dict[str, Any]:
    return {
        "sign_concordance": _metric_summary(
            responses, view, "sign_concordance", "n_sign_observations"
        ),
        "sign_concordance_abs_ge_2": _metric_summary(
            responses, view, "sign_concordance_abs_ge_2", "n_sign_abs_ge_2"
        ),
        "sign_concordance_is_de": _metric_summary(
            responses, view, "sign_concordance_is_de", "n_sign_is_de"
        ),
        "topk_enrichment": _metric_summary(responses, view, "topk_enrichment"),
        "topk_enrichment_100": _metric_summary(responses, view, "topk_enrichment_100"),
        "abs_enrichment": _metric_summary(responses, view, "abs_enrichment"),
    }


def _coverage_summary(responses: list[dict[str, Any]]) -> dict[str, Any]:
    groups = _group_by_row(responses)
    if not groups:
        return {
            "mean_target_genes": None,
            "mean_target_genes_ci95": [None, None, None],
            "mean_frac_parsed_in_target": None,
            "mean_target_coverage": None,
            "run_sd_target_genes": None,
        }
    row_n = np.array([np.mean([r["n_parsed_target"] for r in reps]) for reps in groups.values()])
    row_frac = np.array(
        [np.mean([r["frac_parsed_in_target"] for r in reps]) for reps in groups.values()]
    )
    row_cov = np.array([np.mean([r["target_coverage"] for r in reps]) for reps in groups.values()])
    row_sd = np.array(
        [
            np.std([r["n_parsed_target"] for r in reps], ddof=1)
            for reps in groups.values()
            if len(reps) >= 2
        ]
    )
    return {
        "mean_target_genes": float(row_n.mean()),
        "mean_target_genes_ci95": _bootstrap(row_n),
        "mean_frac_parsed_in_target": float(row_frac.mean()),
        "mean_target_coverage": float(row_cov.mean()),
        "run_sd_target_genes": float(row_sd.mean()) if len(row_sd) else None,
    }


def _variant_summary(responses: list[dict[str, Any]]) -> dict[str, Any]:
    groups = _group_by_row(responses)
    prompt_sets = {row_id: {r["prompt_sha256"] for r in reps} for row_id, reps in groups.items()}
    return {
        "n_rows": len(groups),
        "n_responses": len(responses),
        "reps_per_row": sorted({len(reps) for reps in groups.values()}),
        "prompt_stable_across_reps": all(len(s) == 1 for s in prompt_sets.values()),
        "mean_prompt_tokens": float(np.mean([r["prompt_tokens"] for r in responses])),
        "mean_completion_tokens": float(np.mean([r["completion_tokens"] for r in responses])),
        "mean_latency_s": float(np.mean([r["latency_s"] for r in responses])),
        "coverage": _coverage_summary(responses),
        "raw": _view_summary(responses, "raw"),
        "residual": _view_summary(responses, "residual"),
    }


def _row_level_metric(
    responses: list[dict[str, Any]], view: str, metric: str, count_key: str | None = None
) -> dict[str, float]:
    return {
        row_id: _row_value(reps, view, metric, count_key)
        for row_id, reps in _group_by_row(responses).items()
    }


def _paired_difference(
    a: list[dict[str, Any]],
    b: list[dict[str, Any]],
    view: str,
    metric: str,
    count_key: str | None = None,
) -> dict[str, Any]:
    """b - a, paired by row."""
    va = _row_level_metric(a, view, metric, count_key)
    vb = _row_level_metric(b, view, metric, count_key)
    common = sorted(set(va) & set(vb))
    diffs = np.array(
        [vb[r] - va[r] for r in common if math.isfinite(vb[r]) and math.isfinite(va[r])]
    )
    return {
        "estimate": float(diffs.mean()) if len(diffs) else None,
        "ci95": _bootstrap(diffs) if len(diffs) else [None, None, None],
        "n_rows": len(diffs),
    }


def score_bridge(
    prepared: PreparedData,
    rows: list[PilotRow],
    results: list[BridgeResult],
    output_path: Path | None = None,
    compact_path: Path | None = None,
) -> dict[str, Any]:
    output_path = output_path or (config.BRIDGE_DIR / "signal_metrics.json")
    compact_path = compact_path or (output_path.parent / "signal_metrics_compact.json")
    known_index = {g: i for i, g in enumerate([*prepared.vocab_genes, *prepared.target_genes])}
    target_index = {g: i for i, g in enumerate(prepared.target_genes)}
    by_row = {r.row_id: r for r in rows}
    prior_cache = {row.row_id: train_gene_prior(prepared, row) for row in rows}
    scored: list[dict[str, Any]] = []
    for result in results:
        row = by_row.get(result.row_id)
        if row is None:
            continue
        scored.append(
            score_response(
                row,
                result,
                prepared,
                known_index,
                target_index,
                prior_cache[row.row_id],
            )
        )
    variants = sorted({r["variant"] for r in scored})
    summary: dict[str, Any] = {
        "n_rows": len({r["row_id"] for r in scored}),
        "n_responses": len(scored),
        "variants": {
            variant: _variant_summary([r for r in scored if r["variant"] == variant])
            for variant in variants
        },
        "by_split": {
            variant: {
                split: _variant_summary(
                    [r for r in scored if r["variant"] == variant and r["split"] == split]
                )
                for split in ("train", "public_test")
            }
            for variant in variants
        },
        "by_cell_type": {
            variant: {
                cell_type: _variant_summary(
                    [r for r in scored if r["variant"] == variant and r["cell_type"] == cell_type]
                )
                for cell_type in config.CELL_TYPES
            }
            for variant in variants
        },
        "comparisons": {},
        "per_response": scored,
    }
    for variant in variants:
        if variant == "A":
            continue
        a = [r for r in scored if r["variant"] == "A"]
        b = [r for r in scored if r["variant"] == variant]
        summary["comparisons"][f"{variant}_minus_A"] = {
            "residual_is_de_sign": _paired_difference(
                a, b, "residual", "sign_concordance_is_de", "n_sign_is_de"
            ),
            "residual_topk": _paired_difference(a, b, "residual", "topk_enrichment"),
            "raw_is_de_sign": _paired_difference(
                a, b, "raw", "sign_concordance_is_de", "n_sign_is_de"
            ),
        }
    if "B" in variants and "C" in variants:
        b = [r for r in scored if r["variant"] == "B"]
        c = [r for r in scored if r["variant"] == "C"]
        summary["comparisons"]["C_minus_B"] = {
            "residual_is_de_sign": _paired_difference(
                b, c, "residual", "sign_concordance_is_de", "n_sign_is_de"
            ),
            "residual_topk": _paired_difference(b, c, "residual", "topk_enrichment"),
        }
    best = max(
        variants,
        key=lambda v: (
            summary["variants"][v]["residual"]["sign_concordance_is_de"]["estimate"] or -1.0,
            summary["variants"][v]["residual"]["topk_enrichment"]["estimate"] or -1.0,
        ),
    )
    summary["best_variant"] = best
    summary["criteria_signal"] = {
        variant: _signal_criteria(summary["variants"][variant]) for variant in variants
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(_json_safe(summary), indent=2) + "\n", encoding="utf-8")
    compact = dict(summary)
    compact.pop("per_response", None)
    compact_path.parent.mkdir(parents=True, exist_ok=True)
    compact_path.write_text(json.dumps(_json_safe(compact), indent=2) + "\n", encoding="utf-8")
    return summary


def _signal_criteria(variant: dict[str, Any]) -> dict[str, Any]:
    is_de = variant["residual"]["sign_concordance_is_de"]
    topk = variant["residual"]["topk_enrichment"]
    return {
        "is_de_residual_sign": {
            "estimate": is_de["estimate"],
            "ci95": is_de["ci95"],
            "threshold": 0.55,
            "ci_lower_gt": 0.50,
            "pass": bool(
                is_de["estimate"] is not None
                and is_de["estimate"] >= 0.55
                and is_de["ci95"][0] is not None
                and is_de["ci95"][0] > 0.50
            ),
        },
        "topk_enrichment": {
            "estimate": topk["estimate"],
            "ci95": topk["ci95"],
            "threshold": 1.5,
            "ci_lower_gt": 1.0,
            "pass": bool(
                topk["estimate"] is not None
                and topk["estimate"] >= 1.5
                and topk["ci95"][0] is not None
                and topk["ci95"][0] > 1.0
            ),
        },
    }
