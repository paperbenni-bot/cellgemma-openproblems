"""Scoring for the pre-registered sparse perturbation-direction benchmark."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from cellgemma_openproblems import config
from cellgemma_openproblems.bridge import BridgeResult
from cellgemma_openproblems.data import PreparedData
from cellgemma_openproblems.pilot import PilotRow, read_pilot_rows
from cellgemma_openproblems.sparse_benchmark import load_method_results, read_rows
from cellgemma_openproblems.stage1 import load_cache

K_PER_SIGN = config.SPARSE_K_PER_SIGN
K_TOTAL = config.SPARSE_K_TOTAL
BOOTSTRAP_DRAWS = config.SPARSE_BOOTSTRAP_DRAWS
WEIGHTED_METRICS = {
    "sign_concordance_residual": "n_sign_residual",
    "sign_concordance_is_de_residual": "n_sign_is_de",
    "sign_concordance_abs_ge_2_residual": "n_sign_abs_ge_2",
    "sign_concordance_raw": "n_sign_residual",
    "sign_concordance_is_de_raw": "n_sign_is_de",
    "sign_concordance_abs_ge_2_raw": "n_sign_abs_ge_2",
    "sign_concordance_residual_abs_ge_2": "n_sign_residual_abs_ge_2",
}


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


def _bootstrap(values: np.ndarray) -> list[float]:
    if len(values) == 0:
        return [float("nan"), float("nan"), float("nan")]
    rng = np.random.default_rng(config.SEED)
    idx = rng.integers(0, len(values), size=(BOOTSTRAP_DRAWS, len(values)))
    draws = values[idx].mean(axis=1)
    low, mid, high = np.percentile(draws, [2.5, 50.0, 97.5])
    return [float(low), float(mid), float(high)]


def parse_ordered_calls(text: str, gene_index: dict[str, int]) -> tuple[list[tuple[str, int]], int]:
    """Parse signed gene calls in emission order; first occurrence wins.

    Returns ([(gene, +1/-1), ...], number of all +/- tokens in text).
    """
    seen: set[str] = set()
    calls: list[tuple[str, int]] = []
    raw_tokens = 0
    for token in text.split():
        if len(token) < 2 or token[0] not in "+-":
            continue
        raw_tokens += 1
        gene = token[1:].upper()
        if gene not in gene_index or gene in seen:
            continue
        seen.add(gene)
        calls.append((gene, 1 if token[0] == "+" else -1))
    return calls, raw_tokens


def _split_calls(calls: list[tuple[str, int]]) -> tuple[list[str], list[str]]:
    up = [g for g, sign in calls if sign > 0]
    down = [g for g, sign in calls if sign < 0]
    return up, down


def _f1(precision: float | None, recall: float | None) -> float | None:
    if (
        precision is None
        or recall is None
        or not (math.isfinite(precision) and math.isfinite(recall))
    ):
        return None
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def _sign_concordance(
    target_index: dict[str, int],
    calls: list[tuple[str, int]],
    truth: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[int, float | None]:
    if not calls:
        return 0, None
    idx = np.array([target_index[g] for g, _ in calls], dtype=int)
    pred = np.array([sign for _, sign in calls], dtype=float)
    if mask is None:
        keep = truth[idx] != 0
    else:
        keep = truth[idx] != 0
        keep &= mask[idx]
    if not keep.any():
        return 0, None
    t = truth[idx[keep]]
    p = pred[keep]
    return int(keep.sum()), float(np.mean(p == np.sign(t)))


def evaluate_prediction(
    row: PilotRow,
    prepared: PreparedData,
    up_calls: list[str],
    down_calls: list[str],
    ranking_scores: np.ndarray,
    n_output_tokens: int,
    n_known_calls: int,
) -> dict[str, Any]:
    """Evaluate one sparse signed prediction against the pre-registered target."""
    target = prepared.target[row.row_index].astype(np.float64)
    prior = prepared.mean_target_train.astype(np.float64)
    residual = target - prior
    is_de = prepared.is_de[row.row_index].astype(bool)
    n_genes = len(prepared.target_genes)
    target_index = {g: i for i, g in enumerate(prepared.target_genes)}

    pos_up = is_de & (residual > 0)
    pos_down = is_de & (residual < 0)
    n_pos_up = int(pos_up.sum())
    n_pos_down = int(pos_down.sum())
    n_pos_total = n_pos_up + n_pos_down

    calls_plus = up_calls[:K_PER_SIGN]
    calls_minus = down_calls[:K_PER_SIGN]
    calls_budget = calls_plus + calls_minus
    calls_all = up_calls + down_calls
    idx_plus = [target_index[g] for g in calls_plus]
    idx_minus = [target_index[g] for g in calls_minus]
    hits_plus = int(sum(bool(pos_up[i]) for i in idx_plus))
    hits_minus = int(sum(bool(pos_down[i]) for i in idx_minus))
    hits_budget = hits_plus + hits_minus

    precision_64 = hits_budget / float(K_TOTAL)
    recall_64 = hits_budget / n_pos_total if n_pos_total else None
    macro_recall_64 = (
        0.5 * (hits_plus / n_pos_up + hits_minus / n_pos_down) if n_pos_up and n_pos_down else None
    )
    base_rate = n_pos_total / (2.0 * n_genes)
    enrichment_64 = precision_64 / base_rate if base_rate else None

    def sign_block(calls: list[str]) -> dict[str, Any]:
        idx = [target_index[g] for g in calls]
        return {
            "precision_var": len([i for i in idx if pos_up[i] or pos_down[i]]) / len(idx)
            if idx
            else None,
            "n_calls": len(idx),
        }

    # Per-sign fixed and variable metrics (the sign of calls+ and calls- is fixed).
    var_plus_hits = int(sum(bool(pos_up[target_index[g]]) for g in up_calls))
    var_minus_hits = int(sum(bool(pos_down[target_index[g]]) for g in down_calls))
    var_total = len(up_calls) + len(down_calls)
    precision_var = (var_plus_hits + var_minus_hits) / var_total if var_total else None
    recall_var = (var_plus_hits + var_minus_hits) / n_pos_total if n_pos_total else None
    precision_var_plus = var_plus_hits / len(up_calls) if up_calls else None
    precision_var_minus = var_minus_hits / len(down_calls) if down_calls else None

    # Magnitude retrieval metric matching the prior pilot's definition, k=64 / variable k.
    abs_resid = np.abs(residual)
    top64_true = set(np.argsort(abs_resid)[::-1][:K_TOTAL].tolist())
    mag_budget_hits = sum(target_index[g] in top64_true for g in calls_budget)
    mag_precision_64 = mag_budget_hits / float(K_TOTAL)
    mag_enrichment_64 = mag_precision_64 / (K_TOTAL / n_genes)
    all_idx = [target_index[g] for g in calls_all]
    var_k = len(all_idx)
    if var_k:
        top_var = set(np.argsort(abs_resid)[::-1][: min(var_k, n_genes)].tolist())
        mag_var_hits = sum(i in top_var for i in all_idx)
        mag_var_enrichment = (mag_var_hits / var_k) / (min(var_k, n_genes) / n_genes)
    else:
        mag_var_enrichment = None

    # Calls are already unique by parser/baseline selection.
    ordered_calls = [(g, 1) for g in up_calls] + [(g, -1) for g in down_calls]
    n_sign_res, conc_res = _sign_concordance(target_index, ordered_calls, residual)
    n_sign_isde, conc_isde_res = _sign_concordance(target_index, ordered_calls, residual, is_de)
    abs_ge_2_mask = np.abs(target) >= 2.0
    n_sign_ge2, conc_ge2_res = _sign_concordance(
        target_index, ordered_calls, residual, abs_ge_2_mask
    )
    res_ge2_mask = np.abs(residual) >= 2.0
    n_sign_res_ge2, conc_res_ge2 = _sign_concordance(
        target_index, ordered_calls, residual, res_ge2_mask
    )
    _, conc_raw = _sign_concordance(target_index, ordered_calls, target)
    _, conc_isde_raw = _sign_concordance(target_index, ordered_calls, target, is_de)
    _, conc_ge2_raw = _sign_concordance(target_index, ordered_calls, target, abs_ge_2_mask)

    labels = is_de.astype(int)
    if 0 < labels.sum() < n_genes:
        auroc = float(roc_auc_score(labels, ranking_scores))
        auprc = float(average_precision_score(labels, ranking_scores))
    else:
        auroc = float("nan")
        auprc = float("nan")

    return {
        "row_id": row.row_id,
        "row_index": row.row_index,
        "split": row.split,
        "cell_type": row.cell_type,
        "sm_name": row.sm_name,
        "n_output_gene_tokens": n_output_tokens,
        "n_known_calls": n_known_calls,
        "n_target_calls": len(calls_all),
        "frac_parsed_in_target": len(calls_all) / n_known_calls if n_known_calls else 0.0,
        "frac_output_tokens_known": n_known_calls / n_output_tokens if n_output_tokens else 0.0,
        "target_coverage": len(calls_all) / n_genes,
        "n_pos_up": n_pos_up,
        "n_pos_down": n_pos_down,
        "n_pos_total": n_pos_total,
        "precision_64": precision_64,
        "recall_64": recall_64,
        "f1_64": _f1(precision_64, recall_64),
        "macro_recall_64": macro_recall_64,
        "enrichment_64": enrichment_64,
        "precision_32_plus": hits_plus / float(K_PER_SIGN),
        "recall_32_plus": hits_plus / n_pos_up if n_pos_up else None,
        "f1_32_plus": _f1(
            hits_plus / float(K_PER_SIGN), hits_plus / n_pos_up if n_pos_up else None
        ),
        "precision_32_minus": hits_minus / float(K_PER_SIGN),
        "recall_32_minus": hits_minus / n_pos_down if n_pos_down else None,
        "f1_32_minus": _f1(
            hits_minus / float(K_PER_SIGN), hits_minus / n_pos_down if n_pos_down else None
        ),
        "magnitude_top64_enrichment": mag_enrichment_64,
        "precision_var": precision_var,
        "recall_var": recall_var,
        "f1_var": _f1(precision_var, recall_var),
        "precision_var_plus": precision_var_plus,
        "precision_var_minus": precision_var_minus,
        "magnitude_topk_var_enrichment": mag_var_enrichment,
        "sign_concordance_residual": conc_res,
        "sign_concordance_is_de_residual": conc_isde_res,
        "sign_concordance_abs_ge_2_residual": conc_ge2_res,
        "sign_concordance_residual_abs_ge_2": conc_res_ge2,
        "sign_concordance_raw": conc_raw,
        "sign_concordance_is_de_raw": conc_isde_raw,
        "sign_concordance_abs_ge_2_raw": conc_ge2_raw,
        "n_sign_residual": n_sign_res,
        "n_sign_is_de": n_sign_isde,
        "n_sign_abs_ge_2": n_sign_ge2,
        "n_sign_residual_abs_ge_2": n_sign_res_ge2,
        "auroc_is_de": auroc,
        "auprc_is_de": auprc,
    }


def score_response_text(row: PilotRow, text: str, prepared: PreparedData) -> dict[str, Any]:
    known_index = {g: i for i, g in enumerate([*prepared.vocab_genes, *prepared.target_genes])}
    target_index = {g: i for i, g in enumerate(prepared.target_genes)}
    known_calls, n_output_tokens = parse_ordered_calls(text, known_index)
    target_calls = [(g, sign) for g, sign in known_calls if g in target_index]
    up, down = _split_calls(target_calls)
    ranking = np.zeros(len(prepared.target_genes), dtype=np.float64)
    for rank, (gene, _) in enumerate(target_calls):
        ranking[target_index[gene]] = 1.0 / (rank + 1.0)
    return evaluate_prediction(
        row,
        prepared,
        up,
        down,
        ranking,
        n_output_tokens=n_output_tokens,
        n_known_calls=len(known_calls),
    )


def baseline_scores(prepared: PreparedData) -> dict[str, Any]:
    """Build residual-score generators from the 298 train rows only."""
    obs = prepared.obs
    train_mask = (obs["split"] == "train").to_numpy() & ~obs["control"].astype(bool).to_numpy()
    train_obs = obs.loc[train_mask]
    train_target = prepared.target[train_mask].astype(np.float64)
    residual_train = train_target - prepared.mean_target_train
    cell_means: dict[str, np.ndarray] = {}
    for cell_type in config.CELL_TYPES:
        sel = (train_obs["cell_type"] == cell_type).to_numpy()
        if sel.any():
            cell_means[cell_type] = residual_train[sel].mean(axis=0)
    compound_means: dict[str, np.ndarray] = {}
    for compound in train_obs["sm_name"].unique():
        sel = (train_obs["sm_name"] == compound).to_numpy()
        if sel.any():
            compound_means[str(compound)] = residual_train[sel].mean(axis=0)
    return {
        "cell_means": cell_means,
        "compound_means": compound_means,
        "prior": prepared.mean_target_train.astype(np.float64),
        "train_mask": train_mask,
        "train_obs": train_obs,
    }


def baseline_predictions(
    prepared: PreparedData, row: PilotRow, b: dict[str, Any]
) -> dict[str, tuple[list[str], list[str], np.ndarray]]:
    genes = prepared.target_genes
    n_genes = len(genes)
    zeros = np.zeros(n_genes, dtype=np.float64)
    cell = b["cell_means"].get(row.cell_type, zeros)
    comp = b["compound_means"].get(row.sm_name, zeros)
    combined = 0.5 * (cell + comp)
    scores: dict[str, np.ndarray] = {
        "global_gene_prior": b["prior"],
        "mean_across_compounds": cell,
        "mean_across_cell_types": comp,
        "combined_prior": combined,
        "global_residual_abstain": zeros,
    }
    out: dict[str, tuple[list[str], list[str], np.ndarray]] = {}
    for name, score in scores.items():
        if name == "global_residual_abstain":
            out[name] = ([], [], zeros)
            continue
        score = np.asarray(score, dtype=np.float64)
        up_idx = np.argsort(-score, kind="stable")[:K_PER_SIGN]
        down_idx = np.argsort(score, kind="stable")[:K_PER_SIGN]
        ranking = np.abs(score)
        out[name] = (
            [genes[i] for i in up_idx],
            [genes[i] for i in down_idx],
            ranking,
        )
    return out


def evaluate_baselines(
    prepared: PreparedData, rows: list[PilotRow]
) -> dict[str, list[dict[str, Any]]]:
    b = baseline_scores(prepared)
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        preds = baseline_predictions(prepared, row, b)
        for name, (up, down, ranking) in preds.items():
            # Preserve the first-occurrence order of the selected gene lists.
            known_calls = len(set(up) | set(down))
            result = evaluate_prediction(
                row,
                prepared,
                up,
                down,
                ranking,
                n_output_tokens=len(up) + len(down),
                n_known_calls=known_calls,
            )
            result["method"] = name
            result["replicate"] = 0
            out[name].append(result)
    return dict(out)


def _row_metric_values(responses: list[dict[str, Any]], metric: str) -> dict[str, float]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for response in responses:
        grouped[str(response["row_id"])].append(response)
    out: dict[str, float] = {}
    weight_key = WEIGHTED_METRICS.get(metric)
    for row_id, reps in grouped.items():
        vals: list[float] = []
        weights: list[float] = []
        for response in reps:
            value = response[metric]
            if value is None:
                continue
            fvalue = float(value)
            if not math.isfinite(fvalue):
                continue
            vals.append(fvalue)
            if weight_key is not None:
                weights.append(float(response.get(weight_key, 1.0)))
            else:
                weights.append(1.0)
        if vals:
            out[row_id] = float(np.average(vals, weights=weights))
    return out


def summarize_responses(
    responses: list[dict[str, Any]],
) -> dict[str, Any]:
    metric_names = sorted(
        {
            k
            for response in responses
            for k, v in response.items()
            if isinstance(v, (int, float)) and k not in {"row_index", "replicate"}
        }
    )
    # Keep only benchmark metrics that have at least one finite value.
    summary: dict[str, dict[str, Any]] = {}
    for metric in metric_names:
        row_values = _row_metric_values(responses, metric)
        if not row_values:
            continue
        vals = np.array(list(row_values.values()), dtype=np.float64)
        summary[metric] = {
            "mean": float(vals.mean()),
            "ci95": _bootstrap(vals),
            "n_rows": len(vals),
            "row_values": {k: float(v) for k, v in row_values.items()},
        }
    summary["n_responses"] = {"mean": len(responses)}
    summary["n_rows"] = {"mean": len({r["row_id"] for r in responses})}
    return summary


def summarize_groups(
    responses: list[dict[str, Any]],
    group_key: str,
) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for response in responses:
        groups[str(response[group_key])].append(response)
    return {key: summarize_responses(vals) for key, vals in groups.items()}


def _paired_difference(
    a: list[dict[str, Any]],
    b: list[dict[str, Any]],
    metric: str,
) -> dict[str, Any]:
    va = _row_metric_values(a, metric)
    vb = _row_metric_values(b, metric)
    common = sorted(set(va) & set(vb))
    diffs = np.array([va[r] - vb[r] for r in common], dtype=np.float64)
    return {
        "estimate": float(diffs.mean()) if len(diffs) else None,
        "ci95": _bootstrap(diffs) if len(diffs) else [None, None, None],
        "n_rows": len(diffs),
    }


def score_results(
    prepared: PreparedData,
    rows: list[PilotRow],
    method_results: dict[str, list[BridgeResult]],
) -> dict[str, Any]:
    method_responses: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for method, results in method_results.items():
        for result in results:
            entry = score_response_text(
                _row_lookup(rows)[result.row_id], result.response_text, prepared
            )
            entry["method"] = method
            entry["replicate"] = result.replicate
            entry["prompt_sha256"] = result.prompt_sha256
            entry["completion_tokens"] = result.completion_tokens
            entry["latency_s"] = result.latency_s
            method_responses[method].append(entry)
    baseline_responses = evaluate_baselines(prepared, rows)
    for name, entries in baseline_responses.items():
        for entry in entries:
            method_responses[name] = [*method_responses.get(name, []), entry]
    groups = {
        "models": {
            m: summarize_responses(v) for m, v in method_responses.items() if m in method_results
        },
        "baselines": {
            m: summarize_responses(v)
            for m, v in method_responses.items()
            if m not in method_results
        },
    }
    # Strip per-row values from compact group summaries after computing comparisons.
    comparisons: dict[str, Any] = {}
    for a_name, a_resp in method_responses.items():
        for b_name, b_resp in method_responses.items():
            if a_name >= b_name:
                continue
            comparisons[f"{a_name}_minus_{b_name}"] = {
                metric: _paired_difference(a_resp, b_resp, metric)
                for metric in (
                    "precision_64",
                    "recall_64",
                    "f1_64",
                    "enrichment_64",
                    "magnitude_top64_enrichment",
                    "sign_concordance_is_de_residual",
                    "sign_concordance_residual",
                    "auroc_is_de",
                    "auprc_is_de",
                )
            }

    def compact_summary(summary: dict[str, Any]) -> dict[str, Any]:
        out = {}
        for key, value in summary.items():
            if isinstance(value, dict) and "row_values" in value:
                out[key] = {k: v for k, v in value.items() if k != "row_values"}
            else:
                out[key] = value
        return out

    compact = {
        "models": {m: compact_summary(v) for m, v in groups["models"].items()},
        "baselines": {m: compact_summary(v) for m, v in groups["baselines"].items()},
        "comparisons": comparisons,
    }
    return {"compact": compact, "responses": method_responses, "groups": groups}


def _row_lookup(rows: list[PilotRow]) -> dict[str, PilotRow]:
    return {r.row_id: r for r in rows}


def load_existing_preliminary(prepared: PreparedData) -> dict[str, Any]:
    """Rescore the existing 30-row pilot, 126-request bridge, and 42-request constrained data."""
    sources: dict[str, list[tuple[PilotRow, str, int]]] = {}

    pilot_rows = {r.row_id: r for r in read_pilot_rows()}
    pilot_results = load_cache(config.PILOT_DIR / "stage1_responses.jsonl")
    sources["first_pilot_A"] = [
        (pilot_rows[r.row_id], r.response_text, 0)
        for r in pilot_results.values()
        if r.row_id in pilot_rows and pilot_rows[r.row_id].split == "public_test"
    ]

    bridge_rows = {r.row_id: r for r in read_rows(config.BRIDGE_DIR / "bridge_rows.csv")}
    # Read the JSONL directly for variant/replicate metadata.
    bridge_records: list[dict[str, Any]] = []
    with (config.BRIDGE_DIR / "stage1_responses.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                bridge_records.append(json.loads(line))
    for variant in config.BRIDGE_VARIANTS:
        sources[f"bridge_{variant}"] = [
            (bridge_rows[r["row_id"]], r["response_text"], int(r["replicate"]))
            for r in bridge_records
            if r["variant"] == variant
            and r["row_id"] in bridge_rows
            and bridge_rows[r["row_id"]].split == "public_test"
        ]
    constrained_records: list[dict[str, Any]] = []
    with (config.CONSTRAINED_DIR / "stage1_logit_bias.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                constrained_records.append(json.loads(line))
    sources["constrained_C"] = [
        (bridge_rows[r["row_id"]], r["response_text"], int(r["replicate"]))
        for r in constrained_records
        if r["row_id"] in bridge_rows and bridge_rows[r["row_id"]].split == "public_test"
    ]
    preliminary: dict[str, Any] = {}
    for name, records in sources.items():
        responses: list[dict[str, Any]] = []
        for row, text, replicate in records:
            entry = score_response_text(row, text, prepared)
            entry["method"] = name
            entry["replicate"] = replicate
            responses.append(entry)
        summary = summarize_responses(responses)
        key_metrics = [
            "precision_64",
            "recall_64",
            "f1_64",
            "enrichment_64",
            "magnitude_top64_enrichment",
            "sign_concordance_is_de_residual",
        ]
        preliminary[name] = {
            "n_rows": len({r["row_id"] for r in responses}),
            "n_responses": len(responses),
            "metrics": {
                k: {kk: vv for kk, vv in summary[k].items() if kk != "row_values"}
                for k in key_metrics
                if k in summary
            },
        }
    return preliminary


def verify_prompt_hashes(
    rows: list[PilotRow], method_results: dict[str, list[BridgeResult]]
) -> dict[str, str]:
    hashes_by_method: dict[str, dict[str, str]] = {}
    for method, results in method_results.items():
        by_row: dict[str, set[str]] = defaultdict(set)
        for result in results:
            by_row[result.row_id].add(result.prompt_sha256)
        for row in rows:
            if len(by_row.get(row.row_id, set())) != 1:
                raise ValueError(f"prompt hash mismatch for {method} {row.row_id}")
        hashes_by_method[method] = {row.row_id: next(iter(by_row[row.row_id])) for row in rows}
    methods = list(hashes_by_method)
    if methods:
        first = hashes_by_method[methods[0]]
        for method in methods[1:]:
            if hashes_by_method[method] != first:
                raise ValueError("prompt hash mismatch between methods")
    return hashes_by_method[methods[0]] if methods else {}


def run_full_scoring(prepared: PreparedData) -> dict[str, Any]:
    rows = read_rows()
    method_results = {method: load_method_results(rows, method) for method in config.SPARSE_METHODS}
    verify_prompt_hashes(rows, method_results)
    scored = score_results(prepared, rows, method_results)
    scored["per_cell_type"] = {
        method: summarize_groups(responses, "cell_type")
        for method, responses in scored["responses"].items()
    }
    # Per-compound compact CSV of key metrics.
    compound_rows = []
    for method, responses in scored["responses"].items():
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for response in responses:
            grouped[str(response["sm_name"])].append(response)
        for compound, vals in sorted(grouped.items()):
            row_metrics = {
                metric: _row_metric_values(vals, metric)
                for metric in (
                    "precision_64",
                    "recall_64",
                    "f1_64",
                    "enrichment_64",
                    "magnitude_top64_enrichment",
                    "sign_concordance_is_de_residual",
                    "auroc_is_de",
                )
            }
            out: dict[str, Any] = {
                "method": method,
                "compound": compound,
                "n_rows": len({v["row_id"] for v in vals}),
                "n_responses": len(vals),
            }
            for metric, rv in row_metrics.items():
                out[metric] = float(np.mean(list(rv.values()))) if rv else float("nan")
            compound_rows.append(out)
    pd.DataFrame(compound_rows).to_csv(config.SPARSE_DIR / "by_compound.csv", index=False)
    # Strip per-row values from compact summaries; full per-response kept in artifacts.
    compact = scored["compact"]
    compact["per_cell_type"] = {
        method: {
            cell_type: {
                metric: (
                    {k: v for k, v in value.items() if k != "row_values"}
                    if isinstance(value, dict) and "row_values" in value
                    else value
                )
                for metric, value in summary.items()
            }
            for cell_type, summary in cells.items()
        }
        for method, cells in scored["per_cell_type"].items()
    }
    config.SPARSE_DIR.mkdir(parents=True, exist_ok=True)
    (config.SPARSE_DIR / "scored_responses.json").write_text(
        json.dumps(_json_safe(scored["responses"])) + "\n", encoding="utf-8"
    )
    (config.SPARSE_DIR / "metrics_compact.json").write_text(
        json.dumps(_json_safe(compact), indent=2) + "\n", encoding="utf-8"
    )
    return compact


def run_ablation_512_scoring(prepared: PreparedData) -> dict[str, Any]:
    """Score the optional 512-token constrained single-replicate ablation."""
    rows = read_rows()
    results = load_method_results(rows, "constrained_C", max_tokens=512)
    method_results = {"constrained_C_512": results}
    verify_prompt_hashes(rows, method_results)
    scored = score_results(prepared, rows, method_results)
    compact = scored["compact"]
    (config.SPARSE_DIR / "metrics_512_compact.json").write_text(
        json.dumps(_json_safe(compact), indent=2) + "\n", encoding="utf-8"
    )
    return compact
