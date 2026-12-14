"""Tiny-decoder re-check for the best bridge control variant."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from cellgemma_openproblems import config
from cellgemma_openproblems.bridge import BridgeResult, ControlSet
from cellgemma_openproblems.data import PreparedData
from cellgemma_openproblems.decoder import (
    FEATURE_NAMES,
    LLM_FEATURES,
    PRIOR_FEATURES,
    RowFeatures,
    _fit_predict,
    build_features,
    evaluate,
)
from cellgemma_openproblems.pilot import PilotRow
from cellgemma_openproblems.stage1 import Stage1Result


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _replicate_rows(
    rows: list[PilotRow], results: list[BridgeResult], variant: str
) -> tuple[list[PilotRow], list[Stage1Result]]:
    by_key = {(r.row_id, r.replicate): r for r in results if r.variant == variant}
    rep_rows: list[PilotRow] = []
    rep_results: list[Stage1Result] = []
    for row in rows:
        for replicate in range(config.BRIDGE_REPS):
            result = by_key.get((row.row_id, replicate))
            if result is None:
                continue
            rep_id = f"{row.row_id}#r{replicate}"
            rep_rows.append(
                PilotRow(
                    row_index=row.row_index,
                    row_id=rep_id,
                    split=row.split,
                    cell_type=row.cell_type,
                    sm_name=row.sm_name,
                    smiles=row.smiles,
                    dose_uM=row.dose_uM,
                )
            )
            rep_results.append(
                Stage1Result(
                    row_id=rep_id,
                    row_index=row.row_index,
                    split=row.split,
                    cell_type=row.cell_type,
                    sm_name=row.sm_name,
                    model=config.MODEL,
                    prompt_chars=result.prompt_chars,
                    prompt_tokens=result.prompt_tokens,
                    completion_tokens=result.completion_tokens,
                    latency_s=result.latency_s,
                    finish_reason=result.finish_reason,
                    response_text=result.response_text,
                    max_tokens=result.max_tokens,
                    temperature=result.temperature,
                    top_p=result.top_p,
                    top_k=result.top_k,
                    timestamp=result.timestamp,
                )
            )
    return rep_rows, rep_results


def _group_predictions(
    pred: np.ndarray, test: list[RowFeatures]
) -> tuple[list[RowFeatures], np.ndarray]:
    groups: dict[str, list[int]] = {}
    for i, row in enumerate(test):
        base = row.row_id.split("#", 1)[0]
        groups.setdefault(base, []).append(i)
    eval_rows: list[RowFeatures] = []
    rows_out: list[np.ndarray] = []
    for base, idx in groups.items():
        first = test[idx[0]]
        eval_rows.append(
            RowFeatures(
                row_id=base,
                split=first.split,
                cell_type=first.cell_type,
                x=first.x,
                y=first.y,
                prior=first.prior,
            )
        )
        rows_out.append(pred[idx].mean(axis=0))
    return eval_rows, np.stack(rows_out)


def run_bridge_decoder(
    prepared: PreparedData,
    rows: list[PilotRow],
    results: list[BridgeResult],
    variant: str,
    controls: ControlSet,
    output_path: Path | None = None,
) -> dict[str, Any]:
    output_path = output_path or (config.BRIDGE_DIR / "decoder_metrics.json")
    rep_rows, rep_results = _replicate_rows(rows, results, variant)
    features = build_features(
        prepared, rep_rows, rep_results, control_target=controls.control_target[variant]
    )
    train = [r for r in features if r.split == "train"]
    test = [r for r in features if r.split == "public_test"]
    if not train or not test:
        raise ValueError("bridge decoder needs train and public-test replicates")

    all_columns = list(range(len(FEATURE_NAMES)))
    llm_columns = [FEATURE_NAMES.index(n) for n in LLM_FEATURES]
    prior_columns = [FEATURE_NAMES.index(n) for n in PRIOR_FEATURES]
    context_columns = [
        FEATURE_NAMES.index(n)
        for n in ("control", "control_positive", "cell_B", "cell_Myeloid", "cell_NK")
    ]
    prior_only_columns = prior_columns + context_columns
    llm_only_columns = llm_columns + context_columns

    train_y = np.stack([r.y for r in train])
    global_train = train_y.mean(axis=0)
    scalar = float(train_y.mean())
    eval_rows, target = _group_predictions(np.stack([r.y for r in test]), test)

    predictions: dict[str, np.ndarray] = {
        "global_mean_full": np.tile(prepared.mean_target_train, (len(eval_rows), 1)),
        "global_mean_bridge_train": np.tile(global_train, (len(eval_rows), 1)),
        "scalar_mean": np.full_like(target, scalar),
        "zero": np.zeros_like(target),
    }
    for name, columns in (
        ("ridge_full", all_columns),
        ("ridge_prior_only", prior_only_columns),
        ("ridge_llm_only", llm_only_columns),
    ):
        pred = _fit_predict(train, test, columns)
        _, grouped = _group_predictions(pred, test)
        predictions[name] = grouped

    # Single-replicate control model, to check whether replicate averaging matters.
    train0 = [r for r in train if r.row_id.endswith("#r0")]
    test0 = [r for r in test if r.row_id.endswith("#r0")]
    if train0 and test0:
        pred0 = _fit_predict(train0, test0, all_columns)
        eval0, grouped0 = _group_predictions(pred0, test0)
        if [r.row_id for r in eval0] != [r.row_id for r in eval_rows]:
            raise ValueError("replicate-0 row order differs from grouped row order")
        predictions["ridge_full_rep0"] = grouped0
        eval_rows = eval0

    metrics = {name: evaluate(pred, eval_rows) for name, pred in predictions.items()}
    improvement = metrics["global_mean_full"]["MRRMSE"] - metrics["ridge_full"]["MRRMSE"]
    summary: dict[str, Any] = {
        "variant": variant,
        "n_train_replicates": len(train),
        "n_test_replicates": len(test),
        "n_test_rows": len(eval_rows),
        "ridge_alpha": 1.0,
        "models": metrics,
        "comparisons": {
            "ridge_full_vs_global_mean_full_MRRMSE_delta": metrics["ridge_full"]["MRRMSE"]
            - metrics["global_mean_full"]["MRRMSE"],
            "ridge_full_vs_global_mean_bridge_train_MRRMSE_delta": metrics["ridge_full"]["MRRMSE"]
            - metrics["global_mean_bridge_train"]["MRRMSE"],
            "ridge_full_vs_prior_only_MRRMSE_delta": metrics["ridge_full"]["MRRMSE"]
            - metrics["ridge_prior_only"]["MRRMSE"],
        },
        "criteria_decoder": {
            "MRRMSE_improvement_vs_global_mean": improvement,
            "threshold": 0.01,
            "pass": bool(improvement >= 0.01),
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(_json_safe(summary), indent=2) + "\n", encoding="utf-8")
    return summary
