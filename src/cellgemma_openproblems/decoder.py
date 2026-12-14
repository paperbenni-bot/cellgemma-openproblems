"""Tiny Stage-2 decoder sanity check.

This is deliberately small: a ridge model over per-gene features built from
CellGemma's ranked up/down output, control expression, cell type, and a
training-only gene prior.  It is **not** a benchmark submission; 20 pilot train
rows cannot estimate a real decoder.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cellgemma_openproblems import config
from cellgemma_openproblems.data import PreparedData
from cellgemma_openproblems.pilot import PilotRow
from cellgemma_openproblems.prompts import parse_output_sentence
from cellgemma_openproblems.stage1 import Stage1Result

FEATURE_NAMES: tuple[str, ...] = (
    "is_up",
    "is_down",
    "in_output",
    "rank_up",
    "rank_down",
    "rank_frac_up",
    "rank_frac_down",
    "n_up",
    "n_down",
    "control",
    "control_positive",
    "gene_abs_mean",
    "gene_de_freq",
    "cell_B",
    "cell_Myeloid",
    "cell_NK",
)
LLM_FEATURES = (
    "is_up",
    "is_down",
    "in_output",
    "rank_up",
    "rank_down",
    "rank_frac_up",
    "rank_frac_down",
    "n_up",
    "n_down",
)
PRIOR_FEATURES = ("gene_abs_mean", "gene_de_freq")


@dataclass(frozen=True)
class RowFeatures:
    row_id: str
    split: str
    cell_type: str
    x: np.ndarray
    y: np.ndarray
    prior: np.ndarray


def _parse_result(result: Stage1Result, known_index: dict[str, int]) -> tuple[list[str], list[str]]:
    return parse_output_sentence(result.response_text, known_index)


def _row_feature_matrix(
    prepared: PreparedData,
    row: PilotRow,
    up: list[str],
    down: list[str],
    gene_abs_mean: np.ndarray,
    gene_de_freq: np.ndarray,
    control_target: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    n_genes = len(prepared.target_genes)
    gene_index = {g: i for i, g in enumerate(prepared.target_genes)}
    x = np.zeros((n_genes, len(FEATURE_NAMES)), dtype=np.float64)

    up_idx = [gene_index[g] for g in up if g in gene_index]
    down_idx = [gene_index[g] for g in down if g in gene_index]
    n_up = len(up_idx)
    n_down = len(down_idx)
    x[:, 7] = float(n_up)
    x[:, 8] = float(n_down)
    x[:, 9] = (
        control_target[row.cell_type]
        if control_target is not None
        else prepared.control_target[row.cell_type]
    )
    x[:, 10] = (x[:, 9] > 0).astype(float)
    x[:, 11] = gene_abs_mean
    x[:, 12] = gene_de_freq
    x[:, 13] = 1.0 if row.cell_type == "B cells" else 0.0
    x[:, 14] = 1.0 if row.cell_type == "Myeloid cells" else 0.0
    x[:, 15] = 1.0 if row.cell_type == "NK cells" else 0.0

    for rank, idx in enumerate(up_idx):
        x[idx, 0] = 1.0
        x[idx, 2] = 1.0
        x[idx, 3] = float(rank)
        x[idx, 5] = rank / max(n_up - 1, 1)
    for rank, idx in enumerate(down_idx):
        x[idx, 1] = 1.0
        x[idx, 2] = 1.0
        x[idx, 4] = float(rank)
        x[idx, 6] = rank / max(n_down - 1, 1)
    return x


def build_features(
    prepared: PreparedData,
    rows: list[PilotRow],
    results: list[Stage1Result],
    control_target: dict[str, np.ndarray] | None = None,
) -> list[RowFeatures]:
    known_index = {g: i for i, g in enumerate([*prepared.vocab_genes, *prepared.target_genes])}
    by_id = {r.row_id: r for r in results}
    train_rows = [r for r in rows if r.split == "train"]
    if not train_rows:
        raise ValueError("decoder needs at least one train row")

    obs = prepared.obs
    all_train_mask = (obs["split"] == "train").to_numpy() & ~obs["control"].astype(bool).to_numpy()
    all_train_y = prepared.target[all_train_mask].astype(np.float64)
    all_train_is_de = prepared.is_de[all_train_mask].astype(np.float64)
    n_all_train = len(all_train_y)
    sums = all_train_y.sum(axis=0)
    abs_sums = np.abs(all_train_y).sum(axis=0)
    de_sums = all_train_is_de.sum(axis=0)
    mean_prior = sums / n_all_train

    out: list[RowFeatures] = []
    for row in rows:
        result = by_id.get(row.row_id)
        if result is None:
            continue
        up, down = _parse_result(result, known_index)
        if row.split == "train":
            y = prepared.target[row.row_index].astype(np.float64)
            prior = (sums - y) / max(n_all_train - 1, 1)
            gene_abs = (abs_sums - np.abs(y)) / max(n_all_train - 1, 1)
            gene_de = (de_sums - prepared.is_de[row.row_index].astype(np.float64)) / max(
                n_all_train - 1, 1
            )
        else:
            prior = mean_prior
            gene_abs = abs_sums / n_all_train
            gene_de = de_sums / n_all_train
        x = _row_feature_matrix(
            prepared, row, up, down, gene_abs, gene_de, control_target=control_target
        )
        out.append(
            RowFeatures(
                row_id=row.row_id,
                split=row.split,
                cell_type=row.cell_type,
                x=x,
                y=prepared.target[row.row_index].astype(np.float64),
                prior=prior,
            )
        )
    return out


def _fit_predict(
    train: list[RowFeatures], test: list[RowFeatures], columns: list[int], alpha: float = 1.0
) -> np.ndarray:
    """Fit to the residual from the gene prior, then add the prior back for raw predictions."""
    x_train = np.vstack([r.x[:, columns] for r in train])
    y_train = np.concatenate([r.y - r.prior for r in train])
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha, fit_intercept=False))
    model.fit(x_train, y_train)
    x_test = np.vstack([r.x[:, columns] for r in test])
    residual = model.predict(x_test).reshape(len(test), -1)
    prior = np.stack([r.prior for r in test])
    return residual + prior


def row_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(np.mean((pred - target) ** 2)))
    mae = float(np.mean(np.abs(pred - target)))
    pred_std = float(np.std(pred))
    target_std = float(np.std(target))
    pearson = (
        float(stats.pearsonr(pred, target).statistic)
        if pred_std > 1e-12 and target_std > 1e-12
        else float("nan")
    )
    spearman = (
        float(stats.spearmanr(pred, target).statistic)
        if pred_std > 1e-12 and target_std > 1e-12
        else float("nan")
    )
    denom = float(np.linalg.norm(pred) * np.linalg.norm(target))
    cosine = float(np.dot(pred, target) / denom) if denom > 0 else float("nan")
    return {"rmse": rmse, "mae": mae, "pearson": pearson, "spearman": spearman, "cosine": cosine}


def evaluate(pred: np.ndarray, test: list[RowFeatures]) -> dict[str, Any]:
    target = np.stack([r.y for r in test])
    rows = [row_metrics(pred[i], target[i]) for i in range(len(test))]
    summary: dict[str, Any] = {"n_rows": len(test)}
    for key in ("rmse", "mae", "pearson", "spearman", "cosine"):
        vals = np.array([r[key] for r in rows], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        summary[key] = float(vals.mean()) if len(vals) else float("nan")
        summary[f"{key}_sem"] = (
            float(vals.std(ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else float("nan")
        )
    summary["MRRMSE"] = summary["rmse"]
    summary["per_row"] = [
        {"row_id": test[i].row_id, "cell_type": test[i].cell_type, **rows[i]}
        for i in range(len(test))
    ]
    return summary


def _reference_global_mean_full(prepared: PreparedData) -> dict[str, Any]:
    """Reproduce the published full-public-test global-mean baseline as a sanity check."""
    obs = prepared.obs
    public = (obs["split"] == "public_test").to_numpy()
    target = prepared.target[public].astype(np.float64)
    pred = np.tile(prepared.mean_target_train, (len(target), 1))
    rows = [row_metrics(pred[i], target[i]) for i in range(len(target))]
    out: dict[str, Any] = {"n_rows": int(public.sum())}
    for key in ("rmse", "mae", "pearson", "spearman", "cosine"):
        vals = np.array([r[key] for r in rows], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        out[key] = float(vals.mean()) if len(vals) else float("nan")
    out["MRRMSE"] = out["rmse"]
    return out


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


def run_decoder(
    prepared: PreparedData,
    rows: list[PilotRow],
    results: list[Stage1Result],
    output_path: Path | None = None,
) -> dict[str, Any]:
    output_path = output_path or (config.PILOT_DIR / "decoder_metrics.json")
    features = build_features(prepared, rows, results)
    train = [r for r in features if r.split == "train"]
    test = [r for r in features if r.split == "public_test"]
    if not train or not test:
        raise ValueError("decoder needs both pilot train and public-test rows")

    all_columns = list(range(len(FEATURE_NAMES)))
    llm_columns = [FEATURE_NAMES.index(n) for n in LLM_FEATURES]
    prior_columns = [FEATURE_NAMES.index(n) for n in PRIOR_FEATURES]
    context_columns = [
        FEATURE_NAMES.index(n)
        for n in ("control", "control_positive", "cell_B", "cell_Myeloid", "cell_NK")
    ]
    prior_only_columns = prior_columns + context_columns
    llm_only_columns = llm_columns + context_columns

    n_train = len(train)
    train_y = np.stack([r.y for r in train])
    global_mean_pilot = train_y.mean(axis=0)
    scalar_mean = float(train_y.mean())
    target_test = np.stack([r.y for r in test])

    predictions: dict[str, np.ndarray] = {
        "global_mean_pilot": np.tile(global_mean_pilot, (len(test), 1)),
        "global_mean_full": np.tile(prepared.mean_target_train, (len(test), 1)),
        "scalar_mean": np.full_like(target_test, scalar_mean),
        "zero": np.zeros_like(target_test),
        "ridge_full": _fit_predict(train, test, all_columns),
        "ridge_prior_only": _fit_predict(train, test, prior_only_columns),
        "ridge_llm_only": _fit_predict(train, test, llm_only_columns),
    }

    metrics = {name: evaluate(pred, test) for name, pred in predictions.items()}
    by_cell_type: dict[str, Any] = {}
    for cell_type in ("B cells", "Myeloid cells"):
        idx = [i for i, r in enumerate(test) if r.cell_type == cell_type]
        if not idx:
            continue
        by_cell_type[cell_type] = {
            name: evaluate(pred[idx], [test[i] for i in idx]) for name, pred in predictions.items()
        }

    summary: dict[str, Any] = {
        "n_train_rows": n_train,
        "n_test_rows": len(test),
        "feature_names": list(FEATURE_NAMES),
        "ridge_alpha": 1.0,
        "models": metrics,
        "by_cell_type": by_cell_type,
        "reference_global_mean_all_public_test": _reference_global_mean_full(prepared),
        "comparisons": {
            "ridge_full_vs_global_mean_pilot_MRRMSE_delta": metrics["ridge_full"]["MRRMSE"]
            - metrics["global_mean_pilot"]["MRRMSE"],
            "ridge_full_vs_global_mean_full_MRRMSE_delta": metrics["ridge_full"]["MRRMSE"]
            - metrics["global_mean_full"]["MRRMSE"],
            "ridge_full_vs_global_mean_pilot_pearson_delta": metrics["ridge_full"]["pearson"]
            - metrics["global_mean_pilot"]["pearson"],
            "ridge_full_vs_prior_only_MRRMSE_delta": metrics["ridge_full"]["MRRMSE"]
            - metrics["ridge_prior_only"]["MRRMSE"],
            "ridge_full_vs_llm_only_MRRMSE_delta": metrics["ridge_full"]["MRRMSE"]
            - metrics["ridge_llm_only"]["MRRMSE"],
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(_json_safe(summary), indent=2) + "\n", encoding="utf-8")
    return summary
