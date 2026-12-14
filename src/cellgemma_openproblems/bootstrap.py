"""Row-level bootstrap confidence intervals for pilot metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from cellgemma_openproblems import config


def _bootstrap(values: np.ndarray, weights: np.ndarray | None = None, n: int = 5000) -> list[float]:
    rng = np.random.default_rng(config.SEED)
    if len(values) == 0:
        return [float("nan")] * 3
    if weights is None:
        weights = np.ones(len(values), dtype=np.float64)
    draws = np.empty(n, dtype=np.float64)
    for i in range(n):
        idx = rng.integers(0, len(values), len(values))
        draws[i] = np.average(values[idx], weights=weights[idx])
    low, mid, high = np.percentile(draws, [2.5, 50.0, 97.5])
    return [float(low), float(mid), float(high)]


def _signal_view(rows: list[dict[str, Any]], view: str) -> dict[str, Any]:
    conc = np.array([r[view]["sign_concordance"] for r in rows], dtype=np.float64)
    n_obs = np.array([r[view]["n_sign_observations"] for r in rows], dtype=np.float64)
    out: dict[str, Any] = {
        "row_mean_sign_concordance": {
            "estimate": float(conc.mean()),
            "ci95": _bootstrap(conc),
        },
        "weighted_sign_concordance": {
            "estimate": float(np.average(conc, weights=n_obs)),
            "ci95": _bootstrap(conc, n_obs),
        },
        "abs_enrichment": {
            "estimate": float(np.mean([r[view]["abs_enrichment"] for r in rows])),
            "ci95": _bootstrap(np.array([r[view]["abs_enrichment"] for r in rows])),
        },
        "topk_enrichment": {
            "estimate": float(np.mean([r[view]["topk_enrichment"] for r in rows])),
            "ci95": _bootstrap(np.array([r[view]["topk_enrichment"] for r in rows])),
        },
    }
    for label, count_key, value_key in (
        ("abs_ge_1", "n_sign_abs_ge_1", "sign_concordance_abs_ge_1"),
        ("is_de", "n_sign_is_de", "sign_concordance_is_de"),
    ):
        pairs = [
            (r[view][value_key], r[view][count_key])
            for r in rows
            if r[view][value_key] is not None and r[view][count_key] > 0
        ]
        vals = np.array([p[0] for p in pairs], dtype=np.float64)
        weights = np.array([p[1] for p in pairs], dtype=np.float64)
        out[f"weighted_sign_concordance_{label}"] = {
            "estimate": float(np.average(vals, weights=weights)) if len(vals) else float("nan"),
            "n_observations": int(weights.sum()) if len(weights) else 0,
            "ci95": _bootstrap(vals, weights),
        }
    return out


def _decoder_comparison(decoder: dict[str, Any], model: str, baseline: str) -> dict[str, Any]:
    a = decoder["models"][model]["per_row"]
    b = decoder["models"][baseline]["per_row"]
    rmse_diff = np.array([a[i]["rmse"] - b[i]["rmse"] for i in range(len(a))], dtype=np.float64)
    pearson_diff = np.array(
        [a[i]["pearson"] - b[i]["pearson"] for i in range(len(a))], dtype=np.float64
    )
    return {
        "MRRMSE_delta": {
            "estimate": float(rmse_diff.mean()),
            "ci95": _bootstrap(rmse_diff),
        },
        "pearson_delta": {
            "estimate": float(pearson_diff.mean()),
            "ci95": _bootstrap(pearson_diff),
        },
    }


def run_bootstrap(
    signal_path: Path | None = None,
    decoder_path: Path | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    signal_path = signal_path or config.REPORT_DIR / "signal_metrics.json"
    decoder_path = decoder_path or config.REPORT_DIR / "decoder_metrics.json"
    output_path = output_path or config.PILOT_DIR / "bootstrap.json"
    signal = json.loads(signal_path.read_text(encoding="utf-8"))
    decoder = json.loads(decoder_path.read_text(encoding="utf-8"))
    rows = signal["per_row"]
    payload: dict[str, Any] = {
        "n_rows": len(rows),
        "n_resamples": 5000,
        "seed": config.SEED,
        "signal": {view: _signal_view(rows, view) for view in ("raw", "residual")},
        "decoder": {
            "ridge_full_vs_global_mean_full": _decoder_comparison(
                decoder, "ridge_full", "global_mean_full"
            ),
            "ridge_prior_only_vs_global_mean_full": _decoder_comparison(
                decoder, "ridge_prior_only", "global_mean_full"
            ),
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
