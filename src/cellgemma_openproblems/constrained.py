"""Target-gene-constrained CellGemma generation.

The full 5,317-gene GBNF grammar compiles but is far too slow for a 42-request
pilot: a 16-token request took ~47 s and a 128-token request took ~577 s on a
short prompt.  We therefore use Bifrost logit bias over single-token target
genes, with equal positive bias on both sign forms and the space token so the
model keeps emitting ``+GENE`` / ``-GENE`` format.  The sign direction itself is
not biased.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from cellgemma_openproblems import config
from cellgemma_openproblems.bridge import (
    BridgeResult,
    ControlSet,
    build_bridge_prompts,
    generate_bridge_one,
)
from cellgemma_openproblems.bridge_decoder import run_bridge_decoder
from cellgemma_openproblems.bridge_signal import _bootstrap, score_bridge
from cellgemma_openproblems.data import PreparedData, load_gene_vocab
from cellgemma_openproblems.pilot import PilotRow


def _single_token_id(tokenizer: Any, text: str) -> int | None:
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    return int(ids[0]) if len(ids) == 1 else None


def build_token_bias(
    prepared: PreparedData,
    tokenizer: Any,
    target_bias: float = config.CONSTRAINED_TARGET_BIAS,
    non_target_bias: float = config.CONSTRAINED_NON_TARGET_BIAS,
    format_bias: float = config.CONSTRAINED_FORMAT_BIAS,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Bias target gene tokens up, non-target CellGemma gene tokens down, and format tokens up."""
    target_vocab = set(prepared.target_genes)
    target_ids: dict[int, str] = {}
    multi_token: list[str] = []
    for gene in prepared.target_genes:
        token_id = _single_token_id(tokenizer, gene)
        if token_id is None:
            multi_token.append(gene)
        else:
            target_ids[token_id] = gene

    cellgemma_vocab = set(load_gene_vocab())
    non_target_ids: dict[int, str] = {}
    for gene in sorted(cellgemma_vocab - target_vocab):
        token_id = _single_token_id(tokenizer, gene)
        if token_id is not None and token_id not in target_ids:
            non_target_ids[token_id] = gene

    format_ids: dict[int, str] = {}
    for text in ("+", "-", " +", " -", " "):
        token_id = _single_token_id(tokenizer, text)
        if token_id is not None:
            format_ids[token_id] = text

    bias: dict[str, float] = {}
    bias.update({str(i): target_bias for i in target_ids})
    bias.update({str(i): non_target_bias for i in non_target_ids})
    bias.update({str(i): format_bias for i in format_ids})
    metadata = {
        "n_target_genes": len(prepared.target_genes),
        "n_target_single_token": len(target_ids),
        "n_target_multi_token": len(multi_token),
        "multi_token_examples": multi_token[:20],
        "n_non_target_single_token": len(non_target_ids),
        "n_format_tokens": len(format_ids),
        "bias_values": {
            "target": target_bias,
            "non_target": non_target_bias,
            "format": format_bias,
        },
        "format_tokens": {str(k): v for k, v in format_ids.items()},
        "n_bias_entries": len(bias),
        "bias_json_chars": len(json.dumps(bias)),
    }
    return bias, metadata


def build_gbnf_grammar(genes: list[str]) -> str:
    """Build the full target-gene grammar (kept for probe/reproducibility)."""

    def escape(value: str) -> str:
        return value.replace("\\", "\\\\").replace('"', '\\"')

    alternatives = " | ".join(f'"{escape(g)}"' for g in genes)
    return (
        'root ::= genetoken (" " genetoken)*\n'
        'genetoken ::= ("+" | "-") gene\n'
        f"gene ::= {alternatives}"
    )


def load_constrained_prompts(
    prepared: PreparedData,
    controls: ControlSet,
    rows: list[PilotRow],
    output_path: Path | None = None,
) -> dict[str, str]:
    output_path = output_path or (config.CONSTRAINED_DIR / "prompts.jsonl")
    config.CONSTRAINED_DIR.mkdir(parents=True, exist_ok=True)
    # Reuse the bridge prompt builder but keep variant C only.
    all_prompts = build_bridge_prompts(prepared, controls, rows)
    prompts: dict[str, str] = {}
    with output_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            prompt = all_prompts[(row.row_id, "C")]
            prompts[row.row_id] = prompt
            fh.write(
                json.dumps(
                    {
                        **asdict(row),
                        "variant": "C",
                        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                        "prompt_chars": len(prompt),
                        "prompt": prompt,
                    }
                )
                + "\n"
            )
    return prompts


def load_tokenizer(path: Path | None = None) -> Any:
    from tokenizers import Tokenizer

    path = path or (config.CELLGEMMA_WEIGHTS / "tokenizer.json")
    return Tokenizer.from_file(str(path))


def build_constraints(
    prepared: PreparedData, method: str = "logit_bias"
) -> tuple[dict[str, Any], dict[str, Any]]:
    tokenizer = load_tokenizer()
    if method == "logit_bias":
        bias, metadata = build_token_bias(prepared, tokenizer)
        extra_body: dict[str, Any] = {"logit_bias": bias}
    elif method == "grammar":
        grammar = build_gbnf_grammar(prepared.target_genes)
        extra_body = {"grammar": grammar}
        metadata = {
            "n_target_genes": len(prepared.target_genes),
            "grammar_chars": len(grammar),
            "method": "grammar",
        }
    else:
        raise ValueError(f"unknown constraint method: {method}")
    metadata["method"] = method
    return extra_body, metadata


def constrained_key(method: str, row_id: str, replicate: int) -> str:
    return f"{method}|{row_id}|r{replicate}"


def load_constrained_cache(method: str, path: Path | None = None) -> dict[str, BridgeResult]:
    path = path or (config.CONSTRAINED_DIR / f"stage1_{method}.jsonl")
    results: dict[str, BridgeResult] = {}
    if not path.exists():
        return results
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                result = BridgeResult(**obj)
                results[constrained_key(method, result.row_id, result.replicate)] = result
            except (KeyError, TypeError, json.JSONDecodeError):
                continue
    return results


def run_constrained_generation(
    prepared: PreparedData,
    rows: list[PilotRow],
    controls: ControlSet,
    method: str = "logit_bias",
    reps: int = config.BRIDGE_REPS,
    max_tokens: int = config.MAX_NEW_TOKENS,
    limit: int | None = None,
) -> list[BridgeResult]:
    config.CONSTRAINED_DIR.mkdir(parents=True, exist_ok=True)
    prompts = load_constrained_prompts(prepared, controls, rows)
    extra_body, metadata = build_constraints(prepared, method)
    (config.CONSTRAINED_DIR / f"constraints_{method}.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    cache_path = config.CONSTRAINED_DIR / f"stage1_{method}.jsonl"
    cache = load_constrained_cache(method, cache_path)
    pending = [
        (row, rep)
        for row in rows
        for rep in range(reps)
        if constrained_key(method, row.row_id, rep) not in cache
    ]
    if limit is not None:
        pending = pending[:limit]
    print(f"method={method} cached={len(cache)} pending={len(pending)} reps={reps}", flush=True)
    with (
        httpx.Client(timeout=httpx.Timeout(600.0, connect=10.0)) as client,
        cache_path.open("a", encoding="utf-8") as fh,
    ):
        for i, (row, rep) in enumerate(pending, start=1):
            result = generate_bridge_one(
                client,
                row,
                "C",
                rep,
                prompts[row.row_id],
                max_tokens=max_tokens,
                extra_body=extra_body,
            )
            fh.write(json.dumps(asdict(result)) + "\n")
            fh.flush()
            cache[constrained_key(method, row.row_id, rep)] = result
            print(
                f"[{i}/{len(pending)}] {row.row_id} r{rep}: "
                f"{result.completion_tokens} tok in {result.latency_s:.1f}s",
                flush=True,
            )
    return [cache[k] for k in sorted(cache) if _matches(k, rows, method, reps)]


def _matches(key: str, rows: list[PilotRow], method: str, reps: int) -> bool:
    parts = key.split("|")
    if len(parts) != 3:
        return False
    key_method, row_id, rep_text = parts
    return (
        key_method == method
        and row_id in {r.row_id for r in rows}
        and rep_text.startswith("r")
        and int(rep_text[1:]) < reps
    )


def _row_metric(
    responses: list[dict[str, Any]], view: str, metric: str, count_key: str | None = None
) -> dict[str, float]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for response in responses:
        grouped.setdefault(str(response["row_id"]), []).append(response)
    out: dict[str, float] = {}
    for row_id, reps in grouped.items():
        values = []
        weights = []
        for response in reps:
            value = response[view][metric]
            if value is None:
                continue
            values.append(float(value))
            weights.append(float(response[view][count_key]) if count_key else 1.0)
        if values:
            out[row_id] = float(np.average(values, weights=weights))
    return out


def _paired(
    constrained: list[dict[str, Any]],
    unconstrained: list[dict[str, Any]],
    view: str,
    metric: str,
    count_key: str | None = None,
) -> dict[str, Any]:
    a = _row_metric(constrained, view, metric, count_key)
    b = _row_metric(unconstrained, view, metric, count_key)
    common = sorted(set(a) & set(b))
    diffs = np.array([a[r] - b[r] for r in common], dtype=np.float64)
    return {
        "estimate": float(diffs.mean()) if len(diffs) else None,
        "ci95": _bootstrap(diffs) if len(diffs) else [None, None, None],
        "n_rows": len(diffs),
    }


def fixed_criteria(variant: dict[str, Any]) -> dict[str, Any]:
    is_de = variant["residual"]["sign_concordance_is_de"]
    topk = variant["residual"]["topk_enrichment_100"]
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
        "fixed_k100_topk_enrichment": {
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


def score_constrained(
    prepared: PreparedData,
    rows: list[PilotRow],
    results: list[BridgeResult],
    method: str = "logit_bias",
    output_path: Path | None = None,
) -> dict[str, Any]:
    output_path = output_path or (config.CONSTRAINED_DIR / "signal_metrics.json")
    summary = score_bridge(
        prepared,
        rows,
        results,
        output_path=output_path,
        compact_path=config.CONSTRAINED_DIR / "signal_metrics_compact.json",
    )
    variant = summary["variants"]["C"]
    criteria = fixed_criteria(variant)
    unconstrained_path = config.BRIDGE_DIR / "signal_metrics.json"
    comparisons: dict[str, Any] = {}
    if unconstrained_path.exists():
        unconstrained = json.loads(unconstrained_path.read_text(encoding="utf-8"))
        unconstrained_c = [r for r in unconstrained.get("per_response", []) if r["variant"] == "C"]
        comparisons = {
            "constrained_minus_unconstrained": {
                "residual_is_de_sign": _paired(
                    summary["per_response"],
                    unconstrained_c,
                    "residual",
                    "sign_concordance_is_de",
                    "n_sign_is_de",
                ),
                "fixed_k100_topk": _paired(
                    summary["per_response"],
                    unconstrained_c,
                    "residual",
                    "topk_enrichment_100",
                ),
                "target_genes": {
                    "constrained_mean": variant["coverage"]["mean_target_genes"],
                    "unconstrained_mean": unconstrained["variants"]["C"]["coverage"][
                        "mean_target_genes"
                    ],
                },
            }
        }
    payload = {
        "method": method,
        "criteria": criteria,
        "comparisons": comparisons,
    }
    (config.CONSTRAINED_DIR / "criteria.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    summary["fixed_criteria"] = criteria
    summary["comparisons_to_unconstrained"] = comparisons
    output_path.write_text(json.dumps(_json_safe(summary), indent=2) + "\n", encoding="utf-8")
    compact = dict(summary)
    compact.pop("per_response", None)
    (config.CONSTRAINED_DIR / "signal_metrics_compact.json").write_text(
        json.dumps(_json_safe(compact), indent=2) + "\n", encoding="utf-8"
    )
    return summary


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def run_constrained_decoder(
    prepared: PreparedData,
    rows: list[PilotRow],
    results: list[BridgeResult],
    controls: ControlSet,
    method: str = "logit_bias",
) -> dict[str, Any]:
    summary = run_bridge_decoder(
        prepared,
        rows,
        results,
        "C",
        controls,
        output_path=config.CONSTRAINED_DIR / "decoder_metrics.json",
    )
    criteria_payload = json.loads(
        (config.CONSTRAINED_DIR / "criteria.json").read_text(encoding="utf-8")
    )
    criteria = dict(criteria_payload["criteria"])
    criteria["decoder_MRRMSE_improvement"] = summary["criteria_decoder"]
    verdict = "GO" if all(c["pass"] for c in criteria.values()) else "NO-GO"
    payload = {"verdict": verdict, "method": method, "criteria": criteria}
    (config.CONSTRAINED_DIR / "criteria_all.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    summary["fixed_criteria"] = payload
    (config.CONSTRAINED_DIR / "decoder_metrics.json").write_text(
        json.dumps(_json_safe(summary), indent=2) + "\n", encoding="utf-8"
    )
    return summary


def finalize_constrained(method: str = "logit_bias") -> dict[str, Any]:
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    criteria = json.loads(
        (config.CONSTRAINED_DIR / "criteria_all.json").read_text(encoding="utf-8")
    )
    signal = json.loads(
        (config.CONSTRAINED_DIR / "signal_metrics_compact.json").read_text(encoding="utf-8")
    )
    decoder = json.loads(
        (config.CONSTRAINED_DIR / "decoder_metrics.json").read_text(encoding="utf-8")
    )
    payload = {
        "verdict": criteria["verdict"],
        "method": method,
        "criteria": criteria["criteria"],
        "signal": signal,
        "decoder": decoder,
    }
    (config.REPORT_DIR / "constrained_metrics.json").write_text(
        json.dumps(_json_safe(payload), indent=2) + "\n", encoding="utf-8"
    )
    shutil.copyfile(
        config.BRIDGE_DIR / "bridge_rows.csv", config.REPORT_DIR / "constrained_rows.csv"
    )
    shutil.copyfile(
        config.CONSTRAINED_DIR / "signal_metrics_compact.json",
        config.REPORT_DIR / "constrained_signal_metrics.json",
    )
    shutil.copyfile(
        config.CONSTRAINED_DIR / "decoder_metrics.json",
        config.REPORT_DIR / "constrained_decoder_metrics.json",
    )
    shutil.copyfile(
        config.CONSTRAINED_DIR / f"constraints_{method}.json",
        config.REPORT_DIR / "constrained_tokenization.json",
    )
    cache = load_constrained_cache(method)
    compact = [
        {
            "method": method,
            "replicate": r.replicate,
            "row_id": r.row_id,
            "split": r.split,
            "cell_type": r.cell_type,
            "sm_name": r.sm_name,
            "prompt_tokens": r.prompt_tokens,
            "completion_tokens": r.completion_tokens,
            "latency_s": r.latency_s,
            "finish_reason": r.finish_reason,
            "response_text": r.response_text,
        }
        for r in sorted(cache.values(), key=lambda x: (x.row_id, x.replicate))
    ]
    (config.REPORT_DIR / "constrained_stage1_responses.json").write_text(
        json.dumps(compact, indent=2) + "\n", encoding="utf-8"
    )
    return payload
