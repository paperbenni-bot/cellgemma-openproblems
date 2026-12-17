"""Full public-test sparse perturbation-direction benchmark.

This module owns row selection, prompt materialisation, resumable sequential
generation, and the scored derived benchmark.  The pre-registered metric
definitions are in ``reports/sparse_benchmark_spec.md``.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from cellgemma_openproblems import config
from cellgemma_openproblems.bridge import (
    BridgeResult,
    ControlSet,
    generate_bridge_one,
)
from cellgemma_openproblems.constrained import build_token_bias, load_tokenizer
from cellgemma_openproblems.data import PreparedData, load_prepared
from cellgemma_openproblems.pilot import PilotRow
from cellgemma_openproblems.prompts import build_perturbation_text, build_prompt


def select_public_rows(obs: pd.DataFrame) -> list[PilotRow]:
    public = obs[obs["split"] == "public_test"].copy()
    if len(public) != 96:
        raise ValueError(f"expected 96 public_test rows, got {len(public)}")
    public["_cell_order"] = public["cell_type"].map({c: i for i, c in enumerate(config.CELL_TYPES)})
    public = public.sort_values(["_cell_order", "sm_name", "row_index"], kind="mergesort")
    rows: list[PilotRow] = []
    for record in public.itertuples(index=False):
        rows.append(
            PilotRow(
                row_index=int(record.row_index),
                row_id=f"{record.split}-{int(record.row_index)}",
                split=str(record.split),
                cell_type=str(record.cell_type),
                sm_name=str(record.sm_name),
                smiles=str(record.SMILES),
                dose_uM=float(config.DEFAULT_DOSE_UM),  # filled from dose map below if needed
            )
        )
    return rows


def select_public_rows_with_dose(obs: pd.DataFrame, dose_map: dict[str, float]) -> list[PilotRow]:
    rows = select_public_rows(obs)
    return [
        PilotRow(
            row_index=r.row_index,
            row_id=r.row_id,
            split=r.split,
            cell_type=r.cell_type,
            sm_name=r.sm_name,
            smiles=r.smiles,
            dose_uM=float(dose_map.get(r.sm_name, config.DEFAULT_DOSE_UM)),
        )
        for r in rows
    ]


def write_rows(rows: list[PilotRow], path: Path | None = None) -> None:
    path = path or (config.SPARSE_DIR / "rows.csv")
    config.SPARSE_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([asdict(r) for r in rows]).to_csv(path, index=False)


def read_rows(path: Path | None = None) -> list[PilotRow]:
    path = path or (config.SPARSE_DIR / "rows.csv")
    df = pd.read_csv(path)
    return [
        PilotRow(
            row_index=int(r["row_index"]),
            row_id=str(r["row_id"]),
            split=str(r["split"]),
            cell_type=str(r["cell_type"]),
            sm_name=str(r["sm_name"]),
            smiles=str(r["smiles"]),
            dose_uM=float(r["dose_uM"]),
        )
        for _, r in df.iterrows()
    ]


def build_prompts(
    prepared: PreparedData,
    controls: ControlSet,
    rows: list[PilotRow],
    output_path: Path | None = None,
) -> dict[str, str]:
    output_path = output_path or (config.SPARSE_DIR / "prompts.jsonl")
    config.SPARSE_DIR.mkdir(parents=True, exist_ok=True)
    prompts: dict[str, str] = {}
    with output_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            perturbation = build_perturbation_text(row.sm_name, row.smiles, row.dose_uM)
            prompt = build_prompt(
                perturbation,
                prepared.vocab_genes,
                controls.control_vocab["C"][row.cell_type],
                controls.baseline_vocab["C"][row.cell_type],
                top_k=config.TOP_K_SOURCE_GENES,
            )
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


def method_cache_path(method: str, max_tokens: int = config.MAX_NEW_TOKENS) -> Path:
    suffix = "" if max_tokens == config.MAX_NEW_TOKENS else f"_{max_tokens}"
    return config.SPARSE_DIR / f"{method}{suffix}.jsonl"


def sparse_key(method: str, row_id: str, replicate: int) -> str:
    return f"{method}|{row_id}|r{replicate}"


def load_sparse_cache(
    method: str, max_tokens: int = config.MAX_NEW_TOKENS
) -> dict[str, BridgeResult]:
    path = method_cache_path(method, max_tokens)
    results: dict[str, BridgeResult] = {}
    if not path.exists():
        return results
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                result = BridgeResult(**json.loads(line))
                results[sparse_key(method, result.row_id, result.replicate)] = result
            except (KeyError, TypeError, json.JSONDecodeError):
                continue
    return results


def _constraint_bodies(methods: tuple[str, ...]) -> dict[str, dict[str, Any] | None]:
    bodies: dict[str, dict[str, Any] | None] = {}
    if any(m.startswith("constrained") for m in methods):
        prepared = load_prepared()
        tokenizer = load_tokenizer()
        bias, _ = build_token_bias(prepared, tokenizer)
        for method in methods:
            bodies[method] = {"logit_bias": bias} if method.startswith("constrained") else None
    else:
        for method in methods:
            bodies[method] = None
    return bodies


def run_sparse_generation(
    prepared: PreparedData,
    controls: ControlSet,
    rows: list[PilotRow],
    methods: tuple[str, ...] = config.SPARSE_METHODS,
    reps: int = config.SPARSE_REPS,
    max_tokens: int = config.MAX_NEW_TOKENS,
    limit: int | None = None,
) -> dict[str, int]:
    config.SPARSE_DIR.mkdir(parents=True, exist_ok=True)
    prompts = build_prompts(prepared, controls, rows)
    prompt_hashes = {
        row_id: hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        for row_id, prompt in prompts.items()
    }
    bodies = _constraint_bodies(methods)
    caches = {m: load_sparse_cache(m, max_tokens) for m in methods}
    pending: list[tuple[PilotRow, str, int]] = []
    for row in rows:
        for rep in range(reps):
            for method in methods:
                if sparse_key(method, row.row_id, rep) not in caches[method]:
                    pending.append((row, method, rep))
    if limit is not None:
        pending = pending[:limit]
    print(
        f"methods={list(methods)} cached={ {m: len(caches[m]) for m in methods} } "
        f"pending={len(pending)} reps={reps} max_tokens={max_tokens}",
        flush=True,
    )
    metadata = {
        "methods": list(methods),
        "reps": reps,
        "max_tokens": max_tokens,
        "n_rows": len(rows),
        "n_pending_at_start": len(pending),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (config.SPARSE_DIR / f"generation_metadata_{max_tokens}.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    with httpx.Client(timeout=httpx.Timeout(600.0, connect=10.0)) as client:
        handles = {m: method_cache_path(m, max_tokens).open("a", encoding="utf-8") for m in methods}
        try:
            for i, (row, method, rep) in enumerate(pending, start=1):
                prompt = prompts[row.row_id]
                result = generate_bridge_one(
                    client,
                    row,
                    "C",
                    rep,
                    prompt,
                    max_tokens=max_tokens,
                    extra_body=bodies[method],
                )
                if result.prompt_sha256 != prompt_hashes[row.row_id]:
                    raise RuntimeError(f"prompt hash mismatch for {row.row_id}")
                handles[method].write(json.dumps(asdict(result)) + "\n")
                handles[method].flush()
                caches[method][sparse_key(method, row.row_id, rep)] = result
                if i % 10 == 0 or i == len(pending):
                    print(
                        f"[{i}/{len(pending)}] {method} {row.row_id} r{rep} "
                        f"{result.completion_tokens} tok {result.latency_s:.1f}s",
                        flush=True,
                    )
        finally:
            for handle in handles.values():
                handle.close()
    return {m: len(caches[m]) for m in methods}


def load_method_results(
    rows: list[PilotRow],
    method: str,
    max_tokens: int = config.MAX_NEW_TOKENS,
) -> list[BridgeResult]:
    cache = load_sparse_cache(method, max_tokens)
    out: list[BridgeResult] = []
    for row in rows:
        for rep in range(config.SPARSE_REPS if max_tokens == config.MAX_NEW_TOKENS else 1):
            result = cache.get(sparse_key(method, row.row_id, rep))
            if result is None:
                raise ValueError(f"missing response for {method} {row.row_id} r{rep}")
            out.append(result)
    return out
