"""Second bridge-fix pilot: matched single-cell controls, variants, replicates.

Variants
--------
A: pseudobulk DMSO control average, log1p-CPM (first-pilot baseline)
B: one representative DMSO single cell per cell type (median library size)
C: mean of 20 DMSO single cells per cell type (IQR library sizes)

All variants are mapped to CellGemma's 19,720-gene vocabulary and to the 5,317
OpenProblems target genes.  The prompt baseline is kept identical across
variants: ``max(0, control + mean_logFC)``.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import anndata as ad
import httpx
import numpy as np
import pandas as pd
from scipy import sparse

from cellgemma_openproblems import config
from cellgemma_openproblems.data import PreparedData, load_prepared, map_gene_values
from cellgemma_openproblems.pilot import PilotRow
from cellgemma_openproblems.prompts import (
    build_perturbation_text,
    build_prompt,
    format_prompt_for_model,
)


@dataclass(frozen=True)
class ControlSet:
    control_vocab: dict[str, dict[str, np.ndarray]]
    control_target: dict[str, dict[str, np.ndarray]]
    baseline_vocab: dict[str, dict[str, np.ndarray]]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class BridgeResult:
    row_id: str
    row_index: int
    split: str
    cell_type: str
    sm_name: str
    variant: str
    replicate: int
    seed: int
    prompt_sha256: str
    prompt_chars: int
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    finish_reason: str
    response_text: str
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int
    timestamp: str


def _normalise_counts(x: sparse.spmatrix | np.ndarray) -> np.ndarray:
    """Row-wise log1p(CPM) for a small selected-cell matrix."""
    mat = sparse.csr_matrix(x).astype(np.float64)
    totals = np.asarray(mat.sum(axis=1)).ravel()
    if np.any(totals <= 0):
        raise ValueError("control cell with zero total counts")
    mat = sparse.diags(10_000.0 / totals) @ mat
    mat = mat.tocsr()
    mat.data = np.log1p(mat.data)
    return np.asarray(mat.todense(), dtype=np.float64)


def _counts_matrix(adata: ad.AnnData, indices: np.ndarray) -> Any:
    """Return raw counts for selected cells.

    The public sc_counts file stores raw counts in ``.raw.X`` rather than in a
    ``layers['counts']`` entry, so support both layouts.
    """
    subset = adata[indices]
    if "counts" in subset.layers:
        return subset.layers["counts"]
    if subset.raw is not None:
        return subset.raw.X
    raise ValueError("single-cell h5ad has neither layers['counts'] nor .raw.X")


def _counts_source(adata: ad.AnnData) -> str:
    if "counts" in adata.layers:
        return "layers/counts"
    if adata.raw is not None:
        return "raw.X"
    raise ValueError("single-cell h5ad has neither layers['counts'] nor .raw.X")


def _library_sizes(adata: ad.AnnData, indices: np.ndarray, batch_size: int = 512) -> np.ndarray:
    """Compute raw-count library sizes for selected cells from a backed h5ad."""
    totals = np.empty(len(indices), dtype=np.float64)
    for start in range(0, len(indices), batch_size):
        stop = min(start + batch_size, len(indices))
        chunk = _counts_matrix(adata, indices[start:stop])
        mat = sparse.csr_matrix(chunk).astype(np.float64)
        totals[start:stop] = np.asarray(mat.sum(axis=1)).ravel()
    return totals


def _select_sc_controls(
    adata: ad.AnnData,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    obs = cast(pd.DataFrame, adata.obs)
    for column in ("cell_type", "sm_name", "control"):
        if column not in obs:
            raise ValueError(f"single-cell obs is missing {column!r}")
    _counts_source(adata)

    control = obs["control"]
    if not pd.api.types.is_bool_dtype(control):
        control = control.astype(str).str.strip().str.lower().isin(("true", "1", "yes"))
    dmso = (
        obs["sm_name"]
        .astype(str)
        .str.strip()
        .isin((config.DMSO_NAME, "DMSO", "dimethyl sulfoxide"))
    )
    mask = dmso & control
    mapped = obs["cell_type"].map(config.CELL_TYPE_MAP)
    mask = mask & mapped.notna()
    candidate_indices = np.flatnonzero(mask.to_numpy())
    totals = _library_sizes(adata, candidate_indices)
    keep = totals > 0
    candidate_indices = candidate_indices[keep]
    totals = totals[keep]
    mapped = mapped.iloc[candidate_indices]

    selected: list[int] = []
    per_type: dict[str, Any] = {}
    for type_index, cell_type in enumerate(config.CELL_TYPES):
        type_mask = (mapped == cell_type).to_numpy()
        idx = candidate_indices[type_mask]
        sizes = totals[type_mask]
        if len(idx) == 0:
            raise ValueError(f"no single-cell DMSO controls for {cell_type}")
        median_size = float(np.median(sizes))
        representative = int(idx[np.argmin(np.abs(sizes - median_size))])
        q25, q75 = np.percentile(sizes, [25, 75])
        iqr_idx = idx[(sizes >= q25) & (sizes <= q75)]
        if len(iqr_idx) == 0:
            iqr_idx = idx
        n_take = min(config.BRIDGE_AVERAGE_CELLS, len(iqr_idx))
        rng_type = np.random.default_rng(config.BRIDGE_SEED + type_index)
        average_cells = rng_type.choice(iqr_idx, size=n_take, replace=False)
        selected.extend([representative, *average_cells.tolist()])
        per_type[cell_type] = {
            "n_dmso_cells": len(idx),
            "library_size_median": median_size,
            "library_size_q25": float(q25),
            "library_size_q75": float(q75),
            "representative_index": int(representative),
            "representative_cell_id": str(obs.index[representative]),
            "representative_donor": str(obs.loc[obs.index[representative], "donor_id"]),
            "representative_library_size": float(sizes[np.argmin(np.abs(sizes - median_size))]),
            "average_indices": average_cells.tolist(),
            "average_cell_ids": [str(obs.index[i]) for i in average_cells],
            "average_donors": [str(obs.loc[obs.index[i], "donor_id"]) for i in average_cells],
            "average_library_size_mean": float(np.mean(sizes[np.isin(idx, average_cells)])),
        }

    unique_selected = sorted(set(selected))
    return np.array(unique_selected, dtype=int), totals, per_type


def build_controls(prepared: PreparedData) -> ControlSet:
    config.BRIDGE_DIR.mkdir(parents=True, exist_ok=True)
    variant_control_vocab: dict[str, dict[str, np.ndarray]] = {
        "A": {c: prepared.control_vocab[c].copy() for c in config.CELL_TYPES}
    }
    variant_control_target: dict[str, dict[str, np.ndarray]] = {
        "A": {c: prepared.control_target[c].copy() for c in config.CELL_TYPES}
    }

    sc_path = config.SC_COUNTS_PATH
    if not sc_path.exists():
        raise FileNotFoundError(f"single-cell counts not found: {sc_path}")
    adata = ad.read_h5ad(sc_path, backed="r")
    selected_indices, totals, per_type = _select_sc_controls(adata)
    counts = _counts_matrix(adata, selected_indices)
    normalised = _normalise_counts(counts)
    index_position = {int(idx): pos for pos, idx in enumerate(selected_indices)}
    sc_genes = [str(g).upper() for g in adata.var_names]

    for cell_type in config.CELL_TYPES:
        info = per_type[cell_type]
        rep_pos = index_position[int(info["representative_index"])]
        rep_profile = normalised[rep_pos]
        avg_positions = [index_position[int(i)] for i in info["average_indices"]]
        avg_profile = normalised[avg_positions].mean(axis=0)
        variant_control_vocab.setdefault("B", {})[cell_type] = map_gene_values(
            rep_profile, sc_genes, prepared.vocab_genes
        )
        variant_control_vocab.setdefault("C", {})[cell_type] = map_gene_values(
            avg_profile, sc_genes, prepared.vocab_genes
        )
        variant_control_target.setdefault("B", {})[cell_type] = map_gene_values(
            rep_profile, sc_genes, prepared.target_genes
        )
        variant_control_target.setdefault("C", {})[cell_type] = map_gene_values(
            avg_profile, sc_genes, prepared.target_genes
        )

    mean_logfc_vocab = map_gene_values(
        prepared.mean_logfc_target, prepared.target_genes, prepared.vocab_genes
    )
    baseline_vocab: dict[str, dict[str, np.ndarray]] = {}
    for variant in config.BRIDGE_VARIANTS:
        baseline_vocab[variant] = {
            cell_type: np.maximum(0.0, variant_control_vocab[variant][cell_type] + mean_logfc_vocab)
            for cell_type in config.CELL_TYPES
        }

    top_overlap: dict[str, dict[str, int]] = {"B": {}, "C": {}}
    for variant in ("B", "C"):
        for cell_type in config.CELL_TYPES:
            top_a = set(
                np.argsort(variant_control_vocab["A"][cell_type])[::-1][: config.TOP_K_SOURCE_GENES]
            )
            top_v = set(
                np.argsort(variant_control_vocab[variant][cell_type])[::-1][
                    : config.TOP_K_SOURCE_GENES
                ]
            )
            top_overlap[variant][cell_type] = len(top_a & top_v)

    metadata = {
        "sc_path": str(sc_path),
        "counts_source": _counts_source(adata),
        "n_selected_cells": len(selected_indices),
        "variant_descriptions": {
            "A": "pseudobulk DMSO average, log1p-CPM (first pilot)",
            "B": "single representative DMSO cell near median library size, log1p-CPM",
            "C": f"mean of {config.BRIDGE_AVERAGE_CELLS} DMSO cells in IQR library sizes, log1p-CPM",
        },
        "per_cell_type": per_type,
        "source_top1000_overlap_with_A": top_overlap,
        "library_size_stats": {
            "min": float(totals.min()),
            "median": float(np.median(totals)),
            "max": float(totals.max()),
        },
        "n_dmso_cells_total": len(totals),
    }
    np.savez_compressed(
        config.BRIDGE_DIR / "controls.npz",
        control_vocab=np.stack(
            [
                np.stack([variant_control_vocab[v][c] for c in config.CELL_TYPES])
                for v in config.BRIDGE_VARIANTS
            ]
        ),
        control_target=np.stack(
            [
                np.stack([variant_control_target[v][c] for c in config.CELL_TYPES])
                for v in config.BRIDGE_VARIANTS
            ]
        ),
        baseline_vocab=np.stack(
            [
                np.stack([baseline_vocab[v][c] for c in config.CELL_TYPES])
                for v in config.BRIDGE_VARIANTS
            ]
        ),
    )
    (config.BRIDGE_DIR / "controls_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return load_controls()


def load_controls(path: Path | None = None) -> ControlSet:
    path = path or (config.BRIDGE_DIR / "controls.npz")
    arrays = np.load(path)
    metadata = json.loads(
        (config.BRIDGE_DIR / "controls_metadata.json").read_text(encoding="utf-8")
    )
    control_vocab = {
        variant: {
            cell_type: arrays["control_vocab"][i, j].astype(np.float64)
            for j, cell_type in enumerate(config.CELL_TYPES)
        }
        for i, variant in enumerate(config.BRIDGE_VARIANTS)
    }
    control_target = {
        variant: {
            cell_type: arrays["control_target"][i, j].astype(np.float64)
            for j, cell_type in enumerate(config.CELL_TYPES)
        }
        for i, variant in enumerate(config.BRIDGE_VARIANTS)
    }
    baseline_vocab = {
        variant: {
            cell_type: arrays["baseline_vocab"][i, j].astype(np.float64)
            for j, cell_type in enumerate(config.CELL_TYPES)
        }
        for i, variant in enumerate(config.BRIDGE_VARIANTS)
    }
    return ControlSet(control_vocab, control_target, baseline_vocab, metadata)


def select_bridge_rows(obs: pd.DataFrame, dose_map: dict[str, float]) -> list[PilotRow]:
    rng = np.random.default_rng(config.BRIDGE_SEED)
    selected: list[int] = []
    train = obs[obs["split"] == "train"]
    for cell_type in config.CELL_TYPES:
        candidates = train[train["cell_type"] == cell_type].index.to_numpy()
        if len(candidates) < config.BRIDGE_N_TRAIN_PER_CELL:
            raise ValueError(f"not enough train rows for {cell_type}")
        selected.extend(
            int(i)
            for i in rng.choice(candidates, size=config.BRIDGE_N_TRAIN_PER_CELL, replace=False)
        )
    public = obs[obs["split"] == "public_test"]
    for cell_type in ("B cells", "Myeloid cells"):
        candidates = public[public["cell_type"] == cell_type].index.to_numpy()
        if len(candidates) < config.BRIDGE_N_PUBLIC_PER_CELL:
            raise ValueError(f"not enough public rows for {cell_type}")
        selected.extend(
            int(i)
            for i in rng.choice(candidates, size=config.BRIDGE_N_PUBLIC_PER_CELL, replace=False)
        )
    split_order = {"train": 0, "public_test": 1}
    cell_order = {c: i for i, c in enumerate(config.CELL_TYPES)}
    rows = []
    for idx in selected:
        record = obs.loc[idx]
        rows.append(
            PilotRow(
                row_index=int(idx),
                row_id=f"{record['split']}-{int(idx)}",
                split=str(record["split"]),
                cell_type=str(record["cell_type"]),
                sm_name=str(record["sm_name"]),
                smiles=str(record["SMILES"]),
                dose_uM=float(dose_map.get(str(record["sm_name"]), config.DEFAULT_DOSE_UM)),
            )
        )
    rows.sort(key=lambda r: (split_order[r.split], cell_order[r.cell_type], r.sm_name))
    return rows


def write_bridge_rows(rows: list[PilotRow], path: Path | None = None) -> None:
    path = path or (config.BRIDGE_DIR / "bridge_rows.csv")
    config.BRIDGE_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([asdict(r) for r in rows]).to_csv(path, index=False)


def read_bridge_rows(path: Path | None = None) -> list[PilotRow]:
    path = path or (config.BRIDGE_DIR / "bridge_rows.csv")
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


def prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def build_bridge_prompts(
    prepared: PreparedData,
    controls: ControlSet,
    rows: list[PilotRow],
    output_path: Path | None = None,
) -> dict[tuple[str, str], str]:
    output_path = output_path or (config.BRIDGE_DIR / "prompts.jsonl")
    config.BRIDGE_DIR.mkdir(parents=True, exist_ok=True)
    prompts: dict[tuple[str, str], str] = {}
    with output_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            perturbation = build_perturbation_text(row.sm_name, row.smiles, row.dose_uM)
            for variant in config.BRIDGE_VARIANTS:
                prompt = build_prompt(
                    perturbation,
                    prepared.vocab_genes,
                    controls.control_vocab[variant][row.cell_type],
                    controls.baseline_vocab[variant][row.cell_type],
                    top_k=config.TOP_K_SOURCE_GENES,
                )
                digest = prompt_sha256(prompt)
                prompts[(row.row_id, variant)] = prompt
                fh.write(
                    json.dumps(
                        {
                            **asdict(row),
                            "variant": variant,
                            "prompt_sha256": digest,
                            "prompt_chars": len(prompt),
                            "prompt": prompt,
                        }
                    )
                    + "\n"
                )
    return prompts


def bridge_key(row_id: str, variant: str, replicate: int) -> str:
    return f"{variant}|{row_id}|r{replicate}"


def load_bridge_cache(path: Path | None = None) -> dict[str, BridgeResult]:
    path = path or (config.BRIDGE_DIR / "stage1_responses.jsonl")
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
                results[
                    bridge_key(str(obj["row_id"]), str(obj["variant"]), int(obj["replicate"]))
                ] = BridgeResult(**obj)
            except (KeyError, TypeError, json.JSONDecodeError, ValueError):
                continue
    return results


def _post_completion(
    client: httpx.Client,
    prompt: str,
    max_tokens: int,
    seed: int,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    body = {
        "model": config.MODEL,
        "prompt": format_prompt_for_model(prompt),
        "max_tokens": max_tokens,
        "temperature": config.TEMPERATURE,
        "top_p": config.TOP_P,
        "top_k": config.TOP_K,
        "stop": list(config.STOP),
        "stream": False,
        "seed": seed,
    }
    if extra_body:
        body.update(extra_body)
    response = client.post(
        f"{config.BASE_URL}/completions",
        json=body,
        headers={
            "Authorization": f"Bearer {config.API_KEY}",
            config.BIFROST_PASSTHROUGH_HEADER: "true",
        },
    )
    response.raise_for_status()
    payload = response.json()
    if not payload.get("choices"):
        raise RuntimeError(f"completion response without choices: {payload}")
    return payload


def generate_bridge_one(
    client: httpx.Client,
    row: PilotRow,
    variant: str,
    replicate: int,
    prompt: str,
    max_tokens: int = config.MAX_NEW_TOKENS,
    extra_body: dict[str, Any] | None = None,
) -> BridgeResult:
    seed = config.BRIDGE_SEED + row.row_index * 10 + replicate
    prompt_tokens = 0
    completion_tokens = 0
    finish_reason = ""
    text = ""
    start = time.monotonic()
    for attempt in range(3):
        try:
            payload = _post_completion(
                client, prompt, max_tokens=max_tokens, seed=seed, extra_body=extra_body
            )
            choice = payload["choices"][0]
            text = str(choice.get("text", "")).strip()
            finish_reason = str(choice.get("finish_reason", ""))
            usage = payload.get("usage", {})
            prompt_tokens = int(usage.get("prompt_tokens", 0))
            completion_tokens = int(usage.get("completion_tokens", 0))
            break
        except (httpx.HTTPError, RuntimeError, KeyError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2.0 * (attempt + 1))
    latency_s = time.monotonic() - start
    return BridgeResult(
        row_id=row.row_id,
        row_index=row.row_index,
        split=row.split,
        cell_type=row.cell_type,
        sm_name=row.sm_name,
        variant=variant,
        replicate=replicate,
        seed=seed,
        prompt_sha256=prompt_sha256(prompt),
        prompt_chars=len(prompt),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_s=round(latency_s, 2),
        finish_reason=finish_reason,
        response_text=text,
        max_tokens=max_tokens,
        temperature=config.TEMPERATURE,
        top_p=config.TOP_P,
        top_k=config.TOP_K,
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    )


def run_bridge_generation(
    prepared: PreparedData,
    rows: list[PilotRow],
    controls: ControlSet,
    reps: int = config.BRIDGE_REPS,
    variants: tuple[str, ...] = config.BRIDGE_VARIANTS,
    max_tokens: int = config.MAX_NEW_TOKENS,
    limit: int | None = None,
) -> list[BridgeResult]:
    config.BRIDGE_DIR.mkdir(parents=True, exist_ok=True)
    prompts = build_bridge_prompts(prepared, controls, rows)
    cache_path = config.BRIDGE_DIR / "stage1_responses.jsonl"
    cache = load_bridge_cache(cache_path)
    pending = [
        (row, variant, rep)
        for variant in variants
        for row in rows
        for rep in range(reps)
        if bridge_key(row.row_id, variant, rep) not in cache
    ]
    if limit is not None:
        pending = pending[:limit]
    print(
        f"cached={len(cache)} pending={len(pending)} variants={list(variants)} reps={reps}",
        flush=True,
    )
    with (
        httpx.Client(timeout=httpx.Timeout(300.0, connect=10.0)) as client,
        cache_path.open("a", encoding="utf-8") as fh,
    ):
        for i, (row, variant, rep) in enumerate(pending, start=1):
            prompt = prompts[(row.row_id, variant)]
            result = generate_bridge_one(client, row, variant, rep, prompt, max_tokens=max_tokens)
            fh.write(json.dumps(asdict(result)) + "\n")
            fh.flush()
            cache[bridge_key(row.row_id, variant, rep)] = result
            print(
                f"[{i}/{len(pending)}] {variant} {row.row_id} r{rep}: "
                f"{result.completion_tokens} tok in {result.latency_s:.1f}s",
                flush=True,
            )
    return [cache[k] for k in sorted(cache) if _matches(k, rows, variants, reps)]


def _matches(key: str, rows: list[PilotRow], variants: tuple[str, ...], reps: int) -> bool:
    parts = key.split("|")
    if len(parts) != 3:
        return False
    variant, row_id, rep_text = parts
    return (
        variant in variants
        and row_id in {r.row_id for r in rows}
        and rep_text.startswith("r")
        and int(rep_text[1:]) < reps
    )


def controls_summary(controls: ControlSet) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for variant in config.BRIDGE_VARIANTS:
        out[variant] = {
            "positive_genes": {
                c: int((controls.control_vocab[variant][c] > 0).sum()) for c in config.CELL_TYPES
            },
            "mean_expression": {
                c: float(controls.control_vocab[variant][c].mean()) for c in config.CELL_TYPES
            },
            "max_expression": {
                c: float(controls.control_vocab[variant][c].max()) for c in config.CELL_TYPES
            },
        }
    return out


def load_prepared_and_controls() -> tuple[PreparedData, ControlSet]:
    return load_prepared(), load_controls()
