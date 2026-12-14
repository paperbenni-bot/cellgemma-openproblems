"""Sequential Stage-1 generation through the local Bifrost/llama.cpp endpoint."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from cellgemma_openproblems import config
from cellgemma_openproblems.data import PreparedData
from cellgemma_openproblems.pilot import PilotRow, build_pilot_prompts
from cellgemma_openproblems.prompts import format_prompt_for_model


@dataclass(frozen=True)
class Stage1Result:
    row_id: str
    row_index: int
    split: str
    cell_type: str
    sm_name: str
    model: str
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


def _post_completion(
    client: httpx.Client,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
) -> dict[str, Any]:
    body = {
        "model": config.MODEL,
        "prompt": format_prompt_for_model(prompt),
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "stop": list(config.STOP),
        "stream": False,
    }
    headers = {
        "Authorization": f"Bearer {config.API_KEY}",
        config.BIFROST_PASSTHROUGH_HEADER: "true",
    }
    response = client.post(f"{config.BASE_URL}/completions", json=body, headers=headers)
    response.raise_for_status()
    payload = response.json()
    if not payload.get("choices"):
        raise RuntimeError(f"completion response without choices: {payload}")
    return payload


def generate_one(
    client: httpx.Client,
    row: PilotRow,
    prompt: str,
    max_tokens: int = config.MAX_NEW_TOKENS,
) -> Stage1Result:
    prompt_tokens = 0
    completion_tokens = 0
    finish_reason = ""
    text = ""
    last_error: Exception | None = None
    start = time.monotonic()
    for attempt in range(3):
        try:
            payload = _post_completion(
                client,
                prompt,
                max_tokens=max_tokens,
                temperature=config.TEMPERATURE,
                top_p=config.TOP_P,
                top_k=config.TOP_K,
            )
            choice = payload["choices"][0]
            text = str(choice.get("text", "")).strip()
            finish_reason = str(choice.get("finish_reason", ""))
            usage = payload.get("usage", {})
            prompt_tokens = int(usage.get("prompt_tokens", 0))
            completion_tokens = int(usage.get("completion_tokens", 0))
            last_error = None
            break
        except (httpx.HTTPError, RuntimeError, KeyError, ValueError) as exc:
            last_error = exc
            if attempt == 2:
                raise
            time.sleep(2.0 * (attempt + 1))
    latency_s = time.monotonic() - start
    if last_error is not None:
        raise last_error
    return Stage1Result(
        row_id=row.row_id,
        row_index=row.row_index,
        split=row.split,
        cell_type=row.cell_type,
        sm_name=row.sm_name,
        model=config.MODEL,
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


def load_cache(path: Path) -> dict[str, Stage1Result]:
    results: dict[str, Stage1Result] = {}
    if not path.exists():
        return results
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                results[str(json.loads(line)["row_id"])] = Stage1Result(**json.loads(line))
            except (KeyError, TypeError, json.JSONDecodeError):
                continue
    return results


def run_stage1(
    prepared: PreparedData,
    rows: list[PilotRow],
    max_tokens: int = config.MAX_NEW_TOKENS,
    limit: int | None = None,
    cache_path: Path | None = None,
) -> list[Stage1Result]:
    cache_path = cache_path or (config.PILOT_DIR / "stage1_responses.jsonl")
    config.PILOT_DIR.mkdir(parents=True, exist_ok=True)
    prompts = {str(r["row_id"]): str(r["prompt"]) for r in build_pilot_prompts(prepared, rows)}
    cache = load_cache(cache_path)
    pending = [r for r in rows if r.row_id not in cache]
    if limit is not None:
        pending = pending[:limit]
    print(f"cached={len(cache)} pending={len(pending)} max_tokens={max_tokens}", flush=True)

    with (
        httpx.Client(timeout=httpx.Timeout(300.0, connect=10.0)) as client,
        cache_path.open("a", encoding="utf-8") as fh,
    ):
        for i, row in enumerate(pending, start=1):
            result = generate_one(client, row, prompts[row.row_id], max_tokens=max_tokens)
            fh.write(json.dumps(asdict(result)) + "\n")
            fh.flush()
            cache[row.row_id] = result
            print(
                f"[{i}/{len(pending)}] {row.row_id} {row.split} {row.cell_type} "
                f"{row.sm_name}: {result.completion_tokens} tok in {result.latency_s:.1f}s "
                f"({result.completion_tokens / max(result.latency_s, 1e-9):.1f} tok/s)",
                flush=True,
            )
    return [cache[r.row_id] for r in rows if r.row_id in cache]
