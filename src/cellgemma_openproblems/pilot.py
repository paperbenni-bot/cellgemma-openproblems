"""Deterministic pilot row selection and prompt materialisation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from cellgemma_openproblems import config
from cellgemma_openproblems.data import PreparedData
from cellgemma_openproblems.prompts import build_perturbation_text, build_prompt


@dataclass(frozen=True)
class PilotRow:
    row_index: int
    row_id: str
    split: str
    cell_type: str
    sm_name: str
    smiles: str
    dose_uM: float


def select_pilot_rows(obs: pd.DataFrame, dose_map: dict[str, float]) -> list[PilotRow]:
    """Pick 5 train rows per cell type and 5 public-test rows for B and Myeloid cells."""
    rng = np.random.default_rng(config.SEED)
    selected: list[int] = []

    train = obs[obs["split"] == "train"]
    for cell_type in config.CELL_TYPES:
        candidates = train[train["cell_type"] == cell_type].index.to_numpy()
        if len(candidates) < config.N_PER_CELL_TYPE_TRAIN:
            raise ValueError(f"not enough train rows for {cell_type}: {len(candidates)}")
        chosen = rng.choice(candidates, size=config.N_PER_CELL_TYPE_TRAIN, replace=False)
        selected.extend(int(i) for i in chosen)

    public = obs[obs["split"] == "public_test"]
    for cell_type in ("B cells", "Myeloid cells"):
        candidates = public[public["cell_type"] == cell_type].index.to_numpy()
        if len(candidates) < config.N_PER_CELL_TYPE_PUBLIC:
            raise ValueError(f"not enough public_test rows for {cell_type}: {len(candidates)}")
        chosen = rng.choice(candidates, size=config.N_PER_CELL_TYPE_PUBLIC, replace=False)
        selected.extend(int(i) for i in chosen)

    if len(selected) != config.N_TRAIN_PILOT + config.N_PUBLIC_PILOT:
        raise AssertionError(f"unexpected pilot size: {len(selected)}")
    if len(set(selected)) != len(selected):
        raise AssertionError("duplicate pilot rows")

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


def write_pilot_rows(rows: list[PilotRow], path=None) -> None:
    path = path or (config.PILOT_DIR / "pilot_rows.csv")
    config.PILOT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([asdict(r) for r in rows]).to_csv(path, index=False)


def read_pilot_rows(path=None) -> list[PilotRow]:
    path = path or (config.PILOT_DIR / "pilot_rows.csv")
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


def build_pilot_prompts(
    prepared: PreparedData, rows: list[PilotRow], output_path=None
) -> list[dict[str, object]]:
    """Build and persist the exact Stage-1 prompts for every pilot row."""
    output_path = output_path or (config.PILOT_DIR / "prompts.jsonl")
    config.PILOT_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    with output_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            perturbation = build_perturbation_text(row.sm_name, row.smiles, row.dose_uM)
            prompt = build_prompt(
                perturbation,
                prepared.vocab_genes,
                prepared.control_vocab[row.cell_type],
                prepared.baseline_vocab[row.cell_type],
                top_k=config.TOP_K_SOURCE_GENES,
            )
            record = {
                **asdict(row),
                "perturbation_text": perturbation,
                "prompt_chars": len(prompt),
                "prompt": prompt,
            }
            records.append(record)
            fh.write(json.dumps(record) + "\n")
    return records
