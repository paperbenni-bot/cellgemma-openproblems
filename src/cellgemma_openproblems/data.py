"""Data preparation for the CellGemma x OpenProblems pilot.

The OpenProblems target is ``clipped_sign_log10_pval`` (signed significance,
not expression).  CellGemma Stage 1 expects a control expression profile and a
"mean global prediction" expression profile.  We therefore build a deliberately
approximate expression-space control from DMSO pseudobulk and a mean-logFC
baseline from the training split.  The approximation is documented in the
README and the pilot report.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from cellgemma_openproblems import config


@dataclass(frozen=True)
class PreparedData:
    target_genes: list[str]
    vocab_genes: list[str]
    cell_types: list[str]
    control_target: dict[str, np.ndarray]
    control_vocab: dict[str, np.ndarray]
    mean_logfc_target: np.ndarray
    baseline_vocab: dict[str, np.ndarray]
    mean_target_train: np.ndarray
    mean_abs_target_train: np.ndarray
    is_de_freq_train: np.ndarray
    obs: pd.DataFrame
    target: np.ndarray
    logfc: np.ndarray
    is_de: np.ndarray
    dose_map: dict[str, float]


def load_gene_vocab(path: Path | None = None) -> list[str]:
    path = path or config.CONTROLS_SAMPLE_PATH
    with path.open(encoding="utf-8") as fh:
        controls = json.load(fh)
    genes = [str(g).upper() for g in controls["tahoe"]["genes"]]
    if len(genes) != 19_720 or len(set(genes)) != len(genes):
        raise ValueError(f"unexpected CellGemma tahoe vocabulary: {len(genes)} genes")
    return genes


def map_gene_values(
    values: np.ndarray, source_genes: list[str], target_genes: list[str]
) -> np.ndarray:
    """Map a vector into ``target_genes`` by uppercase symbol; missing genes become 0."""
    source = {g.upper(): i for i, g in enumerate(source_genes)}
    out = np.zeros(len(target_genes), dtype=np.float64)
    for j, gene in enumerate(target_genes):
        idx = source.get(gene.upper())
        if idx is not None:
            out[j] = values[idx]
    return out


def _normalise_dmso_controls(
    pseudobulk: ad.AnnData,
) -> tuple[list[str], dict[str, np.ndarray]]:
    obs = cast(pd.DataFrame, pseudobulk.obs)
    mask = (obs["sm_name"] == config.DMSO_NAME) & obs["control"].astype(bool)
    if int(mask.sum()) != 288:
        raise ValueError(f"expected 288 DMSO control rows, got {int(mask.sum())}")

    x = pseudobulk[mask.to_numpy()].X
    if not sparse.issparse(x):
        x = sparse.csr_matrix(x)
    x = x.tocsr().astype(np.float64)
    totals = np.asarray(x.sum(axis=1)).ravel()
    if np.any(totals <= 0):
        raise ValueError("DMSO control sample with zero total counts")
    x = sparse.diags(10_000.0 / totals) @ x
    x = x.tocsr()
    x.data = np.log1p(x.data)

    mapped = obs.loc[mask, "cell_type"].map(config.CELL_TYPE_MAP)
    if mapped.isna().any():
        raise ValueError(
            f"unmapped pseudobulk cell types: {sorted(obs.loc[mask, 'cell_type'].unique())}"
        )

    genes = [str(g).upper() for g in pseudobulk.var_names]
    controls: dict[str, np.ndarray] = {}
    for cell_type in config.CELL_TYPES:
        rows = (mapped == cell_type).to_numpy()
        if not rows.any():
            raise ValueError(f"no DMSO controls for {cell_type}")
        controls[cell_type] = np.asarray(x[rows].mean(axis=0)).ravel().astype(np.float64)
    return genes, controls


def _dose_map(pseudobulk: ad.AnnData) -> dict[str, float]:
    obs = cast(pd.DataFrame, pseudobulk.obs)
    pairs = obs[["sm_name", "dose_uM"]].dropna().drop_duplicates()
    duplicates = pairs.groupby("sm_name").size()
    if (duplicates > 1).any():
        bad = duplicates[duplicates > 1].index.tolist()
        raise ValueError(f"multiple doses for compounds: {bad}")
    return {str(k): float(v) for k, v in zip(pairs["sm_name"], pairs["dose_uM"], strict=True)}


def prepare_all(data_dir: Path | None = None) -> PreparedData:
    data_dir = data_dir or config.DATA_DIR
    config.PREPARED_DIR.mkdir(parents=True, exist_ok=True)

    vocab_genes = load_gene_vocab()

    de_train = ad.read_h5ad(data_dir / "de_train.h5ad")
    target_genes = [str(g).upper() for g in de_train.var_names]
    if len(target_genes) != config.TARGET_GENE_COUNT:
        raise ValueError(f"unexpected target gene count: {len(target_genes)}")

    obs = cast(pd.DataFrame, de_train.obs).copy().reset_index(drop=True)
    obs["row_index"] = np.arange(len(obs), dtype=int)
    target = np.asarray(de_train.layers[config.TARGET_LAYER], dtype=np.float32)
    logfc = np.asarray(de_train.layers[config.LOGFC_LAYER], dtype=np.float32)
    is_de = np.asarray(de_train.layers["is_de"], dtype=bool)

    train_mask = (obs["split"] == "train").to_numpy() & ~obs["control"].astype(bool).to_numpy()
    if int(train_mask.sum()) != 298:
        raise ValueError(f"expected 298 train perturbations, got {int(train_mask.sum())}")

    mean_logfc_target = logfc[train_mask].mean(axis=0).astype(np.float64)
    mean_target_train = target[train_mask].mean(axis=0).astype(np.float64)
    mean_abs_target_train = np.abs(target[train_mask]).mean(axis=0).astype(np.float64)
    is_de_freq_train = is_de[train_mask].mean(axis=0).astype(np.float64)

    pseudobulk = ad.read_h5ad(data_dir / "pseudobulk.h5ad")
    pb_genes, controls_full = _normalise_dmso_controls(pseudobulk)
    dose_map = _dose_map(pseudobulk)

    control_target: dict[str, np.ndarray] = {}
    control_vocab: dict[str, np.ndarray] = {}
    baseline_vocab: dict[str, np.ndarray] = {}
    mean_logfc_vocab = map_gene_values(mean_logfc_target, target_genes, vocab_genes)
    for cell_type in config.CELL_TYPES:
        control_target[cell_type] = map_gene_values(
            controls_full[cell_type], pb_genes, target_genes
        )
        control_vocab[cell_type] = map_gene_values(controls_full[cell_type], pb_genes, vocab_genes)
        baseline_vocab[cell_type] = np.maximum(0.0, control_vocab[cell_type] + mean_logfc_vocab)

    np.savez_compressed(
        config.PREPARED_DIR / "arrays.npz",
        control_target=np.stack([control_target[c] for c in config.CELL_TYPES]),
        control_vocab=np.stack([control_vocab[c] for c in config.CELL_TYPES]),
        baseline_vocab=np.stack([baseline_vocab[c] for c in config.CELL_TYPES]),
        mean_logfc_target=mean_logfc_target,
        mean_logfc_vocab=mean_logfc_vocab,
        mean_target_train=mean_target_train,
        mean_abs_target_train=mean_abs_target_train,
        is_de_freq_train=is_de_freq_train,
        target=target,
        logfc=logfc,
        is_de=is_de.astype(np.uint8),
    )
    (config.PREPARED_DIR / "genes.json").write_text(
        json.dumps(
            {
                "target_genes": target_genes,
                "vocab_genes": vocab_genes,
                "cell_types": list(config.CELL_TYPES),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    obs.to_csv(config.PREPARED_DIR / "de_train_obs.csv", index=False)
    pd.DataFrame({"sm_name": list(dose_map), "dose_uM": list(dose_map.values())}).to_csv(
        config.PREPARED_DIR / "dose_map.csv", index=False
    )

    summary = {
        "n_rows": len(obs),
        "n_genes": len(target_genes),
        "n_vocab_genes": len(vocab_genes),
        "n_train_perturbations": int(train_mask.sum()),
        "n_target_genes_in_vocab": int(sum(g in set(vocab_genes) for g in target_genes)),
        "n_dmso_controls": 288,
        "mean_logfc_target_stats": {
            "mean": float(mean_logfc_target.mean()),
            "std": float(mean_logfc_target.std()),
        },
        "mean_target_train_stats": {
            "mean": float(mean_target_train.mean()),
            "std": float(mean_target_train.std()),
        },
        "cell_type_control_positive_genes": {
            c: int((control_vocab[c] > 0).sum()) for c in config.CELL_TYPES
        },
    }
    (config.PREPARED_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return load_prepared()


def load_prepared(prepared_dir: Path | None = None) -> PreparedData:
    prepared_dir = prepared_dir or config.PREPARED_DIR
    arrays = np.load(prepared_dir / "arrays.npz")
    genes = json.loads((prepared_dir / "genes.json").read_text(encoding="utf-8"))
    cell_types = list(genes["cell_types"])
    obs = pd.read_csv(prepared_dir / "de_train_obs.csv")
    dose_df = pd.read_csv(prepared_dir / "dose_map.csv")
    dose_map = {
        str(k): float(v) for k, v in zip(dose_df["sm_name"], dose_df["dose_uM"], strict=True)
    }
    control_target = {
        c: arrays["control_target"][i].astype(np.float64) for i, c in enumerate(cell_types)
    }
    control_vocab = {
        c: arrays["control_vocab"][i].astype(np.float64) for i, c in enumerate(cell_types)
    }
    baseline_vocab = {
        c: arrays["baseline_vocab"][i].astype(np.float64) for i, c in enumerate(cell_types)
    }
    return PreparedData(
        target_genes=list(genes["target_genes"]),
        vocab_genes=list(genes["vocab_genes"]),
        cell_types=cell_types,
        control_target=control_target,
        control_vocab=control_vocab,
        mean_logfc_target=arrays["mean_logfc_target"].astype(np.float64),
        baseline_vocab=baseline_vocab,
        mean_target_train=arrays["mean_target_train"].astype(np.float64),
        mean_abs_target_train=arrays["mean_abs_target_train"].astype(np.float64),
        is_de_freq_train=arrays["is_de_freq_train"].astype(np.float64),
        obs=obs,
        target=arrays["target"].astype(np.float32),
        logfc=arrays["logfc"].astype(np.float32),
        is_de=arrays["is_de"].astype(bool),
        dose_map=dose_map,
    )
