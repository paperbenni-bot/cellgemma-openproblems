"""Pure prompt-building and output-parsing helpers.

These mirror the official CellGemma inference script
(``/home/bioarmbox/models/cellgemma/run_inference.py``) but intentionally avoid
importing torch or the model weights.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

PROMPT_INSTRUCTION = (
    "Examine how the single-cell sample, captured in 'Source:', responds"
    " transcriptionally to the perturbation under the stated experimental"
    " conditions. You are given the dataset-wide average prediction in 'Mean"
    " Global prediction:' and you need to predict the residual from that mean"
    " to the true final expression."
)


def build_source_sentence(expr: np.ndarray, gene_names: Sequence[str], top_k: int = 1000) -> str:
    """Return the top-k positive genes ordered by expression, as space-joined text."""
    ranked = [gene_names[i] for i in np.argsort(expr)[::-1] if expr[i] > 0]
    return " ".join(ranked[:top_k])


def build_perturbation_text(drug_name: str, smiles: str, concentration_um: float) -> str:
    return f"Drug name: {drug_name}\nDrug SMILES: {smiles}\nConcentration: {concentration_um:g} uM"


def build_prompt(
    perturbation_text: str,
    gene_names: Sequence[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    top_k: int = 1000,
) -> str:
    return (
        f"{PROMPT_INSTRUCTION}\n\n"
        f"{perturbation_text}\n\n"
        f"Source: {build_source_sentence(ctrl_expr, gene_names, top_k)}\n\n"
        f"Mean Global prediction: {build_source_sentence(baseline, gene_names, top_k)}\n"
        "Target: "
    )


def format_prompt_for_model(prompt: str) -> str:
    """Raw ChatML-style prompt for llama.cpp; BOS is added by the server."""
    return f"<|turn>user\n{prompt}<turn|>\n<|turn>model\n"


def parse_output_sentence(
    sentence: str, gene_to_idx: Mapping[str, int]
) -> tuple[list[str], list[str]]:
    """Parse ranked ``+GENE`` / ``-GENE`` tokens, keeping first occurrence.

    Sign conflicts and unknown genes are dropped, matching the official parser.
    """
    tokens = sentence.split()
    up: list[str] = []
    down: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        if len(token) < 2 or token[0] not in "+-":
            continue
        gene = token[1:].upper()
        if gene not in gene_to_idx or gene in seen:
            continue
        seen.add(gene)
        (up if token[0] == "+" else down).append(gene)
    return up, down
