from __future__ import annotations

import numpy as np

from cellgemma_openproblems.prompts import (
    PROMPT_INSTRUCTION,
    build_perturbation_text,
    build_prompt,
    build_source_sentence,
    format_prompt_for_model,
    parse_output_sentence,
)


def test_source_sentence_orders_positive_genes_and_honours_top_k() -> None:
    expr = np.array([0.0, 3.0, 5.0, 1.0, -2.0])
    genes = ["A", "B", "C", "D", "E"]
    assert build_source_sentence(expr, genes, top_k=2) == "C B"
    assert build_source_sentence(expr, genes, top_k=10) == "C B D"


def test_perturbation_and_prompt_shape() -> None:
    perturbation = build_perturbation_text("Drug X", "CCO", 1.0)
    assert perturbation == "Drug name: Drug X\nDrug SMILES: CCO\nConcentration: 1 uM"
    prompt = build_prompt(
        perturbation,
        ["A", "B"],
        np.array([1.0, 0.0]),
        np.array([2.0, 1.0]),
        top_k=10,
    )
    assert prompt.startswith(PROMPT_INSTRUCTION)
    assert "Source: A" in prompt
    assert "Mean Global prediction: A B" in prompt
    assert prompt.endswith("Target: ")


def test_format_prompt_for_model() -> None:
    assert format_prompt_for_model("hello") == "<|turn>user\nhello<turn|>\n<|turn>model\n"


def test_parse_drops_unknown_duplicates_and_conflicts() -> None:
    genes = {"A": 0, "B": 1}
    up, down = parse_output_sentence("+A -B +A +UNKNOWN -A +B", genes)
    assert up == ["A"]
    assert down == ["B"]  # first occurrence wins for both +B and -B
    assert parse_output_sentence("+a -b", {"A": 0, "B": 1}) == (["A"], ["B"])
