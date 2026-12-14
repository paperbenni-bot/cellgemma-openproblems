from __future__ import annotations

from cellgemma_openproblems.constrained import build_gbnf_grammar, fixed_criteria


def test_gbnf_grammar_escapes_and_uses_valid_rule_names() -> None:
    grammar = build_gbnf_grammar(["A1", "B-2"])
    assert "genetoken" in grammar
    assert "gene_token" not in grammar
    assert '"A1"' in grammar and '"B-2"' in grammar


def test_fixed_criteria_pass_and_fail() -> None:
    good = {
        "residual": {
            "sign_concordance_is_de": {"estimate": 0.6, "ci95": [0.55, 0.6, 0.65]},
            "topk_enrichment_100": {"estimate": 1.8, "ci95": [1.2, 1.8, 2.4]},
        }
    }
    criteria = fixed_criteria(good)
    assert criteria["is_de_residual_sign"]["pass"]
    assert criteria["fixed_k100_topk_enrichment"]["pass"]

    bad = {
        "residual": {
            "sign_concordance_is_de": {"estimate": 0.56, "ci95": [0.49, 0.56, 0.63]},
            "topk_enrichment_100": {"estimate": 1.6, "ci95": [0.8, 1.6, 2.3]},
        }
    }
    criteria = fixed_criteria(bad)
    assert not criteria["is_de_residual_sign"]["pass"]
    assert not criteria["fixed_k100_topk_enrichment"]["pass"]
