from __future__ import annotations

import numpy as np
import pandas as pd

from cellgemma_openproblems.data import PreparedData
from cellgemma_openproblems.pilot import PilotRow
from cellgemma_openproblems.sparse_eval import parse_ordered_calls, score_response_text


def _prepared() -> PreparedData:
    genes = ["G1", "G2", "G3", "G4"]
    cts = ["B cells", "Myeloid cells", "NK cells", "T cells"]
    obs = pd.DataFrame(
        {
            "split": ["train", "public_test"],
            "control": [False, False],
            "cell_type": ["B cells", "B cells"],
            "sm_name": ["drug", "drug"],
        }
    )
    target = np.array([[0.0, 0.0, 0.0, 0.0], [2.0, -2.0, -1.0, 0.0]], dtype=np.float32)
    is_de = np.array([[False, False, False, False], [True, True, True, False]])
    zeros = {c: np.zeros(4) for c in cts}
    return PreparedData(
        genes,
        genes,
        cts,
        zeros,
        zeros,
        np.zeros(4),
        zeros,
        np.zeros(4),
        np.zeros(4),
        np.zeros(4),
        obs,
        target,
        np.zeros((2, 4), dtype=np.float32),
        is_de,
        {},
    )


def test_parse_ordered_calls_first_occurrence() -> None:
    calls, raw = parse_ordered_calls("+G1 -G2 +G1 +ZZZ -G2", {"G1": 0, "G2": 1})
    assert raw == 5
    assert calls == [("G1", 1), ("G2", -1)]


def test_score_response_text_directional_metrics() -> None:
    prepared = _prepared()
    row = PilotRow(1, "public_test-1", "public_test", "B cells", "drug", "CCO", 1.0)
    result = score_response_text(row, "+G1 -G2 +G3 -G4", prepared)
    assert result["n_target_calls"] == 4
    # P+ = {G1}, P- = {G2, G3}; hits: +G1 and -G2 are directional; +G3 wrong sign; -G4 not is_de.
    assert result["precision_64"] == 2 / 64
    assert result["recall_64"] == 2 / 3
    assert result["sign_concordance_is_de_residual"] == 2 / 3
    assert result["n_pos_total"] == 3


def test_baseline_predictions_have_fixed_budget_and_abstain() -> None:
    from cellgemma_openproblems.sparse_eval import baseline_predictions, baseline_scores

    prepared = _prepared()
    row = PilotRow(1, "public_test-1", "public_test", "B cells", "drug", "CCO", 1.0)
    b = baseline_scores(prepared)
    preds = baseline_predictions(prepared, row, b)
    assert set(preds) == {
        "global_gene_prior",
        "mean_across_compounds",
        "mean_across_cell_types",
        "combined_prior",
        "global_residual_abstain",
    }
    for name in (
        "global_gene_prior",
        "mean_across_compounds",
        "mean_across_cell_types",
        "combined_prior",
    ):
        up, down, _ = preds[name]
        assert len(up) == 4 and len(down) == 4
    up, down, _ = preds["global_residual_abstain"]
    assert up == [] and down == []
