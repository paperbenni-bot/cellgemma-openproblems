from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from cellgemma_openproblems.data import PreparedData
from cellgemma_openproblems.decoder import row_metrics
from cellgemma_openproblems.pilot import PilotRow
from cellgemma_openproblems.signal import score_row
from cellgemma_openproblems.stage1 import Stage1Result


def _prepared() -> PreparedData:
    return PreparedData(
        target_genes=["G1", "G2", "G3"],
        vocab_genes=["G1", "G2", "G3"],
        cell_types=list(("B cells", "Myeloid cells", "NK cells", "T cells")),
        control_target={
            c: np.zeros(3) for c in ("B cells", "Myeloid cells", "NK cells", "T cells")
        },
        control_vocab={c: np.zeros(3) for c in ("B cells", "Myeloid cells", "NK cells", "T cells")},
        mean_logfc_target=np.zeros(3),
        baseline_vocab={
            c: np.zeros(3) for c in ("B cells", "Myeloid cells", "NK cells", "T cells")
        },
        mean_target_train=np.zeros(3),
        mean_abs_target_train=np.zeros(3),
        is_de_freq_train=np.zeros(3),
        obs=pd.DataFrame(),
        target=np.array([[2.0, -2.0, 0.0]], dtype=np.float32),
        logfc=np.zeros((1, 3), dtype=np.float32),
        is_de=np.array([[True, True, False]]),
        dose_map={},
    )


def _result(text: str) -> Stage1Result:
    return Stage1Result(
        row_id="train-0",
        row_index=0,
        split="train",
        cell_type="B cells",
        sm_name="drug",
        model="m",
        prompt_chars=1,
        prompt_tokens=1,
        completion_tokens=1,
        latency_s=1.0,
        finish_reason="stop",
        response_text=text,
        max_tokens=128,
        temperature=0.7,
        top_p=0.95,
        top_k=64,
        timestamp="t",
    )


def test_signal_scoring_on_perfect_up_down_output() -> None:
    prepared = _prepared()
    row = PilotRow(0, "train-0", "train", "B cells", "drug", "CCO", 1.0)
    metrics = score_row(
        row,
        _result("+G1 -G2 +UNKNOWN"),
        prepared,
        {"G1": 0, "G2": 1, "G3": 2},
        {"G1": 0, "G2": 1, "G3": 2},
        gene_prior=np.array([0.5, -0.5, 0.0]),
    )
    assert metrics["n_parsed_target"] == 2
    assert metrics["n_sign_observations"] == 2
    assert metrics["frac_parsed_in_target"] == 1.0
    for view in ("raw", "residual"):
        assert metrics[view]["sign_concordance"] == 1.0
        assert metrics[view]["constant_up_concordance"] == 0.5
        assert metrics[view]["shuffled_p_value"] == 0.5
    assert metrics["raw"]["up_mean_target"] == 2.0
    assert metrics["raw"]["down_mean_target"] == -2.0
    assert metrics["residual"]["up_mean_target"] == 1.5
    assert metrics["residual"]["down_mean_target"] == -1.5


def test_row_metrics_perfect_prediction() -> None:
    target = np.array([-2.0, 0.0, 1.0, 3.0])
    metrics = row_metrics(target.copy(), target)
    assert metrics["rmse"] == 0.0
    assert metrics["mae"] == 0.0
    assert np.isclose(metrics["pearson"], 1.0)
    assert np.isclose(metrics["spearman"], 1.0)
    assert np.isclose(metrics["cosine"], 1.0)


def test_auroc_sanity() -> None:
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.0, 0.0, 1.0, 1.0])
    assert roc_auc_score(labels, scores) == 1.0
    assert stats.hypergeom.sf(0, 2, 1, 1) == 0.5
