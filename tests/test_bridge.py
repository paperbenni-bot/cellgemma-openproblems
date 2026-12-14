from __future__ import annotations

import json

import numpy as np
import pandas as pd

from cellgemma_openproblems import config
from cellgemma_openproblems.bridge import _normalise_counts, bridge_key, select_bridge_rows
from cellgemma_openproblems.bridge_signal import _bootstrap, _signal_criteria


def test_normalise_counts_is_log1p_cpm() -> None:
    x = np.array([[1.0, 3.0], [2.0, 2.0]])
    out = _normalise_counts(x)
    expected = np.log1p(np.array([[2500.0, 7500.0], [5000.0, 5000.0]]))
    np.testing.assert_allclose(out, expected)


def test_bridge_key_and_bootstrap() -> None:
    assert bridge_key("train-1", "B", 2) == "B|train-1|r2"
    ci = _bootstrap(np.array([1.0, 2.0, 3.0, 4.0]))
    assert len(ci) == 3
    assert ci[0] <= ci[1] <= ci[2]


def test_signal_criteria_pass_and_fail() -> None:
    good = {
        "residual": {
            "sign_concordance_is_de": {"estimate": 0.6, "ci95": [0.55, 0.6, 0.65]},
            "topk_enrichment": {"estimate": 1.8, "ci95": [1.2, 1.8, 2.4]},
        }
    }
    criteria = _signal_criteria(good)
    assert criteria["is_de_residual_sign"]["pass"]
    assert criteria["topk_enrichment"]["pass"]

    bad = {
        "residual": {
            "sign_concordance_is_de": {"estimate": 0.54, "ci95": [0.49, 0.54, 0.59]},
            "topk_enrichment": {"estimate": 1.2, "ci95": [0.8, 1.2, 1.7]},
        }
    }
    criteria = _signal_criteria(bad)
    assert not criteria["is_de_residual_sign"]["pass"]
    assert not criteria["topk_enrichment"]["pass"]


def test_select_bridge_rows_counts_and_determinism() -> None:
    rows = []
    for split, cell_types, n in (
        ("train", config.CELL_TYPES, 5),
        ("public_test", ("B cells", "Myeloid cells"), 5),
    ):
        for cell_type in cell_types:
            for i in range(n):
                rows.append(
                    {
                        "split": split,
                        "cell_type": cell_type,
                        "sm_name": f"drug-{split}-{cell_type}-{i}",
                        "SMILES": "CCO",
                    }
                )
    obs = pd.DataFrame(rows)
    dose = {name: 1.0 for name in obs["sm_name"]}
    first = select_bridge_rows(obs, dose)
    second = select_bridge_rows(obs, dose)
    assert first == second
    assert len(first) == 8 + 6
    counts = pd.DataFrame([r.__dict__ for r in first]).groupby(["split", "cell_type"]).size()
    for cell_type in config.CELL_TYPES:
        assert counts[("train", cell_type)] == config.BRIDGE_N_TRAIN_PER_CELL
    for cell_type in ("B cells", "Myeloid cells"):
        assert counts[("public_test", cell_type)] == config.BRIDGE_N_PUBLIC_PER_CELL


def test_select_sc_controls_with_synthetic_anndata() -> None:
    import anndata as ad
    from scipy import sparse

    from cellgemma_openproblems.bridge import _select_sc_controls

    obs = pd.DataFrame(
        {
            "cell_type": [
                "B cells",
                "B cells",
                "B cells",
                "Myeloid cells",
                "Myeloid cells",
                "Myeloid cells",
                "NK cells",
                "NK cells",
                "NK cells",
                "T cells CD4+",
                "T cells CD4+",
                "T cells CD4+",
            ],
            "sm_name": ["Dimethyl Sulfoxide"] * 12,
            "control": [True] * 12,
            "donor_id": ["d1", "d2", "d3"] * 4,
        }
    )
    counts = sparse.csr_matrix(np.arange(1, 12 * 8 + 1, dtype=float).reshape(12, 8))
    obs.index = [f"c{i}" for i in range(len(obs))]
    adata = ad.AnnData(
        X=counts.copy(), obs=obs, var=pd.DataFrame(index=[f"G{i}" for i in range(8)])
    )
    adata.layers["counts"] = counts.copy()
    indices, totals, per_type = _select_sc_controls(adata)
    assert len(indices) == 4  # representative is already in the 3-cell average here
    assert len(totals) == 12
    assert set(per_type) == set(config.CELL_TYPES)
    assert all(info["n_dmso_cells"] == 3 for info in per_type.values())


def test_passthrough_header_is_sent_with_native_fields() -> None:
    import httpx

    from cellgemma_openproblems.bridge import _post_completion

    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(request.headers)
        body = json.loads(request.content)
        assert body["logit_bias"]["1"] == 10.0
        return httpx.Response(200, json={"choices": [{"text": "+A"}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        payload = _post_completion(
            client, "prompt", max_tokens=8, seed=1, extra_body={"logit_bias": {"1": 10.0}}
        )
    assert payload["choices"][0]["text"] == "+A"
    assert seen[config.BIFROST_PASSTHROUGH_HEADER] == "true"


def test_stage1_passthrough_header_is_sent() -> None:
    import httpx

    from cellgemma_openproblems.stage1 import _post_completion as stage1_post

    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(request.headers)
        return httpx.Response(200, json={"choices": [{"text": "+A"}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        stage1_post(client, "prompt", max_tokens=8, temperature=0.7, top_p=0.95, top_k=64)
    assert seen[config.BIFROST_PASSTHROUGH_HEADER] == "true"
