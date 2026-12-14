from __future__ import annotations

import numpy as np
import pandas as pd

from cellgemma_openproblems import config
from cellgemma_openproblems.data import map_gene_values
from cellgemma_openproblems.pilot import select_pilot_rows


def test_map_gene_values_uppercases_and_zeros_missing() -> None:
    values = np.array([1.0, 2.0, 3.0])
    out = map_gene_values(values, ["a", "B", "c"], ["A", "B", "MISSING", "C"])
    np.testing.assert_allclose(out, [1.0, 2.0, 0.0, 3.0])


def _synthetic_obs() -> pd.DataFrame:
    rows = []
    for split, cell_types, n in (
        ("train", config.CELL_TYPES, 8),
        ("public_test", ("B cells", "Myeloid cells"), 8),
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
    return pd.DataFrame(rows)


def test_select_pilot_rows_is_deterministic_and_balanced() -> None:
    obs = _synthetic_obs()
    dose = {name: 1.0 for name in obs["sm_name"]}
    first = select_pilot_rows(obs, dose)
    second = select_pilot_rows(obs, dose)
    assert first == second
    assert len(first) == config.N_TRAIN_PILOT + config.N_PUBLIC_PILOT
    counts = pd.DataFrame([r.__dict__ for r in first]).groupby(["split", "cell_type"]).size()
    for cell_type in config.CELL_TYPES:
        assert counts[("train", cell_type)] == config.N_PER_CELL_TYPE_TRAIN
    for cell_type in ("B cells", "Myeloid cells"):
        assert counts[("public_test", cell_type)] == config.N_PER_CELL_TYPE_PUBLIC
