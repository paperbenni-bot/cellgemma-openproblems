"""Paths, constants, and environment configuration for the pilot."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("OPENPROBLEMS_DATA", "/home/bioarmbox/stuff/openproblems-data"))
CELLGEMMA_WEIGHTS = Path(
    os.environ.get("CELLGEMMA_WEIGHTS", "/home/bioarmbox/models/cellgemma/weights")
)
ARTIFACT_DIR = Path(os.environ.get("CELLGEMMA_ARTIFACTS", REPO_ROOT / "artifacts"))
REPORT_DIR = Path(os.environ.get("CELLGEMMA_REPORTS", REPO_ROOT / "reports"))

DE_TRAIN_PATH = DATA_DIR / "de_train.h5ad"
DE_TEST_PATH = DATA_DIR / "de_test.h5ad"
PSEUDOBULK_PATH = DATA_DIR / "pseudobulk.h5ad"
SC_COUNTS_PATH = DATA_DIR / "sc_counts_reannotated_with_counts.h5ad"
ID_MAP_PATH = DATA_DIR / "id_map.csv"
CONTROLS_SAMPLE_PATH = CELLGEMMA_WEIGHTS / "controls_sample.json"

BASE_URL = os.environ.get("CELLGEMMA_BASE_URL", "http://127.0.0.1:8081/v1")
MODEL = os.environ.get("CELLGEMMA_MODEL", "cellgemma/cellgemma-e4b")
API_KEY = os.environ.get("CELLGEMMA_API_KEY", "local")

TARGET_LAYER = "clipped_sign_log10_pval"
LOGFC_LAYER = "logFC"
TARGET_GENE_COUNT = 5317

CELL_TYPE_MAP: dict[str, str] = {
    "T cells": "T cells",
    "T cells CD4+": "T cells",
    "T cells CD8+": "T cells",
    "T regulatory cells": "T cells",
    "NK cells": "NK cells",
    "B cells": "B cells",
    "Myeloid cells": "Myeloid cells",
}
CELL_TYPES: tuple[str, ...] = ("B cells", "Myeloid cells", "NK cells", "T cells")

DMSO_NAME = "Dimethyl Sulfoxide"
DEFAULT_DOSE_UM = 1.0

SEED = 20261214
N_TRAIN_PILOT = 20
N_PUBLIC_PILOT = 10
N_PER_CELL_TYPE_TRAIN = 5
N_PER_CELL_TYPE_PUBLIC = 5

BRIDGE_SEED = SEED + 1
BRIDGE_VARIANTS: tuple[str, ...] = ("A", "B", "C")
BRIDGE_N_TRAIN_PER_CELL = 2
BRIDGE_N_PUBLIC_PER_CELL = 3
BRIDGE_REPS = 3
BRIDGE_AVERAGE_CELLS = 100

TOP_K_SOURCE_GENES = 1000
MAX_NEW_TOKENS = 128
TEMPERATURE = 0.7
TOP_P = 0.95
TOP_K = 64
STOP = ("<turn|>", "<eos>")

PREPARED_DIR = ARTIFACT_DIR / "prepared"
PILOT_DIR = ARTIFACT_DIR / "pilot"
BRIDGE_DIR = ARTIFACT_DIR / "bridge"
CONSTRAINED_DIR = ARTIFACT_DIR / "constrained"
SPARSE_DIR = ARTIFACT_DIR / "sparse_benchmark"
SPARSE_K_PER_SIGN = 32
SPARSE_K_TOTAL = 64
SPARSE_REPS = 3
SPARSE_METHODS: tuple[str, ...] = ("unconstrained_C", "constrained_C")
SPARSE_BOOTSTRAP_DRAWS = 5000

# Bifrost only forwards llama.cpp-native fields (grammar, logit_bias, ...)
# when this header is present.
BIFROST_PASSTHROUGH_HEADER = "x-bf-passthrough-extra-params"
CONSTRAINED_TARGET_BIAS = 50.0
CONSTRAINED_NON_TARGET_BIAS = -50.0
CONSTRAINED_FORMAT_BIAS = 50.0
