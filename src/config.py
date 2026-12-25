"""Konfigurasi pusat: membaca parameter deklaratif dari config.toml.

Model: PLS1 (tulang punggung linier) + XGBoost pada residual, dengan bobot per bin
skor kecemasan. Target `y_kontinu` adalah rata-rata 20 item kecemasan (skala 1-4).
"""
from __future__ import annotations

import tomllib
from pathlib import Path

# ---------- Path & loader ----------
ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.toml"

with CONFIG_PATH.open("rb") as _fh:
    CFG = tomllib.load(_fh)

_PATHS = CFG["paths"]
_MODEL = CFG["model"]
_FEATURES = CFG["features"]
_SYNTHETIC = CFG["synthetic"]
_DATASETS = CFG.get("datasets", {})

DATASET = str(CFG.get("dataset", "synthetic"))


def dataset_paths(name: str | None = None) -> dict[str, Path]:
    """Kembalikan path `raw` dan `out_dir` untuk dataset 'synthetic' atau 'real'."""
    key = DATASET if name is None else str(name)
    if key not in _DATASETS:
        valid = ", ".join(sorted(_DATASETS))
        raise ValueError(f"Dataset tidak dikenal: {key!r} (pilihan: {valid})")
    entry = _DATASETS[key]
    return {
        "raw": ROOT / entry["raw"],
        "out_dir": ROOT / entry["out_dir"],
    }


DATA_RAW = ROOT / _PATHS["data_raw"]
DATA_FEATURES = ROOT / _PATHS["data_features"]
DATA_SPLIT = ROOT / _PATHS["data_split"]
CODEBOOK = ROOT / _PATHS["codebook"]

# ---------- Reproducibility & parameter model ----------
RANDOM_SEED = int(_MODEL["random_seed"])
BASE_XGB = {"random_state": RANDOM_SEED, "n_jobs": -1, "verbosity": 0}

N_SPLITS = int(_MODEL["n_splits"])
N_REPEATS = int(_MODEL["n_repeats"])
N_BOOT = int(_MODEL["n_boot"])
N_POP = int(_MODEL["n_pop"])
PLS_COMPONENTS = int(_MODEL["pls_components"])
WEIGHT_CAP = float(_MODEL["weight_cap"])
OBJECTIVE = str(_MODEL["objective"])
N_JOBS = int(_MODEL["n_jobs"])
PEMILIHAN_BAG = tuple(int(i) for i in _MODEL["pemilihan_bag"])
BIN_EDGES = [float(x) for x in _MODEL["bin_edges"]]
KATEGORI_AMBANG = tuple(float(x) for x in _MODEL["kategori_ambang"])
KATEGORI_LABEL = tuple(str(x) for x in _MODEL["kategori_label"])
N_PENJELASAN = int(_MODEL["n_penjelasan"])
SHA_V1 = str(_MODEL["sha_v1"])

# ---------- Inventaris item (nama kolom persis seperti di data mentah) ----------
FACTOR_ITEMS = {k: list(v) for k, v in _FEATURES["factor_items"].items()}
COPING_ITEMS = {f"COPING{i}" for i in range(1, int(_FEATURES["coping_count"]) + 1)}
PERILAKU_ITEMS = [f"PERILAKU{i}" for i in range(1, int(_FEATURES["perilaku_count"]) + 1)]
LINGKUNGAN_ITEMS = [f"LINGKUNGAN{i}" for i in range(1, int(_FEATURES["lingkungan_count"]) + 1)]
REVERSE_ITEMS = list(_FEATURES["reverse_items"])

# ---------- Target & fitur ----------
TARGET_CONT = str(_FEATURES["target_cont"])
NUMERIC_FEATURES = list(_FEATURES["numeric_features"])
CATEGORICAL_FEATURES = list(_FEATURES["categorical_features"])

# ---------- Data sintetis ----------
SYNTHETIC_SEED = int(_SYNTHETIC["seed"])
SYNTHETIC_N_ROWS = int(_SYNTHETIC["n_rows"])
SYNTHETIC_BIN_COUNTS = [int(x) for x in _SYNTHETIC["bin_counts"]]
