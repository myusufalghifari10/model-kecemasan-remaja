"""Generate synthetic SPSS (.sav) dataset matching the public schema only.

This script never reads any private data file (no data/raw, no features.parquet,
no oof.csv). It uses numpy's default_rng(seed) and only full public Likert and
category bounds documented in the public codebook/schema.
"""
from __future__ import annotations

import argparse
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat

_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.toml"
_SYN_CFG = tomllib.loads(_CONFIG_PATH.read_text())["synthetic"] if _CONFIG_PATH.is_file() else {}

DEFAULT_SEED = int(_SYN_CFG.get("seed", 2026))
N_ROWS = int(_SYN_CFG.get("n_rows", 306))
DUPLICATE_SRC_IDX = 53
DUPLICATE_DST_IDX = 55
OUT_OF_SCALE_INDICES = (10, 20)

JURUSAN_VALUES = [
    "Teknik Kimia Industri",
    "Teknik Komputer Jaringan",
    "Teknik Pengelasan",
    "Teknik Permesinan",
    "Teknik Sepeda Motor",
]
KELAS_VALUES = [10.0, 11.0]
UMUR_VALUES = [14.0, 15.0, 16.0, 17.0]
JK_VALUES = ["L", "P"]
TINGGAL_VALUES = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 9.0, 10.0, 11.0]
ORANGTUA_VALUES = [1.0, 2.0, 3.0, 4.0, 5.0]

# Exact ordered 87 columns, preserving source typo KECEMSANSTRESS9 at index 14 (col 15)
ANXIETY_COLS = [
    f"KECEMASANSTRESS{i}" if i != 9 else "KECEMSANSTRESS9"
    for i in range(1, 23)
]
CONSTANT_ZERO_ANXIETY = {"KECEMASANSTRESS14", "KECEMASANSTRESS20"}
ACTIVE_ANXIETY_COLS = [c for c in ANXIETY_COLS if c not in CONSTANT_ZERO_ANXIETY]

STRESSOR_COLS = [
    "AKADEMIK1", "AKADEMIK2", "AKADEMIK3",
    "KELUARGA1", "KELUARGA2", "KELUARGA3",
    "SOSIAL1", "SOSIAL2", "SOSIAL3",
    "EKONOMI1", "EKONOMI2", "EKONOMI3",
    "DIGITAL1", "DIGITAL2", "DIGITAL3",
    "MASADEPAN1", "MASADEPAN2", "MASADEPAN3",
]
COPING_COLS = [f"COPING{i}" for i in range(1, 19)]
PERILAKU_COLS = [f"PERILAKU{i}" for i in range(1, 11)]
LINGKUNGAN_COLS = [f"LINGKUNGAN{i}" for i in range(1, 13)]

DEMO_COLS = ["Kelas", "Jurusan", "Umur", "JK", "TINGGAL", "ORANGTUA"]
ALL_COLUMNS = (
    DEMO_COLS
    + ANXIETY_COLS
    + STRESSOR_COLS
    + COPING_COLS
    + PERILAKU_COLS
    + LINGKUNGAN_COLS
    + ["VAR00001"]
)

# 10 bins spanning [1.0, 3.5] with width 0.25 (total = 306 rows, >= 5 per bin)
BIN_EDGES = np.linspace(1.0, 3.5, 11)
BIN_COUNTS = [int(x) for x in _SYN_CFG.get("bin_counts", [10, 30, 55, 65, 45, 45, 28, 13, 9, 6])]


def _make_anxiety_matrix(rng: np.random.Generator, targets: np.ndarray) -> np.ndarray:
    """Build (N_ROWS, 20) integer Likert 1..4 responses whose row mean tracks targets."""
    n = len(targets)
    k = len(ACTIVE_ANXIETY_COLS)
    mat = np.empty((n, k), dtype=np.float64)
    for i, t in enumerate(targets):
        desired_sum = int(np.clip(np.round(t * k), k, 4 * k))
        # Ensure we stay strictly inside [1.0, 3.5]
        desired_sum = min(desired_sum, int(np.floor(3.5 * k)))
        base = desired_sum // k
        rem = desired_sum - base * k
        row = np.full(k, base, dtype=np.int64)
        if rem > 0:
            idx = rng.choice(k, size=rem, replace=False)
            row[idx] += 1
        # Add balanced +/-1 variance so items vary across 1..4 while keeping row mean exact
        n_swaps = rng.integers(3, 8)
        for _ in range(n_swaps):
            a, b = rng.choice(k, size=2, replace=False)
            if row[a] < 4 and row[b] > 1:
                row[a] += 1
                row[b] -= 1
        mat[i] = row.astype(np.float64)
    return mat


def _likert_from_latent(
    rng: np.random.Generator,
    latent: np.ndarray,
    low: int,
    high: int,
    center: float,
    slope: float,
    noise_sd: float,
) -> np.ndarray:
    raw = center + slope * (latent - 2.25) + rng.normal(0.0, noise_sd, size=len(latent))
    return np.clip(np.round(raw), low, high).astype(np.float64)


def generate_dataframe(seed: int = 2026) -> pd.DataFrame:
    """Generate deterministic synthetic (306, 87) DataFrame matching public schema."""
    if sum(BIN_COUNTS) != N_ROWS:
        raise ValueError(f"BIN_COUNTS must sum to {N_ROWS}, got {sum(BIN_COUNTS)}")
    if len(ALL_COLUMNS) != 87:
        raise ValueError(f"Expected 87 columns, got {len(ALL_COLUMNS)}")

    rng = np.random.default_rng(seed)

    # Stratified target centers strictly inside each 0.25 bin interior
    targets = []
    for b, count in enumerate(BIN_COUNTS):
        lo = float(BIN_EDGES[b]) + 0.03
        hi = float(BIN_EDGES[b + 1]) - 0.03
        targets.append(rng.uniform(lo, hi, size=count))
    target_vec = np.concatenate(targets)
    rng.shuffle(target_vec)

    data: dict[str, np.ndarray | list[str]] = {}

    # Demographics (columns 1..6)
    data["Kelas"] = rng.choice(KELAS_VALUES, size=N_ROWS).astype(np.float64)
    data["Jurusan"] = rng.choice(JURUSAN_VALUES, size=N_ROWS).tolist()
    data["Umur"] = rng.choice(UMUR_VALUES, size=N_ROWS).astype(np.float64)
    data["JK"] = rng.choice(JK_VALUES, size=N_ROWS).tolist()
    data["TINGGAL"] = rng.choice(TINGGAL_VALUES, size=N_ROWS).astype(np.float64)
    data["ORANGTUA"] = rng.choice(ORANGTUA_VALUES, size=N_ROWS).astype(np.float64)

    # Anxiety items (columns 7..28)
    anx_mat = _make_anxiety_matrix(rng, target_vec)
    active_idx = 0
    for col in ANXIETY_COLS:
        if col in CONSTANT_ZERO_ANXIETY:
            data[col] = np.zeros(N_ROWS, dtype=np.float64)
        else:
            data[col] = anx_mat[:, active_idx].copy()
            active_idx += 1

    # Latent score from the active anxiety items (range [1.0, 3.5])
    latent = anx_mat.mean(axis=1)

    # Stressor items: scale 1..5, positive mild signal + independent full-rank noise
    for col in STRESSOR_COLS:
        if col == "SOSIAL3":
            # Raw unreversed integer 1..5 (reversed via 6 - x inside build_features.py)
            data[col] = _likert_from_latent(rng, latent, 1, 5, center=3.0, slope=-0.55, noise_sd=1.05)
        else:
            data[col] = _likert_from_latent(rng, latent, 1, 5, center=3.0, slope=0.55, noise_sd=1.05)

    # Coping items: scale 1..5 (COPING1..12 adaptive, 13..15 expression, 16..18 negative)
    for i, col in enumerate(COPING_COLS, start=1):
        if i <= 12:
            slope = -0.35
        elif i <= 15:
            slope = 0.25
        else:
            slope = 0.70
        data[col] = _likert_from_latent(rng, latent, 1, 5, center=3.0, slope=slope, noise_sd=1.05)

    # Perilaku items: scale 1..5
    for col in PERILAKU_COLS:
        data[col] = _likert_from_latent(rng, latent, 1, 5, center=3.0, slope=-0.40, noise_sd=1.05)

    # Lingkungan / MSPSS items: scale 1..7
    for col in LINGKUNGAN_COLS:
        data[col] = _likert_from_latent(rng, latent, 1, 7, center=4.0, slope=-0.75, noise_sd=1.50)

    # Empty trailing SPSS column (column 87)
    data["VAR00001"] = np.full(N_ROWS, np.nan, dtype=np.float64)

    df = pd.DataFrame(data, columns=ALL_COLUMNS)

    # Exercise out-of-scale median imputation in src/build_features.py (not rows 53 or 55)
    for idx in OUT_OF_SCALE_INDICES:
        df.loc[idx, "KECEMASANSTRESS12"] = 5.0

    # Exact duplicate pair at rows 53 and 55 for src/uji_tambahan.py
    df.loc[DUPLICATE_DST_IDX] = df.loc[DUPLICATE_SRC_IDX].copy()

    return df


def _spss_metadata() -> tuple[dict[str, str], dict[str, str]]:
    variable_measure: dict[str, str] = {}
    variable_format: dict[str, str] = {}

    for col in ALL_COLUMNS:
        if col == "Jurusan":
            variable_measure[col] = "nominal"
            variable_format[col] = "A25"
        elif col == "JK":
            variable_measure[col] = "nominal"
            variable_format[col] = "A8"
        elif col == "LINGKUNGAN12":
            variable_measure[col] = "nominal"
            variable_format[col] = "F8.0"
        elif col == "VAR00001":
            variable_measure[col] = "unknown"
            variable_format[col] = "F8.2"
        elif col in {"KECEMASANSTRESS16", "MASADEPAN1"}:
            variable_measure[col] = "scale"
            variable_format[col] = "F8.2"
        else:
            variable_measure[col] = "scale"
            variable_format[col] = "F8.0"

    return variable_measure, variable_format


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate deterministic synthetic SPSS dataset matching the public schema."
    )
    parser.add_argument(
        "--output",
        default="outputs/reproduce_demo/synthetic_raw.sav",
        help="Destination path for synthetic .sav file.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for numpy default_rng.",
    )
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = generate_dataframe(seed=args.seed)
    variable_measure, variable_format = _spss_metadata()

    pyreadstat.write_sav(
        df,
        str(out_path),
        variable_measure=variable_measure,
        variable_format=variable_format,
    )

    # Sanity report computed strictly on generated synthetic data
    active_check = df[ACTIVE_ANXIETY_COLS].copy()
    k12_valid = active_check["KECEMASANSTRESS12"].where(active_check["KECEMASANSTRESS12"] <= 4.0)
    active_check["KECEMASANSTRESS12"] = k12_valid.fillna(k12_valid.median())
    y_syn = active_check.mean(axis=1)
    bin_idx = np.clip(np.digitize(y_syn, BIN_EDGES[1:-1], right=False), 0, 9) + 1
    counts = {int(b): int((bin_idx == b).sum()) for b in range(1, 11)}
    print(
        f"[synthetic] wrote {out_path} shape={df.shape} seed={args.seed} "
        f"y_range=[{y_syn.min():.4f}, {y_syn.max():.4f}] bins={counts}"
    )


if __name__ == "__main__":
    main()
