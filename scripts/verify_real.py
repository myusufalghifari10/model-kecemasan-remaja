"""Verify exact 0.0 drift reproduction on the private real dataset.

Runs the full modeling pipeline inside a clean temporary directory (default
/tmp/mkr-verify-real) without ever modifying outputs/model/*. Compares every
field of cv.json, produksi.json, perbandingan_regresi.json, uji_ambang.json,
uji_tambahan.json, and per_bin.csv against committed outputs/model/*.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402


IGNORED_KEYS = {"dibuat", "elapsed_detik", "versi_paket.python"}
# Exact structural/invariant fields that must NEVER drift even across BLAS/XGBoost builds.
STRICT_INT_KEYS = {
    "n",
    "n_baris",
    "n_fold",
    "n_fitur",
    "model.n_bag",
    "model.pls_components",
    "seed",
    "meleset_2_tingkat_atau_lebih",
    "kategori.meleset_2_tingkat_atau_lebih",
    "duplikat.n_lipatan",
    "duplikat.n_lipatan_kembar_terpisah",
    "biner_2_50.n_positif",
}
STRICT_LIST_KEYS = {
    "pemilihan_model.indeks_0based",
    "pemilihan_model.nomor_1based",
    "n_aktual",
    "duplikat.row_id",
    "regresi.df",
}
CROSS_BUILD_OLS_ATOL = 1e-12
CROSS_BUILD_XGB_ATOL = 5e-3
CROSS_BUILD_CLASS_ATOL = 2e-2
CROSS_BUILD_MAX_COUNT_FLIP = 3
CLASS_METRIC_TOKENS = (
    "akurasi",
    "qwk",
    "recall",
    "ppv",
    "npv",
    "sensitivitas",
    "spesifisitas",
    "bootstrap_2000_ci95",
)
JSON_FILES = [
    "cv.json",
    "produksi.json",
    "perbandingan_regresi.json",
    "uji_ambang.json",
    "uji_tambahan.json",
]
CSV_FILE = "per_bin.csv"
COMMITTED_DIR = ROOT / "outputs" / "model"


def _run_step(label: str, cmd: list[str]) -> None:
    print(f"[verify-real] running {label}: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Step '{label}' failed with exit code {proc.returncode}")


def _compare_values(
    expected: Any,
    actual: Any,
    path: str,
    diffs: list[str],
    *,
    atol: float = 0.0,
    max_int_flip: int = 0,
    stats: dict[str, float] | None = None,
) -> None:
    if path in IGNORED_KEYS:
        if path == "versi_paket.python":
            if not isinstance(actual, str) or not actual.startswith("3.14."):
                diffs.append(
                    f"{path}: expected str starting with '3.14.', got {actual!r}"
                )
        return

    # Reject bool vs int confusion
    if isinstance(expected, bool) or isinstance(actual, bool):
        if type(expected) is not type(actual) or expected != actual:
            diffs.append(
                f"{path}: expected {expected!r} ({type(expected).__name__}), "
                f"got {actual!r} ({type(actual).__name__})"
            )
        return

    if isinstance(expected, dict) and isinstance(actual, dict):
        exp_keys = set(expected.keys())
        act_keys = set(actual.keys())
        for k in sorted(exp_keys - act_keys):
            key_path = f"{path}.{k}" if path else str(k)
            if key_path not in IGNORED_KEYS:
                diffs.append(f"{key_path}: missing in actual")
        for k in sorted(act_keys - exp_keys):
            key_path = f"{path}.{k}" if path else str(k)
            if key_path not in IGNORED_KEYS:
                diffs.append(f"{key_path}: unexpected in actual ({actual[k]!r})")
        for k in sorted(exp_keys & act_keys):
            key_path = f"{path}.{k}" if path else str(k)
            _compare_values(
                expected[k],
                actual[k],
                key_path,
                diffs,
                atol=atol,
                max_int_flip=max_int_flip,
                stats=stats,
            )
        return

    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            diffs.append(f"{path}: list length expected {len(expected)}, got {len(actual)}")
            return
        strict_list = path in STRICT_LIST_KEYS
        for i, (ev, av) in enumerate(zip(expected, actual)):
            _compare_values(
                ev,
                av,
                f"{path}[{i}]",
                diffs,
                atol=0.0 if strict_list else atol,
                max_int_flip=0 if strict_list else max_int_flip,
                stats=stats,
            )
        return

    if isinstance(expected, float) or isinstance(actual, float):
        if not (isinstance(expected, (int, float)) and isinstance(actual, (int, float))):
            diffs.append(f"{path}: type mismatch expected {expected!r}, got {actual!r}")
            return
        if math.isnan(expected) and math.isnan(actual):
            return
        diff = float(actual) - float(expected)
        abs_diff = abs(diff)
        if stats is not None and abs_diff > stats.get("max_float_diff", 0.0):
            stats["max_float_diff"] = abs_diff
        eff_atol = atol
        if atol > 0.0:
            if path == "pembanding_model":
                eff_atol = CROSS_BUILD_XGB_ATOL
            elif path.startswith("regresi.") and "min_model" not in path:
                eff_atol = CROSS_BUILD_OLS_ATOL
            elif any(tok in path for tok in CLASS_METRIC_TOKENS):
                eff_atol = max(atol, CROSS_BUILD_CLASS_ATOL)
        if abs_diff > eff_atol:
            diffs.append(f"{path}: expected {expected!r}, got {actual!r} (diff={diff!r}, atol={eff_atol!r})")
        return

    if isinstance(expected, int) and isinstance(actual, int):
        int_diff = abs(actual - expected)
        eff_flip = 0 if path in STRICT_INT_KEYS or path.endswith(".n") else max_int_flip
        if int_diff > eff_flip:
            diffs.append(f"{path}: expected {expected!r}, got {actual!r} (max_flip={eff_flip})")
        return

    if type(expected) is not type(actual) or expected != actual:
        diffs.append(f"{path}: expected {expected!r}, got {actual!r}")


def _compare_json(
    name: str,
    expected_path: Path,
    actual_path: Path,
    *,
    mode: str = "exact",
) -> tuple[list[str], float]:
    if not actual_path.exists():
        return [f"{name}: actual file missing at {actual_path}"], 0.0
    with expected_path.open("r", encoding="utf-8") as f:
        expected = json.load(f)
    with actual_path.open("r", encoding="utf-8") as f:
        actual = json.load(f)
    diffs: list[str] = []
    stats = {"max_float_diff": 0.0}
    if mode == "exact":
        atol = 0.0
        max_flip = 0
    elif name == "perbandingan_regresi.json":
        atol = CROSS_BUILD_OLS_ATOL
        max_flip = 0
    else:
        atol = CROSS_BUILD_XGB_ATOL
        max_flip = CROSS_BUILD_MAX_COUNT_FLIP
    _compare_values(expected, actual, "", diffs, atol=atol, max_int_flip=max_flip, stats=stats)
    return diffs, stats["max_float_diff"]


def _parse_csv_cell(val: str) -> float | str:
    try:
        return float(val)
    except ValueError:
        return val


def _compare_csv(
    name: str,
    expected_path: Path,
    actual_path: Path,
    *,
    mode: str = "exact",
) -> tuple[list[str], float]:
    if not actual_path.exists():
        return [f"{name}: actual file missing at {actual_path}"], 0.0
    with expected_path.open("r", encoding="utf-8", newline="") as f:
        exp_reader = csv.DictReader(f)
        exp_fields = exp_reader.fieldnames
        exp_rows = list(exp_reader)
    with actual_path.open("r", encoding="utf-8", newline="") as f:
        act_reader = csv.DictReader(f)
        act_fields = act_reader.fieldnames
        act_rows = list(act_reader)

    diffs: list[str] = []
    max_float_diff = 0.0
    atol = 0.0 if mode == "exact" else CROSS_BUILD_XGB_ATOL
    if exp_fields != act_fields:
        diffs.append(f"header: expected {exp_fields}, got {act_fields}")
        return diffs, max_float_diff
    if len(exp_rows) != len(act_rows):
        diffs.append(f"row count: expected {len(exp_rows)}, got {len(act_rows)}")
        return diffs, max_float_diff

    for i, (erow, arow) in enumerate(zip(exp_rows, act_rows)):
        for col in exp_fields or []:
            ev = _parse_csv_cell(erow[col])
            av = _parse_csv_cell(arow[col])
            if isinstance(ev, float) and isinstance(av, float):
                if math.isnan(ev) and math.isnan(av):
                    continue
                diff = av - ev
                abs_diff = abs(diff)
                if abs_diff > max_float_diff:
                    max_float_diff = abs_diff
                col_atol = 0.0 if col in {"bin", "n"} else atol
                if abs_diff > col_atol:
                    diffs.append(f"row[{i}].{col}: expected {ev!r}, got {av!r} (diff={diff!r})")
            elif ev != av:
                diffs.append(f"row[{i}].{col}: expected {erow[col]!r}, got {arow[col]!r}")
    return diffs, max_float_diff


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify exact 0.0 drift on private real data inside an isolated temp dir."
    )
    parser.add_argument(
        "--tmp-dir",
        default="/tmp/mkr-verify-real",
        help="Isolated temporary directory for verification outputs.",
    )
    parser.add_argument(
        "--mode",
        choices=["exact", "cross-build"],
        default="exact",
        help=(
            "exact: require 0.0 bit-for-bit drift (original .venv PyPI build); "
            "cross-build: allow bounded OpenBLAS/GCC floating-point variance "
            "for conda-forge Pixi builds while keeping structural invariants exact."
        ),
    )
    parser.add_argument(
        "--require-data",
        action="store_true",
        help="Exit non-zero if private raw data is missing locally.",
    )
    parser.add_argument(
        "--compare-only",
        default=None,
        help=(
            "Skip running the pipeline and compare existing outputs inside this "
            "directory against committed outputs/model/*."
        ),
    )
    args = parser.parse_args()

    if args.compare_only:
        tmp_dir = Path(args.compare_only)
        if not tmp_dir.is_dir():
            print(f"ERROR: comparison directory not found: {tmp_dir}", file=sys.stderr)
            return 1
    else:
        if not C.DATA_RAW.exists():
            if args.require_data:
                print(f"ERROR: private data not found at {C.DATA_RAW}", file=sys.stderr)
                return 1
            print("SKIP: data privat tidak tersedia secara lokal; verify-real hanya untuk pemegang data privat.")
            return 0

        tmp_dir = Path(args.tmp_dir)
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        features_path = tmp_dir / "features.parquet"
        oof_path = tmp_dir / "oof.csv"
        py = sys.executable

        steps = [
            (
                "build_features",
                [py, "src/build_features.py", "--input", str(C.DATA_RAW), "--output", str(features_path)],
            ),
            (
                "train_cv",
                [py, "src/train.py", "--mode", "cv", "--features", str(features_path), "--out-dir", str(tmp_dir)],
            ),
            (
                "train_final",
                [
                    py,
                    "src/train.py",
                    "--mode",
                    "final",
                    "--force",
                    "--features",
                    str(features_path),
                    "--out-dir",
                    str(tmp_dir),
                ],
            ),
            (
                "bandingkan_regresi",
                [
                    py,
                    "src/bandingkan_regresi.py",
                    "--features",
                    str(features_path),
                    "--cv-json",
                    str(tmp_dir / "cv.json"),
                    "--output",
                    str(tmp_dir / "perbandingan_regresi.json"),
                ],
            ),
            (
                "uji_ambang",
                [py, "src/uji_ambang.py", "--oof", str(oof_path), "--output", str(tmp_dir / "uji_ambang.json")],
            ),
            (
                "uji_tambahan",
                [
                    py,
                    "src/uji_tambahan.py",
                    "--features",
                    str(features_path),
                    "--raw",
                    str(C.DATA_RAW),
                    "--output",
                    str(tmp_dir / "uji_tambahan.json"),
                ],
            ),
        ]

        for label, cmd in steps:
            _run_step(label, cmd)

    any_fail = False
    for name in JSON_FILES:
        diffs, max_diff = _compare_json(name, COMMITTED_DIR / name, tmp_dir / name, mode=args.mode)
        if diffs:
            any_fail = True
            print(f"[verify-real:{args.mode}] FAIL {name} ({len(diffs)} mismatch(es), max_float_diff={max_diff:.3e}):")
            for d in diffs:
                print(f"  - {d}")
        else:
            print(f"[verify-real:{args.mode}] PASS {name} (max_float_diff={max_diff:.3e})")

    csv_diffs, csv_max = _compare_csv(CSV_FILE, COMMITTED_DIR / CSV_FILE, tmp_dir / CSV_FILE, mode=args.mode)
    if csv_diffs:
        any_fail = True
        print(f"[verify-real:{args.mode}] FAIL {CSV_FILE} ({len(csv_diffs)} mismatch(es), max_float_diff={csv_max:.3e}):")
        for d in csv_diffs:
            print(f"  - {d}")
    else:
        print(f"[verify-real:{args.mode}] PASS {CSV_FILE} (max_float_diff={csv_max:.3e})")

    if any_fail:
        return 1
    if args.mode == "exact":
        print("[verify-real:exact] ALL CHECKS PASSED (exact 0.0 drift across all committed outputs)")
    else:
        print("[verify-real:cross-build] ALL CHECKS PASSED (structural invariants exact; floats within cross-build tolerance)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
