"""Model risiko kecemasan remaja: PLS1 sebagai tulang punggung linier + XGBoost pada residual.

Konstruksi:
  * Base = StandardScaler + PLSRegression(1 komponen), DI-FIT DI DALAM LIPATAN pada data
    latih lipatan saja. Satu komponen PLS adalah satu arah yang memaksimalkan kovarians
    dengan y: poros "distres umum" yang stabil pada 306 siswa dengan 88 fitur Likert yang
    saling berkorelasi. Dengan begitu pohon hanya perlu mempelajari SIMPANGAN dari tulang
    linier itu, bukan memprediksi y dari nol.
  * XGBoost (objective MAE, bobot per bin skor) dilatih pada residual y - base.
    Prediksi akhir = base + XGB.

PEMILIHAN KOMPONEN: jumlah komponen PLS (1) dipilih dari 5 kandidat
{PLS1, PLS2, PLS3, ridge alpha 300, ridge alpha 1000} memakai CV di 306 siswa, bukan data
uji. Konstanta PLS_COMPONENTS menyimpan pilihan itu; tidak dicari ulang di sini.

SATU ANGKA YANG DILAPORKAN:
  --mode cv : memakai SELURUH 306 siswa (RepeatedStratifiedKFold 5x6, stratifikasi per bin).
              Karena himpunan evaluasi = populasi, angkanya estimasi POPULASI.
  --mode test hanya alat periksa reproduksibilitas split internal; keluarannya TIDAK
              dilaporkan sebagai angka kinerja dan tidak ikut repo.

Mode:
  --mode check-split : verifikasi split terkunci (sha 1d5f63efb7d61488, 238/68)
  --mode self-test   : uji fungsi murni tanpa menulis berkas
  --mode cv          : CV 5x6 di 306 -> cv.json, oof.csv, per_bin.csv
  --mode test        : latih 238 -> uji 68 -> test_<sha8>.json (tidak dilaporkan)
  --mode final       : BAG 6 model di 306 -> model_bag.joblib + produksi.json
  --mode predict     : data siswa baru -> skor + kategori (4 tingkat) +
                       fitur paling berpengaruh (SHAP, selalu)
Tanpa --mode hanya mencetak bantuan (tidak menjalankan apa pun).

Urutan pemakaian:
  python src/train.py --mode check-split
  python src/train.py --mode self-test
  python src/train.py --mode cv
  python src/train.py --mode final
  python src/train.py --mode predict --input siswa_baru.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

SEED = C.RANDOM_SEED
N_SPLITS, N_REPEATS = C.N_SPLITS, C.N_REPEATS
N_FOLD = N_SPLITS * N_REPEATS
N_BOOT = C.N_BOOT
N_POP = C.N_POP
# Enam model untuk inference, dipilih dengan kriteria OUT-OF-FOLD: setiap model hanya
# dinilai pada 61-62 siswa yang tidak dilihatnya (lipatan validasi berukuran 61 atau 62),
# lalu MAE itu dibagi rata-rata MAE ulangannya
# (koreksi tingkat kesulitan lipatan). Kriteria ini tidak memakai skor pada 306 siswa yang
# menjadi data latih model, jadi bukan pemilihan berdasarkan hafalan.
#   6 teratas: #8, #11, #17, #20, #24, #26  -> indeks 0-based di config.toml
# Uji bersarang atas aturan pemilihan ini (pilih di separuh siswa buta, nilai di separuh
# lain, 500 ulangan): MAE 0,2454 vs 0,2485 untuk bag kanonik = -0,0031, menang 383/500.
# Keuntungannya kecil; estimasi performa untuk siswa baru tetap memakai MAE CV 0,2165.
PEMILIHAN_BAG = C.PEMILIHAN_BAG
N_BAG = N_REPEATS
PLS_COMPONENTS = C.PLS_COMPONENTS
# n_jobs DIPAKSA 1 (diatur di config.toml). Mesin ini sering memuat beberapa proses; dengan
# n_jobs=-1 satu fit pada 238 baris terukur 242-332 detik karena rebutan thread, sedang
# dengan 1 thread 0,10 detik. Angka hasil tidak berubah, hanya waktunya.
N_JOBS = C.N_JOBS

SPLIT_JSON = C.DATA_SPLIT
SHA_V1 = C.SHA_V1      # 16 karakter pertama sha256_test_row_id split terkunci

OUT_DIR = C.ROOT / "outputs" / "model"
CV_JSON = OUT_DIR / "cv.json"
OOF_CSV = OUT_DIR / "oof.csv"
PER_BIN_CSV = OUT_DIR / "per_bin.csv"
PRODUKSI_JSON = OUT_DIR / "produksi.json"
MODEL_JOBLIB = OUT_DIR / "model_bag.joblib"
PREDIKSI_CSV = OUT_DIR / "prediksi.csv"

# Empat kategori kecemasan, mengikuti skema dokumen analisis sebelumnya:
# Rendah <= 1,75; Sedang 1,75-2,50; Tinggi 2,50-3,25; Sangat Tinggi > 3,25.
# Ambang ini TIDAK dipilih dari data model: ketiganya mereproduksi tabel kategori
# dokumen sebelumnya (115 / 153 / 35 / 3) secara persis, sehingga bersifat tetap
# (a priori) dan tidak mengandung optimisme pemilihan ambang. Konsekuensinya kelas
# Sangat Tinggi hanya berisi 3 siswa, sehingga kelas itu praktis tidak dapat
# diprediksi; lihat docs/codebook.md dan laporan bagian keterbatasan.
KATEGORI_AMBANG = C.KATEGORI_AMBANG
KATEGORI_LABEL = C.KATEGORI_LABEL
N_PENJELASAN = C.N_PENJELASAN      # jumlah fitur teratas yang dilaporkan per siswa

DISCLOSURE = {
    "cv_populasi": (
        "--mode cv memakai SELURUH 306 siswa, jadi himpunan evaluasi = populasi dan "
        "angkanya estimasi populasi pada sampel ini, bukan estimasi untuk siswa di luar "
        "sampel."),
    "seleksi_base": (
        "Jumlah komponen PLS dipilih dari 5 kandidat {PLS1, PLS2, PLS3, ridge300, "
        "ridge1000} memakai CV di 306 siswa, bukan data uji."),
    "bin_tipis": (
        "Jumlah per bin pada populasi 306: bin 10 = 3 siswa, bin 9 = 6, bin 8 = 9. "
        "Tabel per bin dilaporkan dengan flag n<=5 dan bin tersebut tidak boleh diranking "
        "atau diklaim."),
    "privacy": (
        "oof.csv memuat y per siswa dan prediksi.csv memuat skor per siswa; keduanya lokal "
        "dan tidak boleh di-commit. Pola .gitignore: outputs/model/oof.csv dan "
        "outputs/model/prediksi*.csv"),
}


def _out_paths(out_dir: Path) -> dict[str, Path]:
    return {
        "cv_json": out_dir / "cv.json",
        "oof_csv": out_dir / "oof.csv",
        "per_bin_csv": out_dir / "per_bin.csv",
        "produksi_json": out_dir / "produksi.json",
        "model_joblib": out_dir / "model_bag.joblib",
    }


def _display_path(p: Path) -> str:
    try:
        return str(p.relative_to(C.ROOT))
    except ValueError:
        return str(p)


def _fail(msg: str) -> None:
    raise SystemExit(f"[model] {msg}")


# ---------------------------------------------------------------- konstanta model
# Semua helper ada di berkas ini supaya bisa dibaca dan dijalankan tanpa modul lain.
# Semantiknya tidak diubah; jangan "merapikan" tanpa menguji ulang angka 0,2165.

BIN_EDGES = C.BIN_EDGES
WEIGHT_CAP = C.WEIGHT_CAP
OBJECTIVE = C.OBJECTIVE

DATA_FEATURES = C.DATA_FEATURES
FACTOR_COLS = [c for cols in C.FACTOR_ITEMS.values() for c in cols]
ITEM_COLS = FACTOR_COLS + sorted(C.COPING_ITEMS) + C.PERILAKU_ITEMS + C.LINGKUNGAN_ITEMS


def _mae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs(y - p)))


def _encode(train: pd.DataFrame, test: pd.DataFrame):
    """Encoder kategorikal di-fit HANYA di `train` (dipakai untuk evaluasi CV dan test)."""
    num = C.NUMERIC_FEATURES + ITEM_COLS
    cat = C.CATEGORICAL_FEATURES
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    xtr = np.hstack([train[num].to_numpy(float), enc.fit_transform(train[cat])])
    xte = np.hstack([test[num].to_numpy(float), enc.transform(test[cat])])
    return xtr, xte


def bobot(y_train: np.ndarray) -> np.ndarray:
    """w = min(CAP, sqrt(ref/n_bin)) per bin; ref = median bin pada y_train; rata-rata 1."""
    y = np.asarray(y_train, float)
    if len(y) == 0:
        _fail("tidak ada baris latih untuk menghitung bobot")
    if (y < BIN_EDGES[0]).any() or (y > BIN_EDGES[-1]).any():
        _fail(f"target di luar rentang bin {BIN_EDGES[0]:.2f}-{BIN_EDGES[-1]:.2f} "
              f"(data {y.min():.2f}-{y.max():.2f}) — bobot per bin tidak terdefinisi")
    counts, _ = np.histogram(y, bins=BIN_EDGES)
    aktif = counts > 0
    ref = float(np.median(counts[aktif]))
    w_bin = np.ones(len(counts), float)
    w_bin[aktif] = np.minimum(WEIGHT_CAP, np.sqrt(ref / counts[aktif]))
    idx = np.clip(np.digitize(y, BIN_EDGES) - 1, 0, len(counts) - 1)
    w = w_bin[idx]
    return w / w.mean()


def muat_data(features_path: Path = DATA_FEATURES) -> pd.DataFrame:
    """Baca matriks 76 fitur (306 baris) lalu pastikan row_id 0..305 berurutan."""
    if not features_path.exists():
        _fail(f"tidak ada {features_path} — matriks fitur lokal belum ada "
              "(arsip data, tidak ikut repo)")
    df = pd.read_parquet(features_path).sort_values("row_id").reset_index(drop=True)
    if len(df) != 306:
        _fail(f"features.parquet harus 306 baris, ada {len(df)}")
    if list(df["row_id"].astype(int)) != list(range(306)):
        _fail("row_id features.parquet tidak 0..305 berurutan")
    return df


def _bin(y: np.ndarray) -> np.ndarray:
    """Bin 1-10 (lebar 0,25) — definisi tetap."""
    return np.clip(np.digitize(np.asarray(y, float), BIN_EDGES), 1, 10)


def muat_split(df: pd.DataFrame) -> dict:
    """Baca split terkunci dan verifikasi hash + ukuran + keterpisahan."""
    if not SPLIT_JSON.exists():
        _fail(f"split terkunci tidak ada: {SPLIT_JSON} — jalankan src/split_universal.py --tulis")
    d = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    test_ids = sorted(int(r) for r in d["test_row_id"])
    train_ids = sorted(int(r) for r in d["train_row_id"])

    sha_ids = hashlib.sha256(json.dumps(test_ids).encode()).hexdigest()
    if sha_ids != d["sha256_test_row_id"]:
        _fail("sha256_test_row_id tidak cocok dengan daftar row_id — file split diubah manual")

    y_map = dict(zip(df["row_id"].astype(int), df[C.TARGET_CONT].astype(float)))
    hilang = [r for r in test_ids + train_ids if r not in y_map]
    if hilang:
        _fail(f"row_id split tidak ada di features: {hilang[:5]}")
    sha_y = hashlib.sha256(
        json.dumps([round(float(y_map[r]), 6) for r in test_ids]).encode()
    ).hexdigest()
    if sha_y != d["sha256_test_y"]:
        _fail("sha256_test_y tidak cocok — data y berubah sejak split dikunci")

    if len(test_ids) != 68 or len(train_ids) != 238:
        _fail(f"ukuran split salah: test={len(test_ids)} train={len(train_ids)} (harus 68/238)")
    if set(test_ids) & set(train_ids):
        _fail("test dan train beririsan")
    if len(set(test_ids) | set(train_ids)) != 306:
        _fail("gabungan test+train bukan 306 siswa")

    # Bobot populasi dihitung dari per_bin di JSON — angka itu WAJIB cocok dengan isi
    # test_row_id yang sebenarnya, kalau tidak MAE berbobot bisa menyimpang senyap.
    n_test_bin = {b: 0 for b in range(1, 11)}
    for r in test_ids:
        n_test_bin[int(_bin(y_map[r]))] += 1
    for b in range(1, 11):
        n_json = int(d["per_bin"][str(b)]["n_test"])
        if n_json != n_test_bin[b]:
            _fail(f"per_bin bin {b} di split JSON = {n_json}, aktual di test_row_id = {n_test_bin[b]}")
    if sum(int(d["per_bin"][str(b)]["n_test"]) for b in range(1, 11)) != len(test_ids):
        _fail("jumlah per_bin.n_test tidak sama dengan jumlah test_row_id")

    # n_populasi adalah setengah lain dari setiap bobot populasi. Tanpa pemeriksaan ini,
    # per_bin.n_populasi yang salah menggeser MAE berbobot tanpa peringatan: menukar bin 1
    # dan bin 3 saja (total tetap 306, lolos batas wajar) mengubah 0,2230 menjadi 0,2503.
    n_pop_aktual = {b: 0 for b in range(1, 11)}
    for yv in y_map.values():
        n_pop_aktual[int(_bin(yv))] += 1
    for b in range(1, 11):
        n_json = int(d["per_bin"][str(b)]["n_populasi"])
        if n_json != n_pop_aktual[b]:
            _fail(f"per_bin bin {b} di split JSON: n_populasi={n_json}, "
                  f"aktual di features.parquet={n_pop_aktual[b]}")

    d["_test_ids"] = test_ids
    d["_train_ids"] = train_ids
    d["_sha_ids"] = sha_ids
    return d


def _bobot_populasi(split: dict) -> dict[int, float]:
    """Bobot per bin = proporsi populasi / proporsi test, dinormalkan rata-rata 1.

    Test meng-over-represent bin tipis (keputusan 2026-10-17); tanpa bobot ini
    MAE mentah bias ke atas.
    """
    n_test = split["n_test"]
    w = {}
    for b in range(1, 11):
        pb = split["per_bin"][str(b)]
        w[b] = float((pb["n_populasi"] / 306) / (pb["n_test"] / n_test))
    # rata-rata berbobot porsi test harus 1 (populasi 306, test 68) — normalisasi jaga-jaga
    rata = float(sum(w[b] * split["per_bin"][str(b)]["n_test"] / n_test for b in w))
    if not 0.5 <= rata <= 2.0:
        _fail(f"bobot populasi tidak wajar (rata-rata berbobot {rata:.3f})")
    return {b: w[b] / rata for b in w}


def _mae_berbobot(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    w = np.asarray(w, float)
    if w.sum() <= 0:
        _fail("bobot populasi berjumlah 0")
    return float(np.sum(w * np.abs(np.asarray(y, float) - np.asarray(p, float))) / np.sum(w))


def _preprocessor(df: pd.DataFrame) -> dict:
    """Encoder artefak deployment: di-fit pada seluruh baris yang dikirim (306).

    Berbeda dari evaluasi: di CV encoder di-fit per lipatan pada 244 baris latih saja
    (_encode), supaya tidak ada informasi dari baris yang sedang dinilai. Untuk artefak
    yang akan memprediksi siswa baru, 306 baris itu memang data yang boleh dipakai, dan
    yang disimpan hanya daftar kategori + rentang nilai, tanpa target.
    """
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    enc.fit(df[C.CATEGORICAL_FEATURES])
    return {"encoder": enc,
            "num": C.NUMERIC_FEATURES + ITEM_COLS,
            "cat": list(C.CATEGORICAL_FEATURES),
            "rentang": {c: [float(df[c].min()), float(df[c].max())]
                        for c in C.NUMERIC_FEATURES + ITEM_COLS}}


def _transform(pre: dict, df: pd.DataFrame) -> np.ndarray:
    return np.hstack([df[pre["num"]].to_numpy(float),
                      pre["encoder"].transform(df[pre["cat"]])])


# ---------------------------------------------------------------- parameter & fold

# Sembilan hyperparameter XGB, ditetapkan lewat pencarian terpisah yang skripnya tidak
# disertakan. Pada data ini pemilihan itu memakai siswa yang sama dengan evaluasi, jadi
# angkanya mengandung optimisme pemilihan yang belum diukur. Disimpan sebagai litera
# supaya berkas ini mandiri dan angkanya tidak bergeser tanpa ketahuan.
PARAM_MEDIAN = {
    "n_estimators": 1282,
    "max_depth": 6,
    "learning_rate": 0.0366866067282647,
    "min_child_weight": 8.520630926540825,
    "subsample": 0.6426773101653227,
    "colsample_bytree": 0.6009128736638583,
    "gamma": 0.041026056939631,
    "reg_alpha": 0.000918535444633,
    "reg_lambda": 0.3362195219220946,
}


def muat_params() -> dict:
    """9 hyperparameter XGB (lihat PARAM_MEDIAN)."""
    p = dict(PARAM_MEDIAN)
    if p.get("max_depth") is None or p.get("n_estimators") is None:
        _fail("parameter median tidak lengkap")
    return p


def _daftar_fold(df: pd.DataFrame, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """30 fold (5x6) terstratifikasi per bin; deterministik untuk seed yang sama.

    Bin 10 hanya 3 siswa sehingga lebih kecil dari n_splits — sklearn memperingatkan itu;
    peringatan itulah yang disenyapkan di sini (bukan peringatan lain).
    """
    b = _bin(df[C.TARGET_CONT].to_numpy(float))
    rkf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=seed)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The least populated class in y has only")
        folds = list(rkf.split(df, b))
    if len(folds) != N_FOLD:
        _fail(f"jumlah fold salah: {len(folds)} (harus {N_FOLD})")
    return folds


# ---------------------------------------------------------------- model dua tahap

def latih(params: dict, x: np.ndarray, y: np.ndarray, w: np.ndarray) -> dict:
    """Latih base PLS1 + XGB pada residual. Semua fitting hanya pada (x, y, w) ini."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if x.shape[0] != len(y) or len(y) != len(w):
        _fail(f"bentuk latih tidak cocok: x {x.shape}, y {len(y)}, w {len(w)}")
    if len(y) < 30:
        _fail(f"baris latih terlalu sedikit ({len(y)}) untuk base PLS")

    scaler = StandardScaler().fit(x)
    pls = PLSRegression(n_components=PLS_COMPONENTS, scale=False).fit(scaler.transform(x), y)
    base_tr = np.asarray(pls.predict(scaler.transform(x)), float).ravel()
    if base_tr.shape != (len(y),):
        _fail(f"bentuk prediksi base salah: {base_tr.shape} (harus ({len(y)},))")
    resid = y - base_tr
    if not np.isfinite(resid).all():
        _fail("residual base mengandung NaN/inf")

    xgb = xgboost.XGBRegressor(**{**C.BASE_XGB, "n_jobs": N_JOBS},
                               objective=OBJECTIVE, **params)
    xgb.fit(x, resid, sample_weight=np.asarray(w, float))
    return {"scaler": scaler, "pls": pls, "xgb": xgb}


def pred(model: dict, x: np.ndarray) -> np.ndarray:
    """pred == base(x) + xgb(x). Dipakai cv, test, final, dan self-test."""
    x = np.asarray(x, float)
    base = np.asarray(model["pls"].predict(model["scaler"].transform(x)), float).ravel()
    sisa = np.asarray(model["xgb"].predict(x), float)
    out = base + sisa
    if out.shape != (x.shape[0],) or not np.isfinite(out).all():
        _fail(f"prediksi tidak wajar: bentuk {out.shape}, finite {np.isfinite(out).all()}")
    return out


def latih_pred(params: dict, xt: np.ndarray, yt: np.ndarray, wt: np.ndarray,
               xv: np.ndarray) -> np.ndarray:
    return pred(latih(params, xt, yt, wt), xv)


# ---------------------------------------------------------------- akumulasi bag

def akumulasi_bag(folds: list[tuple[np.ndarray, np.ndarray]], n: int,
                  pred_fold) -> np.ndarray:
    """Matriks (N_REPEATS, n) prediksi OOF: tiap baris diuji tepat sekali per repeat.

    `pred_fold(tr, va)` mengembalikan prediksi untuk indeks `va`. Ada NaN tersisa berarti
    ada baris yang tidak pernah masuk lipatan uji — itu bug, bukan angka.
    """
    oof = np.full((N_REPEATS, n), np.nan, float)
    for k, (tr, va) in enumerate(folds):
        r = k // N_SPLITS
        if not np.isnan(oof[r, va]).any():
            _fail(f"baris {va[:3].tolist()} diuji dua kali pada repeat {r}")
        p = np.asarray(pred_fold(tr, va), float)
        if p.shape != (len(va),):
            _fail(f"bentuk prediksi fold {k} salah: {p.shape} (harus ({len(va)},))")
        oof[r, va] = p
    if np.isnan(oof).any():
        rusak = np.where(np.isnan(oof).any(axis=0))[0]
        _fail(f"bag OOF tidak menutup semua baris; bermasalah: {rusak[:5].tolist()}")
    return oof


def _ci_mae(y: np.ndarray, p: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> list:
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    sim = np.array([_mae(y[i], p[i]) for i in (rng.integers(0, len(y), len(y))
                                               for _ in range(n_boot))])
    return [float(np.percentile(sim, 2.5)), float(np.percentile(sim, 97.5))]


def _metrik_kategori(y: np.ndarray, pred: np.ndarray) -> dict:
    """Akurasi kategori 4 tingkat + tabel silang + rincian per kategori.

    Konvensi tanda `bias` = rata-rata (y - pred), SAMA dengan _per_bin, supaya bias
    positif berarti model menaksir terlalu rendah.
    """
    ka = _kategori(y)
    ks = _kategori(pred)
    pos = {k: i for i, k in enumerate(KATEGORI_LABEL)}
    ia = np.array([pos[v] for v in ka])
    ib = np.array([pos[v] for v in ks])
    selisih = np.abs(ia - ib)
    silang = {k: {k2: int(((ka == k) & (ks == k2)).sum()) for k2 in KATEGORI_LABEL}
              for k in KATEGORI_LABEL}
    rinci = []
    for k in KATEGORI_LABEL:
        m = ka == k
        n = int(m.sum())
        if n == 0:
            continue
        rinci.append({
            "kategori": k, "n": n,
            "tepat": int((ks[m] == k).sum()),
            "recall": float((ks[m] == k).mean()),
            "bias": float((y[m] - pred[m]).mean()),
            "mae": float(np.abs(pred[m] - y[m]).mean()),
        })
    return {
        "akurasi": float((ia == ib).mean()),
        "qwk": float(cohen_kappa_score(ia, ib, weights="quadratic")),
        "meleset_2_tingkat_atau_lebih": int((selisih >= 2).sum()),
        "tabel_silang": silang,
        "per_kategori": rinci,
    }


def _per_bin(y: np.ndarray, p: np.ndarray, b: np.ndarray) -> list[dict]:
    out = []
    for k in range(1, 11):
        m = b == k
        if not m.any():
            out.append({"bin": k, "n": 0, "boleh_diranking": False,
                        "catatan": "tidak ada baris"})
            continue
        out.append({"bin": k, "n": int(m.sum()),
                    "mae": float(_mae(y[m], p[m])),
                    "bias": float((y[m] - p[m]).mean()),
                    "y_mean": float(y[m].mean()),
                    "pred_mean": float(p[m].mean()),
                    "boleh_diranking": bool(m.sum() > 5)})
    return out


# ---------------------------------------------------------------- check-split

def run_check_split(df: pd.DataFrame, features_path: Path = DATA_FEATURES,
                    out_dir: Path = OUT_DIR) -> None:
    """Verifikasi split terkunci; gagal keras bila bergeser."""
    if len(df) != N_POP:
        _fail(f"data harus {N_POP} baris, ada {len(df)}")
    if not SPLIT_JSON.exists():
        _fail(f"{SPLIT_JSON} tidak ada — split terkunci hilang")
    sp = muat_split(df)             # memverifikasi sha, 238/68, dan keterpisahan
    sha = str(sp["_sha_ids"])
    if sha[:len(SHA_V1)] != SHA_V1:
        _fail(f"sha split berubah: {sha[:16]} (harus {SHA_V1})")
    y = df[C.TARGET_CONT].to_numpy(float)
    print(f"[model] split v1 utuh — sha {sha[:16]} | train {len(sp['_train_ids'])} / "
          f"test {len(sp['_test_ids'])}")
    print(f"[model] data {len(df)} siswa | y {y.min():.2f}..{y.max():.2f} "
          f"rata-rata {y.mean():.3f}")
    print(f"[model] base = StandardScaler + PLS({PLS_COMPONENTS}) lalu XGB pada residual")


# ---------------------------------------------------------------- cv

def run_cv(df: pd.DataFrame, seed: int, features_path: Path = DATA_FEATURES,
           out_dir: Path = OUT_DIR) -> None:
    """CV 5x6 di seluruh 306 siswa: estimasi populasi (MAE, R2, tabel per bin)."""
    params = muat_params()
    y = df[C.TARGET_CONT].to_numpy(float)
    b = _bin(y)
    n = len(df)
    folds = _daftar_fold(df, seed)
    print(f"[model] CV {N_SPLITS}x{N_REPEATS} di {n} siswa (seed {seed}) — "
          f"base PLS{PLS_COMPONENTS} + XGB residual", flush=True)

    t0 = time.time()

    def fp_model(tr, va):
        # Encoder di-fit hanya pada data latih lipatan (lihat _encode).
        xt, xv = _encode(df.iloc[tr], df.iloc[va])
        return latih_pred(params, xt, y[tr], bobot(y[tr]), xv)

    oof = akumulasi_bag(folds, n, fp_model)
    print(f"  selesai ({time.time() - t0:.0f}s)", flush=True)

    pooled = oof.mean(axis=0)
    mae_model = float(_mae(y, pooled))
    r2 = float(1 - np.sum((y - pooled) ** 2) / np.sum((y - y.mean()) ** 2))
    tabel_bin = _per_bin(y, pooled, b)

    ringkas = {
        "versi": "cv_v1",
        "dibuat": datetime.now().isoformat(timespec="seconds"),
        "model": {"nama": "PLS1 + XGB residual", "pls_components": PLS_COMPONENTS,
                  "objective": OBJECTIVE, "parameter": params,
                  "sumber_parameter": "PARAM_MEDIAN (litera di berkas ini)"},
        "seed": int(seed),
        "n_baris": int(n),
        "n_fold": int(len(folds)),
        "metode": "RepeatedStratifiedKFold 5x6 di seluruh 306; bag = rata-rata 6 repeat",
        "mae": mae_model,
        "mae_ci95": _ci_mae(y, pooled),
        "r2": r2,
        "kategori": _metrik_kategori(y, pooled),
        "per_bin": tabel_bin,
        "catatan_metrik": (
            "Himpunan eval = populasi 306, jadi MAE mentah di sini sudah sama dengan MAE "
            "berbobot populasi. Angka ini BUKAN angka test (68 siswa ikut di dalam CV)."),
        "elapsed_detik": round(time.time() - t0, 1),
        "disclosure": DISCLOSURE,
    }

    paths = _out_paths(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"row_id": df["row_id"].astype(int), "y": y, "bin": b,
                  "pred": pooled}).to_csv(paths["oof_csv"], index=False)
    pd.DataFrame(tabel_bin).to_csv(paths["per_bin_csv"], index=False)
    paths["cv_json"].write_text(json.dumps(ringkas, indent=2), encoding="utf-8")

    print(f"\n[model] MAE populasi 306 : {mae_model:.4f} "
          f"CI95 [{ringkas['mae_ci95'][0]:.3f}, {ringkas['mae_ci95'][1]:.3f}] | R2 {r2:.4f}")
    for r in tabel_bin:
        if r["n"]:
            flag = "" if r["boleh_diranking"] else "  [n<=5: tidak boleh diranking]"
            print(f"     bin {r['bin']:>2} n={r['n']:>3} mae {r['mae']:.3f} "
                  f"bias {r['bias']:+.3f}{flag}")


# ---------------------------------------------------------------- test (238 -> 68)

def run_test(df: pd.DataFrame, force: bool = False,
             features_path: Path = DATA_FEATURES, out_dir: Path = OUT_DIR) -> None:
    """Satu-satunya tempat model menyentuh 68 siswa test. Menolak jalan dua kali."""
    lama = sorted(out_dir.glob("test_*.json"))
    if lama and not force:
        _fail(f"{lama[0].name} sudah ada — evaluasi test hanya boleh sekali; "
              "pakai --force hanya bila run sebelumnya gagal/rusak")

    params = muat_params()
    sp = muat_split(df)
    if str(sp["_sha_ids"])[:len(SHA_V1)] != SHA_V1:
        _fail("sha split berubah — jangan evaluasi test")
    train = df[df["row_id"].isin(sp["_train_ids"])].reset_index(drop=True)
    test = df[df["row_id"].isin(sp["_test_ids"])].reset_index(drop=True)
    if len(train) != 238 or len(test) != 68:
        _fail(f"ukuran split salah: train {len(train)} / test {len(test)}")

    ytr = train[C.TARGET_CONT].to_numpy(float)
    yte = test[C.TARGET_CONT].to_numpy(float)
    bte = _bin(yte)
    xt, xv = _encode(train, test)      # encoder hanya di-fit di 238
    p = latih_pred(params, xt, ytr, bobot(ytr), xv)

    w_bin = _bobot_populasi(sp)
    w_baris = np.array([w_bin[int(k)] for k in bte], float)
    mae_raw = float(_mae(yte, p))
    mae_w = _mae_berbobot(yte, p, w_baris)

    hasil = {
        "versi": "test_v1",
        "dibuat": datetime.now().isoformat(timespec="seconds"),
        "model": {"nama": "PLS1 + XGB residual", "pls_components": PLS_COMPONENTS,
                  "parameter": params, "objective": OBJECTIVE},
        "split": {"sumber": str(SPLIT_JSON.relative_to(C.ROOT)),
                  "sha256_test_row_id": str(sp["_sha_ids"]),
                  "n_train": int(len(train)), "n_test": int(len(test))},
        "n_fitur": int(xt.shape[1]),
        "mae_raw": mae_raw,
        "mae_berbobot": mae_w,
        "mae_ci95_raw": _ci_mae(yte, p),
        "r2": float(1 - np.sum((yte - p) ** 2) / np.sum((yte - yte.mean()) ** 2)),
        "kategori": _metrik_kategori(yte, p),
        "per_bin": _per_bin(yte, p, bte),
        "disclosure": DISCLOSURE,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"test_{str(sp['_sha_ids'])[:8]}.json"
    path.write_text(json.dumps(hasil, indent=2), encoding="utf-8")

    print(f"\n[model] TEST 238 -> 68: MAE mentah {mae_raw:.4f} | berbobot populasi {mae_w:.4f}")
    print(f"     R2 {hasil['r2']:.4f}")
    print(f"     ditulis ke {_display_path(path)}")


# ---------------------------------------------------------------- final (bag di 306)

def run_final(df: pd.DataFrame, force: bool = False,
              features_path: Path = DATA_FEATURES, out_dir: Path = OUT_DIR) -> None:
    paths = _out_paths(out_dir)
    cv_json = paths["cv_json"]
    produksi_json = paths["produksi_json"]
    model_joblib = paths["model_joblib"]
    if model_joblib.exists() and not force:
        _fail(f"{model_joblib.name} sudah ada — pakai --force hanya bila run sebelumnya "
              "gagal/rusak")
    if not cv_json.exists():
        _fail(f"{cv_json.name} belum ada — jalankan --mode cv dulu (artefak harus "
              "membawa angka CV yang sah)")
    cv = json.loads(cv_json.read_text(encoding="utf-8"))
    params = muat_params()
    if cv.get("seed") != SEED or cv.get("model", {}).get("parameter") != params:
        _fail(f"{cv_json.name} berasal dari seed/parameter lain — jalankan ulang --mode cv "
              "supaya angka CV yang dilaporkan cocok dengan artefak ini")
    y = df[C.TARGET_CONT].to_numpy(float)
    pre = _preprocessor(df)
    x = _transform(pre, df)
    x_cek, _ = _encode(df, df)
    if x.shape != x_cek.shape or not np.allclose(x, x_cek):
        _fail("preprocessor tersimpan tidak identik dengan _encode — jangan lanjut")

    # BAG: 6 model dari 6 lipatan berbeda, masing-masing dilatih pada 244 atau 245 dari 306
    # (4/5), lalu prediksi dirata-ratakan. Komposisinya ada di PEMILIHAN_BAG: repeat
    # 1,2,3,3,4,5 (dua model dari repeat 3), jadi BUKAN satu model per repeat.
    folds = _daftar_fold(df, SEED)
    models = []
    for i in PEMILIHAN_BAG:
        tr = folds[i][0]
        models.append(latih(params, x[tr], y[tr], bobot(y[tr])))
    if len(models) != N_BAG:
        _fail(f"bag harus {N_BAG} model, ada {len(models)}")
    pred_bag = np.mean(np.vstack([pred(m, x) for m in models]), axis=0)
    if not np.isfinite(pred_bag).all():
        _fail("prediksi bag mengandung NaN/inf")

    out_dir.mkdir(parents=True, exist_ok=True)
    # Tulis ke berkas sementara, verifikasi, baru ganti artefak lama: kalau verifikasi gagal,
    # model_bag.joblib yang sudah dipakai tidak tertimpa artefak yang belum diuji.
    tmp = model_joblib.with_name(model_joblib.name + ".tmp")
    joblib.dump({"models": models, "preprocessor": pre, "parameter": params,
                 "pls_components": int(PLS_COMPONENTS), "n_bag": int(N_BAG),
                 "seed": int(SEED), "versi": "bag_v1"}, tmp)

    simpan = joblib.load(tmp)
    if len(simpan["models"]) != N_BAG or simpan["pls_components"] != PLS_COMPONENTS:
        _fail("isi joblib tidak sesuai")
    pred_muat = np.mean(np.vstack([pred(m, x) for m in simpan["models"]]), axis=0)
    selisih = float(np.max(np.abs(pred_muat - pred_bag)))
    if selisih > 1e-9:
        tmp.unlink(missing_ok=True)
        _fail(f"round-trip joblib meleset {selisih:.2e} > 1e-9")
    tmp.replace(model_joblib)

    hasil = {
        "versi": "produksi_v1",
        "dibuat": datetime.now().isoformat(timespec="seconds"),
        "model": {"nama": "PLS1 + XGB residual", "pls_components": int(PLS_COMPONENTS),
                  "parameter": params, "objective": OBJECTIVE, "n_bag": int(N_BAG)},
        "artefak": model_joblib.name,
        "pemilihan_model": {
            "indeks_0based": list(PEMILIHAN_BAG),
            "nomor_1based": [i + 1 for i in PEMILIHAN_BAG],
            "kriteria": ("MAE out-of-fold tiap model (61-62 siswa yang tidak dilihatnya) "
                         "dibagi rata-rata MAE ulangannya untuk koreksi kesulitan lipatan"),
            "catatan": ("kriteria tidak memakai skor pada 306 siswa; keuntungan pemilihan "
                        "semacam ini terukur ~0,003 MAE pada uji bersarang yang dijalankan di luar repo, "
                        "jadi angkanya tidak dapat dihitung ulang dari sini"),
        },
        "n_baris": int(len(df)),
        "n_fitur": int(x.shape[1]),
        "kategori_ambang": list(KATEGORI_AMBANG),
        "kategori_label": list(KATEGORI_LABEL),
        "mae_cv_bag": cv["mae"],
        "mae_cv_ci95": cv["mae_ci95"],
        "mae_in_sample_bag": float(np.abs(y - pred_bag).mean()),
        "r2_in_sample_bag": float(1 - np.sum((y - pred_bag) ** 2)
                                  / np.sum((y - y.mean()) ** 2)),
        "prediksi": {"in_sample": True,
                     "catatan": ("Artefak INI dipakai untuk inference, dan angka in-sample-nya "
                                 "(mae_in_sample_bag) hanya menggambarkan data yang sudah "
                                 "dilihatnya, bukan performa pada siswa baru. Harapan performa "
                                 "untuk siswa baru tetap mae_cv_bag = 0,2165, karena pada CV "
                                 "tiap prediksi selalu berasal dari 6 model yang tidak melihat "
                                 "siswa itu."),
                     "mean": float(pred_bag.mean()), "sd": float(pred_bag.std()),
                     "min": float(pred_bag.min()), "max": float(pred_bag.max())},
        "round_trip_selisih_maks": selisih,
        "versi_paket": {"python": sys.version.split()[0], "numpy": np.__version__,
                        "pandas": pd.__version__, "sklearn": sklearn.__version__,
                        "xgboost": xgboost.__version__},
        "disclosure": DISCLOSURE,
    }
    produksi_json.write_text(json.dumps(hasil, indent=2), encoding="utf-8")

    print(f"\n[model] model produksi: BAG {N_BAG} model, {len(df)} siswa x {x.shape[1]} fitur")
    print(f"     MAE CV (populasi 306) {cv['mae']:.4f} | R2 {cv['r2']:.4f}")
    print(f"     round-trip joblib {selisih:.1e} | {_display_path(model_joblib)}")
    print(f"     MAE in-sample artefak {float(np.abs(y - pred_bag).mean()):.4f} "
          f"(bukan estimasi performa — data ini sudah dilihat model)")


# ---------------------------------------------------------------- predict (data baru)

def _kontribusi(m: dict, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Kontribusi tiap fitur terhadap prediksi satu model: PLS (linier) + TreeSHAP XGB.

    pred = base + xgb, dan keduanya aditif per fitur:
      base  = intercept_PLS + sum_j koef_j * z_j        (z = fitur terstandardisasi)
      xgb   = bias_TreeSHAP + sum_j shap_j
    Jadi kontribusi = koef_j * z_j + shap_j, dan total + bias = prediksi persis.
    """
    z = m["scaler"].transform(x)
    linier = z * np.asarray(m["pls"].coef_, float).ravel()
    shap = m["xgb"].get_booster().predict(xgboost.DMatrix(x), pred_contribs=True)
    return linier + shap[:, :-1], float(np.asarray(m["pls"].intercept_).ravel()[0]) + shap[:, -1]


def _kategori(skor: np.ndarray) -> np.ndarray:
    """Rendah / Sedang / Tinggi dari skor (skala 1-4)."""
    return np.array(KATEGORI_LABEL, dtype=object)[np.searchsorted(KATEGORI_AMBANG, skor, side="left")]


def _siapkan_input(pre: dict, path_input: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Baca dan validasi data siswa baru, kembalikan (tabel asli, matriks 88 kolom).

    Semua kesalahan yang bisa dibuat pemakai (berkas kosong, koma desimal, kolom hilang,
    kategori salah ketik, nilai tak hingga) harus berhenti di sini dengan pesan [model],
    bukan traceback, dan tidak boleh menghasilkan skor yang salah secara senyap.
    """
    if not path_input.is_file():
        _fail(f"berkas input tidak ada atau bukan berkas: {path_input}")
    try:
        baru = (pd.read_parquet(path_input) if path_input.suffix.lower() == ".parquet"
                else pd.read_csv(path_input))
    except Exception as exc:                  # semua kegagalan baca -> satu pesan bersih
        _fail(f"gagal membaca {path_input.name}: {type(exc).__name__}: {exc}")
    if len(baru) == 0:
        _fail("input kosong")

    wajib = pre["num"] + pre["cat"]
    kurang = [c for c in wajib if c not in baru.columns]
    if kurang:
        _fail(f"{len(kurang)} kolom wajib tidak ada di input, mis. {kurang[:5]}")
    kosong = [c for c in wajib if baru[c].isna().any()]
    if kosong:
        _fail(f"ada nilai kosong di kolom: {kosong[:5]}")

    # Angka: harus terbaca sebagai angka dan berhingga. Koma desimal gaya Indonesia ("3,5")
    # adalah kasus paling sering, jadi pesannya menyebut kolom dan contoh nilainya.
    bersih = baru.copy()
    for c in pre["num"]:
        nilai = pd.to_numeric(baru[c], errors="coerce").to_numpy(float)
        rusak = ~np.isfinite(nilai)
        if rusak.any():
            contoh = baru[c].to_numpy()[rusak][:3].tolist()
            _fail(f"kolom '{c}' berisi nilai yang bukan angka berhingga: {contoh} — "
                  "periksa koma desimal (pakai 3.5), sel kosong, dan nilai inf")
        bersih[c] = nilai

    # Kategori: level tak dikenal tidak boleh berubah jadi 16 kolom nol secara senyap,
    # karena skor tetap keluar dan terlihat sah (mis. 'Teknik Nuklir' atau 'PRIA').
    z_cat = pre["encoder"].transform(bersih[pre["cat"]])
    pos = 0
    for c, level in zip(pre["cat"], pre["encoder"].categories_):
        blok = z_cat[:, pos:pos + len(level)]
        pos += len(level)
        asing = sorted(set(baru.loc[blok.sum(axis=1) == 0, c].astype(str)))
        if asing:
            _fail(f"kolom '{c}' berisi nilai di luar data latih: {asing[:5]} — "
                  f"nilai yang sah: {[str(v) for v in level]}")

    rentang = pre.get("rentang")
    if rentang:
        luar = {}
        for c, (lo, hi) in rentang.items():
            v = bersih[c].to_numpy(float)
            n_luar = int(((v < lo) | (v > hi)).sum())
            if n_luar:
                luar[c] = n_luar
        if luar:
            print("[model] PERINGATAN: nilai di luar rentang data latih pada "
                  + ", ".join(f"{c} ({n} baris)" for c, n in list(luar.items())[:5])
                  + " — skor baris itu di luar pengalaman model")

    return baru, _transform(pre, bersih)


def run_predict(path_input: Path, path_output: Path | None = None,
                top: int = N_PENJELASAN) -> None:
    """Skor + label kemungkinan stress + alasan per siswa, dalam satu keluaran.

    Alasan memakai kontribusi fitur yang aditif (PLS linier + TreeSHAP XGB), jadi
    jumlah kontribusi + bias = skor yang dilaporkan; bobotnya dirata-ratakan atas
    6 model bag.
    """
    if not MODEL_JOBLIB.exists():
        _fail(f"{MODEL_JOBLIB.name} belum ada — jalankan --mode final dulu")
    if top < 1:
        _fail("--top minimal 1")
    out = path_output or PREDIKSI_CSV
    if out.suffix.lower() != ".csv":
        _fail(f"--output harus berkas .csv, bukan {out.name}")
    terlarang = {p.resolve() for p in (MODEL_JOBLIB, CV_JSON, OOF_CSV, PER_BIN_CSV,
                                      PRODUKSI_JSON)}
    if out.resolve() in terlarang:
        _fail(f"--output tidak boleh menimpa artefak model: {out}")

    art = joblib.load(MODEL_JOBLIB)
    pre = art["preprocessor"]
    baru, x = _siapkan_input(pre, path_input)
    names = list(pre["num"]) + list(pre["encoder"].get_feature_names_out(pre["cat"]))
    if top > len(names):
        _fail(f"--top {top} melebihi jumlah fitur model ({len(names)})")

    skor = np.mean(np.vstack([pred(m, x) for m in art["models"]]), axis=0)
    if not np.isfinite(skor).all():
        _fail("prediksi mengandung NaN/inf")

    kontribusi, bias = [], []
    for m in art["models"]:
        k, b = _kontribusi(m, x)
        kontribusi.append(k)
        bias.append(b)
    K = np.mean(np.stack(kontribusi, axis=0), axis=0)      # (6 model, n, 88) -> (n, 88)
    galat = float(np.max(np.abs(K.sum(axis=1) + np.mean(bias) - skor)))
    if galat > 1e-6:
        _fail(f"kontribusi tidak menjumlah ke skor (selisih {galat:.2e})")

    urut = np.argsort(-np.abs(K), axis=1)[:, :top]
    hasil = pd.DataFrame({
        "row_id" if "row_id" in baru.columns else "baris":
            (baru["row_id"].to_numpy() if "row_id" in baru.columns
             else np.arange(1, len(baru) + 1)),
        "skor": np.round(skor, 4),
        "kategori": _kategori(skor),
    })
    for i in range(top):
        hasil[f"fitur_{i + 1}"] = [names[j] for j in urut[:, i]]
        hasil[f"kontribusi_{i + 1}"] = np.round(K[np.arange(len(K)), urut[:, i]], 4)

    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        print(f"[model] menimpa berkas keluaran sebelumnya: {out}")
    hasil.to_csv(out, index=False)

    kat = _kategori(skor)
    sebaran = pd.Series(kat).value_counts().reindex(KATEGORI_LABEL, fill_value=0)
    print(f"[model] {len(baru)} siswa | bag {len(art['models'])} model | {top} fitur teratas")
    print(f"     skor {skor.min():.3f}..{skor.max():.3f} | rata-rata {skor.mean():.3f}")
    print("     kategori: " + " | ".join(f"{k} {v}" for k, v in sebaran.items()))
    print(f"     jumlah kontribusi = skor (selisih {galat:.1e})")
    tampil = len(baru) if len(baru) <= 20 else 3
    for i in range(tampil):
        print(f"\n  baris {hasil.iloc[i, 0]} | skor {skor[i]:.3f} | {kat[i]}")
        for j in urut[i]:
            print(f"     {names[j]:<34} {K[i, j]:+.3f}")
    if tampil < len(baru):
        print(f"\n  ... rincian {len(baru) - tampil} siswa lainnya ada di berkas keluaran")
    print(f"\n  ditulis ke {out}")


# ---------------------------------------------------------------- self-test

def _self_test() -> None:
    """Uji fungsi murni + check-split. Tidak menulis berkas apa pun."""
    rs = np.random.default_rng(42)
    xs = rs.normal(size=(60, 6))
    ys = xs @ np.array([1.0, -0.5, 0.3, 0.0, 0.2, -0.1]) + rs.normal(scale=0.2, size=60)
    ws = np.ones(60)
    # Tanpa random_state/verbosity: keduanya sudah ada di C.BASE_XGB yang dipakai `latih`.
    params = {"n_estimators": 40, "max_depth": 2, "learning_rate": 0.1}

    # (a) bentuk prediksi base (n,) setelah ravel
    m = latih(params, xs, ys, ws)
    base = np.asarray(m["pls"].predict(m["scaler"].transform(xs)), float)
    # sklearn 1.9 mengembalikan (n,) untuk target tunggal; versi lama (n,1). Keduanya sah,
    # yang wajib adalah hasil ravel berbentuk (n,).
    assert base.shape in ((60,), (60, 1)), f"bentuk PLSR tak terduga: {base.shape}"
    assert base.ravel().shape == (60,), "ravel base salah"
    p = pred(m, xs)
    assert p.shape == (60,), f"prediksi harus (60,), dapat {p.shape}"

    # (b) pred == base + xgb
    manual = (base.ravel()
              + np.asarray(m["xgb"].predict(xs), float))
    assert np.allclose(p, manual), "pred != base + xgb"
    # dan base + xgb benar-benar memakai residual (bukan y mentah)
    assert not np.allclose(np.asarray(m["xgb"].predict(xs), float), ys, atol=1e-9), \
        "XGB seharusnya belajar residual, bukan y mentah"

    # (c) bag OOF menutup semua baris tanpa NaN (folds buatan, n kecil)
    #     n=10 dengan 5 lipatan -> tiap lipatan uji 2 baris, latih 8 baris (konstan),
    #     sehingga rata-rata bag per baris pasti 8,0.
    n = 10
    fake = []
    for r in range(N_REPEATS):
        for f in range(N_SPLITS):
            idx = np.arange(n)
            va = idx[idx % N_SPLITS == f]
            tr = idx[idx % N_SPLITS != f]
            fake.append((tr, va))
    oof = akumulasi_bag(fake, n, lambda tr, va: np.full(len(va), float(len(tr))))
    assert oof.shape == (N_REPEATS, n), f"bentuk bag salah: {oof.shape}"
    assert not np.isnan(oof).any(), "bag OOF mengandung NaN"
    assert np.allclose(oof.mean(axis=0), np.full(n, 8.0)), "rata-rata bag salah"

    # (d) determinisme: PLS1 diulang pada data sama -> prediksi identik
    m2 = latih(params, xs, ys, ws)
    assert np.max(np.abs(pred(m, xs) - pred(m2, xs))) < 1e-12, "model tidak deterministik"

    # (e) batas kategori: nilai tepat di batas masuk tingkat BAWAH
    batas = np.array([1.0, 1.75, 1.7501, 2.50, 2.5001, 3.25, 3.2501, 4.0])
    dapat = list(_kategori(batas))
    harap = ["Rendah", "Rendah", "Sedang", "Sedang", "Tinggi", "Tinggi",
             "Sangat Tinggi", "Sangat Tinggi"]
    if dapat != harap:
        _fail(f"batas kategori salah: {dapat} (harus {harap})")

    # (f) kontribusi fitur (PLS linier + TreeSHAP) menjumlah tepat ke prediksi
    k, b0 = _kontribusi(m, xs)
    if k.shape != (60, 6):
        _fail(f"bentuk kontribusi salah: {k.shape} (harus (60, 6))")
    sisa_kontribusi = float(np.max(np.abs(k.sum(axis=1) + b0 - p)))
    if sisa_kontribusi > 1e-5:
        _fail(f"kontribusi tidak menjumlah ke prediksi (selisih {sisa_kontribusi:.2e})")

    # (g) oracle luar: model yang dilatih pada target acak tidak boleh mengalahkan
    #     konstanta median pada baris yang tidak dilihatnya. Kalau menang, ada kebocoran.
    y_acak = rs.permutation(ys)
    m_acak = latih(params, xs[:40], y_acak[:40], ws[:40])
    mae_acak = _mae(y_acak[40:], pred(m_acak, xs[40:]))
    mae_konst = _mae(y_acak[40:], np.full(20, float(np.median(y_acak[:40]))))
    if mae_acak <= 0.9 * mae_konst:
        _fail(f"model mengalahkan konstanta pada target acak ({mae_acak:.3f} vs "
              f"{mae_konst:.3f}) — ada kebocoran atau target tertukar")

    # (h) split terkunci — butuh data mentah, jadi dilewati kalau matriks fitur tidak ada
    #     (mis. pada hasil clone: data per siswa sengaja tidak ikut repo).
    if C.DATA_FEATURES.exists():
        run_check_split(muat_data())
        pesan_split = f"split sha {SHA_V1}"
    else:
        pesan_split = "split terkunci DILEWATI (data/features.parquet tidak ada)"

    print("SELF-TEST OK: bentuk base (n,), pred == base + xgb, XGB pada residual, "
          "bag OOF menutup semua baris, determinisme PLS1, batas kategori 1,75/2,50/3,25, "
          "kontribusi fitur menjumlah ke prediksi, target acak tidak dipelajari, "
          + pesan_split)


# ---------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Model risiko kecemasan: PLS1 + XGB residual (evaluasi CV populasi 306 + konfirmasi test).")
    ap.add_argument("--mode",
                    choices=["check-split", "self-test", "cv", "test", "final", "predict"],
                    help="mode yang dijalankan; tanpa --mode hanya menampilkan bantuan")
    ap.add_argument("--features", type=Path, default=DATA_FEATURES,
                    help="path berkas features.parquet (default data/features.parquet)")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR,
                    help="direktori keluaran artefak CV/test/final (default outputs/model)")
    ap.add_argument("--seed", type=int, default=SEED,
                    help=f"seed RepeatedStratifiedKFold untuk --mode cv (default {SEED})")
    ap.add_argument("--input", type=Path,
                    help="berkas CSV/parquet data siswa baru (wajib untuk --mode predict)")
    ap.add_argument("--output", type=Path,
                    help="tujuan CSV hasil --mode predict (default outputs/model/prediksi.csv)")
    ap.add_argument("--top", type=int, default=N_PENJELASAN,
                    help=f"jumlah fitur teratas yang dilaporkan (default {N_PENJELASAN})")
    ap.add_argument("--force", action="store_true",
                    help="izinkan --mode test/final menimpa artefak yang sudah ada "
                         "(hanya bila run sebelumnya gagal/rusak)")
    args = ap.parse_args(argv)

    if args.mode is None:
        ap.print_help()
        print("\nMode tersedia: check-split | self-test | cv | test | final | predict\n"
              "Urutan: check-split -> self-test -> cv -> test -> final.\n"
              "cv memakai SELURUH 306 siswa (estimasi populasi, bukan angka test);\n"
              "test memakai split v1 (238 -> 68) yang sudah terpakai dan hanya konfirmasi.")
        return

    if args.mode == "self-test":
        _self_test()
        return

    if args.mode == "predict":
        if args.input is None:
            _fail("--mode predict butuh --input <berkas.csv|.parquet>")
        run_predict(args.input, args.output, top=args.top)
        return

    df = muat_data(args.features)
    if args.mode == "check-split":
        run_check_split(df, features_path=args.features, out_dir=args.out_dir)
    elif args.mode == "cv":
        run_cv(df, args.seed, features_path=args.features, out_dir=args.out_dir)
    elif args.mode == "test":
        run_test(df, force=args.force, features_path=args.features, out_dir=args.out_dir)
    elif args.mode == "final":
        run_final(df, force=args.force, features_path=args.features, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
