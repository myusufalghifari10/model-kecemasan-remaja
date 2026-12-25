# Model Risiko Kecemasan Remaja

Prediksi skor kecemasan siswa SMK dari 76 variabel dasariah: 58 item mentah (18 item faktor
tekanan, 18 coping, 10 perilaku sehat, 12 dukungan lingkungan), 13 skor faktor, umur, dan 4
variabel demografi. Setelah penjabaran menjadi 88 kolom. Target `y_kontinu` = rata-rata 20
item kecemasan (skala 1–4).

Data: 306 siswa, survei cross-sectional. Lihat `docs/codebook.md`.

## Ruang lingkup

Dokumen ini **laporan teknis pembangunan model**, bukan naskah publikasi. Data yang dipakai
adalah data sekunder yang diberikan peneliti, sehingga pemilihan instrumen, prosedur
sampling, izin, dan persetujuan responden berada di luar cakupan dokumen ini dan dilaporkan
pada naskah penelitian. Dokumen analisis sebelumnya yang dibandingkan di §1.1 dan §5 juga
materi peneliti yang tidak diterbitkan; angka yang dikutip darinya dicatat di
`outputs/model/perbandingan_regresi.json`.

## Model

Dua tahap, keduanya dilatih **di dalam lipatan** pada data latih lipatan saja:

1. **Tulang punggung linier**: `StandardScaler` + `PLSRegression(n_components=1)`.
   Satu komponen PLS adalah arah yang memaksimalkan kovarians dengan y: poros "distres
   umum" yang stabil pada 88 fitur Likert yang saling berkorelasi. Dengan begitu pohon
   hanya perlu mempelajari simpangannya, bukan memprediksi y dari nol.
2. **XGBoost** (`objective = reg:absoluteerror`) pada residual `y − base`, dengan bobot per
   bin skor kecemasan: `min(3, akar(median jumlah bin / jumlah bin itu))`, lalu dinormalkan
   rata-rata 1 dan dihitung dari lipatan latih saja.

Prediksi akhir = `base + XGB`.

## Hasil

| metrik | CV 5×6 (306 siswa) |
|---|---|
| **MAE** | **0,2165** (CI95 0,196–0,237) |
| **R²** | **0,6305** |
| **akurasi kategori** | **68,3%** (QWK 0,647) |

Ketiga baris itu disimpan di `cv.json`, bersama tabel per bin (kelemahan
di ekor), tabel silang kategori, dan rincian per kategori (n, tepat, recall, MAE, bias
dengan konvensi `y − pred` seperti tabel per bin). Metrik lain tidak dipersistenkan.

Artefak yang dipakai untuk inference adalah bag 6 model di `model_bag.joblib`. Pada 306
siswa yang sudah dilihatnya, MAE-nya **0,1288** (R² 0,8502): angka ini ikut dicatat di
`produksi.json` hanya sebagai penanda artefak, **bukan** performa. Harapan performa untuk
siswa baru tetap **0,2165**, karena pada CV setiap prediksi selalu berasal dari 6 model
yang belum pernah melihat siswa itu.

Sebagai pembanding, analisis regresi berganda sebelumnya (9 faktor) mencapai R² 0,398 secara
in-sample. Angka itu tidak bisa direproduksi dari data ini (16 kombinasi skor coping/dukungan
yang wajar memberi R² in-sample 0,473–0,566), jadi yang dihitung ulang adalah regresi 9 faktor
yang sama dengan protokol yang sama: MAE CV **0,2469**, R² CV **0,534**; lihat
`src/bandingkan_regresi.py` dan `outputs/model/perbandingan_regresi.json`. Varian terbaik itu
dipilih dari 16 kandidat pada lipatan yang sama, jadi keuntungannya ada di pihak regresi.

Diagnosis per bin (CV): error terkonsentrasi di ekor. Bin 9 (n=6) MAE 0,415 dengan bias
+0,383; bin 8 (n=9) MAE 0,291 dengan bias +0,291. Model menaksir terlalu rendah pada siswa
berisiko tinggi.

## 30 model untuk mengukur, 6 model untuk produksi

- **Pengukuran**: CV 5 lipat × 6 ulangan = 30 model. Setiap siswa diprediksi oleh 6 model
  yang tidak pernah melihatnya; 1.836 prediksi dirata-ratakan menjadi 306 prediksi. Dari
  sinilah angka 0,2165 berasal.
- **Produksi**: 6 model: **#8, #11, #17, #20, #24, #26**. Dipilih dengan kriteria
  out-of-fold: tiap model dinilai hanya pada 61–62 siswa yang tidak dilihatnya, lalu MAE itu
  dibagi rata-rata MAE ulangannya untuk meredam tingkat kesulitan lipatan. Kriteria ini
  tidak memakai skor pada 306 siswa yang menjadi data latih model, jadi bukan pemilihan
  berdasarkan hafalan. Keuntungan pemilihan semacam ini terukur **±0,003 MAE** pada uji
  bersarang yang dijalankan di luar repo, yang berjalan pada level MAE sekitar 0,245–0,249
  (memilih di separuh siswa buta, dinilai di separuh lain: 0,2454 vs 0,2485 untuk bag
  kanonik, menang 383/500). Skrip uji itu tidak disertakan,
  jadi kedua angka tersebut tidak dapat dihitung ulang dari repo. Estimasi performa untuk
  siswa baru tetap 0,2165.
  Dua catatan jujur: (a) komposisinya bukan "satu model per ulangan": model #8/#11/#17/
  #20/#24/#26 berasal dari ulangan 1,2,3,3,4,5, jadi dua model dari ulangan 3 dan tidak ada
  dari ulangan 0; masing-masing tetap dilatih pada 244 atau 245 dari 306 siswa (4/5).
  (b) Kriterianya memakai prediksi out-of-fold di seluruh 306 siswa, protokol yang sama
  dengan CV.

## Prediksi, kategori, dan alasan (satu keluaran)

`--mode predict` mengeluarkan tiga hal sekaligus, tanpa opsi tambahan:

1. **skor**: taksiran skor kecemasan (skala 1–4), rata-rata bag 6 model;
2. **kategori**: Rendah / Sedang / Tinggi / Sangat Tinggi;
3. **fitur_1..n + kontribusi_1..n**: fitur yang paling mendorong skor itu (default 5).

Skema kategori: empat tingkat, tiga ambang, sama dengan dokumen analisis sebelumnya.

| kategori | batas | n |
|---|---|---|
| Rendah | ≤ 1,75 | 115 |
| Sedang | 1,75 – 2,50 | 153 |
| Tinggi | 2,50 – 3,25 | 35 |
| Sangat Tinggi | > 3,25 | 3 |

> Ambang 1,75 / 2,50 / 3,25 **bukan** hasil pencarian pada data model: ketiganya
> mereproduksi tabel kategori dokumen analisis sebelumnya secara persis (115 / 153 / 35 / 3),
> dan kecocokan itu diperiksa `python src/uji_ambang.py`. Karena ambang tetap, angka kategori
> tidak mengandung optimisme pemilihan ambang.
> Harganya: kelas Sangat Tinggi hanya 3 siswa (recall 1 dari 3), kelas Tinggi 35 siswa
> (recall 46%), dan prediksi memampat ke tengah (sebaran prediksi 102 / 166 / 37 / 1). Untuk
> penandaan operasional dipakai batas 2,50 (38 siswa), bukan 3,25.

Akurasi kategori pada CV (prediksi OOF tiap siswa dibanding kategorinya yang sebenarnya):
**68,3% tepat**, 31,7% meleset satu tingkat, tidak ada yang meleset dua tingkat, **QWK 0,647**
(CI95 0,574–0,710). Recall tiap tingkat 70% / 73% / 46% / 33%.

### Cara kontribusinya dihitung

Model = `base + XGB`, dan keduanya aditif:

- bagian **PLS** linier → kontribusi eksak `koefisien × nilai terstandardisasi`;
- bagian **XGBoost** pada residual → TreeSHAP bawaan XGBoost (`pred_contribs`), tanpa
  library tambahan.

Jumlah semua kontribusi + bias = skor yang dilaporkan (diperiksa setiap run, selisih
~2e-07), dan kontribusinya dirata-ratakan atas 6 model bag. Kontribusi positif menaikkan
skor, negatif menurunkan. Ini menjelaskan model, bukan sebab-akibat; fitur yang saling
berkorelasi juga berbagi kredit secara arbitrer, jadi jangan menafsirkan selisih kecil
antar item sebagai fakta.

Keluaran `outputs/model/prediksi.csv`:
`row_id, skor, kategori, fitur_1, kontribusi_1, …, fitur_n, kontribusi_n`.

## Isi repo

```
src/train.py            model + protokol evaluasi + inferensi (6 mode)
src/config.py           nama kolom, path, seed
src/build_features.py   data mentah .sav -> matriks fitur (tahap 1, aturan cleaning)
src/bandingkan_regresi.py     regresi 9 faktor di protokol yang sama
src/buat_manifest.py    sha256 berkas + angka utama -> manifest.json
src/uji_ambang.py       verifikasi ambang 4 tingkat + metrik kategori -> uji_ambang.json
src/uji_tambahan.py     MAE per ulangan, kalibrasi, bootstrap, varian SOSIAL3, tebak
                        rata-rata, sensitivitas duplikat dan status orang tua, F/adj.R2/VIF
                        -> uji_tambahan.json
outputs/model/model_bag.joblib     artefak siap pakai: bag 6 model (6 MB)
outputs/model/cv.json   hasil CV populasi 306: MAE+CI95, R², akurasi kategori + QWK, per bin,
                        tabel silang + rincian per kategori
outputs/model/per_bin.csv
outputs/model/produksi.json        spesifikasi artefak produksi + ambang kategori
outputs/model/perbandingan_regresi.json   16 varian regresi 9 faktor + baris yang dipakai
outputs/model/manifest.json        sha256 tiap berkas + angka utama (deterministik)
outputs/model/uji_ambang.json      ambang 4 tingkat, kecocokan dengan dokumen sebelumnya, metrik kategori
outputs/model/uji_tambahan.json    angka pendukung laporan: per ulangan, bootstrap, varian
                                   SOSIAL3, tebak rata-rata, sensitivitas duplikat dan status orang tua,
                                   statistik regresi (F, adj. R2, VIF)
data/split_v1.json      sidik jari pembagian data (sha 1d5f63efb7d61488), bukan dasar penilaian
docs/codebook.md        definisi variabel, aturan pembersihan, asumsi yang perlu dikonfirmasi
docs/Laporan-Model-Kecemasan-Remaja.docx   laporan teknis (20 halaman) untuk pembaca non-teknis
reports/report.qmd      laporan literate Quarto terparameterisasi (dataset: synthetic / real)
scripts/generate_synthetic.py   generator data dummy sintetis .sav untuk reproduksi publik
scripts/render_report.py        perender report.qmd -> report.html (synthetic atau real)
scripts/verify_real.py          verifikasi ekivalensi pipeline data asli (lokal pemilik data)
metadata/checksums.sha256       sidik jari SHA-256 data mentah privat dan split_v1.json
metadata/README.md              dokumentasi verifikasi checksum dan ketersediaan data
config.toml             konfigurasi deklaratif pipeline (dataset, seed, CV, ambang, fitur)
pixi.toml               definisi lingkungan & task reproduksi Pixi
pixi.lock               kunci versi paket terpin (linux-64, osx-arm64, osx-64, win-64)
requirements.txt        versi paket dipatok (termasuk pyreadstat untuk membaca .sav)
.github/workflows/reproduce.yml alur CI GitHub Actions untuk uji reproduksi otomatis
CITATION.cff            metadata sitasi standar CFF 1.2.0
LICENSE                 lisensi terpisah (kode MIT, dokumentasi CC-BY-4.0, data privat)
```

Tidak ikut repo (berisi jawaban per siswa, data mentah, atau artefak hasil eksekusi lokal):
`data/raw/`, `data/features.parquet`, `outputs/model/oof.csv`, `outputs/model/prediksi*.csv`,
`outputs/reproduce_demo/`, dan `outputs/reproduce_real/`. Karena data
mentah dan matriks fiturnya tidak ikut, `--mode cv`, `--mode test`, dan `--mode final` pada
data asli hanya bisa dijalankan secara lokal oleh pemilik data yang memiliki `data/raw/*.sav`; dari situ
`python src/build_features.py` membangun ulang matriks fiturnya. `--mode predict` tetap jalan
dari hasil clone karena artefak model sudah ikut repo. sha256 berkas privat dicatat di
`manifest.json`, jadi pemilik data bisa mencocokkan berkas yang dipakai di sini.

## Reproduksibilitas dengan Pixi

Lingkungan terpin (Python 3.14, Quarto, Papermill, Matplotlib, dan 8 pustaka numerik/ML dari `conda-forge`)
didefinisikan di `pixi.toml` dan dikunci di `pixi.lock` untuk `linux-64`, `osx-arm64`, `osx-64`,
dan `win-64`. Seluruh parameter pipeline (termasuk switch `dataset = "synthetic"` vs `"real"`,
seed, jumlah lipatan CV, ambang kategori, bobot bin, daftar fitur, dan ukuran data sintetis)
diatur secara deklaratif di `config.toml`, dan checksum SHA-256 data mentah serta split
terkunci dicatat di `metadata/checksums.sha256`.

```bash
git clone https://github.com/myusufalghifari10/model-kecemasan-remaja.git
cd model-kecemasan-remaja
pixi install --locked       # pasang lingkungan sesuai pixi.lock
pixi run self-test          # uji fungsi murni model
pixi run manifest-check     # cocokkan sha256 berkas publik dengan manifest.json
pixi run reproduce          # jalankan pipeline penuh pada data sintetis + render laporan Quarto
pixi run clean-demo         # hapus artefak sementara outputs/reproduce_demo/
pixi run lint-citation      # validasi metadata CITATION.cff
pixi run reproduce-real     # khusus lokal pemilik data: pipeline penuh + verifikasi + laporan data asli
pixi run clean-real         # hapus artefak lokal outputs/reproduce_real/
pixi run verify-real        # khusus lokal pemilik data: verifikasi ekivalensi data asli di /tmp
```

### Hardware dan Waktu Eksekusi (Hardware Requirements)

Pipeline ini tidak memerlukan GPU. Spesifikasi minimum hardware: CPU 2 core, RAM 4 GB, dan
ruang disk sekitar 2 GB untuk lingkungan Pixi. Pada laptop atau runner GitHub Actions standar
(`ubuntu-latest`), `pixi run reproduce` selesai dalam sekitar 25 sampai 45 detik setelah
lingkungan terpasang.

### Keluaran yang Diharapkan (Expected Outputs)

Perintah `pixi run reproduce` menjalankan seluruh alur secara bersih dari awal (data sintetis,
ekstraksi fitur, CV 5x6, bag produksi, perbandingan 16 varian regresi, verifikasi ambang, uji
tambahan, dan render laporan literate Quarto `reports/report.qmd`) ke direktori ter-gitignore
`outputs/reproduce_demo/`:

- `outputs/reproduce_demo/synthetic_raw.sav` (dataset sintetis berbentuk `(306, 87)`)
- `outputs/reproduce_demo/features.parquet` (matriks fitur 79 kolom)
- `outputs/reproduce_demo/cv.json`, `oof.csv`, `per_bin.csv`
- `outputs/reproduce_demo/produksi.json`, `model_bag.joblib`
- `outputs/reproduce_demo/perbandingan_regresi.json`, `uji_ambang.json`, `uji_tambahan.json`
- `outputs/reproduce_demo/report.html` (laporan HTML mandiri dari `reports/report.qmd` dengan tabel, grafik ber-caption dan alt text, serta versi perangkat lunak)

Berkas di `outputs/model/` disimpan sebagai ringkasan agregat beku dan artefak inferensi dari
data asli privat (yang tidak dapat dibagikan), sedangkan seluruh hasil eksekusi reproduksi
publik ditulis ke `outputs/reproduce_demo/` sehingga `git status` tetap bersih.

Catatan penting tentang reproduksi publik dan privat:

- Jalur reproduksi publik satu-satunya adalah data dummy sintetis dari
  `scripts/generate_synthetic.py` (dipanggil oleh `pixi run reproduce`, output ke
  `outputs/reproduce_demo/` dengan banner peringatan *Data sintetis* pada `report.html`).
- Data sintetis tersebut **hanya** memverifikasi eksekusi pipeline komputasional dan
  penanganan skema kolom, **bukan** mereproduksi angka empiris data asli yang dilaporkan
  di `outputs/model/*.json` atau `outputs/model/per_bin.csv`.
- Jalur simetris `pixi run reproduce-real` bersifat lokal saja untuk pemilik data privat:
  menjalankan pipeline yang identik pada `data/raw/*.sav` ke direktori
  ter-gitignore `outputs/reproduce_real/`, memverifikasi ekivalensi terhadap `outputs/model/*`,
  dan merender `reports/report.qmd` dengan parameter `-P dataset:real` menjadi
  `outputs/reproduce_real/report.html` (dengan banner *Data asli privat: jangan dibagikan*).
- `pixi run verify-real` bersifat lokal saja: apabila berkas privat di `data/raw/*.sav`
  tidak tersedia, perintah ini keluar dengan pesan skip tanpa mengubah `outputs/model/*`.
  Pada build `conda-forge` (Pixi), perbedaan OpenBLAS/GCC terhadap wheel PyPI asal
  menghasilkan selisih floating-point kecil (`|delta MAE| ~ 0,00013`, OLS `<= 1e-14`),
  sedangkan eksekusi di lingkungan `.venv` asal (`.venv/bin/python scripts/verify_real.py --mode exact`)
  memverifikasi drift tepat `0.0` pada seluruh artefak.

## Ketersediaan Data (Data Availability Statement)

Data survei mentah (`data/raw/*.sav`), matriks fitur turunan (`data/features.parquet`), dan
prediksi out-of-fold tingkat responden (`outputs/model/oof.csv`) merupakan catatan privat
klien/partisipan yang **tidak** didistribusikan dalam repositori ini (sidik jari SHA-256
tercatat di `metadata/checksums.sha256` dan `outputs/model/manifest.json`). Karena alasan
kerahasiaan klien dan privasi responden, **tidak** tersedia jalur permintaan akses data
publik (no public data-request route) untuk repositori ini.

## Sitasi (How to Cite)

Apabila Anda menggunakan kode atau pipeline ini, silakan kutip (cite) memakai metadata di
`CITATION.cff`:

> Alghifari, M. Y. (2026). *Model Prediksi Tingkat Kecemasan Remaja (SMK)* (v1.1.0).
> GitHub: https://github.com/myusufalghifari10/model-kecemasan-remaja

## Lisensi (License)

- **Kode sumber**: **MIT License** (lihat berkas `LICENSE`, Copyright (c) 2026 Muhammad Yusuf Alghifari).
- **Teks dan dokumentasi** (`README.md`, `docs/codebook.md`, `reports/report.qmd`): **CC-BY-4.0** (Creative Commons Attribution 4.0 International).
- **Data survei privat**: **All rights reserved / restricted** (tidak didistribusikan dalam repositori ini dan tidak tercakup oleh lisensi MIT maupun CC-BY-4.0).

## Menjalankan

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt

python src/build_features.py              # .sav -> data/features.parquet (butuh data mentah)
python src/build_features.py --check      # buktikan hasilnya identik dengan berkas yang dipakai
python src/train.py --mode check-split   # verifikasi split terkunci
python src/train.py --mode self-test     # uji fungsi murni
python src/train.py --mode cv            # CV 5x6 -> outputs/model/cv.json
python src/train.py --mode final         # bag 6 model -> model_bag.joblib
python src/train.py --mode predict --input siswa_baru.csv   # skor + label + alasan
python src/bandingkan_regresi.py         # regresi 9 faktor, protokol sama -> JSON
python src/buat_manifest.py              # sha256 + angka utama -> manifest.json
python src/buat_manifest.py --check      # cocokkan berkas dengan manifest tersimpan
python src/uji_ambang.py                 # verifikasi ambang 4 tingkat + metrik kategori (privat)
python src/uji_tambahan.py               # angka pendukung laporan -> uji_tambahan.json (privat)
```

`--mode predict` membutuhkan CSV/parquet dengan 76 kolom input model (72 numerik + 4
kategorikal) memakai nama kolom yang sama seperti `data/features.parquet`; kolom `row_id`
opsional. Keluaran default `outputs/model/prediksi.csv`.

Satu berkas bisa memuat berapa pun siswa: 5.000 siswa diproses dalam hitungan detik (bag 6
model + kontribusi fitur untuk semuanya). Rincian fitur di layar hanya dicetak untuk 3
siswa pertama supaya layar tidak penuh; seluruh siswa ada di berkas CSV keluaran.

`--mode cv` dan `--mode final` membutuhkan `data/features.parquet` (306 × 82: 76 kolom
input → 88 setelah one-hot, plus target) yang tidak disertakan karena memuat jawaban per
siswa.

## Peta verifikasi

Setiap angka yang dilaporkan bisa ditelusuri ke satu berkas, kecuali yang ditandai "di luar
repo" (uji bersarang pemilihan bag: 0,2454 vs 0,2485). "Privat" = butuh data mentah yang
tidak ikut repo.

| Klaim | Bukti | Cara periksa |
|---|---|---|
| 306 siswa; 76 kolom input; target = rata-rata 20 item | `src/build_features.py` (privat: `features.parquet`) | `python src/build_features.py --check` |
| MAE CV 0,2165 [0,196; 0,237]; R² 0,6305; 68,3% kategori; QWK 0,647 | `outputs/model/cv.json` | baca JSON; hitung ulang `--mode cv` (privat) |
| MAE in-sample bag 0,1288; R² 0,8502 | `outputs/model/produksi.json` | `--mode final` (privat) |
| Error per bin; rincian per kategori | `outputs/model/per_bin.csv`, `cv.json → kategori` | baca berkas (privat untuk hitung ulang) |
| Berkas split tidak berubah | `data/split_v1.json` + `SHA_V1` di `train.py` | `--mode check-split` (privat) |
| 6 model produksi #8/#11/#17/#20/#24/#26 | `produksi.json → pemilihan_model`, `train.py → PEMILIHAN_BAG` | baca dua berkas |
| Regresi 9 faktor: MAE CV 0,2469, R² 0,534 | `outputs/model/perbandingan_regresi.json` | `python src/bandingkan_regresi.py` (privat) |
| Ambang 1,75/2,50/3,25: QWK 0,647, akurasi 68,3%; n 115/153/35/3 sama dengan dokumen sebelumnya; ambang tetap, jadi tidak ada uji bersarang ambang. `bias_prevalensi` di sana adalah selisih proporsi kelas, bukan `mean(y-pred)` seperti di Tabel 7 (`cv.json`) | `outputs/model/uji_ambang.json` | `python src/uji_ambang.py` (privat) |
| MAE per ulangan 0,2158-0,2273 (rata-rata 0,2204); kalibrasi 0,93; CI QWK 0,574-0,710; varian SOSIAL3 0,2178/0,2192/0,2229; F(9,296) 42,86, adj. R2 0,553, VIF 1,12-1,71 | `outputs/model/uji_tambahan.json` | `python src/uji_tambahan.py` (privat) |
| Angka ↔ berkas yang menghasilkannya | `outputs/model/manifest.json` | `python src/buat_manifest.py --check` |

Tanpa data mentah, yang bisa diperiksa langsung dari hasil clone: seluruh angka di `cv.json`,
`produksi.json`, `perbandingan_regresi.json`, `uji_ambang.json`, `manifest.json`, plus `--mode
self-test` dan `--mode predict` pada CSV sendiri. Yang tidak bisa: menghitung ulang angkanya.

## Catatan pembacaan

- 0,2165 adalah estimasi **populasi**: himpunan evaluasi CV = seluruh 306 siswa.
- Tidak ada angka uji di repo ini maupun di laporan. Berkas split tetap disimpan untuk
  memeriksa integritas data, tetapi tidak dipakai menilai model.
- Ada **dua baris duplikat** (row_id 53 dan 55, identik di seluruh 76 kolom input dan nilai
  y-nya) yang sengaja tidak dihapus agar N tetap 306. Pada 10 dari 30 model CV, satu kembar
  ada di data latih dan satunya di data uji, sehingga MAE CV sedikit optimistis: tanpa kedua
  baris itu MAE menjadi **0,2179** (batas atas, bukan hasil retrain).
- Urutan kolom pada berkas input **tidak** berpengaruh; kolom dipilih berdasarkan nama.
  Yang berpengaruh: nama kolom, skala nilai, dan level kategori. Level kategori di luar data
  latih sekarang ditolak dengan pesan, tidak lagi berubah menjadi dummy nol secara senyap.
- Tabel per bin (lebar 0,25) dan tabel kategori (empat tingkat) memakai batas yang tidak
  berimpit: `1,75` sudah **Rendah** padahal sudah masuk **bin 4**, dan `2,50` sudah **Sedang**
  padahal sudah masuk **bin 7**. Jangan membaca tabel bin sebagai tabel kategori.
- Bin 10 hanya 3 siswa (bin 9: 6, bin 8: 9). MAE per bin untuk bin dengan n ≤ 5 dilaporkan
  tetapi tidak boleh diranking.
- Kategori adalah pembagian skor prediksi pada ambang tetap, bukan model klasifikasi
  tersendiri. Ambang ditetapkan dari dokumen sebelumnya, bukan dipilih untuk keputusan
  penyaringan; untuk keperluan triase, batas 2,50 (38 siswa, 12,4%) adalah penanda awal,
  bukan diagnosis.
