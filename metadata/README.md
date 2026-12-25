# Metadata & Provenance

Direktori ini mencatat integritas dan asal-usul data tanpa menyertakan jawaban mentah responden.

- `checksums.sha256`: sidik jari SHA-256 untuk berkas survei mentah privat (`data/raw/INPUT DATA  (1).sav`, 306 siswa SMK, format SPSS `.sav`), matriks fitur turunan (`data/features.parquet`), dan split terkunci (`data/split_v1.json`).
- **Akses data mentah**: berkas `.sav` dan `features.parquet` bersifat privat (kerahasiaan klien dan privasi responden) dan tidak dibagikan di repositori publik. Tidak tersedia jalur permintaan data publik.
- **Data sintetis untuk reproduksi publik**: perintah `pixi run reproduce` membangkitkan dataset SPSS sintetis berbentuk identik `(306, 87)` lewat `scripts/generate_synthetic.py` (seed `2026` di `config.toml`) tanpa membaca berkas privat apa pun.
