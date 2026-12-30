# WORKFLOW_ORDER.md — Urutan Eksekusi Step-by-Step (Dari Awal Sampai Akhir)

Dokumen ini mengunci **urutan jalan kode & kerja** agar tidak loncat-loncat. Setiap fase punya **Gate (Syarat Lulus)** — dilarang lanjut ke fase berikutnya sebelum Gate fase saat ini hijau.

---

## Fase 0 — Setup Environment & Proteksi Repo (Hari 1)
1. Buat virtual environment & install `requirements.txt`.
2. Inisialisasi Git (`git init`) dan verifikasi `.gitignore` memblokir `.env`, kredensial GCP/GEE, serta `data/raw/*`.
3. Daftar & aktifkan akses **Google Earth Engine (Noncommercial)** lalu tes `ee.Initialize(project=...)`.
4. Jalankan `pytest -q` untuk memastikan tes dasar hijau.
- **Gate 0:** `pytest -q` lulus, `ee.Initialize()` sukses tanpa error.

## Fase 1 — Akuisisi Data Nyata & Master Grid (Hari 1–3)
1. Unduh data eksternal ke `data/raw/` (catat URL + tanggal unduh di `data/README_DATA.md`):
   - Batas administrasi Provinsi Kalimantan Tengah & poligon gambut (GFW / CIFOR).
   - Indeks iklim bulanan **NOAA ONI** dan **DMI**.
   - Arsip hotspot **NASA FIRMS VIIRS 375m** (2015–2026) untuk Kalimantan Tengah.
2. Jalankan `src/01_build_master_grid.py`:
   - Buat grid ~9–10 km di `EPSG:6933`.
   - Hitung `land_fraction`, `peat_fraction`, `spatial_block_id` (4–5 blok), dan daftar tetangga (`Queen contiguity`).
   - Cek uji sensitivitas jumlah grid pada `peat_fraction >= 0.15 / 0.20 / 0.30` lalu kunci angkanya di `configs/project.yaml`.
3. Jalankan `src/02_gee_extract.py`:
   - Ekstrak bulanan **SMAP L4 (`sm_rootzone`, `sm_surface`)**, **CHIRPS Daily (`rain_30d`, `dry_days_30d`)**, dan **ERA5-Land (`t2m`, `d2m`)** memakai `reduceRegions` ke Master Grid.
- **Gate 1:** Semua file CSV/GeoPackage nyata ada di disk (bukan dummy), `grid_id` cocok 100% antar layer, rentang tanggal 2015–2025/2026 lengkap.

## Fase 2 — Cleaning, Penguncian Target, & Tes Anti-Leakage (Hari 4–6)
1. Jalankan `src/03_clean_and_merge.py`:
   - Bersihkan nilai mustahil secara fisik (tanpa menghapus anomali El Niño).
   - Hitung `vpd_kpa` dari `t2m_c` dan `d2m_c` (Tetens formula).
   - Gabung NOAA ONI/DMI dan agregasi bulanan `viirs_hotspot_count` (kolom terpisah!).
   - Simpan `data/processed/kalteng_panel.parquet`.
2. **Audit EDA & Fungsi Deskripsi Wajib (Manusia + Agent):**
   - Hasilkan tabel statistik deskriptif (**Mean, Median, Q1/Q2/Q3, Range, Varians, Standar Deviasi**) + histogram untuk variabel inti (`sm_rootzone`, `rain_60d`, `vpd_kpa`, `peat_fraction`) antara musim kemarau vs hujan, dilengkapi ringkasan *pengetahuan* domain.
   - Cek tanda korelasi hidrologi (`rain_60d` vs SM positif, `vpd_kpa` vs SM negatif, `SM_anom` vs VIIRS negatif).
   - Bandingkan korelasi `sm_rootzone` vs `sm_surface` terhadap VIIRS pada 2019 & 2023 → **kunci 1 target utama** di `configs/project.yaml`.
3. Implementasikan `src/04_features.py` (lag lokal, rolling 30/60/90 hari, spatial neighbor lag, dan transformasi anomali **fold-safe**).
4. Lengkapi & jalankan `tests/test_no_leakage.py`.
- **Gate 2:** `pytest -q` lulus 100%, tidak ada duplikat `(grid_id, year_month)`, korelasi fisik sesuai arah, dan 1 target utama terkunci.

## Fase 3 — Training & Validasi Multi-Horizon `h = 1..4` (Hari 7–10)
1. Jalankan `src/05_train_evaluate.py` untuk **Expanding Window Temporal CV** (Fold 2019, 2021, 2023, 2025/2026) dengan *embargo gap* `h` bulan:
   - Latih baseline berjenjang: `Persistence`, `Climatology`, `Simple OLS (1 fitur)`, `Multiple OLS (6 kelompok fitur + cetak persamaan eksplisit h=1)`, `Ridge`, lalu model utama `XGBoost (MSE)`.
   - Latih `XGBoost Quantile (Q10, Q50, Q90)` dan hitung Selang Kepercayaan 95% ($Z=1.96$) untuk rata-rata error lintas grid/musim.
   - Latih 1 *surrogate rule extractor* (`DecisionTreeClassifier(criterion="entropy", max_depth=3)`) pada kelas `Kering Ekstrem <= P15` untuk mengekstrak 4–6 aturan keputusan (`JIKA ... MAKA ...`).
2. Jalankan **Spatial Block CV** (4–5 blok wilayah) tanpa fitur koordinat mentah.
3. Simpan semua hasil resmi ke `outputs/metrics/` (`summary_metrics.csv`, `ols_equation_h1.json`, `decision_rules_entropy.txt`, `predictions_oof.parquet`).
- **Gate 3:** Tidak ada indikasi leakage (R² anomali realistis, bukan 0.99 di `h=3`), `Skill Score` terhadap `Persistence` dan `Climatology` tercatat jelas per horizon, dan *coverage* `[Q10, Q90]` terukur.

## Fase 4 — Konversi Kerawanan, VIIRS Lift, SHAP, & Bedah *False Negative* (Hari 11–13)
1. Konversi prediksi kontinu ke 4 kelas kerawanan berbasis **Persentil Historis per Grid** (di-fit di train).
2. Hitung **VIIRS Capture@20% & Lift@20%** untuk setiap horizon `h = 1..4` + uji sensitivitas ambang `P10 / P15 / P20`.
3. Hitung **SHAP** untuk `h = 1` vs `h = 3` (melihat pergeseran dominasi dari memori tanah lokal ke sinyal iklim ONI/DMI).
4. Ekspor **10 kasus *False Negative* terbesar** (`outputs/metrics/false_negatives.csv`) untuk dibedah penyebabnya (hidrologi/kanal laten vs sulutan manusia).
- **Gate 4:** Semua tabel angka akhir terkunci di `outputs/metrics/`.

## Fase 5 — Visualisasi 300 DPI & Penulisan Laporan IMRAD (Hari 14–16)
1. Jalankan `src/06_plots.py` untuk menghasilkan minimal 5 gambar 300 DPI di `outputs/figures/`:
   - `fig1_master_grid_peat.png` (Peta Kalteng + Master Grid + `peat_fraction` + blok spasial)
   - `fig2_skill_decay_horizons.png` (Kurva `Skill Score` & `PR-AUC` untuk `h = 1..4`)
   - `fig3_viirs_hotspot_lift.png` (Grafik *Capture Rate / Lift* hotspot VIIRS lintas kelas kerawanan)
   - `fig4_vulnerability_uncertainty_map.png` (Peta berdampingan kerawanan & lebar ketidakpastian `Q90-Q10` pada puncak kemarau 2023)
   - `fig5_shap_comparison_h1_h3.png` (Perbandingan SHAP `h=1` vs `h=3`)
2. Tulis draf laporan akhir sesuai kerangka di `RESEARCH_PLAN.md`, sinkronkan seluruh angka langsung dari `outputs/metrics/`.
- **Gate 5:** Seluruh gambar terbaca jelas (font, legenda, skala, north arrow/koordinat), angka teks 100% cocok dengan JSON/CSV.

## Fase 6 — Final Audit, Git Push Bersih, & Kesiapan UAS (Hari 17–18)
1. Cek `git status` — pastikan nol kredensial & nol file mentah besar ikut ter-stage.
2. Verifikasi ulang setiap sitasi di `LITERATURE_NOTES.md` sebelum masuk daftar pustaka.
3. Jalankan `pytest -q` terakhir, `git push`, dan finalisasi PDF laporan sebelum 20 Januari 2027.
