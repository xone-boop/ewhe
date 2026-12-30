# ARCHITECTURE.md — Arsitektur Sistem, Skema Data, dan Peta Integrasi MCP

---

## 1. Alur Data Ujung-ke-Ujung (End-to-End Pipeline)

```text
[Sumber Terbuka]
  ├── GFW / CIFOR Peatlands (Poligon)  ──┐
  ├── Google Earth Engine (GEE):         │
  │     • SMAP L4 9km (Target utama)     ├──► 01_build_master_grid.py (EPSG:6933)
  │     • CHIRPS Daily 5.5km (Hujan)     │    02_gee_extract.py (reduceRegions → CSV)
  │     • ERA5-Land 10km (t2m, d2m)      │
  ├── NOAA PSL (ONI, DMI bulanan)        ├──► 03_clean_and_merge.py
  └── NASA FIRMS VIIRS 375m (Validator) ─┘          │
                                                    ▼
                                     data/processed/kalteng_panel.parquet
                                                    │
                                      [Pytest Gate: test_no_leakage.py]
                                                    │
                                                    ▼
                                       04_features.py (Lag, Rolling, VPD,
                                                       Spatial Neighbor, Fold-Safe Anomaly)
                                                    │
                                                    ▼
                                       05_train_evaluate.py (h = 1, 2, 3, 4;
                                        Persistence, Climatology, Ridge,
                                        XGBoost MSE + Quantile Q10/Q50/Q90;
                                        Expanding Window CV + Spatial Block CV;
                                        VIIRS Lift & False Negative Audit)
                                                    │
                                                    ▼
                                       outputs/metrics/*.json & *.csv
                                                    │
                                                    ▼
                                       06_plots.py (Peta & Grafik 300 DPI)
                                                    │
                                                    ▼
                                       outputs/figures/*.png (Siap Laporan & Jurnal)
```

---

## 2. Struktur Modul Kode (`src/`)

| File | Tanggung Jawab Tunggal | Output Utama |
| :--- | :--- | :--- |
| `configs/project.yaml` | Parameter terkunci (CRS, ambang gambut, daftar fold, horizon `[1,2,3,4]`, seed) | Konfigurasi reproducible |
| `src/01_build_master_grid.py` | Membuat Master Grid ~9–10 km Kalteng di `EPSG:6933`, menghitung `land_fraction`, `peat_fraction`, `spatial_block_id`, dan daftar tetangga (*Queen contiguity*) | `data/processed/master_grid.gpkg` + `grid_neighbors.parquet` |
| `src/02_gee_extract.py` | Menjalankan agregasi bulanan SMAP L4, CHIRPS (total + dry days), dan ERA5-Land (`t2m`, `d2m`) per grid di server GEE dan mengekspor CSV | `data/raw/gee_*.csv` |
| `src/03_clean_and_merge.py` | Cleaning fisik, gabung NOAA ONI/DMI + agregasi bulanan VIIRS (kolom terpisah), cek duplikasi & *hydrological sanity* | `data/processed/kalteng_panel.parquet` |
| `src/04_features.py` | Hitung VPD, lag lokal, rolling 30/60/90 hari, spatial neighbor lag, encoding musiman, serta fungsi **fold-safe** anomali & persentil | Modul library (dipanggil di dalam fold CV!) |
| `src/05_train_evaluate.py` | Orkestrasi *Expanding Window CV* (dengan *embargo gap* `h` bulan) & *Spatial Block CV* untuk `h=1..4`, hitung semua metrik, SHAP, *VIIRS Lift*, dan daftar 10 *False Negative* | `outputs/metrics/summary_metrics.csv`, `predictions_oof.parquet`, `false_negatives.csv` |
| `src/06_plots.py` | Merender 5–6 gambar 300 DPI konsisten warna & tipografi siap tempel di laporan/jurnal | `outputs/figures/*.png` |

---

## 3. Skema Tabel Panel Bersih (`kalteng_panel.parquet`)

Estimasi ukuran: ~350–450 grid gambut × ~130–140 bulan ≈ **45.000–65.000 baris** (~10–25 MB di Parquet, sangat ringan untuk RAM 8 GB).

| Kolom | Tipe | Peran | Catatan Kualitas |
| :--- | :--- | :--- | :--- |
| `grid_id` | `string` | Primary Key (1) | Unik per sel ~9–10 km (`EPSG:6933`) |
| `year_month` | `date` (tgl 1) | Primary Key (2) | Bulanan kontinu tanpa lompatan |
| `spatial_block_id` | `int8` | Validasi | 0..4 untuk *Spatial Block CV* |
| `peat_fraction` | `float32` | Fitur Statis | Rentang `[0.20, 1.00]` setelah filter |
| `sm_rootzone` / `sm_surface` | `float32` | Sumber Target & Lag | Rentang fisik `(0.0, 1.0)` $m^3/m^3$ |
| `rain_30d`, `dry_days_30d` | `float32` | Fitur Dinamis | `rain_30d >= 0`, `0 <= dry_days_30d <= 31` |
| `t2m_c`, `d2m_c`, `vpd_kpa` | `float32` | Fitur Dinamis | `vpd_kpa >= 0`, `d2m_c <= t2m_c + 0.5` |
| `oni`, `dmi` | `float32` | Fitur Makro | NOAA PSL bulanan |
| `viirs_hotspot_count` | `int32` | **Validator Eksternal** | **DILARANG** masuk `X` atau `y`! |

---

## 4. Peta Ekosistem MCP & Tooling

Berdasarkan audit GemBridge Hub pada workspace `D:\belajar`:
- **MCP Direct Aktif:** `context7` (dokumentasi library terkini), `fast` (pencarian/edit/run checks cepat), `sequential-thinking` (perancangan & debugging terstruktur), `fetch` (verifikasi URL/katalog data), `gemini-api-docs`.
- **MCP Catalog Aktif:** `chrome-devtools` (38 tools browser), `memory` (knowledge graph 9 tools).
- **MCP Belum Expose Tool (abaikan untuk proyek ini):** `graphify` (0 tools), `rea` (0 tools).
- **Superpowers:** Belum terpasang sebagai skill terpisah di GemBridge; alur kerjanya diadopsi penuh via `AGENTS.md` + `WORKFLOW_ORDER.md`.
