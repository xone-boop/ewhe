# SPEC.md — Kontrak Teknis & Batas Ilmiah Proyek

**Judul Kerja:** Pemodelan Spasial-Temporal Multi-Horizon Anomali Kekeringan Lahan Gambut untuk Pemetaan Kerawanan Terbakar di Kalimantan Tengah Berbasis Data Terbuka  
**Wilayah Studi:** Provinsi Kalimantan Tengah, Indonesia  
**Unit Analisis:** Grid spasial ~9–10 km (`EPSG:6933`, EASE-Grid 2.0) × Bulan (`YYYY-MM`)  
**Rentang Waktu:** April 2015 – Desember 2026 (mengikuti ketersediaan awal NASA SMAP L4; diverifikasi hingga bulan lengkap terbaru)

---

## 1. Inversi Target & Batas Klaim

### Apa yang Dimodelkan
Model memprediksi **anomali kelembapan tanah gambut (`SM_anom`)** pada **1, 2, 3, dan 4 bulan ke depan (`h = 1, 2, 3, 4`)** secara langsung (*Direct Multi-Step Forecasting*), kemudian mengonversinya menjadi **Indeks Kerawanan Kekeringan Gambut** berbasis persentil historis per grid.

### Batas Klaim yang Wajib Dipatuhi di Seluruh Laporan & Kode
- **YA:** Memprediksi kondisi kekeringan fisik bahan bakar gambut (*fuel flammability/dryness*) dan rentang ketidakpastiannya (`Q10`–`Q90`).
- **YA:** Mengukur sejauh mana horizon waktu (`h = 1..4` bulan) masih memiliki daya prediksi (*Forecast Skill*) melampaui baseline klimatologi dan persistensi.
- **TIDAK:** Tidak memprediksi kepastian titik api atau kejadian kebakaran (faktor pemicu manusia/sulutan tidak diobservasi).
- **TIDAK:** Tidak menuduh atau mengatribusikan kebakaran kepada perusahaan, kelompok masyarakat, atau pihak tertentu.

---

## 2. Variabel Terkunci (6 Kelompok Fitur + 1 Target + 1 Validator Eksternal)

### A. Target (`y`) — Pilih 1 setelah Uji Korelasi Tahap 2
- **Utama:** **NASA SMAP L4 Global 3-hourly 9 km** (`sm_rootzone` 0–100 cm vs `sm_surface` 0–5 cm, diagregasi bulanan di GEE). Pemilihan final antara `sm_rootzone` atau `sm_surface` dikunci di Fase 2 berdasarkan korelasi empiris terhadap hotspot VIIRS pada tahun ekstrem 2019 & 2023.
- **Fallback Terdokumentasi (hanya jika SMAP L4 gagal diakses/diekstrak):** **ERA5-Land Monthly Aggregated** (`volumetric_soil_water_layer_1` / `layer_2`, ~10 km), dengan syarat curah hujan tetap diambil dari sumber independen (CHIRPS) dan keterbatasan reanalisis ditulis jujur.
- **Bentuk Target Numerik:** Anomali z-score kelembapan tanah pada bulan `t + h` relatif terhadap rata-rata & simpangan baku bulan kalender tersebut (di-`fit` **hanya dari data train** tiap fold).

### B. Enam Kelompok Fitur Prediktor (`X`, diukur ketat pada `<= t`)
1. **Memori Hidrologi Lokal:** `sm_lag0` (bulan `t`), `sm_lag1` (`t-1`), `sm_lag2` (`t-2`), `sm_anom_lag0`, `sm_delta_1m` (`sm(t) - sm(t-1)`).
2. **Konteks Spasial Tetangga (*Spatial Lag*):** Rata-rata `sm_anom` dan `rain_30d` dari grid tetangga (*Queen contiguity*, 8 arah) pada bulan `t`.
3. **Pasokan Air (CHIRPS Daily ~5,5 km):** Akumulasi curah hujan 30, 60, dan 90 hari hingga akhir bulan `t`, plus jumlah hari kering (*dry days* `< 1 mm/hari` dalam 30 hari terakhir) dan anomali hujan 60 hari.
4. **Permintaan Penguapan Atmosfer (ERA5-Land Monthly ~10 km):** Suhu udara 2m (`t2m`), *Vapor Pressure Deficit* (`VPD` dihitung dari `t2m` dan *dewpoint* `d2m`), serta rata-rata rolling 60 hari (`VPD_60d`).
5. **Karakteristik Fisik Lahan Gambut (Statis — GFW/CIFOR):** Proporsi luas gambut dalam sel grid (`peat_fraction`, 0–1) dan kelas kedalaman gambut jika tersedia merata. *(Catatan: tidak disebut "kesuburan tanah").*
6. **Sinyal Iklim Makro & Musiman (NOAA PSL):** Indeks ENSO (**ONI**) dan Indian Ocean Dipole (**DMI**) pada `t`, `t-1`, `t-2` bulan, serta encoding siklik kalender (`month_sin`, `month_cos`) dan 2 fitur interaksi fisik (`rain_anom_60d * peat_fraction`, `vpd_60d / (rain_30d + 1)`).

### C. Validator Eksternal (BUKAN Fitur & BUKAN Label Training)
- **NASA FIRMS VIIRS 375m (S-NPP / NOAA-20):** Agregasi jumlah hotspot bulanan (`hotspot_count`, kepercayaan nominal+tinggi) per sel grid, dipakai **eksklusif** untuk uji *Hotspot Capture Rate (Lift)* dan bedah kasus *False Negative*.

### D. Variabel yang Sengaja Dibuang
- **Jarak kanal/sungai OSM:** Bias *Missing Not At Random* (MNAR) parah di wilayah gambut terpencil.
- **MODIS NDVI/NDMI:** Tutupan awan & kabut asap ekstrem menciptakan kekosongan tidak acak dan risiko *reverse lag*.
- **Water Table (TMA) lapangan:** Tidak tersedia merata dalam bentuk grid spasial provinsi; diposisikan jujur sebagai **variabel laten**.

---

## 3. Model & Desain Eksperimen Terkunci

- **Baseline Wajib (Berjenjang dari Linear Sederhana → Berganda → Regularisasi):**
  1. `Persistence`: prediksi `SM_anom(t + h) = SM_anom(t)`.
  2. `Climatology`: prediksi `SM_anom(t + h) = 0.0` (rata-rata historis bulan kalender tersebut).
  3. `Simple Linear Regression (OLS 1 fitur)`: misal hanya memakai `sm_anom_lag0` (jembatan langsung ke materi Regresi Linier Sederhana).
  4. `Multiple Linear Regression (OLS)`: 6 kelompok fitur + cetak persamaan eksplisit $\hat{Y} = b_0 + b_1 X_1 + \dots + b_k X_k$ untuk `h = 1` (jembatan langsung ke Regresi Linier Berganda).
  5. `Ridge Regression`: baseline linear ter-regularisasi (menangani multikolinearitas fitur lag/rolling).
- **Model Utama:**
  - **XGBoost Regressor** — dilatih terpisah per horizon `h ∈ {1, 2, 3, 4}`:
    - Point prediction (`reg:squarederror`)
    - Quantile prediction (`reg:quantileerror`, `alpha ∈ {0.10, 0.50, 0.90}`) — implementasi modern dari *estimasi selang*.
- **Model Interpreter Pendukung (Surrogate Rule Extractor — Jembatan C4.5/ID3):**
  - `DecisionTreeClassifier(criterion="entropy", max_depth=3)` dilatih pada kelas kerawanan biner (`Kering Ekstrem <= P15` vs `Tidak`) untuk menghasilkan **4–6 Aturan Keputusan (`JIKA ... AND ... MAKA ...`)** berbasis *Entropy & Information Gain* yang mudah dibaca masyarakat/MPA.
- **Validasi Ganda Wajib:**
  1. **Expanding Window Temporal CV** (uji wajib tahun kering ekstrem **2019** dan **2023**, tahun basah **2021**, dan hold-out **2025/2026**).
  2. **Spatial Block CV** (4–5 blok geografis/zona kabupaten Kalimantan Tengah).
