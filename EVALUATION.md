# EVALUATION.md — Desain Eksperimen, Validasi, dan Protokol Audit Error

Dokumen ini menjadi acuan tunggal untuk `src/evaluate.py`. Tidak boleh ada metrik di laporan akhir yang dihitung di luar protokol ini.

---

## 1. Skema Validasi Ganda (Tanpa Random Split!)

### A. Validasi Utama — Expanding Window Temporal CV (Rolling-Origin)
Setiap fold melatih model hanya pada masa lalu dan menguji satu tahun penuh di masa depan, dengan seluruh statistik anomali/persentil/scaler di-`fit` **eksklusif pada `train`**:

| Fold | Rentang Train | Tahun Test | Tujuan Pengujian |
| :--- | :--- | :--- | :--- |
| **Fold 1** | 2015 – 2018 | **2019** | Uji ekstrem kering (El Niño lemah + IOD positif kuat) |
| **Fold 2** | 2015 – 2020 | **2021** | Uji tahun basah (La Niña) — cek tidak terlalu banyak *false alarm* |
| **Fold 3** | 2015 – 2022 | **2023** | Uji ekstrem kering kuat (El Niño 2023) |
| **Fold 4 (Hold-out)** | 2015 – 2024 | **2025 – 2026** | Uji data terbaru (tergantung kelengkapan bulan 2026) |

> **Gap Rule Multi-Horizon:** Untuk horizon `h` bulan (misal `h = 3`), pastikan baris terakhir di `train` yang targetnya `t + h` jatuh ke tahun `test` **dibuang dari `train`** (*embargo/purge gap* = `h` bulan) agar tidak ada satu pun informasi masa depan bocor melintasi batas tahun!

### B. Validasi Pendukung — Spatial Block CV (4–5 Blok Wilayah Kalteng)
- Bagi seluruh grid gambut Kalimantan Tengah menjadi 4–5 blok spasial kompak (berdasarkan zona kabupaten atau klaster geografis Timur–Barat–Selatan–Tengah).
- Latih pada `K-1` blok, uji pada 1 blok yang disembunyikan sepenuhnya.
- **Tujuan:** Membuktikan model mempelajari hubungan hidrologi-iklim, bukan sekadar menghafal `grid_id` atau koordinat.

---

## 2. Metrik Wajib

### A. Metrik Regresi (Untuk Setiap Horizon `h = 1, 2, 3, 4`)
1. **RMSE & MAE** (dilaporkan pada skala anomali z-score dan skala asli $m^3/m^3$), dilengkapi **Selang Kepercayaan 95% ($Z = 1{,}96$)** lintas grid/musim sebagai bentuk *estimasi selang*.
2. **Koefisien Determinasi ($R^2 = 1 - \text{SSE}/S_{yy}$) pada Anomali** — tampilkan progres kenaikan $R^2$ dari `Simple OLS` → `Multiple OLS` → `Ridge` → `XGBoost` (jangan hanya $R^2$ nilai mentah yang mudah tinggi karena siklus musim).
3. **Forecast Skill Score (SS) terhadap Baseline:**
   $$SS_{\text{pers}} = 1 - \frac{\text{MSE}_{\text{model}}}{\text{MSE}_{\text{persistence}}}, \qquad SS_{\text{clim}} = 1 - \frac{\text{MSE}_{\text{model}}}{\text{MSE}_{\text{climatology}}}$$
   - `SS > 0`: model lebih baik dari baseline.
   - `SS <= 0`: model **gagal** mengalahkan baseline naif pada horizon tersebut.
4. **Kalibrasi Ketidakpastian (Quantile `Q10, Q50, Q90` — Estimasi Selang Non-Parametrik):**
   - **Pinball Loss** (rata-rata untuk `0.10, 0.50, 0.90`).
   - **Empirical Coverage (80% Interval `Q10–Q90`):** Idealnya ~75%–85% observasi nyata jatuh di dalam `[Q10, Q90]`.
   - **Mean Interval Width (`Q90 - Q10`):** Menjaga *trade-off* ketajaman selang vs cakupan (selaras konsep estimasi selang).

### B. Metrik Klasifikasi Turunan & Rule Extractor (Entropy / Information Gain)
Target biner turunan didefinisikan **objektif** sebagai kejadian `SM_anom_aktual <= P15` (15% kondisi terkering historis per grid pada data train):
- **PR-AUC (*Precision-Recall AUC*):** Metrik utama karena kejadian ekstrem tidak seimbang (~15%).
- **Recall (Detection Rate) & F2-Score:** Memprioritaskan pencegahan gagal deteksi kekeringan parah.
- **Brier Score:** Mengukur kualitas probabilitas keterlampauan ambang.
- **Surrogate Decision Tree (`criterion="entropy"`, `max_depth=3`):** Laporkan *Information Gain* root/node utama, 4–6 aturan keputusan (`JIKA ... MAKA ...`), serta perbandingan Recall/PR-AUC pohon tunggal vs XGBoost.
- *(Catatan: Jangan jadikan Raw Accuracy sebagai metrik utama — wajib jelaskan bahaya class imbalance jika akurasi mentah tinggi).*

### C. Analisis *Forecast Skill Decay* (`h = 1 → 2 → 3 → 4`)
Plot garis `h` (sumbu X) vs `SS_clim`, `SS_pers`, dan `PR-AUC` (sumbu Y) untuk menjawab **RQ1**: *"Sampai berapa bulan ke depan model masih layak dipakai sebagai peringatan dini?"*

---

## 3. Validasi Eksternal Independen: VIIRS Hotspot Lift

Tanpa pernah memasukkan VIIRS ke fitur/label:
1. Untuk setiap bulan uji pada musim kemarau (Juni–Oktober) dan keseluruhan tahun, urutkan semua grid gambut dari prediksi paling kering ke paling basah.
2. Hitung **Top-20% Hotspot Capture Rate (Recall@20%)** dan **Lift@20%**:
   $$\text{Capture@20\%} = \frac{\text{Total hotspot VIIRS di 20\% grid diprediksi paling kering}}{\text{Total hotspot VIIRS di seluruh grid gambut}}$$
   $$\text{Lift@20\%} = \frac{\text{Capture@20\%}}{0.20}$$
3. Bandingkan `Capture@20%` antara `h = 1, 2, 3, 4` terhadap tebakan acak (20%, `Lift = 1.0`).
4. Lakukan **uji sensitivitas ambang** (`P10`, `P15`, `P20`) untuk menunjukkan pemilihan kelas kerawanan berdasar bukti.

---

## 4. Audit Error Terpilah & Bedah *False Negative*

1. **Tabel Error Terpilah:** Pisahkan metrik menurut (a) Musim Kemarau (Jun–Okt) vs Musim Hujan (Nov–Mei), (b) Tahun Ekstrem (2019, 2023) vs Normal/Basah, dan (c) Peta spasial MAE per grid.
2. **Protokol Bedah 10 *False Negative* Terbesar:**
   - Ambil 10 kejadian `(grid_id, month)` dengan `hotspot_count` VIIRS tertinggi tetapi model memprediksi kondisi "Rendah/Sedang" (tidak kering ekstrem).
   - Catat koordinat, proporsi gambut, nilai hujan CHIRPS 60 hari, anomali aktual vs prediksi, lalu klasifikasikan dugaan penyebabnya:
     - **Tipe A — Error Hidrologi/Data:** Hujan lokal tidak tertangkap CHIRPS atau gambut sangat terdrainase kanal (variabel laten).
     - **Tipe B — Batas Domain:** Sulutan/pembukaan lahan saat tanah masih relatif lembap atau deteksi panas non-gambut.
