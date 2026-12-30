# RESEARCH_PLAN.md — Rencana Penelitian, Sprint UAS, dan Jalur Jurnal

**Tanggal Mulai:** 31 Desember 2026  
**Target Selesai Sebelum UAS:** 18 Januari 2027 (buffer 19 Januari 2027)

---

## 1. Pertanyaan Penelitian (Research Questions)

1. **RQ1 (Akurasi & Horizon Keterprediksian):** Seberapa jauh ke depan (`h = 1, 2, 3, 4` bulan) anomali kekeringan tanah gambut skala grid (~9–10 km) di Kalimantan Tengah dapat diprediksi melampaui baseline *Persistence* dan *Climatology* hanya memakai data satelit dan indeks iklim terbuka?
2. **RQ2 (Generalisasi Spasial & Ekstrem Iklim):** Seberapa konsisten performa XGBoost saat diuji pada tahun kekeringan ekstrem (El Niño/IOD 2019 & 2023) serta pada blok wilayah gambut yang tidak dilihat saat pelatihan (*Spatial Block CV*)?
3. **RQ3 (Validitas Domain — Inversi Target):** Berapa persen titik panas nyata (NASA VIIRS 375m) yang tertangkap pada 20% grid teratas yang diprediksi paling kering 1–3 bulan sebelumnya, tanpa pernah melatih model memakai data kebakaran?
4. **RQ4 (Ketidakpastian & Keterbatasan):** Di wilayah mana ketidakpastian prediksi (`Q90 - Q10`) dan *false negative* paling tinggi, serta faktor laten apa (kanal drainase, sulutan manusia) yang menjelaskannya?

---

## 2. Kontribusi Autentik (Tugas Kuliah + Potensi Jurnal)

1. **Direct Multi-Horizon Predictability (1–4 bulan)** pada skala grid provinsi (~9–10 km) yang mengukur *Forecast Skill Decay* secara objektif.
2. **Pemutusan *Circularity* Data** lewat pemisahan sumber hujan (CHIRPS), penguapan atmosfer (ERA5-Land VPD), iklim makro (NOAA ONI/DMI), dan target observasi mikrogelombang (SMAP L4).
3. **Kuantifikasi Ketidakpastian Spasial** (*Quantile Regression* `Q10/Q50/Q90`) agar peta tidak memberi ilusi kepastian palsu.
4. **Validasi Independen Lintas-Modalitas** memakai *VIIRS Hotspot Lift* dan bedah terstruktur *false negative*.

---

## 3. Tingkatan Ruang Lingkup (Scope Tiers)

### Tier 1 — Versi Minimum (WAJIB Selesai Sebelum 13 Jan 2027)
- Provinsi Kalimantan Tengah, Master Grid ~9–10 km (`EPSG:6933`), filter grid gambut bersih.
- Data nyata 2015–2025/2026 lengkap (SMAP L4 / fallback ERA5-Land + CHIRPS + ERA5-Land VPD + GFW Peat + NOAA + VIIRS).
- Statistik deskriptif lengkap (Mean, Median, Kuartil, Varians, Std, Histogram) + pipeline fitur anti-leakage + `pytest` hijau.
- Evaluasi `h = 1, 2, 3, 4` (`Persistence`, `Climatology`, `Simple OLS`, `Multiple OLS` + persamaan `h=1`, `Ridge`, `XGBoost MSE`) pada *Expanding Window CV*.
- Uji *VIIRS Hotspot Lift* dan 3 peta/grafik utama 300 DPI.

### Tier 2 — Versi Kuat (Target Utama — Sebelum 17 Jan 2027)
- Semua Tier 1 + **Quantile XGBoost (`Q10, Q50, Q90`)** beserta evaluasi *Pinball Loss*, *Coverage*, dan Selang Kepercayaan 95% ($Z=1.96$).
- **Surrogate Decision Tree (`criterion="entropy"`, `max_depth=3`)** menghasilkan 4–6 aturan keputusan (`JIKA ... MAKA ...`).
- **Spatial Block CV** (4–5 blok wilayah Kalteng).
- Peta berdampingan **Kerawanan + Arsiran Ketidakpastian**.
- Analisis **SHAP** (`h=1` vs `h=3`) + bedah **10 kasus *False Negative* terbesar**.

### Tier 3 — Bonus Jurnal (Jika Sisa Waktu > 2 Hari)
- Pembanding tabular kedua (**LightGBM**).
- **3 Skenario Analog Iklim** (Basah 2021, Normal, Kering Ekstrem 2019/2023) memakai model iklim non-lag.
- Tabel LaTeX/Markdown otomatis dari JSON metrik untuk naskah jurnal.

---

## 4. Jadwal Sprint (31 Des 2026 – 18 Jan 2027)

| Tanggal | Fase | Target Utama | Eksekutor Utama |
| :--- | :--- | :--- | :--- |
| **31 Des – 2 Jan** | Fase 0 & 1 | Setup GEE (Noncommercial), unduh GFW Peat Kalteng + NOAA ONI/DMI + VIIRS FIRMS, buat Master Grid Kalteng `EPSG:6933`, ekstrak data GEE ke CSV/Parquet. | Manusia (auth/unduh) + Antigravity (skrip) |
| **3 – 5 Jan** | Fase 2 | Cleaning data, filter grid gambut, uji korelasi `sm_rootzone` vs `sm_surface` ke VIIRS, bangun fitur lag/rolling/VPD/neighbor, luluskan `test_no_leakage.py`. | Antigravity + Manusia (audit EDA) |
| **6 – 9 Jan** | Fase 3 | Latih & evaluasi seluruh model (`Persistence`, `Climatology`, `Ridge`, `XGBoost MSE & Quantile`) untuk `h = 1..4` pada *Expanding Window CV* & *Spatial Block CV*. | Antigravity Cloud (Colab backup) |
| **10 – 12 Jan** | Fase 4 | Konversi Persentil Kerawanan, uji *VIIRS Lift*, *Forecast Skill Decay*, SHAP `h=1` vs `h=3`, bedah 10 *False Negative*. | Antigravity + Manusia |
| **13 – 16 Jan** | Fase 5 | Render seluruh peta & grafik 300 DPI + tulis laporan IMRAD-friendly. | Antigravity + Manusia |
| **17 – 18 Jan** | Fase 6 | Audit silang angka kode vs laporan, cek sitasi, proofreading, siap UAS. | Manusia |

---

## 5. Strategi Pemisahan: Laporan Tugas Kuliah vs Naskah Jurnal

**Eksperimen dan angkanya 100% SAMA (Single Pipeline), tetapi cara penyajiannya dibedakan:**

| Aspek | Laporan Tugas Akhir Mata Kuliah | Naskah Jurnal (Jika Terpilih Publikasi) |
| :--- | :--- | :--- |
| **Gaya Pembukaan & Teori** | Tampilkan secara eksplisit kaitan ke kurikulum: 6 fase CRISP-DM, alur KDD (*Staging Area*, *Enrichment*, multidimensi `Grid × Waktu`), serta pemetaan 4 fungsi Data Mining (Deskripsi, Estimasi Selang, Prediksi Regresi, Aturan Pohon Keputusan). | **Hapus definisi buku teks dasar** (jangan menjelaskan ulang apa itu mean, varians, KDD, atau rumus eliminasi regresi linier). Langsung masuk *research gap*, urgensi gambut Kalteng, dan posisi vs `peatfr`. |
| **Baseline & Rule Extractor** | Tampilkan rinci persamaan `Multiple OLS`, kenaikan $R^2$ dari `Simple OLS` → `XGBoost`, Selang Kepercayaan 95%, serta 4–6 aturan keputusan berbasis *Entropy/Gain*. | Ringkas `Simple/Multiple OLS` menjadi 1 baris baseline linear di tabel komparasi; tampilkan *Surrogate Rules* hanya jika mendukung interpretabilitas operasional MPA/pemda. |
| **Fokus Utama Pembahasan** | Menunjukkan penguasaan konsep kuliah + implementasi teknis yang jujur dan berdampak ke masyarakat. | Fokus tajam ke **temuan empiris baru**: kurva *Forecast Skill Decay* (`h=1..4`), keunggulan ketidakpastian *Quantile*, generalisasi *Spatial Block CV*, *VIIRS Hotspot Lift*, dan bedah *False Negative*. |
