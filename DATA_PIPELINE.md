# DATA_PIPELINE.md — Klasifikasi Data, Cleaning, Proyeksi CRS, dan Etika Git Push

Dokumen ini menjawab detail teknis operasional yang sering luput: bagaimana mengklasifikasikan data, membersihkannya tanpa merusak sinyal ekstrem, mengelola proyeksi peta, dan aturan aman `git push`.

---

## 1. Klasifikasi Data dalam Proyek Ini

Agar tidak rancu antara **data mentah**, **target regresi**, dan **kelas kerawanan**, pegang empat klasifikasi berikut:

### A. Klasifikasi Menurut Peran Pemodelan
1. **Target Regresi Utama (Kontinu):** `SM_anom(t + h)` — anomali z-score kelembapan tanah bulanan relatif terhadap bulan kalender yang sama di data train.
2. **Kelas Kerawanan Turunan (Ordinal — Hasil Post-Processing, BUKAN Label Training):**
   Diturunkan dari **Persentil Historis per Grid** (dihitung pada data train tiap fold) agar adil antar tipe gambut:
   - **Rendah:** Persentil `> 40%`
   - **Sedang:** Persentil `20% – 40%`
   - **Tinggi:** Persentil `10% – 20%`
   - **Ekstrem (Ambang Kering Kritis):** Persentil `<= 10%` (plus uji sensitivitas `<= 15%` dan `<= 20%` terhadap hotspot VIIRS).
3. **Fitur Prediktor Dinamis vs Statis:**
   - *Dinamis (berubah tiap bulan, diukur pada `<= t`):* kelembapan tanah lag, spatial neighbor lag, hujan 30/60/90 hari, `dry_days_30d`, `t2m`, `VPD`, `ONI`, `DMI`, `month_sin/cos`.
   - *Statis (tetap sepanjang waktu):* `peat_fraction`, `centroid_lat`, `centroid_lon` (catatan: koordinat tidak dimasukkan sebagai fitur utama saat *Spatial Block CV* agar tidak menghafal lokasi).
4. **Validator Eksternal (Terpisah Mutlak):** `viirs_hotspot_count` — hanya untuk *Lift@20%* dan bedah *False Negative*.

### B. Klasifikasi Menurut Sifat Pengukuran
- **Observasi / Asimilasi Satelit:** SMAP L4, CHIRPS, VIIRS.
- **Reanalisis Model Fisika:** ERA5-Land (`t2m`, `d2m`, atau fallback `swvl1`).
- **Proksi Statis:** Poligon gambut GFW/CIFOR.
- **Variabel Laten (Tidak Diukur Langsung):** Tinggi Muka Air tanah (TMA), kepadatan kanal drainase, dan sumber sulutan api manusia.

---

## 2. Aturan Data Cleaning & Quality Gates (Wajib Dijalankan di `03_clean_and_merge.py`)

### A. Filter Spasial Grid Gambut (Menghindari Noise Tanah Mineral & Laut)
- Bangun Master Grid ~9–10 km dalam proyeksi **Equal-Area `EPSG:6933`**.
- Pertahankan hanya sel grid yang memenuhi:
  1. `land_fraction >= 0.70` (membuang grid pesisir dominan laut/estuari yang sinyal SMAP-nya bias air laut).
  2. `peat_fraction >= 0.20` (uji sensitivitas cepat: catat jumlah grid pada ambang `>= 0.15`, `>= 0.20`, `>= 0.30` lalu kunci satu ambang di `configs/project.yaml`).

### B. Pembersihan Nilai Fisik & Outlier (Hati-Hati: Jangan Hapus El Niño!)
- **JANGAN pakai pembuangan outlier statistik (IQR / z-score > 3) pada target atau curah hujan!** Tahun 2015, 2019, dan 2023 *memang* outlier ekstrem—membuangnya justru membuang kejadian paling penting yang ingin kita prediksi.
- Hanya bersihkan **nilai mustahil secara fisik (sensor/export error)**:
  - `rain_30d < 0` → tandai `NaN` / cek ulang skrip GEE.
  - `sm_rootzone` atau `sm_surface` di luar `(0.0, 1.0)` → tandai `NaN`.
  - `dry_days_30d` di luar `[0, 31]` → koreksi / cek agregasi.
  - `vpd_kpa < 0` → klip ke `0.0` (jika `d2m` meleset sangat tipis di atas `t2m` akibat pembulatan numerik).
- **Rumus Fisika VPD (Tetens Formula, dalam kPa):**
  $$e_s(T) = 0.6108 \exp\left(\frac{17.27\,T}{T + 237.3}\right), \quad e_a(T_d) = 0.6108 \exp\left(\frac{17.27\,T_d}{T_d + 237.3}\right), \quad \text{VPD} = \max(0,\, e_s - e_a)$$
  dengan $T$ = suhu udara 2m (°C) dan $T_d$ = suhu titik embun 2m (°C).

### C. Penanganan Missing Value & Duplikasi
1. Cek primary key `(grid_id, year_month)` wajib **100% unik** dan membentuk panel lengkap (setiap `grid_id` punya urutan bulan kontinu).
2. Jika ada missing acak ≤ 1 bulan di fitur iklim/kelembapan: laporkan persentasenya secara jujur. Biarkan XGBoost menangani `NaN` secara native (dan untuk Ridge, imputasi memakai **median bulan kalender yang di-fit hanya pada data train**). Jika satu grid punya missing `> 10%` bulan, buang grid tersebut dan dokumentasikan alasannya.
3. **Hydrological Sanity Check (Gate Wajib Sebelum Modeling):**
   - Korelasi `rain_60d` vs `sm_rootzone` / `sm_surface` wajib **positif** ($r > 0$).
   - Korelasi `vpd_kpa` vs `sm_rootzone` / `sm_surface` wajib **negatif** ($r < 0$).
   - Korelasi `sm_anom` vs `viirs_hotspot_count` pada kemarau 2019 & 2023 wajib **negatif** (makin kering, makin banyak hotspot).
   - Jika salah satu tanda terbalik → **STOP**, ada bug satuan, konversi Kelvin↔Celcius, atau pergeseran tanggal!

---

## 3. Aturan Push Data & Git Hygiene (Apa yang Di-Push vs Tidak Di-Push)

Kesalahan umum mahasiswa adalah `git add .` lalu mem-push file Shapefile/GeoTIFF ratusan MB atau token GCP ke GitHub sampai repo rusak atau akun cloud bocor.

| Kategori File | Push ke Git? | Lokasi Penyimpanan Alternatif |
| :--- | :---: | :--- |
| Kode (`src/`, `tests/`, `configs/`), dokumen (`*.md`), `requirements.txt`, `.gitignore` | **YA (Wajib)** | GitHub / Git remote |
| Hasil metrik kecil (`outputs/metrics/*.csv`, `*.json`) & gambar akhir (`outputs/figures/*.png` jika < 2 MB/file) | **YA (Disarankan)** | GitHub (memudahkan audit & sinkron laporan) |
| Data mentah (`data/raw/*`: Shapefile GFW, CSV FIRMS besar, ekspor mentah GEE) | **TIDAK** | Google Drive / Kaggle Private Dataset + dokumentasikan URL & tanggal unduh di `data/README_DATA.md` |
| Panel hasil olah (`data/processed/kalteng_panel.parquet`, ~10–25 MB) | **TIDAK** (kecuali pakai Git LFS) | Google Drive / Kaggle Private Dataset (reproducible lewat menjalankan `01`–`03`) |
| Kredensial (`.env`, token GEE, `*service-account*.json`) | **DILARANG KERAS** | Local machine / Colab Secrets / Environment Variables saja |

### Checklist Wajib Sebelum `git push`
```powershell
git status
git diff --cached --stat
# Pastikan TIDAK ADA file .env, .json kredensial, .tif, .shp, atau file > 10 MB
pytest -q
```
