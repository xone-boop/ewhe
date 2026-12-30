# LITERATURE_NOTES.md — Landasan Domain, Atribusi `peatfr`, dan Catatan Referensi

> **Aturan Kejujuran Sitasi:** Jangan pernah mengarang nama penulis, tahun terbit, DOI, atau angka akurasi penelitian terdahulu. Seluruh entri bertanda `[PERLU VERIFIKASI]` wajib diverifikasi lewat Google Scholar / Crossref sebelum dimasukkan ke Daftar Pustaka laporan atau naskah jurnal.

---

## 1. Catatan Domain Hidrologi Gambut Tropis (Kalimantan Tengah)

- **Mengapa Kalimantan Tengah menjadi *benchmark* global?** Wilayah ini memiliki hamparan kubah gambut tropis luas (termasuk kawasan eks-PLG / *Mega Rice Project* dan Taman Nasional Sebangau) dengan sejarah kebakaran parah saat anomali iklim El Niño dan Indian Ocean Dipole positif (terutama 2015, 2019, dan 2023).
- **Kebakaran permukaan (*flaming*) vs bawah permukaan (*smoldering*):**
  - Lapisan permukaan (0–5 cm, dipantau `sm_surface`) cepat mengering dan menentukan kemudahan sulutan awal.
  - Lapisan zona akar / bawah permukaan (0–100 cm, dipantau `sm_rootzone`) memiliki inersia hidrologi lebih lambat namun menentukan kerentanan kebakaran membara (*smoldering*) yang menghasilkan kabut asap pekat dan sulit dipadamkan.
- **Koreksi konseptual — SOC bukan "kesuburan tanah":** Tanah gambut tropis (*Histosols*) memiliki kandungan karbon organik (SOC) sangat tinggi, tetapi justru bersifat masam dan miskin hara tersedia (*oligotrophic*). Dalam konteks kebakaran gambut, **proporsi dan kedalaman gambut** merepresentasikan **beban bahan bakar (*fuel load*) dan kapasitas porositas penyimpan air**, bukan kesuburan pertanian.
- **Tiga pilar risiko kebakaran (*fire science*):** (1) *Fuel availability / dryness* (kekeringan bahan bakar), (2) *Fire weather* (VPD, suhu, angin), dan (3) *Ignition* (sumber sulutan manusia/petir). Proyek ini secara sadar hanya memodelkan pilar (1) yang didorong oleh (2), karena pilar (3) tidak terobservasi secara jujur dari data satelit terbuka.

---

## 2. Atribusi & Perbandingan Substantif dengan `peatfr`

**Sumber inspirasi awal:** Repository R package `peatfr` (`https://github.com/mellygsln/peatfr` — *detail penulis resmi, lisensi, dan publikasi terkait wajib diverifikasi langsung dari README/DESCRIPTION repository sebelum disitasi*).

### Apa yang Diadaptasi dari `peatfr`
- Kerangka konseptual bahwa kerawanan kebakaran gambut tropis didorong oleh variabel hidro-klimatologi inti (kelembapan tanah, curah hujan, suhu udara, dan peran tinggi muka air tanah).
- Gagasan menerjemahkan kondisi hidrologi menjadi indeks kerawanan terbakar yang komunikatif.

### Tabel Pembeda Substantif (Wajib Dimasukkan di Bab 2 Laporan)

| Aspek | `peatfr` (R Package) | Penelitian Ini (Kalimantan Tengah) |
| :--- | :--- | :--- |
| **Unit Analisis** | Deret waktu tingkat titik / stasiun tunggal | Spasial-temporal panel grid provinsi (~9–10 km, `EPSG:6933`) |
| **Ketergantungan Sensor TMA** | Membutuhkan pengukuran *water table* (TMA) langsung | Mengatasi ketiadaan sensor TMA merata dengan fusi data satelit terbuka (TMA diposisikan sebagai variabel laten) |
| **Formulasi Target** | Peramalan seri menuju *Peat Fire Vulnerability Index* komposit | **Inversi target:** Regresi langsung anomali kelembapan tanah `t + h` (`h = 1..4` bulan) → persentil kekeringan |
| **Evaluasi Horizon Waktu** | Forecasting seri lokal (ARIMA / LSTM / GRU) | **Direct Multi-Horizon Predictability** & kurva *Forecast Skill Decay* (1–4 bulan) |
| **Kuantifikasi Ketidakpastian** | Tidak eksplisit pada peta spasial | **Quantile Regression (`Q10/Q50/Q90`)** + peta arsiran ketidakpastian |
| **Validasi Eksternal** | Evaluasi seri internal | **Expanding Window CV + Spatial Block CV + VIIRS Hotspot Lift** & bedah *False Negative* |

---

## 3. Daftar Referensi Kunci (Terverifikasi dari Materi Kuliah & `[PERLU VERIFIKASI]` untuk Domain)

**Referensi Fondasi Data Mining (Sudah Tersedia dari Materi Kuliah):**
- Han, J., Pei, J., & Tong, H. (2022). *Data Mining: Concepts and Techniques* (4th ed.). Morgan Kaufmann, Elsevier. `https://doi.org/10.1016/C2013-0-18660-6`

**Referensi Domain & Metodologi Spasial-Temporal `[PERLU VERIFIKASI]`:**
1. **Hidrologi & Kebakaran Gambut Kalimantan Tengah:** Literatur tentang hubungan tinggi muka air tanah (TMA), defisit curah hujan, dan titik panas di eks-PLG / Sebangau (misal karya Page et al., Taufik et al., Putra et al. — *verifikasi judul, tahun, dan DOI asli*).
2. **Validasi NASA SMAP L4 & CHIRPS di Tropis:** Paper resmi produk NASA SMAP Level-4 Surface and Root-Zone Soil Moisture (Reichle et al.) dan CHIRPS (Funk et al.) — *verifikasi sitasi versi terbaru*.
3. **ERA5-Land Reanalysis:** Muñoz-Sabater et al. (2021) untuk dataset ERA5-Land — *verifikasi nomor volume & DOI*.
4. **Indeks Kekeringan Berbasis Persentil / Anomali:** Literatur *Standardized Soil Moisture Index (SSI)* (Hao & AghaKouchak) dan standar evaluasi prakiraan iklim (*Skill Score* vs *Persistence/Climatology*).
5. **Validasi Spasial-Temporal Machine Learning:** Roberts et al. (2017) tentang *Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure* (*Ecography*) — sangat kuat untuk membenarkan *Expanding Window CV* dan *Spatial Block CV* di depan dosen/reviewer.
6. **NASA FIRMS VIIRS 375m:** Schroeder et al. (2014) untuk deteksi kebakaran aktif VIIRS I-band 375m — *verifikasi DOI*.
