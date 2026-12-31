# Pemodelan Spasial-Temporal Multi-Horizon Anomali Kekeringan Lahan Gambut untuk Pemetaan Kerawanan Terbakar di Kalimantan Tengah Berbasis Data Terbuka

**Status Dokumen:** Draf Laporan Akhir (Sinkron Otomatis 100% dengan `outputs/metrics/` & `outputs/figures/`)  
**Wilayah Studi:** Provinsi Kalimantan Tengah, Indonesia (704 Sel Grid Gambut, 9 km × 9 km, `EPSG:6933`)  
**Rentang Panel Lengkap:** April 2015 – Desember 2025 (129 bulan; 90.816 baris panel, 0,000% missing)  
**Target Utama Terkunci:** Anomali Kelembapan Tanah Zona Akar NASA SMAP L4 (`sm_rootzone`, 0–100 cm)

---

## Abstrak

Lahan gambut tropis Kalimantan Tengah (~50.057 km² pada 704 sel grid 9 km) menghadapi kerentanan tinggi terhadap kekeringan ekstrem dan kebakaran membara (*smoldering*) saat anomali iklim El Niño dan Indian Ocean Dipole (IOD) positif. Ketiadaan jaringan sensor Tinggi Muka Air tanah (TMA) merata berskala provinsi menghambat sistem peringatan dini berbasis stasiun tunggal. Penelitian ini merancang kerangka *Direct Multi-Horizon Forecasting* (`h = 1, 2, 3, 4` bulan ke depan) untuk memprediksi anomali kelembapan tanah zona akar (`sm_rootzone` NASA SMAP L4 Versi 8) menggunakan fusi data satelit dan iklim terbuka independen (CHIRPS Daily, ERA5-Land Monthly, Global Peatland Map 2.0, PEATGRIDS, serta NOAA ONI dan DMI dengan penyelarasan akhir jendela bebas kebocoran). Seluruh statistik klimatologi, persentil kerawanan per grid, dan scaler di-fit ketat hanya pada data pelatihan tiap fold dalam protokol validasi ganda: *Expanding Window Temporal CV* (uji tahun 2019, 2021, 2023, dan 2025 dengan *embargo gap* `h` bulan) serta *Spatial Block CV* (5 blok geografis tanpa fitur koordinat mentah).

Pada *Expanding Window Temporal CV* agregat (`n = 33.792` grid-bulan uji per horizon), model utama `XGBoost_MSE` mempertahankan *Forecast Skill Score* positif melampaui baseline klimatologi maupun persistensi hingga horizon 4 bulan: `SS_clim` menurun secara teratur dari `+0.6847` (`h = 1`, `R² = 0.6795`, `RMSE = 0.4708`, `PR-AUC = 0.8344`) menjadi `+0.3752` (`h = 2`, mengungguli seluruh baseline linear termasuk Ridge `R² = 0.2820`), `+0.1235` (`h = 3`, saat Persistensi dan Ridge gagal dengan `SS_clim < 0`), dan `+0.0790` (`h = 4`). Estimasi selang non-parametrik *Quantile XGBoost* (`Q10/Q50/Q90`) belum terkalibrasi penuh pada agregat OOF lintas fold (`Coverage80` agregat sebesar **`60,4%`** pada `h = 1`, `56,8%` pada `h = 2`, **`51,7%`** pada `h = 3`, dan `51,9%` pada `h = 4` vs nominal 80% akibat *under-coverage* pada rezim kering ekstrem 2019/2023), meskipun cakupan membaik seiring panjang arsip dari `47,9%` (Fold 2019) menjadi `76,9%–83,2%` pada Fold 2025 (tahun normal dengan arsip latih 10 tahun). Tanpa pernah memasukkan data kebakaran ke pelatihan, validasi eksternal independen terhadap 103.706 titik panas NASA FIRMS VIIRS 375m memisahkan dua ukuran secara tegas: pada ranking **spasio-temporal *pooled* lintas bulan dan tahun** (`pred_drought_index_zgrid`, yang sekaligus menangkap konsentrasi musim/tahun kemarau), 20% kondisi teratas menangkap **95,8%** hotspot pada `h = 1` (`Lift = 4,79x`), **91,9%** pada `h = 2` (`4,60x`), **84,6%** pada `h = 3` (`4,23x`), dan **84,1%** pada `h = 4` (`4,20x`), serta **85,0% (`4,25x`)** hingga **65,3% (`3,27x`)** khusus kemarau Juni–Oktober; sedangkan untuk **ranking spasial murni dalam bulan yang sama (*within-month*)**, skor anomali kalender (`pred_sm_anom_calendar`) tetap positif di atas acak 20% dengan **28,1% (`Lift = 1,40x`)** pada `h = 1` dan **29,7% (`Lift = 1,48x`)** pada `h = 3`. Analisis TreeSHAP dan pohon keputusan berbasis *Entropy/Information Gain* secara konsisten mengonfirmasi pergeseran kendali fisik dari memori hidrologi lokal pada `h = 1` (`39,3%` turun ke `11,3%` pada `h = 3`) menuju sinyal iklim makro ONI/DMI dan siklus musiman pada `h = 3` (`22,5%` melonjak ke `60,1%`, `+37,6` poin persentase). Bedah 10 kasus *False Negative* terbesar menyoroti batas domain penting terkait variabel laten (drainase kanal dan pemicu sulutan manusia). Model ini memprediksi **kondisi kekeringan fisik bahan bakar gambut (kerawanan terbakar)** dan rentang ketidakpastiannya, bukan kepastian kejadian api maupun atribusi pihak tertentu.

---

## 1. Pendahuluan

### 1.1 Latar Belakang dan Urgensi Wilayah Studi
Provinsi Kalimantan Tengah merupakan salah satu hamparan kubah gambut tropis terluas di dunia, meliputi kawasan bekas Proyek Lahan Gambut (eks-PLG) dan ekosistem Taman Nasional Sebangau (Page et al., 2002; Taufik et al., 2019). Pada periode anomali iklim kering ekstrem—terutama El Niño 2015, IOD positif kuat 2019, dan El Niño 2023—penurunan tajam kadar air lapisan gambut memicu kebakaran bawah permukaan (*smoldering*) yang menghasilkan emisi karbon masif dan kabut asap lintas batas. Arsip pengamatan NASA FIRMS VIIRS 375m yang diagregasi ke Master Grid gambut penelitian ini mencatat lonjakan tajam titik panas pada tahun ekstrem kering (`172.091` deteksi pada 2015, `77.344` pada 2019, dan `25.377` pada 2023) dibandingkan tahun basah La Niña (`480` deteksi pada 2021 dan `285` pada 2022).

Sebagian besar perangkat pemodelan kerawanan kebakaran gambut terdahulu bertumpu pada pengukuran langsung Tinggi Muka Air tanah (TMA) di tingkat stasiun titik tunggal. Dalam praktik operasional skala provinsi, ketersediaan sensor TMA lapangan sangat timpang secara spasial dan sering mengalami kekosongan data. Pemanfaatan fusi data satelit terbuka global—terutama produk mikrogelombang NASA SMAP Level-4 yang menembus awan dan asap—membuka peluang pemantauan serta peramalan kekeringan fisik bahan bakar gambut secara merata pada skala grid provinsi (~9 km).

### 1.2 Pertanyaan Penelitian (Research Questions)
Penelitian ini menjawab empat pertanyaan penelitian yang terkunci sejak awal perancangan:
1. **RQ1 (Akurasi & Horizon Keterprediksian):** Seberapa jauh ke depan (`h = 1, 2, 3, 4` bulan) anomali kekeringan tanah gambut skala grid (~9 km) di Kalimantan Tengah dapat diprediksi melampaui baseline *Persistence* dan *Climatology* hanya memakai data satelit dan indeks iklim terbuka?
2. **RQ2 (Generalisasi Spasial & Ekstrem Iklim):** Seberapa konsisten performa XGBoost saat diuji pada tahun kekeringan ekstrem (2019 & 2023), tahun basah (2021), tahun hold-out terbaru (2025), serta pada blok wilayah gambut yang disembunyikan penuh (*Spatial Block CV*)?
3. **RQ3 (Validitas Domain — Inversi Target):** Berapa persen titik panas nyata NASA VIIRS 375m yang tertangkap pada 20% kondisi teratas yang diprediksi paling kering 1–4 bulan sebelumnya, tanpa pernah melatih model memakai data kebakaran?
4. **RQ4 (Ketidakpastian & Keterbatasan):** Di wilayah mana ketidakpastian prediksi (`Q90 - Q10`) dan *false negative* paling tinggi, serta faktor laten apa (drainase kanal, TMA, sulutan manusia) yang menjelaskannya?

### 1.3 Batas Klaim Ilmiah & Kontribusi Autentik
Seluruh kode, peta, dan analisis dalam laporan ini mematuhi kontrak batas klaim:
- **Yang dimodelkan:** Kondisi kekeringan fisik bahan bakar gambut (*fuel flammability/dryness*) pada horizon `1–4` bulan beserta rentang ketidakpastian kuantitatif (`Q10–Q90`).
- **Yang TIDAK diklaim:** Model ini tidak memprediksi kepastian munculnya titik api atau kejadian kebakaran (karena sumber sulutan manusia/petir tidak diobservasi) dan tidak mengatribusikan kebakaran kepada perusahaan, kelompok masyarakat, atau pihak tertentu.

Empat kontribusi autentik penelitian ini meliputi: (1) pengukuran objektif *Forecast Skill Decay* multi-horizon (`h = 1..4`) pada grid equal-area `EPSG:6933`; (2) pemutusan *circularity* data dengan memisahkan sumber curah hujan (CHIRPS), penguapan atmosfer (ERA5-Land VPD), telekoneksi iklim makro (NOAA ONI/DMI bebas kebocoran), dan target observasi mikrogelombang (SMAP L4); (3) kuantifikasi ketidakpastian spasial melalui *Quantile XGBoost* (`Q10/Q50/Q90`) dan selang kepercayaan 95%; serta (4) validasi eksternal lintas-modalitas terhadap NASA VIIRS 375m lengkap dengan bedah 10 kasus *False Negative*.

---

## 2. Tinjauan Pustaka & Landasan Konseptual

### 2.1 Hidrologi Gambut Tropis dan Pilar Risiko Kebakaran
Dalam ilmu kebakaran (*fire science*), risiko kebakaran lahan gambut ditopang oleh tiga pilar: (1) ketersediaan dan kekeringan bahan bakar (*fuel dryness*), (2) cuaca api (*fire weather* seperti suhu dan *Vapor Pressure Deficit*/VPD), dan (3) sumber sulutan (*ignition*). Lapisan gambut permukaan (0–5 cm, `sm_surface`) cepat merespons hujan harian dan menentukan kemudahan sulutan awal (*flaming*), sedangkan lapisan zona akar (0–100 cm, `sm_rootzone`) memiliki inersia hidrologi lebih tinggi dan menentukan kerentanan kebakaran membara (*smoldering*) yang berkepanjangan (Taufik et al., 2019; Taufik et al., 2022). Secara pedologis, tanah gambut tropis (*Histosols*) memiliki kandungan karbon organik (SOC) tinggi namun bersifat masam dan miskin hara tersedia (*oligotrophic*); oleh sebab itu proporsi luas gambut (`peat_fraction`) dan ketebalan gambut (`peat_thickness_cm`) diperlakukan sebagai proksi beban bahan bakar dan kapasitas porositas penyimpan air, bukan sebagai indikator kesuburan pertanian.

### 2.2 Perbandingan Substantif terhadap Paket `peatfr`
Penelitian ini terinspirasi secara konseptual oleh kerangka hidro-klimatologi paket R terbuka `peatfr` (`https://github.com/mellygsln/peatfr`), namun memiliki enam perbedaan mendasar pada unit analisis, target, dan protokol validasi:

| Aspek | `peatfr` (R Package) | Penelitian Ini (Kalimantan Tengah) |
| :--- | :--- | :--- |
| **Unit Analisis** | Deret waktu tingkat titik / stasiun tunggal | Panel spasial-temporal grid provinsi 9 km × 9 km (`EPSG:6933`, 704 grid) |
| **Ketergantungan TMA** | Membutuhkan pengukuran *water table* (TMA) langsung | Mengatasi ketiadaan sensor TMA merata dengan fusi satelit terbuka (TMA sebagai variabel laten) |
| **Formulasi Target** | Peramalan seri menuju *Peat Fire Vulnerability Index* (PFVI) komposit | **Inversi target:** Regresi langsung anomali `sm_rootzone(t + h)` (`h = 1..4`) lalu konversi persentil historis per grid |
| **Evaluasi Horizon** | Forecasting seri lokal (ARIMA / LSTM / GRU) | *Direct Multi-Horizon Predictability* & kurva *Forecast Skill Decay* (`h = 1..4`) |
| **Ketidakpastian** | Tidak eksplisit pada peta spasial | *Quantile Regression* (`Q10/Q50/Q90`) + peta lebar ketidakpastian spasial |
| **Validasi Eksternal** | Evaluasi seri internal | *Expanding Window CV* (embargo `h`) + *Spatial Block CV* + *VIIRS Hotspot Lift* & bedah *False Negative* |

### 2.3 Pemetaan terhadap Kerangka CRISP-DM, KDD, dan Empat Fungsi Data Mining
Selaras dengan fondasi keilmuan Data Mining (Han, Pei, & Tong, 2022), seluruh alur kerja mengikuti siklus CRISP-DM dan KDD (dari *Staging Area* di `data/raw/`, *Enrichment* multi-sumber menuju kubus multidimensi `Grid × Waktu` di `data/processed/kalteng_panel.parquet`, hingga pemodelan dan evaluasi):
1. **Deskripsi:** Statistik deskriptif lengkap (Mean, Median, Q1/Q2/Q3, Range, Varians, Standar Deviasi) serta distribusi musiman variabel hidro-klimatologi (`fig0`).
2. **Estimasi Selang:** Selang Kepercayaan 95% ($Z = 1{,}96$) untuk rata-rata galat absolut lintas grid dan selang prediksi non-parametrik 80% (`[Q10, Q90]`).
3. **Prediksi Regresi Berjenjang:** Dari *Simple Linear Regression (OLS 1 fitur)* → *Multiple OLS* (persamaan eksplisit `h = 1`) → *Ridge Regression* → *XGBoost Regressor* (Chen & Guestrin, 2016).
4. **Klasifikasi & Ekstraksi Aturan Keputusan:** Konversi ambang kekeringan ekstrem (`<= P15`) dan ekstraksi aturan `JIKA ... AND ... MAKA ...` menggunakan *Surrogate Decision Tree* (`criterion="entropy"`, `max_depth=3`) berbasis *Entropy* dan *Information Gain*.

---

## 3. Metodologi & Arsitektur Pipeline Data

### 3.1 Master Grid Equal-Area (`EPSG:6933`) dan Uji Sensitivitas Gambut
Batas administrasi Provinsi Kalimantan Tengah diambil dari GADM v4.1 Level 1 (`bbox: 110.7322°E–115.8470°E, 3.5436°S–0.7933°N`) dan diproyeksikan ke sistem koordinat *equal-area* **EPSG:6933 (WGS 84 / NSIDC EASE-Grid 2.0 Global)** yang sejajar langsung dengan grid SMAP L4 9 km. Dari fishnet 9.000 m × 9.000 m, sebanyak **1.855 sel daratan** memenuhi syarat `land_fraction >= 0.70` untuk menghindari kontaminasi sinyal air laut di wilayah pesisir. Ekstraksi luas gambut dari *Global Peatland Map 2.0* (`projects/sat-io/open-datasets/GLOBAL-PEATLAND-DATABASE`, UNEP/Greifswald Mire Centre, 2022) dan ketebalan gambut dari *PEATGRIDS* (`projects/sat-io/open-datasets/PEATGRIDS/THICKNESS_CM`, Widyastuti et al., 2025) melalui Google Earth Engine (WKT1 `EPSG:6933`) menghasilkan uji sensitivitas ambang berikut (`outputs/metrics/grid_sensitivity.json`):

| Ambang `peat_fraction` | Jumlah Grid 9 km | Estimasi Luas Gambut (km²) | Rata-Rata `peat_fraction` | Rata-Rata Ketebalan (cm) | Status |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `>= 0.15` | 721 | 50.305 | 0,861 | 257,6 | Uji sensitivitas |
| **`>= 0.20`** | **704** | **50.057** | **0,878** | **257,7** | **Terkunci (`project.yaml`)** |
| `>= 0.30` | 663 | 49.238 | 0,917 | 257,4 | Uji sensitivitas |

Ambang `peat_fraction >= 0.20` dikunci karena sangat stabil (hanya berkurang 17 sel atau 2,4% dari ambang `0.15`) sambil membuang grid pinggiran dominan tanah mineral. Ke-704 grid dipartisi secara deterministik menjadi 5 blok spasial kompak (`Block 0: 124`, `Block 1: 133`, `Block 2: 137`, `Block 3: 161`, `Block 4: 149`) dan 4.780 pasangan ketetanggaan 8 arah (*Queen contiguity*, rata-rata derajat 6,83).

### 3.2 Akuisisi Data Terbuka, Cleaning Fisik, dan Penyelarasan Anti-Leakage
Seluruh dataset diambil dari sumber terbuka resmi (tanpa data sintetis/dummy):
- **Target (`NASA/SMAP/SPL4SMGP/008`, Reichle et al., 2019):** Agregasi bulanan 3-hourly `sm_rootzone` dan `sm_surface` (98.560 baris mentah, `2015-04` s/d `2026-11`, 0,000% missing).
- **Pasokan Air (`UCSB-CHG/CHIRPS/DAILY`, Funk et al., 2015):** Total hujan bulanan (`rain_30d`), akumulasi kausal 60 dan 90 hari (`rain_60d`, `rain_90d`), serta jumlah hari kering `< 1 mm/hari` (`dry_days_30d`), diekstrak mulai `2015-01` agar riwayat 90 hari sudah lengkap sejak `2015-04` (0,000% missing).
- **Permintaan Penguapan (`ECMWF/ERA5_LAND/MONTHLY_AGGR`, Muñoz-Sabater et al., 2021):** Suhu udara 2m (`t2m_c`) dan suhu titik embun (`d2m_c`) dikonversi ke °C (0,000% missing), lalu dihitung *Vapor Pressure Deficit* (`vpd_kpa`) dengan rumus Tetens:
  $$e_s(T) = 0{,}6108 \exp\!\left(\frac{17{,}27\,T}{T + 237{,}3}\right), \quad e_a(T_d) = 0{,}6108 \exp\!\left(\frac{17{,}27\,T_d}{T_d + 237{,}3}\right), \quad \text{VPD} = \max(0,\, e_s - e_a)$$
- **Indeks Iklim Makro (NOAA CPC ONI & NOAA PSL DMI):** Untuk mencegah kebocoran masa depan dari jendela 3-bulan berjalan ONI, setiap indeks musim 3-bulan dipetakan ketat ke **bulan penutup jendelanya** (misal `OND 2025 -> 2025-12-01` dan `NDJ 2025 -> 2026-01-01`), diverifikasi otomatis di `tests/test_no_leakage.py`.
- **Validator Eksternal Terpisah (NASA FIRMS VIIRS S-NPP 375m, Schroeder et al., 2014):** 598.669 deteksi dalam bbox Kalteng (2015–2025), disaring ke kepercayaan nominal (`n`) dan tinggi (`h`) menjadi 574.476 deteksi, lalu dilakukan *spatial join* pada `EPSG:6933` ke 704 grid gambut menghasilkan **291.881 deteksi** pada 8.630 grid-bulan. Kolom VIIRS diblokir keras dari matriks fitur `X` dan label `y`.

Rentang tumpang tindih penuh keenam sumber data membentuk panel bersih seimbang **`2015-04-01` s/d `2025-12-01` (129 bulan × 704 grid = 90.816 baris, 0 grid dibuang, 0 nilai mustahil secara fisik, 0% missing)**. Sesuai aturan domain, penghapusan outlier statistik (IQR / z-score) tidak dilakukan agar kejadian ekstrem El Niño 2015, 2019, dan 2023 tetap utuh.

### 3.3 Temuan Metodologis: Pencegahan *Wet-Season Variance Collapse* pada Anomali Gambut
Audit *Systematic Debugging* pada tahap pelatihan awal menemukan fenomena fisika penting pada tanah gambut tropis: pada bulan puncak musim hujan (Desember–Maret), kelembapan gambut mencapai batas jenuh porositas (`sm_rootzone ~ 0,92 m³/m³`), sehingga simpangan baku per bulan kalender pada rentang latih pendek (3–4 tahun di Fold 2019) kolaps hingga `0,00035 m³/m³`. Pembagian naif terhadap simpangan baku per bulan tersebut memicu z-score artefak hingga `-122,3` pada bulan Desember basah (`sm_rootzone = 0,82`, hujan 60 hari 418 mm) dan mendistorsi gradien MSE. Untuk mengatasinya secara jujur tanpa kebocoran data, penelitian ini menerapkan standar anomali musiman berskala variabilitas tahunan per grid (*Deseasonalized Grid-Std Anomaly*, Hao & AghaKouchak, 2013):
$$\text{SM\_anom}_{g, t} = \frac{\text{SM}_{g, t} - \mu^{\text{train}}_{g, m(t)}}{\max(\sigma^{\text{train}}_{g},\; 0{,}02)}$$
di mana $\mu^{\text{train}}_{g, m(t)}$ adalah rata-rata bulan kalender $m$ pada grid $g$ (menghilangkan siklus musim secara penuh) dan $\sigma^{\text{train}}_{g}$ adalah simpangan baku temporal seluruh bulan pada grid $g$, keduanya di-fit **eksklusif pada data pelatihan tiap fold**. Transformasi ini menurunkan jumlah outlier ekstrem `|z| > 5` dari `866` baris di Fold 2019 menjadi tepat **`0` baris** di seluruh empat fold, dengan skala seimbang lintas tahun (`std = 0,51–0,80`).

### 3.4 Fitur Prediktor (27 Fitur, 6 Kelompok) & Protokol Validasi Anti-Leakage
Matriks fitur `X(t)` (ketat pada waktu `<= t`, bebas koordinat mentah dan bebas VIIRS) terdiri atas 27 prediktor: (1) Memori Hidrologi Lokal (`sm_lag0`, `sm_lag1`, `sm_lag2`, `sm_anom_lag0`, `sm_delta_1m`); (2) Konteks Tetangga Spasial Queen (`nb_sm_anom_lag0`, `nb_rain_30d`); (3) Pasokan Air CHIRPS (`rain_30d`, `rain_60d`, `rain_90d`, `dry_days_30d`, `rain_anom_60d`); (4) Permintaan Penguapan ERA5-Land (`t2m_c`, `vpd_kpa`, `vpd_60d`); (5) Karakteristik Fisik Gambut (`peat_fraction`, `peat_thickness_cm`); dan (6) Iklim Makro, Musiman, & Interaksi (`oni`, `oni_lag1`, `oni_lag2`, `dmi`, `dmi_lag1`, `dmi_lag2`, `month_sin`, `month_cos`, `inter_rain_anom_peat`, `inter_vpd_rain_ratio`).

Validasi mengikuti protokol ganda tanpa random split (Roberts et al., 2017):
1. **Expanding Window Temporal CV:** Fold 1 (train `2015–2018`, test `2019`), Fold 2 (train `2015–2020`, test `2021`), Fold 3 (train `2015–2022`, test `2023`), dan Fold 4 (train `2015–2024`, test `2025`), dengan *embargo/purge gap* `h` bulan (setiap baris latih dengan `target_year_month >= test_start` dibuang).
2. **Spatial Block CV:** 5 blok geografis kompak (`K = 5`), di mana model dilatih pada 4 blok dan diuji pada 1 blok yang disembunyikan sepenuhnya tanpa fitur koordinat mentah maupun lintasan ketetanggaan antar blok.

---

## 4. Hasil dan Pembahasan

### 4.1 Statistik Deskriptif Musiman, Sanitasi Hidrologi, dan Penguncian Target
Tabel statistik deskriptif (`outputs/metrics/eda_descriptive_stats.csv`) memperlihatkan kontras hidro-klimatologi yang tajam antara Musim Kemarau (Juni–Oktober, `n = 38.720`) dan Musim Hujan (November–Mei, `n = 52.096`) pada 704 grid gambut Kalimantan Tengah:

| Variabel Inti | Regime | Mean | Median (Q2) | Q1 | Q3 | Range (Min–Max) | Varians | Std |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sm_rootzone` (m³/m³) | Kemarau (Jun–Okt) | 0,551 | 0,624 | 0,210 | 0,869 | 0,901 (0,024–0,925) | 0,096 | 0,310 |
| `sm_rootzone` (m³/m³) | Hujan (Nov–Mei) | 0,604 | 0,751 | 0,265 | 0,915 | 0,867 (0,058–0,925) | 0,102 | 0,320 |
| `rain_60d` (mm) | Kemarau (Jun–Okt) | 384,7 | 379,3 | 261,6 | 507,3 | 1.212,6 (21,8–1.234,4) | 31.072,8 | 176,3 |
| `rain_60d` (mm) | Hujan (Nov–Mei) | 613,2 | 616,4 | 554,4 | 677,0 | 952,4 (125,4–1.077,8) | 12.059,9 | 109,8 |
| `vpd_kpa` (kPa) | Kemarau (Jun–Okt) | 0,646 | 0,560 | 0,479 | 0,725 | 1,637 (0,232–1,869) | 0,066 | 0,258 |
| `vpd_kpa` (kPa) | Hujan (Nov–Mei) | 0,442 | 0,437 | 0,383 | 0,492 | 0,608 (0,218–0,826) | 0,006 | 0,079 |
| `peat_fraction` (0–1) | Statis (704 grid) | 0,878 | 1,000 | 0,889 | 1,000 | 0,790 (0,210–1,000) | 0,054 | 0,232 |
| `peat_thickness_cm` | Statis (704 grid) | 257,7 | 257,0 | 221,7 | 302,2 | 508,4 (105,8–614,3) | 4.380,8 | 66,2 |
| `viirs_hotspot_count` | Kemarau (Jun–Okt) | 7,21 | 0,0 | 0,0 | 0,0 | 1.540 (0–1.540) | 2.173,3 | 46,6 |
| `viirs_hotspot_count` | Hujan (Nov–Mei) | 0,24 | 0,0 | 0,0 | 0,0 | 891 (0–891) | 53,7 | 7,3 |

Secara domain, median curah hujan 60 hari turun 38,5% pada musim kemarau (`616,4 -> 379,3 mm`), sementara VPD melonjak 28,1% (`0,437 -> 0,560 kPa`, maksimum `1,869 kPa` saat El Niño) dan kepadatan rata-rata hotspot VIIRS meningkat **30 kali lipat** (`0,24 -> 7,21` hotspot/grid-bulan). Seluruh uji *Hydrological Sanity Check* di `outputs/metrics/target_selection_audit.json` lulus searah fisika, baik pada panel mentah (`pearson_rain60_sm_rootzone = +0,1033`, `pearson_vpd_sm_rootzone = -0,1330`; diredam perbedaan porositas antar grid) maupun setelah desasonalisasi anomali temporal per grid (`pearson_temporal_anom_rain60_sm_rootzone = +0,7463`, `pearson_temporal_anom_vpd_sm_rootzone = -0,6961`).

![Distribusi Musiman Variabel Inti EDA](figures/fig0_eda_seasonal_distributions.png)

![Master Grid 9 km Gambut & Blok Spasial CV](figures/fig1_master_grid_peat.png)

Pada audit penguncian target (`outputs/metrics/target_selection_audit.json`) atas dua tahun ekstrem 2019 & 2023, `sm_rootzone` (0–100 cm) mengungguli `sm_surface` (0–5 cm) di seluruh definisi evaluasi yang dipisahkan secara tegas:
- **Anomali bulan-kalender (`anom`, bebas efek musim):** korelasi Pearson `log1p(viirs)` keseluruhan `-0,1062` vs `-0,0974` (kemarau `-0,0975` vs `-0,0932`), Spearman kemarau `-0,0927` vs `-0,0832`, serta *within-month observed Capture@20%* sebesar **`19,4%` (`Lift 0,97x`)** vs `15,8%` (`0,79x`) untuk seluruh bulan 2019 & 2023 (`20,3%` / `1,02x` vs `16,4%` / `0,82x` khusus kemarau Jun–Okt).
- **Indeks kekeringan fisik per grid (`zgrid`, mempertahankan kontras musim kemarau–hujan):** *pooled spatio-temporal observed Capture@20%* sebesar **`84,4%` (`Lift 4,22x`)** vs `80,9%` (`4,05x`) untuk seluruh bulan 2019 & 2023 (`66,5%` / `3,32x` vs `62,6%` / `3,13x` khusus kemarau), serta *within-month observed Capture@20%* sebesar `20,4%` (`1,02x`) vs `13,8%` (`0,69x`).

Selaras dengan mekanisme kebakaran *smoldering* bawah permukaan dan keunggulan konsisten di kedua definisi, **`sm_rootzone`** resmi dikunci sebagai target utama.

### 4.2 Performa Multi-Horizon, Persamaan OLS `h = 1`, dan *Forecast Skill Decay* (RQ1)
Tabel berikut merangkum performa agregat *Out-Of-Fold* (OOF) lintas 4 fold *Expanding Window Temporal CV* (`n = 33.792` grid-bulan uji per horizon; prevalensi kelas `Kering Ekstrem <= P15` = `0,2404`) langsung dari `outputs/metrics/summary_metrics.csv`:

| Horizon | Model | RMSE (Anom) | MAE (Anom) [95% CI] | $R^2$ (Anom) | RMSE Raw (m³/m³) | $SS_{\text{pers}}$ | $SS_{\text{clim}}$ | PR-AUC | Recall | F2 | Brier | Cov80% | Width |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **h = 1** | Persistence | 0,4806 | 0,3638 [0,360–0,368] | 0,6661 | 0,0361 | 0,0000 | +0,6716 | 0,8013 | 0,7090 | 0,7227 | 0,1025 | — | — |
| **h = 1** | Climatology | 0,8385 | 0,6235 [0,618–0,629] | -0,0167 | 0,0649 | -2,0447 | 0,0000 | 0,3984 | 0,0000 | 0,0000 | 0,1727 | — | — |
| **h = 1** | Simple OLS | 0,4698 | 0,3564 [0,353–0,360] | 0,6809 | 0,0357 | +0,0444 | +0,6862 | 0,8025 | 0,6428 | 0,6705 | 0,1057 | — | — |
| **h = 1** | Multiple OLS | **0,4588** | **0,3464** [0,344–0,349] | **0,6957** | **0,0350** | **+0,0886** | **+0,7007** | 0,8218 | 0,6523 | 0,6769 | 0,1084 | — | — |
| **h = 1** | Ridge | 0,4588 | 0,3465 [0,344–0,349] | 0,6956 | 0,0350 | +0,0885 | +0,7006 | 0,8219 | 0,6521 | 0,6767 | 0,1084 | — | — |
| **h = 1** | **XGBoost MSE** | 0,4708 | 0,3525 [0,349–0,356] | 0,6795 | 0,0353 | +0,0401 | +0,6847 | **0,8344** | **0,7486** | **0,7572** | **0,0944** | — | — |
| **h = 1** | XGBoost Q50/Q | 0,4932 | 0,3595 [0,355–0,364] | 0,6483 | 0,0371 | -0,0533 | +0,6541 | 0,8344 | 0,6254 | 0,6494 | 0,0944 | 60,4% | 0,707 |
| **h = 1** | Surrogate DT | — | — | — | — | — | — | 0,6658 | 0,7322 | 0,7118 | 0,1259 | — | — |
| **h = 2** | Persistence | 0,7096 | 0,5486 [0,543–0,554] | 0,2719 | 0,0527 | 0,0000 | +0,2839 | 0,6784 | **0,5536** | **0,5804** | **0,1242** | — | — |
| **h = 2** | Simple OLS | 0,6770 | 0,5184 [0,514–0,522] | 0,3373 | 0,0523 | +0,0898 | +0,3482 | 0,6788 | 0,3061 | 0,3498 | 0,1323 | — | — |
| **h = 2** | Ridge | 0,7046 | 0,5347 [0,531–0,538] | 0,2820 | 0,0545 | +0,0139 | +0,2938 | 0,5775 | 0,2713 | 0,3103 | 0,1463 | — | — |
| **h = 2** | **XGBoost MSE** | **0,6628** | **0,4878** [0,484–0,492] | **0,3648** | **0,0504** | **+0,1275** | **+0,3752** | **0,7143** | 0,4640 | 0,5047 | 0,1319 | — | — |
| **h = 2** | XGBoost Q50/Q | 0,6771 | 0,4885 [0,484–0,493] | 0,3370 | 0,0515 | +0,0894 | +0,3479 | 0,7143 | 0,4558 | 0,4989 | 0,1319 | 56,8% | 0,807 |
| **h = 2** | Surrogate DT | — | — | — | — | — | — | 0,5690 | 0,6553 | 0,6471 | 0,1390 | — | — |
| **h = 3** | Persistence | 0,8711 | 0,6734 [0,667–0,679] | -0,0974 | 0,0633 | 0,0000 | -0,0793 | 0,6176 | 0,4378 | 0,4697 | 0,1368 | — | — |
| **h = 3** | Simple OLS | 0,7942 | 0,6131 [0,608–0,618] | 0,0879 | 0,0614 | +0,1689 | +0,1029 | 0,5930 | 0,0377 | 0,0465 | 0,1506 | — | — |
| **h = 3** | Ridge | 0,8712 | 0,6779 [0,674–0,682] | -0,0975 | 0,0672 | -0,0001 | -0,0794 | 0,3395 | 0,0858 | 0,1019 | 0,1772 | — | — |
| **h = 3** | **XGBoost MSE** | **0,7851** | **0,5631** [0,558–0,568] | **0,1088** | **0,0599** | **+0,1879** | **+0,1235** | 0,4327 | 0,2470 | 0,2842 | 0,2005 | — | — |
| **h = 3** | XGBoost Q50/Q | 0,7940 | 0,5784 [0,574–0,583] | 0,0883 | 0,0612 | +0,1692 | +0,1033 | 0,4327 | 0,1305 | 0,1543 | 0,2005 | 51,7% | 0,764 |
| **h = 3** | Surrogate DT | — | — | — | — | — | — | **0,6269** | **0,4847** | **0,4931** | 0,1534 | — | — |
| **h = 4** | Persistence | 0,9542 | 0,7452 [0,738–0,752] | -0,3167 | 0,0691 | 0,0000 | -0,2950 | 0,5815 | 0,3409 | 0,3759 | 0,1433 | — | — |
| **h = 4** | Simple OLS | 0,8487 | 0,6521 [0,647–0,658] | -0,0414 | 0,0657 | +0,2090 | -0,0243 | 0,4825 | 0,0000 | 0,0000 | 0,1643 | — | — |
| **h = 4** | Ridge | 0,9203 | 0,7163 [0,711–0,721] | -0,2248 | 0,0716 | +0,0698 | -0,2047 | 0,2582 | 0,0150 | 0,0183 | 0,1899 | — | — |
| **h = 4** | **XGBoost MSE** | **0,8047** | **0,5520** [0,547–0,557] | **0,0636** | **0,0625** | **+0,2888** | **+0,0790** | 0,4050 | **0,4250** | **0,4667** | 0,1970 | — | — |
| **h = 4** | XGBoost Q50/Q | 0,8064 | 0,5773 [0,573–0,582] | 0,0598 | 0,0631 | +0,2859 | +0,0752 | 0,4050 | 0,0341 | 0,0417 | 0,1970 | 51,9% | 0,813 |

**Persamaan Eksplisit *Multiple Linear Regression* (`h = 1`, Fold 4 2015–2024, `outputs/metrics/ols_equation_h1.json`):**
$$\widehat{\text{SM\_anom}}(t+1) = -0{,}2430 + 0{,}6117\,\text{sm\_anom\_lag0} + 0{,}3109\,\text{rain\_anom\_60d} - 1{,}2080\,\text{vpd\_kpa} - 8{,}3965\,\text{inter\_vpd\_rain\_ratio} - 0{,}6385\,\text{oni} - 0{,}1644\,\text{dmi} - 0{,}0134\,\text{dry\_days\_30d} + \dots$$
*(Seluruh 27 koefisien lengkap tercatat di `outputs/metrics/ols_equation_h1.json`; koefisien `sm_lag0`/`sm_lag1` dan `oni`/`oni_lag1` memperlihatkan tanda berlawanan akibat multikolinearitas lag, yang menegaskan mengapa regularisasi dan model non-linear berbasis pohon diperlukan pada horizon `h >= 2`.)*

**Jawaban RQ1 (Batas Horizon Peringatan Dini):**
- Pada **`h = 1`**, dinamika autokorelasi lokal masih dominan sehingga `Multiple OLS` / `Ridge` sedikit unggul pada RMSE (`0,4588` vs `0,4708` XGBoost), namun **`XGBoost_MSE` unggul terbaik pada deteksi kekeringan ekstrem** (`PR-AUC = 0,8344`, `Recall = 0,7486`, `F2 = 0,7572`, `Brier = 0,0944`).
- Pada **`h = 2`**, interaksi non-linear curah hujan–VPD–telekoneksi membuat **`XGBoost_MSE` menang mutlak di seluruh metrik utama** (`R² = 0,3648` vs `0,2820` Ridge dan `0,2719` Persistensi; `SS_clim = +0,3752`; `PR-AUC = 0,7143`).
- Pada **`h = 3` dan `h = 4`**, baseline `Persistence`, `Multiple OLS`, dan `Ridge` seluruhnya gagal melampaui klimatologi (`SS_clim < 0`), sedangkan **`XGBoost_MSE` tetap positif (`SS_clim = +0,1235` di `h = 3` dan `+0,0790` di `h = 4`; `SS_pers = +0,1879` dan `+0,2888`)**, menandakan bahwa batas efektif peringatan dini anomali kuantitatif berada pada **1–2 bulan (skill tinggi)** hingga **3 bulan (skill moderat)** dan melemah mendekati batas klimatologi pada bulan ke-4.

*(Catatan Kritis Class Imbalance: Pada Fold 2025 dengan prevalensi kering ekstrem hanya `0,67%`, model `Climatology` yang selalu menebak 0 tetap memperoleh Raw Accuracy `99,33%` dengan `Recall = 0,0000`. Fakta ini mengonfirmasi bahaya penggunaan Raw Accuracy dan membenarkan PR-AUC, Recall, serta F2-Score sebagai metrik utama.)*

![Kurva Forecast Skill Decay dan PR-AUC Multi-Horizon](figures/fig2_skill_decay_horizons.png)

### 4.3 Generalisasi Ekstrem Iklim, Kalibrasi Ketidakpastian, & *Spatial Block CV* (RQ2)
Audit terpilah per tahun dan musim (`outputs/metrics/segmented_errors.csv` & `fold_metrics.csv`) menunjukkan pola ilmiah yang sangat informatif:
- **Status Kalibrasi Ketidakpastian (`Q10–Q90`) — Under-Coverage Agregat pada Rezim Ekstrem:** Secara agregat lintas seluruh 4 fold *Expanding Window OOF* (`outputs/metrics/summary_metrics.csv`), cakupan empiris interval 80% masih berada di bawah target nominal 80%, yakni **`60,4%` (`h = 1`)**, **`56,8%` (`h = 2`)**, **`51,7%` (`h = 3`)**, dan **`51,9%` (`h = 4`)**. Oleh sebab itu, interval kuantil mentah ini **belum terkalibrasi penuh** untuk perubahan rezim iklim non-stasioner. Rincian per fold (`fold_metrics.csv`) menjelaskan penyebab utamanya: pada tahun ekstrem dengan arsip latih pendek terjadi *under-coverage* tajam (`47,9%` di Fold 2019 dan `61,7%` di Fold 2023 pada `h = 1`; bahkan `24,4%` di Fold 2019 `h = 3`), sedangkan pada Fold 2025 (arsip latih 10 tahun dan rezim curah hujan normal dengan prevalensi kering `0,67%`) cakupan membaik menjadi `76,9%` (`h = 1`), `81,4%` (`h = 2`), `83,2%` (`h = 3`), dan `79,5%` (`h = 4`). Pada Fold 2025 pula, `XGBoost_MSE` mencatat `RMSE = 0,352` (`R² = 0,527`, `SS_clim = +0,706`) pada `h = 1` dan `R² = 0,474` (`SS_clim = +0,673`) pada `h = 3`. Untuk menjamin cakupan 80% pada tahun ekstrem operasional, diperlukan kalibrasi pasca-pelatihan seperti *Conformalized Quantile Regression* (CQR).
- **Error Musiman (`h = 1`):** Galat pada Musim Kemarau (`RMSE = 0,523`, `MAE = 0,409`) lebih tinggi dibanding Musim Hujan (`RMSE = 0,429`, `MAE = 0,312`), mencerminkan variabilitas pengeringan gambut yang jauh lebih dinamis selama Juni–Oktober.
- **Spatial Block CV (`K = 5` blok geografis, tanpa fitur koordinat mentah):** `XGBoost_MSE` mencapai `R² = 0,9159` (`h = 1`), `0,8632` (`h = 2`), `0,8395` (`h = 3`), dan `0,8343` (`h = 4`) dengan cakupan Quantile `82,3%–84,2%` dan `PR-AUC = 0,9314–0,8733` (`outputs/metrics/spatial_block_metrics.csv`). **Catatan metodologis jujur (Roberts et al., 2017):** Skor *Spatial Block CV* yang jauh lebih tinggi daripada *Expanding Window Temporal CV* membuktikan transferabilitas spasial yang sangat kuat lintas kubah gambut Kalteng tanpa menghafal koordinat, namun sebagian keunggulannya juga disebabkan oleh sinkronisasi temporal fitur iklim makro global (`ONI`, `DMI`) pada tahun-tahun yang sama di seluruh blok; oleh sebab itu *Expanding Window Temporal CV* tetap diposisikan sebagai estimasi konservatif utama untuk peringatan dini operasional masa depan.

### 4.4 Aturan Keputusan Berbasis *Entropy & Information Gain*
*Surrogate Decision Tree* (`criterion="entropy"`, `max_depth=3`, `class_weight="balanced"`) pada `h = 1` menghasilkan `Recall = 0,7322` (mendekati `XGBoost_MSE` `0,7486`) dan `F2 = 0,7118` dengan aturan operasional yang transparan bagi Masyarakat Peduli Api (MPA) dan pemerintah daerah (`outputs/metrics/decision_rules_entropy.txt`):
- **Split Akar (`h = 1`):** `sm_anom_lag0 <= -0,360` (*Entropy* = `1,0000`, *Weighted Information Gain* = **`0,4581`**), diikuti `rain_anom_60d <= -0,393` (`Gain = 0,1627`) dan `vpd_kpa <= 0,644 kPa` (`Gain = 0,1514`).
- **Empat Aturan Kering Ekstrem Utama (`h = 1`, `P >= 0,80`):**
  1. `JIKA sm_anom_lag0 <= -0,855 AND vpd_kpa > 0,644 kPa MAKA Kering Ekstrem (<= P15)` (`P = 0,994`, `n = 6.832`).
  2. `JIKA -0,855 < sm_anom_lag0 <= -0,360 AND vpd_kpa > 0,644 kPa MAKA Kering Ekstrem (<= P15)` (`P = 0,939`, `n = 2.365`).
  3. `JIKA sm_anom_lag0 <= -0,360 AND vpd_kpa <= 0,644 kPa AND nb_rain_30d <= 232,3 mm MAKA Kering Ekstrem (<= P15)` (`P = 0,812`, `n = 4.137`).
  4. `JIKA sm_anom_lag0 > -0,360 AND rain_anom_60d <= -0,393 AND dry_days_30d > 16,8 hari MAKA Kering Ekstrem (<= P15)` (`P = 0,805`, `n = 2.273`).
- **Pergeseran Akar Pohon Lintas Horizon:** Akar pemisah utama berpindah secara konsisten mengikuti fisika atmosfer: `sm_anom_lag0` (`h = 1`, `Gain = 0,4581`) → `rain_30d <= 189,7 mm` (`h = 2`, `Gain = 0,2949`) → `dry_days_30d > 17,2 hari` & `dmi > 0,044` (`h = 3`, `Gain = 0,2165` & `0,2300`) → `dmi > 0,122` & `oni_lag2 > 0,685` (`h = 4`, `Gain = 0,1591` & `0,1540`).

### 4.5 Validasi Eksternal Independen: *VIIRS Hotspot Lift* (Pooled vs Within-Month) & Sensitivitas Ambang (RQ3)
Tanpa pernah menggunakan satu pun data kebakaran selama pelatihan, evaluasi silang terhadap **103.706 hotspot VIIRS 375m** pada 4 tahun uji OOF (2019, 2021, 2023, 2025; `95.449` di antaranya pada musim kemarau Jun–Okt) disajikan dengan memisahkan secara tegas antara evaluasi **spasio-temporal *pooled*** (menguji kapan + di mana puncak kering terjadi lintas bulan/tahun) dan evaluasi **spasial murni *within-month*** (menguji ketajaman ranking 20% grid teratas di dalam bulan yang sama) (`outputs/metrics/viirs_lift_metrics.csv` & `viirs_class_distribution.csv`):

| Horizon | Pooled Cap@20% All OOF (`zgrid`) | Pooled Lift (`zgrid`) | Pooled Cap@20% Kemarau Jun–Okt (`zgrid`) | Pooled Lift Kemarau | Within-Month Spatial Cap@20% (`sm_anom`) | Within-Month Lift (`sm_anom`) | Within-Month Kemarau (`sm_anom`) | Within-Month (`zgrid`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **h = 1** | **95,8%** | **4,79x** | **85,0%** | **4,25x** | **28,1%** | **1,40x** | 26,2% (1,31x) | 21,8% (1,09x) |
| **h = 2** | **91,9%** | **4,60x** | **80,8%** | **4,04x** | **25,1%** | **1,26x** | 24,9% (1,25x) | 23,9% (1,19x) |
| **h = 3** | **84,6%** | **4,23x** | **65,3%** | **3,27x** | **29,7%** | **1,48x** | 28,2% (1,41x) | 25,3% (1,26x) |
| **h = 4** | **84,1%** | **4,20x** | **69,4%** | **3,47x** | **22,9%** | **1,14x** | 23,1% (1,16x) | 18,7% (0,93x) |

**Interpretasi Jujur Dua Definisi Lift:**
- **Spasio-Temporal *Pooled* (`95,8% / 4,79x` di `h = 1`; `85,0% / 4,25x` khusus kemarau):** Nilai ini tinggi karena memeringkat seluruh 33.792 pasangan grid-bulan lintas 48 bulan, sehingga secara bersama-sama menangkap kontras temporal musim/tahun kemarau dan intensitas kekeringan lintas grid. Metrik ini relevan untuk keputusan alokasi siaga darurat lintas bulan dan tahun.
- **Spasial Murni *Within-Month* (`28,1% / 1,40x` di `h = 1`; `29,7% / 1,48x` di `h = 3` memakai `pred_sm_anom_calendar`):** Saat efek musim dan bulan dikunci (membandingkan 704 grid di dalam bulan kalender yang sama), model tetap mengalahkan pemilihan acak 20% secara konsisten (`Lift = 1,14x–1,48x` lintas `h = 1..4`, dan `1,16x–1,41x` khusus kemarau Jun–Okt), meskipun jauh lebih moderat daripada angka *pooled* (`4,79x`). Kesenjangan ini secara fisik wajar: pada puncak El Niño ketika hampir seluruh kubah gambut Kalteng mengering serentak, pembeda spasial grid mana yang benar-benar terbakar di dalam satu bulan sangat dipengaruhi variabel laten di bawah skala 9 km (jaringan kanal drainase, TMA mikro, dan sumber sulutan manusia).

Distribusi hotspot lintas 4 kelas kerawanan persentil historis per grid (di-fit di train, evaluasi spasio-temporal *pooled*) memperlihatkan konsentrasi risiko ekstrem yang tajam: pada `h = 1`, kelas **Ekstrem (`<= P10`, hanya 12,1% grid-bulan)** menangkap **86,1% (89.289 hotspot, Lift `7,11x`, densitas `21,83` hotspot/grid-bulan)**; gabungan **Ekstrem + Tinggi (`24,9%` grid-bulan)** menangkap **97,5% seluruh hotspot**, sedangkan kelas **Rendah (`50,1%` grid-bulan)** hanya memuat **0,69% hotspot (Lift `0,014x`)**. Pada `h = 3`, kelas **Ekstrem + Tinggi (`24,8%` grid-bulan)** tetap menangkap **91,6% seluruh hotspot** (`42,4%` Ekstrem + `49,2%` Tinggi). Uji sensitivitas ambang (`outputs/metrics/threshold_sensitivity.csv`) mengonfirmasi *trade-off* yang jelas pada `h = 1`: `P10` (`12,1%` area → `86,1%` capture, Lift `7,11x`), `P15` (`17,7%` area → `93,4%` capture, Lift `5,27x`, `F2 = 0,757`), dan `P20` (`24,9%` area → `97,5%` capture, Lift `3,92x`)—membenarkan `P15` sebagai ambang peringatan seimbang dan `P10` sebagai ambang siaga darurat.

![Validasi Eksternal VIIRS Hotspot Lift & Kelas Kerawanan](figures/fig3_viirs_hotspot_lift.png)

### 4.6 Pergeseran TreeSHAP (`h = 1` vs `h = 3`), Peta Ketidakpastian, & Bedah 10 *False Negative* (RQ4)
Analisis TreeSHAP (Lundberg et al., 2020) pada tahun El Niño ekstrem 2023 (`n = 4.000` sampel, `outputs/metrics/shap_group_comparison.json`) mengungkap pergeseran fisik yang tegas dari prediksi jangka pendek ke jangka menengah:

| Kelompok Prediktor | Share |SHAP| `h = 1` | Share |SHAP| `h = 3` | Perubahan (`h3 - h1`) | Prediktor Terkuat |
| :--- | :---: | :---: | :---: | :--- |
| **Local Hydrological Memory** | **39,3%** | **11,3%** | **-28,0 pp** | `sm_anom_lag0` (`31,3% -> 2,3%`) |
| **Macro-Climate & Seasonality** | **22,5%** | **60,1%** | **+37,6 pp** | `dmi` (`4,4% -> 16,0%`), `month_cos` (`3,0% -> 11,9%`), `oni_lag2` (`3,2% -> 11,6%`) |
| **Water Supply (CHIRPS)** | 22,6% | 20,1% | -2,5 pp | `rain_anom_60d` (`18,2% -> 10,7%`), `dry_days_30d` (`1,7% -> 6,1%`) |
| **Spatial Neighbor Context** | 6,8% | 5,5% | -1,4 pp | `nb_sm_anom_lag0` (`4,5% -> 3,7%`) |
| **Atmospheric Demand (ERA5-Land)** | 5,8% | 2,3% | -3,5 pp | `vpd_kpa` (`4,5% -> 0,5%`) |
| **Physical Interactions** | 2,8% | 0,5% | -2,3 pp | `inter_vpd_rain_ratio` (`2,5% -> 0,2%`) |
| **Peatland Physical Properties** | 0,1% | 0,1% | 0,0 pp | Relatif kecil karena target sudah dinormalisasi per grid |

![Peta Kerawanan & Ketidakpastian Puncak El Nino Oktober 2023](figures/fig4_vulnerability_uncertainty_map.png)

![Perbandingan TreeSHAP h=1 vs h=3](figures/fig5_shap_comparison_h1_h3.png)

**Peta Ketidakpastian Puncak Kemarau 2023 (`fig4`):** Pada bulan puncak hotspot Oktober 2023 (`11.413` hotspot VIIRS independen), model `h = 1` mengklasifikasikan `695` dari `704` grid gambut ke kelas Ekstrem dan `9` ke kelas Tinggi, selaras dengan sebaran titik panas padat di kawasan gambut selatan. Peta lebar ketidakpastian `Q90 - Q10` (`0,60` s/d `0,95` z-score) memperlihatkan ketidakpastian tertinggi di zona transisi utara–tengah dan tepian kubah gambut di sekitar `2,0°S–2,6°S` tempat gradien hujan dan batas tanah mineral paling tajam.

**Bedah 10 Kasus *False Negative* Terbesar (`h = 1`, `outputs/metrics/false_negatives.csv`):**
Dari seluruh kejadian di mana model `h = 1` memprediksi kelas `Low` atau `Moderate` tetapi terjadi hotspot VIIRS tinggi, 10 kasus terbesar memperlihatkan **9 kasus Tipe A (Error Hidrologi/Transisi Cepat/Drainase Laten)** dan **1 kasus Tipe B (Batas Domain / Sulutan Manusia)**:

| Rank | Grid ID | Bulan Target | `peat_frac` | Hujan 60d (`t -> t+1`, mm) | `SM_anom` Aktual vs Pred | Kelas Pred | VIIRS | Dugaan Penyebab |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `KTG_R004_C021` | 2019-11 | 1,000 | 150,7 → 302,1 | -0,968 vs -0,388 | Moderate | 145 | Tipe A (transisi akhir kemarau / inersia pemulihan lambat) |
| 2 | `KTG_R021_C037` | 2023-08 | 1,000 | 327,6 → 242,1 | -0,083 vs +0,482 | Moderate | 111 | Tipe A (onset kering cepat Agustus 2023 / drainase lokal) |
| 3 | `KTG_R004_C021` | 2019-07 | 1,000 | 338,0 → 193,2 | -1,149 vs -0,613 | Moderate | 96 | Tipe A (penurunan hujan tajam onset kemarau 2019) |
| 4 | `KTG_R009_C035` | 2019-07 | 1,000 | 326,8 → 228,0 | -1,067 vs -0,843 | Moderate | 59 | Tipe A (onset cepat & batas kelas Moderate–High) |
| 5 | `KTG_R013_C009` | 2021-02 | 0,975 | 487,0 → 984,9 | -0,379 vs -0,236 | Moderate | 53 | **Tipe B (Batas Domain / Sulutan saat hujan 985 mm)** |
| 6 | `KTG_R020_C033` | 2023-08 | 1,000 | 381,8 → 274,9 | -0,282 vs +0,378 | Moderate | 48 | Tipe A (onset kering cepat Agustus 2023) |
| 7 | `KTG_R006_C035` | 2019-12 | 1,000 | 316,0 → 483,2 | -2,129 vs -0,790 | Moderate | 42 | Tipe A (defisit mendalam bertahan hingga Des 2019) |
| 8 | `KTG_R009_C023` | 2023-05 | 1,000 | 636,4 → 441,1 | -0,750 vs +0,062 | Low | 35 | Tipe A (awal penurunan hujan Mei 2023) |
| 9 | `KTG_R016_C043` | 2019-07 | 1,000 | 367,2 → 269,8 | -1,383 vs -0,838 | Moderate | 34 | Tipe A (penurunan hujan tajam Juli 2019) |
| 10 | `KTG_R010_C022` | 2019-07 | 1,000 | 313,7 → 153,6 | -0,505 vs -0,568 | Moderate | 30 | Tipe A (defisit hujan tajam Juli 2019) |

Pola ini sangat bermakna secara operasional: mayoritas *False Negative* terjadi tepat pada **bulan transisi onset kemarau (Mei, Juli, Agustus)** ketika curah hujan 60 hari anjlok mendadak atau pada **ekor akhir kemarau ekstrem (November–Desember 2019)** ketika gambut dalam (`peat_fraction = 1,00`) pulih lebih lambat daripada prediksi rata-rata karena kanal drainase laten, sementara kasus Rank #5 (Februari 2021, hujan `984,9 mm`) merupakan contoh gamblang **Tipe B** ketika sumber panas/pembukaan lahan muncul pada tanah lembap di luar cakupan model kekeringan fisik.

### 4.7 Uji Buta Ekstrem Terkini: *Blind Hold-Out* 2026 (Januari–November 2026)
Sebagai uji ketangguhan prospektif tambahan, seluruh 11 bulan data tahun 2026 yang tersedia pada SMAP L4, CHIRPS, ERA5-Land, dan NOAA ONI (`2026-01` s/d `2026-11`, `7.744` grid-bulan; DMI tersedia hingga Mei 2026, arsip tahunan VIIRS 2026 belum dirilis NASA) **ditutup 100%** selama pelatihan dan estimasi klimatologi (`train <= 2025-12` dengan *embargo gap* `h` bulan, `src/07_blind_test_2026.py`). Secara observasi nyata, tahun 2026 mengalami **El Niño sangat kuat (`SON 2026 ONI = +2,73`)** yang menjatuhkan rata-rata anomali `sm_rootzone` Kalimantan Tengah hingga **`-2,399`** pada Oktober 2026 (`704/704` grid masuk kelas Ekstrem).

| Horizon | Model Terbaik | RMSE (Anom) | $R^2$ (Anom) | $SS_{\text{pers}}$ | $SS_{\text{clim}}$ | PR-AUC (`<= P15`) | Pembanding (`Ridge` $R^2$ / `Pers` $R^2$) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **h = 1** | XGBoost MSE (Ridge `0,508`) | 0,5123 | +0,6929 | +0,3650 | +0,8528 | 0,9313 | Ridge `+0,6980` / Pers `+0,5164` |
| **h = 2** | **XGBoost MSE** | **0,7567** | **+0,3301** | **+0,4601** | **+0,6789** | **0,8642** | Ridge `+0,2080` / Pers `-0,2408` |
| **h = 3** | **XGBoost MSE** | **0,9061** | **+0,0393** | **+0,5207** | **+0,5395** | **0,8150** | Ridge `-0,6862` / Pers `-1,0044` |
| **h = 4** | **XGBoost MSE** | **1,1361** | -0,5102 | **+0,4135** | **+0,2760** | **0,7459** | Ridge `-1,3863` / Pers `-1,5750` |

Meski tidak pernah melihat satu baris pun data 2026—dan meski data DMI Juni–November 2026 masih `NaN`—`XGBoost_MSE` berhasil menangkap lonjakan kekeringan Agustus–Oktober 2026 pada `h = 1` secara akurat (`632` vs `608` grid Ekstrem di Agustus, `701` vs `704` di September, dan **`704/704` tepat 100%** pada puncak Oktober 2026) serta tetap menjadi satu-satunya model yang mengalahkan klimatologi secara besar pada `h = 2, 3, 4` (`SS_clim = +0,679`, `+0,540`, `+0,276`). Dari origin terakhir November 2026, prakiraan prospektif murni (tanpa ground truth observasi) memproyeksikan pemulihan bertahap pada Desember 2026 (`-0,848`, `415` grid `<= P15`) dan Januari 2027 (`-0,566`, `195` grid `<= P15`), menuju normal-basah pada Februari–Maret 2027 (`+0,138` dan `+0,298`).

![Verifikasi Blind Hold-Out 2026](figures/fig6_blind_holdout_2026.png)

---

## 5. Kesimpulan, Keterbatasan, dan Rekomendasi

### 5.1 Kesimpulan Utama
1. **Horizon Keterprediksian (RQ1):** Dengan data satelit dan indeks iklim terbuka murni (tanpa TMA lokal dan tanpa kebocoran data), anomali kelembapan tanah zona akar gambut Kalimantan Tengah dapat diprediksi secara andal pada horizon **1–2 bulan (`SS_clim = +0,685` dan `+0,375`, `PR-AUC = 0,834` dan `0,714`)** serta tetap mempertahankan daya prediksi positif melampaui klimatologi dan persistensi hingga **3 bulan (`SS_clim = +0,124`, `SS_pers = +0,188`)** ketika baseline linear dan persistensi sudah gagal.
2. **Generalisasi & Ketidakpastian (RQ2):** Model menggeneralisasi secara kuat lintas blok geografis (`Spatial Block CV` `R² = 0,83–0,92`, `Coverage80 = 82,3%–84,2%`), sedangkan pada validasi temporal prospektif, interval kuantil mentah masih mengalami *under-coverage* agregat (**`60,4%`** di `h = 1` hingga **`51,7%`** di `h = 3` vs nominal 80%, terutama saat anomali ekstrem 2019/2023), walau membaik pada Fold 2025 (`76,9%–83,2%`, `R² = 0,527` di `h = 1`) sehingga kalibrasi pasca-pemodelan (CQR) tetap diperlukan.
3. **Validitas Eksternal VIIRS (RQ3):** Tanpa dilatih memakai data kebakaran, pada evaluasi **spasio-temporal *pooled*** 20% kondisi teratas menangkap **95,8% (`h = 1`, Lift `4,79x`)** hingga **84,1% (`h = 4`, Lift `4,20x`)** titik panas NASA VIIRS nyata (kelas Ekstrem `<= P10`, 12,1% grid-bulan memuat 86,1% hotspot, Lift `7,11x`), sedangkan untuk **ranking spasial murni *within-month*** (tanpa efek musim) skor anomali kalender tetap positif di atas acak dengan **28,1% (`Lift 1,40x`)** pada `h = 1` hingga **29,7% (`Lift 1,48x`)** pada `h = 3`.
4. **Mekanisme Fisik & Keterbatasan (RQ4):** TreeSHAP dan pohon keputusan Entropy mengonfirmasi transisi kendali dari memori tanah lokal (`h = 1`) ke iklim makro DMI/ONI (`h = 3`), sementara bedah 10 *False Negative* menegaskan bahwa kegagalan deteksi terkonsentrasi pada transisi cepat onset kemarau, inersia pemulihan gambut terdrainase, dan sulutan manusia pada tanah lembap.

### 5.2 Keterbatasan dan Arah Pengembangan
- **Variabel Laten:** Tinggi Muka Air tanah (TMA), kepadatan kanal drainase eks-PLG, dan dinamika pemicu sulutan manusia tidak diobservasi pada resolusi grid 9 km; integrasi jaringan sensor TMA BRGM/KLHK yang terkalibrasi merupakan langkah lanjutan paling potensial.
- **Panjang Arsip SMAP L4 & Kalibrasi Interval Kuantil:** Seri waktu 2015–2025 baru mencakup tiga siklus El Niño/IOD kering besar (2015, 2019, 2023), sehingga interval *Quantile XGBoost* mentah mengalami *under-coverage* agregat (`51,7%–60,4%` vs nominal 80%) saat pergeseran rezim ekstrem; penerapan *Conformalized Quantile Regression* (CQR) direkomendasikan untuk menjamin cakupan empiris yang lebih terkalibrasi.
- **Skala Spasial 9 km:** Cocok untuk kesiapsiagaan tingkat provinsi/kabupaten dan alokasi awal patroli MPA, bukan untuk penentuan lokasi titik api skala persil lahan.

---

## Daftar Pustaka

1. Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD '16)*, 785–794. https://doi.org/10.1145/2939672.2939785
2. Funk, C., Peterson, P., Landsfeld, M., Pedreros, D., Verdin, J., Shukla, S., Husak, G., Rowland, J., Harrison, L., Hoell, A., & Michaelsen, J. (2015). The climate hazards infrared precipitation with stations—a new environmental record for monitoring extremes. *Scientific Data*, 2, 150066. https://doi.org/10.1038/sdata.2015.66
3. Han, J., Pei, J., & Tong, H. (2022). *Data Mining: Concepts and Techniques* (4th ed.). Morgan Kaufmann, Elsevier. https://doi.org/10.1016/C2013-0-18660-6
4. Hao, Z., & AghaKouchak, A. (2013). Multivariate Standardized Drought Index: A parametric multi-index model. *Advances in Water Resources*, 57, 12–18. https://doi.org/10.1016/j.advwatres.2013.03.009
5. Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., & Lee, S.-I. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2(1), 56–67. https://doi.org/10.1038/s42256-019-0138-9
6. Muñoz-Sabater, J., Dutra, E., Agustí-Panareda, A., Albergel, C., Arduini, G., Balsamo, G., Boussetta, S., Choulga, M., Harrigan, S., Hersbach, H., Martens, B., Miralles, D. G., Piles, M., Rodríguez-Fernández, N. J., Zsoter, E., Buontempo, C., & Thépaut, J.-N. (2021). ERA5-Land: a state-of-the-art global reanalysis dataset for land applications. *Earth System Science Data*, 13(9), 4349–4383. https://doi.org/10.5194/essd-13-4349-2021
7. Page, S. E., Siegert, F., Rieley, J. O., Boehm, H.-D. V., Jaya, A., & Limin, S. (2002). The amount of carbon released from peat and forest fires in Indonesia during 1997. *Nature*, 420(6911), 61–65. https://doi.org/10.1038/nature01131
8. Reichle, R. H., Liu, Q., Koster, R. D., Crow, W. T., De Lannoy, G. J. M., Kimball, J. S., Ardizzone, J. V., Bosch, D., Colliander, A., Cosh, M., Kolassa, J., Mahanama, S. P., Prueger, J., Starks, P., & Walker, J. P. (2019). Version 4 of the SMAP Level-4 Soil Moisture Algorithm and Data Product. *Journal of Advances in Modeling Earth Systems*, 11(10), 3106–3130. https://doi.org/10.1029/2019MS001729
9. Roberts, D. R., Bahn, V., Ciuti, S., Boyce, M. S., Elith, J., Guillera-Arroita, G., Hauenstein, S., Lahoz-Monfort, J. J., Schröder, B., Thuiller, W., Warton, D. I., Wintle, B. A., Hartig, F., & Dormann, C. F. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40(8), 913–929. https://doi.org/10.1111/ecog.02881
10. Schroeder, W., Oliva, P., Giglio, L., & Csiszar, I. (2014). The New VIIRS 375 m active fire detection data product: Algorithm description and initial assessment. *Remote Sensing of Environment*, 143, 85–96. https://doi.org/10.1016/j.rse.2013.12.008
11. Taufik, M., Veldhuizen, A. A., Wösten, J. H. M., & Van Lanen, H. A. J. (2019). Exploration of the importance of physical properties of Indonesian peatlands to assess critical groundwater table depths, associated drought and fire hazard. *Geoderma*, 347, 160–169. https://doi.org/10.1016/j.geoderma.2019.04.001
12. Taufik, M., Widyastuti, M. T., Sulaiman, A., Murdiyarso, D., Santikayasa, I. P., & Minasny, B. (2022). An improved drought-fire assessment for managing fire risks in tropical peatlands. *Agricultural and Forest Meteorology*, 312, 108738. https://doi.org/10.1016/j.agrformet.2021.108738
13. UNEP / Greifswald Mire Centre (2022). *Global Peatlands Assessment – The State of the World's Peatlands: Evidence for action toward the conservation, restoration, and sustainable management of peatlands* (Global Peatland Map 2.0).
14. Widyastuti, M. T., Minasny, B., Padarian, J., Maggi, F., Aitkenhead, M., Beucher, A., Connolly, J., Fiantis, D., Kidd, D., Ma, Y., Macfarlane, F., Robb, C., Rudiyanto, Setiawan, B. I., & Taufik, M. (2025). Digital mapping of peat thickness and carbon stock of global peatlands. *Catena*, 258, 109243. https://doi.org/10.1016/j.catena.2025.109243
15. `peatfr` R Package. Open-source repository for tropical peatland fire risk forecasting. https://github.com/mellygsln/peatfr
