# Pemodelan Spasial-Temporal Multi-Horizon Anomali Kekeringan Lahan Gambut untuk Pemetaan Kerawanan Terbakar di Kalimantan Tengah Berbasis Data Terbuka

**Status Dokumen:** Draf Laporan Akhir (Pasca-Audit Metodologis Ketat; Sinkron 100% dengan `outputs/metrics/` & `outputs/figures/`)  
**Wilayah Studi:** Provinsi Kalimantan Tengah, Indonesia (704 Sel Grid Gambut, 9 km × 9 km, `EPSG:6933`)  
**Rentang Panel Lengkap:** April 2015 – Desember 2025 (129 bulan; 90.816 baris panel, 0,000% missing variabel inti; 4 grid terisolasi derajat-0 pada konteks tetangga)  
**Target Utama Terkunci (A Priori Fisika *Smoldering*):** Anomali Kelembapan Tanah Zona Akar NASA SMAP L4 (`sm_rootzone`, 0–100 cm)

---

## Abstrak

Lahan gambut tropis Kalimantan Tengah (~50.057 km² pada 704 sel grid 9 km) menghadapi kerentanan tinggi terhadap kekeringan ekstrem dan kebakaran membara (*smoldering*) saat anomali iklim El Niño dan Indian Ocean Dipole (IOD) positif. Ketiadaan jaringan sensor Tinggi Muka Air tanah (TMA) merata berskala provinsi menghambat sistem peringatan dini berbasis stasiun tunggal. Penelitian ini merancang kerangka *Direct Multi-Horizon Forecasting* (`h = 1, 2, 3, 4` bulan ke depan) untuk memprediksi anomali kelembapan tanah zona akar (`sm_rootzone` NASA SMAP L4 Versi 8 — produk asimilasi mikrogelombang L-band dan *Catchment Land Surface Model*/CLSM) menggunakan fusi data satelit dan iklim terbuka independen (CHIRPS Daily, ERA5-Land Monthly, Global Peatland Map 2.0, PEATGRIDS, serta NOAA ONI dan DMI dengan penyelarasan akhir jendela bebas kebocoran). Seluruh statistik klimatologi, persentil kerawanan per grid, fitur ketetanggaan (`nb_sm_anom_lag0`, `nb_rain_30d`), scaler, dan parameter kalibrasi probabilitas residual di-fit ketat hanya pada data pelatihan hingga batas kausal `origin_cutoff = test_start - h` bulan (nol kebocoran pasca-origin dan lintas batas blok) dalam protokol validasi ganda: *Expanding Window Temporal CV* (uji tahun 2019, 2021, 2023, dan 2025) serta **Spatio-Temporal Block CV** (20 fold: 5 blok geografis × 4 tahun uji masa depan tanpa fitur koordinat mentah).

Pada *Expanding Window Temporal CV* agregat (`n = 33.792` grid-bulan uji per horizon; penilaian probabilitas setara menggunakan simpangan baku residual terkalibrasi di data latih tiap model, serta 95% CI MAE melalui *Moving-Block Bootstrap* 3-bulan pada deret galat bulanan provinsi), model non-linear berbasis pohon mempertahankan *Forecast Skill Score* positif melampaui baseline klimatologi dan persistensi hingga horizon 4 bulan. Pada `h = 1`, `Multiple_OLS`/`Ridge` sedikit unggul pada RMSE titik (`0,4588` vs `0,4708` `XGBoost_MSE`, `R² = 0,6957` vs `0,6795`, `SS_clim = +0,7007` vs `+0,6847`), sementara `XGBoost_MSE` memimpin deteksi kekeringan ekstrem (`PR-AUC = 0,8614`, `Recall = 0,7486`, `F2 = 0,7572`, `Brier = 0,0774` vs `Ridge` `0,8207` / `0,0892`). Pada `h = 2`, `XGBoost_MSE` unggul penuh di seluruh metrik regresi (`RMSE = 0,6633`, `R² = 0,3626`, `SS_clim = +0,3724` vs `Simple_OLS` `0,3368`, `Persistence` `0,2699`, dan `Ridge` `0,2522`). Pada `h = 3`, `XGBoost_Q50` (loss median/L1) justru melampaui `XGBoost_MSE` (`RMSE = 0,7527` vs `0,8011`, `R² = 0,1988` vs `0,0925`, `SS_clim = +0,2098` vs `+0,1049`, dengan `Simple_OLS` juga tetap positif `+0,1020`, saat `Persistence` dan `Ridge` gagal ke `SS_clim < 0`), sebelum skill melemah mendekati batas klimatologi pada `h = 4` (`XGBoost_MSE` `SS_clim = +0,0577`, `R² = 0,0452`). Validasi **Spatio-Temporal Block CV** menghasilkan profil peluruhan yang hampir identik (`XGBoost_MSE` `R² = 0,6773`, `0,3559`, `0,1255`, `0,0654`; `XGBoost_Q50` `h = 3` `R² = 0,2069`), mengonfirmasi transferabilitas spasial sejati ke blok gambut baru tanpa artefak sinkronisasi temporal. Estimasi selang non-parametrik *Quantile XGBoost* mentah (`Q10/Q90`) belum terkalibrasi penuh pada agregat OOF (`Coverage80` **`60,4%`**, `57,3%`, **`52,9%`**, `51,2%` vs nominal 80%, meski membaik ke `76,9%–82,9%` pada Fold 2025), namun kalibrasi *Conformalized Quantile Regression* (CQR) pra-2026 pada uji buta Super El Niño 2026 menaikkan cakupan dari `63,0%` menjadi **`81,7%`** (`h = 1`) dan dari `48,4%–36,2%` menjadi `76,7%–73,0%` (`h = 2..4`).

Tanpa pernah memasukkan data kebakaran ke pelatihan, validasi eksternal independen terhadap 103.706 titik panas NASA FIRMS VIIRS 375m menyajikan dua ukuran secara sejajar: (1) untuk **ranking spasial murni dalam bulan yang sama (*within-month*)**, skor anomali kalender (`pred_sm_anom_calendar`) konsisten di atas tebakan acak 20% dengan **28,1% (`Lift = 1,40x`)** pada `h = 1`, **27,2% (`1,36x`)** pada `h = 2`, **33,7% (`1,68x`)** pada `h = 3`, dan **21,5% (`1,07x`)** pada `h = 4` (melampaui observasi SMAP L4 aktual `0,97x–1,02x` karena kontribusi sinyal gradien hujan CHIRPS dan VPD ERA5-Land); (2) untuk **ranking spasio-temporal *pooled* lintas bulan dan tahun** (`pred_drought_index_zgrid`), 20% kondisi teratas menangkap **95,8% (`4,79x`)** di `h = 1`, **91,1% (`4,56x`)** di `h = 2`, **80,3% (`4,01x`)** di `h = 3`, dan **82,3% (`4,11x`)** di `h = 4` — dibandingkan **baseline kalender musiman saja (`79,8%`, `Lift = 3,99x` seluruh OOF; `53,6%`, `2,68x` kemarau Jun–Okt)**, membuktikan nilai tambah nyata hingga `+16,0` poin persentase (seluruh OOF) dan `+31,4` poin persentase (kemarau) pada `h = 1..2` sebelum menyatu ke pola musiman pada `h = 3..4`. Analisis TreeSHAP dan pohon keputusan Entropy mengonfirmasi pergeseran kendali fisik dari memori hidrologi lokal pada `h = 1` (`39,3%` turun ke `10,9%` di `h = 3`, `-28,4 pp`) menuju iklim makro ONI/DMI dan musiman (`22,5%` melonjak ke `62,5%`, `+40,1 pp`). Uji buta 2026 di bawah perlakuan imputasi DMI seragam (`uniform_train_median_dmi`) serta ablasi 3-arah DMI (`drop_dmi_features`) membuktikan keunggulan `XGBoost_MSE` atas `Ridge` di seluruh `h = 1..4` bukan artefak `NaN`. Model ini memprediksi **kondisi kekeringan fisik bahan bakar gambut (kerawanan terbakar)** dan ketidakpastiannya, bukan kepastian kejadian api maupun atribusi pihak tertentu.

---

## 1. Pendahuluan

### 1.1 Latar Belakang dan Urgensi Wilayah Studi
Provinsi Kalimantan Tengah merupakan salah satu hamparan kubah gambut tropis terluas di dunia, meliputi kawasan bekas Proyek Lahan Gambut (eks-PLG) dan ekosistem Taman Nasional Sebangau (Page et al., 2002; Taufik et al., 2019). Pada periode anomali iklim kering ekstrem—terutama El Niño 2015, IOD positif kuat 2019, El Niño 2023, dan El Niño kuat 2026—penurunan tajam kadar air lapisan gambut memicu kebakaran bawah permukaan (*smoldering*) yang menghasilkan emisi karbon masif dan kabut asap lintas batas. Arsip pengamatan NASA FIRMS VIIRS 375m yang diagregasi ke Master Grid gambut penelitian ini mencatat lonjakan tajam titik panas pada tahun ekstrem kering (`172.091` deteksi pada 2015, `77.344` pada 2019, dan `25.377` pada 2023) dibandingkan tahun basah La Niña (`480` deteksi pada 2021 dan `285` pada 2022).

Sebagian besar perangkat pemodelan kerawanan kebakaran gambut terdahulu bertumpu pada pengukuran langsung Tinggi Muka Air tanah (TMA) di tingkat stasiun titik tunggal. Dalam praktik operasional skala provinsi, ketersediaan sensor TMA lapangan sangat timpang secara spasial dan sering mengalami kekosongan data. Pemanfaatan fusi data satelit terbuka global—terutama produk mikrogelombang NASA SMAP Level-4 yang menembus awan dan asap—membuka peluang pemantauan serta peramalan kekeringan fisik bahan bakar gambut secara merata pada skala grid provinsi (~9 km), dengan tetap mengakui keterbatasan bahwa produk L4 merupakan hasil asimilasi model permukaan tanah (CLSM) dan bukan pengganti langsung sensor TMA skala tapak.

### 1.2 Pertanyaan Penelitian (Research Questions)
Penelitian ini menjawab empat pertanyaan penelitian yang terkunci sejak awal perancangan:
1. **RQ1 (Akurasi & Horizon Keterprediksian):** Seberapa jauh ke depan (`h = 1, 2, 3, 4` bulan) anomali kekeringan tanah gambut skala grid (~9 km) di Kalimantan Tengah dapat diprediksi melampaui baseline *Persistence* dan *Climatology* hanya memakai data satelit dan indeks iklim terbuka?
2. **RQ2 (Generalisasi Spasial-Temporal & Ekstrem Iklim):** Seberapa konsisten performa model saat diuji pada tahun kekeringan ekstrem (2019, 2023, dan *Blind Hold-Out* 2026), tahun basah (2021), tahun hold-out normal (2025), serta pada blok wilayah gambut dan tahun masa depan yang disembunyikan serentak (*Spatio-Temporal Block CV*)?
3. **RQ3 (Validitas Domain — Inversi Target):** Berapa persen titik panas nyata NASA VIIRS 375m yang tertangkap pada 20% kondisi teratas yang diprediksi paling kering 1–4 bulan sebelumnya—baik secara *within-month* spasial murni maupun *pooled* spasio-temporal dibanding baseline musiman—tanpa pernah melatih model memakai data kebakaran?
4. **RQ4 (Ketidakpastian & Keterbatasan):** Di wilayah mana ketidakpastian prediksi (`Q90 - Q10`) dan *false negative* paling tinggi, serta faktor laten apa (asimilasi CLSM, drainase kanal, TMA, sulutan manusia) yang menjelaskannya?

### 1.3 Batas Klaim Ilmiah & Kontribusi Autentik
Seluruh kode, peta, dan analisis dalam laporan ini mematuhi kontrak batas klaim:
- **Yang dimodelkan:** Kondisi kekeringan fisik bahan bakar gambut (*fuel flammability/dryness*) skala regional-meso (9 km) pada horizon `1–4` bulan beserta rentang ketidakpastian kuantitatif (`Q10–Q90` & CQR).
- **Yang TIDAK diklaim:** Model ini tidak memprediksi kepastian munculnya titik api atau lokasi api skala persil lahan (karena sumber sulutan manusia/petir dan drainase kanal mikro tidak diobservasi) dan tidak mengatribusikan kebakaran kepada perusahaan, kelompok masyarakat, atau pihak tertentu.

Empat kontribusi autentik penelitian ini meliputi: (1) pengukuran objektif *Forecast Skill Decay* multi-horizon (`h = 1..4`) pada grid equal-area `EPSG:6933` dengan disiplin kausalitas ketat `origin_cutoff = test_start - h` bulan dan *Spatio-Temporal Block CV*; (2) pemisahan sumber curah hujan (CHIRPS), penguapan atmosfer (ERA5-Land VPD), telekoneksi iklim makro (NOAA ONI/DMI bebas kebocoran kalender), dan target asimilasi mikrogelombang (SMAP L4), lengkap dengan uji ablasi 3-arah missingness DMI pada Blind 2026; (3) kuantifikasi ketidakpastian melalui *Quantile XGBoost* (`Q10/Q50/Q90`), CQR pra-2026, probabilitas residual terkalibrasi setara, dan *Moving-Block Bootstrap* 95% CI; serta (4) validasi eksternal lintas-modalitas terhadap NASA VIIRS 375m yang memisahkan *within-month spatial lift*, *pooled lift*, dan baseline musiman-saja lengkap dengan bedah 10 kasus *False Negative*.

---

## 2. Tinjauan Pustaka & Landasan Konseptual

### 2.1 Hidrologi Gambut Tropis, Pilar Risiko Kebakaran, & Karakteristik NASA SMAP L4
Dalam ilmu kebakaran (*fire science*), risiko kebakaran lahan gambut ditopang oleh tiga pilar: (1) ketersediaan dan kekeringan bahan bakar (*fuel dryness*), (2) cuaca api (*fire weather* seperti suhu dan *Vapor Pressure Deficit*/VPD), dan (3) sumber sulutan (*ignition*). Lapisan gambut permukaan (0–5 cm, `sm_surface`) cepat merespons hujan harian dan menentukan kemudahan sulutan awal (*flaming*), sedangkan lapisan zona akar (0–100 cm, `sm_rootzone`) memiliki inersia hidrologi lebih tinggi dan menentukan kerentanan kebakaran membara (*smoldering*) yang berkepanjangan (Taufik et al., 2019; Taufik et al., 2022). Secara pedologis, tanah gambut tropis (*Histosols*) memiliki kandungan karbon organik (SOC) tinggi namun bersifat masam dan miskin hara tersedia (*oligotrophic*); oleh sebab itu proporsi luas gambut (`peat_fraction`) dan ketebalan gambut (`peat_thickness_cm`) diperlakukan sebagai proksi beban bahan bakar dan kapasitas porositas penyimpan air, bukan indikator kesuburan pertanian.

**Catatan Kritis Sifat Target NASA SMAP L4 (`SPL4SMGP/008`):** Berbeda dari pengukuran sensor TMA sumur pantau di lapangan, NASA SMAP L4 bukan radar yang menembus langsung hingga kedalaman 100 cm di bawah kanopi hutan rawa gambut padat. Pada vegetasi berkanopi rapat dengan *Vegetation Optical Depth* (VOD) tinggi, sinyal L-band SMAP mengalami atenuasi sehingga estimasi `sm_rootzone` sangat bertumpu pada asimilasi *Catchment Land Surface Model* (CLSM) internal NASA yang digerakkan curah hujan GEOS/NOAA (Reichle et al., 2019). Konsekuensinya: (1) model ML yang dilatih dengan CHIRPS + ERA5-Land untuk memprediksi SMAP L4 `sm_rootzone` membawa **risiko *model-to-model emulation*** terhadap dinamika neraca air CLSM; dan (2) CLSM global beresolusi 9 km tidak memodelkan jaringan kanal drainase mikro eks-PLG maupun histeresis retensi air gambut fibrik–hemik–saprik. Oleh sebab itu, prediksi `sm_rootzone` diposisikan sebagai **proksi kekeringan hidro-meteorologi skala meso (9 km)** yang tetap memerlukan validasi terhadap stasiun TMA insitu (mis. SIPALAGA BRGM) sebelum diterapkan pada skala tapak.

### 2.2 Perbandingan Substantif terhadap Paket `peatfr`
Penelitian ini terinspirasi secara konseptual oleh kerangka hidro-klimatologi paket R terbuka `peatfr` (`https://github.com/mellygsln/peatfr`), namun memiliki enam perbedaan mendasar pada unit analisis, target, dan protokol validasi:

| Aspek | `peatfr` (R Package) | Penelitian Ini (Kalimantan Tengah) |
| :--- | :--- | :--- |
| **Unit Analisis** | Deret waktu tingkat titik / stasiun tunggal | Panel spasial-temporal grid provinsi 9 km × 9 km (`EPSG:6933`, 704 grid) |
| **Ketergantungan TMA** | Membutuhkan pengukuran *water table* (TMA) langsung | Mengatasi ketiadaan sensor TMA merata dengan fusi satelit terbuka (TMA & kanal sebagai variabel laten) |
| **Formulasi Target** | Peramalan seri menuju *Peat Fire Vulnerability Index* (PFVI) komposit | **Inversi target:** Regresi langsung anomali `sm_rootzone(t + h)` (`h = 1..4`) lalu konversi persentil historis per grid |
| **Evaluasi Horizon** | Forecasting seri lokal (ARIMA / LSTM / GRU) | *Direct Multi-Horizon Predictability* & kurva *Forecast Skill Decay* (`h = 1..4`) |
| **Ketidakpastian** | Tidak eksplisit pada peta spasial | *Quantile Regression* (`Q10/Q50/Q90`), CQR pra-2026, & peta lebar ketidakpastian spasial |
| **Validasi Eksternal** | Evaluasi seri internal | *Expanding Window CV* (cutoff `<= test_start - h`) + **Spatio-Temporal Block CV** + *VIIRS Lift* (Pooled vs Within-Month vs Seasonality) & *False Negative* |

### 2.3 Pemetaan terhadap Kerangka CRISP-DM, KDD, dan Empat Fungsi Data Mining
Selaras dengan fondasi keilmuan Data Mining (Han, Pei, & Tong, 2022), seluruh alur kerja mengikuti siklus CRISP-DM dan KDD (dari *Staging Area* di `data/raw/`, *Enrichment* multi-sumber menuju kubus multidimensi `Grid × Waktu` di `data/processed/kalteng_panel.parquet`, hingga pemodelan dan evaluasi):
1. **Deskripsi:** Statistik deskriptif lengkap (Mean, Median, Q1/Q2/Q3, Range, Varians, Standar Deviasi) serta distribusi musiman variabel hidro-klimatologi (`fig0`).
2. **Estimasi Selang:** Selang Kepercayaan 95% berbasis **Moving-Block Bootstrap** (`block_len = 3` bulan, `B = 1.000` iterasi) pada rata-rata galat absolut bulanan tingkat provinsi (mengatasi autokorelasi spasial-temporal dan menghindari *pseudoreplication* $\sqrt{704}$) serta selang prediksi non-parametrik 80% (`[Q10, Q90]` mentah dan CQR).
3. **Prediksi Regresi Berjenjang:** Dari *Simple Linear Regression (OLS 1 fitur)* → *Multiple OLS* (persamaan eksplisit `h = 1`) → *Ridge Regression* → *XGBoost Regressor* MSE & Kuantil (Chen & Guestrin, 2016).
4. **Klasifikasi & Ekstraksi Aturan Keputusan:** Konversi ambang kekeringan ekstrem (`<= P15`) dengan skor probabilitas residual-terkalibrasi yang setara antar model, serta ekstraksi aturan `JIKA ... AND ... MAKA ...` menggunakan *Surrogate Decision Tree* (`criterion="entropy"`, `max_depth=3`) berbasis *Entropy* dan *Information Gain*.

---

## 3. Metodologi & Arsitektur Pipeline Data

### 3.1 Master Grid Equal-Area (`EPSG:6933`), Topologi Tetangga, dan Uji Sensitivitas Gambut
Batas administrasi Provinsi Kalimantan Tengah diambil dari GADM v4.1 Level 1 (`bbox: 110.7322°E–115.8470°E, 3.5436°S–0.7933°N`) dan diproyeksikan ke sistem koordinat *equal-area* **EPSG:6933 (WGS 84 / NSIDC EASE-Grid 2.0 Global)** yang sejajar langsung dengan grid SMAP L4 9 km. Dari fishnet 9.000 m × 9.000 m, sebanyak **1.855 sel daratan** memenuhi syarat `land_fraction >= 0.70` untuk menghindari kontaminasi sinyal air laut di wilayah pesisir. Ekstraksi luas gambut dari *Global Peatland Map 2.0* (`projects/sat-io/open-datasets/GLOBAL-PEATLAND-DATABASE`, UNEP/Greifswald Mire Centre, 2022) dan ketebalan gambut dari *PEATGRIDS* (`projects/sat-io/open-datasets/PEATGRIDS/THICKNESS_CM`, Widyastuti et al., 2025) melalui Google Earth Engine (WKT1 `EPSG:6933`) menghasilkan uji sensitivitas ambang berikut (`outputs/metrics/grid_sensitivity.json`):

| Ambang `peat_fraction` | Jumlah Grid 9 km | Estimasi Luas Gambut (km²) | Rata-Rata `peat_fraction` | Rata-Rata Ketebalan (cm) | Status |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `>= 0.15` | 721 | 50.305 | 0,861 | 257,6 | Uji sensitivitas |
| **`>= 0.20`** | **704** | **50.057** | **0,878** | **257,7** | **Terkunci (`project.yaml`)** |
| `>= 0.30` | 663 | 49.238 | 0,917 | 257,4 | Uji sensitivitas |

Ambang `peat_fraction >= 0.20` dikunci karena sangat stabil (hanya berkurang 17 sel atau 2,4% dari ambang `0.15`) sambil membuang grid pinggiran dominan tanah mineral. Ke-704 grid dipartisi secara deterministik menjadi 5 blok spasial kompak (`Block 0: 124`, `Block 1: 133`, `Block 2: 137`, `Block 3: 161`, `Block 4: 149`). Audit topologi graf ketetanggaan 8 arah (*Queen contiguity*, `neighbor_graph_audit` di `outputs/metrics/target_selection_audit.json`) mencatat **4.780 pasangan terarah** pada **700 grid terhubung** (rata-rata derajat **`6,83`** pada grid terhubung, atau **`6,79`** di seluruh 704 grid) serta **`4` grid terisolasi (derajat 0)**: `KTG_R031_C030`, `KTG_R034_C052`, `KTG_R036_C032`, dan `KTG_R037_C047`. Pada 4 sel kantong gambut terpencil ini, fitur konteks tetangga (`nb_sm_anom_lag0`, `nb_rain_30d`) bernilai `NaN` secara struktural (bukan missing sensor) dan diimputasi dengan median latih pada model linear atau ditangani terarah oleh pohon XGBoost, sementara seluruh variabel observasi satelit dan iklim inti tetap memiliki `0,000%` missing.

### 3.2 Akuisisi Data Terbuka, Cleaning Fisik, Kalender Bebas Celah, & *Publication Lag*
Seluruh dataset diambil dari sumber terbuka resmi (tanpa data sintetis/dummy) dan di-reindex secara eksplisit pada kalender bulanan lengkap `freq="MS"` sebelum seluruh operasi `.rolling()` dan `.shift()` (dengan penyelarasan presisi `float32` lintas skrip agar tidak terjadi drift numerik):
- **Target (`NASA/SMAP/SPL4SMGP/008`, Reichle et al., 2019):** Agregasi bulanan 3-hourly `sm_rootzone` dan `sm_surface` (98.560 baris mentah, `2015-04` s/d `2026-11`, 0,000% missing).
- **Pasokan Air (`UCSB-CHG/CHIRPS/DAILY`, Funk et al., 2015):** Total hujan bulanan (`rain_30d`), akumulasi kausal 60 dan 90 hari (`rain_60d`, `rain_90d`), serta jumlah hari kering `< 1 mm/hari` (`dry_days_30d`), diekstrak mulai `2015-01` agar riwayat 90 hari sudah lengkap sejak `2015-04` (0,000% missing).
- **Permintaan Penguapan (`ECMWF/ERA5_LAND/MONTHLY_AGGR`, Muñoz-Sabater et al., 2021):** Suhu udara 2m (`t2m_c`) dan suhu titik embun (`d2m_c`) dikonversi ke °C (0,000% missing), lalu dihitung *Vapor Pressure Deficit* (`vpd_kpa`) dengan rumus Tetens:
  $$e_s(T) = 0{,}6108 \exp\!\left(\frac{17{,}27\,T}{T + 237{,}3}\right), \quad e_a(T_d) = 0{,}6108 \exp\!\left(\frac{17{,}27\,T_d}{T_d + 237{,}3}\right), \quad \text{VPD} = \max(0,\, e_s - e_a)$$
- **Indeks Iklim Makro (NOAA CPC ONI & NOAA PSL DMI):** Untuk mencegah kebocoran kalender dari jendela 3-bulan berjalan ONI, setiap indeks musim 3-bulan dipetakan ketat ke **bulan penutup jendelanya** (misal `OND 2025 -> 2025-12-01` dan `NDJ 2025 -> 2026-01-01`), diverifikasi otomatis di `tests/test_no_leakage.py`. **Catatan *Operational Publication Lag*:** Pemetaan akhir jendela menjamin *zero calendar-window leakage*, tetapi secara operasional agregat penuh bulan $t$ baru selesai pada akhir bulan $t$ dan dirilis NASA/NOAA/ECMWF sekitar tanggal 5–14 bulan $t+1$. Oleh karena itu, horizon `h = 1` didefinisikan secara presisi sebagai *next-calendar-month forecast* dari origin akhir bulan $t$, dengan *effective operational lead time* ~2–3 minggu menuju akhir bulan target $t+1$ (atau ~1,5 bulan penuh untuk `h = 2`).
- **Validator Eksternal Terpisah (NASA FIRMS VIIRS S-NPP 375m, Schroeder et al., 2014):** 598.669 deteksi dalam bbox Kalteng (2015–2025), disaring ke kepercayaan nominal (`n`) dan tinggi (`h`) menjadi 574.476 deteksi, lalu dilakukan *spatial join* pada `EPSG:6933` ke 704 grid gambut menghasilkan **291.881 deteksi** pada 8.630 grid-bulan. Kolom VIIRS diblokir keras dari matriks fitur `X` dan label `y`.

Rentang tumpang tindih penuh keenam sumber data membentuk panel bersih seimbang **`2015-04-01` s/d `2025-12-01` (129 bulan × 704 grid = 90.816 baris, 0 grid dibuang, 0 nilai mustahil secara fisik, 0% missing pada variabel inti)**. Sesuai aturan domain, penghapusan outlier statistik (IQR / z-score) tidak dilakukan agar kejadian ekstrem El Niño 2015, 2019, dan 2023 tetap utuh.

### 3.3 Temuan Metodologis: Pencegahan *Wet-Season Variance Collapse* pada Anomali Gambut
Audit *Systematic Debugging* pada tahap pelatihan awal menemukan fenomena fisika penting pada tanah gambut tropis: pada bulan puncak musim hujan (Desember–Maret), kelembapan gambut mencapai batas jenuh porositas (`sm_rootzone ~ 0,92 m³/m³`), sehingga simpangan baku per bulan kalender pada rentang latih pendek (3–4 tahun di Fold 2019) kolaps hingga `0,00035 m³/m³`. Pembagian naif terhadap simpangan baku per bulan tersebut memicu z-score artefak hingga `-122,3` pada bulan Desember basah (`sm_rootzone = 0,82`, hujan 60 hari 418 mm) dan mendistorsi gradien MSE. Untuk mengatasinya secara jujur tanpa kebocoran data, penelitian ini menerapkan standar anomali musiman berskala variabilitas tahunan per grid (*Deseasonalized Grid-Std Anomaly*, Hao & AghaKouchak, 2013):
$$\text{SM\_anom}_{g, t} = \frac{\text{SM}_{g, t} - \mu^{\text{train}}_{g, m(t)}}{\max(\sigma^{\text{train}}_{g},\; 0{,}02)}$$
di mana $\mu^{\text{train}}_{g, m(t)}$ adalah rata-rata bulan kalender $m$ pada grid $g$ (menghilangkan siklus musim secara penuh) dan $\sigma^{\text{train}}_{g}$ adalah simpangan baku temporal seluruh bulan pada grid $g$, keduanya di-fit **eksklusif pada data pelatihan tiap fold (`<= origin_cutoff`)**. Transformasi ini menurunkan jumlah outlier ekstrem `|z| > 5` dari `866` baris di Fold 2019 menjadi tepat **`0` baris** di seluruh empat fold. **Catatan asumsi statistik:** Pembagian oleh $\sigma^{\text{train}}_{g}$ lintas seluruh bulan menghasilkan heteroskedastisitas musiman terbalik (variansi bulan hujan jenuh lebih sempit daripada puncak kemarau) dan membuat prevalensi ambang gabungan `target_sm_anom <= anom_p15` bervariasi tajam antar rezim iklim (`0,67%` di Fold 2025 normal vs `59,58%` di Fold 2019 ekstrem dan `55,10%` di Blind 2026); implikasinya terhadap kalibrasi CQR musiman dibahas di Bagian 4.3 dan 5.2.

### 3.4 Fitur Prediktor (27 Fitur, 7 Kelompok) & Protokol Validasi Anti-Leakage Ketat
Matriks fitur `X(t)` (ketat pada waktu `<= t`, bebas koordinat mentah dan bebas VIIRS) terdiri atas **27 prediktor dalam 7 kelompok** (konsisten penuh antara metodologi, TreeSHAP Tabel 4.6, dan `fig5`):
1. **Local Hydrological Memory (5):** `sm_lag0`, `sm_lag1`, `sm_lag2`, `sm_anom_lag0`, `sm_delta_1m`.
2. **Spatial Neighbor Context (2):** `nb_sm_anom_lag0`, `nb_rain_30d` — **keduanya dihitung di dalam `FoldSafeClimatology.transform_panel()`** menggunakan graf tetangga yang sudah dipotong ketat per blok/fold (nol kebocoran lintas batas blok).
3. **Water Supply CHIRPS (5):** `rain_30d`, `rain_60d`, `rain_90d`, `dry_days_30d`, `rain_anom_60d`.
4. **Atmospheric Demand ERA5-Land (3):** `t2m_c`, `vpd_kpa`, `vpd_60d`.
5. **Peatland Physical Properties (2):** `peat_fraction`, `peat_thickness_cm`.
6. **Macro-Climate & Seasonality (8):** `oni`, `oni_lag1`, `oni_lag2`, `dmi`, `dmi_lag1`, `dmi_lag2`, `month_sin`, `month_cos`.
7. **Physical Interactions (2):** `inter_rain_anom_peat`, `inter_vpd_rain_ratio`.

Validasi mengikuti protokol ganda tanpa random split (Roberts et al., 2017) yang seluruhnya diverifikasi melalui *mutation-based anti-leakage tests* di `tests/test_no_leakage.py`:
1. **Expanding Window Temporal CV (Cutoff Kausal `<= test_start - h`):** Fold 1 (uji `2019`), Fold 2 (uji `2021`), Fold 3 (uji `2023`), dan Fold 4 (uji `2025`). Untuk mencegah kebocoran klimatologi 1–3 bulan pasca-origin pada horizon `h >= 2`, batas **`origin_cutoff = test_start - h bulan`** diterapkan serentak pada `FoldSafeClimatology.fit()` MAUPUN data latih (`target_year_month <= origin_cutoff`), sehingga tidak satu byte pun observasi pasca-origin menyentuh statistik klimatologi maupun bobot model.
2. **Spatio-Temporal Block CV (20 Fold: 5 Blok Geografis × 4 Tahun Uji Masa Depan):** Menggantikan *Spatial Block CV* murni yang tumpang tindih waktu (rawan kebocoran sinkronisasi temporal ONI/DMI). Pada setiap pasangan `(blok uji b, tahun uji y)`, seluruh baris blok `b` dan seluruh observasi masa depan `> origin_cutoff` dikeluarkan dari pelatihan; graf tetangga dipotong ketat sehingga nol tepi melintasi batas blok `b` (termasuk `nb_rain_30d`); dan klimatologi lokal blok `b` di-fit **eksklusif dari riwayat historis blok `b` hingga `<= origin_cutoff`**.
3. **Kalibrasi Probabilitas Setara & Moving-Block Bootstrap 95% CI:** Untuk menjamin perbandingan `PR-AUC` dan `Brier Score` yang 100% adil antar model, setiap model regresi titik (`Persistence`, `Climatology`, `Simple_OLS`, `Multiple_OLS`, `Ridge`, `XGBoost_MSE`) mengestimasi simpangan baku residual terkalibrasi $\hat{\sigma}_{\text{cal}}$ miliknya sendiri pada pemisahan kronologis internal 80/20 **ketat di dalam data latih tiap fold**, lalu menghitung $P(\text{kering ekstrem}) = \Phi((\text{anom\_p15} - \hat{y}) / \hat{\sigma}_{\text{cal}})$; sementara `XGBoost_Q50` menggunakan distribusi kuantil `[Q10, Q50, Q90]` miliknya sendiri (bukan dipinjamkan ke `XGBoost_MSE`). Selang kepercayaan 95% untuk MAE dihitung via *Moving-Block Bootstrap* (`block_len = 3` bulan, `B = 1.000`) pada deret rata-rata MAE bulanan tingkat provinsi agar mencerminkan variabilitas antar-tahun dan autokorelasi temporal secara sah.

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

![Dinamika Hidro-Klimatologi dan Siklus Kerentanan Gambut 2015–2025](figures/fig0_eda_seasonal_distributions.png)

![Seleksi Teritorial Lahan Gambut 14 Kabupaten dan Pembagian 5 Blok Spatio-Temporal CV](figures/fig1_master_grid_peat.png)

![Kalender Kerentanan Gambut 12 Tahun dan Profil Risiko Bulanan per Kabupaten](figures/fig7_monthly_district_vulnerability.png)

**Transparansi Penguncian Target (`sm_rootzone` vs `sm_surface`) Tanpa *Test-Set Peeking*:**
Untuk menghilangkan kebocoran seleksi target pada fold uji 2019/2023, `sm_rootzone` (0–100 cm) dikunci **secara a priori berdasarkan fisika kebakaran membara (*smoldering*) gambut bawah permukaan** (Taufik et al., 2019; 2022) dan diaudit secara ketat pada periode pra-uji `2015–2018` (mencakup El Niño ekstrem 2015 dengan `172.091` hotspot) serta dibandingkan dengan diagnostik *post-hoc* `2019 & 2023` (`outputs/metrics/target_selection_audit.json`):
- **Audit Pra-Uji Ketat (`2015–2018`, tanpa menyentuh fold uji 2019–2025):** Kedua lapisan bersaing sangat rapat. `sm_rootzone` sedikit lebih kuat pada korelasi Pearson terhadap `log1p(viirs)` (`anom`: **`-0,3238`** vs `-0,3215`; kemarau: `-0,4845` vs `-0,4828`; `zgrid`: `-0,5904` vs `-0,5844`) serta *within-month zgrid* (`17,0%` / `0,85x` vs `12,1%` / `0,61x`), sedangkan `sm_surface` sedikit unggul tipis pada *within-month anom* (`21,3%` / `1,06x` vs **`20,4%` / `1,02x`**) dan *pooled zgrid* (`98,2%` / `4,91x` vs `97,8%` / `4,89x`). Meski selisih mekanis pada satu metrik pra-uji (`+0,4` hingga `+0,9` pp) secara otomatis menandai `sm_surface`, perbedaan tersebut marjinal sehingga dasar fisika *smoldering* zona akar 0–100 cm tetap dipertahankan sebagai penguncian a priori.
- **Diagnostik *Post-Hoc* pada Fold Ekstrem `2019 & 2023` (bukan kriteria seleksi):** `sm_rootzone` unggul konsisten di kedua definisi: pada anomali kalender (`anom`), Pearson `log1p(viirs)` sebesar **`-0,1062`** vs `-0,0974` dan *within-month Capture@20%* sebesar **`19,4%` (`Lift 0,97x`)** vs `15,8%` (`0,79x`) [kemarau `20,3%` / `1,02x` vs `16,4%` / `0,82x`]; sedangkan pada indeks fisik `zgrid`, *pooled Capture@20%* mencapai **`84,4%` (`Lift 4,22x`)** vs `80,9%` (`4,05x`) [kemarau `66,5%` / `3,32x` vs `62,6%` / `3,13x`]. Perlu dicatat secara jujur bahwa bahkan data observasi SMAP L4 aktual sendiri hanya memiliki *within-month Lift* berkisar `0,97x–1,06x` (setara tebakan acak dalam membedakan grid 9 km pada bulan yang sama); implikasi fisiknya dibahas khusus di Bagian 4.5.

### 4.2 Performa Multi-Horizon Lengkap, Persamaan OLS `h = 1`, dan *Forecast Skill Decay* (RQ1)
Tabel 4.2 berikut melaporkan **seluruh 8 model pada seluruh 4 horizon (`h = 1..4`)** secara utuh tanpa penghilangan baris pada *Expanding Window Temporal CV* agregat (`n = 33.792` grid-bulan uji per horizon; prevalensi kering ekstrem `<= P15`: `0,2404`, `0,2374`, `0,2392`, `0,2431`; 95% CI MAE via *Moving-Block Bootstrap* 3-bulan; probabilitas residual-terkalibrasi setara) langsung dari `outputs/metrics/summary_metrics.csv`:

| Horizon | Model | RMSE (Anom) | MAE (Anom) [95% MBB CI] | $R^2$ (Anom) | RMSE Raw (m³/m³) | $SS_{\text{pers}}$ | $SS_{\text{clim}}$ | PR-AUC | Recall | F2 | Brier | Cov80% | Width |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **h = 1** | Persistence | 0,4806 | 0,3638 [0,294–0,439] | 0,6661 | 0,0361 | 0,0000 | +0,6716 | 0,8353 | 0,7090 | 0,7227 | 0,0831 | — | — |
| **h = 1** | Climatology | 0,8385 | 0,6235 [0,447–0,835] | -0,0167 | 0,0649 | -2,0447 | 0,0000 | 0,2433 | 0,0000 | 0,0000 | 0,1975 | — | — |
| **h = 1** | Simple OLS | 0,4698 | 0,3564 [0,295–0,432] | 0,6809 | 0,0357 | +0,0444 | +0,6862 | 0,8307 | 0,6428 | 0,6705 | 0,0853 | — | — |
| **h = 1** | **Multiple OLS** | **0,4588** | **0,3464** [0,296–0,415] | **0,6957** | **0,0350** | **+0,0886** | **+0,7007** | 0,8206 | 0,6523 | 0,6769 | 0,0892 | — | — |
| **h = 1** | Ridge | 0,4588 | 0,3465 [0,297–0,415] | 0,6956 | 0,0350 | +0,0885 | +0,7006 | 0,8207 | 0,6521 | 0,6767 | 0,0892 | — | — |
| **h = 1** | **XGBoost MSE** | 0,4708 | 0,3525 [0,289–0,438] | 0,6795 | 0,0353 | +0,0401 | +0,6847 | **0,8614** | **0,7486** | **0,7572** | **0,0774** | — | — |
| **h = 1** | XGBoost Q50/Q | 0,4932 | 0,3595 [0,291–0,450] | 0,6483 | 0,0371 | -0,0533 | +0,6541 | 0,8344 | 0,6254 | 0,6494 | 0,0944 | 60,4% | 0,707 |
| **h = 1** | Surrogate DT | — | — | — | — | — | — | 0,6658 | 0,7322 | 0,7118 | 0,1259 | — | — |
| **h = 2** | Persistence | 0,7099 | 0,5504 [0,439–0,678] | 0,2699 | 0,0531 | 0,0000 | +0,2811 | 0,7106 | 0,5507 | 0,5767 | **0,1170** | — | — |
| **h = 2** | Climatology | 0,8372 | 0,6225 [0,445–0,833] | -0,0156 | 0,0650 | -0,3910 | 0,0000 | 0,2380 | 0,0000 | 0,0000 | 0,1954 | — | — |
| **h = 2** | Simple OLS | 0,6766 | 0,5191 [0,414–0,649] | 0,3368 | 0,0523 | +0,0916 | +0,3470 | 0,6726 | 0,3121 | 0,3558 | 0,1273 | — | — |
| **h = 2** | Multiple OLS | 0,7185 | 0,5433 [0,444–0,678] | 0,2519 | 0,0557 | -0,0246 | +0,2634 | 0,5600 | 0,2593 | 0,2974 | 0,1481 | — | — |
| **h = 2** | Ridge | 0,7184 | 0,5433 [0,445–0,678] | 0,2522 | 0,0557 | -0,0242 | +0,2637 | 0,5601 | 0,2593 | 0,2974 | 0,1481 | — | — |
| **h = 2** | **XGBoost MSE** | **0,6633** | **0,4910** [0,391–0,632] | **0,3626** | **0,0503** | **+0,1270** | **+0,3724** | 0,6978 | 0,4625 | 0,5020 | 0,1199 | — | — |
| **h = 2** | XGBoost Q50/Q | 0,6756 | 0,4950 [0,392–0,647] | 0,3386 | 0,0516 | +0,0941 | +0,3487 | **0,7123** | 0,4250 | 0,4692 | 0,1333 | 57,3% | 0,813 |
| **h = 2** | Surrogate DT | — | — | — | — | — | — | 0,5954 | **0,6937** | **0,6776** | 0,1317 | — | — |
| **h = 3** | Persistence | 0,8854 | 0,6894 [0,539–0,871] | -0,1084 | 0,0644 | 0,0000 | -0,0933 | 0,6042 | 0,4422 | 0,4703 | **0,1426** | — | — |
| **h = 3** | Climatology | 0,8468 | 0,6271 [0,448–0,845] | -0,0139 | 0,0659 | +0,0853 | 0,0000 | 0,2379 | 0,0000 | 0,0000 | 0,1981 | — | — |
| **h = 3** | Simple OLS | 0,8024 | 0,6206 [0,479–0,794] | 0,0895 | 0,0625 | +0,1786 | +0,1020 | 0,5264 | 0,0450 | 0,0555 | 0,1604 | — | — |
| **h = 3** | Multiple OLS | 0,8667 | 0,6778 [0,539–0,869] | -0,0622 | 0,0669 | +0,0417 | -0,0477 | 0,3755 | 0,0892 | 0,1056 | 0,1686 | — | — |
| **h = 3** | Ridge | 0,8665 | 0,6776 [0,539–0,869] | -0,0617 | 0,0669 | +0,0422 | -0,0471 | 0,3758 | 0,0898 | 0,1063 | 0,1686 | — | — |
| **h = 3** | XGBoost MSE | 0,8011 | 0,5756 [0,412–0,802] | 0,0925 | 0,0618 | +0,1813 | +0,1049 | 0,4857 | 0,2244 | 0,2592 | 0,1616 | — | — |
| **h = 3** | **XGBoost Q50/Q** | **0,7527** | **0,5358** [0,385–0,758] | **0,1988** | **0,0580** | **+0,2772** | **+0,2098** | 0,5762 | 0,3242 | 0,3643 | 0,1547 | 52,9% | 0,795 |
| **h = 3** | Surrogate DT | — | — | — | — | — | — | **0,6689** | **0,6420** | **0,6440** | 0,1465 | — | — |
| **h = 4** | Persistence | 0,9984 | 0,7815 [0,620–1,006] | -0,3572 | 0,0718 | 0,0000 | -0,3394 | **0,5464** | **0,3659** | **0,3954** | **0,1523** | — | — |
| **h = 4** | Climatology | 0,8627 | 0,6354 [0,448–0,864] | -0,0133 | 0,0669 | +0,2534 | 0,0000 | 0,2328 | 0,0000 | 0,0000 | 0,2034 | — | — |
| **h = 4** | Simple OLS | 0,8741 | 0,6670 [0,505–0,883] | -0,0404 | 0,0678 | +0,2334 | -0,0268 | 0,3919 | 0,0000 | 0,0000 | 0,1830 | — | — |
| **h = 4** | Multiple OLS | 0,9128 | 0,7045 [0,529–0,938] | -0,1344 | 0,0707 | +0,1642 | -0,1195 | 0,3391 | 0,0152 | 0,0185 | 0,1721 | — | — |
| **h = 4** | Ridge | 0,9128 | 0,7046 [0,529–0,938] | -0,1345 | 0,0707 | +0,1641 | -0,1197 | 0,3390 | 0,0151 | 0,0184 | 0,1721 | — | — |
| **h = 4** | **XGBoost MSE** | **0,8374** | **0,5916** [0,420–0,832] | **0,0452** | **0,0650** | **+0,2965** | **+0,0577** | 0,5040 | 0,1978 | 0,2348 | 0,1580 | — | — |
| **h = 4** | XGBoost Q50/Q | 0,8481 | 0,6026 [0,420–0,850] | 0,0206 | 0,0658 | +0,2784 | +0,0334 | 0,4663 | 0,1003 | 0,1204 | 0,1924 | 51,2% | 0,817 |
| **h = 4** | Surrogate DT | — | — | — | — | — | — | 0,4654 | 0,2477 | 0,2798 | 0,1946 | — | — |

**Persamaan Eksplisit *Multiple Linear Regression* (`h = 1`, Fold 4 2015–2024, `outputs/metrics/ols_equation_h1.json`):**
$$\widehat{\text{SM\_anom}}(t+1) = -0{,}2430 + 0{,}6117\,\text{sm\_anom\_lag0} + 0{,}3109\,\text{rain\_anom\_60d} - 1{,}2080\,\text{vpd\_kpa} - 8{,}3965\,\text{inter\_vpd\_rain\_ratio} - 0{,}6385\,\text{oni} - 0{,}1644\,\text{dmi} - 0{,}0134\,\text{dry\_days\_30d} + \dots$$
*(Seluruh 27 koefisien lengkap tercatat di `outputs/metrics/ols_equation_h1.json`; tanda berlawanan pada pasangan lag `sm_lag0`/`sm_lag1` (`+2,24`/`-2,17`) dan `oni`/`oni_lag1`/`oni_lag2` (`-0,64`/`+1,23`/`-0,61`) menunjukkan multikolinearitas lag yang memicu instabilitas ekstrapolasi linear pada `h >= 2`.)*

**Jawaban RQ1 (Dinamika Fisik Linear vs Non-Linear & Batas Horizon Peringatan Dini):**
- **Pada `h = 1`:** Neraca air zona akar 1 bulan sangat dekat dengan proses penyimpanan linear orde-1 (`AR(1)` + hujan - VPD), sehingga `Multiple OLS` / `Ridge` sedikit unggul pada RMSE (`0,4588` vs `0,4708` `XGBoost_MSE`; selang 95% MBB CI MAE saling tumpang tindih `[0,296–0,415]` vs `[0,289–0,438]` karena variansi antar-tahun dominan). Namun dengan kalibrasi probabilitas residual yang kini 100% setara, **`XGBoost_MSE` tetap unggul tertinggi pada deteksi kekeringan ekstrem** (`PR-AUC = 0,8614`, `Recall = 0,7486`, `F2 = 0,7572`, `Brier = 0,0774` vs `Ridge` `0,8207` / `0,0892`). Temuan ini menyarankan arsitektur hibrida (`Ridge + XGBoost`) untuk prediksi `h = 1` operasional.
- **Pada `h = 2`:** Interaksi ambang non-linear antara curah hujan, VPD, dan telekoneksi membuat **`XGBoost_MSE` memimpin penuh metrik regresi** (`R² = 0,3626`, `SS_clim = +0,3724`, mengungguli `Simple_OLS` `0,3368`, `Persistence` `0,2699`, dan `Ridge` `0,2522`), sementara `XGBoost_Q50` mencapai `PR-AUC` tertinggi (`0,7123`) dan `Surrogate_Entropy_DT` memberi sensitivitas tertinggi (`Recall = 0,6937`, `F2 = 0,6776`).
- **Pada `h = 3` dan `h = 4`:** `Persistence`, `Multiple_OLS`, dan `Ridge` seluruhnya gagal melampaui klimatologi (`SS_clim < 0`), sedangkan **`Simple_OLS` masih bertahan positif tipis pada `h = 3` (`SS_clim = +0,1020`, `PR-AUC = 0,5264`)** sebelum gagal di `h = 4` (`-0,0268`). Temuan penting pasca-audit pada `h = 3` adalah keunggulan **`XGBoost_Q50` (loss median/L1 yang tahan terhadap outlier ekstrem)** atas `XGBoost_MSE` (`RMSE = 0,7527` vs `0,8011`, `R² = 0,1988` vs `0,0925`, `SS_clim = +0,2098` vs `+0,1049`, `PR-AUC = 0,5762` vs `0,4857`, `Brier = 0,1547` vs `0,1616` — kini seluruh model XGBoost mengalahkan `Brier Climatology = 0,1981`). Pada `h = 4`, hanya `XGBoost_MSE` (`SS_clim = +0,0577`) dan `XGBoost_Q50` (`+0,0334`) yang tetap di atas klimatologi, meski `Persistence` dan `Surrogate DT` mempertahankan ranking biner moderat (`PR-AUC = 0,5464` dan `0,4654`) karena inersia kekeringan multi-bulan pada 2019/2023. Dengan demikian, batas efektif peringatan dini anomali kuantitatif adalah **1–2 bulan (skill tinggi)** hingga **3 bulan (skill moderat, optimal dengan loss L1/`Q50`)**, dan melemah mendekati batas klimatologi pada bulan ke-4.

*(Catatan Kritis Class Imbalance: Pada Fold 2025 dengan prevalensi kering ekstrem hanya `0,67%`, model `Climatology` yang selalu menebak 0 tetap memperoleh Raw Accuracy `99,33%` dengan `Recall = 0,0000`, mengonfirmasi keharusan PR-AUC, Recall, F2, dan Brier Score.)*

![Kurva Forecast Skill Decay dan PR-AUC Multi-Horizon](figures/fig2_skill_decay_horizons.png)

### 4.3 Generalisasi Ekstrem Iklim, Kalibrasi Ketidakpastian, & *Spatio-Temporal Block CV* (RQ2)
Audit terpilah per tahun, musim, dan blok ruang-waktu (`outputs/metrics/segmented_errors.csv`, `fold_metrics.csv`, `spatial_block_metrics.csv`) memperlihatkan gambaran generalisasi yang jujur:
- **Status Kalibrasi Ketidakpastian (`Q10–Q90`) — Under-Coverage Agregat pada Rezim Ekstrem:** Secara agregat lintas seluruh 4 fold *Expanding Window OOF*, cakupan empiris interval kuantil mentah 80% masih berada di bawah target nominal 80%, yakni **`60,4%` (`h = 1`)**, **`57,3%` (`h = 2`)**, **`52,9%` (`h = 3`)**, dan **`51,2%` (`h = 4`)**. Rincian per fold menjelaskan pemicunya: pada tahun ekstrem dengan arsip latih pendek terjadi *under-coverage* tajam (`47,9%` di Fold 2019 dan `61,7%` di Fold 2023 pada `h = 1`; turun hingga `31,1%` di Fold 2019 `h = 3`), sedangkan pada Fold 2025 (arsip latih 10 tahun dan rezim curah hujan normal) cakupan membaik ke `76,9%` (`h = 1`), `81,5%` (`h = 2`), `82,9%` (`h = 3`), dan `77,8%` (`h = 4`). Pada Fold 2025 pula, `XGBoost_MSE` mencatat `RMSE = 0,352` (`R² = 0,527`, `SS_clim = +0,706`) pada `h = 1` dan `RMSE = 0,373` (`R² = 0,476`, `SS_clim = +0,676`) pada `h = 3`.
- **Error Musiman (`h = 1`):** Galat pada Musim Kemarau (`RMSE = 0,523`, `MAE = 0,409`, `Cov80 = 53,2%`) lebih tinggi daripada Musim Hujan (`RMSE = 0,429`, `MAE = 0,312`, `Cov80 = 65,6%`), mencerminkan heteroskedastisitas pengeringan gambut yang lebih dinamis selama Juni–Oktober.
- **Spatio-Temporal Block CV (`20` fold: `5` blok geografis × `4` tahun uji masa depan, `n = 33.792`/horizon, nol koordinat mentah & nol lintas batas `nb_rain_30d`):** Begitu blok ruang dan tahun uji masa depan dipisahkan serentak (menghapus kebocoran sinkronisasi temporal ONI/DMI pada *Spatial Block CV* konvensional), performa `XGBoost_MSE` hampir identik dengan *Expanding Window Temporal CV*:
  - `h = 1`: `R² = 0,6773`, `SS_clim = +0,6826`, `RMSE = 0,4724`, `PR-AUC = 0,8536` (`XGBoost_Q50` `Cov80 = 59,6%`).
  - `h = 2`: `R² = 0,3559`, `SS_clim = +0,3658`, `RMSE = 0,6667`, `PR-AUC = 0,6862` (`Cov80 = 56,9%`).
  - `h = 3`: `R² = 0,1255`, `SS_clim = +0,1375`, `RMSE = 0,7864`, `PR-AUC = 0,5175` (`XGBoost_Q50` `R² = 0,2069`, `Cov80 = 52,3%`).
  - `h = 4`: `R² = 0,0654`, `SS_clim = +0,0776`, `RMSE = 0,8285`, `PR-AUC = 0,5542` (`Cov80 = 51,5%`).
  Keselarasan sangat erat ini (`0,6773` vs `0,6795` di `h = 1`, `0,3559` vs `0,3626` di `h = 2`) membuktikan bahwa model benar-benar mengekstrak hubungan hidro-klimatologi yang dapat ditransfer ke kubah gambut yang belum pernah terlihat, tanpa mengandalkan hafalan lokasi maupun sinkronisasi temporal.

### 4.4 Aturan Keputusan Berbasis *Entropy & Information Gain*
*Surrogate Decision Tree* (`criterion="entropy"`, `max_depth=3`, `class_weight="balanced"`) pada `h = 1` menghasilkan `Recall = 0,7322` (mendekati `XGBoost_MSE` `0,7486`) dan `F2 = 0,7118` dengan aturan operasional transparan bagi Masyarakat Peduli Api (MPA) dan pemerintah daerah (`outputs/metrics/decision_rules_entropy.txt`):
- **Split Akar (`h = 1`, `n = 80.256`):** `sm_anom_lag0 <= -0,360` (*Entropy* = `1,0000`, *Weighted Information Gain* = **`0,4581`**), diikuti `rain_anom_60d <= -0,393` (`Gain = 0,1627`) dan `vpd_kpa <= 0,644 kPa` (`Gain = 0,1514`).
- **Empat Aturan Kering Ekstrem Utama (`h = 1`, `P >= 0,80`):**
  1. `JIKA sm_anom_lag0 <= -0,855 AND vpd_kpa > 0,644 kPa MAKA Kering Ekstrem (<= P15)` (`P = 0,994`, `n = 6.832`).
  2. `JIKA -0,855 < sm_anom_lag0 <= -0,360 AND vpd_kpa > 0,644 kPa MAKA Kering Ekstrem (<= P15)` (`P = 0,939`, `n = 2.365`).
  3. `JIKA sm_anom_lag0 <= -0,360 AND vpd_kpa <= 0,644 kPa AND nb_rain_30d <= 232,3 mm MAKA Kering Ekstrem (<= P15)` (`P = 0,812`, `n = 4.137`).
  4. `JIKA sm_anom_lag0 > -0,360 AND rain_anom_60d <= -0,393 AND dry_days_30d > 16,8 hari MAKA Kering Ekstrem (<= P15)` (`P = 0,805`, `n = 2.273`).
- **Pergeseran Akar Pohon Lintas Horizon (100% Sinkron `decision_rules_entropy.txt`):** Akar pemisah utama bergeser searah fisika atmosfer: `sm_anom_lag0 <= -0,360` (`h = 1`, `Gain = 0,4581`) → `rain_30d <= 189,7 mm` & `oni > 0,195` (`h = 2`, `Gain = 0,2963` & `0,1841`) → `dry_days_30d > 16,9 hari` & `dmi > 0,044` (`h = 3`, `Gain = 0,2193` & `0,2457`) → **`dmi > 0,122`** & **`month_cos <= -0,250`** pada depth 0–1 (`h = 4`, `Gain = 0,1770` & `0,1579`, diikuti `dmi <= 0,234` pada depth 2 `Gain = 0,1940`).

### 4.5 Validasi Eksternal Independen: *VIIRS Hotspot Lift* (Within-Month vs Pooled vs Baseline Musiman) & Sensitivitas Ambang (RQ3)
Tanpa pernah menggunakan satu pun data kebakaran selama pelatihan, evaluasi silang terhadap **103.706 hotspot VIIRS 375m** pada 4 tahun uji OOF (2019, 2021, 2023, 2025; `95.449` di antaranya pada musim kemarau Jun–Okt) disajikan secara sejajar dengan menyertakan **baseline kalender musiman saja (`month_only_seasonality_baseline`)** untuk memisahkan secara objektif kontribusi siklus musim dari kecerdasan model (`outputs/metrics/viirs_lift_metrics.csv` & `viirs_class_distribution.csv`):

| Horizon | Within-Month Spatial (`sm_anom`) | Within-Month Dry (`sm_anom`) | Within-Month (`zgrid`) | Pooled All OOF (`zgrid`) | Pooled Dry Jun–Okt (`zgrid`) | Baseline Musiman Saja All OOF | Baseline Musiman Saja Dry |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **h = 1** | **28,1% (1,40x)** | 26,2% (1,31x) | 21,8% (1,09x) | **95,8% (4,79x)** | **85,0% (4,25x)** | 79,8% (3,99x) | 53,6% (2,68x) |
| **h = 2** | **27,2% (1,36x)** | 27,1% (1,35x) | 22,9% (1,15x) | **91,1% (4,56x)** | **81,1% (4,06x)** | 79,8% (3,99x) | 53,6% (2,68x) |
| **h = 3** | **33,7% (1,68x)** | 34,3% (1,71x) | 28,4% (1,42x) | **80,3% (4,01x)** | **59,9% (3,00x)** | 78,1% (3,91x) | 53,6% (2,68x) |
| **h = 4** | **21,5% (1,07x)** | 21,6% (1,08x) | 17,2% (0,86x) | **82,3% (4,11x)** | **59,0% (2,95x)** | 80,0% (4,00x) | 54,1% (2,71x) |

**Interpretasi Jujur Tiga Lapis Evaluasi VIIRS & Paradoks Observasi SMAP L4:**
- **Spasial Murni *Within-Month* (`28,1% / 1,40x` di `h = 1` hingga `33,7% / 1,68x` di `h = 3` memakai `pred_sm_anom_calendar`):** Ketika bulan dikunci penuh (membandingkan 704 grid dalam bulan yang sama), prediksi model konsisten melampaui tebakan acak 20% dan jauh mengalahkan baseline musiman (`11,8%–13,0%`), meskipun tetap moderat dibandingkan angka *pooled*. Pada `h = 4`, skor `pred_drought_index_zgrid` bahkan jatuh ke **`17,2%` (`0,86x`, lebih buruk dari acak)** sementara `pred_sm_anom_calendar` menyusut ke `21,5%` (`1,07x`).
- **Paradoks Observasi SMAP L4 Aktual (`0,97x–1,02x`) vs Prediksi Model (`1,36x–1,68x`):** Secara menarik, observasi SMAP L4 `sm_rootzone` aktual sendiri pada 2019 & 2023 hanya mencatat *within-month Lift* `0,97x` (`anom`) hingga `1,02x` (`zgrid`)—nyaris sama dengan acak dalam membedakan grid 9 km yang terbakar di dalam bulan puncak El Niño yang sama. Fakta bahwa prediksi `XGBoost` justru mencapai `1,36x–1,68x` pada `h = 1..3` kemungkinan disebabkan oleh fusi gradien spasial curah hujan CHIRPS (`rain_anom_60d`) dan permintaan evaporatif ERA5-Land (`vpd_kpa`) yang tidak teredam kanopi hutan rawa, sekaligus membuktikan batas informasi spasial sub-grid (drainase kanal mikro & sulutan manusia) di bawah resolusi 9 km.
- **Spasio-Temporal *Pooled* vs Baseline Musiman Saja:** Baseline kalender musiman saja sudah menangkap **`79,8%` (`3,99x`)** hotspot pada seluruh OOF (`53,6%` / `2,68x` khusus kemarau Jun–Okt) karena 92% hotspot terkonsentrasi pada musim kemarau tahun ekstrem. Namun pada **`h = 1` dan `h = 2`**, prediksi `XGBoost` memberi nilai tambah nyata yang besar di atas musim saja: **`+16,0` pp** (`95,8%` vs `79,8%`) dan **`+11,3` pp** (`91,1%` vs `79,8%`) pada seluruh OOF, serta **`+31,4` pp** (`85,0%` vs `53,6%`) dan **`+27,5` pp** (`81,1%` vs `53,6%`) khusus musim kemarau (bahkan pada subset paling ketat `extreme_dry_2019_2023`, `h = 1` masih unggul `63,2%` / `3,16x` vs `54,0%` / `2,70x`). Sebaliknya pada `h = 3..4`, *pooled capture* model (`80,3%–82,3%`) mendekati baseline musiman (`78,1%–80,0%`), selaras dengan peluruhan *Skill Score* di Bagian 4.2.

Distribusi hotspot lintas 4 kelas kerawanan persentil historis per grid (di-fit di train, evaluasi spasio-temporal *pooled*, `viirs_class_distribution.csv`) memperlihatkan konsentrasi risiko ekstrem yang tajam: pada `h = 1`, kelas **Ekstrem (`<= P10`, hanya 12,1% grid-bulan)** menangkap **86,1% (89.289 hotspot, Lift `7,11x`, densitas `21,83` hotspot/grid-bulan)**; gabungan **Ekstrem + Tinggi (`24,9%` grid-bulan)** menangkap **97,5% seluruh hotspot**, sedangkan kelas **Rendah (`50,1%` grid-bulan)** hanya memuat **0,69% hotspot (Lift `0,014x`)**. Pada `h = 3`, gabungan **Ekstrem (`4,6%` area → `33,6%` hotspot, Lift `7,27x`) + Tinggi (`20,7%` area → `55,8%` hotspot, Lift `2,69x`)** mencakup `25,3%` grid-bulan dan menangkap **`89,3%`** seluruh hotspot.

Uji sensitivitas ambang (`outputs/metrics/threshold_sensitivity.csv`, `h = 1` seluruh OOF) memisahkan secara ketat dua definisi persentil tanpa mencampur kolom:
- **Basis fisik per grid (`raw`/`zgrid`):** `P10` (`12,1%` area → `86,1%` capture, Lift `7,11x`, `F2_raw = 0,810`), **`P15` (`17,7%` area → `93,4%` capture, Lift `5,27x`, `F2_raw = 0,781`)**, dan `P20` (`24,9%` area → `97,5%` capture, Lift `3,92x`, `F2_raw = 0,812`).
- **Basis anomali kalender (`anom`):** **`P15` (`22,7%` area → `93,7%` capture, Lift `4,13x`, `F2_anom = 0,757`, `PR-AUC = 0,8614` — 100% sinkron dengan `summary_metrics.csv`)**. Hasil ini membenarkan `P15` sebagai ambang peringatan seimbang dan `P10` sebagai ambang siaga darurat.

![Validasi Eksternal VIIRS Hotspot Lift & Kelas Kerawanan](figures/fig3_viirs_hotspot_lift.png)

### 4.6 Pergeseran TreeSHAP (`h = 1` vs `h = 3`), Peta Ketidakpastian, & Bedah 10 *False Negative* (RQ4)
Analisis TreeSHAP (Lundberg et al., 2020) pada tahun El Niño ekstrem 2023 (`n = 4.000` sampel, `outputs/metrics/shap_group_comparison.json`) mengungkap pergeseran fisik yang tegas lintas 7 kelompok prediktor:

| Kelompok Prediktor (7 Kelompok) | Share |SHAP| `h = 1` | Share |SHAP| `h = 3` | Perubahan (`h3 - h1`) | Prediktor Terkuat |
| :--- | :---: | :---: | :---: | :--- |
| **Local Hydrological Memory** | **39,3%** | **10,9%** | **-28,4 pp** | `sm_anom_lag0` (`31,3% -> 2,3%`), `sm_delta_1m` (`5,3% -> 5,1%`) |
| **Macro-Climate & Seasonality** | **22,5%** | **62,5%** | **+40,1 pp** | `dmi` (`4,4% -> 16,6%`), `month_cos` (`3,0% -> 12,0%`), `oni_lag2` (`3,2% -> 11,5%`) |
| **Water Supply (CHIRPS)** | 22,6% | 17,7% | -4,9 pp | `rain_anom_60d` (`18,2% -> 9,8%`), `dry_days_30d` (`1,7% -> 4,9%`) |
| **Spatial Neighbor Context** | 6,8% | 5,8% | -1,1 pp | `nb_sm_anom_lag0` (`4,5% -> 3,7%`), `nb_rain_30d` (`2,3% -> 2,1%`) |
| **Atmospheric Demand (ERA5-Land)** | 5,8% | 2,1% | -3,7 pp | `vpd_kpa` (`4,5% -> 0,4%`) |
| **Physical Interactions** | 2,8% | 0,8% | -2,0 pp | `inter_vpd_rain_ratio` (`2,5% -> 0,4%`) |
| **Peatland Physical Properties** | 0,1% | 0,2% | +0,1 pp | Kecil karena target sudah dinormalisasi per grid |

![Evolusi Spasial Kekeringan El Nino 2023, Peta Ketidakpastian Berbatas Kabupaten, dan Profil 10 Kabupaten](figures/fig4_vulnerability_uncertainty_map.png)

![Pergeseran Faktor Pengendali TreeSHAP h=1 vs h=3](figures/fig5_shap_comparison_h1_h3.png)

**Evolusi Kemarau & Peta Ketidakpastian Puncak El Niño 2023 (`fig4`):** Evolusi spasial bulanan `h = 1` dari Juli hingga Oktober 2023 memperlihatkan perambatan defisit kelembapan dari kantong gambut pesisir selatan menuju seluruh kubah gambut provinsi (dari `154` hotspot di Juli menjadi `11.413` hotspot di Oktober 2023; `695` dari `704` grid masuk Ekstrem dengan konsentrasi tertinggi pada Kabupaten Pulang Pisau `4.220` hotspot, Seruyan `2.246`, Kotawaringin Timur `1.610`, dan Kapuas `1.124`). Peta lebar ketidakpastian `Q90 - Q10` (`0,60` s/d `0,95` z-score) berbatas 14 kabupaten menampakkan bahwa ketidakpastian tertinggi terkonsentrasi di zona transisi tepi utara kubah gambut Katingan–Palangka Raya–Kapuas–Barito Selatan tempat gradien hujan dan batas tanah mineral paling tajam.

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

Pola ini bermakna operasional: mayoritas *False Negative* terjadi tepat pada **bulan transisi onset kemarau (Mei, Juli, Agustus)** saat curah hujan 60 hari anjlok mendadak atau pada **ekor akhir kemarau ekstrem (November–Desember 2019)** saat gambut dalam (`peat_fraction = 1,00`) pulih lebih lambat karena kanal drainase laten, sementara kasus Rank #5 (Februari 2021, hujan `984,9 mm`) merupakan contoh gamblang **Tipe B** ketika sumber panas muncul pada tanah lembap di luar cakupan model kekeringan fisik.

### 4.7 Uji Buta Ekstrem Terkini: *Blind Hold-Out* 2026 (Imputasi DMI Seragam, Ablasi 3-Arah, & Cakupan CQR)
Sebagai uji ketangguhan prospektif, seluruh 11 bulan data tahun 2026 yang tersedia pada SMAP L4, CHIRPS, ERA5-Land, dan NOAA ONI (`2026-01` s/d `2026-11`, `7.744` grid-bulan; DMI NOAA PSL baru tersedia hingga Mei 2026 sehingga Juni–November 2026 bernilai `NaN`, arsip tahunan VIIRS 2026 belum dirilis NASA) **ditutup 100%** selama pelatihan dan estimasi klimatologi (`<= origin_cutoff = 2026-01 - h`, `src/07_blind_test_2026.py`). Untuk menjamin keadilan sempurna menghadapi `dmi = NaN` selama Juni–November 2026, evaluasi utama menggunakan **imputasi median latih pra-2026 yang seragam untuk seluruh model termasuk XGBoost (`uniform_train_median_dmi`)** sekaligus menghitung cakupan **CQR pra-2026** (dikalibrasi murni pada OOF 2019–2025). Secara observasi nyata, 2026 mengalami **El Niño sangat kuat (`SON 2026 ONI = +2,73`)** yang menjatuhkan anomali `sm_rootzone` Kalimantan Tengah hingga **`-2,399`** pada Oktober 2026 (`704/704` grid masuk kelas Ekstrem):

| Horizon | Model Terbaik (RMSE) | RMSE (Anom) | $R^2$ (Anom) | $SS_{\text{pers}}$ | $SS_{\text{clim}}$ | PR-AUC / Brier | Pembanding (`Ridge` RMSE / $R^2$ / Brier) | Cov80% Mentah | Cov80% CQR Pra-2026 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **h = 1** | **XGBoost MSE** | **0,4977** | **+0,7102** | **+0,4007** | **+0,8611** | 0,9382 / 0,1217 | `0,5081` / `+0,6980` / **`0,1098`** (`PR-AUC 0,9431`) | 63,0% | **81,7%** |
| **h = 2** | **XGBoost MSE** | **0,7408** | **+0,3552** | **+0,4850** | **+0,6909** | **0,8609 / 0,1994** | `0,8277` / `+0,1950` / `0,2175` | 48,4% | **76,7%** |
| **h = 3** | **XGBoost MSE** | **0,8974** | **+0,0383** | **+0,5344** | **+0,5378** | **0,8039 / 0,2530** | `1,2085` / `-0,7441` / `0,3475` | 36,2% | **73,9%** |
| **h = 4** | **XGBoost MSE** | **1,1008** | -0,5051 | **+0,4450** | **+0,2814** | **0,6806 / 0,3124** | `1,3812` / `-1,3694` / `0,4150` | 38,7% | **73,0%** |

**Bukti Kontrol Ablasi DMI 3-Arah (`outputs/metrics/blind_test_2026_dmi_ablation.csv`) & Transparansi Cakupan Kuantil:**
- **Bukan Artefak `NaN` DMI:** Tabel kontrol berikut membuktikan bahwa `XGBoost_MSE` tetap mengungguli `Ridge` secara telak di seluruh `h = 1..4` baik dengan imputasi seragam, `NaN` mentah, maupun saat seluruh fitur DMI (`dmi`, `dmi_lag1`, `dmi_lag2`) **dibuang 100% (`drop_dmi_features`)**:

| Horizon | `uniform_train_median_dmi` (XGB vs Ridge RMSE) | `raw_xgb_nan_dmi` (XGB vs Ridge RMSE) | `drop_dmi_features` (XGB vs Ridge RMSE) |
| :---: | :---: | :---: | :---: |
| **h = 1** | **0,4977** vs 0,5081 | **0,5030** vs 0,5081 | **0,5063** vs 0,5404 |
| **h = 2** | **0,7408** vs 0,8277 | **0,7638** vs 0,8277 | **0,7796** vs 0,8078 |
| **h = 3** | **0,8974** vs 1,2085 | **0,9236** vs 1,2085 | **0,9131** vs 1,1010 |
| **h = 4** | **1,1008** vs 1,3812 | **1,0983** vs 1,3812 | **1,1009** vs 1,2563 |

- **Akurasi Puncak Kemarau & Kejujuran Kegagalan Cakupan Kuantil di Rezim Super El Niño:** Pada `h = 1`, `XGBoost_MSE` menangkap lonjakan ekstrem Agustus–Oktober 2026 secara akurat (`598` vs `608` grid Ekstrem di Agustus, `700` vs `704` di September, dan **`704/704` tepat 100%** di Oktober; catatan `Multiple_OLS`/`Ridge` sedikit unggul pada `PR-AUC 0,9431` dan `Brier 0,1098`). Namun cakupan interval kuantil mentah `Q10–Q90` anjlok drastis pada puncak pergeseran rezim (`63,0%`, `48,4%`, `36,2%`, `38,7%`; bahkan jatuh ke **`4,7%`** pada Agustus 2026 `h = 3`). Kalibrasi **CQR pra-2026** berhasil memulihkan cakupan `h = 1` hingga melampaui nominal 80% (**`81,7%`**), dan mengangkat `h = 2..4` secara signifikan ke `76,7%`, `73,9%`, dan `73,0%` (meski pada Agustus 2026 `h = 3` tetap hanya `30,0%` karena Super El Niño `ONI = +2,73` melampaui asumsi *exchangeability* Conformal Prediction standar).
- **Prakiraan Prospektif Murni dari Origin November 2026 (`outputs/metrics/blind_test_2026_summary.json`, tanpa ground truth observasi):** Dengan imputasi DMI seragam (`uniform_train_median_dmi`) dan bobot pra-2026 murni, model memproyeksikan pemulihan kelembapan bertahap dari Desember 2026 (`-0,311`, `88` grid `<= P15`) menuju normal-basah pada Januari–Maret 2027 (`+0,077`, `+0,188`, `+0,219`; `0` grid `<= P15`).

![Uji Buta Penuh 2026: Evolusi Kerentanan Bulanan, Perambatan Spasial, Gradasi Anomali, dan Peta Galat](figures/fig6_blind_holdout_2026.png)

---

## 5. Kesimpulan, Keterbatasan, dan Rekomendasi

### 5.1 Kesimpulan Utama
1. **Horizon Keterprediksian (RQ1):** Dengan data satelit dan indeks iklim terbuka murni (bebas kebocoran pasca-origin `<= test_start - h` dan penilaian probabilitas residual setara), anomali kelembapan tanah zona akar gambut Kalimantan Tengah dapat diprediksi secara andal pada horizon **1–2 bulan (`XGBoost_MSE` `SS_clim = +0,685` dan `+0,372`, `PR-AUC = 0,861` dan `0,698`; `Multiple_OLS`/`Ridge` `SS_clim = +0,701` di `h = 1`)** serta mempertahankan daya prediksi positif melampaui klimatologi hingga **3 bulan (`XGBoost_Q50` `SS_clim = +0,210`, `R² = 0,199`; `XGBoost_MSE` `SS_clim = +0,105`)** ketika `Persistence` dan `Ridge` gagal, lalu melemah mendekati batas klimatologi pada bulan ke-4 (`SS_clim = +0,058`).
2. **Generalisasi Spasial-Temporal & Ketidakpastian (RQ2):** **Spatio-Temporal Block CV** (memisahkan blok ruang dan tahun uji masa depan tanpa lintas batas `nb_rain_30d`) menghasilkan `R² = 0,677` (`h = 1`), `0,356` (`h = 2`), `0,126` (`h = 3`; `0,207` `Q50`), dan `0,065` (`h = 4`) — sejajar dengan Temporal CV. Interval kuantil mentah masih mengalami *under-coverage* agregat (`60,4%` hingga `51,2%`), namun CQR pra-2026 pada Blind 2026 menaikkan cakupan ke **`81,7%`** (`h = 1`) dan `76,7%–73,0%` (`h = 2..4`), sementara uji ablasi 3-arah DMI memastikan keunggulan `XGBoost_MSE` pada Blind 2026 bukan artefak `NaN`.
3. **Validitas Eksternal VIIRS (RQ3):** Tanpa pernah dilatih memakai data kebakaran, pada **ranking spasial murni *within-month*** skor anomali kalender konsisten positif di atas acak (`28,1% / Lift 1,40x` di `h = 1`, `27,2% / 1,36x` di `h = 2`, `33,7% / 1,68x` di `h = 3`), sedangkan pada evaluasi **spasio-temporal *pooled*** 20% kondisi teratas menangkap **95,8% (`4,79x`)** di `h = 1` dan **91,1% (`4,56x`)** di `h = 2` (melampaui baseline musiman saja `79,8% / 3,99x` seluruh OOF dan `53,6% / 2,68x` kemarau hingga `+31,4` pp; kelas Ekstrem `<= P10` memuat `86,1%` hotspot pada `12,1%` area).
4. **Mekanisme Fisik & Keterbatasan (RQ4):** TreeSHAP dan pohon Entropy mengonfirmasi transisi kendali dari memori hidrologi lokal (`39,3% -> 10,9%`) ke iklim makro DMI/ONI dan musiman (`22,5% -> 62,5%`), sementara bedah 10 *False Negative* menegaskan konsentrasi kegagalan pada transisi cepat onset kemarau, inersia pemulihan gambut terdrainase, dan sulutan manusia pada tanah lembap.

### 5.2 Keterbatasan dan Arah Pengembangan
- **Asimilasi NASA SMAP L4 (CLSM) & Variabel Laten Lapangan:** Karena `sm_rootzone` SMAP L4 sangat dipengaruhi model hidrologi CLSM di bawah kanopi gambut padat (yang tercermin pula dari *within-month Lift* observasi aktual `0,97x–1,02x`), terdapat risiko parsial *model-to-model emulation* dan ketidakhadiran dinamika kanal drainase eks-PLG serta pemicu sulutan manusia. Kalibrasi silang terhadap jaringan sensor TMA insitu (mis. **SIPALAGA BRGM** Kalimantan Tengah) dan integrasi peta kerapatan kanal drainase merupakan syarat utama tahap lanjutan.
- **Jeda Rilis Operasional (*Operational Publication Lag*):** Keterlambatan rilis bulanan NASA/NOAA/ECMWF selama 5–14 hari membuat *effective lead time* `h = 1` menjadi ~2–3 minggu; integrasi data prakiraan musiman dinamis (mis. ECMWF SEAS5 / BMKG) dan uji ablasi jeda rilis `+1` bulan pada ONI/DMI direkomendasikan untuk implementasi operasional penuh.
- **Heteroskedastisitas Musiman & Pergeseran Rezim Ekstrem:** Seri 2015–2025 baru memuat tiga episode kering besar (2015, 2019, 2023), sehingga CQR tunggal tetap mengalami *under-coverage* pada puncak pergeseran rezim Super El Niño 2026 (`h = 2..4`). Penerapan ***Mondrian* / *Group-Conditional CQR*** (kalibrasi terpisah Kemarau vs Hujan) serta ***Adaptive Conformal Inference* (ACI)** untuk deret waktu non-stasioner direkomendasikan agar cakupan empiris 80% terjaga lintas rezim.
- **Skala Spasial 9 km & 4 Grid Terisolasi:** Resolusi 9 km cocok untuk kesiapsiagaan tingkat provinsi/kabupaten dan alokasi awal patroli MPA, bukan penentuan lokasi titik api skala persil lahan.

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
10. Romano, Y., Patterson, E., & Candès, E. (2019). Conformalized Quantile Regression. *Advances in Neural Information Processing Systems (NeurIPS)*, 32, 3543–3553.
11. Schroeder, W., Oliva, P., Giglio, L., & Csiszar, I. (2014). The New VIIRS 375 m active fire detection data product: Algorithm description and initial assessment. *Remote Sensing of Environment*, 143, 85–96. https://doi.org/10.1016/j.rse.2013.12.008
12. Taufik, M., Veldhuizen, A. A., Wösten, J. H. M., & Van Lanen, H. A. J. (2019). Exploration of the importance of physical properties of Indonesian peatlands to assess critical groundwater table depths, associated drought and fire hazard. *Geoderma*, 347, 160–169. https://doi.org/10.1016/j.geoderma.2019.04.001
13. Taufik, M., Widyastuti, M. T., Sulaiman, A., Murdiyarso, D., Santikayasa, I. P., & Minasny, B. (2022). An improved drought-fire assessment for managing fire risks in tropical peatlands. *Agricultural and Forest Meteorology*, 312, 108738. https://doi.org/10.1016/j.agrformet.2021.108738
14. UNEP / Greifswald Mire Centre (2022). *Global Peatlands Assessment – The State of the World's Peatlands: Evidence for action toward the conservation, restoration, and sustainable management of peatlands* (Global Peatland Map 2.0).
15. Widyastuti, M. T., Minasny, B., Padarian, J., Maggi, F., Aitkenhead, M., Beucher, A., Connolly, J., Fiantis, D., Kidd, D., Ma, Y., Macfarlane, F., Robb, C., Rudiyanto, Setiawan, B. I., & Taufik, M. (2025). Digital mapping of peat thickness and carbon stock of global peatlands. *Catena*, 258, 109243. https://doi.org/10.1016/j.catena.2025.109243
16. `peatfr` R Package. Open-source repository for tropical peatland fire risk forecasting. https://github.com/mellygsln/peatfr
