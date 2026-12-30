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

## 3. Daftar Referensi Kunci (Terverifikasi dengan DOI Resmi)

**Referensi Fondasi Data Mining & Machine Learning:**
1. Han, J., Pei, J., & Tong, H. (2022). *Data Mining: Concepts and Techniques* (4th ed.). Morgan Kaufmann, Elsevier. `https://doi.org/10.1016/C2013-0-18660-6`
2. Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD '16)*, 785–794. `https://doi.org/10.1145/2939672.2939785`
3. Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., & Lee, S.-I. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2(1), 56–67. `https://doi.org/10.1038/s42256-019-0138-9`
4. Roberts, D. R., Bahn, V., Ciuti, S., Boyce, M. S., Elith, J., Guillera-Arroita, G., Hauenstein, S., Lahoz-Monfort, J. J., Schröder, B., Thuiller, W., Warton, D. I., Wintle, B. A., Hartig, F., & Dormann, C. F. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40(8), 913–929. `https://doi.org/10.1111/ecog.02881`

**Referensi Domain Gambut Tropis, Indeks Kekeringan, & Dataset Satelit Terbuka:**
5. Page, S. E., Siegert, F., Rieley, J. O., Boehm, H.-D. V., Jaya, A., & Limin, S. (2002). The amount of carbon released from peat and forest fires in Indonesia during 1997. *Nature*, 420(6911), 61–65. `https://doi.org/10.1038/nature01131`
6. Taufik, M., Veldhuizen, A. A., Wösten, J. H. M., & Van Lanen, H. A. J. (2019). Exploration of the importance of physical properties of Indonesian peatlands to assess critical groundwater table depths, associated drought and fire hazard. *Geoderma*, 347, 160–169. `https://doi.org/10.1016/j.geoderma.2019.04.001`
7. Taufik, M., Widyastuti, M. T., Sulaiman, A., Murdiyarso, D., Santikayasa, I. P., & Minasny, B. (2022). An improved drought-fire assessment for managing fire risks in tropical peatlands. *Agricultural and Forest Meteorology*, 312, 108738. `https://doi.org/10.1016/j.agrformet.2021.108738`
8. Reichle, R. H., Liu, Q., Koster, R. D., Crow, W. T., De Lannoy, G. J. M., Kimball, J. S., Ardizzone, J. V., Bosch, D., Colliander, A., Cosh, M., Kolassa, J., Mahanama, S. P., Prueger, J., Starks, P., & Walker, J. P. (2019). Version 4 of the SMAP Level-4 Soil Moisture Algorithm and Data Product. *Journal of Advances in Modeling Earth Systems*, 11(10), 3106–3130. `https://doi.org/10.1029/2019MS001729` (dengan pembaruan operasional NASA SMAP L4 Versi 8 di katalog GEE `NASA/SMAP/SPL4SMGP/008`).
9. Funk, C., Peterson, P., Landsfeld, M., Pedreros, D., Verdin, J., Shukla, S., Husak, G., Rowland, J., Harrison, L., Hoell, A., & Michaelsen, J. (2015). The climate hazards infrared precipitation with stations—a new environmental record for monitoring extremes. *Scientific Data*, 2, 150066. `https://doi.org/10.1038/sdata.2015.66`
10. Muñoz-Sabater, J., Dutra, E., Agustí-Panareda, A., Albergel, C., Arduini, G., Balsamo, G., Boussetta, S., Choulga, M., Harrigan, S., Hersbach, H., Martens, B., Miralles, D. G., Piles, M., Rodríguez-Fernández, N. J., Zsoter, E., Buontempo, C., & Thépaut, J.-N. (2021). ERA5-Land: a state-of-the-art global reanalysis dataset for land applications. *Earth System Science Data*, 13(9), 4349–4383. `https://doi.org/10.5194/essd-13-4349-2021`
11. Schroeder, W., Oliva, P., Giglio, L., & Csiszar, I. (2014). The New VIIRS 375 m active fire detection data product: Algorithm description and initial assessment. *Remote Sensing of Environment*, 143, 85–96. `https://doi.org/10.1016/j.rse.2013.12.008`
12. Hao, Z., & AghaKouchak, A. (2013). Multivariate Standardized Drought Index: A parametric multi-index model. *Advances in Water Resources*, 57, 12–18. `https://doi.org/10.1016/j.advwatres.2013.03.009`
13. Widyastuti, M. T., Minasny, B., Padarian, J., Maggi, F., Aitkenhead, M., Beucher, A., Connolly, J., Fiantis, D., Kidd, D., Ma, Y., Macfarlane, F., Robb, C., Rudiyanto, Setiawan, B. I., & Taufik, M. (2025). Digital mapping of peat thickness and carbon stock of global peatlands. *Catena*, 258, 109243. `https://doi.org/10.1016/j.catena.2025.109243`
14. UNEP / Greifswald Mire Centre (2022). *Global Peatlands Assessment – The State of the World's Peatlands: Evidence for action toward the conservation, restoration, and sustainable management of peatlands* (Global Peatland Map 2.0 via `projects/sat-io/open-datasets/GLOBAL-PEATLAND-DATABASE`).
15. `peatfr` R Package (`https://github.com/mellygsln/peatfr`): paket terbuka untuk imputasi, peramalan seri (ARIMA/LSTM/GRU), dan optimasi *Peat Fire Vulnerability Index (PFVI)* tingkat stasiun sebagai inspirasi pembanding konseptual.
