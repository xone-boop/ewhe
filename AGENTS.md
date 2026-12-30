# AGENTS.md — Aturan Kerja Agent Otonom (Antigravity Cloud & Lokal)

Dokumen ini mengikat seluruh AI coding agent (Antigravity, Claude Code, Gemini, dll.) yang bekerja di repository `data_mining`. Pola kerja mengadopsi disiplin **Superpowers** (*Spec-First → Plan → Test-First → Systematic Debugging → Verify Before Claiming Done*).

---

## 1. Aturan Keras (Hard Guardrails)

1. **NO SYNTHETIC / DUMMY FALLBACK:**
   Dilarang keras membuat data palsu, generator random, atau placeholder jika unduhan GEE, GFW, NOAA, atau FIRMS gagal. Skrip WAJIB berhenti (`raise RuntimeError`) dan melaporkan penyebab error serta instruksi aksi ke manusia.
2. **ZERO DATA LEAKAGE:**
   - Untuk prediksi horizon `h` bulan ke depan (`target` pada bulan `t + h`), seluruh fitur dinamis (hujan, VPD, lag kelembapan, spatial neighbor, ONI/DMI) WAJIB berasal dari waktu `<= t`.
   - Statistik klimatologi (rata-rata/std bulanan untuk anomali, persentil historis ambang kering, dan scaler Ridge) WAJIB di-`fit` **hanya pada data train di setiap fold CV**, lalu di-`transform` ke data test.
   - Data hotspot NASA VIIRS **DILARANG** masuk ke matriks fitur (`X`) maupun label training (`y`). VIIRS hanya dipakai di evaluasi eksternal (`evaluate.py`).
3. **EQUAL-AREA CRS FOR GEOMETRY:**
   Perhitungan luas grid, proporsi luas gambut, dan jarak spasial WAJIB memakai CRS *equal-area* (`EPSG:6933` — WGS 84 / NSIDC EASE-Grid 2.0 Global, sejajar grid SMAP L4 9 km). `EPSG:4326` hanya untuk tampilan lintang/bujur di peta akhir.
4. **LOCKED SCOPE:**
   Dilarang menambah Deep Learning (LSTM/GRU/Transformer), fitur NDVI/NDMI optik, fitur kanal OSM, atau dashboard web sebelum seluruh milestone Tier 1 & Tier 2 di `RESEARCH_PLAN.md` lulus verifikasi penuh.
5. **SECRET & GIT HYGIENE:**
   Jangan pernah membaca, mencetak, atau meng-commit token GEE, file `.env`, atau `service-account*.json`. Jangan pernah meng-commit data mentah/raster besar (`> 5 MB`) ke Git.

---

## 2. Alur Kerja Wajib Gaya Superpowers

1. **Read Spec & Plan:** Baca `SPEC.md`, `WORKFLOW_ORDER.md`, dan `DATA_PIPELINE.md` sebelum menulis baris kode pertama.
2. **Write Verification Test First (TDD):** Sebelum atau bersamaan dengan implementasi fungsi, tulis/perbarui test di `tests/` (cek anti-leakage, cek rentang fisik, cek CRS).
3. **Small Modular Edits:** Pisahkan logika ke modul di `src/` (jangan tumpuk kode produksi di notebook).
4. **Systematic Debugging:** Jika metrik terlihat terlalu bagus (misal R² > 0.96 di `h >= 2`) atau aneh (`Skill Score < 0`), **audit leakage dan alignment tanggal terlebih dahulu** sebelum hyperparameter tuning.
5. **Verification Before Completion:** Jangan klaim selesai sebelum menjalankan perintah nyata (`pytest -q`, skrip verifikasi) dan melampirkan ringkasan output aktualnya (jumlah baris, rentang tanggal, % missing, skor metrik).

---

## 3. Panduan Pemakaian MCP di Workspace

| MCP Server | Status | Kapan Wajib Dipakai |
| :--- | :--- | :--- |
| **`context7`** | Aktif (Direct) | **WAJIB** sebelum menulis kode API library (`earthengine-api`, `geopandas`, `xgboost`, `shap`, `polars`) agar tidak halusinasi parameter yang deprecated. |
| **`fast`** | Aktif (Direct) | Pencarian kode cepat (`batch_search`), outline (`quick_outline`), edit atomik (`apply_edits`), dan jalankan check/pytest (`run_checks`). |
| **`sequential-thinking`** | Aktif (Direct) | Merancang keputusan eksperimen sulit (desain `Spatial Block CV`, analisis *false negative*, debugging *Skill Score*). |
| **`fetch`** | Aktif (Direct) | Verifikasi dokumen publik (katalog GEE, tabel NOAA ONI/DMI, repo `peatfr`). |
| **`chrome-devtools`** | Aktif (Catalog) | Hanya jika perlu inspeksi peta HTML atau portal unduh interaktif di browser. |
| **`memory`** / `memory_manage` | Aktif | Menyimpan keputusan eksperimen yang sudah dikunci manusia (misal pilihan target `sm_rootzone` vs `sm_surface`, ambang `peat_fraction`). |

> **Catatan tentang Superpowers:** Skill `superpowers` belum terdaftar di katalog skill GemBridge saat ini (`skills: 0`). Prinsip intinya (*Spec-First, TDD, Systematic Debugging, Verification-Before-Completion*) sudah ditanam langsung ke `AGENTS.md` dan `WORKFLOW_ORDER.md`.
