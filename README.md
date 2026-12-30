# Prediksi Multi-Horizon Kekeringan Lahan Gambut & Kerawanan Terbakar (Kalimantan Tengah)

Proyek Data Science / Data Mining berbasis data terbuka global untuk memodelkan **anomali kekeringan tanah gambut skala grid (~9–10 km)** pada horizon **1 hingga 4 bulan ke depan (`h = 1, 2, 3, 4`)** di Provinsi Kalimantan Tengah, lengkap dengan kuantifikasi ketidakpastian (*Quantile Prediction*) dan validasi eksternal independen terhadap titik panas satelit (NASA VIIRS).

> **Prinsip Utama:** Model ini memprediksi **kondisi kekeringan fisik bahan bakar gambut (kerawanan terbakar)**, **bukan** kepastian kejadian kebakaran dan **bukan** atribusi penyebab atau pihak tertentu.

## Peta Dokumen (Baca Sesuai Urutan)

1. `SPEC.md` — Kontrak ilmiah, cakupan terkunci, variabel final, dan batas klaim.
2. `AGENTS.md` — Aturan kerja & guardrails untuk AI Agent (Antigravity Cloud/Lokal) serta panduan MCP.
3. `WORKFLOW_ORDER.md` — Arah jalan eksekusi tahap demi tahap (Fase 0 → Fase 6) dan syarat kelulusan tiap tahap.
4. `DATA_PIPELINE.md` — Klasifikasi data, aturan cleaning, filter grid gambut, proyeksi CRS, dan etika `git push`.
5. `ARCHITECTURE.md` — Arsitektur kode modular, skema tabel panel Parquet, dan daftar MCP.
6. `EVALUATION.md` — Protokol *Expanding Window CV*, *Spatial Block CV*, *Forecast Skill Decay*, *VIIRS Lift*, dan bedah *False Negative*.
7. `RESEARCH_PLAN.md` — Pertanyaan penelitian, jadwal sprint menuju UAS, scope tiers, dan jalur publikasi jurnal.
8. `LITERATURE_NOTES.md` — Landasan domain gambut tropis, atribusi & perbandingan substantif vs `peatfr`, dan daftar referensi wajib verifikasi.

## Quick Start (PowerShell Lokal / Cloud)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -q
```
