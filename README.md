# P04 — SAM 2: Budgeted Prompt Refinement

Proyek Akhir Deep Learning (Kelas A), Fakultas Ilmu Komputer, Universitas Brawijaya.
Repositori ini mengimplementasikan dan mengevaluasi kebijakan perbaikan prompt dua titik teranggaran (*When Is a Second Point Useful? Budgeted Prompt Refinement for SAM 2*) pada **SAM 2**.

## Anggota Tim

| Nama Lengkap | NIM | Fokus Tugas |
| :--- | :--- | :--- |
| Raditya Ramadhan Eka Widhianto | `245150207111054` | Pipeline split data, protokol evaluasi, bootstrap, dan integrasi |
| Mochammad Fani Al Gibran | `245150207111008` | Modul prompt SAM 2, kurva budget, generalisasi, dan eksekusi Colab |
| Muhammad Sulthon Aulia Wijaya | `245150207111103` | Baseline pembanding `BALD-SAM`, analisis kualitatif, dan visualisasi |

## Metode & Kebijakan Final

Dari satu titik klik awal `p1` (ditentukan secara deterministik lewat *Euclidean distance transform* pada mask acuan), `SAM2ImagePredictor` dijalankan dengan `multimask_output=True` untuk memperoleh dua kandidat skor tertinggi (`M1`, `M2`) beserta skor prediksi (`score_m1`, `score_m2`) dan kesepakatan `IoU(M1, M2)`. Proses perbaikan ke titik kedua (`diff_region_2pt`) memisahkan tiga keputusan berikut:

1. **Pemicu (*Trigger*):** Perbaikan dijalankan hanya jika `IoU(M1, M2) < 0,60` dan `|score_m1 - score_m2| < 0,25`.
2. **Pemilihan Lokasi `p2` (*Evidence Guard*):** Pilih titik terdalam pada komponen tererosi `3 × 3` dari wilayah perbedaan (`M2 \ M1` atau `M1 \ M2`) yang memiliki dukungan skor memadai (`score >= 0,40`, selisih skor `<= 0,25` untuk `M2 \ M1`, dan luas area tererosi `>= 25` piksel). Jika syarat tidak terpenuhi (`fallback_empty=True`), prediksi tetap memakai `M1` tanpa panggilan decoder kedua.
3. **Guard Mempertahankan `M1`:** Setelah panggilan decoder kedua menghasilkan `M_2pt` dengan skor `score_2pt`, `M1` tetap dipertahankan jika mask baru bergeser jauh (`IoU(M1, M_2pt) < 0,75`) tanpa kenaikan skor yang meyakinkan (`score_2pt - score_m1 < 0,02`).

## Struktur Repositori

```text
.
├── README.md
├── configs/
│   ├── samples_val.json                 # 100 objek validasi COCO val2017 (39 citra)
│   ├── samples_test.json                # 300 objek uji COCO val2017 (126 citra, image-disjoint)
│   └── split_metadata.json
├── notebooks/
│   ├── 00_generate_coco_splits.ipynb    # Pembangkitan split COCO deterministik
│   ├── 02_eval_coco_p04.ipynb           # Arsip notebook evaluasi Tahap 2
│   └── 03_eval_coco_stage3.ipynb        # Notebook utama evaluasi Tahap 3 (Colab T4)
├── results/
│   ├── validation/                      # Arsip validasi Tahap 2 (dipakai uji regresi)
│   ├── stage3_audit_val/                # Audit 3 keputusan pada 100 objek validasi
│   ├── stage3_test/                     # Uji 300 objek COCO (p1 terpusat, Hiera Tiny, T4)
│   ├── stage3_test_offcenter/           # Uji 300 objek COCO (p1 off-center, Hiera Tiny, T4)
│   ├── stage3_budget_test/              # Kurva budget 6 ambang (Hiera Tiny, T4)
│   ├── stage3_test_sam2_small/          # Generalisasi backbone Hiera Small (CPU FP32)
│   └── stage3_dataset2/                 # Generalisasi subset LVIS v1 val (CPU FP32)
├── src/
│   ├── consensus_prompt.py              # Implementasi 1pt, bestmask_2pt, consensus_2pt, deepest, diff_region_2pt
│   ├── eval_metrics.py                  # Metrik Tahap 3, bootstrap per citra, dan audit pemicu
│   ├── budget_curve.py                  # Evaluasi kurva budget dan agregasi pembanding BALD-SAM
│   ├── dataset_coco.py                  # Generator split COCO dan variasi p1 off-center
│   └── dataset_lvis.py                  # Pembuat subset deterministik LVIS v1 val (image-disjoint)
└── tests/
    ├── test_eval_metrics.py
    └── test_budget_curve.py
```

## Cara Menjalankan

### 1. Evaluasi di Google Colab

1. Buka [notebooks/03_eval_coco_stage3.ipynb](notebooks/03_eval_coco_stage3.ipynb) di Google Colab (**File → Open notebook → GitHub**, branch `main`).
2. Pilih **Runtime → Change runtime type → T4 GPU**.
3. Atur parameter di sel pertama (`REPO_REF = "main"`, `MAX_OBJECTS = None` untuk run penuh atau `1` untuk *smoke test*):
   - `RUN_STAGE = "audit_val"` (`MODEL_SIZE = "tiny"`): audit 100 objek validasi.
   - `RUN_STAGE = "test"` atau `"test_offcenter"` (`MODEL_SIZE = "tiny"`): evaluasi 300 objek uji dengan kebijakan terbekukan.
   - `RUN_STAGE = "budget_test"` (`MODEL_SIZE = "tiny"`): sweep 6 titik ambang (`BUDGET_THRESHOLDS`) dengan guard `M1` yang sama pada `bestmask_2pt` dan `diff_region_2pt`. Untuk menyertakan `BALD-SAM`, isi `BALD_RESULTS_CSV` dengan CSV berkolom `budget_id,image_id,ann_id,p1_x,p1_y,iou,auto_extra_points,decoder_calls` (ID dan koordinat bertipe integer).
   - `RUN_STAGE = "test"` dengan `MODEL_SIZE = "small"`: uji generalisasi pada `sam2_hiera_small.pt`.
   - `RUN_STAGE = "dataset2"` (`MODEL_SIZE = "tiny"`): uji subset LVIS v1 val (150 objek dari 65 citra di luar split validasi dan uji COCO).
4. Jalankan **Runtime → Run all**. Output tersimpan di `results/<stage>_<timestamp>/`.

### 2. Pengujian Lokal & Regenerasi Split

```bash
python -m unittest discover -s tests -v
```

Untuk membangkitkan ulang split COCO dari `instances_val2017.json`:

```bash
pip install pycocotools opencv-python numpy
python src/dataset_coco.py --annotations data/coco/annotations/instances_val2017.json --out-dir configs
```

## Ringkasan Hasil Eksperimen

Seluruh evaluasi memakai `facebookresearch/sam2` (commit `2b90b9f5ceec907a1c18123530e92e794ad901a4`) dalam presisi **FP32** (`autocast` dan TF32 dinonaktifkan), `seed = 42`, dan interval kepercayaan 95% dari *image-level cluster bootstrap* (`2.000` iterasi).

### Evaluasi Utama pada `sam2_hiera_tiny` (Google Colab Tesla T4)

| Skenario (`results/`) | Metode | Terpicu | Turun ≥ 0,10 | Naik ≥ 0,10 | mIoU | Panggilan Decoder | Waktu Prompt / Obj |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Audit Validasi** (`100` obj / `39` citra, *forced 2pt*) | `1pt` | 22 | - | - | 0,6407 | 1,0000 | 12,09 ms |
| | `bestmask_2pt` | 22 | 8,00% | 8,00% | 0,6533 | 2,0000 | 25,96 ms |
| | `consensus_2pt` | 22 | 8,00% | 6,00% | 0,6546 | 2,0000 | 24,81 ms |
| | `diff_region_2pt` | 22 | 9,00% | 9,00% | 0,6579 | 1,7600 | 22,94 ms |
| **Test COCO Terpusat** (`300` obj / `126` citra) | `1pt` | 60 | - | - | 0,6212 | 1,0000 | 13,76 ms |
| | `bestmask_2pt` | 60 | 2,67% | 2,00% | 0,6266 | 1,2000 | 16,52 ms |
| | `diff_region_2pt` | 60 | 3,33% | 2,67% | 0,6240 | 1,1500 | 16,22 ms |
| **Test COCO *Off-Center*** (`300` obj / `126` citra) | `1pt` | 62 | - | - | 0,6289 | 1,0000 | 12,93 ms |
| | `bestmask_2pt` | 62 | 2,67% | 3,00% | 0,6368 | 1,2067 | 15,93 ms |
| | **`diff_region_2pt`** | 62 | **1,33%** | **4,67%** | **0,6413** | **1,1367** | **14,86 ms** |

Pada skenario *off-center*, `diff_region_2pt` unggul terhadap `1pt` sebesar **+0,0124 mIoU** (95% CI `[+0,0031, +0,0226]`) serta memangkas kasus turun ≥ 0,10 sebesar **−1,33%** dibanding `bestmask_2pt` (95% CI `[−2,71%, −0,32%]`) dengan penghematan −0,0700 panggilan decoder.

### Kurva Budget COCO (`results/stage3_budget_test/`, `sam2_hiera_tiny`, Tesla T4)

Sweep enam konfigurasi ambang pemicu dengan guard `M1` aktif untuk kedua metode dua titik menghasilkan rentang anggaran teramati **1,0200–2,0000** panggilan per objek untuk `bestmask_2pt` (mIoU `0,6212–0,6318`) dan **1,0033–1,7067** untuk `diff_region_2pt` (mIoU `0,6212–0,6302`; pada ambang terbekukan `0,60 / 0,25`: mIoU `0,6240`, `1,1500` panggilan, latensi prompt `10,95 ms`). Seri pembanding `BALD-SAM` dapat ditambahkan ke `budget_curve.csv` melalui `BALD_RESULTS_CSV`.

### Uji Generalisasi (`CPU FP32`)

| Eksperimen (`results/`) | Objek / Citra | mIoU `1pt` | mIoU `bestmask_2pt` | mIoU `diff_region_2pt` | Panggilan (`diff_region`) | ΔmIoU vs `1pt` (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **COCO · Hiera Small** (`stage3_test_sam2_small`) | 300 / 126 | 0,6319 | 0,6360 | **0,6445** | 1,1133 | **+0,0126** `[+0,0007, +0,0267]` |
| **LVIS v1 val · Hiera Tiny** (`stage3_dataset2`) | 150 / 65 | 0,6628 | 0,6620 | 0,6569 | 1,1667 | −0,0059 `[−0,0239, +0,0061]` |

*Catatan: Subset LVIS tetap bersumber dari koleksi citra COCO (`train2017`/`val2017`, image-disjoint dari `samples_val.json` dan `samples_test.json`), sehingga menguji transfer ke anotasi dan kategori lebih granular pada subset citra terpisah. Kedua eksperimen generalisasi saat ini dijalankan pada CPU FP32; gunakan mIoU, proporsi drop/gain, dan jumlah panggilan untuk perbandingan, bukan latensi mentah terhadap run T4.*

## Referensi

- Ravi, N. et al. *SAM 2: Segment Anything in Images and Videos* (ICLR 2025) — [facebookresearch/sam2](https://github.com/facebookresearch/sam2)
- Lin, T.-Y. et al. *Microsoft COCO: Common Objects in Context* (ECCV 2014)
- Gupta, A., Dollar, P., & Girshick, R. *LVIS: A Dataset for Large Vocabulary Instance Segmentation* (CVPR 2019)
- Chowdhury, P., Prabhushankar, M., & AlRegib, G. *BALD-SAM: Disagreement-based Active Prompting in Interactive Segmentation* ([arXiv:2603.10828](https://arxiv.org/abs/2603.10828), 2026)
