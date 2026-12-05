# P04 — SAM 2: Pemilihan Titik Tambahan Berbasis Kesepakatan Dua Mask

Proyek Akhir Deep Learning (Kelas A), Fakultas Ilmu Komputer, Universitas Brawijaya.  
Implementasi dan evaluasi metode *Consensus-Guided 2nd Point* pada **SAM 2 (`sam2_hiera_tiny`)** untuk mengurangi ambiguitas segmentasi satu titik pada subset dataset COCO `val2017`.

## Anggota Tim

| Nama Lengkap | NIM | Fokus Tugas |
| :--- | :--- | :--- |
| Raditya Ramadhan Eka Widhianto | `245150207111054` | Pipeline split COCO, evaluasi, integrasi naskah |
| Mochammad Fani Al Gibran | `245150207111008` | Implementasi modul SAM 2 & notebook Colab |
| Muhammad Sulthon Aulia Wijaya | `245150207111103` | Kajian literatur, analisis hasil, visualisasi |

## Ringkasan Metode

Untuk setiap objek dengan satu titik awal `p1` (ditentukan secara deterministik dari mask acuan menggunakan *Euclidean distance transform*):

1. Jalankan `SAM2ImagePredictor` dengan `multimask_output=True` pada `p1`, lalu simpan dua kandidat mask skor tertinggi (`M1`, `M2`), skor prediksinya (`score_m1`, `score_m2`), serta kesepakatan antarmask `IoU(M1, M2)`.
2. Jika `IoU(M1, M2) >= 0.6`, gunakan `M1` (`1` titik, `1` panggilan *mask decoder*).
3. Jika `IoU(M1, M2) < 0.6`, ambil irisan `M1 ∩ M2`, lakukan erosi morfologi kernel `3 x 3`, lalu pilih piksel dengan jarak Euclidean terjauh dari `p1` sebagai titik positif kedua `p2` dan jalankan ulang `predict` dengan `[p1, p2]` (`2` titik, `2` panggilan *mask decoder*). Jika hasil erosi kosong (`fallback_empty=True`), pertahankan `M1` tanpa panggilan model kedua.
4. Aturan pemilihan `p2` dari irisan tererosi `M1 ∩ M2` setelah uji `IoU(M1, M2)` merupakan rancangan usulan tim (`consensus_2pt`), yang dibandingkan secara adil terhadap baseline 1 titik (`1pt`) dan pembanding ablasi `p2` dari `M1` saja (`bestmask_2pt`).

## Struktur Repositori

```text
.
├── README.md
├── .gitignore
├── configs/
│   ├── samples_val.json                  # 100 objek validasi (39 citra)
│   ├── samples_test.json                 # 300 objek uji (126 citra, terpisah di level image_id)
│   └── split_metadata.json               # Parameter & statistik split COCO
├── notebooks/
│   ├── 00_generate_coco_splits.ipynb     # Notebook Colab pembuat split COCO
│   └── 02_eval_coco_p04.ipynb            # Notebook Colab evaluasi SAM 2
├── results/
│   └── validation/
│       ├── results_val.csv               # Log metrik & latensi per objek (100 baris)
│       ├── summary_val.csv               # Rekap mIoU & rata-rata titik
│       ├── run_metadata.json             # Commit, GPU, versi library, dan SHA-256
│       ├── panel_val_best_439559.png     # Contoh visualisasi kasus membaik pada validasi
│       └── panel_val_worst_1084993.png   # Contoh visualisasi kasus gagal pada validasi
└── src/
    ├── dataset_coco.py                   # Generator split deterministik COCO val2017
    └── consensus_prompt.py               # Implementasi modular 1pt, bestmask_2pt, consensus_2pt
```

## Cara Menjalankan

### 1. Evaluasi Validasi di Google Colab (Disarankan)

1. Buka [notebooks/02_eval_coco_p04.ipynb](notebooks/02_eval_coco_p04.ipynb) di Google Colab (atau pilih **File → Open notebook → GitHub** lalu masukkan URL repositori ini).
2. Pilih **Runtime → Change runtime type → T4 GPU**.
3. Atur parameter pada sel pertama sesuai kebutuhan:
   - `ACTIVE_MODES = ("1pt", "bestmask_2pt", "consensus_2pt")`
   - `MAX_OBJECTS = None` untuk seluruh 100 objek validasi (atau `1` untuk uji cepat)
   - `IOU_THRESHOLD = 0.6`
   - `EROSION_KERNEL_SIZE = 3`
4. Jalankan **Runtime → Run all**. Notebook akan mengunduh anotasi dan citra COCO `val2017`, checkpoint `sam2_hiera_tiny.pt`, dan menyimpan hasilnya ke `results/validation_<timestamp>/`.

### 2. Regenerasi Split COCO Secara Lokal (Opsional)

File split sudah tersedia di `configs/`. Jika ingin membangkitkan ulang dari `instances_val2017.json`:

```bash
pip install pycocotools opencv-python numpy
python src/dataset_coco.py \
  --annotations data/coco/annotations/instances_val2017.json \
  --out-dir configs
```

## Pengaturan Eksperimen & Hasil Validasi Awal

- **Model**: `facebookresearch/sam2` (commit `2b90b9f5ceec907a1c18123530e92e794ad901a4`), konfigurasi `configs/sam2/sam2_hiera_t.yaml`, checkpoint `sam2_hiera_tiny.pt`
- **Perangkat & Presisi**: Google Colab Tesla T4, FP32 (`torch.autocast` dan TF32 dinonaktifkan, `apply_postprocessing=False`, *CUDA warmup* aktif), `set_image()` dijalankan sekali per citra

Ringkasan pada 100 objek validasi (`results/validation/summary_val.csv`):

| Mode / Cara Memilih Titik | Terpicu (`IoU < 0.6`) | Fallback Kosong | Membaik / Memburuk | mIoU Keseluruhan | mIoU Terpicu | Rata-rata Titik | Panggilan Model | Waktu Prompt / Objek | Total Waktu / Objek | ΔIoU vs Baseline |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1pt` · Titik awal saja | 48 (0 `p2`) | 0 | - | 0.6407 | 0.5166 | 1.00 | 1.00 | 10.92 ms | 73.58 ms | 0.0000 |
| `bestmask_2pt` · Titik kedua dari `M1` | 48 (48 `p2`) | 0 | 27 / 21 | 0.6494 | 0.5349 | 1.48 | 1.48 | 17.06 ms | 79.72 ms | +0.0088 |
| `consensus_2pt` · Titik kedua dari irisan mask | 48 (48 `p2`) | 0 | 25 / 23 | 0.6498 | 0.5357 | 1.48 | 1.48 | 17.23 ms | 79.90 ms | +0.0092 |

Catatan hasil validasi (`results/validation/results_val.csv`):
- Total waktu per objek mencakup `embedding_ms_share` (~62,67 ms/objek karena *image embedding* dihitung 1× per citra) ditambah waktu *mask decoder*.
- Contoh kasus membaik terbaik (`results/validation/panel_val_best_439559.png`): `ann_id 439559` (`person`, `p1=(145, 252)`, `score_M1=0.5164`, `score_M2=0.4532`, `IoU(M1, M2)=0.5175`), IoU acuan meningkat dari `0.2756` (`1pt`) dan `0.2855` (`bestmask_2pt`, `p2=(161, 125)`) menjadi `0.9074` (`consensus_2pt`, `p2=(227, 264)`, ΔIoU `+0.6318`).
- Contoh kasus gagal terbesar (`results/validation/panel_val_worst_1084993.png`): `ann_id 1084993` (`cake`, `p1=(337, 277)`, `score_M1=0.6243`, `score_M2=0.6005`, `IoU(M1, M2)=0.5151`), `M1` awal sudah tepat (`0.9177`), namun penambahan `p2=(358, 306)` menurunkan IoU menjadi `0.5104` (ΔIoU `-0.4073`; `bestmask_2pt` menjadi `0.5079` dengan `p2=(359, 306)`).

## Progres Tim

- **Tahap 1 (Pendahuluan)**: Selesai (`I. Pendahuluan` & daftar pustaka).
- **Tahap 2 (Metode & Hasil Awal)**: Pipeline split COCO, modul `consensus_prompt.py`, notebook evaluasi validasi, dan hasil `results/validation/` selesai.
- **Tahap 3 (Evaluasi Akhir & Paper Lengkap)**: Menjalankan evaluasi `samples_test.json` (3 mode: `1pt`, `bestmask_2pt`, `consensus_2pt`), analisis biaya komputasi, contoh berhasil/gagal, dan pembahasan.

## Referensi

- Ravi, N. et al. *SAM 2: Segment Anything in Images and Videos* (ICLR 2025) — [facebookresearch/sam2](https://github.com/facebookresearch/sam2)
- Lin, T.-Y. et al. *Microsoft COCO: Common Objects in Context* (ECCV 2014) — sumber dataset dan anotasi objek
- Chowdhury, P., Prabhushankar, M., & AlRegib, G. *BALD-SAM: Disagreement-based Active Prompting in Interactive Segmentation* ([arXiv:2603.10828](https://arxiv.org/abs/2603.10828), 2026) — rujukan pemilihan prompt berbasis ketidakpastian; pemilihan titik kedua dari irisan mask `M1 ∩ M2` setelah uji `IoU(M1, M2)` adalah aturan yang dirancang dan diuji oleh tim
