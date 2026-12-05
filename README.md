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

1. Jalankan `SAM2ImagePredictor` dengan `multimask_output=True` pada `p1`, ambil dua kandidat mask skor tertinggi (`M1`, `M2`).
2. Hitung `IoU(M1, M2)`. Jika `>= 0.6`, gunakan `M1` (1 titik).
3. Jika `< 0.6`, ambil irisan `M1 ∩ M2`, lakukan erosi morfologi kernel `3 x 3`, lalu pilih piksel dengan jarak Euclidean terjauh dari `p1` sebagai titik positif kedua `p2` dan jalankan ulang `predict` dengan `[p1, p2]`. Jika hasil erosi kosong, pertahankan `M1`.
4. Mode ablasi (`bestmask_2pt`) mengikuti aturan yang sama tetapi memilih `p2` hanya dari `M1` yang dierosi tanpa irisan `M2`.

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
│       └── panel_val_439559.png          # Contoh visualisasi peningkatan IoU pada validasi
└── src/
    ├── dataset_coco.py                   # Generator split deterministik COCO val2017
    └── consensus_prompt.py               # Implementasi modular 1pt, bestmask_2pt, consensus_2pt
```

## Cara Menjalankan

### 1. Evaluasi Validasi di Google Colab (Disarankan)

1. Buka [notebooks/02_eval_coco_p04.ipynb](notebooks/02_eval_coco_p04.ipynb) di Google Colab (atau pilih **File → Open notebook → GitHub** lalu masukkan URL repositori ini).
2. Pilih **Runtime → Change runtime type → T4 GPU**.
3. Atur parameter pada sel pertama sesuai kebutuhan:
   - `ACTIVE_MODES = ("1pt", "consensus_2pt")` (tambahkan `"bestmask_2pt"` untuk uji ablasi)
   - `MAX_OBJECTS = None` untuk seluruh 100 objek validasi (atau `1` untuk uji cepat)
   - `IOU_THRESHOLD = 0.6`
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
- **Perangkat & Presisi**: Google Colab Tesla T4, FP32 (`torch.autocast` dan TF32 dinonaktifkan, `apply_postprocessing=False`), `set_image()` dijalankan sekali per citra

Ringkasan pada 100 objek validasi (`results/validation/summary_val.csv`):

| Mode | Terpicu (`IoU < 0.6`) | mIoU Keseluruhan | mIoU Terpicu | Rata-rata Titik | ΔIoU vs Baseline |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `1pt` (Baseline) | 48 (0 `p2`) | 0.6407 | 0.5166 | 1.00 | 0.0000 |
| `consensus_2pt` | 48 (48 `p2`) | 0.6498 | 0.5357 | 1.48 | +0.0092 |

## Progres Tim

- **Tahap 1 (Pendahuluan)**: Selesai (`I. Pendahuluan` & daftar pustaka).
- **Tahap 2 (Metode & Hasil Awal)**: Pipeline split COCO, modul `consensus_prompt.py`, notebook evaluasi validasi, dan hasil `results/validation/` selesai.
- **Tahap 3 (Evaluasi Akhir & Paper Lengkap)**: Menjalankan evaluasi `samples_test.json` (3 mode: `1pt`, `bestmask_2pt`, `consensus_2pt`), analisis biaya komputasi, contoh berhasil/gagal, dan pembahasan.

## Referensi

- Ravi, N. et al. *SAM 2: Segment Anything in Images and Videos* (ICLR 2025) — [facebookresearch/sam2](https://github.com/facebookresearch/sam2)
- Lin, T.-Y. et al. *Microsoft COCO: Common Objects in Context* (ECCV 2014)
- Chowdhury, P., Prabhushankar, M., & AlRegib, G. *BALD-SAM: Disagreement-based Active Prompting in Interactive Segmentation* — [arXiv:2603.10828](https://arxiv.org/abs/2603.10828)
