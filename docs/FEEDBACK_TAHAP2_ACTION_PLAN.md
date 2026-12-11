# Analisis Umpan Balik Tahap 2 & Rencana Eksperimen Tahap 3 (P04 · SAM 2)

> **Status Repositori (Dicek 11 Desember 2026)**
> - Remote: `https://github.com/RadityaRamadhanEka/P04-SAM2-PA_DL.git`
> - Kondisi Git: `main` dan `origin/main` sama-sama di commit `da024b9` (tidak ada perubahan baru di GitHub; `origin/tahap2-evaluasi-sam2` sudah tergabung di `main`).
> - Working tree lokal bersih (`nothing to commit, working tree clean`) dan `configs/samples_test.json` (300 objek uji) masih utuh.
> - **Aman untuk langsung dilanjutkan** (disarankan membuat branch baru dari `main` sebelum mengubah kode).

---

## 1. Ringkasan Bukti & Angka Validasi Tahap 2

Bukti Tahap 2 yang telah dinilai lengkap: laporan hlm. 2–5, Tabel I–II, Gambar 2–3, arsip split COCO (`configs/samples_val.json`, `configs/samples_test.json`), dan modul `src/consensus_prompt.py`.

Ringkasan metrik pada 100 objek validasi (`results/validation/summary_val.csv` & `results/validation/results_val.csv`):

| Mode | Terpicu (`IoU < 0,6`) | Membaik / Memburuk | Turun ≥ 0,10 | mIoU | mIoU Terpicu | Rata-rata Titik | Panggilan Decoder |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1pt` (baseline) | 48 (0 `p2`) | - | - | `0,6407` | `0,5166` | `1,00` | `1,00` |
| `bestmask_2pt` (dari `M1`) | 48 | 27 / 21 | 6 | `0,6494` | `0,5349` | `1,48` | `1,48` |
| `consensus_2pt` (dari `M1 ∩ M2`) | 48 | 25 / 23 | 6 | `0,6498` | `0,5357` | `1,48` | `1,48` |

Temuan kunci dari data validasi:
- Selisih `consensus_2pt` (`0,6498`) vs `bestmask_2pt` (`0,6494`) hanya **`+0,0004`** pada biaya panggilan decoder yang sama (`1,48`).
- Dari 48 objek yang diproses ulang, **23 objek memburuk** dan **6 objek turun ≥ 0,10 IoU** (`cake`, `oven`, `clock`, `keyboard`, `suitcase`, `sink`).
- **30 dari 48 objek terpicu** sebenarnya memiliki selisih skor `score_m1 - score_m2 ≥ 0,20` (contoh `clock` `ann_id 335090`: `score_m1 = 0,7039`, `score_m2 = 0,1036`, `IoU(M1, M2) = 0,0465`, lalu IoU turun dari `0,7285` ke `0,5229`).

---

## 2. Klasifikasi Umpan Balik Tahap 2

| Butir Umpan Balik | Kategori | Arti & Implikasi Teknis |
| :--- | :--- | :--- |
| Laporan hlm. 2–5, Tabel I–II, Gambar 2–3, arsip split & modul titik | **Validasi Kelengkapan** | Artefak Tahap 2 sudah lengkap dan dapat direproduksi. |
| `consensus_2pt` (`0,6498`) hanya unggul `0,0004` atas `bestmask_2pt` (`0,6494`) | **Kritik Ilmiah Utama** | Nilai tambah irisan `M1 ∩ M2` dibanding mengambil titik dari `M1` saja belum terbukti signifikan. |
| Kasus `person` (`0,276 → 0,907`) vs `cake` (`0,918 → 0,510`); 23/48 objek memburuk | **Diagnosis Kegagalan** | Pada `person`, `p2` memperluas mask dari gaun ke seluruh tubuh (`+0,6318`). Pada `cake`, `M1` sudah benar, tetapi `M2` hanya mencakup lapisan bawah sehingga `p2` dari `M1 ∩ M2` justru menarik SAM 2 ke lapisan bawah (`-0,4073`). |
| Pisahkan 3 keputusan: (1) pemicu, (2) lokasi titik, (3) aturan menerima mask baru | **Saran Desain Metodologi** | Memisahkan pemicu (*when to refine*), lokasi titik (*where to click*), dan gerbang penerimaan (*when to accept*) agar kontribusi tiap komponen dapat diuji bersih. |
| Langkah 1–3 untuk Tahap 3 | **Instruksi Eksperimen Wajib** | Rencana uji akhir Tahap 3 di `README.md` harus diperbarui: jangan langsung menjalankan `consensus_2pt` lama ke `samples_test.json` sebelum audit dan pembekuan aturan di validasi selesai. |
| Fokus nilai informasi titik kedua (*part vs whole*), pasangan `person`–`cake`, dataset ke-2, ukuran SAM lain, kurva budget, pembanding `BALD-SAM` | **Saran Pengembangan Paper** | Memperkuat posisi riset dari heuristik irisan menjadi metode *budgeted prompt refinement* yang terukur dan terbandingkan dengan literatur (`arXiv:2603.10828`). |
| Ukuran keberhasilan: tekan penurunan IoU besar dengan budget panggilan tetap | **Kriteria Evaluasi Hasil** | Penurunan risiko gagal parah (`ΔIoU ≤ -0,10`) dengan anggaran decoder tetap lebih meyakinkan daripada mengejar selisih rata-rata mIoU tipis. |
| *When Is a Second Point Useful? Budgeted Prompt Refinement for SAM 2* | **Saran Judul Paper** | Menyelaraskan judul dengan fokus baru paper (pemicu, nilai informasi titik kedua, dan anggaran decoder). |

---

## 3. Kesenjangan Kode Saat Ini vs Kebutuhan Tahap 3

1. **Keputusan 1 — Pemicu ([`src/consensus_prompt.py`](../src/consensus_prompt.py)):**
   - Saat ini hanya memakai `initial.iou_m1_m2 < 0.6` tanpa melihat `score_m1 - score_m2` maupun perbandingan ukuran `M1` dan `M2`.
2. **Keputusan 2 — Pemilihan Lokasi Titik ([`src/consensus_prompt.py`](../src/consensus_prompt.py)):**
   - Saat ini memakai titik **terjauh dari `p1`** pada irisan tererosi (`_select_farthest_point`), belum menguji **titik terdalam pada irisan** (*Euclidean distance transform argmax* pada `M1 ∩ M2`) maupun **wilayah perbedaan** (`M1` vs `M2`).
3. **Keputusan 3 — Aturan Mempertahankan `M1` ([`src/consensus_prompt.py`](../src/consensus_prompt.py)):**
   - Baris `masks, _ = _ranked_masks(predictor, [p1, p2])` membuang skor panggilan kedua dan selalu memakai `masks[0]` tanpa *guard* untuk mempertahankan `M1`.
4. **Protokol & Metrik Evaluasi ([`notebooks/02_eval_coco_p04.ipynb`](../notebooks/02_eval_coco_p04.ipynb)):**
   - Belum menyimpan `area_m1`, `area_m2`, dan `larger_mask`.
   - Belum menghitung proporsi penurunan IoU ≥ `0,10`.
   - Belum memisahkan `human_clicks`, `auto_extra_points`, dan `decoder_calls`.
   - Belum ada *image-level cluster bootstrap* (berdasarkan `image_id`).
   - Belum ada variasi `p1` yang bergeser dari pusat (*off-center*).

---

## 4. Checklist Tindakan Konkret (Tahap 3)

### Fase A · Langkah 1: Audit Pemicu pada 100 Objek Validasi (`configs/samples_val.json`)
- [ ] Perbarui skrip/notebook validasi untuk mencatat pada **seluruh 100 objek validasi**:
  - `iou_m1_m2` (IoU antara `M1` dan `M2`)
  - `score_m1`, `score_m2`, dan `score_diff = score_m1 - score_m2`
  - `area_m1`, `area_m2`, serta indikator mask mana yang lebih besar (`M1` vs `M2`)
  - Perubahan IoU terhadap acuan (`delta_iou`) jika objek diproses ulang (disarankan jalankan pada semua 100 objek saat audit validasi agar potensi untung/rugi terlihat utuh).
- [ ] Evaluasi kombinasi **IoU antarmask kecil + selisih skor `M1` dan `M2` berdekatan** untuk menyeleksi kasus yang benar-benar terbantu.
- [ ] Gunakan mask acuan **hanya pada split validasi** untuk menyetel aturan pemicu (jangan menyentuh `configs/samples_test.json`).

### Fase B · Langkah 2: Samakan Objek Terpicu, Uji Lokasi Titik & Guard `M1`
- [ ] **Samakan himpunan objek yang diproses ulang** memakai aturan pemicu hasil Fase A agar semua kandidat metode dibanding secara adil.
- [ ] Jalankan dan bandingkan 3 kandidat titik kedua (`p2`):
  - [ ] **Kandidat 1 (`M1`)**: titik kedua dari mask terbaik (`bestmask_2pt`).
  - [ ] **Kandidat 2 (Titik terdalam pada irisan)**: *distance transform argmax* pada `M1 ∩ M2` (bandingkan juga dengan varian terjauh dari `p1` bila perlu).
  - [ ] **Kandidat 3 (Wilayah perbedaan `M1` dan `M2`)**: satu lokasi informatif di area tempat `M1` dan `M2` berbeda (`M1 \ M2` atau `M2 \ M1`).
    - **Syarat wajib**: jika menguji titik positif pada wilayah perbedaan, terapkan ambang bukti prediksi yang cukup (mis. skor mask terkait memadai dan posisi titik aman di interior wilayah perbedaan) agar titik tidak menarik mask ke objek lain.
- [ ] **Implementasikan & bekukan aturan mempertahankan `M1`** (Keputusan 3):
  - Simpan skor panggilan kedua (`score_2pt`) dan `IoU(M1, M_2pt)`.
  - Pertahankan `M1` jika `M_2pt` berubah drastis dari `M1` (`IoU(M1, M_2pt)` kecil) tanpa kenaikan skor yang meyakinkan (`score_2pt - score_m1` kecil/negatif).
- [ ] Uji aturan gabungan pada pasangan contoh **`person` vs `cake`** untuk memastikan kebijakan dapat membedakan *"objek masih kurang lengkap"* dari *"mask pertama sudah benar"*.

### Fase C · Langkah 3: Bekukan Kebijakan & Evaluasi pada 300 Objek Uji (`configs/samples_test.json`)
- [ ] **Bekukan satu kebijakan final** (pemicu, lokasi titik, dan aturan mempertahankan `M1`) sebelum menjalankan split uji.
- [ ] Jalankan evaluasi pada **300 objek uji (`126` citra)** dengan mempertahankan pembanding **`1pt`** dan **`bestmask_2pt`**.
- [ ] Laporkan seluruh metrik wajib:
  - [ ] `mIoU` (keseluruhan dan subset terpicu)
  - [ ] **Proporsi objek dengan IoU turun ≥ `0,10`** (dan kenaikan ≥ `0,10`)
  - [ ] **Biaya decoder per objek** (jumlah panggilan dan latensi decoder terpisah dari *image embedding*)
  - [ ] Pemisahan kolom: **`human_clicks` (`1,00`)**, **`auto_extra_points`**, dan **`decoder_calls`**
- [ ] Hitung **bootstrap per citra** (resample unit `image_id`, mis. 1.000–10.000 iterasi, untuk melaporkan 95% CI karena 1 citra memuat hingga 3 objek).
- [ ] Jalankan uji **variasi titik awal `p1` bergeser dari pusat** (*off-center*, tetap di dalam mask GT) untuk menguji ketahanan terhadap klik manusia yang tidak persis di tengah.

### Fase D · Pengembangan Paper & Eksperimen Generalisasi
- [ ] Susun narasi utama berfokus pada **nilai informasi titik kedua** untuk membedakan *part* vs *whole* (gunakan judul usulan: *"When Is a Second Point Useful? Budgeted Prompt Refinement for SAM 2"*).
- [ ] Tampilkan analisis kualitatif pasangan contoh (seperti `person` dan `cake`) sebelum dan sesudah aturan pemicu + *replacement gate*.
- [ ] Bangun **kurva kualitas (`mIoU` & proporsi turun ≥ `0,10`) vs jumlah panggilan decoder** (memvariasikan ambang pemicu di sepanjang rentang panggilan `1,0`–`2,0`).
- [ ] Uji generalisasi pada **dataset kedua** (di luar COCO `val2017`) dan **ukuran SAM 2 lain** (mis. `sam2_hiera_small` atau `sam2_hiera_base_plus`).
- [ ] Bandingkan secara empiris pada anggaran decoder yang sama dengan metode berbasis ketidaksepakatan: **BALD-SAM** (`https://arxiv.org/abs/2603.10828`).

---

## 5. Pembagian Tugas Tim & Urutan Langkah (11–15 Desember 2026)

Agar ketiga anggota bisa bekerja **paralel tanpa saling menunggu dan minim konflik file di GitHub**, tugas dibagi berdasarkan modul kepemilikan masing-masing:

### Alur Langkah Segera (*Step Selanjutnya*)
1. **Raditya** membuat branch `tahap3-feedback` dari `main` (`da024b9`) dan membagikan pembagian tugas ini.
2. **Hari 1 (11 Des)** berjalan paralel: Raditya menyiapkan metrik/audit & variasi `p1` *off-center*, Gibran meng-upgrade `src/consensus_prompt.py` (3 keputusan + 3 kandidat `p2` + guard `M1`), Sulthon membedah mekanisme `BALD-SAM` (`arXiv:2603.10828`) serta mengaudit 48 objek terpicu dari `results_val.csv`.
3. **Hari 2 (12 Des)** sinkronisasi: jalankan audit validasi (100 objek) di Colab, evaluasi bersama di validasi, lalu **bekukan satu kebijakan final** (pemicu + lokasi titik + aturan mempertahankan `M1`).
4. **Hari 3–4 (13–14 Des)** eksekusi & penulisan: jalankan `samples_test.json` (300 objek + bootstrap per citra + `p1` *off-center*), jalankan kurva budget + pembanding `BALD-SAM` + varian SAM 2 lain/dataset ke-2, lalu integrasi naskah lengkap.
5. **Hari 5 (15 Des < 23.59 WIB)**: QC akhir, clean run notebook, tag commit final, dan unggah PDF + kode.

### Pembagian Per Anggota

| Anggota | Fokus Utama | Tugas Konkret dari Feedback Tahap 2 | File / Output yang Dipegang |
| :--- | :--- | :--- | :--- |
| **Raditya** (`245150207111054`)<br>*Lead Evaluasi, Data & Integrasi* | Protokol uji adil, metrik baru, pembekuan aturan, & integrasi paper | 1. Buat branch `tahap3-feedback` & analisis awal `score_diff` pada `results_val.csv`.<br>2. Tambah fungsi metrik Tahap 3: `drop ≥ 0,10`, pemisahan `human_clicks` vs `auto_extra_points` vs `decoder_calls`, dan **bootstrap per citra** (`image_id`).<br>3. Buat generator **`p1` bergeser dari pusat (*off-center*)** secara deterministik tanpa mengubah `samples_test.json` asli.<br>4. Bersama tim **membekukan kebijakan final** setelah Langkah 1–2 di validasi, mengeksekusi run final `samples_test.json`, serta menulis **Abstrak, Hasil, Kesimpulan, Kontribusi**, dan update `README.md`. | `src/dataset_coco.py` (helper `p1` *off-center*), skrip metrik/bootstrap, `results/test/`, `README.md`, naskah utama |
| **Gibran** (`245150207111008`)<br>*Modul SAM 2 & Eksekusi Colab* | Implementasi 3 keputusan di SAM 2, kurva budget, & generalisasi model | 1. Upgrade `src/consensus_prompt.py` untuk memisahkan 3 keputusan: pemicu gabungan (`IoU` + selisih skor + simpan `area_m1`/`area_m2`), **3 kandidat `p2`** (`bestmask_2pt`, **titik terdalam pada irisan**, dan **titik di wilayah perbedaan** dengan syarat bukti prediksi), serta **guard mempertahankan `M1`** (simpan `score_2pt` & `IoU(M1, M_2pt)`).<br>2. Jalankan audit validasi 100 objek (Langkah 1–2) di Colab.<br>3. Jalankan sweep threshold untuk **kurva kualitas vs panggilan decoder** dan uji **ukuran SAM 2 lain** (`sam2_hiera_small` / `base_plus`) + **dataset kedua** di Colab.<br>4. Pastikan notebook `clean run` dari awal sampai akhir. | `src/consensus_prompt.py`, `notebooks/02_eval_coco_p04.ipynb` (atau notebook Tahap 3), CSV log Colab |
| **Sulthon** (`245150207111103`)<br>*Literatur, Pembanding & Analisis* | Pembanding `BALD-SAM`, diagnostik `person` vs `cake`, & Pembahasan | 1. Pelajari **`BALD-SAM` (`arXiv:2603.10828`)** dan siapkan spesifikasi/kode baseline berbasis ketidaksepakatan pada anggaran decoder yang sama.<br>2. Audit kualitatif & kuantitatif 48 objek terpicu (`results_val.csv`), khusus 6 objek `drop ≥ 0,10` dan pasangan uji **`person` vs `cake`**.<br>3. Pilih **dataset kedua** yang ringan/cepat diunduh di Colab untuk uji generalisasi.<br>4. Buat **panel visual baru** (sebelum vs sesudah kebijakan baru pada `person` & `cake`), plot **kurva budget**, dan tulis **Pendahuluan (re-frame judul baru), Pembahasan, Keterbatasan, & Daftar Pustaka**. | Modul/fungsi baseline `BALD-SAM`, panel visual & grafik kurva, draf Pendahuluan & Pembahasan |

> **Catatan Prioritas Waktu (Deadline 15 Des):** Dahulukan seluruh **Langkah 1–3** (audit validasi → samakan objek terpicu + 3 kandidat `p2` + guard `M1` → freeze untuk 300 objek uji + bootstrap per citra + `p1` *off-center*) sebagai target wajib; selanjutnya eksekusi **kurva budget**, **pembanding BALD-SAM**, **ukuran SAM 2 kedua**, dan **dataset kedua** secara bertahap agar timeline tetap aman.

