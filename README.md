# Klasifikasi Kecocokan Kulit Sensitif pada Kosmetik Menggunakan Graph Convolutional Network (GCN)

Repositori ini berisi eksperimen klasifikasi kecocokan produk kosmetik untuk kulit sensitif (`Sensitive`: `0` / `1`) berbasis komposisi bahan (INCI) menggunakan **Graph Convolutional Network (GCN)** pada PyTorch, lengkap dengan pembersihan teks komposisi, pembangunan graf berbobot *cosine similarity*, validasi anti-kebocoran data, ablasi fitur, analisis node terisolasi, serta studi ruang desain.

## Struktur Repositori

- `cosmetics.csv` — Dataset mentah produk kosmetik (1.472 baris awal).
- `Kelompok7_Project_UAS.ipynb` — Notebook awal proyek UAS.
- `revisi_graf_tanpa_skip_connection.ipynb` — Variasi eksperimen graf tanpa *skip connection*.

## Ringkasan Alur & Metodologi

1. **Pembersihan & Normalisasi INCI**
   - Menghapus teks non-komposisi, catatan kaki, *boilerplate*, serta kode pewarna CI (dengan opsi mempertahankan `CI 77891` → `titanium dioxide` dan `CI 77947` → `zinc oxide` melalui `MAP_CI_UV=True`).
   - Normalisasi sinonim, nama Latin tanaman ke nama umum, pembersihan isi tanda kurung setelah normalisasi, serta penghapusan pewarna FD&C dan duplikat per produk.
   - Menyaring produk dengan minimal `MIN_TOKENS = 4` bahan (`1.472` baris → `1.255` baris bersih; `kelas_1 = 671`, `kelas_0 = 584`, baseline mayoritas `0.5347`).
2. **Fitur & Graf Berbobot Cosine**
   - Fitur utama: `TF-IDF (min_df=10, max_df=0.75)` yang di-fit **hanya pada `train` tiap fold** (bersama fitur kategori `Label` via `add_cat`, tanpa memakai `Price` sebagai fitur model).
   - Ambang *cosine similarity* yang diuji: `tau = 0.15, 0.2, 0.3, 0.4, 0.5` serta kontrol tanpa edge (MLP).
   - Normalisasi adjacency simetris dengan *self-loop*: $\hat{A} = \tilde{D}^{-1/2}(A + I)\tilde{D}^{-1/2}$.
3. **Evaluasi Anti-Kebocoran Data**
   - Pengelompokan produk dengan komposisi identik (`group`) agar tidak terbelah antar *split*.
   - **Repeated StratifiedGroupKFold** (`repeats=3` × `5` fold = 15 *run*, rata-rata `train/val/test` = `837/167/251` node).
   - Kebijakan konflik label utama: `conflict="keep"` (dengan analisis sensitivitas `conflict="majority"`).
4. **Arsitektur `SkinGCN`**
   - Pra-proses (`Linear` → `BatchNorm1d` → `ReLU` → `Dropout`) → 2 lapis `GCNLayer` (inisialisasi Glorot/Xavier) dengan *skip connection* dari pra-proses → MLP (`32` → `n_class`).
   - Pelatihan *full-batch* dengan Adam, `CrossEntropyLoss`, dan *early stopping* berdasarkan F1 *macro* validasi.
5. **Baseline, Ablasi & Analisis Tambahan**
   - Pembanding: `Majority`, `LogReg`, `RandomForest`, dan `GCN tanpa edge (MLP)`.
   - Ablasi fitur: `Multi-Hot (min_df=5)`, `TF-IDF (min_df=5)`, dan `TF-IDF (min_df=10, max_df=0.75)`.
   - Analisis node terisolasi (komposisi label & akurasi terisolasi vs terhubung), visualisasi komunitas Louvain, uji Wilcoxon berpasangan, serta studi ruang desain & kemiripan *task* (Kendall $\tau$).

## Cara Menjalankan

1. Buka `graf_revisi_kategori.ipynb` di Google Colab (atau Jupyter dengan GPU/CPU PyTorch).
2. Pastikan `cosmetics.csv` berada di direktori kerja (atau unggah saat sel *Import Dataset* diminta).
3. Sesuaikan konfigurasi pada bagian **Konfigurasi** bila perlu:
   - Uji cepat: `repeats=1`, `epochs=60`, `no_tune=True`.
   - Eksperimen penuh: `repeats=3`, `epochs=300`, `patience=50`, `no_tune=False`.
4. Jalankan sel secara berurutan. Hasil cache (`.jsonl`), metrik (`.csv`), dan grafik (`.png`) disimpan ke folder `args.out` (default: `hasil_kategori_v2/`).
