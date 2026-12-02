# Klasifikasi Kepuasan Penumpang Maskapai Menggunakan Decision Tree

Proyek ini membangun model klasifikasi biner untuk memprediksi kepuasan penumpang maskapai (`satisfied` atau `neutral or dissatisfied`) menggunakan algoritma Decision Tree pada dataset *Airline Passenger Satisfaction*. Seluruh alur pengerjaan disusun di dalam satu notebook berurutan dari persiapan environment, pembersihan data dan eksplorasi pola fitur, perancangan `Pipeline` scikit-learn yang bebas kebocoran data (*anti-data leakage*), pembandingan terhadap model linear (*Logistic Regression*), eksperimen *pre-pruning* dan *post-pruning* (*Cost-Complexity Pruning*), hingga evaluasi akhir dan interpretasi fitur pada *holdout test set*.

## Anggota Kelompok

**Kelas:** S1-IF-12-02

| No | Nama | NIM | Kelas | Peran |
| :-: | :--- | :---: | :---: | :--- |
| 1 | Ryan Saputra | 103112400109 | S1-IF-12-02 | Pipeline, Eksperimen Model, dan Dokumentasi |
| 2 | Muhamad Naufal | 103112400126 | S1-IF-12-02 | Anggota Kelompok |
| 3 | Dwi Rahayu Putra | 103112400094 | S1-IF-12-02 | Anggota Kelompok |
| 4 | Rafael Aditya Nugroho | 103112400110 | S1-IF-12-02 | Anggota Kelompok |

## Deskripsi Dataset

- **Nama Dataset:** Airline Passenger Satisfaction
- **Sumber Kaggle:** [https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction)
- **Tugas Klasifikasi:** Klasifikasi biner dengan target `satisfaction` yang dipetakan menjadi `1` (`satisfied`) dan `0` (`neutral or dissatisfied`).
- **Dimensi Data:** `train.csv` berisi **103.904 baris** (56,67% kelas `0`, 43,33% kelas `1`) dan `test.csv` berisi **25.976 baris** (56,10% kelas `0`, 43,90% kelas `1`).
- **Fitur dan Penanganan Missing Values:** Dari 25 kolom awal, kolom identifier `Unnamed: 0` dan `id` dibuang pada pembersihan data sehingga tersisa **22 fitur aktif** (18 numerik dan 4 kategorikal) serta 1 kolom target. Satu-satunya kolom yang memiliki nilai kosong adalah `Arrival Delay in Minutes` (310 baris pada data latih), dan pengisian nilainya dilakukan menggunakan `SimpleImputer(strategy="median")` di dalam `Pipeline` agar statistik tiap fold validasi maupun data uji tetap terisolasi.

## Struktur Direktori Proyek

```text
case-based-decision-tree/
├── data/
│   ├── raw/
│   │   ├── train.csv
│   │   └── test.csv
│   └── processed/
│       ├── train_clean.csv
│       └── test_clean.csv
├── notebooks/
│   └── 01_decision_tree_cb.ipynb
├── outputs/
│   ├── figures/
│   │   ├── 01_target_distribution.png
│   │   ├── 02_categorical_vs_target.png
│   │   ├── 03_rating_nonlinearity.png
│   │   ├── 04_correlation_heatmap.png
│   │   ├── 05_baseline_comparison.png
│   │   ├── 06_prepruning_depth_curve.png
│   │   ├── 07_ccp_pruning_path.png
│   │   ├── 08_final_test_evaluation.png
│   │   ├── 09_decision_tree_top3.png
│   │   └── 10_feature_importance.png
│   ├── baseline_cv_summary.csv
│   ├── pruning_cv_summary.csv
│   ├── final_test_metrics.csv
│   └── best_dt_pipeline.joblib
├── .gitignore
├── requirements.txt
└── README.md
```

## Panduan Instalasi & Cara Menjalankan

Panduan berikut disiapkan untuk anggota kelompok agar notebook berjalan pada environment dan versi library yang sama persis. Perintah terminal diutamakan untuk **Windows PowerShell** beserta alternatif singkat bagi pengguna macOS/Linux.

### Prasyarat
- **Python 3.10 ke atas** (proyek ini diuji pada Python 3.14.3).
- **Git** untuk menyalin repository.
- **VS Code** atau **Antigravity IDE** dengan ekstensi **Python** dan **Jupyter** terpasang.

### Langkah 1: Clone Repository

```powershell
git clone https://github.com/Rayne-20806/case-based-decision-tree.git
cd case-based-decision-tree
```

### Langkah 2: Buat dan Aktifkan Virtual Environment (`.venv`)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> **Troubleshooting PowerShell:** Jika muncul error `ExecutionPolicy` yang memblokir script aktivasi pada Windows PowerShell, jalankan perintah berikut sekali saja lalu ulangi `.\.venv\Scripts\Activate.ps1`:
>
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

**Alternatif macOS / Linux (`bash` atau `zsh`):**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Langkah 3: Instal Seluruh Library Proyek

Pastikan prompt terminal sudah diawali `(.venv)`, lalu jalankan:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Langkah 4: Daftarkan `.venv` sebagai Kernel Jupyter

```powershell
python -m ipykernel install --user --name=cb-decision-tree --display-name="Python (CB-DecisionTree)"
```

### Langkah 5: Jalankan Notebook

1. Buka folder `case-based-decision-tree` di VS Code atau Antigravity IDE.
2. Buka file `notebooks/01_decision_tree_cb.ipynb`.
3. Klik pemilih kernel di pojok kanan atas notebook, lalu pilih **Python (CB-DecisionTree)**.
4. Klik **Run All** untuk menjalankan Tahap 1 hingga Tahap 7 secara berurutan (dataset `train.csv` dan `test.csv` sudah tersedia di `data/raw/` sehingga tidak perlu mengunduh ulang).

## Ringkasan Metodologi & Hasil Evaluasi

Seluruh eksperimen pemilihan model dilakukan menggunakan **5-Fold Stratified Cross-Validation** (`random_state=42`) pada `X_train` melalui `Pipeline` terisolasi, sementara `X_test` (`25.976` baris) dikunci hingga evaluasi final pada Tahap 7.

### 1. Perbandingan Validasi Silang (5-Fold Stratified CV)

| Model | Train Accuracy | CV Accuracy | Overfit Gap | CV F1-Score | CV ROC-AUC | Depth | Leaves |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Benchmark Linear) | 0.8752 | 0.8751 | 0.0000 | 0.8530 | 0.9267 | N/A | N/A |
| Decision Tree Gini (Full) | 1.0000 | 0.9450 | 0.0550 | 0.9367 | 0.9443 | 38 | 3941 |
| Decision Tree Entropy (Full) | 1.0000 | 0.9470 | 0.0530 | 0.9389 | 0.9462 | 38 | 3594 |
| DT Terbaik Pre-Pruning (`gini`, `max_depth=14`, `min_samples_split=20`, `min_samples_leaf=5`) | 0.9641 | 0.9528 | 0.0112 | 0.9446 | 0.9852 | 14 | 770 |
| **DT Terbaik Post-Pruning CCP (`entropy`, `ccp_alpha=8e-5`)** | **0.9657** | **0.9589** | **0.0068** | **0.9517** | **0.9906** | **23** | **367** |

*Catatan: `N/A` pada kolom `Depth` dan `Leaves` untuk Logistic Regression karena model linear tidak membentuk struktur pohon.*

### 2. Evaluasi Akhir pada Holdout Test Set (`test.csv`)

Model final yang dikunci dari validasi silang adalah **Decision Tree Final (`criterion="entropy"`, `ccp_alpha=8e-5`)** dengan struktur **Depth = 23**, **Leaves = 367**, dan **Total Nodes = 733**.

| Metrik Evaluasi | Nilai |
| :--- | :---: |
| Train Accuracy | 0.9643 |
| CV Accuracy (5-Fold) | 0.9589 |
| **Test Accuracy** | **0.9588** |
| Train-Test Gap | 0.0055 |
| Test Precision | 0.9716 |
| Test Recall | 0.9334 |
| Test F1-Score | 0.9521 |
| Test ROC-AUC | 0.9922 |

**Rincian Confusion Matrix (25.976 Sampel Uji):**

| Kategori | Keterangan | Jumlah | Persentase |
| :--- | :--- | :---: | :---: |
| True Negative (TN) | Aktual `0` (`neutral or dissatisfied`), Prediksi `0` | 14.262 | 54,90% |
| False Positive (FP) | Aktual `0` (`neutral or dissatisfied`), Prediksi `1` | 311 | 1,20% |
| False Negative (FN) | Aktual `1` (`satisfied`), Prediksi `0` | 759 | 2,92% |
| True Positive (TP) | Aktual `1` (`satisfied`), Prediksi `1` | 10.644 | 40,98% |

### Kesimpulan Utama

- **Efektivitas Post-Pruning (CCP):** Decision Tree tanpa pemangkasan tumbuh terlalu dalam hingga 38 level dengan lebih dari 3.500 daun, menghasilkan akurasi latih 1.0000 tetapi *overfit gap* sekitar 5,3% hingga 5,5%. Penerapan *Cost-Complexity Pruning* (`ccp_alpha=8e-5`) memangkas jumlah daun dari 3.594 menjadi 367 (berkurang hampir 90%), menaikkan akurasi CV menjadi 0.9589 (`ROC-AUC 0.9906`), serta menjaga akurasi holdout test konsisten di **0.9588** dengan *Train-Test Gap* hanya **0.0055**.
- **Pola Non-Linear Rating Survei:** Fitur survei berskala 0 hingga 5 memiliki pola kepuasan non-linear karena skor `0` berarti layanan tidak digunakan (*Not Applicable*). Contohnya pada `Inflight wifi service`, tingkat kepuasan mencapai 99,74% pada skor `0`, turun ke 24,87% pada skor `2`, lalu naik kembali ke 99,08% pada skor `5`. Pola non-monotonik ini tidak dapat dipisahkan secara linear oleh *Logistic Regression* (CV Accuracy 0.8751), namun tertangkap baik oleh aturan pemecahan ambang Decision Tree.
- **Fitur Paling Berpengaruh & Kestabilan Pohon:** Tiga fitur dengan kontribusi penurunan *impurity* terbesar pada model final adalah `Online boarding` (34,25%), `Inflight wifi service` (21,40%), dan `Type of Travel_Personal Travel` (14,58%). Pada audit stabilitas menggunakan 8 sampel *bootstrap*, `Online boarding` terpilih secara konsisten sebagai *root node* pada 8 dari 8 model dengan rata-rata `OOB Accuracy` 0.9537 (`std 0.0012`).
- **Feature Importance Bukan Bukti Sebab-Akibat:** Saat dilakukan uji ablasi dengan menghapus `Online boarding` dari `X_train` dan melatih ulang model, performa 5-Fold CV tetap berada di `CV Accuracy 0.9603` (dibandingkan 0.9589 sebelumnya) karena fitur berkorelasi seperti `Inflight wifi service`, `Class_Business`, dan `Inflight entertainment` mengambil alih bobot pemecahan. Temuan ini menegaskan bahwa skor *Feature Importance* menunjukkan daya pisah prediktif bersama fitur penggantinya, bukan kausalitas langsung.

## Daftar Output & Visualisasi

### Visualisasi (`outputs/figures/`)

| File | Keterangan |
| :--- | :--- |
| `01_target_distribution.png` | Distribusi jumlah dan persentase kelas target pada `train_clean.csv`. |
| `02_categorical_vs_target.png` | Perbandingan persentase penumpang puas pada fitur kategorikal. |
| `03_rating_nonlinearity.png` | Pola non-linear kepuasan pada skor rating `0` vs `1` sampai `5`. |
| `04_correlation_heatmap.png` | Heatmap korelasi Pearson antarfitur numerik data latih. |
| `05_baseline_comparison.png` | Perbandingan *Train vs CV Accuracy* dan metrik baseline (*Logistic Regression* vs Decision Tree penuh). |
| `06_prepruning_depth_curve.png` | Kurva validasi `max_depth` beserta pita simpangan baku CV untuk eksperimen *pre-pruning*. |
| `07_ccp_pruning_path.png` | Kurva *Cost-Complexity Pruning* (`ccp_alpha` skala logaritmik vs akurasi dan jumlah daun). |
| `08_final_test_evaluation.png` | *Confusion Matrix* dan kurva *ROC* model final pada *holdout test set*. |
| `09_decision_tree_top3.png` | Visualisasi 3 level teratas struktur Decision Tree final. |
| `10_feature_importance.png` | Peringkat 15 fitur paling berpengaruh berdasarkan penurunan *impurity*. |

### Artefak Data & Model (`outputs/`)

| File | Keterangan |
| :--- | :--- |
| `baseline_cv_summary.csv` | Ringkasan metrik 5-Fold CV untuk tiga model baseline. |
| `pruning_cv_summary.csv` | Tabel perbandingan CV antara Decision Tree penuh, *Pre-Pruning*, dan *Post-Pruning* CCP. |
| `final_test_metrics.csv` | Ringkasan metrik performa akhir model terpilih pada *holdout test set* beserta struktur pohon. |
| `best_dt_pipeline.joblib` | Objek `Pipeline` final (`preprocessor` + `DecisionTreeClassifier` terkunci) siap pakai untuk inferensi. |
