# Proyek Klasifikasi Gambar: Animals-10

> ✅ Submission **diterima dengan rating 5/5** — kelas Dicoding *Belajar Fundamental Deep Learning* (Juli 2026)

Submission kelas Dicoding — klasifikasi gambar hewan ke dalam 10 kelas menggunakan
Convolutional Neural Network (CNN) dengan transfer learning MobileNetV2.

## Dataset

[Animals-10](https://www.kaggle.com/datasets/alessiocorrado99/animals10) dari Kaggle:
sekitar 26.000 gambar hewan dengan **resolusi asli yang beragam** (tanpa preprocessing
resolusi), terbagi dalam 10 kelas: butterfly, cat, chicken, cow, dog, elephant, horse,
sheep, spider, dan squirrel.

Untuk menghindari bias kelas mayoritas, diambil sampel acak seimbang **1.400 gambar per
kelas (total 14.000 gambar)** setelah pembersihan berkas korup, lalu dibagi menjadi:

| Subset | Proporsi | Jumlah |
|---|---|---|
| Train | 80% | 11.200 |
| Validation | 10% | 1.400 |
| Test | 10% | 1.400 |

Augmentasi data (flip horizontal, rotasi, zoom, kontras) hanya diterapkan pada train set.

## Arsitektur Model

Model `Sequential` yang memuat layer `Conv2D` dan `MaxPooling2D` sesuai kriteria:

```
Input -> Rescaling([-1,1]) -> MobileNetV2 (pralatih ImageNet)
      -> Conv2D(128, 3x3, ReLU) -> MaxPooling2D(2x2)
      -> Flatten -> Dropout(0.3) -> Dense(128, ReLU) -> Dense(10, Softmax)
```

Training dilakukan dua tahap: *feature extraction* (MobileNetV2 dibekukan) dilanjutkan
*fine-tuning* (sebagian layer atas dibuka dengan learning rate kecil). Callback yang
digunakan: `ModelCheckpoint`, `EarlyStopping`, dan `ReduceLROnPlateau`.

## Hasil

| Set | Akurasi |
|---|---|
| Train | 97,08% |
| Validation | 96,00% |
| Test | 93,86% |

Bukti inferensi menggunakan model TF-Lite tersedia pada bagian akhir notebook.

## Struktur Direktori

```
submission
├── saved_model/        # format SavedModel (deployment server/cloud)
├── tflite/             # model.tflite + label.txt (perangkat mobile/embedded)
├── tfjs_model/         # model.json + shard .bin (browser/JavaScript)
├── notebook.ipynb      # notebook lengkap dengan output
├── notebook.py         # ekspor skrip Python dari notebook
├── README.md
└── requirements.txt
```

## Menjalankan Ulang

```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

Dataset diunduh otomatis melalui `kagglehub` saat notebook dijalankan.
