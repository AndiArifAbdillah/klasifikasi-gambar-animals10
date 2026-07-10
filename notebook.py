#!/usr/bin/env python
# coding: utf-8

# # Proyek Klasifikasi Gambar: Animals-10
# - **Nama:** Andi Arif Abdillah
# - **Email:** andiarifabc@gmail.com
# - **ID Dicoding:** andi_arif_abdillah
# 
# Proyek ini membangun model *Convolutional Neural Network* (CNN) untuk mengklasifikasikan
# gambar hewan ke dalam **10 kelas** menggunakan dataset
# [Animals-10](https://www.kaggle.com/datasets/alessiocorrado99/animals10) dari Kaggle
# (sekitar 26.000 gambar dengan resolusi yang beragam). Model dibangun dengan `Sequential`
# yang memuat layer `Conv2D` dan *pooling*, memanfaatkan *transfer learning* MobileNetV2
# (dilanjutkan *fine-tuning*), lalu dikonversi ke format **SavedModel**, **TF-Lite**, dan **TFJS**.

# ## Import Semua Packages/Library yang Digunakan

# In[1]:


import os
import random
import shutil

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import kagglehub

from pathlib import Path
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Rescaling, Conv2D, MaxPooling2D, Flatten, Dropout, Dense
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

# Menetapkan seed agar hasil eksperimen dapat direproduksi
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

print("Versi TensorFlow :", tf.__version__)
print("Versi NumPy      :", np.__version__)


# ## Data Preparation
# 
# ### Data Loading
# 
# Dataset yang digunakan adalah **Animals-10** yang berisi sekitar 26.000 gambar hewan dari 10 kelas:
# anjing, kuda, gajah, kupu-kupu, ayam, kucing, sapi, domba, laba-laba, dan tupai.
# Gambar-gambar pada dataset ini memiliki **resolusi asli yang tidak seragam** dan dikumpulkan
# dari Google Images, sehingga cukup menantang serta merepresentasikan kondisi data di dunia nyata.
# Nama folder asli dataset berbahasa Italia sehingga perlu dipetakan ke bahasa Inggris.

# In[2]:


# Mengunduh dataset Animals-10 dari Kaggle (otomatis memakai cache bila sudah pernah diunduh)
dataset_path = kagglehub.dataset_download("alessiocorrado99/animals10")
RAW_DIR = Path(dataset_path) / "raw-img"
print("Lokasi dataset:", RAW_DIR)

# Pemetaan nama folder (bahasa Italia) ke nama kelas (bahasa Inggris)
translate = {
    "cane": "dog", "cavallo": "horse", "elefante": "elephant",
    "farfalla": "butterfly", "gallina": "chicken", "gatto": "cat",
    "mucca": "cow", "pecora": "sheep", "ragno": "spider", "scoiattolo": "squirrel",
}

jumlah_per_kelas = {
    kelas: len(os.listdir(RAW_DIR / folder)) for folder, kelas in translate.items()
}

for kelas, jumlah in sorted(jumlah_per_kelas.items()):
    print(f"{kelas:<10}: {jumlah} gambar")
print(f"\nTotal gambar : {sum(jumlah_per_kelas.values())}")
print(f"Jumlah kelas : {len(jumlah_per_kelas)}")


# In[3]:


# Memeriksa keragaman resolusi gambar (menggunakan sampel 200 gambar per kelas agar cepat)
resolusi_unik = set()
for folder in translate:
    folder_path = RAW_DIR / folder
    for nama in sorted(os.listdir(folder_path))[:200]:
        with Image.open(folder_path / nama) as img:
            resolusi_unik.add(img.size)

print(f"Jumlah resolusi unik dari sampel yang diperiksa: {len(resolusi_unik)}")
print("Contoh 10 resolusi (lebar x tinggi):", sorted(resolusi_unik)[:10])


# In[4]:


# Menampilkan satu contoh gambar dari tiap kelas
fig, axes = plt.subplots(2, 5, figsize=(15, 6))
for ax, (folder, kelas) in zip(axes.flat, sorted(translate.items(), key=lambda x: x[1])):
    folder_path = RAW_DIR / folder
    contoh = sorted(os.listdir(folder_path))[0]
    with Image.open(folder_path / contoh) as img:
        ax.imshow(img)
        ax.set_title(f"{kelas} {img.size}")
    ax.axis("off")
plt.suptitle("Contoh Gambar Tiap Kelas (dengan resolusi aslinya)", fontsize=14)
plt.tight_layout()
plt.show()


# ### Data Preprocessing
# 
# Jumlah gambar antarkelas tidak seimbang (1.446 hingga 4.863 gambar per kelas). Agar model
# tidak bias terhadap kelas mayoritas, diambil sampel acak **1.400 gambar per kelas**
# (total **14.000 gambar**, masih di atas 10.000). Pada tahap ini juga dilakukan pembersihan
# data: hanya berkas `.jpg/.jpeg/.png` yang valid (tidak korup) yang digunakan.

# In[5]:


EKSTENSI_VALID = {".jpg", ".jpeg", ".png"}
GAMBAR_PER_KELAS = 1400  # menyeimbangkan kelas sekaligus menjaga total tetap > 10.000 gambar

def ambil_sampel_valid(folder_path, jumlah, rng):
    """Mengambil sampel acak berkas gambar yang valid (bisa dibuka dan tidak korup)."""
    kandidat = [folder_path / nama for nama in sorted(os.listdir(folder_path))
                if Path(nama).suffix.lower() in EKSTENSI_VALID]
    rng.shuffle(kandidat)

    terpilih = []
    for path in kandidat:
        try:
            with Image.open(path) as img:
                img.verify()  # memastikan berkas gambar tidak korup
            terpilih.append(path)
        except Exception:
            continue  # lewati gambar yang rusak
        if len(terpilih) == jumlah:
            break
    return terpilih

rng = random.Random(SEED)
sampel_per_kelas = {
    kelas: ambil_sampel_valid(RAW_DIR / folder, GAMBAR_PER_KELAS, rng)
    for folder, kelas in translate.items()
}

for kelas in sorted(sampel_per_kelas):
    print(f"{kelas:<10}: {len(sampel_per_kelas[kelas])} gambar terpilih")


# #### Split Dataset
# 
# Dataset dibagi menjadi tiga bagian dengan proporsi **80% train, 10% validation, 10% test**.
# Pembagian dilakukan per kelas (stratified) agar komposisi tiap kelas tetap seimbang
# di ketiga subset.

# In[6]:


BASE_DIR = Path("dataset")
if BASE_DIR.exists():
    shutil.rmtree(BASE_DIR)  # memastikan pembagian dataset selalu dibuat ulang dari awal

for kelas, berkas in sampel_per_kelas.items():
    # 80% train, sisanya dibagi dua menjadi 10% validation dan 10% test
    train_files, sisa = train_test_split(berkas, train_size=0.8, random_state=SEED)
    val_files, test_files = train_test_split(sisa, train_size=0.5, random_state=SEED)

    for subset, files in (("train", train_files), ("val", val_files), ("test", test_files)):
        tujuan = BASE_DIR / subset / kelas
        tujuan.mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copy2(f, tujuan / f.name)

for subset in ("train", "val", "test"):
    total = sum(len(files) for _, _, files in os.walk(BASE_DIR / subset))
    print(f"{subset:<6}: {total} gambar")


# In[7]:


IMG_SIZE = (160, 160)
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE

train_ds_raw = keras.utils.image_dataset_from_directory(
    str(BASE_DIR / "train"), image_size=IMG_SIZE, batch_size=BATCH_SIZE,
    shuffle=True, seed=SEED,
)
val_ds = keras.utils.image_dataset_from_directory(
    str(BASE_DIR / "val"), image_size=IMG_SIZE, batch_size=BATCH_SIZE, shuffle=False,
)
test_ds = keras.utils.image_dataset_from_directory(
    str(BASE_DIR / "test"), image_size=IMG_SIZE, batch_size=BATCH_SIZE, shuffle=False,
)

class_names = train_ds_raw.class_names
print("Daftar kelas:", class_names)


# In[8]:


# Augmentasi data HANYA diterapkan pada data training,
# sehingga data validation dan test tetap murni sebagai acuan evaluasi.
augmentasi = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.15),
    layers.RandomContrast(0.15),
], name="augmentasi_data")

train_ds = (
    train_ds_raw
    .map(lambda x, y: (augmentasi(x, training=True), y), num_parallel_calls=AUTOTUNE)
    .prefetch(AUTOTUNE)
)
val_ds_pf = val_ds.prefetch(AUTOTUNE)
test_ds_pf = test_ds.prefetch(AUTOTUNE)

# Visualisasi hasil augmentasi pada satu gambar training
for images, _ in train_ds_raw.take(1):
    fig, axes = plt.subplots(1, 5, figsize=(15, 3))
    axes[0].imshow(images[0].numpy().astype("uint8"))
    axes[0].set_title("Asli")
    axes[0].axis("off")
    for i, ax in enumerate(axes[1:], start=1):
        hasil = augmentasi(images[:1], training=True)
        ax.imshow(hasil[0].numpy().astype("uint8"))
        ax.set_title(f"Augmentasi {i}")
        ax.axis("off")
    plt.tight_layout()
    plt.show()


# ## Modelling
# 
# Model dibangun menggunakan **`Sequential`** dan memuat layer **`Conv2D`** serta
# **`MaxPooling2D`** sesuai kriteria. Untuk mencapai akurasi tinggi, digunakan
# *transfer learning*: **MobileNetV2** (pralatih pada ImageNet, dibekukan) berperan sebagai
# ekstraktor fitur, kemudian fitur tersebut diproses lanjut oleh blok Conv2D + MaxPooling2D
# dan ditutup lapisan *fully-connected*. Layer `Rescaling` di awal menormalkan piksel ke
# rentang [-1, 1] sesuai kebutuhan MobileNetV2, sehingga model yang diekspor dapat langsung
# menerima gambar mentah (0-255).

# In[9]:


base_model = keras.applications.MobileNetV2(
    input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet",
)
base_model.trainable = False  # membekukan bobot pralatih ImageNet

model = Sequential([
    Input(shape=IMG_SIZE + (3,)),
    Rescaling(1.0 / 127.5, offset=-1.0),                       # normalisasi piksel ke [-1, 1]
    base_model,                                                # ekstraktor fitur MobileNetV2
    Conv2D(128, (3, 3), padding="same", activation="relu"),   # layer Conv2D
    MaxPooling2D((2, 2)),                                      # layer pooling
    Flatten(),
    Dropout(0.3),
    Dense(128, activation="relu"),
    Dense(len(class_names), activation="softmax"),
], name="klasifikasi_animals10")

model.summary()


# In[10]:


model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

# Callback: menyimpan model terbaik, menghentikan training lebih awal,
# dan menurunkan learning rate saat val_loss stagnan
callbacks = [
    ModelCheckpoint("model_terbaik.keras", monitor="val_accuracy",
                    save_best_only=True, verbose=1),
    EarlyStopping(monitor="val_accuracy", patience=3,
                  restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2,
                      min_lr=1e-6, verbose=1),
]


# In[11]:


EPOCHS = 15
history = model.fit(
    train_ds,
    validation_data=val_ds_pf,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=2,
)


# ### Fine-Tuning
# 
# Setelah tahap *feature extraction*, dilakukan **fine-tuning**: sebagian layer teratas
# MobileNetV2 dibuka (*unfreeze*) dan dilatih ulang dengan *learning rate* yang sangat kecil
# agar fitur pralatih ImageNet beradaptasi dengan karakteristik dataset Animals-10.
# Seluruh layer `BatchNormalization` tetap dibekukan agar statistik normalisasi pralatih
# tidak rusak. Callback yang sama tetap digunakan sehingga `ModelCheckpoint` menyimpan
# model terbaik dari keseluruhan proses training.

# In[12]:


# Membuka sebagian layer teratas MobileNetV2 untuk fine-tuning
base_model.trainable = True
for layer in base_model.layers[:100]:
    layer.trainable = False  # 100 layer pertama tetap dibekukan
for layer in base_model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False  # BatchNorm selalu dibekukan agar training stabil

# Kompilasi ulang dengan learning rate kecil agar bobot pralatih tidak rusak
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

EPOCHS_FINE_TUNE = 10
history_ft = model.fit(
    train_ds,
    validation_data=val_ds_pf,
    epochs=EPOCHS_FINE_TUNE,
    callbacks=callbacks,
    verbose=2,
)


# ## Evaluasi dan Visualisasi
# 
# Bagian ini memvisualisasikan perkembangan akurasi dan loss selama training, kemudian
# mengevaluasi model pada train set, validation set, dan test set.

# In[13]:


# Menggabungkan riwayat training dari fase feature extraction dan fine-tuning
acc = history.history["accuracy"] + history_ft.history["accuracy"]
val_acc = history.history["val_accuracy"] + history_ft.history["val_accuracy"]
loss = history.history["loss"] + history_ft.history["loss"]
val_loss = history.history["val_loss"] + history_ft.history["val_loss"]
awal_ft = len(history.history["accuracy"])  # epoch awal fase fine-tuning
epochs_range = range(1, len(acc) + 1)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(epochs_range, acc, "o-", label="Akurasi Training")
ax1.plot(epochs_range, val_acc, "s-", label="Akurasi Validation")
ax1.axvline(awal_ft + 0.5, color="gray", linestyle="--", label="Mulai Fine-Tuning")
ax1.set_title("Akurasi Model")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Akurasi")
ax1.legend()
ax1.grid(alpha=0.3)

ax2.plot(epochs_range, loss, "o-", label="Loss Training")
ax2.plot(epochs_range, val_loss, "s-", label="Loss Validation")
ax2.axvline(awal_ft + 0.5, color="gray", linestyle="--", label="Mulai Fine-Tuning")
ax2.set_title("Loss Model")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Loss")
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.show()


# In[14]:


# Memuat kembali model terbaik yang disimpan ModelCheckpoint selama training
model = keras.models.load_model("model_terbaik.keras")

# Akurasi train set dievaluasi tanpa augmentasi agar mencerminkan performa sesungguhnya
train_eval_ds = keras.utils.image_dataset_from_directory(
    str(BASE_DIR / "train"), image_size=IMG_SIZE, batch_size=BATCH_SIZE, shuffle=False,
).prefetch(AUTOTUNE)

train_loss, train_acc = model.evaluate(train_eval_ds, verbose=0)
val_loss_akhir, val_acc_akhir = model.evaluate(val_ds_pf, verbose=0)
test_loss, test_acc = model.evaluate(test_ds_pf, verbose=0)

print(f"Akurasi Train      : {train_acc:.4f} ({train_acc * 100:.2f}%)")
print(f"Akurasi Validation : {val_acc_akhir:.4f} ({val_acc_akhir * 100:.2f}%)")
print(f"Akurasi Test       : {test_acc:.4f} ({test_acc * 100:.2f}%)")


# In[15]:


# Analisis performa per kelas pada test set
y_true = np.concatenate([label.numpy() for _, label in test_ds], axis=0)
y_pred = np.argmax(model.predict(test_ds_pf, verbose=0), axis=1)

print(classification_report(y_true, y_pred, target_names=class_names))

fig, ax = plt.subplots(figsize=(9, 8))
disp = ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred), display_labels=class_names)
disp.plot(ax=ax, xticks_rotation=45, colorbar=False, cmap="Blues")
ax.set_title("Confusion Matrix - Test Set")
plt.tight_layout()
plt.show()


# ## Konversi Model
# 
# Model disimpan ke dalam tiga format sesuai kriteria:
# 1. **SavedModel** - format standar TensorFlow untuk deployment di server/cloud,
# 2. **TF-Lite** - format ringan untuk perangkat mobile dan embedded (disertai `label.txt`),
# 3. **TFJS** - format untuk TensorFlow.js agar model dapat dijalankan di browser.

# In[16]:


SUBMISSION_DIR = Path("submission")

# 1. SavedModel
saved_model_dir = SUBMISSION_DIR / "saved_model"
model.export(str(saved_model_dir), verbose=False)
print("Isi saved_model:", sorted(os.listdir(saved_model_dir)))


# In[17]:


# 2. TF-Lite
converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
tflite_model = converter.convert()

tflite_dir = SUBMISSION_DIR / "tflite"
tflite_dir.mkdir(parents=True, exist_ok=True)
(tflite_dir / "model.tflite").write_bytes(tflite_model)
(tflite_dir / "label.txt").write_text("\n".join(class_names))

print("Isi tflite:", sorted(os.listdir(tflite_dir)))
print("Isi label.txt:", class_names)


# In[18]:


# 3. TensorFlow.js
import tensorflowjs as tfjs

tfjs_dir = SUBMISSION_DIR / "tfjs_model"
tfjs.converters.convert_tf_saved_model(str(saved_model_dir), str(tfjs_dir))
print("Isi tfjs_model:", sorted(os.listdir(tfjs_dir)))


# ## Inference (Optional)
# 
# Sebagai bukti bahwa model hasil konversi dapat digunakan, dilakukan inferensi menggunakan
# **model TF-Lite** terhadap beberapa gambar acak dari test set. Label pada `label.txt`
# digunakan untuk menerjemahkan indeks prediksi menjadi nama kelas.

# In[19]:


# Memuat model TF-Lite beserta labelnya
interpreter = tf.lite.Interpreter(model_path=str(tflite_dir / "model.tflite"))
interpreter.allocate_tensors()
input_detail = interpreter.get_input_details()[0]
output_detail = interpreter.get_output_details()[0]
label_tflite = (tflite_dir / "label.txt").read_text().splitlines()

def prediksi_tflite(path_gambar):
    """Melakukan inferensi satu gambar menggunakan interpreter TF-Lite."""
    img = keras.utils.load_img(path_gambar, target_size=IMG_SIZE)
    x = keras.utils.img_to_array(img)[np.newaxis, ...].astype(np.float32)
    interpreter.set_tensor(input_detail["index"], x)
    interpreter.invoke()
    prob = interpreter.get_tensor(output_detail["index"])[0]
    return label_tflite[int(np.argmax(prob))], float(np.max(prob))

# Mengambil 8 gambar acak dari test set sebagai sampel inferensi
rng_inferensi = random.Random(SEED)
sampel_uji = []
for kelas in rng_inferensi.sample(class_names, 8):
    folder = BASE_DIR / "test" / kelas
    sampel_uji.append((folder / rng_inferensi.choice(sorted(os.listdir(folder))), kelas))

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for ax, (path_gambar, label_asli) in zip(axes.flat, sampel_uji):
    prediksi, keyakinan = prediksi_tflite(path_gambar)
    with Image.open(path_gambar) as img:
        ax.imshow(img)
    warna = "green" if prediksi == label_asli else "red"
    ax.set_title(f"Asli: {label_asli}\nPrediksi: {prediksi} ({keyakinan:.1%})", color=warna)
    ax.axis("off")
plt.suptitle("Hasil Inferensi Model TF-Lite pada Test Set", fontsize=14)
plt.tight_layout()
plt.show()

