"""
AgroGuard - Pipeline Ekstraksi Fitur (HSV + GLCM) & Klasifikasi SVM-RBF
untuk Klasifikasi Penyakit Daun Cabai

Alur:
  1. Load dataset dari folder per-kelas
  2. Segmentasi daun (pisahkan daun dari background) berbasis HSV + morfologi
  3. Ekstraksi fitur warna (HSV: mean, std, histogram) & tekstur (GLCM)
  4. Split data (stratified) SEBELUM augmentasi -> augmentasi hanya di training set
  5. Augmentasi kelas minoritas pada data training saja (hindari data leakage)
  6. Standardisasi fitur + GridSearchCV untuk tuning SVM-RBF
  7. Evaluasi di test set asli (tanpa augmentasi) + simpan model

Catatan penting:
  - Augmentasi HANYA diterapkan ke training set. Kalau augmentasi dilakukan
    sebelum split, potongan augmentasi dari 1 gambar asli bisa "bocor" ke
    test set (data leakage) dan akurasi jadi bias/terlalu optimis.
  - class_weight='balanced' tetap dipasang sebagai pengaman kedua meskipun
    sudah diaugmentasi, karena augmentasi belum tentu menyamakan jumlah
    sampel per kelas secara sempurna.
"""

import os
import glob
import json
import joblib
import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use("Agg")  # aman untuk dijalankan headless/tanpa GUI
import matplotlib.pyplot as plt
import seaborn as sns

from skimage.feature import graycomatrix, graycoprops
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (
    train_test_split, GridSearchCV, StratifiedKFold, StratifiedGroupKFold
)
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# ============================================================
# 1. KONFIGURASI
# ============================================================

# Ganti path ini sesuai lokasi datasetmu. Untuk Windows, WAJIB pakai
# raw string (prefix r"...") supaya backslash tidak dianggap escape character.
DATASET_DIR = r"Z:\KULIAH\TUGAS AKHIR\test_model-SVM\Chili Leaf Disease Original Dataset"

IMG_SIZE = (256, 256)          # ukuran resize seragam
RANDOM_STATE = 42
TEST_SIZE = 0.2
GLCM_LEVELS = 64                # 64 level cukup representatif & jauh lebih cepat dari 256
GLCM_DISTANCES = [1]
GLCM_ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

PHOTO_GROUPS_CSV = "photo_groups.csv"  # dihasilkan oleh build_photo_groups.py

OUTPUT_DIR = "output_agroguard"
os.makedirs(OUTPUT_DIR, exist_ok=True)

np.random.seed(RANDOM_STATE)


# ============================================================
# 2. SEGMENTASI DAUN (pisahkan daun dari background)
# ============================================================

def segment_leaf(img_bgr):
    """
    Memisahkan area daun dari background (tanah, daun lain, dsb.)
    menggunakan thresholding warna di ruang HSV + operasi morfologi.

    Return:
        masked_bgr : citra BGR dengan background di-hitamkan
        mask       : mask biner (255 = daun, 0 = background)
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # Rentang warna daun cabai: hijau sampai kuning (termasuk yang menguning
    # karena penyakit / curl virus). Hue OpenCV 0-179.
    lower = np.array([15, 30, 30])
    upper = np.array([100, 255, 255])
    mask = cv2.inRange(hsv, lower, upper)

    # Bersihkan noise kecil & tutup lubang kecil di dalam mask
    kernel = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Ambil hanya kontur terbesar (asumsi: objek daun utama)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        clean_mask = np.zeros_like(mask)
        cv2.drawContours(clean_mask, [largest], -1, 255, thickness=cv2.FILLED)
        mask = clean_mask
    else:
        # fallback: kalau segmentasi gagal total, pakai seluruh gambar
        # supaya pipeline tidak crash (lebih baik fitur kurang akurat
        # daripada kehilangan data)
        mask = np.full(mask.shape, 255, dtype=np.uint8)

    masked_bgr = cv2.bitwise_and(img_bgr, img_bgr, mask=mask)
    return masked_bgr, mask


# ============================================================
# 3. EKSTRAKSI FITUR HSV (dihitung HANYA pada piksel daun, pakai mask)
# ============================================================

def extract_hsv_features(img_bgr, mask):
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(img_hsv)

    # mean/std HANYA dihitung dari piksel daun (mask=255), bukan seluruh gambar
    features = {
        "hsv_mean_h": float(cv2.mean(h, mask=mask)[0]),
        "hsv_mean_s": float(cv2.mean(s, mask=mask)[0]),
        "hsv_mean_v": float(cv2.mean(v, mask=mask)[0]),
    }
    for name, ch in zip(("h", "s", "v"), (h, s, v)):
        pixels = ch[mask == 255]
        features[f"hsv_std_{name}"] = float(np.std(pixels)) if pixels.size > 0 else 0.0

    # histogram 8 bin per channel, HANYA dari piksel daun (pakai mask di calcHist)
    ranges = {"h": [0, 180], "s": [0, 256], "v": [0, 256]}
    channel_idx = {"h": 0, "s": 1, "v": 2}
    for name in ("h", "s", "v"):
        hist = cv2.calcHist([img_hsv], [channel_idx[name]], mask, [8], ranges[name]).flatten()
        hist = hist / (hist.sum() + 1e-7)
        for idx, val in enumerate(hist):
            features[f"hsv_hist_{name}_{idx}"] = float(val)

    return features


# ============================================================
# 4. EKSTRAKSI FITUR GLCM (pada citra yang sudah tersegmentasi)
# ============================================================

def extract_glcm_features(img_bgr, distances=GLCM_DISTANCES, angles=GLCM_ANGLES,
                           levels=GLCM_LEVELS):
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Kuantisasi ke jumlah level yang lebih kecil (mis. 64) supaya GLCM
    # jauh lebih cepat dihitung dan matriks tidak terlalu sparse,
    # tanpa kehilangan informasi tekstur yang berarti.
    img_quant = (img_gray.astype(np.float64) / 256.0 * levels).astype(np.uint8)
    img_quant = np.clip(img_quant, 0, levels - 1)

    glcm = graycomatrix(img_quant, distances=distances, angles=angles,
                         levels=levels, symmetric=True, normed=True)

    properties = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
    features = {}
    for prop in properties:
        val = graycoprops(glcm, prop)
        features[f"glcm_{prop}_mean"] = float(np.mean(val))
        features[f"glcm_{prop}_std"] = float(np.std(val))  # variasi antar sudut = info anisotropi tekstur
    return features


def extract_all_features(img_bgr):
    img_bgr = cv2.resize(img_bgr, IMG_SIZE)
    img_bgr = cv2.GaussianBlur(img_bgr, (3, 3), 0)  # reduksi noise ringan
    masked_bgr, mask = segment_leaf(img_bgr)
    hsv_feat = extract_hsv_features(img_bgr, mask)
    glcm_feat = extract_glcm_features(masked_bgr)
    return {**hsv_feat, **glcm_feat}


# ============================================================
# 5. AUGMENTASI (hanya dipakai pada training set, kelas minoritas)
# ============================================================

def augment_image(img_bgr):
    """Menghasilkan satu variasi augmentasi acak dari sebuah gambar."""
    out = img_bgr.copy()

    # flip horizontal (50% chance)
    if np.random.rand() < 0.5:
        out = cv2.flip(out, 1)

    # rotasi kecil (-20 s/d 20 derajat) supaya tidak merusak bentuk daun
    angle = np.random.uniform(-20, 20)
    h, w = out.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    out = cv2.warpAffine(out, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    # perubahan brightness/contrast ringan (mensimulasikan variasi cahaya lapangan)
    alpha = np.random.uniform(0.85, 1.15)  # contrast
    beta = np.random.uniform(-15, 15)      # brightness
    out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    return out


def build_balanced_filelist(train_paths, train_labels, target_count=None):
    """
    Menyeimbangkan jumlah sampel per kelas pada training set dengan
    menambahkan augmentasi HANYA untuk kelas yang jumlahnya di bawah target.
    Mengembalikan list of (path_or_None, label, augment_flag).
    Jika augment_flag True, path_or_None berisi path sumber untuk diaugmentasi.
    """
    df = pd.DataFrame({"path": train_paths, "label": train_labels})
    counts = df["label"].value_counts()
    if target_count is None:
        target_count = counts.max()  # samakan semua kelas ke jumlah kelas terbanyak

    entries = [(p, l, False) for p, l in zip(train_paths, train_labels)]

    for label, cnt in counts.items():
        needed = target_count - cnt
        if needed <= 0:
            continue
        source_paths = df[df["label"] == label]["path"].tolist()
        for i in range(needed):
            src = source_paths[i % len(source_paths)]
            entries.append((src, label, True))

    return entries


# ============================================================
# 6. PROSES DATASET -> DATAFRAME FITUR
# ============================================================

def load_dataset_paths(dataset_path):
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"Folder dataset '{dataset_path}' tidak ditemukan. "
            f"Cek kembali path DATASET_DIR."
        )

    class_names = sorted([
        d for d in os.listdir(dataset_path)
        if os.path.isdir(os.path.join(dataset_path, d))
    ])
    if not class_names:
        raise ValueError(f"Tidak ada subfolder kelas ditemukan di '{dataset_path}'.")

    print(f"[INFO] Ditemukan {len(class_names)} kelas: {class_names}")

    all_paths, all_labels = [], []
    for label in class_names:
        class_dir = os.path.join(dataset_path, label)
        paths = [
            os.path.join(class_dir, f) for f in os.listdir(class_dir)
            if f.lower().endswith(VALID_EXT)
        ]
        print(f"  - {label}: {len(paths)} gambar")
        all_paths.extend(paths)
        all_labels.extend([label] * len(paths))

    return all_paths, all_labels, class_names


def load_groups_or_fallback(all_paths, all_labels):
    """
    Kalau photo_groups.csv ada (hasil build_photo_groups.py), pakai
    group-aware split supaya foto burst yang mirip tidak pernah terpecah
    antara train/test. Kalau belum ada, fallback ke stratified split biasa
    TAPI beri peringatan keras karena berisiko data leakage.
    """
    if os.path.exists(PHOTO_GROUPS_CSV):
        df_groups = pd.DataFrame({"filepath": all_paths, "label": all_labels})
        groups_lookup = pd.read_csv(PHOTO_GROUPS_CSV)
        merged = df_groups.merge(groups_lookup[["filepath", "group_id"]],
                                  on="filepath", how="left")
        n_missing = merged["group_id"].isna().sum()
        if n_missing > 0:
            print(f"[WARNING] {n_missing} gambar tidak ditemukan di {PHOTO_GROUPS_CSV}, "
                  f"diberi group_id unik masing-masing (dianggap tidak berkerabat).")
            missing_mask = merged["group_id"].isna()
            merged.loc[missing_mask, "group_id"] = [
                f"__nogroup_{i}" for i in range(n_missing)
            ]
        print(f"[INFO] Memakai GROUP-AWARE split dari '{PHOTO_GROUPS_CSV}' "
              f"({merged['group_id'].nunique()} grup unik).")
        return merged["group_id"].values
    else:
        print(f"[PERINGATAN] '{PHOTO_GROUPS_CSV}' tidak ditemukan!")
        print("  Split akan pakai stratified split BIASA (per file, bukan per grup).")
        print("  Ini BERISIKO DATA LEAKAGE kalau datasetmu punya foto burst/berurutan")
        print("  dari objek fisik yang sama. Sangat disarankan jalankan dulu:")
        print("    python build_photo_groups.py")
        print("  sebelum training, supaya split lebih valid secara ilmiah.\n")
        return None


def extract_features_from_entries(entries, desc=""):
    """
    entries: list of (path, label, augment_flag)
    """
    rows = []
    n = len(entries)
    skipped = 0
    for i, (path, label, do_aug) in enumerate(entries, start=1):
        img = cv2.imread(path)

        # PENTING: cek None SEBELUM operasi apa pun (bug di kode awal:
        # resize dipanggil sebelum cek None -> crash kalau file corrupt)
        if img is None:
            skipped += 1
            continue

        if do_aug:
            img = augment_image(img)

        try:
            feat = extract_all_features(img)
        except Exception as e:
            print(f"    [WARNING] Gagal ekstrak fitur dari '{path}': {e}")
            skipped += 1
            continue

        feat["filepath"] = path
        feat["label"] = label
        feat["is_augmented"] = do_aug
        rows.append(feat)

        if i % 50 == 0 or i == n:
            print(f"  [{desc}] {i}/{n} diproses...", end="\r")

    print()
    if skipped > 0:
        print(f"  [INFO] {skipped} file dilewati (corrupt/gagal dibaca/gagal diekstrak).")
    return pd.DataFrame(rows)


# ============================================================
# 7. MAIN PIPELINE
# ============================================================

def main():
    print("=" * 60)
    print("AGROGUARD - PIPELINE EKSTRAKSI FITUR & TRAINING SVM")
    print("=" * 60)

    # --- Load daftar path gambar (belum ekstraksi fitur) ---
    all_paths, all_labels, class_names = load_dataset_paths(DATASET_DIR)

    # --- Cek apakah ada pengelompokan foto burst (photo_groups.csv) ---
    groups = load_groups_or_fallback(all_paths, all_labels)

    # --- Split SEBELUM augmentasi & ekstraksi fitur (hindari data leakage) ---
    all_paths_arr = np.array(all_paths)
    all_labels_arr = np.array(all_labels)

    if groups is not None:
        # Group-aware split: satu grup foto (burst) tidak pernah terpecah
        # antara train dan test.
        sgkf = StratifiedGroupKFold(n_splits=int(round(1 / TEST_SIZE)),
                                     shuffle=True, random_state=RANDOM_STATE)
        train_idx, test_idx = next(sgkf.split(all_paths_arr, all_labels_arr, groups))
    else:
        # Fallback: stratified split biasa per file (berisiko leakage, sudah
        # diperingatkan oleh load_groups_or_fallback()).
        train_idx, test_idx = next(iter(
            StratifiedKFold(n_splits=int(round(1 / TEST_SIZE)), shuffle=True,
                             random_state=RANDOM_STATE).split(all_paths_arr, all_labels_arr)
        ))

    train_paths = all_paths_arr[train_idx].tolist()
    test_paths = all_paths_arr[test_idx].tolist()
    train_labels = all_labels_arr[train_idx].tolist()
    test_labels = all_labels_arr[test_idx].tolist()

    # --- Sanity check: pastikan tidak ada group_id yang bocor antar split ---
    if groups is not None:
        groups_arr = np.array(groups)
        train_groups = set(groups_arr[train_idx])
        test_groups = set(groups_arr[test_idx])
        overlap = train_groups & test_groups
        if overlap:
            raise RuntimeError(
                f"[FATAL] {len(overlap)} group_id ditemukan di KEDUA train & test "
                f"set setelah split! Ini seharusnya tidak mungkin terjadi dengan "
                f"StratifiedGroupKFold -- cek ulang photo_groups.csv."
            )
        print(f"[VERIFIKASI] Group-aware split aman: 0 grup yang bocor antara "
              f"train ({len(train_groups)} grup) dan test ({len(test_groups)} grup).")

    print(f"\n[INFO] Total gambar: {len(all_paths)}")
    print(f"[INFO] Data training (sebelum augmentasi): {len(train_paths)}")
    print(f"[INFO] Data testing (asli, tanpa augmentasi): {len(test_paths)}")

    # --- Seimbangkan kelas minoritas HANYA di training set ---
    train_entries = build_balanced_filelist(train_paths, train_labels)
    n_augmented = sum(1 for _, _, aug in train_entries if aug)
    print(f"[INFO] Training set setelah augmentasi: {len(train_entries)} "
          f"({n_augmented} di antaranya hasil augmentasi)")

    test_entries = [(p, l, False) for p, l in zip(test_paths, test_labels)]

    # --- Ekstraksi fitur ---
    print("\n[STEP] Ekstraksi fitur data TRAINING...")
    df_train = extract_features_from_entries(train_entries, desc="train")

    print("\n[STEP] Ekstraksi fitur data TESTING...")
    df_test = extract_features_from_entries(test_entries, desc="test")

    feature_cols = [c for c in df_train.columns if c not in ("filepath", "label", "is_augmented")]

    X_train_raw = df_train[feature_cols].values
    y_train = df_train["label"].values
    X_test_raw = df_test[feature_cols].values
    y_test = df_test["label"].values

    # --- Standardisasi (fit HANYA di training, transform ke keduanya) ---
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    # --- Hyperparameter tuning SVM-RBF via GridSearchCV ---
    print("\n[STEP] Tuning hyperparameter SVM (GridSearchCV, cv=5)...")
    param_grid = {
        "C": [0.1, 1, 10, 100],
        "gamma": ["scale", 0.01, 0.001],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    grid = GridSearchCV(
        SVC(kernel="rbf", class_weight="balanced", random_state=RANDOM_STATE),
        param_grid=param_grid,
        cv=cv,
        scoring="f1_macro",  # f1_macro lebih adil untuk data imbalance dibanding accuracy
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    print(f"[INFO] Parameter terbaik: {grid.best_params_}")
    print(f"[INFO] Skor CV terbaik (f1_macro): {grid.best_score_:.4f}")

    best_model = grid.best_estimator_

    # --- Evaluasi di test set asli (tidak diaugmentasi) ---
    y_pred = best_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print("\n" + "=" * 60)
    print(f"[HASIL] Akurasi pada data testing (asli): {acc * 100:.2f}%")
    print("=" * 60)
    print("\n--- Classification Report ---")
    report_str = classification_report(y_test, y_pred, zero_division=0)
    print(report_str)

    # --- Simpan confusion matrix ---
    cm = confusion_matrix(y_test, y_pred, labels=best_model.classes_)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=best_model.classes_, yticklabels=best_model.classes_)
    plt.title(f"Confusion Matrix - SVM RBF (Akurasi: {acc*100:.2f}%)")
    plt.xlabel("Label Prediksi")
    plt.ylabel("Label Sebenarnya")
    plt.tight_layout()
    cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"\n[INFO] Confusion matrix disimpan ke: {cm_path}")

    # --- Simpan model, scaler, dan feature columns ---
    joblib.dump(best_model, os.path.join(OUTPUT_DIR, "model_svm.pkl"))
    joblib.dump(scaler, os.path.join(OUTPUT_DIR, "scaler.pkl"))
    with open(os.path.join(OUTPUT_DIR, "feature_columns.json"), "w") as f:
        json.dump(feature_cols, f, indent=2)
    with open(os.path.join(OUTPUT_DIR, "classification_report.txt"), "w") as f:
        f.write(report_str)

    # --- Simpan juga dataframe fitur mentah (berguna untuk lampiran KTI) ---
    df_train.to_csv(os.path.join(OUTPUT_DIR, "features_train.csv"), index=False)
    df_test.to_csv(os.path.join(OUTPUT_DIR, "features_test.csv"), index=False)

    print(f"\n[SELESAI] Semua output tersimpan di folder: {OUTPUT_DIR}/")
    print("  - model_svm.pkl, scaler.pkl, feature_columns.json")
    print("  - features_train.csv, features_test.csv")
    print("  - confusion_matrix.png, classification_report.txt")


if __name__ == "__main__":
    main()