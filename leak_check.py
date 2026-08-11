"""
Cek Data Leakage - Deteksi Near-Duplicate Images

Tujuan: memastikan tidak ada foto yang "hampir sama" (dari sesi burst/foto
berurutan pada objek fisik yang sama) tersebar antara train set dan test set.
Kalau ada, itu artinya angka akurasi 98% bisa jadi bias/terlalu optimis,
karena model "menghafal" bukan generalisasi.

Cara pakai:
1. Jalankan setelah training (pakai DATASET_DIR yang sama)
2. Lihat output "PERINGATAN" -- kalau banyak pasangan duplikat lintas
   train/test, akurasi 98% perlu dipertanyakan dan sebaiknya split ulang
   dengan strategi group-aware (grouping berdasarkan sesi foto).
"""

import os
import imagehash
from PIL import Image
from collections import defaultdict
from sklearn.model_selection import train_test_split

DATASET_DIR = r"Z:\KULIAH\TUGAS AKHIR\Chili Leaf Disease Original Dataset"
TEST_SIZE = 0.2
RANDOM_STATE = 42
HASH_THRESHOLD = 5  # semakin kecil = semakin ketat (0 = identik persis)

VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def load_dataset_paths(dataset_path):
    class_names = sorted([
        d for d in os.listdir(dataset_path)
        if os.path.isdir(os.path.join(dataset_path, d))
    ])
    all_paths, all_labels = [], []
    for label in class_names:
        class_dir = os.path.join(dataset_path, label)
        paths = [
            os.path.join(class_dir, f) for f in os.listdir(class_dir)
            if f.lower().endswith(VALID_EXT)
        ]
        all_paths.extend(paths)
        all_labels.extend([label] * len(paths))
    return all_paths, all_labels


def compute_hashes(paths):
    hashes = {}
    for p in paths:
        try:
            img = Image.open(p)
            hashes[p] = imagehash.phash(img)
        except Exception as e:
            print(f"  [WARNING] Gagal buka '{p}': {e}")
    return hashes


def main():
    print("[INFO] Memuat daftar path gambar...")
    all_paths, all_labels = load_dataset_paths(DATASET_DIR)
    print(f"[INFO] Total gambar: {len(all_paths)}")

    # split PERSIS sama seperti di pipeline utama, supaya kita cek split yang sama
    train_paths, test_paths, _, _ = train_test_split(
        all_paths, all_labels, test_size=TEST_SIZE,
        random_state=RANDOM_STATE, stratify=all_labels,
    )
    print(f"[INFO] Training: {len(train_paths)} | Testing: {len(test_paths)}")

    print("\n[STEP] Menghitung perceptual hash untuk semua gambar training...")
    train_hashes = compute_hashes(train_paths)

    print("[STEP] Menghitung perceptual hash untuk semua gambar testing...")
    test_hashes = compute_hashes(test_paths)

    print(f"\n[STEP] Membandingkan setiap gambar test terhadap semua gambar train "
          f"(threshold hash distance <= {HASH_THRESHOLD})...")

    leaked_pairs = []
    for i, (test_path, test_hash) in enumerate(test_hashes.items(), start=1):
        for train_path, train_hash in train_hashes.items():
            distance = test_hash - train_hash  # hamming distance
            if distance <= HASH_THRESHOLD:
                leaked_pairs.append((test_path, train_path, distance))
        if i % 50 == 0:
            print(f"  ...{i}/{len(test_hashes)} gambar test diperiksa", end="\r")

    print(f"\n\n{'='*60}")
    print(f"[HASIL] Ditemukan {len(leaked_pairs)} pasangan near-duplicate "
          f"antara train & test set")
    print(f"{'='*60}")

    if leaked_pairs:
        print("\n[PERINGATAN] Ditemukan potensi DATA LEAKAGE! Contoh pasangan:")
        for test_p, train_p, dist in leaked_pairs[:15]:
            print(f"  TEST : {os.path.basename(test_p)}")
            print(f"  TRAIN: {os.path.basename(train_p)}  (hash distance={dist})")
            print()
        if len(leaked_pairs) > 15:
            print(f"  ... dan {len(leaked_pairs) - 15} pasangan lainnya")

        print("\n[REKOMENDASI]")
        print("  1. Akurasi 98.36% kemungkinan BIAS akibat gambar yang mirip")
        print("     tersebar di train & test (dari sesi foto burst yang sama).")
        print("  2. Perbaikan: kelompokkan gambar berdasarkan 'grup foto asal'")
        print("     (misal nomor urut yang berdekatan = 1 sesi), lalu split")
        print("     berdasarkan grup, bukan per file, supaya 1 grup tidak")
        print("     terpecah antara train dan test.")
        print("  3. Laporkan di KTI bahwa validasi anti-leakage sudah dilakukan.")
    else:
        print("\n[OK] Tidak ditemukan near-duplicate signifikan antara train")
        print("     dan test set. Akurasi 98.36% kemungkinan besar valid,")
        print("     bukan hasil data leakage.")

    # simpan laporan
    with open("leakage_check_report.txt", "w") as f:
        f.write(f"Total leaked pairs: {len(leaked_pairs)}\n\n")
        for test_p, train_p, dist in leaked_pairs:
            f.write(f"TEST={test_p} | TRAIN={train_p} | dist={dist}\n")
    print("\n[INFO] Laporan lengkap disimpan ke: leakage_check_report.txt")


if __name__ == "__main__":
    main()