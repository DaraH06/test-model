"""
Bangun Grup Foto Berdasarkan Kemiripan (untuk Group-Aware Split)

Masalah: dataset berisi "sesi burst" -- satu daun difoto beberapa kali
berturut-turut sehingga menghasilkan gambar yang nyaris identik. Kalau
di-split acak biasa, foto-foto dari sesi yang sama bisa terpecah antara
train dan test -> data leakage -> akurasi bias/terlalu optimis.

Solusi: kelompokkan dulu gambar-gambar yang mirip (dalam kelas yang sama)
menjadi "grup foto asal" memakai connected components pada graf kemiripan
perceptual hash. Satu grup = dianggap 1 objek fisik yang sama, sehingga
WAJIB seluruhnya masuk ke train ATAU seluruhnya masuk ke test, tidak boleh
terpecah.

Output: photo_groups.csv berisi kolom filepath, label, group_id
"""

import os
import imagehash
from PIL import Image
import pandas as pd

DATASET_DIR = r"Z:\KULIAH\TUGAS AKHIR\test_model-SVM\Chili Leaf Disease Original Dataset"
HASH_THRESHOLD = 5  # sama dengan threshold di check_leakage.py, supaya konsisten
VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
OUTPUT_CSV = "photo_groups.csv"


class UnionFind:
    """Struktur data union-find sederhana untuk connected components."""
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x, y):
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            self.parent[rx] = ry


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


def build_groups_for_class(paths):
    """
    Hitung hash tiap gambar, lalu union-find semua pasangan yang mirip
    (distance <= threshold). HANYA dibandingkan dalam kelas yang sama,
    supaya lebih cepat (O(n^2) per kelas, bukan per seluruh dataset).
    """
    hashes = []
    valid_paths = []
    for p in paths:
        try:
            hashes.append(imagehash.phash(Image.open(p)))
            valid_paths.append(p)
        except Exception as e:
            print(f"    [WARNING] Gagal buka '{p}': {e}")

    n = len(valid_paths)
    uf = UnionFind(n)
    for i in range(n):
        for j in range(i + 1, n):
            if hashes[i] - hashes[j] <= HASH_THRESHOLD:
                uf.union(i, j)

    # petakan root union-find ke group_id yang rapi (0, 1, 2, ...)
    root_to_gid = {}
    group_ids = []
    for i in range(n):
        root = uf.find(i)
        if root not in root_to_gid:
            root_to_gid[root] = len(root_to_gid)
        group_ids.append(root_to_gid[root])

    return valid_paths, group_ids


def main():
    print("[INFO] Memuat daftar path gambar...")
    all_paths, all_labels = load_dataset_paths(DATASET_DIR)
    print(f"[INFO] Total gambar: {len(all_paths)}")

    df_input = pd.DataFrame({"path": all_paths, "label": all_labels})

    rows = []
    global_group_offset = 0
    for label, group_df in df_input.groupby("label"):
        print(f"\n[STEP] Mengelompokkan kelas '{label}' ({len(group_df)} gambar)...")
        valid_paths, local_group_ids = build_groups_for_class(group_df["path"].tolist())

        n_groups = len(set(local_group_ids))
        print(f"  -> {len(valid_paths)} gambar valid menjadi {n_groups} grup foto asal")

        for path, local_gid in zip(valid_paths, local_group_ids):
            rows.append({
                "filepath": path,
                "label": label,
                "group_id": f"{label}_{local_gid + global_group_offset}",
            })
        global_group_offset += n_groups

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUTPUT_CSV, index=False)

    total_images = len(df_out)
    total_groups = df_out["group_id"].nunique()
    group_sizes = df_out.groupby("group_id").size()

    print(f"\n{'='*60}")
    print(f"[SELESAI] {total_images} gambar dikelompokkan menjadi {total_groups} grup")
    print(f"[INFO] Rata-rata gambar per grup: {group_sizes.mean():.2f}")
    print(f"[INFO] Grup terbesar berisi: {group_sizes.max()} gambar")
    print(f"[INFO] Distribusi ukuran grup:\n{group_sizes.value_counts().sort_index()}")
    print(f"\n[INFO] Hasil disimpan ke: {OUTPUT_CSV}")
    print("[INFO] File ini dipakai otomatis oleh agroguard_pipeline.py")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()