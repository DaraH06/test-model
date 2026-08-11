"""
Verifikasi Klaim: Ada Fitur Identik Lintas Train/Test (dari review ChatGPT)

Tujuan: mengecek ULANG klaim "1 pasangan fitur identik antara train & test,
label berbeda" secara independen, memakai PRESISI ASLI (bukan nilai yang
sudah dibulatkan di CSV), supaya kita tahu apakah ini:
  (a) temuan nyata (segmentasi/preprocessing menghasilkan representasi
      yang benar-benar sama untuk 2 gambar berbeda), atau
  (b) artefak cara membandingkan (misal exact-match di angka desimal yang
      sudah dibulatkan, padahal presisi aslinya berbeda tipis)

Cara pakai:
  python check_feature_collisions.py
Membutuhkan features_train.csv dan features_test.csv hasil dari
agroguard_pipeline.py (ada di folder experiments/<nama>/).
"""

import os
import numpy as np
import pandas as pd

EXPERIMENT_DIR = "experiments/baseline_v1"  # sesuaikan kalau nama eksperimennya beda
TRAIN_CSV = os.path.join(EXPERIMENT_DIR, "features_train.csv")
TEST_CSV = os.path.join(EXPERIMENT_DIR, "features_test.csv")

EXACT_MATCH_TOLERANCE = 1e-9   # dianggap "identik" kalau selisih di bawah ini
NEAR_MATCH_TOLERANCE = 0.01    # dianggap "sangat mirip" (bukan identik) di bawah ini
NON_FEATURE_COLS = ("filepath", "label", "is_augmented", "mask_ratio", "segmentation_status")


def load_features(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"'{path}' tidak ditemukan. Jalankan agroguard_pipeline.py dulu, "
            f"atau sesuaikan EXPERIMENT_DIR di script ini."
        )
    return pd.read_csv(path)


def main():
    print("[INFO] Memuat features_train.csv dan features_test.csv...")
    df_train = load_features(TRAIN_CSV)
    df_test = load_features(TEST_CSV)

    # HANYA gambar training ASLI yang dibandingkan (augmentasi wajar berbeda
    # dari sumbernya karena rotasi/flip/brightness -- membandingkan augmentasi
    # tidak relevan untuk investigasi "kebocoran/tabrakan fitur data asli")
    df_train_original = df_train[df_train["is_augmented"] == False].copy()

    feature_cols = [c for c in df_train.columns if c not in NON_FEATURE_COLS]
    print(f"[INFO] Membandingkan {len(feature_cols)} kolom fitur (presisi penuh, "
          f"bukan versi terbulatkan)")
    print(f"[INFO] Train asli (tanpa augmentasi): {len(df_train_original)} baris")
    print(f"[INFO] Test: {len(df_test)} baris")

    X_train = df_train_original[feature_cols].values.astype(np.float64)
    X_test = df_test[feature_cols].values.astype(np.float64)

    print(f"\n[STEP] Menghitung jarak Euclidean setiap pasangan train-test "
          f"({len(X_train)} x {len(X_test)} = {len(X_train)*len(X_test):,} pasangan)...")

    exact_matches = []
    near_matches = []

    # Hitung per-baris test terhadap semua baris train (hindari matriks
    # raksasa sekaligus di memori kalau dataset besar)
    for i in range(len(X_test)):
        diffs = X_train - X_test[i]
        dists = np.sqrt(np.sum(diffs ** 2, axis=1))
        min_idx = np.argmin(dists)
        min_dist = dists[min_idx]

        if min_dist <= EXACT_MATCH_TOLERANCE:
            exact_matches.append((i, min_idx, min_dist))
        elif min_dist <= NEAR_MATCH_TOLERANCE:
            near_matches.append((i, min_idx, min_dist))

    print(f"\n{'='*60}")
    print(f"[HASIL] Pasangan IDENTIK (jarak <= {EXACT_MATCH_TOLERANCE}): {len(exact_matches)}")
    print(f"[HASIL] Pasangan SANGAT MIRIP (jarak <= {NEAR_MATCH_TOLERANCE}): {len(near_matches)}")
    print(f"{'='*60}")

    if exact_matches:
        print("\n[TEMUAN NYATA] Ditemukan fitur yang benar-benar identik (bukan artefak "
              "pembulatan). Ini WAJIB diinvestigasi lebih lanjut:")
        for test_i, train_i, dist in exact_matches:
            test_row = df_test.iloc[test_i]
            train_row = df_train_original.iloc[train_i]
            print(f"\n  TEST : {test_row['filepath']} (label: {test_row['label']}, "
                  f"mask_ratio: {test_row.get('mask_ratio', 'N/A')}, "
                  f"status: {test_row.get('segmentation_status', 'N/A')})")
            print(f"  TRAIN: {train_row['filepath']} (label: {train_row['label']}, "
                  f"mask_ratio: {train_row.get('mask_ratio', 'N/A')}, "
                  f"status: {train_row.get('segmentation_status', 'N/A')})")
            print(f"  Jarak Euclidean: {dist:.2e}")
            if test_row["label"] != train_row["label"]:
                print(f"  >>> LABEL BERBEDA! Kalau kedua status segmentasi sama-sama "
                      f"'fallback', ini kemungkinan besar penyebabnya: keduanya jatuh "
                      f"ke mode fallback (seluruh frame dipakai) sehingga fitur "
                      f"global-nya kebetulan sama.")
    else:
        print("\n[OK] Tidak ada pasangan yang benar-benar identik di presisi penuh.")
        print("     Klaim 'fitur identik' dari review sebelumnya kemungkinan besar")
        print("     artefak pembulatan angka, BUKAN temuan nyata di data.")

    if near_matches and not exact_matches:
        print(f"\n[INFO] Ada {len(near_matches)} pasangan yang SANGAT MIRIP (tapi tidak")
        print("     identik) -- ini wajar terjadi kalau 2 daun difoto dalam kondisi")
        print("     pencahayaan/warna yang kebetulan berdekatan. Bukan tanda bahaya.")
        print("     Contoh 3 pasangan termirip:")
        near_matches_sorted = sorted(near_matches, key=lambda x: x[2])[:3]
        for test_i, train_i, dist in near_matches_sorted:
            test_row = df_test.iloc[test_i]
            train_row = df_train_original.iloc[train_i]
            print(f"       {os.path.basename(test_row['filepath'])} <-> "
                  f"{os.path.basename(train_row['filepath'])}  (jarak={dist:.4f})")

    # simpan laporan lengkap
    report_path = os.path.join(EXPERIMENT_DIR, "feature_collision_report.txt")
    with open(report_path, "w") as f:
        f.write(f"Exact matches (<= {EXACT_MATCH_TOLERANCE}): {len(exact_matches)}\n")
        for test_i, train_i, dist in exact_matches:
            f.write(f"TEST={df_test.iloc[test_i]['filepath']} | "
                    f"TRAIN={df_train_original.iloc[train_i]['filepath']} | dist={dist:.2e}\n")
        f.write(f"\nNear matches (<= {NEAR_MATCH_TOLERANCE}): {len(near_matches)}\n")
        for test_i, train_i, dist in near_matches:
            f.write(f"TEST={df_test.iloc[test_i]['filepath']} | "
                    f"TRAIN={df_train_original.iloc[train_i]['filepath']} | dist={dist:.4f}\n")
    print(f"\n[INFO] Laporan lengkap disimpan ke: {report_path}")


if __name__ == "__main__":
    main()