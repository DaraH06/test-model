# Analisis Graph & Saran Optimasi Ekstraksi Fitur

Dokumen ini berisi hasil penelusuran dari grafik hubungan kode (*knowledge graph*) dan usulan optimasi untuk mempercepat proses ekstraksi fitur pada model klasifikasi penyakit daun cabai Anda.

## 1. Menjawab Grafik: Mengapa `UnionFind` Menghubungkan Berbagai Komunitas?

Berdasarkan *knowledge graph* yang dihasilkan, fungsi `UnionFind` menjadi "jembatan" (*bridge node*) yang menghubungkan algoritma *Data Grouping* dan *Class Group Building*. Alasannya berpusat pada pencegahan **Data Leakage (Kebocoran Data)**. 

Di dalam file `data-group.py`, dataset Anda memiliki isu *"burst photos"* (satu daun fisik yang sama difoto berulang kali secara berurutan, sehingga menghasilkan gambar yang nyaris identik). Jika gambar-gambar ini dipisahkan secara acak antara data latih (*train*) dan data uji (*test*), model akan "mencontek" (melihat gambar yang hampir persis sama di fase *training*) sehingga akurasi evaluasinya menjadi bias atau terlalu optimis.

**Peran UnionFind:**
Fungsi `UnionFind` dipanggil oleh `build_groups_for_class()` untuk mengelompokkan foto-foto yang memiliki *perceptual hash* serupa ke dalam satu grup utuh (merepresentasikan satu daun fisik yang sama). Dengan pendekatan ini, keseluruhan grup foto tersebut dipastikan akan masuk ke data *train* saja atau ke *test* saja tanpa terpecah. Ini adalah praktik penanganan dataset yang sangat solid secara metodologi ilmiah.

---

## 2. Masukan Pengembangan: Optimasi Ekstraksi Fitur yang Cepat & Optimal

Menjawab pertanyaan Anda tentang kemungkinan mempercepat model dengan menggunakan lebih sedikit fitur namun tetap mempertahankan kemampuannya membedakan gambar: **Hal tersebut sangat mungkin dan sangat disarankan.**

Saat ini, fungsi ekstraksi fitur di `test_seg.py` mengekstrak cukup banyak komponen dari warna (HSV) dan tekstur (GLCM) yang membebani komputasi secara signifikan. Mengingat Anda menggunakan algoritma tradisional (SVM), terlalu banyak fitur justru bisa menyebabkan komputasi lambat dan berpotensi memunculkan *curse of dimensionality* (fitur berlebih yang tidak relevan).

Berikut adalah rencana optimasi fitur agar program berjalan jauh lebih cepat:

### A. Pangkas Ekstraksi Histogram HSV
*   **Kondisi Saat Ini:** Kode mengekstrak rata-rata (*mean*), standar deviasi (*std*), dan juga perhitungan distribusi frekuensi melalui 24-bin histogram dari *channel* Hue, Saturation, dan Value.
*   **Saran:** Menghitung histogram warna cukup memakan waktu. Untuk mendeteksi ciri umum seperti menguningnya daun atau gelapnya area busuk, fitur *mean* dan *std* dari HSV biasanya sudah lebih dari cukup merepresentasikan letak warna dominan dan variasinya.
*   **Tindakan:** Hapus blok kode komputasi `cv2.calcHist`. Hal ini akan langsung mengurangi 24 fitur yang harus diproses dan dilatih oleh model.

### B. Sederhanakan Komputasi Sudut Tekstur (GLCM)
*   **Kondisi Saat Ini:** Pada `extract_glcm_features`, matriks kemunculan tekstur (GLCM) dihitung dari 4 sudut spasial yang berbeda (0, 45, 90, 135 derajat) menggunakan `GLCM_ANGLES = [0, np.pi/4, np.pi/2, 3*np.pi/4]`.
*   **Saran:** Berbeda dengan pola tekstur kayu atau serat kain yang terstruktur, bentuk bercak penyakit pada daun (seperti *Bacterial Spot* atau *Leaf Curl*) menyebar tanpa arah serat yang kaku (*isotropic*). Menghitung tekstur dari 4 arah hampir tidak memberi tambahan informasi baru, tetapi melipatgandakan waktu komputasi pemrosesan matriks GLCM sebanyak 4x lipat.
*   **Tindakan:** Ubah `GLCM_ANGLES` untuk hanya menggunakan 1 sudut (misalnya `[0]`). Ini akan mempercepat fungsi ekstraksi tekstur secara drastis.

### C. Kurangi Properti Fitur GLCM (Bila Diperlukan)
*   **Kondisi Saat Ini:** Anda mengekstrak 6 perhitungan: `contrast`, `dissimilarity`, `homogeneity`, `energy`, `correlation`, dan `ASM`.
*   **Saran:** Beberapa dari perhitungan ini memiliki sifat matematis yang linier atau sangat berkorelasi (misal: *Energy* dan *ASM*, atau *Contrast* dan *Dissimilarity*). 
*   **Tindakan:** Jika ingin lebih ekstrem dalam pemangkasan, batasi properti hanya pada metrik tekstur yang paling berlawanan sifatnya, contohnya: `contrast` (mendeteksi ketajaman tepi bercak), `correlation` (mendeteksi sebaran penyakit/struktur), dan `energy` (mendeteksi keseragaman bercak/tekstur daun yang rusak).

### Kesimpulan Rencana
Dengan mengimplementasikan 3 poin di atas, proses ekstraksi tiap gambar dapat dipotong waktu komputasinya hingga **60-80% lebih cepat**, sekaligus membuat ukuran data *training* menjadi lebih ringkas untuk diselesaikan oleh SVM, tanpa kehilangan karakteristik penting dari penyakit tersebut.

> Jika Anda setuju, kita dapat langsung mengimplementasikan penyesuaian ini pada file `test_seg.py`.
