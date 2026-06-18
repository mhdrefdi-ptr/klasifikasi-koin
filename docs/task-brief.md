# SOAL IMPLEMENTASI COMPUTER VISION (PRA-UAS)

## Tujuan

Mengimplementasikan algoritma computer vision pada minimal **50 citra** dari dataset TK-1 menggunakan:

- Aplikasi siap pakai (ImageJ atau sejenisnya), atau
- Program yang dibuat sendiri (OpenCV, MATLAB, Python, dll).

---

## Ketentuan Teknis

### Dataset

- Menggunakan minimal 50 citra.
- Dataset berasal dari TK-1 atau hasil penyesuaian yang relevan.

---

### Tahapan Implementasi

#### 1. Preprocessing

Implementasikan teknik preprocessing yang sesuai:

- Normalisasi
- Peningkatan kontras
- Penajaman citra

---

#### 2. Filtering (Konvolusi)

Implementasikan teknik reduksi noise:

- Gaussian Blur
- Median Filter

---

#### 3. Edge Detection

Implementasikan minimal salah satu:

- Sobel
- Prewitt
- Roberts

---

#### 4. Segmentasi Objek

Implementasikan:

- Thresholding
- Segmentasi objek

Tujuan:
memisahkan objek dari background.

---

#### 5. Operasi Morfologi Dasar

Implementasikan:

- Dilasi
- Erosi
- Opening
- Closing

---

#### 6. Operasi Morfologi Lanjutan

Implementasikan:

- Filling Holes
- Hole Counting
- Skeletonization

---

#### 7. Feature Detection

Implementasikan teknik deteksi fitur:

- Harris Corner Detection

atau

- SIFT
- SURF
- ORB

---

#### 8. Feature Matching

Lakukan pencocokan fitur antar citra dalam dataset.

---

#### 9. Algoritma Utama

Tambahkan algoritma utama yang sesuai dengan studi kasus.

Contoh:

### Deteksi

- Haar Cascade
- Template Matching
- YOLO

### Klasifikasi

- KNN
- SVM
- CNN

### Pengenalan Objek

- OCR
- Face Recognition

---

#### 10. Evaluasi

Wajib menggunakan metrik evaluasi.

Contoh:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

Dianjurkan membandingkan beberapa metode untuk menentukan teknik terbaik.

---

# OUTPUT YANG DIHARAPKAN

Untuk setiap citra:

1. Citra asli
2. Hasil preprocessing
3. Hasil filtering
4. Hasil edge detection
5. Hasil segmentasi
6. Hasil morfologi
7. Hasil feature detection
8. Hasil feature matching
9. Hasil algoritma utama
10. Hasil evaluasi

---

# RUBRIK PENILAIAN IMPLEMENTASI

| Komponen                            | Bobot | Excellent (4)                                                                                                                                         | Good (3)                                                | Fair (2)                                                          | Poor (1)                                        |
| ----------------------------------- | ----- | ----------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------- | ----------------------------------------------------------------- | ----------------------------------------------- |
| Dataset & Tahapan Implementasi      | 20%   | Dataset, preprocessing, dan tahapan implementasi sangat jelas, sistematis, dan lengkap                                                                | Implementasi cukup jelas namun ada bagian kurang detail | Implementasi kurang sistematis dan kurang lengkap                 | Implementasi tidak dijelaskan dengan baik       |
| Hasil, Pembahasan & Evaluasi Teknik | 40%   | Implementasi lengkap pada 50 dataset, seluruh algoritma berjalan, terdapat hasil running, confusion matrix, grafik, analisis, dan perbandingan metode | Implementasi sesuai dan evaluasi cukup lengkap          | Beberapa algoritma tidak diimplementasikan atau evaluasi terbatas | Tidak ada implementasi atau evaluasi yang jelas |
| Kelengkapan Pengumpulan             | 5%    | Source code lengkap dan dapat dijalankan                                                                                                              | Source code lengkap namun dokumentasi kurang            | Source code tidak lengkap                                         | Source code tidak dapat dijalankan              |
