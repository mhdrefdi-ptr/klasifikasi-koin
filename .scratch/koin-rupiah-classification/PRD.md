# PRD: Klasifikasi Nominal Koin Rupiah Pra-UAS

Status: done

## Problem Statement

Mahasiswa perlu menyelesaikan tugas Computer Vision Pra-UAS dengan implementasi lengkap pada minimal 50 citra, mencakup preprocessing, filtering, edge detection, segmentasi, morfologi dasar, morfologi lanjutan, feature detection, feature matching, algoritma utama, evaluasi, batch output, dan demo kamera.

Repo saat ini belum memiliki implementasi Pra-UAS. Repo Pra-UTS sudah memiliki Streamlit workbench untuk pipeline computer vision klasik, tetapi belum memenuhi kebutuhan Pra-UAS untuk klasifikasi Nominal Koin, metrik klasifikasi, batch export per citra, dan Klasifikasi Langsung dari kamera.

## Solution

Bangun aplikasi Pra-UAS dengan memakai ulang workbench Pra-UTS sesuai ADR reuse workbench, lalu perluas menjadi sistem klasifikasi Nominal Koin untuk Koin Rupiah.

Sistem memakai dataset Kaggle `ameeeliaas/klasifikasi-koin`, dibatasi ke Koin Rupiah dengan 4 Nominal Koin: 100, 200, 500, dan 1000 Rupiah. Jika dataset belum punya split, aplikasi membuat split stratified 70/15/15.

Aplikasi menyediakan demo Streamlit, batch report generator, dan Klasifikasi Langsung untuk Koin Tunggal dari kamera. Algoritma utama memakai SVM RBF dengan HOG features. KNN dengan feature sama menjadi pembanding. Evaluasi memakai accuracy, precision, recall, F1-score, dan confusion matrix.

## User Stories

1. As a mahasiswa, I want app Pra-UAS siap jalan, so that saya bisa demo tanpa setup rumit.
2. As a mahasiswa, I want memakai dataset Koin Rupiah, so that studi kasus sesuai permintaan saya.
3. As a mahasiswa, I want Nominal Koin terbatas ke 100, 200, 500, dan 1000 Rupiah, so that scope jelas dan cukup untuk rubrik.
4. As a mahasiswa, I want dataset memakai split bawaan atau fallback stratified 70/15/15, so that struktur train, validation, dan test tetap tersedia.
5. As a mahasiswa, I want melihat jumlah citra per split dan per Nominal Koin, so that saya bisa menjelaskan dataset saat presentasi.
6. As a mahasiswa, I want pipeline preprocessing berjalan pada citra, so that rubrik preprocessing terpenuhi.
7. As a mahasiswa, I want min-max normalization, contrast enhancement, dan sharpening, so that variasi preprocessing terlihat.
8. As a mahasiswa, I want Gaussian Blur dan Median Filter, so that rubrik filtering terpenuhi.
9. As a mahasiswa, I want Sobel dan Prewitt edge detection, so that rubrik edge detection terpenuhi dan bisa dibandingkan.
10. As a mahasiswa, I want thresholding otomatis, so that objek koin bisa dipisahkan dari background.
11. As a mahasiswa, I want segmentasi Koin Tunggal, so that area koin bisa dipakai untuk feature extraction.
12. As a mahasiswa, I want largest contour crop, so that classifier fokus ke objek koin.
13. As a mahasiswa, I want dilation, erosion, opening, dan closing, so that rubrik morfologi dasar terpenuhi.
14. As a mahasiswa, I want filling holes, hole counting, dan skeletonization, so that rubrik morfologi lanjutan terpenuhi.
15. As a mahasiswa, I want ORB feature detection, so that keypoint pada Koin Rupiah bisa divisualkan.
16. As a mahasiswa, I want ORB feature matching antar citra, so that rubrik feature matching terpenuhi.
17. As a mahasiswa, I want memilih dua citra untuk feature matching, so that saya bisa menunjukkan garis matching saat demo.
18. As a mahasiswa, I want classifier SVM utama, so that saya punya algoritma klasifikasi klasik yang kuat untuk dataset kecil.
19. As a mahasiswa, I want KNN sebagai pembanding, so that laporan punya perbandingan metode.
20. As a mahasiswa, I want HOG feature extraction, so that pola tepi dan relief koin dipakai classifier.
21. As a mahasiswa, I want optional color histogram feature, so that warna bisa membantu ketika berguna.
22. As a mahasiswa, I want training memakai split train, so that proses belajar tidak bocor ke data test.
23. As a mahasiswa, I want validation dipakai untuk pilihan parameter, so that tuning tidak memakai test set.
24. As a mahasiswa, I want test dipakai hanya untuk final metrics, so that evaluasi lebih benar.
25. As a mahasiswa, I want accuracy, precision, recall, F1-score, dan confusion matrix, so that rubrik evaluasi terpenuhi.
26. As a mahasiswa, I want confusion matrix dalam bentuk tabel dan gambar, so that mudah masuk laporan.
27. As a mahasiswa, I want batch script untuk memproses semua test images, so that output tidak perlu dibuat manual satu per satu.
28. As a mahasiswa, I want batch script bisa export full 180 images bila perlu, so that laporan bisa diperluas.
29. As a mahasiswa, I want output per citra berisi original, preprocessing, filtering, edge, segmentasi, morfologi, feature detection, feature matching, algoritma utama, dan evaluasi, so that daftar output rubrik terpenuhi.
30. As a mahasiswa, I want hasil export tersimpan rapi, so that file gambar dan metrik mudah dikumpulkan.
31. As a mahasiswa, I want CSV/XLSX metrics, so that angka evaluasi bisa dipakai di laporan.
32. As a mahasiswa, I want model tersimpan setelah training, so that Klasifikasi Langsung bisa memakai model tanpa retrain setiap waktu.
33. As a mahasiswa, I want halaman kamera di Streamlit, so that saya bisa memakai kamera browser untuk demo.
34. As a mahasiswa, I want OpenCV webcam script, so that saya punya alternatif demo kamera di luar browser.
35. As a mahasiswa, I want Klasifikasi Langsung menampilkan Nominal Koin dan confidence, so that hasil demo mudah dipahami.
36. As a mahasiswa, I want kamera menolak frame tanpa koin, so that hasil kosong tidak dipaksakan menjadi prediksi.
37. As a mahasiswa, I want kamera memberi peringatan ketika lebih dari satu koin terlihat, so that aturan Koin Tunggal jelas.
38. As a mahasiswa, I want kamera tetap crop largest contour ketika banyak koin, so that demo tetap menghasilkan output terbaik yang mungkin.
39. As a mahasiswa, I want UI Streamlit mengikuti alur modul rubrik, so that dosen bisa menilai tiap tahap cepat.
40. As a mahasiswa, I want README berisi cara setup, train, batch export, dan kamera, so that source code dapat dijalankan ulang.
41. As a mahasiswa, I want failure message jelas saat dataset atau model belum siap, so that debugging saat demo cepat.
42. As a mahasiswa, I want semua output memakai istilah Koin Rupiah, Nominal Koin, Koin Tunggal, dan Klasifikasi Langsung, so that bahasa domain konsisten.

## Implementation Decisions

- Reuse workbench Pra-UTS sebagai dasar aplikasi Pra-UAS sesuai ADR reuse workbench.
- Batasi dataset ke Koin Rupiah dari `ameeeliaas/klasifikasi-koin`, memakai Nominal Koin 100, 200, 500, dan 1000 Rupiah.
- Pakai split bawaan dataset bila tersedia; jika tidak, buat split stratified 70/15/15.
- Preprocessing wajib berisi min-max normalization, contrast enhancement, dan sharpening.
- Filtering wajib berisi Gaussian Blur dan Median Filter.
- Edge detection wajib berisi Sobel dan Prewitt.
- Segmentasi memakai thresholding otomatis untuk mask awal, lalu largest contour untuk crop Koin Tunggal.
- Morfologi dasar wajib berisi dilation, erosion, opening, dan closing.
- Morfologi lanjutan wajib berisi filling holes, hole counting, dan skeletonization.
- Feature detection dan feature matching memakai ORB plus brute-force matcher.
- Algoritma utama memakai SVM RBF dengan HOG features.
- Pembanding memakai KNN dengan feature extraction sama agar perbandingan adil.
- Optional feature vector boleh menambahkan color histogram ke HOG bila meningkatkan validation result.
- Model training menghasilkan artefak model, label mapping, scaler bila dipakai, dan metadata training.
- Batch export menghasilkan output per citra dan aggregate metrics.
- Streamlit menjadi interface utama untuk demo dataset, pipeline, feature matching, training/eval, export, dan Klasifikasi Langsung.
- Klasifikasi Langsung memakai input kamera browser sebagai jalur utama.
- Script webcam OpenCV menjadi jalur sekunder untuk demo lokal.
- Klasifikasi Langsung hanya mendukung Koin Tunggal.
- Jika tidak ada koin pada frame kamera, sistem menampilkan status koin tidak terdeteksi.
- Jika lebih dari satu koin terlihat, sistem memakai largest contour dan menampilkan peringatan agar memakai satu koin.
- YOLO, Haar Cascade, CNN, OCR, face recognition, dan multi-object detection tidak dipakai karena tidak sesuai scope Nominal Koin dan butuh anotasi tambahan.
- Export laporan harus menyertakan confusion matrix, metrics table, dan gambar pipeline yang memenuhi rubrik.
- README perlu menjelaskan setup, dataset, training, batch export, Streamlit run, dan webcam run.

## Testing Decisions

- Test harus memeriksa behavior eksternal: output shape, mask validity, model metrics contract, exported files, dan camera classification flow. Jangan test detail internal kernel kecuali itu bagian kontrak fitur.
- Existing seam tertinggi dari workbench adalah fungsi pipeline core untuk image processing, dataset listing, evaluation, exporter, dan Streamlit workflow.
- New seam utama adalah classifier service: menerima citra Koin Rupiah atau crop Koin Tunggal, mengembalikan Nominal Koin, confidence, feature metadata, dan artefak visual yang dibutuhkan UI/export.
- New seam kedua adalah batch runner: menerima dataset split dan menghasilkan folder export dengan gambar per tahap, metrics table, dan confusion matrix.
- New seam ketiga adalah camera classifier: menerima frame kamera, menghasilkan state `no_coin`, `single_coin`, atau `multiple_coin_warning` plus prediksi bila memungkinkan.
- Unit tests perlu mencakup preprocessing, filtering, edge detection, segmentation, morphology, feature extraction, classifier inference contract, metrics calculation, dan export writer.
- Integration tests perlu mencakup train/evaluate on small fixture dataset, batch export on small fixture dataset, dan camera flow with static frame fixtures.
- Regression tests perlu memastikan label mapping Koin Rupiah tetap 4 Nominal Koin dan tidak mengambil kelas di luar dataset Klasifikasi Koin Rupiah.
- Manual acceptance test perlu menjalankan Streamlit, melakukan training, melihat confusion matrix, menjalankan batch export, dan mencoba Klasifikasi Langsung dengan Koin Tunggal.
- Prior art dari workbench Pra-UTS: fungsi core yang kecil dan dapat dipanggil langsung lebih cocok dites daripada UI Streamlit penuh.

## Out of Scope

- Multi-coin object detection.
- YOLO training atau bounding-box annotation.
- CNN training.
- OCR.
- Face recognition.
- Mobile app.
- Cloud deployment.
- Dataset selain Koin Rupiah dari `ameeeliaas/klasifikasi-koin`.
- Split ulang stratified 70/15/15.
- Akurasi produksi untuk kondisi kamera bebas.
- Segmentasi sempurna untuk background ramai.

## Further Notes

- Dataset Koin Rupiah tersedia pada label internal `100`, `200`, `500`, dan `1000`.
- Folder asli seperti `Rp 1000` dinormalisasi ke label internal numerik.
- Jika dataset belum memiliki split, split dibuat stratified 70/15/15 per Nominal Koin.
- Demo kamera paling aman memakai background polos, Koin Tunggal di tengah frame, dan lighting cukup.
- Istilah domain wajib mengikuti `CONTEXT.md`: Koin Rupiah, Nominal Koin, Koin Tunggal, dan Klasifikasi Langsung.

## Completion Notes

### 2026-06-18 - Agent

All seven implementation issues completed. Final docs and smoke checks cover setup, dataset prep, Streamlit run, training/evaluation, batch export, Klasifikasi Langsung, OpenCV webcam run, Koin Rupiah labels, and Koin Tunggal camera conditions.
