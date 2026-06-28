# Computer Vision Pra-UAS

Konteks ini membahas klasifikasi citra koin Rupiah untuk memenuhi tugas implementasi computer vision Pra-UAS.

## Language

**Koin Rupiah**:
Citra koin mata uang Indonesia yang menjadi objek utama klasifikasi.
_Avoid_: koin Indonesia, Indonesian coin

**Dataset Klasifikasi Koin Rupiah**:
Dataset citra Koin Rupiah dari Kaggle yang dipakai sebagai sumber utama data klasifikasi.
_Avoid_: dataset terbaru, dataset uang lama

**Nominal Koin**:
Nilai pecahan Rupiah pada koin, seperti 100, 200, 500, atau 1000 Rupiah. Istilah tampilan memakai format "Nominal Koin {nilai} Rupiah".
_Avoid_: kelas koin, label koin

**Koin Tunggal**:
Satu Koin Rupiah yang menjadi subjek utama dalam satu citra atau frame kamera.
_Avoid_: banyak koin, multi-coin

**Klasifikasi Langsung**:
Pengenalan Nominal Koin dari frame kamera saat aplikasi berjalan.
_Avoid_: deteksi kamera, live detection

**Klasifikasi Nominal Koin**:
Penentuan satu Nominal Koin untuk citra koin yang menjadi input utama aplikasi.
_Avoid_: deteksi koin, object detection
