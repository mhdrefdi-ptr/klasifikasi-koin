# Use Kaggle Klasifikasi Koin Dataset

We will replace `wanderdust/coin-images` with Kaggle `ameeeliaas/klasifikasi-koin` as the primary dataset because the project goal is Klasifikasi Nominal Koin, not object detection. This keeps the application focused on single-label Koin Rupiah classification with four Nominal Koin classes: 100, 200, 500, and 1000 Rupiah; Roboflow detection datasets were rejected because they require bounding-box conversion and add detection scope.
