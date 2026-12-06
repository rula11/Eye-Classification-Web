# Eye Image Classification System

Aplikasi web berbasis Streamlit untuk demonstrasi tiga metode klasifikasi citra mata frontal dalam penelitian tesis.

## Metode

1. **Method 1 – Conventional Feature Extraction + Machine Learning**
   - Ekstraksi fitur citra mata.
   - Klasifikasi menggunakan Decision Tree, Random Forest, SVM, KNN, Gradient Boosting, dan XGBoost.

2. **Method 2 – U-Net Segmentation + Feature Extraction + Machine Learning**
   - Segmentasi citra menggunakan U-Net.
   - Ekstraksi fitur dari hasil segmentasi.
   - Klasifikasi menggunakan enam algoritma machine learning.

3. **Method 3 – ResNet50 End-to-End**
   - Klasifikasi citra menggunakan ResNet50.

Ketiga metode menghasilkan prediksi secara independen. Aplikasi juga menyediakan halaman perbandingan hasil.

## Menjalankan Aplikasi

Gunakan Python 3.12.

Buat lingkungan virtual:

    python -m venv .venv

Aktifkan lingkungan virtual.

Linux:

    source .venv/bin/activate

Windows:

    .venv\Scripts\activate

Instal dependensi:

    python -m pip install -r requirements.txt

Jalankan aplikasi:

    streamlit run app.py

## Struktur Model

**Method 1 – models/method1/**
- Decision_Tree.joblib
- Random_Forest.joblib
- SVM_probability.joblib
- KNN.joblib
- Gradient_Boosting.joblib
- XGBoost.joblib

**Method 2 – models/method2/**
- best_unet.pth
- Decision_Tree.joblib
- Random_Forest.joblib
- SVM_probability.joblib
- KNN.joblib
- Gradient_Boosting.joblib
- XGBoost.joblib

**Method 3 – models/method3/**
- resnet50_best.pth
- optimal_threshold.json

## Catatan Ilmiah

Keluaran aplikasi merupakan prediksi terhadap label operasional dataset, yaitu Normal dan High Pressure. Label tersebut bukan hasil pengukuran tekanan intraokular secara klinis.

Aplikasi ini tidak dimaksudkan untuk mengukur tekanan intraokular (TIO), menggantikan alat pemeriksaan mata, maupun memberikan diagnosis glaukoma.

## Teknologi

Python, Streamlit, PyTorch, OpenCV, Scikit-learn, Scikit-image, XGBoost, NumPy, dan Pandas.
