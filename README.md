# ml-dashboard
Dashboard untuk menguji model klasifikasi (churn e-commerce), clustering (CC General), dan regresi (CC General).
Data baru (CSV) bisa diuji per baris atau per file. Menu di sidebar kiri, tema lewat menu pojok kanan atas.

## Menjalankan
    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    python training/export_klasifikasi.py
    python training/export_clustering.py
    python training/export_regresi.py
    streamlit run app.py

## Struktur
- app.py, utils/ : halaman utama, tema, fungsi bersama
- views/         : halaman klasifikasi, clustering, regresi
- training/      : skrip latih dan export model
- models/, data/ : model dan dataset
- contoh/        : CSV contoh untuk uji batch
- notebooks/     : notebook Colab
