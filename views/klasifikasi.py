import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from utils.ui import ROOT, angka, pilih_baris, siapkan_halaman, tampilkan_grafik, tampilkan_hasil, unggah_csv

LABEL = ["Bertahan", "Churn"]


@st.cache_data
def muat_data():
    return pd.read_csv(ROOT / "data" / "eCommerce-dataset.csv")


@st.cache_resource
def muat_model():
    paket = joblib.load(ROOT / "models" / "klasifikasi.joblib")
    info = json.loads((ROOT / "models" / "klasifikasi_metrik.json").read_text())
    return paket, info


def siapkan(data, paket):
    """Preprocessing data baru, sama persis dengan saat training."""
    hasil = pd.DataFrame(index=data.index)
    numerik = [f for f in paket["fitur"] if f not in paket["encoders"]]
    hasil[numerik] = angka(data, numerik, paket["default"])
    for f, enc in paket["encoders"].items():
        teks = data[f].fillna(paket["default"][f]).astype(str)
        asing = ~teks.isin(enc.classes_)
        if asing.any():
            st.warning(f"{f}: {int(asing.sum())} nilai belum pernah dilihat model, diganti '{paket['default'][f]}'.")
            teks = teks.mask(asing, paket["default"][f])
        hasil[f] = enc.transform(teks)
    return hasil[paket["fitur"]]


def grafik_cm(cm):
    tampilkan_grafik(px.imshow(cm, x=LABEL, y=LABEL, text_auto=True, color_continuous_scale="Blues",
                               labels={"x": "Prediksi", "y": "Aktual"}))


def tampilkan_metrik(metrik):
    for kolom, (nama, nilai) in zip(st.columns(4), metrik.items()):
        kolom.metric(nama, f"{nilai:.2%}")


def satu_data():
    siapkan_halaman("Klasifikasi: Uji Satu Data")
    paket, _ = muat_model()
    data = unggah_csv(paket["fitur"], "kl_satu")
    if data is None:
        return
    baris = pilih_baris(data, "kl_satu_baris")
    peluang = paket["model"].predict_proba(siapkan(baris, paket))[0, 1]
    st.subheader("Hasil prediksi")
    st.metric("Prediksi", "Berisiko churn" if peluang > 0.5 else "Cenderung bertahan")
    st.write(f"Skor churn dari model: **{peluang:.1%}**")
    if "Churned" in baris.columns and baris["Churned"].iloc[0] in (0, 1):
        asli = int(baris["Churned"].iloc[0])
        cocok = (peluang > 0.5) == bool(asli)
        st.write(f"Label asli di file: **{LABEL[asli]}**. Prediksi model {'sesuai' if cocok else 'berbeda'}.")


def banyak_data():
    siapkan_halaman("Klasifikasi: Uji Banyak Data (CSV)")
    paket, _ = muat_model()
    data = unggah_csv(paket["fitur"], "kl_banyak")
    if data is None:
        return
    X = siapkan(data, paket)
    pred = paket["model"].predict(X)
    hasil = data.copy()
    hasil["Prediksi"] = np.take(LABEL, pred)
    hasil["Skor_Churn"] = paket["model"].predict_proba(X)[:, 1].round(4)

    a, b = st.columns(2)
    a.metric("Diprediksi churn", f"{int(pred.sum()):,}")
    b.metric("Diprediksi bertahan", f"{int((pred == 0).sum()):,}")

    # Kalau file punya label asli, kinerja pada data ini ikut dihitung
    if "Churned" in data.columns and data["Churned"].isin([0, 1]).all():
        y = data["Churned"].astype(int)
        st.subheader("Kinerja pada data yang diupload")
        tampilkan_metrik({"Accuracy": accuracy_score(y, pred),
                          "Precision": precision_score(y, pred, zero_division=0),
                          "Recall": recall_score(y, pred, zero_division=0),
                          "F1-score": f1_score(y, pred, zero_division=0)})
        grafik_cm(confusion_matrix(y, pred, labels=[0, 1]))
    tampilkan_hasil(hasil, "hasil_klasifikasi.csv")


def kinerja():
    siapkan_halaman("Klasifikasi: Kinerja Model")
    paket, info = muat_model()
    st.write("Diukur pada data test (20%) yang tidak dipakai saat training.")
    tampilkan_metrik(info["metrik"])
    grafik_cm(info["cm"])
    penting = pd.Series(paket["model"].feature_importances_, index=paket["fitur"]).sort_values().tail(10)
    tampilkan_grafik(px.bar(x=penting.values, y=penting.index, orientation="h",
                            labels={"x": "Importance", "y": "Fitur"}, title="10 fitur terpenting"))


def eda():
    siapkan_halaman("Klasifikasi: Ringkasan Data Training")
    df = muat_data()
    a, b, c = st.columns(3)
    a.metric("Jumlah pelanggan", f"{len(df):,}")
    b.metric("Persentase churn", f"{df['Churned'].mean():.1%}")
    c.metric("Nilai kosong", f"{int(df.isna().sum().sum()):,}")
    kolom = st.selectbox("Bandingkan churn berdasarkan", df.columns.drop("Churned"))
    data = df.assign(Status=df["Churned"].map({0: "Bertahan", 1: "Churn"}))
    tampilkan_grafik(px.histogram(data, x=kolom, color="Status", barmode="group", nbins=30))
