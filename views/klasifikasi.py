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
    siapkan_halaman("Klasifikasi")

    st.markdown("""
    <p style="color:#94A3B8; font-size:16px; margin-top:-12px;">
        Prediksi risiko churn pelanggan e-commerce menggunakan model
        Machine Learning yang telah dilatih.
    </p>
    """, unsafe_allow_html=True)

    st.markdown("---")

    paket, _ = muat_model()

    st.subheader("Input Data")
    st.caption("Unggah file CSV yang berisi data pelanggan untuk dianalisis.")

    data = unggah_csv(paket["fitur"], "kl_satu")

    if data is None:
        return

    st.markdown("---")

    st.subheader("Pilih Data Pelanggan")
    baris = pilih_baris(data, "kl_satu_baris")

    st.markdown("---")

    st.subheader("Hasil Analisis")

    peluang = paket["model"].predict_proba(siapkan(baris, paket))[0, 1]

    prediksi = "Berisiko Churn" if peluang > 0.5 else "Cenderung Bertahan"

    with st.container(border=True):
        st.markdown("**Hasil Prediksi Model**")

        st.title(prediksi)

        st.progress(float(peluang))

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Skor Churn",
                f"{peluang:.1%}"
            )

        with col2:
            st.metric(
                "Skor Bertahan",
                f"{1 - peluang:.1%}"
            )

        st.caption(
            "Prediksi menggunakan threshold 50%. "
            "Skor menunjukkan probabilitas churn menurut model."
        )

    if "Churned" in baris.columns and baris["Churned"].iloc[0] in (0, 1):

        asli = int(baris["Churned"].iloc[0])
        cocok = (peluang > 0.5) == bool(asli)

        st.markdown("---")
        st.subheader("Perbandingan dengan Label Asli")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Label Aktual", LABEL[asli])

        with col2:
            st.metric(
                "Kesesuaian Prediksi",
                "Sesuai" if cocok else "Tidak Sesuai"
            )



def banyak_data():
    siapkan_halaman("Klasifikasi: Uji Banyak Data")

    st.markdown("""
    <p style="color:#94A3B8; font-size:16px; margin-top:-12px;">
        Analisis risiko churn beberapa pelanggan sekaligus
        menggunakan file CSV.
    </p>
    """, unsafe_allow_html=True)

    st.markdown("---")

    paket, _ = muat_model()

    # INPUT DATA
    st.subheader("Input Data")
    st.caption(
        "Unggah file CSV yang berisi data pelanggan "
        "yang ingin diprediksi oleh model."
    )

    data = unggah_csv(paket["fitur"], "kl_banyak")

    if data is None:
        return

    st.markdown("---")

    # PROSES PREDIKSI
    st.subheader("Hasil Prediksi")

    X = siapkan(data, paket)
    pred = paket["model"].predict(X)

    hasil = data.copy()
    hasil["Prediksi"] = np.take(LABEL, pred)
    hasil["Skor_Churn"] = paket["model"].predict_proba(X)[:, 1].round(4)

    jumlah_churn = int(pred.sum())
    jumlah_bertahan = int((pred == 0).sum())
    total = len(pred)

    # RINGKASAN HASIL
    col1, col2, col3 = st.columns(3)

    with col1:
        with st.container(border=True):
            st.metric("Total Pelanggan", f"{total:,}")

    with col2:
        with st.container(border=True):
            st.metric(
                "Diprediksi Churn",
                f"{jumlah_churn:,}",
                delta=f"{jumlah_churn / total:.1%} dari total",
                delta_color="inverse"
            )

    with col3:
        with st.container(border=True):
            st.metric(
                "Diprediksi Bertahan",
                f"{jumlah_bertahan:,}",
                delta=f"{jumlah_bertahan / total:.1%} dari total"
            )

    # DISTRIBUSI PREDIKSI
    st.subheader("Distribusi Hasil Prediksi")

    distribusi = pd.DataFrame({
        "Status": ["Bertahan", "Churn"],
        "Jumlah": [jumlah_bertahan, jumlah_churn]
    })

    fig = px.pie(
        distribusi,
        names="Status",
        values="Jumlah",
        hole=0.55,
        color="Status",
        color_discrete_map={
            "Bertahan": "#3B82F6",
            "Churn": "#F97316"
        }
    )

    fig.update_traces(
        textposition="inside",
        textinfo="percent+label"
    )

    fig.update_layout(
        showlegend=False,
        margin=dict(t=20, b=20, l=20, r=20),
        height=350
    )

    tampilkan_grafik(fig)

    # EVALUASI JIKA LABEL ASLI TERSEDIA
    if "Churned" in data.columns and data["Churned"].isin([0, 1]).all():
        y = data["Churned"].astype(int)

        st.markdown("---")
        st.subheader("Evaluasi Model pada Data yang Diupload")

        st.caption(
            "Metrik berikut dihitung dengan membandingkan "
            "hasil prediksi dan label aktual dalam file CSV."
        )

        tampilkan_metrik({
            "Accuracy": accuracy_score(y, pred),
            "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0),
            "F1-score": f1_score(y, pred, zero_division=0)
        })

        with st.container(border=True):
            st.markdown("**Confusion Matrix**")
            grafik_cm(confusion_matrix(y, pred, labels=[0, 1]))

    # TABEL HASIL
    st.markdown("---")
    st.subheader("Detail Hasil Prediksi")

    st.caption(
        "Berikut hasil prediksi setiap pelanggan. "
        "Data lengkap dapat diunduh dalam format CSV."
    )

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
