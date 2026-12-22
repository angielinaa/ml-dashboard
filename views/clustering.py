import json

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

from utils.ui import ROOT, angka, pilih_baris, siapkan_halaman, tampilkan_grafik, tampilkan_hasil, unggah_csv


@st.cache_data
def muat_data():
    return pd.read_csv(ROOT / "data" / "CC_GENERAL.csv")


@st.cache_resource
def muat_model():
    paket = joblib.load(ROOT / "models" / "clustering.joblib")
    info = json.loads((ROOT / "models" / "clustering_metrik.json").read_text())
    return paket, info


def prediksi(data, paket):
    return paket["kmeans"].predict(paket["scaler"].transform(data[paket["fitur"]]))


def sebaran(data, label, paket, titik=None):
    """Titik data berwarna per cluster. `titik` (bintang) digambar paling akhir agar tampil di depan."""
    x, y = paket["fitur"]
    k = paket["kmeans"].n_clusters
    fig = px.scatter(data.assign(Cluster=label.astype(str)), x=x, y=y, color="Cluster",
                     category_orders={"Cluster": [str(i) for i in range(k)]}, render_mode="webgl")
    pusat = paket["scaler"].inverse_transform(paket["kmeans"].cluster_centers_)
    fig.add_trace(go.Scattergl(x=pusat[:, 0], y=pusat[:, 1], mode="markers+text", name="Pusat cluster",
                               text=[f"C{i}" for i in range(k)], textposition="top center",
                               marker=dict(symbol="x", size=11, color="gray", line=dict(width=2, color="white"))))
    if titik is not None:
        # Scattergl (sama dengan titik lain) agar tidak tertutup lapisan WebGL
        fig.add_trace(go.Scattergl(x=[titik[x]], y=[titik[y]], mode="markers", name="Data yang diuji",
                                   marker=dict(symbol="star", size=22, color="#facc15",
                                               line=dict(width=2, color="black"))))
    return fig


def tampilkan_metrik(metrik):
    for kolom, (nama, nilai) in zip(st.columns(3), metrik.items()):
        kolom.metric(nama, f"{nilai:,.4f}")


def satu_data():
    siapkan_halaman("Clustering: Uji Satu Data")
    paket, _ = muat_model()
    data = unggah_csv(paket["fitur"], "cl_satu")
    if data is None:
        return
    X = data.copy()
    X[paket["fitur"]] = angka(data, paket["fitur"], paket["default"])
    baris = pilih_baris(data, "cl_satu_baris")
    terpilih = X.loc[baris.index[0]]
    cluster = prediksi(X.loc[baris.index], paket)[0]
    st.subheader("Hasil clustering")
    st.metric("Masuk cluster", int(cluster))
    st.write("Bintang kuning adalah data yang diuji, titik lain adalah seluruh data di file yang diupload.")
    tampilkan_grafik(sebaran(X, prediksi(X, paket), paket, titik=terpilih))


def banyak_data():
    siapkan_halaman("Clustering: Uji Banyak Data (CSV)")
    paket, _ = muat_model()
    data = unggah_csv(paket["fitur"], "cl_banyak")
    if data is None:
        return
    X = data.copy()
    X[paket["fitur"]] = angka(data, paket["fitur"], paket["default"])
    label = prediksi(X, paket)
    tampilkan_grafik(sebaran(X, label, paket))

    st.subheader("Kualitas cluster pada data yang diupload")
    if 1 < len(set(label)) < len(label):
        skala = paket["scaler"].transform(X[paket["fitur"]])
        tampilkan_metrik({
            "Silhouette": silhouette_score(skala, label, sample_size=min(len(label), 10000), random_state=42),
            "Davies-Bouldin": davies_bouldin_score(skala, label),
            "Calinski-Harabasz": calinski_harabasz_score(skala, label)})
    else:
        st.write("Metrik butuh minimal 2 cluster berbeda dan jumlah data lebih banyak dari jumlah cluster.")
    tampilkan_hasil(data.assign(Cluster=label), "hasil_clustering.csv")


def kinerja():
    siapkan_halaman("Clustering: Kinerja Model")
    paket, info = muat_model()
    df = muat_data()
    st.write("Diukur pada data training.")
    tampilkan_metrik(info["metrik"])
    st.markdown("Silhouette: makin mendekati 1 makin baik. Davies-Bouldin: makin kecil makin baik. "
                "Calinski-Harabasz: makin besar makin baik.")
    banding = pd.DataFrame(info["perbandingan"])
    tampilkan_grafik(px.line(banding, x="k", y="Silhouette", markers=True, title="Silhouette tiap nilai k"))
    st.table(banding.set_index("k"))
    label = prediksi(df, paket)
    profil = df[paket["fitur"]].assign(Cluster=label).groupby("Cluster").mean().round(2)
    profil["Jumlah nasabah"] = pd.Series(label).value_counts()
    st.subheader("Profil tiap cluster")
    st.table(profil)


def eda():
    siapkan_halaman("Clustering: Ringkasan Data Training")
    df = muat_data()
    paket, _ = muat_model()
    a, b, c = st.columns(3)
    a.metric("Jumlah nasabah", f"{len(df):,}")
    b.metric("Jumlah kolom", df.shape[1])
    c.metric("Nilai kosong", int(df.isna().sum().sum()))
    kolom = st.selectbox("Pilih kolom", df.select_dtypes("number").columns)
    tampilkan_grafik(px.histogram(df, x=kolom, nbins=50))
    st.subheader("Sebaran cluster pada data training")
    tampilkan_grafik(sebaran(df, prediksi(df, paket), paket))
