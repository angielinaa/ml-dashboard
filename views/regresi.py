import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from utils.ui import ROOT, angka, pilih_baris, siapkan_halaman, tampilkan_grafik, tampilkan_hasil, unggah_csv

BERKAS = ROOT / "models" / "regresi.joblib"


@st.cache_data
def muat_data():
    return pd.read_csv(ROOT / "data" / "CC_GENERAL.csv")


def _muat(judul):
    siapkan_halaman(judul)
    if not BERKAS.exists():
        st.info("Model regresi belum tersedia. Jalankan training/export_regresi.py lebih dulu.")
        return None, None
    info = json.loads((ROOT / "models" / "regresi_metrik.json").read_text())
    return joblib.load(BERKAS), info


def tampilkan_metrik(metrik):
    for kolom, (nama, nilai) in zip(st.columns(3), metrik.items()):
        kolom.metric(nama, f"{nilai:,.4f}")


def grafik_aktual_prediksi(aktual, prediksi):
    batas = [min(min(aktual), min(prediksi)), max(max(aktual), max(prediksi))]
    fig = px.scatter(x=aktual, y=prediksi, labels={"x": "Aktual", "y": "Prediksi"}, opacity=0.5,
                     render_mode="webgl")
    fig.add_trace(go.Scattergl(x=batas, y=batas, mode="lines", name="Prediksi ideal",
                               line=dict(dash="dash", color="gray")))
    tampilkan_grafik(fig)


def satu_data():
    paket, _ = _muat("Regresi: Uji Satu Data")
    if paket is None:
        return
    data = unggah_csv(paket["fitur"], "rg_satu")
    if data is None:
        return
    baris = pilih_baris(data, "rg_satu_baris")
    hasil = paket["model"].predict(angka(baris, paket["fitur"], paket["default"]))[0]
    st.subheader("Hasil prediksi")
    st.metric(f"Prediksi {paket['target']}", f"{hasil:,.2f}")
    aktual = pd.to_numeric(baris.get(paket["target"]), errors="coerce")
    if aktual is not None and aktual.notna().all():
        st.write(f"{paket['target']} sebenarnya di file: **{aktual.iloc[0]:,.2f}**. "
                 f"Selisih: **{hasil - aktual.iloc[0]:,.2f}**.")


def banyak_data():
    paket, _ = _muat("Regresi: Uji Banyak Data (CSV)")
    if paket is None:
        return
    data = unggah_csv(paket["fitur"], "rg_banyak")
    if data is None:
        return
    pred = paket["model"].predict(angka(data, paket["fitur"], paket["default"]))
    hasil = data.assign(**{f"Prediksi_{paket['target']}": pred.round(2)})

    # Kalau file punya nilai asli, kinerja pada data ini ikut dihitung
    if paket["target"] in data.columns:
        aktual = pd.to_numeric(data[paket["target"]], errors="coerce")
        ada = aktual.notna()
        if ada.sum() > 1:
            st.subheader("Kinerja pada data yang diupload")
            tampilkan_metrik({"R2": r2_score(aktual[ada], pred[ada]),
                              "RMSE": float(np.sqrt(mean_squared_error(aktual[ada], pred[ada]))),
                              "MAE": mean_absolute_error(aktual[ada], pred[ada])})
            grafik_aktual_prediksi(aktual[ada].tolist(), pred[ada].tolist())
    tampilkan_hasil(hasil, "hasil_regresi.csv")


def kinerja():
    paket, info = _muat("Regresi: Kinerja Model")
    if paket is None:
        return
    st.write(f"Model yang dipakai: Decision Tree Regressor, skenario **{paket['skenario']}** "
             f"({len(paket['fitur'])} fitur). Diukur pada data test (20%).")
    tampilkan_metrik(paket["metrik"])
    st.markdown("R2: makin dekat 1 makin baik. RMSE dan MAE: makin kecil makin baik.")
    st.subheader("Perbandingan skenario")
    banding = pd.DataFrame(info["perbandingan"])
    tampilkan_grafik(px.bar(banding, x="Skenario", y="R2", text_auto=".4f"))
    st.table(banding.set_index("Skenario"))
    st.subheader("Aktual vs prediksi (data test)")
    grafik_aktual_prediksi(info["aktual"], info["prediksi"])
    penting = pd.Series(info["importance"]).sort_values()
    tampilkan_grafik(px.bar(x=penting.values, y=penting.index, orientation="h",
                            labels={"x": "Importance", "y": "Fitur"}, title="Fitur yang dipakai model"))


def eda():
    paket, _ = _muat("Regresi: Ringkasan Data Training")
    if paket is None:
        return
    df = muat_data()
    a, b, c = st.columns(3)
    a.metric("Jumlah nasabah", f"{len(df):,}")
    b.metric("Jumlah kolom", df.shape[1])
    c.metric("Nilai kosong", int(df.isna().sum().sum()))
    tampilkan_grafik(px.histogram(df, x=paket["target"], nbins=50, title=f"Distribusi {paket['target']}"))
    korelasi = df.select_dtypes("number").corr()[paket["target"]].drop(paket["target"]).sort_values()
    tampilkan_grafik(px.bar(x=korelasi.values, y=korelasi.index, orientation="h",
                            labels={"x": "Korelasi", "y": "Fitur"}, title=f"Korelasi fitur dengan {paket['target']}"))
    st.write("ONEOFF_PURCHASES dan INSTALLMENTS_PURCHASES tidak dipakai sebagai fitur karena "
             "jumlah keduanya hampir sama dengan PURCHASES (target leakage).")
