import base64
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
CONTOH = "https://github.com/viscaayu97gmailcom-ai/ml-dashboard/tree/main/contoh"

# Tema terang/gelap memakai menu bawaan Streamlit (pojok kanan atas).
# CSS di bawah hanya merapikan tampilan agar tanpa tombol.
CSS = """
<style>
[data-testid="stNumberInput"] button { display: none; }
[data-testid="stFileUploaderDropzone"] button {
    background: transparent; border: none; box-shadow: none; padding: 0;
    color: inherit; text-decoration: underline; }
a.unduh { text-decoration: underline; }
</style>
"""


def siapkan_halaman(judul):
    st.markdown(CSS, unsafe_allow_html=True)
    st.title(judul)


def unggah_csv(wajib, key):
    """Upload CSV data baru lalu cek kolomnya. Mengembalikan None kalau belum siap."""
    file = st.file_uploader("Upload CSV data baru", type="csv", key=key)
    if file is None:
        st.write("Upload file CSV berisi data baru yang ingin diuji. Kolom wajib:")
        st.code(", ".join(wajib), language=None)
        st.markdown(f"Belum punya file? Pakai contoh di [folder contoh/ pada GitHub]({CONTOH}).")
        return None
    try:
        data = pd.read_csv(file)
    except Exception as e:
        st.error(f"File tidak bisa dibaca: {e}")
        return None
    kurang = [k for k in wajib if k not in data.columns]
    if kurang or data.empty:
        st.error("Data kosong atau kolom kurang: " + ", ".join(kurang))
        return None
    st.caption(f"{file.name}: {len(data):,} baris, {data.shape[1]} kolom")
    return data


def pilih_baris(data, key):
    """Pilih satu baris dari CSV yang diupload dan tampilkan isinya."""
    if len(data) == 1:
        nomor = 1
    else:
        nomor = st.number_input(f"Uji baris ke- (1 sampai {len(data):,})", 1, len(data), 1, key=key)
    baris = data.iloc[[int(nomor) - 1]]
    st.subheader("Data yang diuji")
    tampil = baris.T.reset_index()
    tampil.columns = ["Kolom", "Nilai"]
    st.table(tampil.astype(str))
    return baris


def angka(data, kolom, default):
    """Ubah kolom menjadi angka; nilai kosong/salah diisi nilai default training."""
    hasil = data[kolom].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    jumlah = int(hasil.isna().sum().sum())
    if jumlah:
        st.warning(f"{jumlah} nilai kosong/tidak valid diisi dengan nilai default dari data training.")
    return hasil.fillna(default)


def tampilkan_grafik(fig):
    st.plotly_chart(fig, config={"displayModeBar": False})


def tampilkan_hasil(data, nama_file):
    st.write(f"{len(data):,} baris diproses. Contoh 20 baris pertama:")
    st.table(data.head(20))
    isi = base64.b64encode(data.to_csv(index=False).encode()).decode()
    st.markdown(f'<a class="unduh" download="{nama_file}" href="data:text/csv;base64,{isi}">'
                "Unduh hasil lengkap (CSV)</a>", unsafe_allow_html=True)
