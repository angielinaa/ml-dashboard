import streamlit as st

from views import clustering, klasifikasi, regresi

st.set_page_config(page_title="ML Dashboard", layout="wide")


def beranda():
    st.title("Integrated Machine Learning Dashboard")
    st.write("Dashboard untuk menguji model yang sudah dilatih dengan **data baru**, "
             "baik satu data maupun satu file CSV sekaligus. Data training hanya dipakai untuk melatih model.")
    st.markdown("- **Klasifikasi**: prediksi pelanggan e-commerce churn atau tidak.\n"
                "- **Clustering**: segmentasi nasabah kartu kredit.\n"
                "- **Regresi**: prediksi nilai pembelian (PURCHASES) nasabah kartu kredit.\n\n"
                "Pilih halaman lewat menu di sisi kiri. Tema terang/gelap ada di menu pojok kanan atas.")


def cabang(modul, awalan):
    return [st.Page(modul.satu_data, title="Uji Satu Data", url_path=f"{awalan}-satu"),
            st.Page(modul.banyak_data, title="Uji Banyak Data (CSV)", url_path=f"{awalan}-banyak"),
            st.Page(modul.kinerja, title="Kinerja Model", url_path=f"{awalan}-kinerja"),
            st.Page(modul.eda, title="Ringkasan Data Training", url_path=f"{awalan}-eda")]


menu = st.navigation({
    "": [st.Page(beranda, title="Beranda", url_path="beranda", default=True)],
    "Klasifikasi": cabang(klasifikasi, "klasifikasi"),
    "Clustering": cabang(clustering, "clustering"),
    "Regresi": cabang(regresi, "regresi"),
})
menu.run()
