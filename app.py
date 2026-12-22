import streamlit as st

from views import clustering, klasifikasi, regresi

st.set_page_config(
    page_title="ML Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================
# CUSTOM CSS
# ==============================

st.markdown("""
<style>

/* Main background */
.stApp {
    background: #0B1120;
    color: #E2E8F0;
}

/* Main content */
.block-container {
    padding: 2.5rem 3rem;
    max-width: 1500px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #111827;
    border-right: 1px solid #263449;
}

[data-testid="stSidebar"] h1 {
    color: #F8FAFC;
    font-size: 24px;
    font-weight: 800;
}

/* Sidebar navigation */
[data-testid="stSidebarNav"] {
    padding-top: 1rem;
}

[data-testid="stSidebarNav"] a {
    border-radius: 10px;
    margin: 4px 0;
    padding: 10px 14px;
}

[data-testid="stSidebarNav"] a:hover {
    background: #263449;
}

/* Headings */
h1, h2, h3 {
    color: #F8FAFC !important;
}

/* Paragraph */
p {
    color: #CBD5E1;
}

/* Hero section */
.hero {
    padding: 38px;
    border-radius: 20px;
    background: linear-gradient(120deg, #172554, #312E81, #4C1D95);
    border: 1px solid #4338CA;
    margin-bottom: 30px;
}

.hero-label {
    color: #C4B5FD;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.hero h1 {
    color: white !important;
    font-size: 38px;
    margin: 12px 0;
}

.hero p {
    color: #DDD6FE;
    font-size: 16px;
    line-height: 1.7;
}

/* Feature cards */
.feature-card {
    background: #172033;
    border: 1px solid #293750;
    border-radius: 16px;
    padding: 24px;
    min-height: 210px;
    transition: 0.2s ease;
}

.feature-card:hover {
    border-color: #818CF8;
    transform: translateY(-3px);
}

.feature-icon {
    font-size: 30px;
    margin-bottom: 14px;
}

.feature-card h3 {
    font-size: 19px;
    margin-bottom: 10px;
}

.feature-card p {
    color: #94A3B8;
    font-size: 14px;
    line-height: 1.6;
}

/* Info box */
.info-box {
    background: #172033;
    border: 1px solid #293750;
    border-left: 4px solid #818CF8;
    padding: 18px 22px;
    border-radius: 10px;
    margin-top: 24px;
}

.info-box p {
    margin: 0;
    color: #CBD5E1;
}

/* Divider */
hr {
    border-color: #293750;
}

</style>
""", unsafe_allow_html=True)


# ==============================
# BERANDA
# ==============================


def beranda():

    st.markdown("""
    <div class="hero">
        <div class="hero-label">MACHINE LEARNING PLATFORM</div>
        <h1>Integrated ML Dashboard</h1>
        <p>
            Platform untuk menguji dan mengevaluasi model Machine Learning
            menggunakan data baru secara interaktif.
            Jelajahi model klasifikasi, clustering, dan regresi
            dalam satu dashboard.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Explore Machine Learning")

    st.markdown("Pilih metode analisis yang ingin kamu gunakan.")

    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        st.markdown("""
        <div class="feature-card">
            <h3>Klasifikasi</h3>
            <p>
                Memprediksi apakah pelanggan e-commerce
                berpotensi mengalami churn atau tidak.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="feature-card">
            <h3>Clustering</h3>
            <p>
                Mengelompokkan nasabah kartu kredit
                berdasarkan karakteristik dan perilaku transaksi.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="feature-card">
            <h3>Regresi</h3>
            <p>
                Memperkirakan nilai pembelian nasabah
                kartu kredit berdasarkan data yang tersedia.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.subheader("About This Dashboard")

    st.markdown("""
    <div class="info-box">
        <p>
            <b>How to use:</b> Pilih salah satu metode pada sidebar.
            Kamu dapat menguji satu data secara langsung,
            mengunggah banyak data melalui CSV, melihat kinerja model,
            dan mengeksplorasi ringkasan data training.
        </p>
    </div>
    """, unsafe_allow_html=True)





# ==============================
# NAVIGATION
# ==============================

def cabang(modul, awalan):
    return [
        st.Page(
            modul.satu_data,
            title="Uji Satu Data",
            icon=":material/analytics:",
            url_path=f"{awalan}-satu"
        ),
        st.Page(
            modul.banyak_data,
            title="Uji Banyak Data (CSV)",
            icon=":material/upload_file:",
            url_path=f"{awalan}-banyak"
        ),
        st.Page(
            modul.kinerja,
            title="Kinerja Model",
            icon=":material/monitoring:",
            url_path=f"{awalan}-kinerja"
        ),
        st.Page(
            modul.eda,
            title="Ringkasan Data Training",
            icon=":material/insights:",
            url_path=f"{awalan}-eda"
        )
    ]


# Halaman Beranda
halaman_beranda = st.Page(
    beranda,
    title="Beranda",
    icon=":material/home:",
    url_path="beranda",
    default=True
)

# Halaman setiap metode
halaman_klasifikasi = cabang(klasifikasi, "klasifikasi")
halaman_clustering = cabang(clustering, "clustering")
halaman_regresi = cabang(regresi, "regresi")


# Daftarkan semua halaman, tetapi sembunyikan navigasi bawaan
menu = st.navigation(
    [
        halaman_beranda,
        *halaman_klasifikasi,
        *halaman_clustering,
        *halaman_regresi
    ],
    position="hidden"
)


# ==============================
# CUSTOM SIDEBAR
# ==============================

with st.sidebar:

    st.markdown("## ML Dashboard")
    st.markdown("---")

    # Beranda
    st.page_link(
        halaman_beranda,
        label="Beranda",
        icon=":material/home:"
    )

    st.markdown("")

    # Klasifikasi
    with st.expander("Klasifikasi", expanded=False):
        for halaman in halaman_klasifikasi:
            st.page_link(halaman)

    # Clustering
    with st.expander("Clustering", expanded=False):
        for halaman in halaman_clustering:
            st.page_link(halaman)

    # Regresi
    with st.expander("Regresi", expanded=False):
        for halaman in halaman_regresi:
            st.page_link(halaman)


# Jalankan halaman aktif
menu.run()
