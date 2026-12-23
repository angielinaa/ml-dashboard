import streamlit as st

from views import clustering, klasifikasi, regresi

st.set_page_config(
    page_title="ML Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==============================
# THEME SETTINGS
# ==============================

light_mode = st.sidebar.toggle(
    "Light Mode",
    value=False,
    help="Aktifkan untuk menggunakan tampilan terang."
)

if light_mode:
    theme = {
        "bg": "#F1F5F9",
        "sidebar": "#FFFFFF",
        "text": "#1E293B",
        "muted": "#475569",
        "card": "#FFFFFF",
        "border": "#CBD5E1",
        "hero1": "#DBEAFE",
        "hero2": "#CCFBF1",
        "hero_text": "#0F172A",
        "accent": "#0F766E",
        "hover": "#E0F2FE",
    }
else:
    theme = {
        "bg": "#0F172A",
        "sidebar": "#111827",
        "text": "#E2E8F0",
        "muted": "#94A3B8",
        "card": "#1E293B",
        "border": "#334155",
        "hero1": "#1E3A5F",
        "hero2": "#134E4A",
        "hero_text": "#F8FAFC",
        "accent": "#2DD4BF",
        "hover": "#263B50",
    }


# ==============================
# CUSTOM CSS
# ==============================

css = """
<style>

.stApp {
    background: __BG__;
    color: __TEXT__;
}

.block-container {
    padding: 2.5rem 3rem;
    max-width: 1500px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: __SIDEBAR__;
    border-right: 1px solid __BORDER__;
}

[data-testid="stSidebar"] * {
    color: __TEXT__;
}

/* Sidebar menu */
[data-testid="stSidebar"] [data-testid="stExpander"] {
    background: __CARD__;
    border: 1px solid __BORDER__;
    border-radius: 12px;
    margin-bottom: 10px;
}

[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover {
    background: __HOVER__;
    border-radius: 10px;
}

[data-testid="stSidebar"] a {
    border-radius: 8px;
}

/* Headings */
h1, h2, h3 {
    color: __TEXT__ !important;
}

/* Paragraph */
p {
    color: __MUTED__;
}

/* Hero */
.hero {
    padding: 38px;
    border-radius: 20px;
    background: linear-gradient(120deg, __HERO1__, __HERO2__);
    border: 1px solid __ACCENT__;
    margin-bottom: 30px;
}

.hero-label {
    color: __ACCENT__;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.hero h1 {
    color: __HERO_TEXT__ !important;
    font-size: 38px;
    margin: 12px 0;
}

.hero p {
    color: __HERO_TEXT__;
    font-size: 16px;
    line-height: 1.7;
}

/* Feature cards */
.feature-card {
    background: __CARD__;
    border: 1px solid __BORDER__;
    border-radius: 16px;
    padding: 24px;
    min-height: 210px;
    transition: 0.2s ease;
}

.feature-card:hover {
    border-color: __ACCENT__;
    transform: translateY(-3px);
}

.feature-card h3 {
    font-size: 19px;
    margin-bottom: 10px;
}

.feature-card p {
    color: __MUTED__;
    font-size: 14px;
    line-height: 1.6;
}

/* Info box */
.info-box {
    background: __CARD__;
    border: 1px solid __BORDER__;
    border-left: 4px solid __ACCENT__;
    padding: 18px 22px;
    border-radius: 10px;
    margin-top: 24px;
}

.info-box p {
    margin: 0;
    color: __TEXT__;
}

hr {
    border-color: __BORDER__;
}


/* ==============================
   STREAMLIT COMPONENT FIX
============================== */

/* Expander sidebar */
[data-testid="stSidebar"] [data-testid="stExpander"] summary {
    background: __CARD__ !important;
    color: __TEXT__ !important;
}

[data-testid="stSidebar"] [data-testid="stExpander"] summary p,
[data-testid="stSidebar"] [data-testid="stExpander"] summary span {
    color: __TEXT__ !important;
    font-weight: 600;
}

/* Sidebar links */
[data-testid="stSidebar"] a,
[data-testid="stSidebar"] a p {
    color: __TEXT__ !important;
}

/* Main text */
.stMarkdown p,
.stCaption,
label,
[data-testid="stWidgetLabel"] p {
    color: __TEXT__ !important;
}

/* File uploader */
[data-testid="stFileUploader"] section {
    background: __CARD__ !important;
    border: 1px solid __BORDER__ !important;
}

[data-testid="stFileUploader"] section,
[data-testid="stFileUploader"] section * {
    color: __TEXT__ !important;
}

/* Input fields */
.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    background: __CARD__ !important;
    color: __TEXT__ !important;
    border-color: __BORDER__ !important;
}

/* Buttons */
.stButton button {
    background: __CARD__;
    color: __TEXT__;
    border: 1px solid __BORDER__;
}

.stButton button:hover {
    border-color: __ACCENT__;
    color: __ACCENT__;
}

/* Dataframe and tables */
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    color: __TEXT__;
}



/* ==============================
   FIX FILE CHIP TEXT
============================== */

/* Nama file */
[data-testid="stFileChipName"],
[data-testid="stFileChipName"] div {
    color: __TEXT__ !important;
    opacity: 1 !important;
    -webkit-text-fill-color: __TEXT__ !important;
}

/* Ukuran file */
[data-testid="stFileChipSize"],
[data-testid="stFileChipSize"] * {
    color: __MUTED__ !important;
    opacity: 1 !important;
    -webkit-text-fill-color: __MUTED__ !important;
}

/* Background file chip */
[data-testid="stFileChip"] {
    background: __CARD__ !important;
    border: 1px solid __BORDER__ !important;
}


</style>
"""

for key, value in theme.items():
    css = css.replace(f"__{key.upper()}__", value)

st.markdown(css, unsafe_allow_html=True)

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
