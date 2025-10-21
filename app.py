import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import tempfile
import joblib
from pathlib import Path

# === Import modul internal ===
# Kita tidak lagi butuh clustering untuk sentimen, jadi bisa dihapus jika mau
from pipeline.parser import JSONParser
from pipeline.preprocess import run_preprocess
# SentimentEngine tidak perlu diimpor di sini lagi karena modelnya sudah jadi

# === Konfigurasi Streamlit ===
st.set_page_config(page_title="Sentiment Analysis Dashboard", layout="wide")

# === Definisi Global ===
# PINDAHKAN SENTIMENT_MAP KE SINI (LINGKUP GLOBAL)
SENTIMENT_MAP = {0: "Negatif", 1: "Netral", 2: "Positif"}

st.title("Sentiment Analysis Pipeline")
st.write("Unggah file JSON hasil scraping untuk menjalankan analisis sentimen secara otomatis menggunakan model yang telah dilatih.")

# === Sidebar ===
st.sidebar.header("⚙️ Pengaturan Analisis")
# Opsi clustering tidak lagi relevan untuk sentimen, kita sederhanakan
st.sidebar.info("Model sentimen akan dimuat secara otomatis.")
run_button = st.sidebar.button("🚀 Jalankan Analisis")

# === File uploader ===
uploaded_file = st.file_uploader("Unggah file JSON berisi komentar/tweet", type=["json"])

# Definisikan path yang akan digunakan
data_dir = Path("data/processed")
data_dir.mkdir(parents=True, exist_ok=True)
MODEL_PATH = Path("models/sentiment_model.pkl")

# ====================================================
# 🚀 FULL PIPELINE (VERSI BARU YANG AKURAT)
# ====================================================
def run_full_pipeline(json_path: str) -> pd.DataFrame:
    # --- 1. PARSING ---
    st.info("📥 Memulai parsing file JSON...")
    parser = JSONParser(json_path, data_dir / "parsed_comments.pkl")
    parsed_comments = parser.parse()

    if not parsed_comments:
        st.error("❌ Tidak ada teks yang berhasil diparse dari file JSON.")
        return pd.DataFrame()

    # --- 2. PREPROCESSING ---
    st.info("🧹 Membersihkan & men-tokenisasi teks...")
    tokens_path = data_dir / "tokens.pkl"
    # Jalankan preprocessing, pastikan menggunakan bahasa 'id'
    run_preprocess(str(parser.output_path), str(tokens_path), lang='id')

    # Muat token dan gabungkan kembali menjadi string bersih untuk diprediksi
    all_tokens = joblib.load(tokens_path)
    docs = [" ".join(toks) for toks in all_tokens if toks]

    if not docs:
        st.error("❌ Tidak ada teks yang valid setelah proses preprocessing.")
        return pd.DataFrame()
        
    # --- 3. MEMUAT MODEL & PREDIKSI SENTIMEN (BAGIAN BARU) ---
    st.info(f"🧠 Memuat model sentimen dari: {MODEL_PATH}...")
    try:
        sentiment_model = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        st.error(f"❌ Model sentimen ({MODEL_PATH}) tidak ditemukan!")
        st.error("Pastikan Anda sudah menjalankan 'python models/train_sentiment_model.py' terlebih dahulu.")
        return pd.DataFrame()
    
    st.info(f"💡 Memprediksi sentimen untuk {len(docs)} komentar...")
    sentiment_codes = sentiment_model.predict(docs)

    # --- 4. MEMBUAT HASIL AKHIR ---
    st.info("📊 Menyusun hasil akhir...")
    # SENTIMENT_MAP sekarang diambil dari lingkup global
    
    df = pd.DataFrame({
        "text": docs,
        "sentiment_code": sentiment_codes,
    })
    df["sentiment_label"] = df["sentiment_code"].map(SENTIMENT_MAP)
    
    return df

# ====================================================
# 🚦 EKSEKUSI PIPELINE DI STREAMLIT
# ====================================================
if run_button and uploaded_file:
    # Simpan file yang diunggah sementara untuk diproses
    with tempfile.NamedTemporaryFile(delete=False, suffix=".json") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    with st.spinner("🚧 Pipeline analisis sentimen sedang berjalan..."):
        df_result = run_full_pipeline(tmp_path)

    if not df_result.empty:
        st.success("✅ Analisis sentimen selesai!")

        # --- TAMPILKAN METRICS ---
        st.subheader("Ringkasan Hasil Analisis")
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Komentar Dianalisis", len(df_result))
        
        # Hitung sentimen dominan
        dominant_sentiment_code = df_result["sentiment_code"].mode()
        if not dominant_sentiment_code.empty:
            dominant_sentiment_label = SENTIMENT_MAP.get(dominant_sentiment_code[0], "N/A")
            col2.metric("Sentimen Dominan", dominant_sentiment_label)
        else:
            col2.metric("Sentimen Dominan", "N/A")
            
        col3.metric("Jumlah Kategori Sentimen", df_result["sentiment_label"].nunique())

        # --- PIE CHART Distribusi Sentimen ---
        st.subheader("Distribusi Sentimen")
        sentiment_counts = df_result["sentiment_label"].value_counts().reset_index()
        sentiment_counts.columns = ["Sentimen", "Jumlah"]
        
        fig_pie = px.pie(sentiment_counts, values="Jumlah", names="Sentimen",
                         title="Proporsi Sentimen Positif, Netral, dan Negatif",
                         color="Sentimen",
                         color_discrete_map={
                             "Positif": "#28a745",
                             "Netral": "#ffc107",
                             "Negatif": "#dc3545"
                         })
        st.plotly_chart(fig_pie, use_container_width=True)

        # --- DATA TABLE ---
        st.subheader("📜 Detail Komentar dan Hasil Sentimen")
        st.dataframe(df_result, use_container_width=True)
    else:
        # Pesan error sudah ditampilkan di dalam fungsi pipeline
        pass

elif not uploaded_file:
    st.warning("👆 Silakan unggah file JSON dan tekan **Jalankan Analisis** di sidebar untuk memulai.")

