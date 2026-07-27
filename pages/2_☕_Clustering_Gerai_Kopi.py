import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt
import os

st.set_page_config(page_title="Clustering Gerai Kopi", page_icon="☕", layout="wide")

st.title("☕ Analisis Klaster Lokasi Gerai Kopi dan Deteksi Zona Sepi")

st.markdown("""
Halaman ini menganalisis persebaran lokasi gerai kopi menggunakan algoritma **K-Means
Clustering** berdasarkan koordinat (x, y), kepadatan populasi, arus lalu lintas, dan jumlah
kompetitor di sekitarnya. Setiap klaster kemudian diklasifikasikan sebagai zona **Ramai**
atau **Sepi** berdasarkan skor aktivitas (kombinasi kepadatan populasi dan arus lalu lintas
relatif terhadap seluruh data).
""")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")


@st.cache_resource
def load_artifacts():
    kmeans = joblib.load(os.path.join(MODELS_DIR, "kmeans_model.pkl"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "coffee_scaler.pkl"))
    features = joblib.load(os.path.join(MODELS_DIR, "coffee_features.pkl"))
    zone_map = joblib.load(os.path.join(MODELS_DIR, "coffee_zone_map.pkl"))
    df = pd.read_csv(os.path.join(MODELS_DIR, "coffee_clustered.csv"))
    with open(os.path.join(MODELS_DIR, "coffee_cluster_summary.json")) as f:
        summary = json.load(f)
    return kmeans, scaler, features, zone_map, df, summary


kmeans, scaler, FEATURES, zone_map, df, summary = load_artifacts()

# ------------------------------------------------------------------
# Bagian 1: Ringkasan
# ------------------------------------------------------------------
st.header("📊 Ringkasan Clustering")

col1, col2, col3 = st.columns(3)
col1.metric("Jumlah Klaster Optimal (k)", summary["best_k"])
col2.metric("Total Lokasi", len(df))
col3.metric("Zona Sepi Terdeteksi", int((df["zone_status"] == "Sepi").sum()))

with st.expander("Lihat Silhouette Score per jumlah klaster (k)"):
    sil_df = pd.DataFrame(list(summary["silhouette_scores"].items()),
                           columns=["k", "Silhouette Score"])
    st.dataframe(sil_df, use_container_width=True, hide_index=True)
    st.caption("k dipilih berdasarkan silhouette score tertinggi.")

# ------------------------------------------------------------------
# Bagian 2: Visualisasi Scatter Plot
# ------------------------------------------------------------------
st.header("🗺️ Visualisasi Klaster (Koordinat X, Y)")

fig, ax = plt.subplots(figsize=(9, 7))
palette = plt.cm.get_cmap("tab10", df["cluster"].nunique())

for cluster_id in sorted(df["cluster"].unique()):
    subset = df[df["cluster"] == cluster_id]
    zona = zone_map[cluster_id] if cluster_id in zone_map else zone_map.get(str(cluster_id), "N/A")
    marker = "x" if zona == "Sepi" else "o"
    ax.scatter(subset["x"], subset["y"], s=15, alpha=0.6,
               color=palette(cluster_id), marker=marker,
               label=f"Klaster {cluster_id} ({zona})")

ax.set_xlabel("Koordinat X (longitude-like)")
ax.set_ylabel("Koordinat Y (latitude-like)")
ax.set_title("Sebaran Gerai Kopi per Klaster (marker 'x' = Zona Sepi)")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
st.pyplot(fig)

st.caption("Penanda **'x'** menunjukkan lokasi pada klaster yang tergolong **Zona Sepi**, "
           "sedangkan lingkaran **'o'** menunjukkan **Zona Ramai**.")

# ------------------------------------------------------------------
# Bagian 3: Ringkasan tiap klaster
# ------------------------------------------------------------------
st.header("📋 Karakteristik Tiap Klaster")
cluster_summary_df = pd.DataFrame(summary["cluster_summary"])
st.dataframe(cluster_summary_df, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------
# Bagian 4: Prediksi lokasi baru
# ------------------------------------------------------------------
st.header("📍 Cek Klaster & Status Zona untuk Lokasi Baru")

c1, c2, c3 = st.columns(3)
with c1:
    x_new = st.number_input("Koordinat X", min_value=0.0, max_value=100.0, value=50.0)
    y_new = st.number_input("Koordinat Y", min_value=0.0, max_value=100.0, value=50.0)
with c2:
    pop_density = st.number_input("Population Density", min_value=0.0, value=2000.0, step=100.0)
    traffic = st.number_input("Traffic Flow", min_value=0.0, value=800.0, step=50.0)
with c3:
    competitors = st.number_input("Jumlah Kompetitor di Sekitar", min_value=0, max_value=20, value=1)

if st.button("🔍 Analisis Lokasi", type="primary"):
    input_df = pd.DataFrame([[x_new, y_new, pop_density, traffic, competitors]], columns=FEATURES)
    input_scaled = scaler.transform(input_df)
    cluster_pred = int(kmeans.predict(input_scaled)[0])
    zona_pred = zone_map[cluster_pred] if cluster_pred in zone_map else zone_map.get(str(cluster_pred), "N/A")

    if zona_pred == "Sepi":
        st.error(f"⚠️ Lokasi ini termasuk **Klaster {cluster_pred}**, tergolong **Zona SEPI**. "
                  "Pertimbangkan kembali sebelum membuka gerai kopi di lokasi ini.")
    else:
        st.success(f"✅ Lokasi ini termasuk **Klaster {cluster_pred}**, tergolong **Zona RAMAI**. "
                   "Lokasi ini berpotensi baik untuk membuka gerai kopi.")
