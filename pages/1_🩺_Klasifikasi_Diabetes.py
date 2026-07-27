import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns
import os

st.set_page_config(page_title="Klasifikasi Diabetes", page_icon="🩺", layout="wide")

st.title("🩺 Prediksi Risiko Diabetes Berdasarkan Data Pasien")

st.markdown("""
Halaman ini menampilkan hasil klasifikasi status diabetes pasien menggunakan tiga algoritma
supervised learning: **KNN**, **Naive Bayes**, dan **Decision Tree**, yang dilatih pada
dataset *Pima Indians Diabetes Database*. Nilai 0 pada kolom Glucose, BloodPressure,
SkinThickness, Insulin, dan BMI ditangani sebagai *missing value* dan diisi dengan median
karena secara medis nilai tersebut tidak mungkin nol.
""")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")


@st.cache_resource
def load_artifacts():
    knn = joblib.load(os.path.join(MODELS_DIR, "knn_model.pkl"))
    nb = joblib.load(os.path.join(MODELS_DIR, "nb_model.pkl"))
    dt = joblib.load(os.path.join(MODELS_DIR, "dt_model.pkl"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    features = joblib.load(os.path.join(MODELS_DIR, "diabetes_features.pkl"))
    with open(os.path.join(MODELS_DIR, "diabetes_metrics.json")) as f:
        metrics = json.load(f)
    return {"KNN": knn, "Naive Bayes": nb, "Decision Tree": dt}, scaler, features, metrics


models, scaler, FEATURES, metrics = load_artifacts()

# ------------------------------------------------------------------
# Bagian 1: Metrik Evaluasi Model
# ------------------------------------------------------------------
st.header("📈 Metrik Evaluasi Model")

metrics_df = pd.DataFrame(metrics).T[["accuracy", "precision", "recall", "f1_score"]]
metrics_df.columns = ["Akurasi", "Precision", "Recall", "F1-Score"]
st.dataframe(metrics_df.style.format("{:.4f}").highlight_max(axis=0, color="lightgreen"),
             use_container_width=True)

col1, col2, col3 = st.columns(3)
for col, name in zip([col1, col2, col3], models.keys()):
    with col:
        st.metric(f"Akurasi - {name}", f"{metrics[name]['accuracy']*100:.2f}%")

# ------------------------------------------------------------------
# Bagian 2: Confusion Matrix
# ------------------------------------------------------------------
st.header("🔎 Confusion Matrix")

cm_cols = st.columns(3)
for col, name in zip(cm_cols, models.keys()):
    with col:
        st.subheader(name)
        cm = np.array(metrics[name]["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(4, 3.5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=["Tidak Diabetes", "Diabetes"],
                    yticklabels=["Tidak Diabetes", "Diabetes"], ax=ax)
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
        st.pyplot(fig)

# ------------------------------------------------------------------
# Bagian 3: Prediksi Interaktif
# ------------------------------------------------------------------
st.header("🧪 Coba Prediksi")

st.markdown("Pilih model dan masukkan data pasien untuk memprediksi status diabetes.")

model_choice = st.selectbox("Pilih Model", list(models.keys()))

c1, c2, c3, c4 = st.columns(4)
with c1:
    pregnancies = st.number_input("Pregnancies (jumlah kehamilan)", min_value=0, max_value=20, value=1)
    glucose = st.number_input("Glucose", min_value=0, max_value=300, value=120)
with c2:
    blood_pressure = st.number_input("Blood Pressure", min_value=0, max_value=200, value=70)
    skin_thickness = st.number_input("Skin Thickness", min_value=0, max_value=100, value=20)
with c3:
    insulin = st.number_input("Insulin", min_value=0, max_value=900, value=79)
    bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0, step=0.1)
with c4:
    dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5, step=0.01)
    age = st.number_input("Age", min_value=1, max_value=120, value=30)

if st.button("🔮 Prediksi", type="primary"):
    input_df = pd.DataFrame([[pregnancies, glucose, blood_pressure, skin_thickness,
                               insulin, bmi, dpf, age]], columns=FEATURES)

    model = models[model_choice]
    if model_choice == "KNN":
        input_scaled = scaler.transform(input_df)
        pred = model.predict(input_scaled)[0]
        proba = model.predict_proba(input_scaled)[0]
    else:
        pred = model.predict(input_df)[0]
        proba = model.predict_proba(input_df)[0]

    if pred == 1:
        st.error(f"⚠️ Pasien **diprediksi mengidap diabetes** "
                  f"(probabilitas: {proba[1]*100:.1f}%) menggunakan model {model_choice}.")
    else:
        st.success(f"✅ Pasien **diprediksi TIDAK mengidap diabetes** "
                   f"(probabilitas tidak diabetes: {proba[0]*100:.1f}%) menggunakan model {model_choice}.")

    st.caption("Catatan: hasil prediksi ini bersifat indikatif dan bukan diagnosis medis.")
