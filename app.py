import streamlit as st

st.set_page_config(
    page_title="UAS Data Mining - Prediksi Diabetes & Klaster Gerai Kopi",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Aplikasi Data Mining: Klasifikasi & Clustering")

st.markdown("""
Selamat datang! Aplikasi ini merupakan proyek Ujian Akhir Semester (UAS) mata kuliah
**Data Mining (SIF304)** yang mengimplementasikan dua pendekatan utama dalam data mining:

### 1️⃣ Klasifikasi (Supervised Learning)
**Prediksi Risiko Diabetes Berdasarkan Data Pasien**
Menggunakan tiga algoritma klasifikasi: **K-Nearest Neighbors (KNN)**, **Naive Bayes**, dan
**Decision Tree** untuk memprediksi apakah seorang pasien berisiko mengidap diabetes
berdasarkan data medis seperti kadar glukosa, BMI, usia, dan jumlah kehamilan.

➡️ Buka halaman **"Klasifikasi Diabetes"** pada menu di sisi kiri.

### 2️⃣ Clustering (Unsupervised Learning)
**Analisis Klaster Lokasi Gerai Kopi dan Deteksi Zona Sepi**
Menggunakan algoritma **K-Means** untuk mengelompokkan lokasi gerai kopi berdasarkan
koordinat geografis, kepadatan penduduk, arus lalu lintas, dan jumlah kompetitor,
guna mengidentifikasi zona yang berpotensi **sepi** pelanggan.

➡️ Buka halaman **"Clustering Gerai Kopi"** pada menu di sisi kiri.

---

### 📁 Dataset yang Digunakan
- **Diabetes**: [Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) (768 baris, 8 fitur)
- **Lokasi Gerai Kopi**: Data spasial gerai kopi (5.000 baris) dengan fitur koordinat, kepadatan
  populasi, arus lalu lintas, dan jumlah kompetitor.

### 👨‍💻 Identitas
- **Nama**: (Anul Wahyudi)
- **NIM**: (23146041)
- **Mata Kuliah**: Data Mining (SIF304)
- **Dosen Pengampu**: Teuku Rizky Noviandy, S.Kom., M.Kom.
""")

st.info("Gunakan menu navigasi di sebelah kiri untuk berpindah antar halaman.")
