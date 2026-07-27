"""
Script untuk melakukan clustering (K-Means) lokasi gerai kopi
dan mengidentifikasi zona sepi vs zona ramai.
Menyimpan model KMeans + scaler + hasil analisis ke folder models/
"""
import pandas as pd
import numpy as np
import joblib
import json
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

df = pd.read_csv("data/lokasi_gerai_kopi_clean.csv")

FEATURES = ["x", "y", "population_density", "traffic_flow", "competitor_count"]
X = df[FEATURES]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 1. Tentukan jumlah klaster optimal dengan Elbow Method & Silhouette Score
inertia_list = []
silhouette_list = []
k_range = range(2, 9)
for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    inertia_list.append(km.inertia_)
    silhouette_list.append(silhouette_score(X_scaled, labels))

best_k = list(k_range)[int(np.argmax(silhouette_list))]
print("Silhouette score per k:", dict(zip(k_range, [round(s, 4) for s in silhouette_list])))
print(f"Jumlah klaster terpilih (k terbaik berdasarkan silhouette): {best_k}")

# 2. Latih model final dengan k terbaik
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df["cluster"] = kmeans.fit_predict(X_scaled)

# 3. Tentukan zona sepi vs ramai per klaster
# Skor "keramaian" = population_density + traffic_flow - (competitor_count * bobot kecil)
# Klaster dengan skor keramaian di bawah median keseluruhan -> zona sepi
cluster_summary = df.groupby("cluster")[["population_density", "traffic_flow", "competitor_count"]].mean()
cluster_summary["activity_score"] = (
    cluster_summary["population_density"] / cluster_summary["population_density"].max()
    + cluster_summary["traffic_flow"] / cluster_summary["traffic_flow"].max()
)
median_score = cluster_summary["activity_score"].median()
cluster_summary["zone_status"] = np.where(
    cluster_summary["activity_score"] < median_score, "Sepi", "Ramai"
)

zone_map = cluster_summary["zone_status"].to_dict()
df["zone_status"] = df["cluster"].map(zone_map)

print("\nRingkasan tiap klaster:")
print(cluster_summary)

print("\nJumlah lokasi per status zona:")
print(df["zone_status"].value_counts())

# 4. Simpan model, scaler, mapping zona, dan data hasil clustering
joblib.dump(kmeans, "models/kmeans_model.pkl")
joblib.dump(scaler, "models/coffee_scaler.pkl")
joblib.dump(FEATURES, "models/coffee_features.pkl")
joblib.dump(zone_map, "models/coffee_zone_map.pkl")

df.to_csv("models/coffee_clustered.csv", index=False)

with open("models/coffee_cluster_summary.json", "w") as f:
    json.dump({
        "best_k": int(best_k),
        "silhouette_scores": {str(k): round(s, 4) for k, s in zip(k_range, silhouette_list)},
        "cluster_summary": cluster_summary.reset_index().to_dict(orient="records"),
    }, f, indent=2)

print("\nModel clustering berhasil disimpan di folder models/")
