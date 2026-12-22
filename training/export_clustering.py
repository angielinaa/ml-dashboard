"""Latih K-Means CC General, hitung metrik clustering, lalu simpan ke models/."""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FITUR = ["BALANCE", "PURCHASES"]
K = 5

df = pd.read_csv(ROOT / "data" / "CC_GENERAL.csv")
scaler = StandardScaler()
X = scaler.fit_transform(df[FITUR])


def latih(k):
    return KMeans(n_clusters=k, init="k-means++", random_state=42, n_init=10).fit(X)


def nilai(label):
    return {"Silhouette": round(float(silhouette_score(X, label)), 4),
            "Davies-Bouldin": round(float(davies_bouldin_score(X, label)), 4),
            "Calinski-Harabasz": round(float(calinski_harabasz_score(X, label)), 1)}


perbandingan = [{"k": k, **nilai(latih(k).labels_)} for k in range(2, 9)]
kmeans = latih(K)

(ROOT / "models").mkdir(exist_ok=True)
(ROOT / "contoh").mkdir(exist_ok=True)
joblib.dump({"scaler": scaler, "kmeans": kmeans, "fitur": FITUR,
             "default": df[FITUR].median().to_dict()},
            ROOT / "models" / "clustering.joblib", compress=3)
(ROOT / "models" / "clustering_metrik.json").write_text(json.dumps(
    {"metrik": nilai(kmeans.labels_), "perbandingan": perbandingan}, indent=2))
df.sample(100, random_state=42).to_csv(ROOT / "contoh" / "uji_clustering.csv", index=False)
print("Selesai:", nilai(kmeans.labels_))
for baris in perbandingan:
    print(baris)
