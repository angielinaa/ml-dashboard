"""Latih model churn (Skenario 1 di notebook) lalu simpan beserta encoder-nya."""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "eCommerce-dataset.csv")
asli = df.copy()

encoders, default = {}, {}
for col in df.columns.drop("Churned"):
    if pd.api.types.is_numeric_dtype(df[col]):
        default[col] = float(df[col].median())
        df[col] = df[col].fillna(default[col])
    else:
        default[col] = df[col].mode()[0]
        df[col] = df[col].fillna(default[col])
        encoders[col] = LabelEncoder()
        df[col] = encoders[col].fit_transform(df[col])

X, y = df.drop(columns="Churned"), df["Churned"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
model = DecisionTreeClassifier(max_depth=10, random_state=42).fit(X_train, y_train)
pred = model.predict(X_test)
metrik = {
    "Accuracy": round(accuracy_score(y_test, pred), 4),
    "Precision": round(precision_score(y_test, pred), 4),
    "Recall": round(recall_score(y_test, pred), 4),
    "F1-score": round(f1_score(y_test, pred), 4),
}

(ROOT / "models").mkdir(exist_ok=True)
(ROOT / "contoh").mkdir(exist_ok=True)
joblib.dump({"model": model, "encoders": encoders, "default": default, "fitur": list(X.columns)},
            ROOT / "models" / "klasifikasi.joblib", compress=3)
(ROOT / "models" / "klasifikasi_metrik.json").write_text(json.dumps(
    {"metrik": metrik, "cm": confusion_matrix(y_test, pred).tolist()}, indent=2))
# contoh file uji batch, diambil dari data test
asli.loc[X_test.index[:100]].to_csv(ROOT / "contoh" / "uji_klasifikasi.csv", index=False)
print("Selesai:", metrik)
