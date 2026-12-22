"""Latih ulang regresi CC General (sama dengan Regresi_CC_GENERAL.ipynb), simpan model terbaik."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import RFE
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[1]
TARGET = "PURCHASES"
BUANG = [TARGET, "ONEOFF_PURCHASES", "INSTALLMENTS_PURCHASES"]  # dua kolom terakhir = target leakage

asli = pd.read_csv(ROOT / "data" / "CC_GENERAL.csv")
df = asli.drop(columns=["CUST_ID"]).drop_duplicates()
for kolom in df.columns[df.isna().any()]:
    df[kolom] = df[kolom].fillna(df[kolom].median())

X, y = df.drop(columns=BUANG), df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


def latih(fitur):
    model = DecisionTreeRegressor(random_state=42).fit(X_train[fitur], y_train)
    return model, model.predict(X_test[fitur])


def nilai(pred):
    return {"R2": round(float(r2_score(y_test, pred)), 4),
            "RMSE": round(float(np.sqrt(mean_squared_error(y_test, pred))), 4),
            "MAE": round(float(mean_absolute_error(y_test, pred)), 4)}


semua = list(X.columns)
baseline, pred_base = latih(semua)

korelasi = X_train.assign(**{TARGET: y_train}).corr()[TARGET].drop(TARGET)
fitur_filter = korelasi[korelasi.abs() >= 0.10].index.tolist()
pentingnya = pd.Series(baseline.feature_importances_, index=semua)
fitur_embedded = pentingnya[pentingnya >= 0.01].index.tolist()
rfe = RFE(DecisionTreeRegressor(random_state=42), n_features_to_select=6).fit(X_train, y_train)
fitur_wrapper = X_train.columns[rfe.support_].tolist()

skenario = {"Baseline": semua, "Filter": fitur_filter, "Embedded": fitur_embedded, "Wrapper": fitur_wrapper}
hasil = {}
for nama, fitur in skenario.items():
    model, pred = latih(fitur)
    hasil[nama] = {"model": model, "pred": pred, "fitur": fitur, **nilai(pred)}

terbaik = max(hasil, key=lambda n: hasil[n]["R2"])
b = hasil[terbaik]
perbandingan = sorted(
    [{"Skenario": n, "Jumlah Fitur": len(h["fitur"]), "R2": h["R2"], "RMSE": h["RMSE"], "MAE": h["MAE"]}
     for n, h in hasil.items()], key=lambda r: -r["R2"])

(ROOT / "models").mkdir(exist_ok=True)
(ROOT / "contoh").mkdir(exist_ok=True)
joblib.dump({"model": b["model"], "fitur": b["fitur"], "target": TARGET, "skenario": terbaik,
             "default": X_train[b["fitur"]].median().to_dict(),
             "metrik": {k: b[k] for k in ("R2", "RMSE", "MAE")}},
            ROOT / "models" / "regresi.joblib", compress=3)
(ROOT / "models" / "regresi_metrik.json").write_text(json.dumps({
    "perbandingan": perbandingan,
    "aktual": [round(float(v), 2) for v in y_test],
    "prediksi": [round(float(v), 2) for v in b["pred"]],
    "importance": {f: round(float(v), 4) for f, v in zip(b["fitur"], b["model"].feature_importances_)},
}))
# contoh file uji batch: baris data test dengan semua kolom asli
asli.loc[X_test.index[:100]].to_csv(ROOT / "contoh" / "uji_regresi.csv", index=False)
print("Model terbaik:", terbaik, {k: b[k] for k in ("R2", "RMSE", "MAE")}, b["fitur"])
for r in perbandingan:
    print(r)
