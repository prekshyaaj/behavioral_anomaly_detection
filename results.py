# results.py - Modified version
import pandas as pd
from ml.anomaly_model import run_isolation_forest, run_lof_model
from ml.feature_engineering import build_dataset, model_features

# Load from CSV instead of scanning
df = pd.read_csv('behavioral_anomaly_dataset.csv')

if df.empty:
    print("Dataset file is empty.")
    raise SystemExit(0)

features = model_features(df)
if_out = run_isolation_forest(features)
lof_out = run_lof_model(features)

res = df.join(if_out).join(lof_out)
res["if_anomaly"] = res["prediction_raw"] == -1
res["lof_anomaly"] = res["lof_prediction"] == -1

total_files = len(res)
if_clear = int((res["behavior_label"] == "Clear anomaly").sum())
lof_clear = int((res["lof_behavior_label"] == "Clear anomaly").sum())
overlap = int((res["if_anomaly"] & res["lof_anomaly"]).sum())
if_unique = int((res["if_anomaly"] & ~res["lof_anomaly"]).sum())
lof_unique = int((res["lof_anomaly"] & ~res["if_anomaly"]).sum())

print(f"Total files in dataset: {total_files}")
print(f"IF clear anomalies: {if_clear}")
print(f"LOF clear anomalies: {lof_clear}")
print(f"Overlap anomalies (both): {overlap}")
print(f"IF unique anomalies: {if_unique}")
print(f"LOF unique anomalies: {lof_unique}")