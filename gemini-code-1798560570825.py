import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, roc_auc_score

# Convert to Pandas for Isolation Forest
pdf = df_ready.select("Class", "Amount", "Hour", "Log_Amount").toPandas()
X_np = np.vstack(df_ready.select("features").toPandas()["features"].values)
y_np = pdf["Class"].values

# Estimate contamination rate from data (~0.0017)
contamination_rate = y_np.mean()

iso = IsolationForest(
    n_estimators=100,
    contamination=contamination_rate,
    random_state=42,
    n_jobs=-1
)
iso.fit(X_np)

# IsolationForest outputs: -1 for anomaly (fraud), 1 for normal
preds_raw = iso.predict(X_np)
y_pred_iso = np.where(preds_raw == -1, 1, 0)
# Lower decision_function score = more anomalous, so negate for ROC-AUC
anomaly_scores = -iso.decision_function(X_np)

print("=== Isolation Forest (Unsupervised) ===")
print(f"Precision: {precision_score(y_np, y_pred_iso):.4f}")
print(f"Recall:    {recall_score(y_np, y_pred_iso):.4f}")
print(f"ROC-AUC:   {roc_auc_score(y_np, anomaly_scores):.4f}")