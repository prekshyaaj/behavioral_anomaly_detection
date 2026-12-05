from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler


def run_isolation_forest(features_df: pd.DataFrame, random_state: int = 42) -> pd.DataFrame:
    if features_df.empty:
        return pd.DataFrame(index=features_df.index)

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(features_df.values)

    # Conservative default keeps anomalies as a small portion.
    contamination = min(0.03, max(0.01, 20 / max(len(features_df), 2000)))
    model = IsolationForest(
        n_estimators=250,
        contamination=contamination,
        random_state=random_state,
    )
    preds = model.fit_predict(x_scaled)  # -1 anomaly, 1 normal
    decision_scores = model.decision_function(x_scaled)

    # Lower decision score => more deviant. Convert to percentile-like smooth risk.
    score_rank = pd.Series(decision_scores).rank(method="average", pct=True).to_numpy()
    deviance = 1.0 - score_rank
    smooth = np.sqrt(np.clip(deviance, 0, 1))
    risk_scores = np.clip(5 + (smooth * 70), 5, 85)

    # 3-level interpretation tied to model output and score extremeness.
    moderate_threshold = float(np.quantile(risk_scores, 0.92))
    clear_threshold = float(np.quantile(risk_scores, 0.985))

    categories = np.full(len(features_df), "Normal behavior", dtype=object)
    moderate_mask = risk_scores >= moderate_threshold
    clear_by_model = preds == -1
    clear_mask = clear_by_model & (risk_scores >= clear_threshold)

    categories[moderate_mask] = "Moderate deviation"
    categories[clear_mask] = "Clear anomaly"

    # Keep binary output for compatibility while using calm language.
    labels = np.where(categories == "Clear anomaly", "Anomalous", "Normal")
    severity = np.where(
        categories == "Clear anomaly",
        "High",
        np.where(categories == "Moderate deviation", "Medium", "Low"),
    )

    return pd.DataFrame(
        {
            "prediction_raw": preds,
            "anomaly_label": labels,
            "behavior_label": categories,
            "risk_score": risk_scores.round(2),
            "severity": severity,
            "anomaly_score_raw": decision_scores,
        },
        index=features_df.index,
    )


def run_lof_model(features_df: pd.DataFrame) -> pd.DataFrame:
    if features_df.empty:
        return pd.DataFrame(index=features_df.index)

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(features_df.values)

    contamination = min(0.03, max(0.01, 20 / max(len(features_df), 2000)))
    n_neighbors = max(10, min(35, len(features_df) // 6))
    n_neighbors = min(n_neighbors, max(len(features_df) - 1, 1))

    model = LocalOutlierFactor(
        n_neighbors=n_neighbors,
        contamination=contamination,
    )
    preds = model.fit_predict(x_scaled)  # -1 anomaly, 1 normal
    lof_scores = model.negative_outlier_factor_

    # More negative LOF score means stronger local deviation.
    score_rank = pd.Series(lof_scores).rank(method="average", pct=True).to_numpy()
    deviance = 1.0 - score_rank
    smooth = np.sqrt(np.clip(deviance, 0, 1))
    risk_scores = np.clip(5 + (smooth * 70), 5, 85)

    moderate_threshold = float(np.quantile(risk_scores, 0.92))
    clear_threshold = float(np.quantile(risk_scores, 0.985))

    categories = np.full(len(features_df), "Normal behavior", dtype=object)
    moderate_mask = risk_scores >= moderate_threshold
    clear_by_model = preds == -1
    clear_mask = clear_by_model & (risk_scores >= clear_threshold)
    categories[moderate_mask] = "Moderate deviation"
    categories[clear_mask] = "Clear anomaly"

    return pd.DataFrame(
        {
            "lof_prediction": preds,
            "lof_score": lof_scores,
            "lof_risk_score": risk_scores.round(2),
            "lof_behavior_label": categories,
        },
        index=features_df.index,
    )
