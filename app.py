from __future__ import annotations

import streamlit as st

from core.file_scanner import default_scan_paths, iter_files
from ml.anomaly_model import run_isolation_forest, run_lof_model
from ml.feature_engineering import add_behavior_explanations, build_dataset, model_features, risk_summary
from ui.dashboard import (
    render_header,
    render_model_comparison_summary,
    render_results_table,
    render_scan_controls,
    render_security_summary,
    render_visualizations,
)


def run_scan_pipeline():
    paths = default_scan_paths()
    events = iter_files(paths)
    dataset = build_dataset(events)
    if dataset.empty:
        return dataset
    features = model_features(dataset)
    if_predictions = run_isolation_forest(features)
    lof_predictions = run_lof_model(features)
    results = dataset.join(if_predictions).join(lof_predictions)
    results["if_anomaly"] = results["prediction_raw"] == -1
    results["lof_anomaly"] = results["lof_prediction"] == -1
    results["agreement_flag"] = results["if_anomaly"] & results["lof_anomaly"]
    results["disagreement_flag"] = results["if_anomaly"] ^ results["lof_anomaly"]
    return add_behavior_explanations(results)


def model_comparison_summary(df):
    if df.empty:
        return {
            "if_anomaly_count": 0,
            "lof_anomaly_count": 0,
            "overlap_count": 0,
            "if_unique_count": 0,
            "lof_unique_count": 0,
        }

    if_anomaly = df["if_anomaly"]
    lof_anomaly = df["lof_anomaly"]
    overlap = if_anomaly & lof_anomaly
    return {
        "if_anomaly_count": int(if_anomaly.sum()),
        "lof_anomaly_count": int(lof_anomaly.sum()),
        "overlap_count": int(overlap.sum()),
        "if_unique_count": int((if_anomaly & ~lof_anomaly).sum()),
        "lof_unique_count": int((lof_anomaly & ~if_anomaly).sum()),
    }


def main() -> None:
    render_header()
    clicked = render_scan_controls()

    if clicked:
        with st.spinner("Scanning local Documents and Downloads folders..."):
            results = run_scan_pipeline()

        if results.empty:
            st.warning("No files found or accessible in Documents/Downloads.")
            return

        render_security_summary(risk_summary(results))
        render_model_comparison_summary(model_comparison_summary(results))
        render_results_table(results)
        render_visualizations(results)
    else:
        st.info("Click 'Scan System Files' to run behavioral anomaly detection.")


if __name__ == "__main__":
    main()
