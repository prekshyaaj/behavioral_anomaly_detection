from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st


def render_header() -> None:
    st.set_page_config(page_title="Behavioral Anomaly Detection", layout="wide")
    st.title("User File Activity Behavioral Anomaly Detection System")
    st.caption("Local EDR-lite prototype: Documents + Downloads behavior monitoring")


def render_scan_controls() -> bool:
    st.subheader("Home Dashboard")
    return st.button("Scan System Files", type="primary", use_container_width=False)


def render_results_table(df: pd.DataFrame) -> None:
    st.subheader("Results Dashboard")
    sorted_df = df.sort_values(["risk_score", "file_size"], ascending=[False, False])
    display_cols = [
        "file_name",
        "extension",
        "folder",
        "file_size",
        "accessed_time",
        "hour_of_activity",
        "behavior_label",
        "lof_behavior_label",
        "agreement_flag",
        "risk_score",
        "lof_risk_score",
        "severity",
        "explanation",
    ]
    styled = sorted_df[display_cols].copy()
    styled = styled.rename(
        columns={
            "behavior_label": "IF label",
            "lof_behavior_label": "LOF label",
            "risk_score": "IF risk_score",
            "lof_risk_score": "LOF risk_score",
        }
    )

    def _highlight_row(row: pd.Series) -> list[str]:
        if bool(row.get("agreement_flag", False)):
            return ["background-color: #ffeb99; font-weight: 600;"] * len(row)
        if row.get("IF label") == "Clear anomaly" or row.get("LOF label") == "Clear anomaly":
            return ["background-color: #fff6cc;"] * len(row)
        return [""] * len(row)

    # Pandas Styler can fail on very large tables in Streamlit.
    max_styler_cells = 250_000
    total_cells = styled.shape[0] * styled.shape[1]
    if total_cells <= max_styler_cells:
        styled_view = styled.style.apply(_highlight_row, axis=1)
        st.dataframe(
            styled_view,
            use_container_width=True,
            hide_index=True,
        )
        return

    fallback = styled.copy()
    fallback["deviation_signal"] = "Normal"
    both_mask = fallback["agreement_flag"] == True
    one_mask = (
        (fallback["IF label"] == "Clear anomaly") | (fallback["LOF label"] == "Clear anomaly")
    ) & ~both_mask
    fallback.loc[both_mask, "deviation_signal"] = "Strong (IF + LOF)"
    fallback.loc[one_mask, "deviation_signal"] = "Single-model flag"

    st.caption(
        "Large result set detected: row highlighting is simplified to a "
        "`deviation_signal` column for performance."
    )
    st.dataframe(
        fallback,
        use_container_width=True,
        hide_index=True,
    )


def render_visualizations(df: pd.DataFrame) -> None:
    st.subheader("Visualization Panel")
    left, right = st.columns(2)

    with left:
        timeline = (
            df.groupby(df["accessed_time"].dt.floor("h"))
            .size()
            .reset_index(name="activity_count")
            .rename(columns={"accessed_time": "hour"})
        )
        fig_timeline = px.line(timeline, x="hour", y="activity_count", title="File Activity Timeline")
        st.plotly_chart(fig_timeline, use_container_width=True)

        file_type_counts = df["file_type"].value_counts().reset_index()
        file_type_counts.columns = ["file_type", "count"]
        fig_types = px.pie(file_type_counts, names="file_type", values="count", title="File Type Distribution")
        st.plotly_chart(fig_types, use_container_width=True)

    with right:
        scatter = px.scatter(
            df,
            x="hour_of_activity",
            y="risk_score",
            color="behavior_label",
            size="file_size",
            hover_data=["file_name", "extension", "severity"],
            title="Anomaly Scatter Plot",
        )
        st.plotly_chart(scatter, use_container_width=True)

        risk_trend = (
            df.groupby(df["accessed_time"].dt.floor("h"))["risk_score"]
            .mean()
            .reset_index()
            .rename(columns={"accessed_time": "hour", "risk_score": "avg_risk_score"})
        )
        fig_risk = px.area(risk_trend, x="hour", y="avg_risk_score", title="Risk Trend")
        st.plotly_chart(fig_risk, use_container_width=True)


def render_security_summary(summary: dict) -> None:
    st.subheader("Security Summary Panel")
    a, b, c, d = st.columns(4)
    a.metric("Total Files Scanned", summary["total_files_scanned"])
    b.metric("Clear Anomalies", summary["anomalies_detected"])
    c.metric("Moderate Deviations", summary["moderate_deviations"])
    d.metric("Overall Risk Level", summary["overall_risk_level"])
    st.caption(
        f"Anomalies: {summary['anomaly_percentage']}% | Moderate deviations: {summary['moderate_percentage']}%"
    )
    st.info(summary["system_status"])

    st.write("**Most Suspicious File Types:**", ", ".join(summary["most_suspicious_file_types"]) or "None")
    st.write("**Peak Risk Time Periods:**", ", ".join(summary["peak_risk_periods"]) or "None")


def render_model_comparison_summary(summary: dict) -> None:
    st.subheader("Model Comparison Summary")
    a, b, c = st.columns(3)
    a.metric("IF anomaly count", summary["if_anomaly_count"])
    b.metric("LOF anomaly count", summary["lof_anomaly_count"])
    c.metric("Overlap count", summary["overlap_count"])
    st.caption(
        f"Unique IF anomalies: {summary['if_unique_count']} | "
        f"Unique LOF anomalies: {summary['lof_unique_count']}"
    )
