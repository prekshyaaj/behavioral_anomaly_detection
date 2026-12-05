from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from core.file_scanner import FileEvent


def build_dataset(events: list[FileEvent]) -> pd.DataFrame:
    if not events:
        return pd.DataFrame()

    rows = [
        {
            "file_path": e.file_path,
            "folder": e.folder,
            "file_name": e.file_name,
            "extension": e.extension or "none",
            "file_size": e.file_size,
            "created_time": e.created_time,
            "modified_time": e.modified_time,
            "accessed_time": e.accessed_time,
            "hour_of_activity": e.hour_of_activity,
            "day_of_week": e.day_of_week,
            "file_type": e.file_type,
            "suspicious_file_type": e.suspicious_file_type,
        }
        for e in events
    ]
    df = pd.DataFrame(rows)
    df = df.sort_values("accessed_time").reset_index(drop=True)

    df["night_activity_flag"] = df["hour_of_activity"].between(2, 5, inclusive="both").astype(int)
    df["time_since_prev_event_sec"] = (
        df["accessed_time"].diff().dt.total_seconds().fillna(0).clip(lower=0)
    )
    df["time_since_prev_event_sec"] = df["time_since_prev_event_sec"].replace(0, 1)

    # Approximate "downloads per window" using per-hour activity in Downloads paths.
    is_download = df["file_path"].str.contains("Downloads", case=False, na=False)
    hour_bucket = df["accessed_time"].dt.floor("h")
    downloads_hourly = (
        pd.DataFrame({"hour_bucket": hour_bucket[is_download]})
        .groupby("hour_bucket")
        .size()
        .rename("downloads_per_hour")
    )
    df = df.join(downloads_hourly, on=hour_bucket)
    df["downloads_per_hour"] = df["downloads_per_hour"].fillna(0)

    # Approximate open/access frequency by file name recurrence.
    df["access_frequency"] = df.groupby("file_name")["file_name"].transform("count")

    # Approximate rename/movement behavior from duplicate names across folders/ext combos.
    name_stem = df["file_name"].str.replace(r"\.[^.]+$", "", regex=True)
    df["rename_activity"] = name_stem.duplicated(keep=False).astype(int)
    df["movement_activity"] = (
        df.groupby("file_name")["folder"].transform("nunique").gt(1).astype(int)
    )

    # Burst score: dense activity gets higher score.
    rolling_5m = (
        pd.Series(1, index=df["accessed_time"])
        .sort_index()
        .rolling("5min")
        .sum()
        .values
    )
    df["burst_activity_score"] = rolling_5m

    # Time proximity risk emphasizes rapid successive events.
    df["rapid_event_flag"] = (df["time_since_prev_event_sec"] <= 30).astype(int)

    # Numeric feature bundle used by the model.
    df["log_file_size"] = np.log1p(df["file_size"])
    return df


def model_features(df: pd.DataFrame) -> pd.DataFrame:
    return df[
        [
            "log_file_size",
            "hour_of_activity",
            "day_of_week",
            "suspicious_file_type",
            "night_activity_flag",
            "time_since_prev_event_sec",
            "downloads_per_hour",
            "access_frequency",
            "rename_activity",
            "movement_activity",
            "burst_activity_score",
            "rapid_event_flag",
        ]
    ].copy()


def add_behavior_explanations(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    enriched = df.copy()
    size_q95 = float(enriched["file_size"].quantile(0.95))
    access_q95 = float(enriched["access_frequency"].quantile(0.95))
    burst_q95 = float(enriched["burst_activity_score"].quantile(0.95))

    reasons = []
    for _, row in enriched.iterrows():
        if row["behavior_label"] == "Normal behavior":
            reasons.append("Within expected activity range")
            continue

        flags: list[str] = []
        if row["file_size"] >= size_q95:
            flags.append("unusual size compared to recent files")
        if row["suspicious_file_type"] == 1:
            flags.append("uncommon file type")
        if row["night_activity_flag"] == 1:
            flags.append("uncommon access time")
        if row["access_frequency"] >= access_q95 or row["burst_activity_score"] >= burst_q95:
            flags.append("higher activity than usual")

        if not flags:
            flags.append("deviates from typical feature pattern")
        reasons.append(", ".join(flags[:2]))

    enriched["explanation"] = reasons
    return enriched


def risk_summary(df: pd.DataFrame) -> dict:
    if df.empty:
        return {
            "total_files_scanned": 0,
            "anomalies_detected": 0,
            "moderate_deviations": 0,
            "anomaly_percentage": 0.0,
            "moderate_percentage": 0.0,
            "overall_risk_level": "Low",
            "system_status": "System Status: Normal",
            "most_suspicious_file_types": [],
            "peak_risk_periods": [],
        }

    anomalies = df[df["behavior_label"] == "Clear anomaly"]
    moderate = df[df["behavior_label"] == "Moderate deviation"]
    total = max(int(df.shape[0]), 1)
    anomaly_pct = (len(anomalies) / total) * 100
    moderate_pct = (len(moderate) / total) * 100
    avg_risk = float(df["risk_score"].mean())

    if len(anomalies) == 0 and len(moderate) == 0:
        status = "System Status: Normal"
    elif len(anomalies) == 0:
        status = "Minor behavioral deviations detected (low risk)"
    else:
        status = "Mostly normal behavior with a few notable deviations detected"

    if avg_risk >= 65:
        level = "High"
    elif avg_risk >= 35:
        level = "Medium"
    else:
        level = "Low"

    suspicious_types = (
        anomalies["extension"].value_counts().head(5).index.tolist() if not anomalies.empty else []
    )
    peak_periods = (
        anomalies.groupby("hour_of_activity").size().sort_values(ascending=False).head(3).index.tolist()
        if not anomalies.empty
        else []
    )
    peak_periods_fmt = [f"{h:02d}:00-{(h + 1) % 24:02d}:00" for h in peak_periods]

    return {
        "total_files_scanned": int(df.shape[0]),
        "anomalies_detected": int(anomalies.shape[0]),
        "moderate_deviations": int(moderate.shape[0]),
        "anomaly_percentage": round(anomaly_pct, 2),
        "moderate_percentage": round(moderate_pct, 2),
        "overall_risk_level": level,
        "system_status": status,
        "most_suspicious_file_types": suspicious_types,
        "peak_risk_periods": peak_periods_fmt,
    }
