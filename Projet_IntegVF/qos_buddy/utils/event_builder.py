from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd


def _severity_label(is_anomaly: bool, severity_score: float) -> str:
    if not is_anomaly:
        return "none"

    if severity_score >= 2.0:
        return "critical"
    if severity_score >= 1.5:
        return "high"
    if severity_score >= 1.1:
        return "medium"
    return "low"


def build_event_frame(raw_test_df: pd.DataFrame, detection_result: dict, sequence_length: int) -> pd.DataFrame:
    """Align detection outputs with the raw test rows that generated them."""

    if raw_test_df is None or raw_test_df.empty:
        return pd.DataFrame()

    aligned = raw_test_df.iloc[sequence_length - 1 :].copy().reset_index(drop=True)

    aligned["reconstruction_error"] = pd.to_numeric(
        pd.Series(detection_result.get("test_errors", [])),
        errors="coerce",
    )
    aligned["is_anomaly"] = pd.Series(
        detection_result.get("anomalies", []),
        dtype="bool",
    )

    threshold = float(detection_result.get("threshold", np.nan))
    aligned["threshold"] = threshold

    if np.isnan(threshold) or threshold == 0:
        aligned["severity_score"] = np.nan
    else:
        aligned["severity_score"] = aligned["reconstruction_error"] / threshold

    aligned["severity_label"] = aligned.apply(
        lambda row: _severity_label(bool(row.get("is_anomaly", False)), float(row.get("severity_score", 0.0) or 0.0)),
        axis=1,
    )

    aligned["event_timestamp"] = pd.to_datetime(aligned["timestamp"], errors="coerce")
    aligned["source_timestamp"] = aligned["event_timestamp"]
    aligned["source_network_type"] = aligned["network_type"].astype(str)
    aligned["source_tower_id"] = aligned["source_network_type"]
    aligned["source_metric_id"] = aligned.apply(
        lambda row: f"QoS-{pd.to_datetime(row['timestamp'], errors='coerce').strftime('%Y%m%d%H%M%S') if not pd.isna(pd.to_datetime(row['timestamp'], errors='coerce')) else 'unknown'}-{row['source_network_type']}",
        axis=1,
    )
    aligned["report_entity"] = aligned["network_type"].astype(str) + " network"

    return aligned


def build_event_frame_for_network(network_name: str, network_data: dict, detection_result: dict, sequence_length: int) -> pd.DataFrame:
    raw_test_df = network_data.get(network_name, {}).get("test_raw")
    event_frame = build_event_frame(raw_test_df, detection_result, sequence_length)

    if event_frame.empty:
        return event_frame

    event_frame["network_type"] = event_frame["network_type"].fillna(network_name)
    event_frame["source_network_type"] = event_frame["source_network_type"].fillna(network_name)
    return event_frame


def make_generated_at() -> str:
    return datetime.now(timezone.utc).isoformat()