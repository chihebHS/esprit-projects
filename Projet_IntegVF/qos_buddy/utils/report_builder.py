import pandas as pd

def aggregate_daily_anomalies(results, network_data, sequence_length, numeric_cols):

    daily_summary = {}

    for network in results:

        test_df     = network_data[network]["test"].copy()
        test_errors = results[network]["test_errors"]
        anomalies   = results[network]["anomalies"]
        threshold   = results[network]["threshold"]

        test_df = test_df.iloc[sequence_length - 1:].copy().reset_index(drop=True)

        test_df["reconstruction_error"] = test_errors
        test_df["is_anomaly"] = anomalies
        test_df["date"] = pd.to_datetime(test_df["timestamp"]).dt.date

        for date, group in test_df.groupby("date"):

            anomaly_group = group[group["is_anomaly"]]

            daily_summary[(str(date), network)] = {
                "date": str(date),
                "network": network,
                "total_sequences": len(group),
                "anomaly_count": int(anomaly_group.shape[0]),
                "anomaly_rate": round(group["is_anomaly"].mean() * 100, 2),
                "mean_error": round(group["reconstruction_error"].mean(), 4),
                "max_error": round(group["reconstruction_error"].max(), 4),
                "threshold": round(float(threshold), 4),
                "anomaly_stats": (
                    anomaly_group[numeric_cols].mean().round(3).to_dict()
                    if len(anomaly_group) > 0 else {}
                )
            }

    return daily_summary

def build_report_prompt(summary):

    date = summary["date"]
    network = summary["network"]
    anomaly_rate = summary["anomaly_rate"]
    anomaly_count = summary["anomaly_count"]
    total = summary["total_sequences"]
    mean_err = summary["mean_error"]
    max_err = summary["max_error"]
    threshold = summary["threshold"]
    stats = summary["anomaly_stats"]

    if anomaly_rate == 0:
        severity = "NORMAL"
    elif anomaly_rate < 5:
        severity = "LOW"
    elif anomaly_rate < 12:
        severity = "MODERATE"
    elif anomaly_rate < 20:
        severity = "HIGH"
    else:
        severity = "CRITICAL"

    feature_lines = (
        "\n".join([f"- {k}: {v}" for k, v in stats.items()])
        if stats else "No anomalies detected"
    )

    return f"""
You are a telecommunications QoS analyst.

DAILY REPORT
Date: {date}
Network: {network}
Severity: {severity}

Stats:
- windows: {total}
- anomalies: {anomaly_count} ({anomaly_rate}%)
- mean error: {mean_err}
- max error: {max_err}
- threshold: {threshold}

Anomalous metrics:
{feature_lines}

Write:
1. DAILY ASSESSMENT
2. DETECTED ISSUES
3. ROOT CAUSE
4. RECOMMENDATIONS
""".strip()