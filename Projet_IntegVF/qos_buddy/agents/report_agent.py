from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - optional dependency
    def load_dotenv(*args, **kwargs) -> bool:
        return False

try:
    from groq import Groq
except Exception:  # pragma: no cover - optional dependency
    Groq = None

from ..utils.report_builder import aggregate_daily_anomalies


PROMPT_TEMPLATES = {
    "real_time_alert": """Audience: NOC Engineer
Generate a Real-time Alert in at most 5 short sections.

Use only the provided context. Do not invent towers or forecast values.

Context:
- timestamp: {timestamp}
- network_type: {network_type}
- entity_label: {entity_label}
- severity_label: {severity_label}
- severity_score: {severity_score}
- reconstruction_error: {reconstruction_error}
- threshold: {threshold}
- recommended_action: {recommended_action}
- priority: {priority}
- confidence: {confidence}
- issue_summary: {issue_summary}
- root_cause_hypothesis: {root_cause_hypothesis}
- expected_impact: {expected_impact}
- follow_up_actions: {follow_up_actions}
- KPI metrics (raw units): latency {latency_ms}ms, jitter {jitter_ms}ms, throughput {throughput_mbps}mbps, packet loss {packet_loss_rate}%, error rate {error_rate}%, signal strength {signal_strength_dbm}dBm, active users {active_users}

Write the report with these sections:
1. Situation
2. Key Evidence
3. Recommended Action
4. Escalation
5. Next Check
""",
    "daily_summary": """Audience: Network Operations Manager
Generate a concise DAILY NETWORK REPORT.

Use only the provided context.

Context:
- date: {date}
- network_type: {network_type}
- severity_label: {severity_label}
- windows: {total_sequences}
- anomalies: {anomaly_count}
- anomaly_rate_percent: {anomaly_rate}
- mean_error: {mean_error}
- max_error: {max_error}
- threshold: {threshold}
- anomaly_metrics: {anomaly_metrics}
- KPI means (anomaly windows): latency {latency_ms}ms, jitter {jitter_ms}ms, throughput {throughput_mbps}mbps, packet loss {packet_loss_rate}%, error rate {error_rate}%, signal strength {signal_strength_dbm}dBm, active users {active_users}

Write the report with these sections:
1. DAILY ASSESSMENT
2. DETECTED ISSUES
3. ROOT CAUSE
4. RECOMMENDATIONS
"""
}


class ReportAgent:

    @staticmethod
    def _safe_float(value, default: float = 0.0) -> float:
        try:
            if value is None:
                return float(default)
            return float(value)
        except Exception:
            return float(default)

    @staticmethod
    def _safe_datetime(value, default: str = "") -> Any:
        source = default if value is None else str(value)
        return pd.to_datetime(source, errors="coerce")

    def __init__(self, model_name="llama-3.3-70b-versatile"):

        load_dotenv()

        api_key = os.getenv("GROQ_API_KEY", "").strip()
        self.client = Groq(api_key=api_key) if api_key and Groq is not None else None
        self.model_name = model_name

    def _extract_metadata(self, report_text: str) -> dict:
        text_lower = report_text.lower()
        escalation_flag = any(marker in text_lower for marker in ["critical", "high", "escalat", "urgent"])
        quality_hint = "normal"

        for marker in ["critical", "high", "moderate", "medium", "low"]:
            if re.search(rf"\b{marker}\b", text_lower):
                quality_hint = marker
                break

        return {
            "escalation_flag": escalation_flag,
            "quality_hint": quality_hint,
            "char_count": len(report_text),
            "word_count": len(report_text.split())
        }

    def _deterministic_real_time_alert_report(self, context: dict) -> str:
        timestamp = context.get("timestamp", "unknown time")
        entity_label = context.get("entity_label", "the network")
        severity_label = context.get("severity_label", "unknown")
        severity_score = context.get("severity_score", "n/a")
        reconstruction_error = context.get("reconstruction_error", "n/a")
        threshold = context.get("threshold", "n/a")
        priority = context.get("priority", "medium")
        confidence = context.get("confidence", "n/a")
        issue_summary = context.get("issue_summary", "No summary available.")
        recommended_action = context.get("recommended_action", "Monitor network health and review the latest anomalies.")
        root_cause = context.get("root_cause_hypothesis", "N/A")
        impact = context.get("expected_impact", "N/A")

        follow_up_actions = context.get("follow_up_actions", [])
        if not isinstance(follow_up_actions, list):
            follow_up_actions = [str(follow_up_actions)] if str(follow_up_actions).strip() else []
        if not follow_up_actions:
            follow_up_actions = ["Monitor network performance", "Recheck KPI trends after the next interval"]

        metrics_line = (
            f"latency={context.get('latency_ms', 'n/a')}ms, jitter={context.get('jitter_ms', 'n/a')}ms, "
            f"throughput={context.get('throughput_mbps', 'n/a')}mbps, packet_loss={context.get('packet_loss_rate', 'n/a')}%, "
            f"error_rate={context.get('error_rate', 'n/a')}%, signal={context.get('signal_strength_dbm', 'n/a')}dBm, "
            f"active_users={context.get('active_users', 'n/a')}"
        )

        follow_up_text = "\n".join(f"- {item}" for item in follow_up_actions)

        return (
            "## 1. Situation\n"
            f"A {severity_label} anomaly was detected on the {entity_label} at {timestamp}. "
            f"The issue summary is: {issue_summary}.\n\n"
            "## 2. Key Evidence\n"
            f"Key metrics at the time of anomaly detection include: {metrics_line}. "
            f"The reconstruction error of {reconstruction_error} exceeds the threshold of {threshold}, "
            f"with a severity score of {severity_score}.\n\n"
            "## 3. Recommended Action\n"
            f"{recommended_action}\n\n"
            "## 4. Escalation\n"
            f"The anomaly is classified as {priority} priority with a confidence level of {confidence}. "
            f"The most likely root cause is: {root_cause}. The expected impact is: {impact}.\n\n"
            "## 5. Next Check\n"
            f"Follow-up actions:\n{follow_up_text}"
        )

    def _fallback_report(self, report_type: str, context: dict) -> dict:
        if report_type == "real_time_alert":
            content = (
                f"Situation: An anomaly was detected for {context.get('entity_label', 'the network')} at {context.get('timestamp', 'unknown time')}.\n\n"
                f"Key Evidence: latency={context.get('latency_ms', 'n/a')}ms, jitter={context.get('jitter_ms', 'n/a')}ms, throughput={context.get('throughput_mbps', 'n/a')}mbps, packet_loss={context.get('packet_loss_rate', 'n/a')}%, error_rate={context.get('error_rate', 'n/a')}%, signal={context.get('signal_strength_dbm', 'n/a')}dBm, active_users={context.get('active_users', 'n/a')}; severity={context.get('severity_label', 'unknown')}, score={context.get('severity_score', 'n/a')}, reconstruction_error={context.get('reconstruction_error', 'n/a')}, threshold={context.get('threshold', 'n/a')}.\n\n"
                f"Recommended Action: {context.get('recommended_action', 'Monitor network health and review the latest anomalies')}.\n\n"
                f"Escalation: {context.get('priority', 'medium')}.\n\n"
                f"Next Check: Review the KPI trend after the next monitoring interval."
            )
        elif report_type == "daily_summary":
            content = (
                "**DAILY REPORT**\n"
                f"Date: {context.get('date', 'unknown')}\n"
                f"Network: {context.get('network_type', 'unknown')}\n"
                f"Severity: {context.get('severity_label', 'unknown')}\n\n"
                "**Stats:**\n"
                f"- windows: {context.get('total_sequences', 'n/a')}\n"
                f"- anomalies: {context.get('anomaly_count', 'n/a')} ({context.get('anomaly_rate', 'n/a')}%)\n"
                f"- mean error: {context.get('mean_error', 'n/a')}\n"
                f"- max error: {context.get('max_error', 'n/a')}\n"
                f"- threshold: {context.get('threshold', 'n/a')}\n\n"
                "**Anomalous metrics:**\n"
                f"{context.get('anomaly_metrics', 'No anomaly KPI means available.')}\n\n"
                "1. DAILY ASSESSMENT\n"
                f"The {context.get('network_type', 'network')} network shows {context.get('severity_label', 'unknown')} daily severity with {context.get('anomaly_count', 'n/a')} anomalies over {context.get('total_sequences', 'n/a')} windows.\n\n"
                "2. DETECTED ISSUES\n"
                f"Key KPI means on anomaly windows indicate latency={context.get('latency_ms', 'n/a')}ms, jitter={context.get('jitter_ms', 'n/a')}ms, throughput={context.get('throughput_mbps', 'n/a')}mbps, packet_loss={context.get('packet_loss_rate', 'n/a')}%, error_rate={context.get('error_rate', 'n/a')}%, signal={context.get('signal_strength_dbm', 'n/a')}dBm, active_users={context.get('active_users', 'n/a')}.\n\n"
                "3. ROOT CAUSE\n"
                "Likely causes include congestion, interference, or configuration drift inferred from anomaly concentration and KPI shifts.\n\n"
                "4. RECOMMENDATIONS\n"
                "Investigate top affected KPIs, validate capacity and radio parameters, and monitor next-day anomaly rate for improvement."
            )
        else:
            content = str(context.get("summary_text", "Daily summary unavailable."))

        return {
            "report_type": report_type,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "content": content,
            "metadata": self._extract_metadata(content),
        }

    def _generate_text(self, prompt: str) -> str:
        if self.client is None:
            return prompt

        for attempt in range(1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a senior telecommunications QoS analyst. "
                                "You produce structured, technical, and actionable network reports."
                            )
                        },
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    temperature=0.25,
                    max_tokens=400,
                    top_p=0.95
                )

                if response.choices:
                    content = response.choices[0].message.content
                    return content or "No content returned by model."
                return "No content returned by model."

            except Exception as e:
                err = str(e)
                print(f"Attempt {attempt + 1} failed: {err}")

                if any(x in err for x in ["429", "503", "overloaded", "rate_limit"]):
                    time.sleep((attempt + 1) * 5)
                    continue

                return f"Error: {err}"

        return "Failed after retries"

    def generate(self, report_type: str, context: dict) -> dict:
        if report_type not in PROMPT_TEMPLATES:
            raise ValueError(f"Unsupported report_type: {report_type}")

        prompt = PROMPT_TEMPLATES[report_type].format(**context)
        if self.client is None:
            return self._fallback_report(report_type, context)

        content = self._generate_text(prompt)
        metadata = self._extract_metadata(content)

        return {
            "report_type": report_type,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "content": content,
            "metadata": metadata,
        }

    def build_anomaly_context(self, row: pd.Series) -> dict:
        def _as_float(value, default=0.0):
            try:
                if value is None:
                    return float(default)
                return float(value)
            except Exception:
                return float(default)

        ts_source = row.get("event_timestamp")
        if ts_source is None:
            ts_source = row.get("timestamp")
        ts = self._safe_datetime(ts_source)
        if pd.isna(ts):
            ts = pd.Timestamp.now(tz="UTC")

        follow_up = row.get("follow_up_actions", [])
        if not isinstance(follow_up, list):
            follow_up = [str(follow_up)] if str(follow_up).strip() else []

        return {
            "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "date": ts.date().isoformat(),
            "network_type": str(row.get("network_type", row.get("source_network_type", "unknown"))),
            "entity_label": str(row.get("report_entity", f"{row.get('network_type', 'unknown')} network")),
            "severity_label": str(row.get("severity_label", "none")),
            "severity_score": round(self._safe_float(row.get("severity_score"), 0.0), 4),
            "reconstruction_error": round(self._safe_float(row.get("reconstruction_error"), 0.0), 6),
            "threshold": round(self._safe_float(row.get("threshold"), 0.0), 6),
            "recommended_action": str(row.get("recommended_action", "Monitor network health and review the latest anomalies")),
            "priority": str(row.get("priority", "medium")),
            "confidence": round(self._safe_float(row.get("confidence"), 0.0), 4),
            "issue_summary": str(row.get("issue_summary", "No DSO3 recommendation matched this anomaly row.")),
            "root_cause_hypothesis": str(row.get("root_cause_hypothesis", "N/A")),
            "expected_impact": str(row.get("expected_impact", "N/A")),
            "follow_up_actions": follow_up,
            "latency_ms": round(_as_float(row.get("latency_ms"), default=0.0), 3),
            "jitter_ms": round(_as_float(row.get("jitter_ms"), default=0.0), 3),
            "throughput_mbps": round(_as_float(row.get("throughput_mbps"), default=0.0), 3),
            "packet_loss_rate": round(_as_float(row.get("packet_loss_rate"), default=0.0), 3),
            "error_rate": round(_as_float(row.get("error_rate"), default=0.0), 3),
            "signal_strength_dbm": round(_as_float(row.get("signal_strength_dbm"), default=0.0), 3),
            "active_users": int(round(_as_float(row.get("active_users"), default=0.0))),
        }

    def _join_events_and_recommendations(self, event_df: pd.DataFrame, recommendations_df: pd.DataFrame | None) -> pd.DataFrame:
        if event_df is None or event_df.empty:
            return pd.DataFrame()

        seq = event_df.copy()
        if "event_timestamp" in seq.columns:
            seq["event_timestamp"] = pd.to_datetime(seq["event_timestamp"].astype(str), errors="coerce")
        elif "timestamp" in seq.columns:
            seq["event_timestamp"] = pd.to_datetime(seq["timestamp"].astype(str), errors="coerce")
        else:
            seq["event_timestamp"] = pd.NaT
        seq["network_type"] = seq["network_type"].astype(str)

        if recommendations_df is None or recommendations_df.empty:
            merged = seq.copy()
            merged["recommendation_status"] = "unmatched"
            merged["recommended_action"] = "Monitor network health and review the latest anomalies"
            merged["priority"] = "medium"
            merged["confidence"] = 0.0
            merged["issue_summary"] = "No DSO3 recommendation matched this anomaly row."
            merged["root_cause_hypothesis"] = "N/A"
            merged["expected_impact"] = "N/A"
            merged["follow_up_actions"] = [[] for _ in range(len(merged))]
            merged["model_name"] = None
            merged["recommendation_timestamp"] = pd.NaT
            merged["recommendation_id"] = None
            merged["report_entity"] = merged["network_type"].astype(str) + " network"
            return merged

        rec = recommendations_df.copy()
        if "event_timestamp" not in rec.columns:
            if "timestamp" in rec.columns:
                rec["event_timestamp"] = pd.to_datetime(rec["timestamp"].astype(str), errors="coerce")
            else:
                rec["event_timestamp"] = pd.NaT
        else:
            rec["event_timestamp"] = pd.to_datetime(rec["event_timestamp"].astype(str), errors="coerce")

        if "source_network_type" in rec.columns:
            rec["network_type"] = rec["source_network_type"].astype(str)
        elif "network_type" not in rec.columns:
            rec["network_type"] = seq["network_type"].astype(str)

        rec = rec.drop_duplicates(subset=["event_timestamp", "network_type"], keep="first")

        merged = seq.merge(rec, how="left", on=["event_timestamp", "network_type"], suffixes=("", "_reco"))
        merged["recommendation_status"] = np.where(merged["recommendation_id"].notna(), "matched", "unmatched")
        merged["recommended_action"] = merged["recommended_action"].fillna("Monitor network health and review the latest anomalies")
        merged["priority"] = merged["priority"].fillna("medium")
        merged["confidence"] = pd.to_numeric(merged["confidence"], errors="coerce").fillna(0.0)
        merged["issue_summary"] = merged["issue_summary"].fillna("No DSO3 recommendation matched this anomaly row.")
        merged["root_cause_hypothesis"] = merged["root_cause_hypothesis"].fillna("N/A")
        merged["expected_impact"] = merged["expected_impact"].fillna("N/A")
        merged["follow_up_actions"] = merged["follow_up_actions"].apply(lambda x: x if isinstance(x, list) else [])
        merged["report_entity"] = merged["network_type"].astype(str) + " network"
        if "generated_at" in merged.columns:
            merged["recommendation_timestamp"] = pd.to_datetime(merged["generated_at"].astype(str), errors="coerce")
        else:
            merged["recommendation_timestamp"] = pd.to_datetime(merged["event_timestamp"].astype(str), errors="coerce")
        return merged

    def generate_anomaly_reports(
        self,
        event_df: pd.DataFrame,
        recommendations_df: pd.DataFrame | None = None,
        output_dir: str = "reports",
        save: bool = True,
        max_reports: int | None = None,
    ):
        joined = self._join_events_and_recommendations(event_df, recommendations_df)

        if joined.empty:
            return {"joined": joined, "reports": []}

        anomaly_rows = joined[joined["is_anomaly"] == True].copy()  # noqa: E712
        if max_reports is not None:
            anomaly_rows = anomaly_rows.head(max_reports)

        reports = []
        for _, row in anomaly_rows.iterrows():
            context = self.build_anomaly_context(row)
            generated = self.generate("real_time_alert", context)
            reports.append(
                {
                    "event_timestamp": context["timestamp"],
                    "network_type": context["network_type"],
                    "report_entity": context["entity_label"],
                    "recommendation_id": row.get("recommendation_id"),
                    "content": generated["content"],
                    "metadata": generated["metadata"],
                    "context": context,
                }
            )

        if save:
            self.save_reports(reports, output_dir=output_dir)

        return {"joined": joined, "reports": reports}

    def generate_event_report(self, event_payload: dict, output_dir: str = "reports") -> dict:
        row = pd.Series(event_payload)
        context = self.build_anomaly_context(row)
        generated = self.generate("real_time_alert", context)

        report_item = {
            "event_timestamp": context["timestamp"],
            "network_type": context["network_type"],
            "report_entity": context["entity_label"],
            "recommendation_id": event_payload.get("recommendation_id"),
            "content": generated["content"],
            "metadata": generated["metadata"],
            "context": context,
        }

        self.save_reports([report_item], output_dir=output_dir)
        return report_item

    def generate_daily_reports(
        self,
        results,
        network_data,
        sequence_length,
        numeric_cols,
        min_anomaly_rate=1.0
    ):

        daily_summary = aggregate_daily_anomalies(
            results,
            network_data,
            sequence_length,
            numeric_cols
        )

        reports = {}

        last_day_per_network = {}

        for (date, network), summary in daily_summary.items():
            if network not in last_day_per_network:
                last_day_per_network[network] = summary
            else:
                if summary["date"] > last_day_per_network[network]["date"]:
                    last_day_per_network[network] = summary

        for network, summary in last_day_per_network.items():
            if summary["anomaly_rate"] < min_anomaly_rate:
                continue

            anomaly_stats = summary.get("anomaly_stats", {}) or {}
            metric_lines = [
                f"- latency_ms: {round(float(anomaly_stats.get('latency_ms', 0.0) or 0.0), 3)}",
                f"- jitter_ms: {round(float(anomaly_stats.get('jitter_ms', 0.0) or 0.0), 3)}",
                f"- throughput_mbps: {round(float(anomaly_stats.get('throughput_mbps', 0.0) or 0.0), 3)}",
                f"- packet_loss_rate: {round(float(anomaly_stats.get('packet_loss_rate', 0.0) or 0.0), 3)}",
                f"- error_rate: {round(float(anomaly_stats.get('error_rate', 0.0) or 0.0), 3)}",
                f"- signal_strength_dbm: {round(float(anomaly_stats.get('signal_strength_dbm', 0.0) or 0.0), 3)}",
                f"- active_users: {round(float(anomaly_stats.get('active_users', 0.0) or 0.0), 3)}",
            ]

            report = self.generate("daily_summary", {
                "date": summary["date"],
                "network_type": summary["network"],
                "severity_label": (
                    "normal" if summary["anomaly_rate"] == 0
                    else "low" if summary["anomaly_rate"] < 5
                    else "moderate" if summary["anomaly_rate"] < 12
                    else "high" if summary["anomaly_rate"] < 20
                    else "critical"
                ),
                "total_sequences": summary["total_sequences"],
                "anomaly_count": summary["anomaly_count"],
                "anomaly_rate": summary["anomaly_rate"],
                "mean_error": summary["mean_error"],
                "max_error": summary["max_error"],
                "threshold": summary["threshold"],
                "anomaly_metrics": "\n".join(metric_lines),
                "latency_ms": round(float(anomaly_stats.get("latency_ms", 0.0) or 0.0), 3),
                "jitter_ms": round(float(anomaly_stats.get("jitter_ms", 0.0) or 0.0), 3),
                "throughput_mbps": round(float(anomaly_stats.get("throughput_mbps", 0.0) or 0.0), 3),
                "packet_loss_rate": round(float(anomaly_stats.get("packet_loss_rate", 0.0) or 0.0), 3),
                "error_rate": round(float(anomaly_stats.get("error_rate", 0.0) or 0.0), 3),
                "signal_strength_dbm": round(float(anomaly_stats.get("signal_strength_dbm", 0.0) or 0.0), 3),
                "active_users": int(round(float(anomaly_stats.get("active_users", 0.0) or 0.0))),
            })

            reports[network] = {
                "summary": summary,
                "report": report["content"]
            }

            time.sleep(1)

        self.save_reports(reports)
        return reports

    def save_reports(self, reports, output_dir="reports"):

        os.makedirs(output_dir, exist_ok=True)

        if isinstance(reports, list):
            for item in reports:
                ts = str(item.get("event_timestamp", "unknown")).replace(":", "_").replace(" ", "_")
                network = str(item.get("network_type", "network"))
                filename = f"{network}_{ts}.txt"
                filepath = os.path.join(output_dir, filename)
                with open(filepath, "w", encoding="utf-8") as f:
                    f.write(str(item.get("content", "")))
            print(f"Saved {len(reports)} anomaly reports to {output_dir}/")
            return

        for network, data in reports.items():

            summary = data["summary"]
            report_text = data["report"]

            date = summary["date"].replace("-", "_")
            filename = f"{network}_{date}.txt"
            filepath = os.path.join(output_dir, filename)

            with open(filepath, "w", encoding="utf-8") as f:
                f.write(report_text)

        print(f"Saved {len(reports)} reports to {output_dir}/")