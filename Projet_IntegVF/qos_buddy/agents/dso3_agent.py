from __future__ import annotations

import ast
import json
import os
import re
import time
from datetime import datetime, timezone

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

from ..utils.event_builder import make_generated_at


DSO3_COLUMNS = [
    "recommendation_id",
    "timestamp",
    "target_entity",
    "recommended_action",
    "priority",
    "confidence",
    "issue_summary",
    "root_cause_hypothesis",
    "expected_impact",
    "follow_up_actions",
    "parse_status",
    "source_metric_id",
    "source_tower_id",
    "source_timestamp",
    "model_name",
    "generated_at",
    "raw_output",
    "source_network_type",
    "event_timestamp",
]


class DSO3Agent:
    def __init__(self, model_name: str = "llama-3.3-70b-versatile", output_dir: str = "exports"):
        load_dotenv()

        api_key = os.getenv("GROQ_API_KEY", "").strip()
        self.client = Groq(api_key=api_key) if api_key and Groq is not None else None
        self.model_name = model_name
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def _build_prompt(self, row: pd.Series) -> str:
        return f"""
You are an autonomous telecom QoS analyst.
Return strict JSON only with the following keys:
- recommendation_id
- timestamp
- target_entity
- recommended_action
- priority
- confidence
- issue_summary
- root_cause_hypothesis
- expected_impact
- follow_up_actions

Context:
- timestamp: {row.get('timestamp')}
- network_type: {row.get('network_type')}
- severity_label: {row.get('severity_label')}
- reconstruction_error: {row.get('reconstruction_error')}
- threshold: {row.get('threshold')}
- severity_score: {row.get('severity_score')}
- latency_ms: {row.get('latency_ms')}
- jitter_ms: {row.get('jitter_ms')}
- throughput_mbps: {row.get('throughput_mbps')}
- packet_loss_rate: {row.get('packet_loss_rate')}
- error_rate: {row.get('error_rate')}
- signal_strength_dbm: {row.get('signal_strength_dbm')}
- active_users: {row.get('active_users')}

Rules:
- Use the row context only.
- Do not mention hidden scores or ML models.
- follow_up_actions must be an array of short action strings.
""".strip()

    @staticmethod
    def _as_float(value, default: float = float("nan")) -> float:
        try:
            if value is None:
                return default
            return float(value)
        except Exception:
            return default

    def _heuristic_recommendation(self, row: pd.Series) -> dict:
        packet_loss = self._as_float(row.get("packet_loss_rate"))
        error_rate = self._as_float(row.get("error_rate"))
        throughput = self._as_float(row.get("throughput_mbps"))
        latency = self._as_float(row.get("latency_ms"))
        signal = self._as_float(row.get("signal_strength_dbm"))
        severity_score = self._as_float(row.get("severity_score"))

        action = "Monitor network health and review the latest anomalies"
        issue_summary = "Anomaly detected in the QoS metrics"
        root_cause = "Network congestion or configuration drift"
        impact = "Potential service degradation for active users"
        priority = "medium"
        follow_up = ["Monitor network performance", "Recheck the affected KPI trends"]

        if pd.notna(packet_loss) and packet_loss >= 3:
            action = "Investigate packet loss and adjust network configuration"
            issue_summary = "Elevated packet loss observed"
            root_cause = "Congestion, interference, or faulty network equipment"
            impact = "Reduced throughput and degraded user experience"
            priority = "high"
            follow_up = ["Inspect backhaul and radio conditions", "Apply configuration tuning"]
        elif pd.notna(signal) and signal <= -100:
            action = "Inspect radio coverage and signal quality"
            issue_summary = "Weak signal strength observed"
            root_cause = "Coverage gap, antenna issue, or local interference"
            impact = "Connection instability and slower data rates"
            priority = "high"
            follow_up = ["Validate coverage map", "Check antenna alignment and interference"]
        elif pd.notna(throughput) and throughput <= 1:
            action = "Optimize traffic handling and throughput allocation"
            issue_summary = "Low throughput observed"
            root_cause = "Congestion or resource contention"
            impact = "Poor user experience for data-heavy services"
            priority = "medium"
            follow_up = ["Review capacity utilization", "Monitor throughput after adjustments"]
        elif pd.notna(error_rate) and error_rate >= 1:
            action = "Check equipment health and error rate trends"
            issue_summary = "High error rate detected"
            root_cause = "Faulty equipment or unstable link conditions"
            impact = "Increased retransmissions and degraded stability"
            priority = "high"
            follow_up = ["Inspect equipment logs", "Validate link stability"]
        elif pd.notna(latency) and latency >= 400:
            action = "Reduce latency by reviewing routing and congestion"
            issue_summary = "High latency detected"
            root_cause = "Path congestion or inefficient routing"
            impact = "Slower real-time and interactive services"
            priority = "medium"
            follow_up = ["Check routing path health", "Monitor end-to-end delay after changes"]

        if pd.notna(severity_score) and severity_score >= 1.5:
            priority = "critical" if severity_score >= 2 else "high"

        timestamp = pd.to_datetime(str(row.get("timestamp", "")), errors="coerce")
        timestamp_str = timestamp.strftime("%Y-%m-%d %H:%M:%S") if not pd.isna(timestamp) else str(row.get("timestamp"))
        network_type = str(row.get("network_type", "unknown"))
        source_metric_id = str(row.get("source_metric_id", f"QoS-{timestamp_str}-{network_type}"))

        return {
            "recommendation_id": f"QoS-{timestamp.strftime('%Y%m%d%H%M%S') if not pd.isna(timestamp) else 'unknown'}-{network_type}",
            "timestamp": timestamp_str,
            "target_entity": f"{network_type} network",
            "recommended_action": action,
            "priority": priority,
            "confidence": 0.6 if priority in {"medium", "high"} else 0.75,
            "issue_summary": issue_summary,
            "root_cause_hypothesis": root_cause,
            "expected_impact": impact,
            "follow_up_actions": follow_up,
            "parse_status": "fallback",
            "source_metric_id": source_metric_id,
            "source_tower_id": str(row.get("source_tower_id", network_type)),
            "source_timestamp": timestamp_str,
            "model_name": self.model_name if self.client else "heuristic-fallback",
            "generated_at": make_generated_at(),
            "raw_output": json.dumps({"fallback": True}, ensure_ascii=False),
            "source_network_type": network_type,
            "event_timestamp": timestamp_str,
        }

    def _parse_response(self, text: str) -> dict:
        cleaned = text.strip()

        for candidate in (cleaned, re.sub(r"^```json\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)):
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass

        try:
            match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if match:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, dict):
                    return parsed
        except Exception:
            pass

        return {}

    def _coerce_follow_up(self, value):
        if isinstance(value, list):
            return value
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return []
        if isinstance(value, str):
            try:
                parsed = ast.literal_eval(value)
                if isinstance(parsed, list):
                    return parsed
            except Exception:
                return [value] if value.strip() else []
        return [str(value)]

    def generate_row(self, row: pd.Series) -> dict:
        if self.client is None:
            return self._heuristic_recommendation(row)

        prompt = self._build_prompt(row)
        last_error = None

        for attempt in range(1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {
                            "role": "system",
                            "content": "You generate strict JSON only.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.15,
                    max_tokens=350,
                    top_p=0.9,
                )

                content = response.choices[0].message.content if response and response.choices else ""
                if content is None:
                    content = ""
                parsed = self._parse_response(content)
                if not parsed:
                    raise ValueError("Unable to parse model response as JSON")

                ts_value = parsed.get("timestamp", row.get("timestamp"))
                timestamp = pd.to_datetime(str(ts_value), errors="coerce")
                timestamp_str = timestamp.strftime("%Y-%m-%d %H:%M:%S") if not pd.isna(timestamp) else str(row.get("timestamp"))
                network_type = str(row.get("network_type", "unknown"))

                record = {
                    "recommendation_id": str(parsed.get("recommendation_id", f"QoS-{timestamp_str}-{network_type}")),
                    "timestamp": timestamp_str,
                    "target_entity": str(parsed.get("target_entity", f"{network_type} network")),
                    "recommended_action": str(parsed.get("recommended_action", "Monitor network health and review the latest anomalies")),
                    "priority": str(parsed.get("priority", "medium")).lower(),
                    "confidence": float(parsed.get("confidence", 0.0) or 0.0),
                    "issue_summary": str(parsed.get("issue_summary", "Anomaly detected in the QoS metrics")),
                    "root_cause_hypothesis": str(parsed.get("root_cause_hypothesis", "Network congestion or configuration drift")),
                    "expected_impact": str(parsed.get("expected_impact", "Potential service degradation for active users")),
                    "follow_up_actions": self._coerce_follow_up(parsed.get("follow_up_actions", [])),
                    "parse_status": "parsed",
                    "source_metric_id": str(row.get("source_metric_id", f"QoS-{timestamp_str}-{network_type}")),
                    "source_tower_id": str(row.get("source_tower_id", network_type)),
                    "source_timestamp": timestamp_str,
                    "model_name": self.model_name,
                    "generated_at": make_generated_at(),
                    "raw_output": content,
                    "source_network_type": network_type,
                    "event_timestamp": timestamp_str,
                }
                return record

            except Exception as exc:
                last_error = exc
                err_text = str(exc)
                if any(token in err_text for token in ["429", "503", "overloaded", "rate_limit"]):
                    time.sleep((attempt + 1) * 2)
                    continue
                break

        fallback = self._heuristic_recommendation(row)
        fallback["parse_status"] = f"error:{last_error}" if last_error else "fallback"
        fallback["raw_output"] = str(last_error) if last_error else fallback["raw_output"]
        return fallback

    def generate_event_recommendation(self, event_payload: dict) -> dict:
        row = pd.Series(event_payload)
        return self.generate_row(row)

    def generate_recommendations(self, event_df: pd.DataFrame, anomalies_only: bool = True) -> pd.DataFrame:
        if event_df is None or event_df.empty:
            return pd.DataFrame(columns=DSO3_COLUMNS)

        work_df = event_df.copy()
        if anomalies_only and "is_anomaly" in work_df.columns:
            work_df = work_df[work_df["is_anomaly"] == True]  # noqa: E712

        if work_df.empty:
            return pd.DataFrame(columns=DSO3_COLUMNS)

        records = []
        for _, row in work_df.iterrows():
            records.append(self.generate_row(row))

        df = pd.DataFrame(records)
        for col in DSO3_COLUMNS:
            if col not in df.columns:
                df[col] = pd.Series(dtype="object")

        df = df[DSO3_COLUMNS]
        return df

    def save_outputs(
        self,
        recommendations: pd.DataFrame,
        output_path: str | None = None,
        eval_path: str | None = None,
    ) -> tuple[str, str]:
        os.makedirs(self.output_dir, exist_ok=True)

        output_path = output_path or os.path.join(self.output_dir, "dso3_llm_recommendations.csv")
        eval_path = eval_path or os.path.join(self.output_dir, "dso3_llm_eval_summary.json")

        recommendations.to_csv(output_path, index=False)

        parse_status = recommendations["parse_status"].astype(str) if "parse_status" in recommendations.columns else pd.Series(dtype=str)
        summary = {
            "schema_validity_rate": round(float((parse_status == "parsed").mean()) if len(parse_status) else 0.0, 4),
            "fallback_rate": round(float((parse_status == "fallback").mean()) if len(parse_status) else 0.0, 4),
            "row_count": int(len(recommendations)),
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

        with open(eval_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        return output_path, eval_path