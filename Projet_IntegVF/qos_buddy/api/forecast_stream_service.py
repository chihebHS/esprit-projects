from __future__ import annotations

import asyncio
import os
from collections import deque
from dataclasses import asdict
from typing import Any

import pandas as pd

from ..agents.anomaly_agent import AnomalyDetectionAgent
from ..agents.dso3_agent import DSO3Agent
from ..agents.Forecasting_Agent import ForecastingAgent
from ..agents.report_agent import ReportAgent
from ..preprocessing.preprocessor import QoSPreprocessor
from ..streaming.rate_limit import ApiRateBudgetGuard
from ..utils.model_registry import ModelRegistry
from ..streaming.forecast_stream_runtime import ForecastingStreamRuntime
from .report_index import ReportIndex
from .severity import ui_severity_from_label

class ForecastingStreamService:
    
    def __init__(self, workspace_root: str):
        self.workspace_root = os.path.abspath(workspace_root)
        self.report_index = ReportIndex(self.workspace_root)
        
        self._runtime: ForecastingStreamRuntime | None = None
        self._preprocessor: QoSPreprocessor | None = None
        self._running = False
        
        self._latest_metrics: deque[dict[str, Any]] = deque(maxlen=300)

        self._anomaly_cache: dict[str, dict[str, Any]] = {}
        self._seen_anomaly_ids: set[str] = set()
        self._last_anomaly_idx = 0

        self._daily_cache: dict[str, dict[str, Any]] = {}
        self._seen_daily_ids: set[str] = set()
        self._last_daily_idx = 0

    async def initialize(self) -> None:
        if self._runtime is not None:
            return

        print("[ForecastService] Initializing...")

        preprocessor = QoSPreprocessor()
        anomaly_agent = AnomalyDetectionAgent(preprocessor.numeric_cols)
        dso3_agent = DSO3Agent()
        report_agent = ReportAgent()
        forecasting_agent = ForecastingAgent(
            numeric_cols=preprocessor.numeric_cols,
            sequence_length=30,
            horizon=3,
        )
        registry = ModelRegistry()

        scalers: dict[str, Any] = {}
        if os.path.isdir(registry.base_path):
            for file in os.listdir(registry.base_path):
                if file.endswith("_scaler.pkl"):
                    network = file.replace("_scaler.pkl", "")
                    scalers[network] = registry.load_scaler(network)

        if not scalers:
            print("[ForecastService] Building scalers from training data...")
            train_result = preprocessor.run_train()
            _, built_scalers = train_result
            for network, scaler in built_scalers.items():
                registry.save_scaler(network, scaler)
            scalers = built_scalers

        if not scalers:
            raise RuntimeError("No scalers available")

        print("[ForecastService] Loading models...")
        anomaly_agent.load(scalers.keys())
        forecasting_agent.load_all()

        output_dir = os.path.abspath(os.path.join(self.workspace_root, "qos_buddy", "reports_forecast_stream"))
        os.makedirs(output_dir, exist_ok=True)

        limiter = ApiRateBudgetGuard(requests_per_minute=5, requests_per_day=1000)

        runtime = ForecastingStreamRuntime(
            forecasting_agent=forecasting_agent,
            anomaly_agent=anomaly_agent,
            dso3_agent=dso3_agent,
            report_agent=report_agent,
            scalers=scalers,
            numeric_cols=preprocessor.numeric_cols,
            output_dir=output_dir,
            sequence_length=30,
            forecast_interval_seconds=5.0,
            limiter=limiter,
        )

        print("[ForecastService] Loading initial data...")
        source_df = preprocessor.clean(preprocessor.load_data())
        initial_data = {}
        
        for network in scalers.keys():
            network_df = source_df[source_df["network_type"] == network].copy()
            initial_data[network] = network_df

        await runtime.initialize_buffers(initial_data)

        self._runtime = runtime
        self._preprocessor = preprocessor

        print("[ForecastService] Initialization complete")

    @property
    def is_running(self) -> bool:
        return self._running

    async def start_stream(self) -> None:
        await self.initialize()

        if self._running:
            return

        runtime = self._runtime
        if runtime is None:
            raise RuntimeError("Runtime is not initialized")

        print("[ForecastService] Starting forecast stream...")
        await runtime.start()
        self._running = True

    async def stop_stream(self) -> None:
        self._running = False
        print("[ForecastService] Stopping stream...")

        if self._runtime is not None:
            try:
                await asyncio.wait_for(self._runtime.wait_until_idle(), timeout=3.0)
            except asyncio.TimeoutError:
                print("[ForecastService] Queue drain timeout")

            await self._runtime.stop()

    async def status(self) -> dict[str, Any]:
        await self.initialize()
        return {
            "running": self._running,
            "runtime_status": await self._runtime.status() if self._runtime else {},
            "buffer_size": len(self._latest_metrics),
            "counters": asdict(self._runtime.counters) if self._runtime else {},
        }

    async def ingest_telemetry_row(self, row: dict[str, Any]) -> None:
        await self.initialize()
        if self._runtime is None:
            return
        telemetry = self._serialize_telemetry_row(row)
        self._latest_metrics.append(telemetry)
        self._runtime.ingest_telemetry_row(row)

    def _serialize_telemetry_row(self, row: dict[str, Any]) -> dict[str, Any]:
        ts_value = row.get("timestamp")
        ts = pd.to_datetime("")
        if ts_value is not None:
            ts = pd.to_datetime(str(ts_value), errors="coerce")
        timestamp = ts.isoformat() if not pd.isna(ts) else str(row.get("timestamp"))

        serialized: dict[str, Any] = {
            "timestamp": timestamp,
            "network_type": str(row.get("network_type", "unknown")),
        }
        for metric in (self._preprocessor.numeric_cols if self._preprocessor else []):
            try:
                serialized[metric] = float(row.get(metric, 0.0))
            except Exception:
                serialized[metric] = 0.0
        return serialized

    async def _publish_new_anomalies(self) -> None:
        if self._runtime is None:
            return

        reports = self._runtime.dso4_consumer.generated_reports
        if self._last_anomaly_idx >= len(reports):
            return

        for report_event in reports[self._last_anomaly_idx:]:
            anomaly_event = report_event.recommendation_event.anomaly_event
            report_payload = report_event.report
            anomaly_id = anomaly_event.event_id

            item = {
                "id": anomaly_id,
                "event_timestamp": anomaly_event.timestamp,
                "network_type": anomaly_event.network_type,
                "severity_label": anomaly_event.severity_label,
                "severity_score": float(anomaly_event.severity_score),
                "ui_severity": ui_severity_from_label(anomaly_event.severity_label, is_anomaly=bool(anomaly_event.is_anomaly)),
                "reconstruction_error": float(anomaly_event.reconstruction_error),
                "threshold": float(anomaly_event.threshold),
                "is_anomaly": bool(anomaly_event.is_anomaly),
                "payload": anomaly_event.payload,
                "report_preview": str(report_payload.get("content", ""))[:240],
                "unread": anomaly_id not in self._seen_anomaly_ids,
                "source": "forecast",
            }

            self._anomaly_cache[anomaly_id] = {
                "item": item,
                "content": str(report_payload.get("content", "")),
            }
            self._seen_anomaly_ids.add(anomaly_id)

        self._last_anomaly_idx = len(reports)

    async def _publish_new_daily(self) -> None:
        if self._runtime is None:
            return
        if not hasattr(self._runtime, 'daily_consumer'):
            return

        daily = self._runtime.daily_consumer.generated_daily
        if self._last_daily_idx >= len(daily):
            return

        for report in daily[self._last_daily_idx:]:
            anomaly_rate = report.get("anomaly_rate", 0.0)
            forecast_count = report.get("forecast_anomaly_count", 0)
            
            if anomaly_rate == 0:
                severity_level = "normal"
            elif anomaly_rate < 5:
                severity_level = "low"
            elif anomaly_rate < 12:
                severity_level = "moderate"
            elif anomaly_rate < 20:
                severity_level = "high"
            else:
                severity_level = "critical"

            report_id = f"{report['network']}:{report['date']}"
            item = {
                "id": report_id,
                "network_type": report["network"],
                "date": report["date"],
                "severity_label": severity_level,
                "anomaly_rate": anomaly_rate,
                "forecast_anomaly_count": forecast_count,
                "has_forecast_risk": forecast_count > 0,
                "ui_severity": severity_level,
                "unread": report_id not in self._seen_daily_ids,
            }
            self._daily_cache[report_id] = {
                "item": item,
                "content": report.get("content", ""),
            }
            self._seen_daily_ids.add(report_id)

        self._last_daily_idx = len(daily)

    async def list_anomalies(self) -> list[dict[str, Any]]:
        await self.initialize()
        await self._publish_new_anomalies()

        items = [entry["item"] for entry in self._anomaly_cache.values()]
        items.sort(key=lambda x: x.get("event_timestamp", ""), reverse=True)
        return items

    async def get_anomaly_report(self, anomaly_id: str) -> dict[str, Any] | None:
        await self.initialize()

        cached = self._anomaly_cache.get(anomaly_id)
        if cached:
            item = dict(cached["item"])
            item["content"] = cached["content"]
            item["unread"] = False
            return item

        if self._runtime is None:
            return None

        for report_event in reversed(self._runtime.dso4_consumer.generated_reports):
            anomaly_event = report_event.recommendation_event.anomaly_event
            if anomaly_event.event_id != anomaly_id:
                continue

            content = str(report_event.report.get("content", ""))

            if not content:
                content = self.report_index.read_anomaly_report(anomaly_event.network_type, anomaly_event.timestamp) or ""
                print(f"1Content: {content}")
            if not content:
                try:
                    reports_dir = os.path.join(self.workspace_root, "qos_buddy", "reports_stream")
                    ts_fragment = "".join(ch for ch in str(anomaly_event.timestamp) if ch.isdigit())
                    for fname in os.listdir(reports_dir):
                        if anomaly_event.network_type in fname and ts_fragment and ts_fragment in "".join(ch for ch in fname if ch.isdigit()):
                            fp = os.path.join(reports_dir, fname)
                            try:
                                with open(fp, "r", encoding="utf-8") as fh:
                                    content = fh.read()
                                    print(f"2Content: {content}")
                                    break
                            except Exception:
                                continue
                except Exception:                    
                    pass
            return {
                "id": anomaly_id,
                "network_type": anomaly_event.network_type,
                "event_timestamp": anomaly_event.timestamp,
                "severity_label": anomaly_event.severity_label,
                "ui_severity": ui_severity_from_label(anomaly_event.severity_label, is_anomaly=bool(anomaly_event.is_anomaly)),
                "content": content,
                "unread": False,
                "source": "forecast",
            }

        return None

    async def list_daily_reports(self) -> list[dict[str, Any]]:
        await self.initialize()
        await self._publish_new_daily()

        cached = [entry["item"] for entry in self._daily_cache.values()]
        cached.sort(key=lambda x: (x.get("date", ""), x.get("network_type", "")), reverse=True)
        return cached

    async def get_daily_report(self, report_id: str) -> dict[str, Any] | None:
        await self.initialize()
        await self._publish_new_daily()

        normalized_id = (report_id or "").strip().rstrip("/")

        def _resolve(cache_key: str) -> dict[str, Any] | None:
            cached_entry = self._daily_cache.get(cache_key)
            if cached_entry is not None:
                return cached_entry
            for existing_key, existing_entry in self._daily_cache.items():
                if existing_key.strip().rstrip("/") == cache_key:
                    return existing_entry
            return None

        cached = _resolve(normalized_id)
        if cached:
            item = dict(cached["item"])
            item["content"] = cached["content"]
            item["unread"] = False
            if "forecast_anomaly_count" not in item:
                item["forecast_anomaly_count"] = 0
            if "has_forecast_risk" not in item:
                item["has_forecast_risk"] = False
            return item

        return None