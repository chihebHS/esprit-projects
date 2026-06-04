from __future__ import annotations

import asyncio
import json
import os
from collections import deque
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Optional

import pandas as pd

from ..agents.anomaly_agent import AnomalyDetectionAgent
from ..agents.dso3_agent import DSO3Agent
from ..agents.report_agent import ReportAgent
from ..preprocessing.preprocessor import QoSPreprocessor
from ..streaming.rate_limit import ApiRateBudgetGuard
from ..streaming.runtime import StreamingRuntime
from ..utils.model_registry import ModelRegistry
from .report_index import ReportIndex
from .severity import ui_severity_from_label, ui_severity_from_score


class SSEBroker:
    def __init__(self):
        self._clients: set[asyncio.Queue] = set()

    async def publish(self, event_type: str, payload: dict[str, Any]) -> None:
        if not self._clients:
            return

        envelope = {
            "type": event_type,
            "payload": payload,
            "published_at": datetime.now(timezone.utc).isoformat(),
        }

        stale: list[asyncio.Queue] = []
        for queue in self._clients:
            try:
                queue.put_nowait(envelope)
            except asyncio.QueueFull:
                stale.append(queue)

        for queue in stale:
            self._clients.discard(queue)

    async def subscribe(self):
        queue: asyncio.Queue = asyncio.Queue(maxsize=128)
        self._clients.add(queue)
        try:
            while True:
                message = await queue.get()
                yield f"data: {json.dumps(message)}\n\n"
        finally:
            self._clients.discard(queue)


class QoSBuddyStreamService:
    def __init__(self, workspace_root: str):
        self.workspace_root = os.path.abspath(workspace_root)
        self.report_index = ReportIndex(self.workspace_root)
        self.broker = SSEBroker()

        self._runtime: StreamingRuntime | None = None
        self._preprocessor: QoSPreprocessor | None = None
        self._source_df: pd.DataFrame | None = None
        self._producer_task: asyncio.Task | None = None
        self._running = False

        self._latest_metrics: deque[dict[str, Any]] = deque(maxlen=300)
        self._last_anomaly_idx = 0
        self._last_daily_idx = 0

        self._anomaly_cache: dict[str, dict[str, Any]] = {}
        self._daily_cache: dict[str, dict[str, Any]] = {}
        self._seen_anomaly_ids: set[str] = set()
        self._seen_daily_ids: set[str] = set()

        self._forecast_ingest: Optional[Callable[[dict[str, Any]], Awaitable[None]]] = None

    def set_forecast_ingest(
        self,
        fn: Callable[[dict[str, Any]], Awaitable[None]] | None,
    ) -> None:
        self._forecast_ingest = fn

    async def initialize(self) -> None:
        if self._runtime is not None:
            return

        preprocessor = QoSPreprocessor()
        anomaly_agent = AnomalyDetectionAgent(preprocessor.numeric_cols)
        dso3_agent = DSO3Agent()
        report_agent = ReportAgent()
        registry = ModelRegistry()

        scalers: dict[str, Any] = {}
        if os.path.isdir(registry.base_path):
            for file in os.listdir(registry.base_path):
                if file.endswith("_scaler.pkl"):
                    network = file.replace("_scaler.pkl", "")
                    scalers[network] = registry.load_scaler(network)

        if not scalers:
            train_result = preprocessor.run_train()
            _, built_scalers = train_result
            for network, scaler in built_scalers.items():
                registry.save_scaler(network, scaler)
            scalers = built_scalers

        if not scalers:
            raise RuntimeError("No scalers available after auto-build. Verify dataset and preprocessing pipeline.")

        anomaly_agent.load(scalers.keys())

        output_dir = os.path.abspath(os.path.join(self.workspace_root, "qos_buddy", "reports_stream"))
        limiter = ApiRateBudgetGuard(requests_per_minute=5, requests_per_day=1000)
        runtime = StreamingRuntime(
            anomaly_agent=anomaly_agent,
            dso3_agent=dso3_agent,
            report_agent=report_agent,
            scalers=scalers,
            numeric_cols=preprocessor.numeric_cols,
            output_dir=output_dir,
            limiter=limiter,
            queue_size=2000,
        )

        source_df = preprocessor.clean(preprocessor.load_data())

        self._preprocessor = preprocessor
        self._runtime = runtime
        self._source_df = source_df

    @property
    def is_running(self) -> bool:
        return self._running

    async def start_stream(self, rows_per_second: float = 2.0, max_rows: int | None = None, loop: bool = True) -> None:
        await self.initialize()

        if self._running:
            return

        runtime = self._runtime
        if runtime is None:
            raise RuntimeError("Streaming runtime is not initialized")

        await runtime.start()
        self._running = True
        self._producer_task = asyncio.create_task(
            self._produce(rows_per_second=rows_per_second, max_rows=max_rows, loop=loop),
            name="qos-buddy-stream-producer",
        )

    async def stop_stream(self) -> None:
        self._running = False
        print("[StreamService] Stopping stream...")

        # Cancel producer task immediately
        if self._producer_task is not None:
            self._producer_task.cancel()
            try:
                await asyncio.wait_for(
                    asyncio.gather(self._producer_task, return_exceptions=True),
                    timeout=2.0
                )
            except asyncio.TimeoutError:
                print("[StreamService] Producer task did not finish within timeout, forcing cancel")
            self._producer_task = None

        # Stop runtime consumers and wait for graceful shutdown with timeout
        if self._runtime is not None:
            try:
                print("[StreamService] Waiting for queues to drain (max 3 seconds)...")
                await asyncio.wait_for(self._runtime.wait_until_idle(), timeout=3.0)
                print("[StreamService] Queues drained successfully")
            except asyncio.TimeoutError:
                print("[StreamService] Queue drain timeout, forcing stop of consumers")
            
            # Stop all consumers and tasks
            print("[StreamService] Stopping consumers...")
            await self._runtime.stop()
            print("[StreamService] Stream stopped successfully")

    async def _produce(self, rows_per_second: float, max_rows: int | None, loop: bool) -> None:
        interval = 1.0 / rows_per_second if rows_per_second > 0 else 0.0

        while self._running:
            source_df = self._source_df
            runtime = self._runtime
            if source_df is None or runtime is None:
                self._running = False
                return

            df = source_df.copy()
            if max_rows is not None:
                df = df.head(max_rows)

            for _, row in df.iterrows():
                if not self._running:
                    break

                raw_row = row.to_dict()
                row_dict = {str(k): v for k, v in raw_row.items()}
                await runtime.submit_row(row_dict)

                telemetry = self._serialize_telemetry_row(row_dict)
                self._latest_metrics.append(telemetry)
                await self.broker.publish("telemetry", telemetry)

                if self._forecast_ingest:
                    try:
                        await self._forecast_ingest(telemetry)
                    except Exception as e:
                        print(f"[StreamService] forecast ingest skipped: {e}")

                await self._publish_new_anomalies()
                await self._publish_new_daily()

                if interval > 0:
                    await asyncio.sleep(interval)

            if not loop:
                break

        self._running = False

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
            }

            self._anomaly_cache[anomaly_id] = {
                "item": item,
                "content": str(report_payload.get("content", "")),
            }
            self._seen_anomaly_ids.add(anomaly_id)
            await self.broker.publish("anomaly", item)

        self._last_anomaly_idx = len(reports)

    async def _publish_new_daily(self) -> None:
        if self._runtime is None:
            return

        daily = self._runtime.daily_consumer.generated_daily
        if self._last_daily_idx >= len(daily):
            return

        for report in daily[self._last_daily_idx:]:
            report_id = f"{report['network']}:{report['date']}"
            item = {
                "id": report_id,
                "network_type": report["network"],
                "date": report["date"],
                "ui_severity": ui_severity_from_score(1.0, 1.0),
                "unread": report_id not in self._seen_daily_ids,
            }
            self._daily_cache[report_id] = {
                "item": item,
                "content": report.get("content", ""),
            }
            self._seen_daily_ids.add(report_id)
            await self.broker.publish("daily_report", item)

        self._last_daily_idx = len(daily)

    def _compute_sla_thresholds(self) -> dict[str, float]:
        """Compute SLA thresholds based on percentiles of latest metrics."""
        if not self._latest_metrics or len(self._latest_metrics) < 10:
            # Return defaults if insufficient data
            return {
                "latency_ms": 120.0,
                "jitter_ms": 30.0,
                "throughput_mbps": 25.0,
                "packet_loss_rate": 0.8,
                "error_rate": 0.6,
                "signal_strength_dbm": -95.0,
            }

        try:
            df = pd.DataFrame(list(self._latest_metrics))
            
            # For metrics where high values are bad (latency, jitter, etc.), use 90th percentile
            latency_p90 = df["latency_ms"].quantile(0.90) if "latency_ms" in df.columns else 120.0
            jitter_p90 = df["jitter_ms"].quantile(0.90) if "jitter_ms" in df.columns else 30.0
            packet_loss_p90 = df["packet_loss_rate"].quantile(0.90) if "packet_loss_rate" in df.columns else 0.8
            error_rate_p90 = df["error_rate"].quantile(0.90) if "error_rate" in df.columns else 0.6

            # For metrics where low values are bad (throughput, signal), use 10th percentile
            throughput_p10 = df["throughput_mbps"].quantile(0.10) if "throughput_mbps" in df.columns else 25.0
            signal_p10 = df["signal_strength_dbm"].quantile(0.10) if "signal_strength_dbm" in df.columns else -95.0

            return {
                "latency_ms": float(max(latency_p90, 50.0)),  # Min 50ms threshold
                "jitter_ms": float(max(jitter_p90, 15.0)),   # Min 15ms threshold
                "throughput_mbps": float(min(throughput_p10, 20.0)),  # Cap at 20mbps
                "packet_loss_rate": float(max(packet_loss_p90, 0.5)),  # Min 0.5% threshold
                "error_rate": float(max(error_rate_p90, 0.3)),  # Min 0.3% threshold
                "signal_strength_dbm": float(max(signal_p10, -100.0)),  # Cap at -100dBm
            }
        except Exception:
            # Fallback to defaults on any error
            return {
                "latency_ms": 120.0,
                "jitter_ms": 30.0,
                "throughput_mbps": 25.0,
                "packet_loss_rate": 0.8,
                "error_rate": 0.6,
                "signal_strength_dbm": -95.0,
            }

    async def status(self) -> dict[str, Any]:
        await self.initialize()
        counters = asdict(self._runtime.counters) if self._runtime else {}
        return {
            "running": self._running,
            "counters": counters,
            "latest_timestamp": self._latest_metrics[-1]["timestamp"] if self._latest_metrics else None,
            "buffer_size": len(self._latest_metrics),
            "data_source": getattr(self._preprocessor, "data_source", "unknown"),
            "sla_thresholds": self._compute_sla_thresholds(),
        }

    async def list_metrics(self, limit: int = 120) -> list[dict[str, Any]]:
        await self.initialize()
        if limit <= 0:
            return []
        return list(self._latest_metrics)[-limit:]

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

            return {
                "id": anomaly_id,
                "network_type": anomaly_event.network_type,
                "event_timestamp": anomaly_event.timestamp,
                "severity_label": anomaly_event.severity_label,
                "ui_severity": ui_severity_from_label(anomaly_event.severity_label),
                "content": content,
                "unread": False,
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

        cached = self._daily_cache.get(report_id)
        if cached:
            item = dict(cached["item"])
            item["content"] = cached["content"]
            item["unread"] = False
            return item

        return None
