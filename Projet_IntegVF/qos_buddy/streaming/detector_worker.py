from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from ..utils.event_builder import _severity_label
from .contracts import AnomalyEvent
from .daily_accumulator import DailyAccumulator
from .event_queue import BoundedEventQueue
from .observability import StreamCounters


class StreamDetectorWorker:
    def __init__(
        self,
        anomaly_agent,
        scalers: dict,
        numeric_cols: list[str],
        ingest_queue: BoundedEventQueue,
        anomaly_queue: BoundedEventQueue,
        counters: StreamCounters,
        daily_queue: BoundedEventQueue | None = None,
        daily_accumulator: DailyAccumulator | None = None,
    ):
        self.anomaly_agent = anomaly_agent
        self.scalers = scalers
        self.numeric_cols = numeric_cols
        self.ingest_queue = ingest_queue
        self.anomaly_queue = anomaly_queue
        self.counters = counters
        self.daily_queue = daily_queue
        self.daily_accumulator = daily_accumulator

        self.sequence_length = anomaly_agent.sequence_length
        self._buffers = defaultdict(lambda: deque(maxlen=self.sequence_length))
        self._stop = asyncio.Event()

    def stop(self) -> None:
        self._stop.set()

    def _scale_row(self, row: dict[str, Any], network: str) -> list[float] | None:
        if network not in self.scalers:
            return None

        scaler = self.scalers[network]
        values = {}
        for col in self.numeric_cols:
            try:
                values[col] = float(row.get(col, float("nan")))
            except Exception:
                values[col] = float("nan")

        frame = pd.DataFrame([values], columns=self.numeric_cols)
        scaled = scaler.transform(frame)
        return scaled.reshape(-1).tolist()

    async def run(self) -> None:
        while not self._stop.is_set():
            try:
                row = await asyncio.wait_for(self.ingest_queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                continue

            try:
                self.counters.ingested_rows += 1

                network = str(row.get("network_type", ""))
                if not network:
                    self.counters.dropped_events += 1
                    continue

                scaled_row = self._scale_row(row, network)
                if scaled_row is None or any(np.isnan(scaled_row)):
                    self.counters.dropped_events += 1
                    continue

                buffer = self._buffers[network]
                buffer.append(scaled_row)

                if len(buffer) < self.sequence_length:
                    continue

                result = self.anomaly_agent.score_window(network, list(buffer))
                severity_label = _severity_label(bool(result["is_anomaly"]), float(result["severity_score"]))

                event_ts = pd.to_datetime(row.get("timestamp"), errors="coerce")
                if pd.isna(event_ts):
                    event_ts = pd.Timestamp(datetime.utcnow())
                event_ts_str = event_ts.strftime("%Y-%m-%d %H:%M:%S")

                event_id = f"{network}-{event_ts.strftime('%Y%m%d%H%M%S')}-{int(result['is_anomaly'])}"

                payload = dict(row)
                payload.update(
                    {
                        "network_type": network,
                        "timestamp": event_ts_str,
                        "event_timestamp": event_ts_str,
                        "source_timestamp": event_ts_str,
                        "source_network_type": network,
                        "source_tower_id": str(row.get("source_tower_id", network)),
                        "source_metric_id": str(row.get("source_metric_id", event_id)),
                        "reconstruction_error": float(result["reconstruction_error"]),
                        "threshold": float(result["threshold"]),
                        "is_anomaly": bool(result["is_anomaly"]),
                        "severity_score": float(result["severity_score"]),
                        "severity_label": severity_label,
                        "report_entity": f"{network} network",
                    }
                )

                anomaly_event = AnomalyEvent(
                    event_id=event_id,
                    network_type=network,
                    timestamp=event_ts_str,
                    payload=payload,
                    reconstruction_error=float(result["reconstruction_error"]),
                    threshold=float(result["threshold"]),
                    severity_score=float(result["severity_score"]),
                    severity_label=severity_label,
                    is_anomaly=bool(result["is_anomaly"]),
                )

                if anomaly_event.is_anomaly:
                    await self.anomaly_queue.put(anomaly_event)
                    self.counters.anomaly_events += 1

                if self.daily_accumulator is not None:
                    ready_daily = self.daily_accumulator.add(payload)
                    if self.daily_queue is not None:
                        for summary in ready_daily:
                            await self.daily_queue.put(summary)

            finally:
                self.ingest_queue.task_done()

    async def flush_daily_summaries(self) -> None:
        if self.daily_accumulator is None or self.daily_queue is None:
            return

        pending = self.daily_accumulator.flush_all()
        for summary in pending:
            await self.daily_queue.put(summary)
