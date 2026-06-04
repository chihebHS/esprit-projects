from __future__ import annotations

import asyncio
from collections import deque
from datetime import datetime, timezone, timedelta
from typing import Any

import numpy as np
import pandas as pd

from ..agents.anomaly_agent import AnomalyDetectionAgent
from ..agents.dso3_agent import DSO3Agent
from ..agents.report_agent import ReportAgent
from ..agents.Forecasting_Agent import ForecastingAgent
from .consumers import DSO3Consumer, DSO4Consumer, DailyReportConsumer
from .daily_accumulator import DailyAccumulator
from .event_queue import BoundedEventQueue
from .observability import StreamCounters
from ..utils.event_builder import _severity_label
from .contracts import AnomalyEvent


class ForecastingStreamRuntime:
    """
    Pipeline de streaming basé sur les prédictions du Forecasting.
    
    Workflow:
    1. Charge les dernières 30 timesteps (sequence_length)
    2. Les passe au ForecastingAgent → obtient 3 min de prédictions
    3. Pour chaque timestep prédit:
       - Crée un AnomalyEvent
       - Le passe à DSO3Consumer
       - Génère recommandations et rapports
    4. Boucle infinie: réutilise les prédictions comme nouveaux inputs
    """

    def __init__(
        self,
        forecasting_agent: ForecastingAgent,
        anomaly_agent: AnomalyDetectionAgent,
        dso3_agent: DSO3Agent,
        report_agent: ReportAgent,
        scalers: dict,
        numeric_cols: list[str],
        output_dir: str,
        sequence_length: int = 30,
        forecast_interval_seconds: float = 5.0,  # toutes les 5 sec = 1 prédiction
        limiter=None,
        queue_size: int = 2000,
    ):
        self.forecasting_agent = forecasting_agent
        self.anomaly_agent = anomaly_agent
        self.dso3_agent = dso3_agent
        self.report_agent = report_agent
        self.scalers = scalers
        self.numeric_cols = numeric_cols
        self.output_dir = output_dir
        self.sequence_length = sequence_length
        self.forecast_interval_seconds = forecast_interval_seconds
        self.limiter = limiter
        # Ajoute dans __init__
        self._last_flush_by_network: dict[str, datetime] = {}

        self.counters = StreamCounters()

        # Queues
        self.recommendation_queue = BoundedEventQueue(maxsize=queue_size, name="recommendations")
        self.daily_queue = BoundedEventQueue(maxsize=queue_size, name="daily")
        self.daily_accumulator = DailyAccumulator(numeric_cols=numeric_cols)

        # Consumers
        self.dso3_consumer = DSO3Consumer(
            dso3_agent=dso3_agent,
            in_queue=BoundedEventQueue(maxsize=queue_size, name="anomalies"),
            out_queue=self.recommendation_queue,
            counters=self.counters,
            limiter=limiter,
        )
        self.anomaly_queue = self.dso3_consumer.in_queue

        self.dso4_consumer = DSO4Consumer(
            report_agent=report_agent,
            in_queue=self.recommendation_queue,
            counters=self.counters,
            limiter=limiter,
            output_dir=output_dir,
        )

        self.daily_consumer = DailyReportConsumer(
            report_agent=report_agent,
            in_queue=self.daily_queue,
            counters=self.counters,
            limiter=limiter,
            output_dir=output_dir,
        )

        # État du streaming
        self._tasks: list[asyncio.Task] = []
        self._running = False
        self._buffer_by_network: dict[str, deque] = {}
        self._last_timestamp_by_network: dict[str, datetime] = {}

    async def initialize_buffers(self, initial_data: dict[str, pd.DataFrame]) -> None:
        """
        Initialise les buffers circulaires avec les dernières 30 timesteps de chaque réseau.
        
        initial_data: {network_name: DataFrame avec colonnes numeric_cols + timestamp}
        """
        for network, df in initial_data.items():
            if df.empty:
                continue

            # Récupère les dernières 30 lignes
            last_rows = df.tail(self.sequence_length).copy()
            
            # Normalise
            scaler = self.scalers.get(network)
            if scaler is None:
                continue

            normalized = scaler.transform(last_rows[self.numeric_cols])
            
            # Stocke dans buffer circulaire
            buffer = deque(normalized.tolist(), maxlen=self.sequence_length)
            self._buffer_by_network[network] = buffer

            # Mémorise le timestamp
            last_ts = pd.to_datetime(last_rows.iloc[-1]["timestamp"], errors="coerce")
            self._last_timestamp_by_network[network] = last_ts

            print(f"[ForecastStream] Buffer initialized for {network}: {len(buffer)} timesteps")

    def ingest_telemetry_row(self, row: dict[str, Any]) -> None:
        """
        Alimente le buffer de prévision avec la même télémétrie que le flux principal.
        Le modèle lit ainsi la réalité courante ; on n’ajoute plus les pas prédits au buffer.
        """
        network = str(row.get("network_type", "")).strip()
        if not network or network not in self.scalers:
            return
        scaler = self.scalers[network]
        values: list[float] = []
        for col in self.numeric_cols:
            try:
                values.append(float(row.get(col, 0.0)))
            except Exception:
                values.append(0.0)
        frame = pd.DataFrame([values], columns=self.numeric_cols)
        try:
            normalized = np.asarray(scaler.transform(frame))[0].tolist()
        except Exception as e:
            print(f"[ForecastStream] ingest transform failed for {network}: {e}")
            return
        if network not in self._buffer_by_network:
            self._buffer_by_network[network] = deque(maxlen=self.sequence_length)
        self._buffer_by_network[network].append(normalized)
        ts_raw = row.get("timestamp")
        ts = pd.to_datetime(ts_raw, errors="coerce")
        if pd.notna(ts):
            t = ts.to_pydatetime()
            if t.tzinfo is not None:
                t = t.replace(tzinfo=None)
            self._last_timestamp_by_network[network] = t

    async def start(self) -> None:
        """Lance le runtime de streaming basé sur forecast."""
        if self._tasks:
            return

        self._running = True
        self._tasks = [
            asyncio.create_task(self.dso3_consumer.run(), name="stream-dso3"),
            asyncio.create_task(self.dso4_consumer.run(), name="stream-dso4"),
            asyncio.create_task(self.daily_consumer.run(), name="stream-daily"),
            asyncio.create_task(self._forecast_loop(), name="stream-forecast-loop"),
        ]

    async def stop(self) -> None:
        print("[ForecastStream] Stopping...")
        self._running = False

        # Flush les summaries en cours avant d'arrêter
        for summary in self.daily_accumulator.flush_all():
            await self.daily_queue.put(summary)

        self.dso3_consumer.stop()
        self.dso4_consumer.stop()
        self.daily_consumer.stop()

        if not self._tasks:
            return

        for task in self._tasks:
            task.cancel()

        try:
            await asyncio.wait_for(
                asyncio.gather(*self._tasks, return_exceptions=True),
                timeout=5.0
            )
        except asyncio.TimeoutError:
            print("[ForecastStream] Task shutdown timeout")
        finally:
            self._tasks = []

    async def _forecast_loop(self) -> None:
        while self._running:
            try:
                for network in self._buffer_by_network.keys():
                    
                    if not self._running:  
                        break

                    await self._forecast_and_detect(network)
                
                await asyncio.sleep(self.forecast_interval_seconds)

            except Exception as e:
                print(f"[ForecastStream] Error in forecast loop: {e}")
                await asyncio.sleep(1.0)
                
    async def _forecast_and_detect(self, network: str) -> None:
        if network not in self._buffer_by_network:
            return

        buffer = self._buffer_by_network[network]
        if len(buffer) < self.sequence_length:
            return

        X = np.array([list(buffer)])

        try:
            model = self.forecasting_agent.models[network]
            y_pred = model.predict(X, verbose=0)
        except Exception as e:
            print(f"[ForecastStream] Forecast failed for {network}: {e}")
            return

        scaler = self.scalers[network]
        pred_df = pd.DataFrame(y_pred[0], columns=self.numeric_cols)
        y_pred = np.asarray(scaler.inverse_transform(pred_df))

        last_ts = self._last_timestamp_by_network[network]

        for i, step in enumerate(y_pred):
            pred_ts = last_ts + timedelta(seconds=60 * (i + 1))

            window = np.array(list(buffer)[-(self.sequence_length - 1):] + [step])
            result = self.anomaly_agent.score_window(network, window)

            payload = {
                "network_type": network,
                "timestamp": pred_ts.strftime("%Y-%m-%d %H:%M:%S"),
                "event_timestamp": pred_ts.strftime("%Y-%m-%d %H:%M:%S"),
                "reconstruction_error": float(result["reconstruction_error"]),
                "threshold": float(result["threshold"]),
                "is_anomaly": bool(result["is_anomaly"]),
                "severity_score": float(result["severity_score"]),
                "severity_label": _severity_label(
                    bool(result["is_anomaly"]),
                    float(result["severity_score"])
                ),
            }
            # print("[STREAM] sending telemetry:", payload)

            for j, col in enumerate(self.numeric_cols):
                payload[col] = float(step[j])

            event_id = f"{network}-{pred_ts.strftime('%Y%m%d%H%M%S')}-{i}"

            anomaly_event = AnomalyEvent(
                event_id=event_id,
                network_type=network,
                timestamp=payload["timestamp"],
                payload=payload,
                reconstruction_error=float(result["reconstruction_error"]),
                threshold=float(result["threshold"]),
                severity_score=float(result["severity_score"]),
                severity_label=payload["severity_label"],
                is_anomaly=bool(result["is_anomaly"]),
            )
            last_pred_ts = last_ts + timedelta(seconds=60 * len(y_pred))
            self._last_timestamp_by_network[network] = last_pred_ts

            if anomaly_event.is_anomaly:
                await self.anomaly_queue.put(anomaly_event)
                self.counters.anomaly_events += 1

            #  FIX: récupère les summaries finalisés sur rollover de date
            ready = self.daily_accumulator.add(payload)
            for summary in ready:
                await self.daily_queue.put(summary)

        #  FIX: flush forcé si le temps simulé dépasse 24h depuis le dernier flush
        last_flush = self._last_flush_by_network.get(network)

        if last_flush is None:
            self._last_flush_by_network[network] = last_pred_ts
        elif (last_pred_ts - last_flush) >= timedelta(hours=24):
            print(f"[ForecastStream] 24h elapsed for {network}, flushing daily summary...")
            for summary in self.daily_accumulator.flush_all():
                await self.daily_queue.put(summary)
            self._last_flush_by_network[network] = last_pred_ts

    async def wait_until_idle(self) -> None:
        """Attend que toutes les queues se vident."""
        await self.anomaly_queue.join()
        await self.recommendation_queue.join()
        await self.daily_queue.join()

    async def status(self) -> dict:
        """Retourne l'état du runtime."""
        return {
            "running": self._running,
            "counters": {
                "ingested_rows": self.counters.ingested_rows,
                "anomaly_events": self.counters.anomaly_events,
                "dso3_generated": self.counters.dso3_generated,
                "dso4_generated": self.counters.dso4_generated,
                "daily_generated": self.counters.daily_generated,
            },
            "active_networks": list(self._buffer_by_network.keys()),
        }