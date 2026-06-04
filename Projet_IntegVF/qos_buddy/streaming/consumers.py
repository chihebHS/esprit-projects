from __future__ import annotations

import asyncio
import random

from .contracts import RecommendationEvent, ReportEvent
from .event_queue import BoundedEventQueue
from .observability import StreamCounters


class DSO3Consumer:
    def __init__(
        self,
        dso3_agent,
        in_queue: BoundedEventQueue,
        out_queue: BoundedEventQueue,
        counters: StreamCounters,
        limiter=None,
        max_retries: int = 2,
    ):
        self.dso3_agent = dso3_agent
        self.in_queue = in_queue
        self.out_queue = out_queue
        self.counters = counters
        self.limiter = limiter
        self.max_retries = max_retries
        self._stop = asyncio.Event()
        self._seen_event_ids: set[str] = set()

    def stop(self) -> None:
        self._stop.set()

    async def run(self) -> None:
        while not self._stop.is_set():
            try:
                event = await asyncio.wait_for(self.in_queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                continue

            try:
                if event.event_id in self._seen_event_ids:
                    continue

                recommendation = None
                for attempt in range(self.max_retries):
                    try:
                        if self.limiter is not None:
                            allowed = await self.limiter.wait_for_slot()
                            if not allowed:
                                break

                        recommendation = await asyncio.to_thread(
                            self.dso3_agent.generate_event_recommendation,
                            event.payload,
                        )
                        break
                    except Exception:
                        if attempt == self.max_retries - 1:
                            raise
                        await asyncio.sleep((0.4 * (attempt + 1)) + random.uniform(0.0, 0.2))

                if recommendation is None:
                    self.counters.dso3_errors += 1
                    continue

                await self.out_queue.put(
                    RecommendationEvent(
                        anomaly_event=event,
                        recommendation=recommendation,
                    )
                )
                self._seen_event_ids.add(event.event_id)
                self.counters.dso3_generated += 1

            except Exception:
                self.counters.dso3_errors += 1
            finally:
                self.in_queue.task_done()


class DSO4Consumer:
    def __init__(
        self,
        report_agent,
        in_queue: BoundedEventQueue,
        counters: StreamCounters,
        output_dir: str,
        limiter=None,
        max_retries: int = 2,
    ):
        self.report_agent = report_agent
        self.in_queue = in_queue
        self.counters = counters
        self.output_dir = output_dir
        self.limiter = limiter
        self.max_retries = max_retries
        self._stop = asyncio.Event()
        self.generated_reports: list[ReportEvent] = []
        self._seen_event_ids: set[str] = set()

    def stop(self) -> None:
        self._stop.set()

    async def run(self) -> None:
        while not self._stop.is_set():
            try:
                rec_event = await asyncio.wait_for(self.in_queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                continue

            try:
                event_id = rec_event.anomaly_event.event_id
                if event_id in self._seen_event_ids:
                    continue

                report_payload = None
                for attempt in range(self.max_retries):
                    try:
                        if self.limiter is not None:
                            allowed = await self.limiter.wait_for_slot()
                            if not allowed:
                                break

                        merged = dict(rec_event.anomaly_event.payload)
                        merged.update(rec_event.recommendation)

                        report_payload = await asyncio.to_thread(
                            self.report_agent.generate_event_report,
                            merged,
                            self.output_dir,
                        )
                        break
                    except Exception:
                        if attempt == self.max_retries - 1:
                            raise
                        await asyncio.sleep((0.4 * (attempt + 1)) + random.uniform(0.0, 0.2))

                if report_payload is None:
                    self.counters.dso4_errors += 1
                    continue

                self.generated_reports.append(
                    ReportEvent(
                        recommendation_event=rec_event,
                        report=report_payload,
                    )
                )
                self._seen_event_ids.add(event_id)
                self.counters.dso4_generated += 1

            except Exception:
                self.counters.dso4_errors += 1
            finally:
                self.in_queue.task_done()


class DailyReportConsumer:
    def __init__(
        self,
        report_agent,
        in_queue: BoundedEventQueue,
        counters: StreamCounters,
        output_dir: str,
        forecast_service=None,  # ADD THIS
        limiter=None,
        max_retries: int = 2,
    ):
        self.report_agent = report_agent
        self.in_queue = in_queue
        self.counters = counters
        self.output_dir = output_dir
        self.forecast_service = forecast_service  # ADD THIS
        self.limiter = limiter
        self.max_retries = max_retries
        self._stop = asyncio.Event()
        self.generated_daily: list[dict] = []

    def stop(self) -> None:
        self._stop.set()

    @staticmethod
    def _severity_label(anomaly_rate: float) -> str:
        if anomaly_rate == 0:
            return "normal"
        if anomaly_rate < 5:
            return "low"
        if anomaly_rate < 12:
            return "moderate"
        if anomaly_rate < 20:
            return "high"
        return "critical"

    def _count_forecast_anomalies(self, network: str) -> int:
        """Count predicted anomalies for a specific network."""
        if self.forecast_service is None or self.forecast_service._runtime is None:
            return 0
        
        try:
            runtime = self.forecast_service._runtime
            generated_reports = runtime.dso4_consumer.generated_reports
            count = len([
                r for r in generated_reports
                if r.recommendation_event.anomaly_event.network_type == network
            ])
            return count
        except Exception as e:
            print(f"[DailyReportConsumer] Error counting forecast anomalies: {e}")
            return 0

    async def run(self) -> None:
        while not self._stop.is_set():
            try:
                summary = await asyncio.wait_for(self.in_queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                continue

            try:
                # ✅ FIX 2 — filtre anomaly_rate < 1%
                anomaly_rate = float(summary.get("anomaly_rate", 0.0))
                if anomaly_rate < 1.0:
                    print(f"[DailyReportConsumer] Skipping {summary.get('network')} — rate={anomaly_rate}%")
                    continue

                report_data = None
                for attempt in range(self.max_retries):
                    try:
                        if self.limiter is not None:
                            allowed = await self.limiter.wait_for_slot()
                            if not allowed:
                                break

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

                        network = summary["network"]
                        forecast_count = self._count_forecast_anomalies(network)

                        context = {
                            "date": summary["date"],
                            "network_type": network,
                            "severity_label": self._severity_label(anomaly_rate),
                            "total_sequences": summary["total_sequences"],
                            "anomaly_count": summary["anomaly_count"],
                            "predicted_anomaly_count": forecast_count,
                            "anomaly_rate": anomaly_rate,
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
                        }

                        generated = await asyncio.to_thread(
                            self.report_agent.generate,
                            "daily_summary",
                            context
                        )
                        report_text = generated["content"]

                        payload = {
                            network: {
                                "summary": summary,
                                "report": report_text,
                            }
                        }
                        await asyncio.to_thread(
                            self.report_agent.save_reports,
                            payload,
                            self.output_dir
                        )

                        # ✅ FIX 1 — tous les champs du summary inclus
                        report_data = {
                            "network": network,
                            "date": summary["date"],
                            "content": report_text,
                            "forecast_anomaly_count": forecast_count,
                            "anomaly_rate": anomaly_rate,
                            "anomaly_count": int(summary.get("anomaly_count", 0)),
                            "total_sequences": int(summary.get("total_sequences", 0)),
                            "mean_error": float(summary.get("mean_error", 0.0)),
                            "max_error": float(summary.get("max_error", 0.0)),
                            "threshold": float(summary.get("threshold", 0.0)),
                        }
                        break

                    except Exception:
                        if attempt == self.max_retries - 1:
                            raise
                        await asyncio.sleep((0.5 * (attempt + 1)) + random.uniform(0.0, 0.2))

                if report_data is None:
                    self.counters.daily_errors += 1
                    continue

                self.generated_daily.append(report_data)
                self.counters.daily_generated += 1

            except Exception:
                self.counters.daily_errors += 1
            finally:
                self.in_queue.task_done()