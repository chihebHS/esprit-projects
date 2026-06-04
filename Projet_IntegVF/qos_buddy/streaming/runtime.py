from __future__ import annotations

import asyncio
import os

from .consumers import DSO3Consumer, DSO4Consumer, DailyReportConsumer
from .daily_accumulator import DailyAccumulator
from .detector_worker import StreamDetectorWorker
from .event_queue import BoundedEventQueue
from .observability import StreamCounters


class StreamingRuntime:
    def __init__(
        self,
        anomaly_agent,
        dso3_agent,
        report_agent,
        scalers: dict,
        numeric_cols: list[str],
        output_dir: str,
        limiter=None,
        queue_size: int = 2000,
    ):
        self.counters = StreamCounters()

        self.ingest_queue = BoundedEventQueue(maxsize=queue_size, name="ingest")
        self.anomaly_queue = BoundedEventQueue(maxsize=queue_size, name="anomalies")
        self.recommendation_queue = BoundedEventQueue(maxsize=queue_size, name="recommendations")
        self.daily_queue = BoundedEventQueue(maxsize=queue_size, name="daily")
        self.daily_accumulator = DailyAccumulator(numeric_cols=numeric_cols)

        daily_output_dir = os.path.abspath(
            os.path.join(output_dir, "..", "reports_stream_daily")
        )

        self.detector = StreamDetectorWorker(
            anomaly_agent=anomaly_agent,
            scalers=scalers,
            numeric_cols=numeric_cols,
            ingest_queue=self.ingest_queue,
            anomaly_queue=self.anomaly_queue,
            counters=self.counters,
            daily_queue=self.daily_queue,
            daily_accumulator=self.daily_accumulator,
        )

        self.dso3_consumer = DSO3Consumer(
            dso3_agent=dso3_agent,
            in_queue=self.anomaly_queue,
            out_queue=self.recommendation_queue,
            counters=self.counters,
            limiter=limiter,
        )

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
            output_dir=daily_output_dir,
        )

        self._tasks: list[asyncio.Task] = []

    async def start(self) -> None:
        if self._tasks:
            return

        self._tasks = [
            asyncio.create_task(self.detector.run(), name="stream-detector"),
            asyncio.create_task(self.dso3_consumer.run(), name="stream-dso3"),
            asyncio.create_task(self.dso4_consumer.run(), name="stream-dso4"),
            asyncio.create_task(self.daily_consumer.run(), name="stream-daily"),
        ]

    async def submit_row(self, row: dict) -> None:
        await self.ingest_queue.put(row)

    async def wait_until_idle(self) -> None:
        await self.ingest_queue.join()
        await self.detector.flush_daily_summaries()
        await self.anomaly_queue.join()
        await self.recommendation_queue.join()
        await self.daily_queue.join()

    async def stop(self) -> None:
        print("[Runtime] Setting stop signals on all consumers...")
        self.detector.stop()
        self.dso3_consumer.stop()
        self.dso4_consumer.stop()
        self.daily_consumer.stop()

        if not self._tasks:
            return

        print(f"[Runtime] Canceling {len(self._tasks)} tasks...")
        for task in self._tasks:
            task.cancel()

        try:
            print("[Runtime] Waiting for tasks to finish (max 5 seconds)...")
            await asyncio.wait_for(
                asyncio.gather(*self._tasks, return_exceptions=True),
                timeout=5.0
            )
            print("[Runtime] All tasks finished")
        except asyncio.TimeoutError:
            print("[Runtime] Task shutdown timeout - forcing termination")
        finally:
            self._tasks = []
