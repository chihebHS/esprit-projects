from __future__ import annotations

import asyncio
import os

from ..agents.anomaly_agent import AnomalyDetectionAgent
from ..agents.dso3_agent import DSO3Agent
from ..agents.report_agent import ReportAgent
from ..preprocessing.preprocessor import QoSPreprocessor
from ..streaming.rate_limit import ApiRateBudgetGuard
from ..streaming.runtime import StreamingRuntime
from ..utils.model_registry import ModelRegistry


async def run_stream(rows_per_second: float = 10.0, max_rows: int | None = 800):
    preprocessor = QoSPreprocessor()
    anomaly_agent = AnomalyDetectionAgent(preprocessor.numeric_cols)
    dso3_agent = DSO3Agent()
    report_agent = ReportAgent()
    registry = ModelRegistry()

    scalers = {}
    for file in os.listdir(registry.base_path):
        if file.endswith("_scaler.pkl"):
            network = file.replace("_scaler.pkl", "")
            scalers[network] = registry.load_scaler(network)

    anomaly_agent.load(scalers.keys())

    limiter = ApiRateBudgetGuard(requests_per_minute=5, requests_per_day=1000)
    runtime = StreamingRuntime(
        anomaly_agent=anomaly_agent,
        dso3_agent=dso3_agent,
        report_agent=report_agent,
        scalers=scalers,
        numeric_cols=preprocessor.numeric_cols,
        output_dir=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "reports_stream")),
        limiter=limiter,
        queue_size=2000,
    )

    source_df = preprocessor.clean(preprocessor.load_data())
    if max_rows is not None:
        source_df = source_df.head(max_rows)

    await runtime.start()
    try:
        interval = 1.0 / rows_per_second if rows_per_second > 0 else 0.0
        for _, row in source_df.iterrows():
            await runtime.submit_row(row.to_dict())
            if interval > 0:
                await asyncio.sleep(interval)

        await runtime.wait_until_idle()
    finally:
        await runtime.stop()

    limiter_state = await limiter.snapshot()
    print("[STREAM] Completed")
    print("[STREAM] Counters:", runtime.counters)
    print("[STREAM] Rate/Budget:", limiter_state)
    print("[STREAM] Reports generated:", len(runtime.dso4_consumer.generated_reports))
    print("[STREAM] Daily reports generated:", len(runtime.daily_consumer.generated_daily))


if __name__ == "__main__":
    asyncio.run(run_stream())