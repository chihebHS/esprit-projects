from __future__ import annotations

from dataclasses import dataclass


@dataclass
class StreamCounters:
    ingested_rows: int = 0
    anomaly_events: int = 0
    dso3_generated: int = 0
    dso4_generated: int = 0
    daily_generated: int = 0
    dso3_errors: int = 0
    dso4_errors: int = 0
    daily_errors: int = 0
    dropped_events: int = 0
