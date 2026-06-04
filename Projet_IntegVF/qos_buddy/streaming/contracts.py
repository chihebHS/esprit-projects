from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class AnomalyEvent:
    event_id: str
    network_type: str
    timestamp: str
    payload: dict[str, Any]
    reconstruction_error: float
    threshold: float
    severity_score: float
    severity_label: str
    is_anomaly: bool
    created_at: str = field(default_factory=utc_now_iso)


@dataclass
class RecommendationEvent:
    anomaly_event: AnomalyEvent
    recommendation: dict[str, Any]
    created_at: str = field(default_factory=utc_now_iso)


@dataclass
class ReportEvent:
    recommendation_event: RecommendationEvent
    report: dict[str, Any]
    created_at: str = field(default_factory=utc_now_iso)
