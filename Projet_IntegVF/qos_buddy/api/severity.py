from __future__ import annotations


def ui_severity_from_label(label: str, is_anomaly: bool = True) -> str:
    normalized = (label or "").strip().lower()
    if not is_anomaly:
        return "yellow"

    if normalized in {"critical", "high"}:
        return "red"
    if normalized in {"moderate", "medium"}:
        return "orange"
    return "yellow"


def ui_severity_from_score(severity_score: float | int | None, threshold: float | int | None) -> str:
    try:
        score = float(severity_score)
    except Exception:
        score = 0.0
    try:
        th = float(threshold)
    except Exception:
        th = 1.0

    if th <= 0:
        th = 1.0

    ratio = score / th

    if ratio >= 1.2:
        return "red"
    if ratio >= 1.0:
        return "orange"
    return "yellow"

import numpy as np

def compute_severity_score(reconstruction_error: float, threshold: float) -> float:
    if threshold <= 0:
        return 0.0

    ratio = reconstruction_error / threshold

    # scoring smooth (évite saturation)
    score = np.log1p(ratio) / 10

    return float(min(1.0, score))