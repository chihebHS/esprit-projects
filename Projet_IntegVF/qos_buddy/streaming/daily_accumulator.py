from __future__ import annotations

from collections import defaultdict

import pandas as pd


class DailyAccumulator:
    def __init__(self, numeric_cols: list[str]):
        self.numeric_cols = numeric_cols
        self._state: dict[tuple[str, str], dict] = {}
        self._last_date_by_network: dict[str, str] = {}

    @staticmethod
    def _to_float(value, default: float = 0.0) -> float:
        try:
            if value is None:
                return float(default)
            return float(value)
        except Exception:
            return float(default)

    def _new_state(self, network: str, date: str, threshold: float) -> dict:
        return {
            "date": date,
            "network": network,
            "total_sequences": 0,
            "anomaly_count": 0,
            "sum_error": 0.0,
            "max_error": 0.0,
            "threshold": float(threshold),
            "anomaly_metric_sums": defaultdict(float),
            "anomaly_metric_count": 0,
        }

    def _finalize(self, key: tuple[str, str]) -> dict | None:
        state = self._state.pop(key, None)
        if state is None:
            return None

        total_sequences = int(state["total_sequences"])
        anomaly_count = int(state["anomaly_count"])
        anomaly_rate = round((anomaly_count / total_sequences) * 100, 2) if total_sequences else 0.0
        mean_error = round((state["sum_error"] / total_sequences), 4) if total_sequences else 0.0
        max_error = round(float(state["max_error"]), 4)

        anomaly_stats = {}
        if state["anomaly_metric_count"] > 0:
            for col in self.numeric_cols:
                anomaly_stats[col] = round(
                    state["anomaly_metric_sums"].get(col, 0.0) / state["anomaly_metric_count"],
                    3,
                )

        return {
            "date": state["date"],
            "network": state["network"],
            "total_sequences": total_sequences,
            "anomaly_count": anomaly_count,
            "anomaly_rate": anomaly_rate,
            "mean_error": mean_error,
            "max_error": max_error,
            "threshold": round(float(state["threshold"]), 4),
            "anomaly_stats": anomaly_stats,
        }

    def add(self, payload: dict) -> list[dict]:
        """Add one scored sequence payload and return any finalized daily summaries on rollover."""
        ready: list[dict] = []

        network = str(payload.get("network_type", "")).strip()
        if not network:
            return ready

        event_ts = pd.to_datetime(payload.get("event_timestamp", payload.get("timestamp")), errors="coerce")
        if pd.isna(event_ts):
            return ready
        # date = event_ts.date().isoformat()
        hour = event_ts.hour
        slot = "00-12" if hour < 12 else "12-24"
        date = f"{event_ts.date().isoformat()}_{slot}"
        
        prev_date = self._last_date_by_network.get(network)
        if prev_date is not None and prev_date != date:
            finalized = self._finalize((network, prev_date))
            if finalized is not None:
                ready.append(finalized)

        self._last_date_by_network[network] = date

        key = (network, date)
        if key not in self._state:
            self._state[key] = self._new_state(network, date, self._to_float(payload.get("threshold"), 0.0))

        state = self._state[key]
        state["total_sequences"] += 1

        reconstruction_error = self._to_float(payload.get("reconstruction_error"), 0.0)
        state["sum_error"] += reconstruction_error
        if reconstruction_error > state["max_error"]:
            state["max_error"] = reconstruction_error

        threshold = self._to_float(payload.get("threshold"), state["threshold"])
        state["threshold"] = threshold

        is_anomaly = bool(payload.get("is_anomaly", False))
        if is_anomaly:
            state["anomaly_count"] += 1
            state["anomaly_metric_count"] += 1
            for col in self.numeric_cols:
                state["anomaly_metric_sums"][col] += self._to_float(payload.get(col), 0.0)

        return ready

    def flush_all(self) -> list[dict]:
        ready: list[dict] = []
        keys = list(self._state.keys())
        for key in keys:
            finalized = self._finalize(key)
            if finalized is not None:
                ready.append(finalized)
        self._last_date_by_network.clear()
        return ready
