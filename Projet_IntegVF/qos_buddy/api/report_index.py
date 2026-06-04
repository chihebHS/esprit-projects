from __future__ import annotations

import os
from pathlib import Path


class ReportIndex:
    def __init__(self, workspace_root: str):
        self.workspace_root = Path(workspace_root)
        self.anomaly_dirs = [
            self.workspace_root / "qos_buddy" / "reports_stream",
            self.workspace_root / "qos_buddy" / "reports",
            self.workspace_root / "reports",
        ]
        self.daily_dirs = [
            self.workspace_root / "qos_buddy" / "reports_stream_daily",
            self.workspace_root / "qos_buddy" / "reports",
            self.workspace_root / "reports",
        ]

    @staticmethod
    def _safe_read(path: Path) -> str:
        with open(path, "r", encoding="utf-8") as handle:
            return handle.read()

    def read_anomaly_report(self, network_type: str, event_timestamp: str) -> str | None:
        token = str(event_timestamp).replace(":", "_").replace(" ", "_")
        filename = f"{network_type}_{token}.txt"

        for base in self.anomaly_dirs:
            candidate = base / filename
            if candidate.exists() and candidate.is_file():
                return self._safe_read(candidate)
        return None

    def list_daily_reports(self) -> list[dict]:
        seen: set[tuple[str, str]] = set()
        reports: list[dict] = []

        for base in self.daily_dirs:
            if not base.exists() or not base.is_dir():
                continue

            for name in os.listdir(base):
                if not name.endswith(".txt"):
                    continue
                stem = name[:-4]
                if "_" not in stem:
                    continue

                network, rest = stem.split("_", 1)
                date = rest.replace("_", "-")
                if len(date) != 10:
                    continue

                key = (network, date)
                if key in seen:
                    continue
                seen.add(key)

                reports.append(
                    {
                        "id": f"{network}:{date}",
                        "network_type": network,
                        "date": date,
                        "path": str((base / name).as_posix()),
                    }
                )

        reports.sort(key=lambda item: (item["date"], item["network_type"]), reverse=True)
        return reports

    def read_daily_report(self, network_type: str, date: str) -> str | None:
        filename = f"{network_type}_{date.replace('-', '_')}.txt"
        for base in self.daily_dirs:
            candidate = base / filename
            if candidate.exists() and candidate.is_file():
                return self._safe_read(candidate)
        return None
