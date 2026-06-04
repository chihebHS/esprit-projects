from __future__ import annotations

import asyncio
import time
from collections import deque
from datetime import datetime, timezone


class ApiRateBudgetGuard:
    def __init__(self, requests_per_minute: int = 5, requests_per_day: int = 1000):
        self.requests_per_minute = requests_per_minute
        self.requests_per_day = requests_per_day

        self._minute_window = deque()
        self._day_key = datetime.now(timezone.utc).date().isoformat()
        self._day_count = 0
        self._lock = asyncio.Lock()

    def _roll_day_if_needed(self) -> None:
        now_key = datetime.now(timezone.utc).date().isoformat()
        if now_key != self._day_key:
            self._day_key = now_key
            self._day_count = 0
            self._minute_window.clear()

    async def wait_for_slot(self) -> bool:
        """
        Soft-limit behavior:
        - minute cap: waits until the next slot is available.
        - daily cap: returns False when day budget is exhausted.
        """

        while True:
            async with self._lock:
                self._roll_day_if_needed()

                if self._day_count >= self.requests_per_day:
                    return False

                now_ts = time.time()
                while self._minute_window and now_ts - self._minute_window[0] >= 60.0:
                    self._minute_window.popleft()

                if len(self._minute_window) < self.requests_per_minute:
                    self._minute_window.append(now_ts)
                    self._day_count += 1
                    return True

                wait_seconds = max(0.1, 60.0 - (now_ts - self._minute_window[0]) + 0.01)

            await asyncio.sleep(wait_seconds)

    async def snapshot(self) -> dict:
        async with self._lock:
            self._roll_day_if_needed()
            return {
                "requests_per_minute": self.requests_per_minute,
                "requests_per_day": self.requests_per_day,
                "minute_used": len(self._minute_window),
                "day_used": self._day_count,
                "day_remaining": max(0, self.requests_per_day - self._day_count),
            }
