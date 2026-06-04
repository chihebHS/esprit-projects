from __future__ import annotations

import asyncio
from typing import Any


class BoundedEventQueue:
    def __init__(self, maxsize: int = 2000, name: str = "queue"):
        self.name = name
        self._queue = asyncio.Queue(maxsize=maxsize)

    async def put(self, item: Any) -> None:
        await self._queue.put(item)

    async def get(self) -> Any:
        return await self._queue.get()

    def task_done(self) -> None:
        self._queue.task_done()

    async def join(self) -> None:
        await self._queue.join()

    def qsize(self) -> int:
        return self._queue.qsize()

    @property
    
    def maxsize(self) -> int:
        return self._queue.maxsize
