"""Deterministic simulated clock with an event queue.

Everything that happens "later" (message delivery with latency, sensor
sampling, scheduled callbacks) is an event. ``run_until`` executes events in
(time, insertion-order) order, so runs are fully reproducible.
"""
from __future__ import annotations

import heapq
import itertools
from typing import Callable


class SimClock:
    def __init__(self, t0: float = 0.0):
        self._now = float(t0)
        self._heap: list = []
        self._counter = itertools.count()

    def now(self) -> float:
        return self._now

    def schedule(self, t: float, fn: Callable[[], None]) -> None:
        if t < self._now - 1e-12:
            raise ValueError(f"cannot schedule in the past: t={t} < now={self._now}")
        heapq.heappush(self._heap, (max(t, self._now), next(self._counter), fn))

    def schedule_in(self, dt: float, fn: Callable[[], None]) -> None:
        self.schedule(self._now + dt, fn)

    def next_event_time(self):
        return self._heap[0][0] if self._heap else None

    def pending(self) -> int:
        return len(self._heap)

    def run_until(self, t: float) -> None:
        """Run every event with time <= t, then set now = t."""
        while self._heap and self._heap[0][0] <= t:
            et, _, fn = heapq.heappop(self._heap)
            self._now = max(self._now, et)
            fn()
        self._now = max(self._now, t)

    def drain(self) -> None:
        """Run events due at the current time (e.g. zero-latency deliveries)."""
        self.run_until(self._now)
