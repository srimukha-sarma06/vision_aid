"""In-process publish/subscribe bus driven by a SimClock.

Delivery is an event on the clock, so a configured latency (per topic or per
publish) delays delivery in simulated time. Subscribers receive the same
message object; treat messages as immutable.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Callable, Optional

from ..contracts.topics import TOPIC_TYPES
from .clock import SimClock

WILDCARD = "*"


class InProcBus:
    def __init__(self, clock: SimClock, latency: Optional[dict] = None, strict: bool = True):
        self.clock = clock
        self.latency = dict(latency or {})
        self.strict = strict
        self._subs: dict[str, list] = defaultdict(list)
        self._seq: dict[str, int] = defaultdict(int)
        self._next_token = 0

    # ------------------------------------------------------------ subscribe
    def subscribe(self, topic: str, callback: Callable) -> int:
        """Subscribe to a topic; callback(msg). For "*", callback(topic, msg).

        Returns a token for ``unsubscribe``.
        """
        if self.strict and topic != WILDCARD and topic not in TOPIC_TYPES:
            raise KeyError(f"unknown topic: {topic}")
        self._next_token += 1
        self._subs[topic].append((self._next_token, callback))
        return self._next_token

    def unsubscribe(self, token: int) -> None:
        for topic, lst in self._subs.items():
            self._subs[topic] = [(t, cb) for t, cb in lst if t != token]

    # -------------------------------------------------------------- publish
    def publish(self, topic: str, msg, latency: Optional[float] = None) -> None:
        expected = TOPIC_TYPES.get(topic)
        if expected is None:
            if self.strict:
                raise KeyError(f"unknown topic: {topic}")
        elif not isinstance(msg, expected):
            raise TypeError(f"topic {topic} expects {expected.__name__}, got {type(msg).__name__}")
        if msg.t_capture is None:
            msg.t_capture = self.clock.now()
        if msg.seq < 0:
            msg.seq = self._seq[topic]
        self._seq[topic] = max(self._seq[topic], msg.seq) + 1
        delay = self.latency.get(topic, 0.0) if latency is None else latency
        if delay < 0:
            raise ValueError("latency must be >= 0")
        self.clock.schedule(self.clock.now() + delay, lambda: self._deliver(topic, msg))

    def _deliver(self, topic: str, msg) -> None:
        for _, cb in list(self._subs.get(topic, ())):
            cb(msg)
        for _, cb in list(self._subs.get(WILDCARD, ())):
            cb(topic, msg)

    def drain(self) -> None:
        self.clock.drain()
