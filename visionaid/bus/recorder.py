"""Record every message on the bus to disk, and replay it later.

Log format: a stream of pickled ``(t_delivery, topic, msg)`` tuples. The logs
are produced and consumed by this project only (do not load logs you did not
create).
"""
from __future__ import annotations

import pickle
from typing import Iterable, Iterator, Optional

from .inproc import WILDCARD, InProcBus


class Recorder:
    def __init__(self, bus: InProcBus, path: str, topics: Optional[Iterable[str]] = None):
        self.bus = bus
        self.topics = set(topics) if topics else None
        self._f = open(path, "wb")
        self.count = 0
        self._token = bus.subscribe(WILDCARD, self._on_msg)

    def _on_msg(self, topic: str, msg) -> None:
        if self.topics is not None and topic not in self.topics:
            return
        pickle.dump((self.bus.clock.now(), topic, msg), self._f, protocol=5)
        self.count += 1

    def close(self) -> None:
        self.bus.unsubscribe(self._token)
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def read_log(path: str) -> Iterator[tuple]:
    with open(path, "rb") as f:
        while True:
            try:
                yield pickle.load(f)
            except EOFError:
                return


class Replayer:
    """Schedule the recorded messages onto a bus at their recorded delivery times."""

    def __init__(self, path: str, topics: Optional[Iterable[str]] = None):
        wanted = set(topics) if topics else None
        self.records = [r for r in read_log(path) if wanted is None or r[1] in wanted]

    def schedule(self, bus: InProcBus) -> int:
        for t, topic, msg in self.records:
            bus.clock.schedule(t, lambda tp=topic, ms=msg: bus.publish(tp, ms, latency=0.0))
        return len(self.records)

    @property
    def end_time(self) -> float:
        return self.records[-1][0] if self.records else 0.0
