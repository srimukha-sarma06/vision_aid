"""Thin wrapper base class: a node subscribes to topics and publishes results.

The algorithm itself stays in a plain class; the node only does bus plumbing.
Nodes never import other nodes.
"""
from __future__ import annotations

from typing import Callable

from ..bus.inproc import InProcBus


class Node:
    name = "node"

    def __init__(self, bus: InProcBus):
        self.bus = bus
        self._tokens: list[int] = []

    def subscribe(self, topic: str, callback: Callable) -> None:
        self._tokens.append(self.bus.subscribe(topic, callback))

    def publish(self, topic: str, msg, latency=None) -> None:
        self.bus.publish(topic, msg, latency=latency)

    def stop(self) -> None:
        """Detach from the bus (used to remove optional plug-ins at runtime)."""
        for t in self._tokens:
            self.bus.unsubscribe(t)
        self._tokens.clear()
