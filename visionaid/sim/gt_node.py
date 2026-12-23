"""Publishes ground truth on the bus at configured rates, driven by the sim clock."""
from __future__ import annotations

from ..contracts import topics
from ..pipeline.node import Node
from .ground_truth import GroundTruth
from .world import SimWorld


class GroundTruthNode(Node):
    name = "ground_truth"

    def __init__(self, bus, world: SimWorld, gt: GroundTruth):
        super().__init__(bus)
        self.world, self.gt = world, gt
        r = world.cfg.section("ground_truth")
        self.streams = {
            "pose": (r["pose_hz"], lambda: (topics.GT_POSE, self.gt.pose_msg())),
            "hazards": (r["hazards_hz"], lambda: (topics.GT_HAZARDS, self.gt.hazards_msg())),
            "depth": (r["depth_hz"], lambda: (topics.GT_DEPTH, self.gt.depth_msg())),
        }

    def start(self, t_end: float, only=None) -> None:
        for name, (hz, make) in self.streams.items():
            if only is None or name in only:
                self._schedule(0.0, 1.0 / hz, t_end, make)

    def _schedule(self, t, period, t_end, make):
        if t > t_end + 1e-9:
            return

        def fire():
            self.world.advance_to(t)
            topic, msg = make()
            self.publish(topic, msg)
            self._schedule(t + period, period, t_end, make)

        self.bus.clock.schedule(t, fire)
