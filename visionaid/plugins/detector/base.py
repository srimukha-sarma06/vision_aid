"""Detector plug-in slot.

A detector is any object with ``detect(frame) -> list[DetectionBox]``. The
core pipeline never depends on it: ``det/boxes`` has no subscribers in the
core. Backends (null now, oracle and YOLO later) plug in here.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from ...contracts import topics
from ...contracts.messages import DetectionBox, StereoFrame
from ...pipeline.node import Node


class Detector(ABC):
    @abstractmethod
    def detect(self, frame: StereoFrame) -> list[DetectionBox]:
        """Return boxes for the left image of ``frame``."""


class DetectorNode(Node):
    """Runs a Detector on every stereo frame and publishes ``det/boxes``."""

    name = "detector"

    def __init__(self, bus, detector: Detector):
        super().__init__(bus)
        self.detector = detector
        self.subscribe(topics.SENSOR_STEREO, self._on_frame)

    def _on_frame(self, frame: StereoFrame) -> None:
        for box in self.detector.detect(frame):
            if box.t_capture is None:
                box.t_capture = frame.t_capture
            self.publish(topics.DET_BOXES, box)
