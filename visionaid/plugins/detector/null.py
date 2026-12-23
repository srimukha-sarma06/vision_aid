"""Default detector: finds nothing, so ``det/boxes`` stays silent."""
from __future__ import annotations

from .base import Detector


class NullDetector(Detector):
    def detect(self, frame):
        return []
