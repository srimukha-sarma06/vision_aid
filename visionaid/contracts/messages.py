"""Typed message contracts shared by every component.

Rules:
- Every message carries ``t_capture`` (seconds, sim or hardware time of the
  measurement, not of delivery) and ``seq`` (per-topic counter).
- The bus fills ``t_capture`` (with the publish time) and ``seq`` when they are
  left unset, but sensors should always set ``t_capture`` themselves.
- Messages are plain dataclasses holding numpy arrays / builtins only, so they
  can be pickled (recorder) and mapped to ROS 2 / ZeroMQ later.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Optional

import numpy as np


@dataclass(kw_only=True)
class Msg:
    t_capture: Optional[float] = None
    seq: int = -1


# ----------------------------------------------------------------- sensors
@dataclass(kw_only=True)
class StereoFrame(Msg):
    left: np.ndarray            # (H, W) uint8
    right: np.ndarray           # (H, W) uint8


@dataclass(kw_only=True)
class RectifiedStereo(Msg):
    left: np.ndarray
    right: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float
    baseline: float             # metres


@dataclass(kw_only=True)
class TofFrame(Msg):
    ranges: np.ndarray          # (N, N) metres, NaN where invalid
    fov_deg: float = 45.0


@dataclass(kw_only=True)
class UltrasonicReading(Msg):
    range_m: float              # NaN if no echo


@dataclass(kw_only=True)
class ImuSample(Msg):
    gyro: np.ndarray            # (3,) rad/s, body frame
    accel: np.ndarray           # (3,) m/s^2 specific force, body frame


# ------------------------------------------------------------------- depth
@dataclass(kw_only=True)
class DepthImage(Msg):
    depth: np.ndarray           # (H, W) float32 metres along optical axis, NaN invalid
    fx: float
    fy: float
    cx: float
    cy: float
    source: str = "unknown"     # stereo | fused | map | gt


# ------------------------------------------------------------------- state
@dataclass(kw_only=True)
class GravityState(Msg):
    pitch: float                # rad, camera pitch (positive = looking down)
    roll: float                 # rad
    gravity_body: np.ndarray    # (3,) unit vector, direction of gravity in body frame


@dataclass(kw_only=True)
class Pose(Msg):
    position: np.ndarray        # (3,) world frame
    quat_wxyz: np.ndarray       # (4,) body -> world
    velocity: Optional[np.ndarray] = None   # (3,) world frame, if known
    valid: bool = True
    source: str = "unknown"     # gt | vio | imu_only


# ------------------------------------------------------------------- scene
@dataclass(kw_only=True)
class Obstacle(Msg):
    """A point-set summary in the heading-aligned frame (x fwd, y left, z up)."""
    distance: float
    lateral: float
    z_min: float
    z_max: float
    kind: str = "obstacle"      # obstacle | dropoff | step_up | step_down


@dataclass(kw_only=True)
class ObstacleSet(Msg):
    obstacles: list = field(default_factory=list)   # list[Obstacle]


@dataclass(kw_only=True)
class SectorState(Msg):
    # (band, lane-third) -> distance in metres, NaN if clear.
    # bands: 0 foot, 1 torso, 2 head; thirds: 0 left, 1 centre, 2 right
    distance: np.ndarray        # (3, 3)
    dropoff: np.ndarray         # (3,) bool per lane third
    degraded: bool = False


ALERT_NONE, ALERT_AWARE, ALERT_CAUTION, ALERT_DANGER = 0, 1, 2, 3


@dataclass(kw_only=True)
class AlertState(Msg):
    level: np.ndarray           # (3, 3) int, ALERT_*
    dropoff: np.ndarray         # (3,) bool
    degraded: bool = False


# ----------------------------------------------- objects (detector slot)
@dataclass(kw_only=True)
class DetectionBox(Msg):
    """Optional detector output. Nothing in the core subscribes to this."""
    class_name: str
    confidence: float
    bbox_px: tuple              # (x0, y0, x1, y1)


@dataclass(kw_only=True)
class ObjectReport(Msg):
    object_id: int
    source: str                 # geometric | detector
    geometric_kind: str         # pole_like | wall | overhead | step_down | step_up | low | moving | unknown
    class_name: Optional[str]   # None until a detector enriches the report
    bearing: float              # rad, + = left of heading
    distance: float
    closing_speed: float = 0.0  # m/s, + = approaching
    confidence: float = 1.0


@dataclass(kw_only=True)
class ObjectList(Msg):
    objects: list = field(default_factory=list)     # list[ObjectReport]


# ------------------------------------------------------------------ output
@dataclass(kw_only=True)
class MotorCommand(Msg):
    channel: str                # L | C | R | UP
    intensity: float            # 0..1
    pattern: str                # off | slow_pulse | fast_pulse | dropoff | sensor_lost


@dataclass(kw_only=True)
class AudioCommand(Msg):
    kind: str                   # earcon | speech
    text: str = ""
    pan: float = 0.0            # -1 left .. +1 right
    priority: int = 0


@dataclass(kw_only=True)
class FeltHaptic(Msg):
    channel: str
    amplitude: float            # 0..1 after the actuator model
    felt: bool


# ---------------------------------------------------------- ground truth
@dataclass(kw_only=True)
class GtPose(Msg):
    position: np.ndarray
    quat_wxyz: np.ndarray
    velocity: np.ndarray


@dataclass(kw_only=True)
class GtDepth(Msg):
    depth: np.ndarray           # (H, W) float32 metres, NaN beyond cutoff
    labels: Optional[np.ndarray] = None   # (H, W) int surface-class ids


@dataclass(kw_only=True)
class Hazard:
    name: str
    kind: str                   # obstacle | dropoff | step | overhead | moving
    distance: float             # along heading
    lateral: float
    ttc: float = float("inf")


@dataclass(kw_only=True)
class GtHazards(Msg):
    hazards: list = field(default_factory=list)     # list[Hazard]


# ----------------------------------------------------------------- helpers
def msgs_equal(a, b) -> bool:
    """Structural equality that works with numpy arrays and nested lists."""
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        return a.shape == b.shape and np.array_equal(a, b, equal_nan=True)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(msgs_equal(x, y) for x, y in zip(a, b))
    if hasattr(a, "__dataclass_fields__"):
        return all(msgs_equal(getattr(a, f.name), getattr(b, f.name)) for f in fields(a))
    if isinstance(a, float):
        return a == b or (a != a and b != b)
    return a == b
