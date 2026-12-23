"""Topic names and the message type each topic carries."""
from __future__ import annotations

from . import messages as m

# ground truth (simulation only)
GT_POSE = "gt/pose"
GT_DEPTH = "gt/depth"
GT_HAZARDS = "gt/hazards"

# sensors
SENSOR_STEREO = "sensor/stereo"
SENSOR_TOF = "sensor/tof"
SENSOR_IMU = "sensor/imu"
SENSOR_US = "sensor/us"

# perception
STEREO_RECTIFIED = "stereo/rectified"
DEPTH_STEREO = "depth/stereo"
DEPTH_MAP = "depth/map"
DEPTH_FUSED = "depth/fused"
STATE_GRAVITY = "state/gravity"
STATE_POSE = "state/pose"

# scene / reflex
SCENE_OBSTACLES = "scene/obstacles"
REFLEX_SECTORS = "reflex/sectors"
ALERT_LEVEL = "alert/level"

# objects (geometric describer now; detector plug-in later)
SCENE_OBJECTS = "scene/objects"
DET_BOXES = "det/boxes"

# outputs
OUT_HAPTIC = "out/haptic"
OUT_AUDIO = "out/audio"
FELT_HAPTIC = "felt/haptic"

TOPIC_TYPES = {
    GT_POSE: m.GtPose,
    GT_DEPTH: m.GtDepth,
    GT_HAZARDS: m.GtHazards,
    SENSOR_STEREO: m.StereoFrame,
    SENSOR_TOF: m.TofFrame,
    SENSOR_IMU: m.ImuSample,
    SENSOR_US: m.UltrasonicReading,
    STEREO_RECTIFIED: m.RectifiedStereo,
    DEPTH_STEREO: m.DepthImage,
    DEPTH_MAP: m.DepthImage,
    DEPTH_FUSED: m.DepthImage,
    STATE_GRAVITY: m.GravityState,
    STATE_POSE: m.Pose,
    SCENE_OBSTACLES: m.ObstacleSet,
    REFLEX_SECTORS: m.SectorState,
    ALERT_LEVEL: m.AlertState,
    SCENE_OBJECTS: m.ObjectList,
    DET_BOXES: m.DetectionBox,
    OUT_HAPTIC: m.MotorCommand,
    OUT_AUDIO: m.AudioCommand,
    FELT_HAPTIC: m.FeltHaptic,
}
