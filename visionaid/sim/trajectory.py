"""Chest-mounted walker: a straight path plus analytic gait oscillations.

All quantities are closed-form functions of time, so the pose (and its exact
velocity) can be evaluated at any sensor timestamp without stepping physics.
Body frame: x forward, y left, z up. Pitch is positive nose-down.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation as R


class WalkTrajectory:
    def __init__(self, cfg, start_xy=(0.0, 0.0), heading: float = 0.0, speed: float = 1.2, seed: int = 0):
        g = cfg.section("gait")
        rng = np.random.default_rng(seed)
        self.start = np.array(start_xy, float)
        self.heading = float(heading)
        self.speed = float(speed)
        self.cam_h = float(cfg.get("body.camera_height"))
        self.w = 2 * math.pi * g["step_hz"]              # step frequency (rad/s)
        self.bounce = g["bounce_amp"]
        self.sway = g["sway_amp"]
        self.pitch_amp = math.radians(g["pitch_amp_deg"])
        self.roll_amp = math.radians(g["roll_amp_deg"])
        self.yaw_amp = math.radians(g["yaw_amp_deg"])
        self.ph = rng.uniform(0, 2 * math.pi, 5)
        self.fwd = np.array([math.cos(heading), math.sin(heading)])
        self.left = np.array([-math.sin(heading), math.cos(heading)])

    # ---------------------------------------------------------------- path
    def path_heading(self, t: float = 0.0) -> float:
        """Smooth direction of travel (no gait), used for lane mapping in simulation."""
        return self.heading

    def smooth_xy(self, t: float) -> np.ndarray:
        return self.start + self.speed * t * self.fwd

    # ---------------------------------------------------------------- pose
    def position(self, t: float) -> np.ndarray:
        sway = self.sway * math.sin(0.5 * self.w * t + self.ph[0])
        xy = self.smooth_xy(t) + sway * self.left
        z = self.cam_h + self.bounce * math.sin(self.w * t + self.ph[1])
        return np.array([xy[0], xy[1], z])

    def velocity(self, t: float) -> np.ndarray:
        dsway = self.sway * 0.5 * self.w * math.cos(0.5 * self.w * t + self.ph[0])
        vxy = self.speed * self.fwd + dsway * self.left
        vz = self.bounce * self.w * math.cos(self.w * t + self.ph[1])
        return np.array([vxy[0], vxy[1], vz])

    def euler(self, t: float):
        """(yaw, pitch, roll) in radians."""
        yaw = self.heading + self.yaw_amp * math.sin(0.5 * self.w * t + self.ph[2])
        pitch = self.pitch_amp * math.sin(self.w * t + self.ph[3])
        roll = self.roll_amp * math.sin(0.5 * self.w * t + self.ph[4])
        return yaw, pitch, roll

    def rotation(self, t: float) -> R:
        yaw, pitch, roll = self.euler(t)
        return R.from_euler("ZYX", [yaw, pitch, roll])

    def quat_wxyz(self, t: float) -> np.ndarray:
        x, y, z, w = self.rotation(t).as_quat()
        return np.array([w, x, y, z])

    def pose(self, t: float):
        return self.position(t), self.quat_wxyz(t), self.velocity(t)

    def angular_velocity_body(self, t: float, dt: float = 1e-4) -> np.ndarray:
        """Body-frame angular velocity from the rotation change over a small step."""
        r0, r1 = self.rotation(t - dt), self.rotation(t + dt)
        return (r0.inv() * r1).as_rotvec() / (2 * dt)
