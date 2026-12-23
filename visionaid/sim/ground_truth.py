"""Ground truth derived from the simulator: pose, depth, labels, hazards, distances."""
from __future__ import annotations

import math

import numpy as np

import visionaid  # noqa: F401
import mujoco

from ..contracts.messages import GtDepth, GtHazards, GtPose, Hazard
from .world import SimWorld


class GroundTruth:
    def __init__(self, world: SimWorld):
        self.w = world
        cfg = world.cfg
        gt = cfg.section("ground_truth")
        self.cutoff = gt["hazard_cutoff"]
        lane_hw = cfg.get("lane.half_width")
        self.lateral = np.arange(-lane_hw, lane_hw + 1e-9, gt["ray_lateral_step"])
        self.heights = np.arange(gt["ray_height_step"], gt["ray_height_max"] + 1e-9, gt["ray_height_step"])
        self.dropoff_step = gt["dropoff_step"]
        self.dropoff_lookahead = cfg.get("view.dropoff_lookahead")
        self.depth_cutoff = cfg.get("view.depth_eval_cutoff")

    # ---------------------------------------------------------------- pose
    def pose_msg(self) -> GtPose:
        pos, quat, vel = self.w.traj.pose(self.w.t)
        return GtPose(t_capture=self.w.t, position=pos, quat_wxyz=quat, velocity=vel)

    # --------------------------------------------------------------- depth
    def depth_msg(self, camera: str = "cam_left") -> GtDepth:
        depth = self.w.render_depth(camera).astype(np.float32)
        depth[~(depth < self.depth_cutoff)] = np.nan          # nothing hit, or beyond the cutoff
        labels = self.w.render_labels(camera)
        return GtDepth(t_capture=self.w.t, depth=depth, labels=labels)

    # ------------------------------------------------------------- hazards
    def _heading_vectors(self):
        h = self.w.traj.path_heading(self.w.t)
        fwd = np.array([math.cos(h), math.sin(h), 0.0])
        left = np.array([-math.sin(h), math.cos(h), 0.0])
        return fwd, left

    def _ray(self, origin, direction, cutoff):
        gid = np.zeros(1, np.int32)
        d = mujoco.mj_ray(self.w.model, self.w.data, origin, direction, None, 1, self.w.rig_body, gid)
        return (d, int(gid[0])) if 0 <= d <= cutoff else (math.inf, -1)

    def hazards(self) -> list:
        w = self.w
        pos = w.data.mocap_pos[w.rig_mocap].copy()
        fwd, left = self._heading_vectors()
        meta = w.meta["hazards"]

        # 1) horizontal rays across the lane at many heights
        n = len(self.lateral) * len(self.heights)
        origins_lat = np.repeat(self.lateral, len(self.heights))
        origins_z = np.tile(self.heights, len(self.lateral))
        best: dict[str, tuple] = {}
        for lat, z in zip(origins_lat, origins_z):
            o = np.array([pos[0], pos[1], z]) + lat * left
            d, gid = self._ray(o, fwd, self.cutoff)
            hz = w.geom_hazard.get(gid)
            if hz is not None and (hz not in best or d < best[hz][0]):
                best[hz] = (d, float(lat))

        out = []
        v_walk = float(np.dot(w.traj.velocity(w.t), fwd))
        for hz, (d, lat) in best.items():
            info = meta[hz]
            v_obj = float(np.dot(np.array(info["velocity"], float), fwd))
            closing = v_walk - v_obj
            ttc = d / closing if closing > 0.05 else math.inf
            out.append(Hazard(name=hz, kind=info["kind"], distance=float(d), lateral=lat, ttc=float(ttc)))

        # 2) drop-offs: scan the floor height ahead along three lane lines
        drop = self._dropoff(pos, fwd, left)
        if drop is not None:
            name = next((k for k, v in meta.items() if v["kind"] == "dropoff"), "dropoff")
            out.append(Hazard(name=name, kind="dropoff", distance=drop[0], lateral=drop[1],
                              ttc=drop[0] / v_walk if v_walk > 0.05 else math.inf))
        out.sort(key=lambda h: h.distance)
        return out

    def _floor_z(self, xy) -> float:
        gid = np.zeros(1, np.int32)
        d = mujoco.mj_ray(self.w.model, self.w.data, np.array([xy[0], xy[1], 2.5]), np.array([0.0, 0.0, -1.0]),
                          None, 1, self.w.rig_body, gid)
        return 2.5 - d if d >= 0 else -math.inf

    def _dropoff(self, pos, fwd, left):
        z0 = self._floor_z(pos[:2])
        best = None
        for lat in (-0.3, 0.0, 0.3):
            base = pos[:2] + lat * left[:2]
            lo, hi = 0.0, None
            for x in np.arange(0.2, self.dropoff_lookahead + 1e-9, 0.05):
                if self._floor_z(base + x * fwd[:2]) < z0 - self.dropoff_step:
                    hi = x
                    break
                lo = x
            if hi is None:
                continue
            for _ in range(12):                                  # bisection to the edge
                mid = 0.5 * (lo + hi)
                if self._floor_z(base + mid * fwd[:2]) < z0 - self.dropoff_step:
                    hi = mid
                else:
                    lo = mid
            if best is None or hi < best[0]:
                best = (float(hi), float(lat))
        return best

    def hazards_msg(self) -> GtHazards:
        return GtHazards(t_capture=self.w.t, hazards=self.hazards())

    # ----------------------------------------------------------- collision
    def collision_distances(self, distmax: float = 5.0) -> dict:
        """Signed distance from the user's body envelope to each hazard (negative = contact)."""
        w = self.w
        out: dict[str, float] = {}
        for gid, hz in w.geom_hazard.items():
            d = mujoco.mj_geomDistance(w.model, w.data, w.rig_env_geom, gid, distmax, None)
            if hz not in out or d < out[hz]:
                out[hz] = float(d)
        return out
