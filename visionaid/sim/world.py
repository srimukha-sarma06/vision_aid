"""SimWorld: a MuJoCo model driven kinematically by a scenario and a walker."""
from __future__ import annotations

import math
from typing import Optional, Union

import numpy as np

import visionaid  # noqa: F401  (sets MUJOCO_GL before mujoco is imported)
import mujoco

from ..config.loader import Config
from .scene_builder import SCENARIO_DIR, SURFACE_CLASSES, build_scene, load_scenario
from .trajectory import WalkTrajectory


class SimWorld:
    def __init__(self, scenario: Union[str, dict], cfg: Config, seed: Optional[int] = None):
        self.cfg = cfg
        self.scn = load_scenario(scenario) if isinstance(scenario, str) else scenario
        built = build_scene(self.scn, cfg)
        self.meta = built.meta
        self.model = mujoco.MjModel.from_xml_string(built.xml)
        self.data = mujoco.MjData(self.model)
        seed = cfg.get("sim.seed") if seed is None else seed
        w = self.scn["walker"]
        self.traj = WalkTrajectory(cfg, (w["start_x"], w["start_y"]), 0.0, w["speed"], seed)
        self.t = 0.0
        self._renderer = None

        m = self.model
        self.rig_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "rig")
        self.rig_mocap = int(m.body_mocapid[self.rig_body])
        self.rig_env_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "rig_env")
        self._ped = []
        for p in self.meta["pedestrians"]:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, p["body"])
            self._ped.append((int(m.body_mocapid[bid]), p))
        self._doors = []
        for d in self.meta["doors"]:
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, d["joint"])
            self._doors.append((int(m.jnt_qposadr[jid]), d))

        # geom id -> surface class id (for label images) and geom id -> hazard name
        self.geom_class = np.zeros(m.ngeom + 1, np.int32)
        self.geom_hazard: dict[int, str] = {}
        for name, info in self.meta["geoms"].items():
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
            self.geom_class[gid] = SURFACE_CLASSES[info["cls"]]
            if info["hazard"]:
                self.geom_hazard[gid] = info["hazard"]

        cam = cfg.section("camera")
        self.width, self.height = cam["width"], cam["height"]
        self.fx = (self.width / 2) / math.tan(math.radians(cam["hfov_deg"]) / 2)
        self.advance_to(0.0)

    # ------------------------------------------------------------- state
    def advance_to(self, t: float) -> None:
        """Set every scripted element to its state at time t and update kinematics."""
        pos, quat, _ = self.traj.pose(t)
        self.data.mocap_pos[self.rig_mocap] = pos
        self.data.mocap_quat[self.rig_mocap] = quat
        for mid, p in self._ped:
            self.data.mocap_pos[mid] = (p["x0"] + p["vx"] * t, p["y0"], 0.9)
        for adr, d in self._doors:
            frac = min(max((t - d["t_open"]) / d["duration"], 0.0), 1.0)
            self.data.qpos[adr] = math.radians(d["angle_deg"]) * frac
        mujoco.mj_forward(self.model, self.data)
        self.t = t

    @property
    def intrinsics(self) -> dict:
        return {"fx": self.fx, "fy": self.fx, "cx": (self.width - 1) / 2, "cy": (self.height - 1) / 2,
                "width": self.width, "height": self.height}

    def camera_pose(self, name: str = "cam_left"):
        """World position and rotation matrix of a camera (MuJoCo convention: looks along -z)."""
        cid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, name)
        return self.data.cam_xpos[cid].copy(), self.data.cam_xmat[cid].reshape(3, 3).copy()

    # ------------------------------------------------------------ render
    def _get_renderer(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, self.height, self.width)
        return self._renderer

    def render_rgb(self, camera: str = "cam_left") -> np.ndarray:
        r = self._get_renderer()
        r.update_scene(self.data, camera=camera)
        return r.render().copy()

    def render_depth(self, camera: str = "cam_left") -> np.ndarray:
        """Raw z-depth in metres along the optical axis (huge where nothing is hit)."""
        r = self._get_renderer()
        r.enable_depth_rendering()
        r.update_scene(self.data, camera=camera)
        out = r.render().copy()
        r.disable_depth_rendering()
        return out

    def render_labels(self, camera: str = "cam_left") -> np.ndarray:
        """Per-pixel surface class ids (see SURFACE_CLASSES); 0 where nothing is hit."""
        r = self._get_renderer()
        r.enable_segmentation_rendering()
        r.update_scene(self.data, camera=camera)
        seg = r.render().copy()
        r.disable_segmentation_rendering()
        ids = np.where(seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, seg[..., 0], self.model.ngeom)
        return self.geom_class[np.clip(ids, 0, self.model.ngeom)]

    def render_top(self) -> np.ndarray:
        """Overview image from the fixed top-down camera (needs a larger buffer)."""
        r = mujoco.Renderer(self.model, 360, 640)
        opt = mujoco.MjvOption()
        opt.sitegroup[4] = 1                      # show the user marker (hidden for sensor cameras)
        opt.geomgroup[4] = 1
        r.update_scene(self.data, camera="cam_top", scene_option=opt)
        img = r.render().copy()
        r.close()
        return img

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
