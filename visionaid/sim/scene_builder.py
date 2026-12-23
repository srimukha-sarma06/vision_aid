"""Build the MuJoCo scene (MJCF) for a scenario.

World frame: x forward along the corridor, y left, z up. Floor top is z = 0.
Everything that moves is kinematic (mocap bodies and scripted joint angles),
so the simulator never needs to step physics.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import cv2
import numpy as np
import yaml

SCENARIO_DIR = Path(__file__).resolve().parents[1] / "config" / "scenarios"
ASSET_DIR = Path(__file__).resolve().parent / "assets"      # generated, git-ignored

SURFACE_CLASSES = {
    "other": 0, "floor": 1, "wall_textured": 2, "wall_plain": 3, "glass": 4,
    "pole": 5, "step": 6, "branch": 7, "door": 8, "person": 9,
}

DEFAULT_SCENARIO = {
    "name": "clear",
    "duration": 6.0,
    "texture": "rich",                      # rich | plain
    "corridor": {"length": 16.0, "half_width": 2.0, "wall_height": 3.0},
    "walker": {"speed": 1.2, "start_x": 0.0, "start_y": 0.0},
    "hazards": [],
}


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load_scenario(name_or_path: Union[str, Path]) -> dict:
    p = Path(name_or_path)
    if not p.suffix:
        p = SCENARIO_DIR / f"{name_or_path}.yaml"
    with open(p) as f:
        return _merge(DEFAULT_SCENARIO, yaml.safe_load(f) or {})


def _noise_texture(path: Path, seed: int, base: tuple, size: int = 256) -> None:
    """Multi-octave value noise: blobby detail from ~1.5 cm to ~25 cm per 1 m tile."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size), np.float32)
    amp, total = 1.0, 0.0
    for octave, cells in enumerate((4, 8, 16, 32, 64)):
        g = rng.random((cells, cells)).astype(np.float32)
        acc += amp * cv2.resize(g, (size, size), interpolation=cv2.INTER_CUBIC)
        total += amp
        amp *= 0.8
    acc = (acc / total - acc.mean() / total)
    acc = acc / (np.abs(acc).max() + 1e-6)                    # -1..1
    img = np.empty((size, size, 3), np.float32)
    for c in range(3):
        img[..., c] = base[c] * (1.0 + 0.6 * acc)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.clip(img, 0, 255).astype(np.uint8)[..., ::-1])


def ensure_textures() -> None:
    if not (ASSET_DIR / "floor_noise.png").exists():
        _noise_texture(ASSET_DIR / "floor_noise.png", 1, (130, 125, 120))
    if not (ASSET_DIR / "wall_noise.png").exists():
        _noise_texture(ASSET_DIR / "wall_noise.png", 2, (200, 190, 170))


@dataclass
class SceneBuild:
    xml: str
    meta: dict


def _fmt(*vals) -> str:
    return " ".join(f"{v:.5f}" for v in vals)


def build_scene(scn: dict, cfg) -> SceneBuild:
    cam = cfg.section("camera")
    W, H = cam["width"], cam["height"]
    fx = (W / 2) / math.tan(math.radians(cam["hfov_deg"]) / 2)
    fovy = math.degrees(2 * math.atan(H / (2 * fx)))
    pitch = math.radians(cam["pitch_down_deg"])
    cam_h = cfg.get("body.camera_height")
    half_b = cam["baseline"] / 2

    L = scn["corridor"]["length"]
    HW = scn["corridor"]["half_width"]
    WH = scn["corridor"]["wall_height"]
    rich = scn["texture"] == "rich"
    wall_cls = "wall_textured" if rich else "wall_plain"

    geoms: dict = {}          # geom name -> {"cls": str, "hazard": str|None}
    hazards: dict = {}        # hazard name -> {"kind", "type", "velocity"}
    pedestrians: list = []
    doors: list = []
    world: list = []          # worldbody xml lines

    def add_geom(name, cls, hazard, xml_attrs):
        geoms[name] = {"cls": cls, "hazard": hazard}
        world.append(f'    <geom name="{name}" {xml_attrs}/>')

    def box(name, cls, hazard, center, half, material=None, rgba=None, extra=""):
        a = f'type="box" pos="{_fmt(*center)}" size="{_fmt(*half)}"'
        a += f' material="{material}"' if material else f' rgba="{rgba}"'
        add_geom(name, cls, hazard, a + " " + extra)

    # ------------------------------------------------------------ hazards
    floor_pieces = None       # (x0, x1, z_top) list, built after hazards
    stairs = None
    curb = None
    for i, hz in enumerate(scn["hazards"]):
        typ = hz["type"]
        hid = hz.get("id", f"{typ}_{i}")
        x = hz["x"]
        if typ == "pole":
            y, r, h = hz.get("y", 0.0), hz.get("radius", 0.04), hz.get("height", 1.8)
            hazards[hid] = {"kind": "obstacle", "type": typ, "velocity": [0, 0, 0]}
            add_geom(f"{hid}_geom", "pole", hid,
                     f'type="cylinder" pos="{_fmt(x, y, h / 2)}" size="{_fmt(r, h / 2)}" rgba="0.9 0.2 0.2 1"')
        elif typ == "curb":
            rise = hz.get("rise", 0.12)
            hazards[hid] = {"kind": "step_up", "type": typ, "velocity": [0, 0, 0]}
            curb = (hid, x, rise)
        elif typ == "stairs_down":
            hazards[hid] = {"kind": "dropoff", "type": typ, "velocity": [0, 0, 0]}
            stairs = (hid, x, hz.get("steps", 4), hz.get("tread", 0.30), hz.get("rise", 0.17))
        elif typ == "glass_door":
            span = hz.get("half_span", 1.0)
            hazards[hid] = {"kind": "obstacle", "type": typ, "velocity": [0, 0, 0]}
            add_geom(f"{hid}_geom", "glass", hid,
                     f'type="box" pos="{_fmt(x, 0, 1.1)}" size="{_fmt(0.01, span, 1.1)}" rgba="0.7 0.85 0.9 0.25"')
            for s, side in ((1, "l"), (-1, "r")):          # opaque frame posts
                add_geom(f"{hid}_frame_{side}", "other", hid,
                         f'type="box" pos="{_fmt(x, s * (span + 0.03), 1.1)}" size="{_fmt(0.04, 0.03, 1.1)}" rgba="0.3 0.3 0.3 1"')
        elif typ == "low_branch":
            y, z = hz.get("y", 0.0), hz.get("z", 1.6)
            hazards[hid] = {"kind": "overhead", "type": typ, "velocity": [0, 0, 0]}
            add_geom(f"{hid}_geom", "branch", hid,
                     f'type="box" pos="{_fmt(x, y, z)}" size="{_fmt(0.04, 0.45, 0.03)}" rgba="0.2 0.5 0.2 1"')
        elif typ == "person":
            y, spd = hz.get("y", 0.0), hz.get("speed", 1.0)
            hazards[hid] = {"kind": "moving", "type": typ, "velocity": [-spd, 0, 0]}
            pedestrians.append({"body": f"{hid}_body", "x0": x, "y0": y, "vx": -spd})
            world.append(f'    <body name="{hid}_body" mocap="true" pos="{_fmt(x, y, 0.9)}">')
            geoms[f"{hid}_geom"] = {"cls": "person", "hazard": hid}
            world.append(f'      <geom name="{hid}_geom" type="capsule" size="0.2 0.7" rgba="0.8 0.3 0.8 1" contype="0" conaffinity="0"/>')
            world.append("    </body>")
        elif typ == "cabinet_door":
            hy, length = hz.get("hinge_y", -1.9), hz.get("length", 1.6)
            hazards[hid] = {"kind": "obstacle", "type": typ, "velocity": [0, 0, 0]}
            doors.append({"joint": f"{hid}_joint", "t_open": hz.get("t_open", 1.5),
                          "duration": hz.get("open_duration", 1.2), "angle_deg": hz.get("angle_deg", 90.0)})
            geoms[f"{hid}_geom"] = {"cls": "door", "hazard": hid}
            world.append(f'    <body name="{hid}_body" pos="{_fmt(x, hy, 1.2)}">')
            world.append(f'      <joint name="{hid}_joint" type="hinge" axis="0 0 1" range="0 120"/>')
            world.append(f'      <geom name="{hid}_geom" type="box" pos="{_fmt(length / 2, 0, 0)}" '
                         f'size="{_fmt(length / 2, 0.015, 0.6)}" rgba="0.6 0.4 0.2 1" contype="0" conaffinity="0"/>')
            world.append("    </body>")
        else:
            raise ValueError(f"unknown hazard type: {typ}")

    # -------------------------------------------------------------- floor
    fmat, wmat = ("floor_m", "wall_m") if rich else (None, None)
    frgba = "0.5 0.5 0.5 1"
    wrgba = "0.8 0.8 0.75 1"

    def floor_box(name, x0, x1, ztop, hazard=None, cls="floor"):
        box(name, cls, hazard, ((x0 + x1) / 2, 0, ztop - 0.5), ((x1 - x0) / 2, HW + 0.1, 0.5),
            material=fmat, rgba=frgba)

    if stairs:
        hid, xs, n, tread, rise = stairs
        floor_box("floor_main", -4.0, xs, 0.0)
        for k in range(1, n + 1):
            floor_box(f"{hid}_step_{k}", xs + (k - 1) * tread, xs + k * tread, -k * rise, cls="floor")
        floor_box(f"{hid}_landing", xs + n * tread, L + 1.0, -n * rise)
    else:
        floor_box("floor_main", -4.0, L + 1.0, 0.0)
    if curb:
        hid, xc, rise = curb
        box(f"{hid}_geom", "step", hid, ((xc + L + 1.0) / 2, 0, rise / 2), (((L + 1.0 - xc) / 2), HW + 0.1, rise / 2),
            rgba="0.7 0.7 0.3 1")

    # -------------------------------------------------------------- walls
    wz = 1.0
    for s, side in ((1, "l"), (-1, "r")):
        box(f"wall_{side}", wall_cls, None, ((L - 4.0) / 2, s * (HW + 0.05), wz), ((L + 4.0) / 2, 0.05, WH / 2 + 1.0),
            material=wmat, rgba=wrgba)
    hazards["end_wall"] = {"kind": "obstacle", "type": "wall", "velocity": [0, 0, 0]}
    box("end_wall_geom", wall_cls, "end_wall", (L, 0, wz), (0.05, HW + 0.1, WH / 2 + 1.0), material=wmat, rgba=wrgba)

    # --------------------------------------------------------------- xml
    rich_assets = ""
    if rich:
        ensure_textures()
        rich_assets = (
            '<texture name="floor_tex" type="2d" file="floor_noise.png"/>'
            '<material name="floor_m" texture="floor_tex" texrepeat="1 1" texuniform="true"/>'
            '<texture name="wall_tex" type="2d" file="wall_noise.png"/>'
            '<material name="wall_m" texture="wall_tex" texrepeat="1 1" texuniform="true"/>'
        )
    cam_axes = f"0 -1 0 {math.sin(pitch):.6f} 0 {math.cos(pitch):.6f}"
    xml = f"""<mujoco model="visionaid_{scn['name']}">
  <compiler angle="degree" texturedir="{ASSET_DIR}"/>
  <statistic center="{L / 2:.1f} 0 1" extent="20"/>
  <option timestep="{cfg.get('sim.physics_dt')}" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="{max(W, 640)}" offheight="{max(H, 480)}"/>
    <headlight ambient=".35 .35 .35" diffuse=".4 .4 .4" specular="0 0 0"/>
    <map znear="0.001" zfar="3"/>
  </visual>
  <asset>{rich_assets}</asset>
  <worldbody>
    <light pos="{L / 2:.1f} 0 6" dir="0 0 -1" diffuse=".7 .7 .7" specular="0 0 0" castshadow="false"/>
    <camera name="cam_top" pos="{L / 2:.2f} 0 13" xyaxes="1 0 0 0 1 0" fovy="60"/>
{chr(10).join(world)}
    <body name="rig" mocap="true" pos="0 0 {cam_h}">
      <geom name="rig_env" type="capsule" pos="0 0 -0.4" size="{cfg.get('body.half_width')} 0.65" contype="0" conaffinity="0" group="4" rgba="0 0.4 1 0.5"/>
      <site name="imu_site" pos="0 0 0" group="4"/>
      <site name="rig_marker" pos="-0.2 0 0.6" size="0.18" group="4" rgba="0 0.4 1 1"/>
      <camera name="cam_left" pos="0 {half_b} 0" xyaxes="{cam_axes}" fovy="{fovy:.4f}"/>
      <camera name="cam_right" pos="0 {-half_b} 0" xyaxes="{cam_axes}" fovy="{fovy:.4f}"/>
      <site name="tof_site" group="4" pos="0.05 0 -0.02" xyaxes="0 1 0 0 0 1"/>
      <site name="us_site" group="4" pos="0.05 0 -0.10" xyaxes="0 1 0 0 0 1"/>
      <site name="hap_L" group="4" pos="0 0.12 -0.15" size="0.02" rgba="1 1 1 0.3"/>
      <site name="hap_C" group="4" pos="0 0 -0.15" size="0.02" rgba="1 1 1 0.3"/>
      <site name="hap_R" group="4" pos="0 -0.12 -0.15" size="0.02" rgba="1 1 1 0.3"/>
      <site name="hap_UP" group="4" pos="0 0 0.10" size="0.02" rgba="1 1 1 0.3"/>
    </body>
  </worldbody>
</mujoco>"""
    meta = {"geoms": geoms, "hazards": hazards, "pedestrians": pedestrians, "doors": doors,
            "scenario": scn["name"], "fx": fx, "fovy": fovy}
    return SceneBuild(xml=xml, meta=meta)
