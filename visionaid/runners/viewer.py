"""Play a scenario's scripted walk live in the MuJoCo viewer.

    python -m visionaid.runners.viewer pole
    python -m visionaid.runners.viewer stairs_down --view first --speed 0.5 --loop

Views: chase (behind and above the walker), first (the left camera), top (overview).
Close the window to stop. Needs a desktop session.
"""
from __future__ import annotations

import argparse
import time

import visionaid  # noqa: F401
import mujoco
import mujoco.viewer

from ..config.loader import load_config
from ..sim.ground_truth import GroundTruth
from ..sim.world import SimWorld


def setup_camera(cam, world: SimWorld, view: str) -> None:
    m = world.model
    if view == "top":
        cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "cam_top")
    elif view == "first":
        cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "cam_left")
    else:                                              # chase
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = world.rig_body
        cam.azimuth, cam.elevation, cam.distance = 0.0, -18.0, 3.5
        cam.lookat[:] = (1.5, 0.0, 0.9)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario")
    ap.add_argument("--view", choices=["chase", "first", "top"], default="chase")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed (1.0 = real time)")
    ap.add_argument("--loop", action="store_true", help="restart when the walk ends")
    ap.add_argument("--max-seconds", type=float, default=None, help="close automatically (for testing)")
    args = ap.parse_args()

    cfg = load_config()
    world = SimWorld(args.scenario, cfg)
    gt = GroundTruth(world)
    T = world.scn["duration"]
    print(f"scenario {args.scenario}: {T:.1f} s walk. Close the window to quit.")

    v = mujoco.viewer.launch_passive(world.model, world.data)
    try:
        if args.view != "first":                       # in the first-person view the body parts are hidden, as for the sensors
            v.opt.sitegroup[4] = 1                     # show the user marker
            v.opt.geomgroup[4] = 1                     # and the body envelope
        setup_camera(v.cam, world, args.view)
        wall0 = time.time()
        last_print = -1.0
        while v.is_running():
            wall = time.time() - wall0
            if args.max_seconds is not None and wall > args.max_seconds:
                break
            t = wall * args.speed
            if t > T:
                if args.loop:
                    wall0, last_print = time.time(), -1.0
                    continue
                t = T
            with v.lock():
                world.advance_to(t)
            if t - last_print >= 0.5:
                last_print = t
                hz = gt.hazards()
                near = f"{hz[0].name} ({hz[0].kind}) at {hz[0].distance:.2f} m, ttc {hz[0].ttc:.1f} s" if hz else "none in range"
                print(f"t={t:4.1f} s  nearest hazard: {near}")
            v.sync()
            time.sleep(1 / 60)
    finally:
        v.close()
        time.sleep(1.0)       # let the viewer thread finish; exiting immediately can crash at interpreter teardown
    world.close()


if __name__ == "__main__":
    main()
