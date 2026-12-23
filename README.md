# VisionAid

Simulation and pipeline for a low-cost assistive navigation device (stereo + ToF + IMU, optional VIO).
See `BUILD_PLAN.md` (turn-by-turn plan) and `ARCHITECTURE_EVALUATION.md` (design rationale).

## Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Test

```bash
.venv/bin/python -m pytest
```

## Notes

- MuJoCo rendering uses GLFW (`MUJOCO_GL=glfw`) and needs a desktop session. For headless runs use `xvfb-run`.
- ROS 2 (optional, Turn 8b) lives in a separate environment; it is not part of this venv.
