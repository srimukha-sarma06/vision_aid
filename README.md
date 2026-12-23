# VisionAid

Simulation and pipeline for a low-cost assistive navigation device (stereo + ToF + IMU, optional VIO).
See `BUILD_PLAN.md` (turn-by-turn plan) and `ARCHITECTURE_EVALUATION.md` (design rationale).

## Setup

Use any Python 3.10+ environment (a conda env or a venv), then:

```bash
python -m pip install -r requirements.txt
```

## Test

```bash
python -m pytest
```

## Running in a shell where ROS 2 is sourced

A sourced ROS 2 shell adds its Python 3.10 packages to `PYTHONPATH`, which can break pytest and other tools in a different Python.
`pyproject.toml` already tells pytest to ignore the ROS pytest plugins. For anything else, run without ROS:

```bash
env -u PYTHONPATH -u AMENT_PREFIX_PATH python -m pytest
```

## Preview a scenario (needs a desktop session)

```bash
python -m visionaid.runners.preview pole stairs_down --out outputs_run/turn1
```

Scenarios live in `visionaid/config/scenarios/`. Each preview PNG shows a top-down view, the left camera, ground-truth depth, surface labels and the hazard distance over time.

## Play a scenario live in the MuJoCo viewer (needs a desktop session)

```bash
python -m visionaid.runners.viewer pole
python -m visionaid.runners.viewer stairs_down --view first --speed 0.5 --loop
```

Views: `chase` (default), `first` (the left camera), `top` (overview). Close the window to quit; the terminal prints the nearest ground-truth hazard twice a second.

## Export standalone MuJoCo XML

```bash
python -m visionaid.runners.export_xml                # all scenarios -> outputs_run/xml/
python -m visionaid.runners.export_xml pole --out my_xml
```

The files load directly in MuJoCo (`python -m mujoco.viewer --mjcf outputs_run/xml/pole.xml`) and show the scene at t = 0. The walker, pedestrian and door motion is scripted in Python, so use the viewer runner to see it move.

## Notes

- MuJoCo rendering uses GLFW (`MUJOCO_GL=glfw`) and needs a desktop session. For headless runs use `xvfb-run`.
- ROS 2 (optional, Turn 8b) is kept out of this environment. This machine has ROS 2 Humble (Python 3.10).
