import os

# Offscreen rendering backend. EGL/OSMesa are not available on the dev machine;
# GLFW needs a desktop session (use xvfb-run for headless runs).
os.environ.setdefault("MUJOCO_GL", "glfw")
