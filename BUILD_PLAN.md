# VisionAid — Turn-Based Build Plan (Scenario A, stereo + ToF + IMU, optional VIO, detector-ready)

**Status: Turns 0 and 1 complete (46 tests passing).** Note: `scene/dropoffs` was merged into `scene/obstacles` (each obstacle has a `kind`). Each "turn" is one working session: build one component, test it in isolation, and stop at a review gate before continuing.

**Key design decision:** the core system has no neural-network detector. Obstacle avoidance and object description are geometric and depth-based. A detector (YOLO or any other) can be added later through a defined plug-in slot without changing any existing component.

## 1. Decoupling rules (apply to every turn)

1. **Components talk only through typed messages on a bus.** No component imports another component. Each reads input topics and writes output topics.
2. **One contracts module defines all messages** (`contracts/`). Every message carries `t_capture` (sim or hardware time) and a `seq` number.
3. **Ports and adapters.** Every sensor and output has an interface with two backends: `sim` (MuJoCo) and `hw` (Pi). Pipeline code never knows which one it is on.
4. **Bus has swappable backends:** in-process queues (simulation), ZeroMQ (device), and an optional ROS 2 adapter (Turn 8b). Same topic names; the pipeline never requires ROS 2.
5. **Record and replay.** Every topic can be logged and replayed. The pipeline and evaluator run from logs without MuJoCo.
6. **Pure core, thin wrapper.** Each algorithm is a plain class or function with no I/O. A small node wrapper subscribes, calls it, and publishes.
7. **Config, not constants.** Thresholds, noise models, rates, latencies and enable flags live in YAML. Any optional component (VIO, ToF, detector) can be switched off.
8. **Each component has unit tests using synthetic messages**, not the simulator.
9. **Optional components are plug-ins.** A plug-in is added by registering a node on existing topics. Nothing downstream changes if it is absent.

## 2. The detector plug-in slot (so YOLO can be added later)

The slot is defined in Turn 0, long before any detector exists.

- **Contracts defined up front:**
  - `DetectionBox(class_name, confidence, bbox_px, t_capture)` on topic `det/boxes`.
  - `ObjectReport(id, source, geometric_kind, class_name | None, bearing, distance, closing_speed, confidence)` on topic `scene/objects`.
- **Default behaviour:** no node publishes `det/boxes`. The geometric describer (Turn 9) publishes `ObjectReport`s with `class_name = None`. The arbiter consumes `ObjectReport`s only, regardless of source.
- **When a detector is added later:**
  1. A `Detector` node (oracle or YOLO, same interface) publishes `det/boxes` from the left camera image.
  2. An `Enricher` node associates each box with a geometric object by projecting the object's cluster into the image (overlap test), then republishes the `ObjectReport` with `class_name` filled in.
  3. Unmatched boxes become new reports using depth-in-box. Unmatched clusters stay as geometric reports. Nothing is lost if the detector misses.
- **What never changes:** the reflex layer, fusion, ground plane, VIO, arbiter and evaluator. The reflex layer has no subscription to `det/boxes`.

## 3. Components and topics

| Component | Subscribes | Publishes |
|---|---|---|
| SimWorld (MuJoCo, trajectory, scenario) | — | `gt/pose`, `gt/depth`, `gt/hazards`, `gt/labels` |
| StereoSensor | SimWorld (adapter) | `sensor/stereo` |
| ToFSensor | SimWorld | `sensor/tof` |
| ImuSensor (synthesised) | SimWorld | `sensor/imu` |
| UltrasonicSensor | SimWorld | `sensor/us` |
| Rectifier | `sensor/stereo` | `stereo/rectified` |
| StereoMatcher (SGBM) | `stereo/rectified` | `depth/stereo` |
| OrientationFilter | `sensor/imu` | `state/gravity` |
| VIO (optional) | `sensor/imu`, `stereo/rectified`, `depth/stereo` | `state/pose` |
| TemporalMap (optional) | `depth/fused`, `state/pose` | `depth/map` |
| DepthFusion | `depth/stereo`, `sensor/tof`, `sensor/us`, `depth/map` | `depth/fused`, `health/*` |
| GroundPlane | `depth/fused`, `state/gravity`, `state/pose` | `scene/obstacles`, `scene/dropoffs` |
| SectorAnalyzer | `scene/*` | `reflex/sectors` |
| AlertEngine | `reflex/sectors`, `state/pose` | `alert/level` |
| ObstacleClusterer + GeometricDescriber | `scene/obstacles`, `state/pose` | `scene/objects` |
| ObjectTracker (geometry-based) | `scene/objects` | `scene/objects` (with stable ids, closing speed) |
| HapticArbiter | `alert/level`, `scene/objects` | `out/haptic` |
| HapticBackend (actuator model or DRV2605L) | `out/haptic` | `felt/haptic` |
| *Detector (plug-in, later)* | `sensor/stereo` (left), `gt/labels` (oracle only) | `det/boxes` |
| *Enricher (plug-in, later)* | `det/boxes`, `scene/objects`, `depth/fused` | `scene/objects` (class names added) |
| Evaluator | `gt/*`, any pipeline topic | metrics files, plots |
| Recorder / Replayer | any topic | log files |

## 4. Repository layout

```
visionaid/
  contracts/      messages.py, topics.py
  bus/            inproc.py, zmq_bus.py, ros2_bus.py (optional, Turn 8b), clock.py, recorder.py, replayer.py
  ros2/           launch/, rviz/, msg/ (custom messages), topic_map.yaml (optional, Turn 8b)
  config/         *.yaml, scenarios/*.yaml
  sim/            scene_builder.py, trajectory.py, world.py, ground_truth.py
  sensors/        base.py, sim_*.py, hw_*.py (later)
  pipeline/       rectify.py, stereo.py, orientation.py, vio/, tmap.py, fusion.py,
                  ground_plane.py, sectors.py, alerts.py, clustering.py,
                  describer.py, object_tracker.py, arbiter.py
  plugins/        detector/ (base.py, null.py; oracle.py and yolo.py added later),
                  enricher.py
  outputs/        haptic_model.py, haptic_hw.py (later)
  eval/           depth_metrics.py, vio_metrics.py, alert_metrics.py, object_metrics.py,
                  plots.py, report.py
  runners/        run_sim.py, run_replay.py, run_batch.py
  tests/          per-component, synthetic-message tests
```

## 4b. Decisions recorded (user answers + derived parameters)

- **Outputs: haptic motors only.** There is no audio or speech in the core. Object information is encoded as haptic patterns. An audio output could be added later as an optional plug-in, like the detector, but it is not planned.

- **Pace:** stop after every turn. Each turn ends in a git commit.
- **Setup:** package `visionaid` in this folder, conda Python 3.13, pytest, `git init`. ROS 2 uses a separate environment later.
- **Sim parameters:** stereo 320×200, baseline 6 cm, 70° HFOV, chest mount 1.3 m, walking speed 1.0–1.4 m/s.
- **VIO:** simplified stereo-inertial odometry behind a swappable interface.
- **Rendering:** GLFW with a desktop session.
- **Scenario order:** pole, curb, stairs down first; then the rest.
- **Lane mapping (reflex layer):** obstacles are considered only inside a lane in the direction of motion.
  - Lane axis = heading of the velocity vector (fallback: camera heading). Points are transformed into a heading-aligned frame (x forward, y lateral, z up).
  - Lane half-width (delta) = 0.45 m (body half-width 0.25 m + 0.20 m margin), flaring by 0.03 m per metre of range to cover heading error (0.60 m at 5 m).
  - The lane is split into left, centre and right thirds. Height bands: foot 0.05–0.40 m, torso 0.40–1.20 m, head 1.20–2.00 m. Anything above 2.0 m is ignored.
- **View distances (derived, in `default.yaml`):**
  - Danger distance = v·(t_latency + t_react) + v²/(2a) + margin = 1.4·(0.15+0.40) + 1.4²/(2·1.5) + 0.6 ≈ 2.0 m at 1.4 m/s. Computed from speed, not fixed.
  - Caution = danger + about 1 s of walking ≈ 3.5 m. Obstacle lookahead = 5.0 m (stereo error ≈ 4.6% at 5 m; ToF is capped near 4 m). Drop-off lookahead = 4.0 m. Depth evaluation cut-off = 6.0 m.
- **Concurrency:** components are single-threaded pure classes. The simulator runner is deterministic and single-threaded (simulated clock). The device runner (Turn 13) is multi-process over ZeroMQ, with threads only inside sensor drivers and a prioritised, core-pinned reflex process.

## 5. Turns

Each turn lists what is built, how to know it works, and what it depends on.

### Turn 0 — Contracts, bus, clock, recorder, plug-in slot
- **Build:** message dataclasses (including `DetectionBox` and `ObjectReport`), topic names, in-process bus, simulated clock with a latency queue, config loader, recorder and replayer, a `null` detector that publishes nothing.
- **Accept:** a fake publisher and subscriber exchange messages; a recorded log replays identically; the latency queue delivers at the right simulated time; a test node publishing `det/boxes` can be added and removed without touching other code.
- **Depends on:** nothing.

### Turn 1 — Scene, trajectory, ground truth
- **Build:** MJCF scene builder with the hazard scenarios, walker trajectory with gait bounce, ground-truth depth, pose, hazard distances and per-pixel surface labels. Pick the rendering backend (GLFW worked here; EGL and OSMesa did not, so use a display or `xvfb-run`).
- **Accept:** scripted walk renders; ground-truth depth looks right; hazard distances match hand calculations.
- **Depends on:** Turn 0.

### Turn 2 — Non-camera sensors
- **Build:** synthesised IMU (bias, noise, gait bounce), ToF 8×8 with noise, dropouts, range cutoff and rate, ultrasonic, all on the bus.
- **Accept:** statistical tests on noise and bias; ToF zones match ground truth within the configured error on a flat wall; IMU gravity is correct when static.
- **Depends on:** Turns 0–1.

### Turn 3 — Stereo sensor and matcher
- **Build:** two-camera rendering with blur, noise and exposure variation; rectifier; SGBM matcher; disparity-to-depth conversion.
- **Accept:** on a textured wall the depth error matches the theoretical `Z²·Δd / (f·B)`; the blank-wall scenario produces invalid regions as expected.
- **Depends on:** Turns 0–1.

### Turn 4 — Depth evaluator (built early so everything after is measured)
- **Build:** depth metrics (RMSE, MAE, bias, AbsRel, δ<1.25, coverage) split by range bin and surface class; corridor minimum-distance error; side-by-side depth plots, scatter, error histogram.
- **Accept:** running on stereo alone gives sensible numbers and plots; works from a replayed log without MuJoCo.
- **Depends on:** Turns 1–3.

### Turn 5 — Orientation filter and ground-plane module
- **Build:** gyro-weighted pitch and roll filter; expected-floor-depth image from camera height and gravity; obstacle, drop-off and step classification.
- **Accept:** pitch and roll RMSE within a set budget under gait bounce; stairs-down and curb scenarios classified correctly using ground-truth depth as input.
- **Depends on:** Turns 0–2 (runs on ground-truth depth, so it doesn't wait for stereo).

### Turn 6 — Depth fusion
- **Build:** per-zone minimum of stereo and ToF, hole-filling, stereo health check against ToF, ultrasonic override.
- **Accept:** fused RMSE and coverage beat stereo alone on the blank-wall scenario; the health flag triggers when stereo is deliberately mis-scaled.
- **Depends on:** Turns 2–4.

### Turn 7 — Reflex layer: sectors and alerts
- **Build:** corridor sectoring (L/C/R × foot/torso/head), low-percentile distance, 2-of-3 vote, hysteresis, close-range fast path, alert levels.
- **Accept:** on synthetic obstacle inputs the alert levels and sectors are correct; no flicker around thresholds.
- **Depends on:** Turn 5 (and Turn 6 for the full chain, but testable with synthetic input).

### Turn 8 — Haptic model, latency, alert metrics (milestone: scenario A without VIO)
- **Build:** motor layout config, encoding map, actuator model (latency, spin-up, perception threshold), arbiter for haptics, sensor-to-motor latency measurement, alert metrics (lead time vs TTC, miss rate, false alerts per minute, wrong-side errors).
- **Accept:** the full reflex chain runs on the scenario set; metrics table produced; first A vs B comparison (B = ToF only).
- **Depends on:** Turns 4–7.

### Turn 8b — ROS 2 bridge (optional adapter, not in the safety path)
- **Build:**
  - A third bus backend (`ros2_bus.py`) alongside in-process and ZeroMQ, mapping each internal topic to a ROS 2 topic.
  - Standard message types where they exist: `sensor_msgs/Image` (stereo), `sensor_msgs/Imu`, `nav_msgs/Odometry` (VIO pose, once Turn 10 exists), `sensor_msgs/PointCloud2` (obstacles, temporal map). Small custom messages for `ObjectReport`, alerts and motor commands.
  - MuJoCo publishes `/clock`; nodes run with `use_sim_time`, so runs stay deterministic.
  - Launch file, RViz or Foxglove config, and rosbag2 record/replay interoperating with the existing recorder format.
  - The reflex path (fusion, ground plane, sectors, alerts, haptics) runs in one process as composable nodes with intra-process communication. Only monitoring topics cross DDS.
  - Environment: this machine has ROS 2 Humble (Ubuntu 22.04, Python 3.10), so `rclpy` cannot be imported from the Python 3.13 project environment. The ROS adapter nodes run in a separate Python 3.10 environment (the package supports Python >= 3.10; the contracts need only numpy). On the Pi, use Ubuntu with a matching ROS 2 distribution, or a container.
  - Optional later: a Gazebo (`ros_gz`) world behind the same sim adapter, for more realistic stereo and sensor noise.
- **Accept:**
  - The same pipeline code runs from the in-process bus and from ROS 2 with identical alert outputs and depth metrics (within floating-point tolerance) on the scenario set.
  - A rosbag2 recording replays through the pipeline and reproduces the metrics.
  - Added latency of the ROS 2 path on the reflex chain is measured and reported; the pipeline still works with ROS 2 absent.
- **Depends on:** Turn 8. Later turns add their topics to the mapping as they are built.

### Turn 9 — Obstacle clustering and geometric description (replaces the detector)
- **Build:**
  - Cluster obstacle points into objects (connected components on the depth grid or a voxel grid, with minimum size and persistence rules).
  - Describe each cluster geometrically: `pole-like` (thin and tall), `wall` (wide and flat), `overhead` (head-height band), `step-down`, `step-up`, `low obstacle`, and `moving` (motion after ego-motion correction, when VIO is on).
  - Geometry-based tracker with stable ids and closing speed.
  - Haptic cues for objects from `ObjectReport`s: a small, learnable pattern vocabulary (for example overhead = UP motor, step-up and moving = distinct rhythms), rate-limited and not repeated for unchanged objects.
  - Haptic arbiter: reflex alerts always preempt object cues; when motors conflict, the nearest or highest-level hazard wins.
- **Accept:** against ground-truth object labels, cluster recall and precision, geometric-kind accuracy, and distance error are reported by `object_metrics`; object cues are rate-limited and distinguishable; reflex alerts are unaffected by whether the describer is running.
- **Depends on:** Turns 5, 6 and 8.

### Turn 10 — VIO (standalone)
- **Build:** IMU propagation with an error-state Kalman filter plus stereo visual odometry (features, triangulation, PnP with RANSAC), publishing `state/pose`. Same interface as a future Basalt or OpenVINS adapter.
- **Accept:** ATE RMSE, relative pose error and drift reported against ground truth on several trajectories; tracking loss is handled.
- **Depends on:** Turns 2–3 (does not touch the reflex layer yet).

### Turn 11 — Temporal map and VIO integration
- **Build:** voxel map in the world frame with a rolling window, reprojection into the current view, hole-filling input to fusion, latency compensation of alerts, time-to-contact and approach speed, "moving" labels in the describer.
- **Accept:** a pole that has left the field of view is still alerted; fused+map RMSE and coverage are reported against fused alone; with VIO disabled the pipeline behaves as in Turn 9.
- **Depends on:** Turns 6, 8, 9, 10.

### Turn 12 — Scenario suite, randomization, ablations, report
- **Build:** full scenario YAMLs and domain randomization (textures, lights, noise, gait, speed, seeds), batch runner, ablations (A, A+VIO, B), pooled overall RMSE and per-scenario tables with mean ± std across seeds, consolidated report.
- **Accept:** one command reproduces all numbers and plots from scratch.
- **Depends on:** Turns 8–11.

### Turn 13 — Hardware-port preparation
- **Build:** `hw_*` sensor adapters (cameras, I2C ToF, SPI IMU, ultrasonic, DRV2605L), ZeroMQ bus, Pi benchmarks to replace simulated latencies.
- **Accept:** the same pipeline code runs from recorded real data and on the Pi; the measured latency budget replaces the estimates.
- **Depends on:** Turn 12 and the real parts.

### Turn 14 — Detector plug-in (optional, added later)
- **Build:**
  - `Detector` interface, then two backends: `oracle` (simulation only, with configurable misses, box jitter, class confusion, false positives and latency) and `yolo` (real model, CPU or accelerator).
  - `Enricher` that associates boxes with geometric objects and fills in `class_name`, and turns unmatched boxes into depth-in-box reports.
- **Accept:**
  - With the oracle at a 100% miss rate, all earlier metrics are unchanged. This proves the detector is not in the safety path.
  - With a realistic miss rate, class-name accuracy and message quality are reported.
  - Real YOLO is benchmarked on real footage, and the oracle's error rates are set from those measurements.
  - Switching the detector off in config restores the Turn 12 behaviour exactly.
- **Depends on:** Turn 9. Real YOLO needs Turn 13 hardware or recorded real footage.

## 6. Milestones

| After turn | You have |
|---|---|
| 4 | Ground-truth vs measured depth evaluation for stereo |
| 8 | Scenario A without VIO, end to end, with metrics |
| 8b | Same pipeline runs over ROS 2 with RViz and rosbag2 (optional) |
| 9 | Depth-only object description, expressed as haptic cues |
| 11 | Scenario A with VIO and the temporal map |
| 12 | Full ablation report (A, A+VIO, B) |
| 13 | Running on real hardware |
| 14 | Optional named-object recognition, plugged in without changing the core |

## 7. Working agreement per turn

1. I state what I'm about to build and which interfaces it touches.
2. I build it with its unit tests.
3. I run the acceptance check and report the real results, including failures.
4. We stop at the review gate. You approve, or ask for changes, before the next turn starts.
