# VisionAid — Architecture Evaluation (Raspberry Pi 5 target)

> Numbers below (fps, ms, error %) are engineering estimates from published results and typical behaviour, not measurements on your hardware. Treat them as planning ranges and benchmark before committing. Section 9 says which ones to measure first.

## 0. Bottom line

1. **Swapping MiDaS for VIO is the wrong swap.** VIO answers "how did I move?", not "what is in front of me and how far?". It yields sparse, scale-fragile 3D points that are weakest on the obstacles that matter most (blank walls, glass doors, dark corridors). It cannot replace a depth source.
2. **MiDaS's real problem is not that it is heavy. Its output is the wrong type.** It produces *relative, affine-invariant inverse depth*: the scale and shift change per frame, so it cannot give you meters. Any monocular network (including newer ones) has the same fundamental limit. Metric-finetuned variants help in-domain but are not a safety-grade range sensor.
3. **For a safety-critical, latency-sensitive obstacle system, use a sensor that measures depth** (active stereo, or multizone ToF) instead of inferring it from RGB. On a Pi 5 this is also *cheaper in compute* than any neural depth network.
4. **Split the system into two layers.** A fast, class-agnostic *reflex layer* (depth to haptics, 30-60 Hz, no neural net in the critical path) and a slower *semantic layer* (YOLO to speech, 10-15 Hz). YOLO only knows its training classes. It will miss poles, open cabinet doors, low branches, curbs and holes. Safety must not depend on it.
5. **Use the IMU, not full VIO, in v1.** Gravity direction from the IMU (pitch/roll) gives you ground-plane geometry, derotation of optical flow, and stable sectoring when the head or torso tilts. Full VIO/SLAM is a phase-2 feature (obstacle memory, route tracking), not the foundation.

**Recommended build:** Raspberry Pi 5 (8 GB) + Luxonis OAK-D Pro (active IR stereo, onboard IMU, onboard neural inference for YOLO), plus a small ultrasonic sensor for glass, plus an IMU-driven ground-plane module and a haptic/audio output stack. Details in section 7.

---

## 1. What the application actually needs

A blind pedestrian's device must be judged on different criteria than a robotics demo:

| Requirement | Why it matters |
|---|---|
| **Metric range, 0.3-5 m, forward cone** | Warnings are about "stop in 1.5 m", not relative depth ordering |
| **Class-agnostic detection** | The thing that hurts you is often not in COCO |
| **Head-height and drop-off hazards** | Canes miss overhangs; stairs-down and curbs are the injury cases |
| **Works on textureless / transparent / dark / sunlit scenes** | Walls, glass, night, direct sun are normal conditions |
| **End-to-end latency < ~150 ms** (capture to haptic pulse) | Walking speed ~1.4 m/s: 100 ms is ~14 cm |
| **Low false-alert rate** | Alert fatigue makes users switch the device off; it is the dominant real-world failure |
| **Hours of battery, low heat, wearable mass** | Chest/head mounted; Pi 5 needs a proper cooler |
| **Complement, not replace, the cane/guide dog** | Safety, liability and user trust |

---

## 2. Is MiDaS to VIO a good decision? (Question 1)

### What VIO gives you
- 6-DoF pose at IMU rate (100-400 Hz) with low latency: ego-motion, orientation, short-term trajectory.
- Sparse 3D landmarks (tens to hundreds of points) as a by-product.
- Gravity-aligned frame.

### What VIO does not give you
- **Dense depth.** Landmarks sit on textured corners. A blank wall, a glass door, a dark doorway or a smooth pole produce few or no features, so VIO is blind exactly where you need it.
- **Obstacle awareness for moving things.** VIO assumes a static world. People and cars are outliers it rejects.
- **Absolute scale from a monocular camera alone.** Scale comes from IMU double-integration, which needs motion excitation. Standing still or walking smoothly in a line leaves scale poorly observable and it drifts. This is a well-known weakness of monocular VIO.
- **Robustness for a head/chest-worn camera.** Walking gives violent rotation and vibration: rolling-shutter distortion, motion blur, tracking loss. Global-shutter cameras and good IMU-camera time sync are mandatory.
- **Low compute.** VINS-Mono, OpenVINS, Basalt, ORB-SLAM3 (mono-inertial) typically occupy 1-3 Pi 5 cores at reduced resolution. Cheaper than a depth network, but not free, and it competes with YOLO for the CPU.

### Verdict
VIO is a *state estimator*, not a *perception* module. Swapping MiDaS for it removes your only source of depth and replaces it with nothing that answers "how far is that thing?". Keep VIO as an optional later module (section 6, phase 4). What you *do* want from the inertial side now is the cheap part: an orientation filter (Madgwick/Mahony/complementary) on a 6-axis IMU, which costs essentially no CPU.

### Where your instinct is right
MiDaS (and monocular networks in general) was a poor fit. But the reason is the output semantics and error behaviour, not just compute. Replace it with a *measured* depth source.

---

## 3. How YOLO, depth and the IMU fit together (Question 2)

Yes, you still need a depth/range component, and it is the most important one. The integration pattern:

```
              +--------------------------- REFLEX LAYER (30-60 Hz, no NN) ---------------------------+
 Stereo depth |  gravity-align (IMU) -> remove ground plane -> sector min-distance (5%ile)           |--> haptics
 / ToF zones  |  drop-off check (ground disappears) -> head-height band -> temporal vote (2 of 3)    |    (+ urgent earcons)
              +---------------------------------------------------------------------------------------+
 RGB frame -> YOLO (10-15 Hz) -> boxes -> look up depth inside box (median of central pixels)
              -> fuse with reflex sectors -> semantic message "person, 2 m, ahead-left"                --> speech
              +--------------------------- SEMANTIC LAYER (10-15 Hz) ----------------------------------+
```

Key integration rules:
- **Association by projection:** with a depth-registered RGB stream (OAK/RealSense can align depth to RGB in hardware), take the *median depth over the central 30-50% of each YOLO box*, not the mean, to avoid background bleed. Track boxes across frames (ByteTrack-style, cheap) and smooth distance with a small Kalman filter. You also get approach speed, which feeds time-to-contact.
- **Reflex layer is authoritative for "stop/avoid".** YOLO adds *what* and refines wording. If the reflex layer sees something at 1 m and YOLO sees nothing, you still warn ("obstacle ahead").
- **Prioritise by risk, not by class:** distance/closing speed in the walking corridor first, then semantic value (door, stairs, crosswalk, person), then everything else suppressed.

---

## 4. Alternatives to MiDaS for monocular depth (Question 3)

If you want a camera-only fallback or an extra cue, ranked for your use:

| Model | Output | Size / cost on Pi-class | Verdict |
|---|---|---|---|
| MiDaS v2.1 small / v3 small | relative inverse depth | ~15-25M params; several fps on Pi 5 CPU at low res | What you have; no metric scale |
| **Depth Anything V2 Small** | relative depth (metric-finetuned variants exist) | ~25M params; 1-5 fps CPU at ~252-518 px; far better than MiDaS in quality | Best quality/size monocular option. Only worth it with an accelerator or as a slow background cue |
| FastDepth (MIT) / similar mobile nets | indoor depth, trained on NYU | very light | Fast, but indoor-trained and generalises poorly outdoors |
| Metric3D / UniDepth / ZoeDepth / Depth Pro | metric | heavy | Not realistic on Pi 5 in real time |
| Self-supervised mono (Monodepth2, Lite-Mono) | scale-ambiguous | light | Scale again |

Practical position: **monocular depth is a nice-to-have semantic-ish cue ("big open space vs closed wall"), not a range sensor.** If you keep one, run Depth Anything V2 Small at low rate on an accelerator and never put it in the warning path.

---

## 5. All the approaches compared (Questions 4-6)

Estimates for a Pi 5 unless noted. "Pi CPU" = cores consumed on the Pi itself.

| Approach | Pi CPU | Latency | Metric accuracy | Extra hardware | Fails on |
|---|---|---|---|---|---|
| **MiDaS / DA-V2 on CPU** | 2-4 cores | 150-800 ms | Poor (no scale); ~10-20%+ error even with metric fine-tunes, worse out of domain | none | scale drift, novel scenes, safety use |
| Mono VIO (VINS/OpenVINS/ORB-SLAM3) | 1-3 cores | 20-60 ms pose | Pose good; **no dense depth** | global-shutter cam + IMU | texture-less, fast rotation, still camera |
| Passive stereo, SGBM on CPU | 1-3 cores at 320x240 | 30-80 ms | ~1-3% of range at good texture, decent | 2 synced global-shutter cams, calibration | blank walls, glass, night |
| **Active IR stereo with onboard ASIC (OAK-D Pro, RealSense D435i/D455)** | **<0.3 core** (USB) | **~30-50 ms** | ~1-3% at 1-3 m, degrading ~quadratically with range; usable 0.3-6 m indoors | the sensor (~$250-350) | direct sun on IR dots (falls back to passive), glass, thin black objects |
| **Multizone ToF (VL53L5CX/L8CX 8x8)** | ~0 (I2C) | **15-60 ms, up to 60 Hz** | ~±5% / few cm to 4 m | ~$15-25 each | glass/mirrors partly, strong sunlight outdoors, coarse 8x8 |
| Solid-state LiDAR / 2D LiDAR | low | 10-50 ms | cm-level | $100-500+, power | glass, sun for some, cost |
| Ultrasonic (JSN-SR04T etc.) | ~0 | 20-60 ms | ±1-2 cm, wide cone | ~$5 | soft/angled surfaces, wide beam, but **detects glass** |
| mmWave radar | low | 20-50 ms | good range, poor angular | $30-100 | clutter, low resolution |
| Geometric ground-plane + IMU (box foot-point) | ~0 | 0 (rides on YOLO) | ~5-15% at 2-5 m if camera height and pitch are right | IMU | objects not on the ground, slopes, stairs |
| Size-prior distance (known object height) | ~0 | 0 | ~15-25% | none | wrong class size, partial occlusion |
| Optical flow / looming (time-to-contact) | 0.3-1 core (LK sparse, derotated with gyro) | 10-30 ms | gives TTC, not meters | IMU | featureless surfaces, rotation if not compensated |
| Full SLAM | 2-4 cores | 30-100 ms | map + pose | camera + IMU | same as VIO plus loop-closure cost |

### Notes on the specific families you asked about
- **Stereo.** The single most useful technique here. Hardware stereo (OAK-D Pro / RealSense) removes the compute problem. The active IR dot projector fixes blank walls, and the IR flood illuminator helps in the dark. Passive stereo on two Pi cameras works as a budget path: the Pi 5 has two CSI ports, but you must write calibration, sync and the matcher, and blank walls will fail.
- **Optical flow.** Very cheap, and it measures what you actually care about: *time to contact* (tau = 1 / divergence), which needs no depth or scale. Derotate with the gyro so head turns do not look like approach. Use it as a redundant warning channel and to catch moving objects (cyclists, doors swinging).
- **Geometric depth.** With the IMU pitch and a known mounting height, a ground-contact point at image row v is at distance roughly `Z = f * h / (v - v_horizon)`. Free, instant, decent for people and parked objects. Errors grow fast with range; use it as a cross-check on stereo and as the fallback if the depth sensor drops frames.
- **SLAM / VIO.** Valuable for persistence (remembering that the pole was there when the user turns), route recording, and indoor way-finding. Not needed for the first working device.
- **Lightweight NN on an accelerator.** A Hailo-8L (13 TOPS, Pi 5 AI Kit) or Hailo-8 (26 TOPS) runs YOLOv8s/n at well over 30 fps with the Pi CPU nearly free. This is the right way to run YOLO if you do not use OAK's onboard VPU. Pi 5 CPU alone runs YOLOv8n at roughly 8-12 fps at 640 px or 20-30 fps at 320 px (ncnn/ONNX); fine for a prototype, tight for a product.

---

## 6. Better overall architectures (Question 4)

**A. Recommended: "measure, don't guess" (active stereo + onboard inference)**
Pi 5 + OAK-D Pro (stereo + RGB + IMU + dot projector + onboard YOLO) + ultrasonic. Pi is the orchestrator, audio and haptic controller. Lowest latency, lowest Pi load, fewest custom algorithms to get wrong.

**B. DIY / own the stack**
Pi 5 + Hailo-8L + 2x global-shutter cameras (OV9281, hardware sync) + 2-4x VL53L8CX + 6-axis IMU. Cheaper at volume and lighter, but you own stereo calibration, sync, SGBM tuning and failure handling. Expect several extra months.

**C. Budget prototype**
Pi 5 + one Pi camera + VL53L8CX (8x8) + IMU + ultrasonic, YOLOv8n at 320 px on CPU. Good for validating feedback design with users early. Coarse depth, no dense obstacle map.

**D. Worth knowing (outside your constraint): a modern smartphone.** iPhone Pro (LiDAR + ARKit VIO + Neural Engine) or a recent Android with ToF already delivers dense metric depth, VIO and on-device detection in a pocketable, battery-managed device, and Apple's own accessibility "detection mode" proves the concept. If the goal is a *product* rather than a research device, evaluate the phone as the compute/sensing platform with a haptic wearable as the output. You chose the Pi, so I assumed it throughout, but you should consciously rule this out.

Not recommended: any camera-only monocular pipeline as the primary safety sensor.

---

## 7. Recommended end-to-end design (Question 7)

### Hardware
| Part | Choice | Note |
|---|---|---|
| Compute | **Raspberry Pi 5, 8 GB** | 4 GB suffices if inference is offloaded; 8 GB for headroom. Active cooler required. 5 V / 5 A supply, ~8-12 W peak total system |
| Depth + RGB + IMU + NN | **Luxonis OAK-D Pro** (or RealSense D435i/D455) | USB3 to Pi 5. The OAK-D Lite has no IMU: avoid it unless you add one. Run stereo at 400P/60 fps or 800P/30 fps |
| Glass / close range | Ultrasonic (waterproof JSN-SR04T type) pointing forward | Cheap redundancy; catches glass and the area under the stereo minimum range |
| Orientation | Use the OAK's IMU, or an external BNO085/ICM-42688 | Orientation filter on the Pi or onboard |
| Haptics | 3-5 coin/LRA motors on a belt/chest strap (left, centre, right, + up for head-height) driven by a haptic driver (DRV2605L) | LRA gives ~10 ms response vs ERM ~30-50 ms |
| Audio | Bone-conduction headset (keeps ears open) | Never occlude environmental sound |
| Power | 20,000 mAh USB-C PD bank | rough runtime 5-8 h |
| Mount | Chest-mounted camera, ~1.2-1.4 m height | Far more stable than head mounting; head mounting gives intuitive scanning but extreme rotation rates |

### Software structure (separate processes, shared memory or ZeroMQ, all timestamped)
1. **Sensor process:** DepthAI pipeline: stereo depth (with spatial/temporal/speckle filters on-device), RGB aligned to depth, YOLO on the VPU, IMU packets. Hardware timestamps for everything.
2. **Reflex process (target 30-60 Hz, <10 ms CPU):**
   - Rotate the depth point cloud into gravity-aligned frame with IMU pitch/roll.
   - RANSAC (or simply known-height) ground plane; remove ground; check for **drop-offs** (ground disappears or falls away) and **stairs-up** (ground rises).
   - Split corridor ahead (~1 m wide) into head / torso / foot height bands and left / centre / right sectors; take a low percentile (5%) of distance per cell.
   - Temporal vote (e.g. 2 of last 3 frames) + hysteresis between alert levels.
   - Optional: sparse LK flow, gyro-derotated, for time-to-contact on the same channel.
3. **Semantic process (10-15 Hz):** YOLO detections, tracking, depth-in-box, geometric and size-prior cross-checks, "what/where/how far" message generation, scene-change gating (do not repeat unchanged information).
4. **Arbiter:** priority queue: *haptic/earcon for reflex alerts always preempt speech*. Speech is rate-limited, interruptible, and states direction and distance in the user's chosen unit.
5. **Output:** haptic mapping (intensity or pulse rate increases as distance falls; location = which motor); spatialised stereo earcons for urgent events; local TTS (espeak-ng for lowest latency, Piper for naturalness) with a **pre-rendered phrase cache** for the common sentences.

### Latency budget (target ~100-150 ms to haptic)
| Stage | Budget |
|---|---|
| Sensor exposure + readout + stereo + transfer | 30-50 ms |
| Reflex compute | 5-10 ms |
| Temporal vote | 33-66 ms (1-2 frames) |
| Haptic driver response | 10-20 ms |
| **Reflex path total** | **~90-130 ms** |
| YOLO + fusion + TTS start (semantic path) | 150-400 ms. Acceptable because speech is informative, not the emergency channel |

Reduce latency by lowering the vote window for very close hits (<1 m can fire on one frame), using 60 fps stereo, and keeping the reflex path free of Python GC pauses (NumPy on small arrays, or a C++/Numba kernel).

### Alert design (decides whether the device is usable)
- Only warn inside the user's *walking corridor*, not the whole FOV.
- Tiered: awareness (>2.5 m, speech only on request or on new semantic object), caution (1.5-2.5 m, slow pulse), danger (<1.5 m, fast pulse, earcon).
- Speed-aware thresholds if you add motion estimates (VIO or step cadence later).
- Suppress persistent known objects ("the wall on your left") after one mention.
- Provide a "quiet / navigation / explore" mode switch.

---

## 8. Where VIO and SLAM do belong (roadmap)

| Phase | Goal | Content |
|---|---|---|
| 0 (1-2 wks) | Baseline & data | Benchmark the sections-9 items; record walking datasets with ground-truth ranges; define metrics |
| 1 (4-6 wks) | Reflex layer | Stereo + IMU ground-plane + sector logic + haptics; no YOLO yet. Test on cane users |
| 2 (3-4 wks) | Semantic layer | YOLO on device, depth-in-box, speech, arbiter |
| 3 (ongoing) | User tuning | Alert thresholds, haptic encodings, false-alert reduction, field tests with O&M instructors |
| 4 (optional) | Persistence & routing | Stereo-inertial odometry (Basalt/OpenVINS/RTAB-Map on the Pi, or the OAK's own pipeline), short-term obstacle memory, indoor route record/replay, GPS + OSM for outdoor turn-by-turn |

---

## 9. What to measure first (decisive benchmarks)

1. **Glass-to-haptic latency** end-to-end with an LED + photodiode or high-speed camera. This is the number that matters, not model fps.
2. **Depth error vs ground truth** at 0.5, 1, 2, 3, 5 m across: white wall, glass door, black clothing, pole, foliage, outdoor sun, dim corridor.
3. **Hazard recall and false alerts per minute** on a recorded walking route (stairs down, curb, low sign, open door, person approaching, cyclist).
4. **Pi 5 load and temperature** for 30 minutes under full pipeline; battery runtime.
5. **YOLO class coverage:** list what is missed in your route data; this quantifies why the reflex layer is mandatory.
6. **User trials** with blind participants and orientation-and-mobility instructors. Involve them from phase 1, not at the end.

---

## 10. Risks and open decisions

- **Safety claim:** position as a *supplementary* aid. Define failure behaviour (sensor drop gives an audible/haptic "sensor lost" state, never silence).
- **Outdoor sunlight** can degrade IR-projector stereo and ToF; passive stereo fallback and ultrasonic redundancy mitigate this. Validate on bright days early.
- **Transparent and reflective surfaces** are unsolved by any single sensor. Redundancy (stereo + ultrasonic) is the answer.
- **Regulatory and liability** review before any non-research deployment.
- Decisions for you: OAK-D Pro vs RealSense (OAK has onboard inference and easier Pi integration; RealSense has a mature SDK and wider FOV on D455), chest vs head mount, and whether the phone-platform alternative (6.D) should be ruled out explicitly.


123123123123
