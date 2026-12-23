import math

import numpy as np
import pytest

import visionaid  # noqa: F401
import mujoco

from visionaid.bus.clock import SimClock
from visionaid.bus.inproc import InProcBus
from visionaid.config.loader import load_config
from visionaid.contracts import topics
from visionaid.sim.gt_node import GroundTruthNode
from visionaid.sim.ground_truth import GroundTruth
from visionaid.sim.scene_builder import SCENARIO_DIR, SURFACE_CLASSES, build_scene, load_scenario
from visionaid.sim.trajectory import WalkTrajectory
from visionaid.sim.world import SimWorld

NO_GAIT = {"gait": {"bounce_amp": 0, "sway_amp": 0, "pitch_amp_deg": 0, "roll_amp_deg": 0, "yaw_amp_deg": 0}}
SPEED = 1.2


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def cfg0(cfg):
    return cfg.with_overrides(NO_GAIT)


def rig_x(w):
    return float(w.data.mocap_pos[w.rig_mocap][0])


def hazard(gt, name):
    return {h.name: h for h in gt.hazards()}[name]


def can_render():
    try:
        w = SimWorld("clear", load_config())
        w.render_rgb()
        w.close()
        return True
    except Exception:
        return False


needs_gl = pytest.mark.skipif(not can_render(), reason="no OpenGL context (use a desktop session or xvfb-run)")


# ------------------------------------------------------------------- scenes
@pytest.mark.parametrize("path", sorted(SCENARIO_DIR.glob("*.yaml")), ids=lambda p: p.stem)
def test_every_scenario_compiles(path, cfg):
    b = build_scene(load_scenario(path.stem), cfg)
    m = mujoco.MjModel.from_xml_string(b.xml)
    assert m.ncam == 3 and m.nmocap >= 1
    assert "end_wall" in b.meta["hazards"]


# --------------------------------------------------------------- trajectory
def test_straight_path_without_gait(cfg0):
    tr = WalkTrajectory(cfg0, (1.0, 0.0), 0.0, 1.2)
    pos, quat, vel = tr.pose(2.0)
    assert pos == pytest.approx([1.0 + 2.4, 0.0, cfg0.get("body.camera_height")])
    assert vel == pytest.approx([1.2, 0, 0])
    assert quat == pytest.approx([1, 0, 0, 0])


def test_gait_is_bounded_and_velocity_is_consistent(cfg):
    tr = WalkTrajectory(cfg, (0, 0), 0.0, 1.2, seed=3)
    g = cfg.section("gait")
    ts = np.linspace(0, 5, 2001)
    z = np.array([tr.position(t)[2] for t in ts]) - cfg.get("body.camera_height")
    assert abs(z).max() <= g["bounce_amp"] + 1e-9 and abs(z).max() > 0.9 * g["bounce_amp"]
    for t in (0.3, 1.7, 4.2):                       # analytic velocity == numerical derivative
        h = 1e-5
        num = (tr.position(t + h) - tr.position(t - h)) / (2 * h)
        assert tr.velocity(t) == pytest.approx(num, abs=1e-6)
    eul = np.array([tr.euler(t) for t in ts])
    assert abs(eul[:, 1]).max() <= math.radians(g["pitch_amp_deg"]) + 1e-9
    assert abs(eul[:, 2]).max() <= math.radians(g["roll_amp_deg"]) + 1e-9
    assert tr.path_heading(3.0) == 0.0
    q = tr.quat_wxyz(1.0)
    assert np.linalg.norm(q) == pytest.approx(1.0)
    assert np.linalg.norm(tr.angular_velocity_body(1.0)) > 0


def test_same_seed_same_walk(cfg):
    a = WalkTrajectory(cfg, seed=5).pose(1.3)
    b = WalkTrajectory(cfg, seed=5).pose(1.3)
    c = WalkTrajectory(cfg, seed=6).pose(1.3)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not np.array_equal(a[0], c[0])


# ----------------------------------------------- hazards vs hand calculation
def test_pole_distance_matches_hand_calculation(cfg0):
    w = SimWorld("pole", cfg0)
    gt = GroundTruth(w)
    for t in (0.0, 2.0, 4.0):
        w.advance_to(t)
        h = hazard(gt, "pole_0")
        assert h.kind == "obstacle"
        assert h.distance == pytest.approx(6.0 - 0.04 - rig_x(w), abs=0.005)       # near face of the pole
        assert h.lateral == pytest.approx(0.1, abs=0.04)
        assert h.ttc == pytest.approx(h.distance / SPEED, rel=1e-3)


def test_curb_is_step_up_at_its_face(cfg0):
    w = SimWorld("curb", cfg0)
    gt = GroundTruth(w)
    w.advance_to(2.5)
    h = hazard(gt, "curb_0")
    assert h.kind == "step_up"
    assert h.distance == pytest.approx(6.0 - rig_x(w), abs=0.005)


def test_stairs_down_edge_distance(cfg0):
    w = SimWorld("stairs_down", cfg0)
    gt = GroundTruth(w)
    w.advance_to(0.0)
    assert "stairs_0" not in {h.name for h in gt.hazards()}        # beyond the 4 m drop-off lookahead
    for t in (2.0, 3.5):
        w.advance_to(t)
        h = hazard(gt, "stairs_0")
        assert h.kind == "dropoff"
        assert h.distance == pytest.approx(6.0 - rig_x(w), abs=0.01)


def test_low_branch_is_overhead(cfg0):
    w = SimWorld("low_branch", cfg0)
    gt = GroundTruth(w)
    w.advance_to(2.0)
    h = hazard(gt, "branch_0")
    assert h.kind == "overhead"
    assert h.distance == pytest.approx(6.0 - 0.04 - rig_x(w), abs=0.005)


def test_approaching_person_closing_speed_and_ttc(cfg0):
    w = SimWorld("approaching_person", cfg0)
    gt = GroundTruth(w)
    w.advance_to(0.0)
    assert "person_0" not in {h.name for h in gt.hazards()}         # 9.8 m away: beyond the 8 m cutoff
    for t in (2.0, 3.0):
        w.advance_to(t)
        h = hazard(gt, "person_0")
        assert h.kind == "moving"
        assert h.distance == pytest.approx((10.0 - 1.0 * t) - 0.2 - rig_x(w), abs=0.005)
        assert h.ttc == pytest.approx(h.distance / (SPEED + 1.0), rel=1e-3)


def test_glass_door_counts_as_obstacle(cfg0):
    w = SimWorld("glass_door", cfg0)
    gt = GroundTruth(w)
    w.advance_to(2.0)
    h = hazard(gt, "glass_0")
    assert h.distance == pytest.approx(7.0 - 0.01 - rig_x(w), abs=0.005)


def test_cabinet_door_enters_lane_only_after_opening(cfg0):
    w = SimWorld("cabinet_door", cfg0)
    gt = GroundTruth(w)
    w.advance_to(0.0)
    assert "cabinet_0" not in {h.name for h in gt.hazards()}       # closed, flush with the wall
    w.advance_to(3.8)
    h = hazard(gt, "cabinet_0")
    assert h.distance == pytest.approx(5.0 - 0.015 - rig_x(w), abs=0.01)
    assert h.lateral < -0.3                                         # on the right side of the lane


def test_clear_scenario_only_sees_end_wall(cfg0):
    w = SimWorld("clear", cfg0.with_overrides({"ground_truth": {"hazard_cutoff": 20.0}}))
    gt = GroundTruth(w)
    w.advance_to(1.0)
    hz = gt.hazards()
    assert [h.name for h in hz] == ["end_wall"]
    assert hz[0].distance == pytest.approx(16.0 - 0.05 - rig_x(w), abs=0.005)


def test_hazards_beyond_cutoff_are_not_reported(cfg0):
    w = SimWorld("clear", cfg0)                                    # end wall is 14.8 m away, cutoff is 8 m
    w.advance_to(1.0)
    assert GroundTruth(w).hazards() == []


def test_lane_ignores_objects_outside_it(cfg0):
    scn = load_scenario("pole")
    scn["hazards"][0]["y"] = 0.8                                   # outside the +-0.45 m lane
    w = SimWorld(scn, cfg0)
    w.advance_to(1.0)
    assert "pole_0" not in {h.name for h in GroundTruth(w).hazards()}


def test_collision_distance_to_pole(cfg0):
    w = SimWorld("pole", cfg0)
    gt = GroundTruth(w)
    w.advance_to(4.0)                                               # rig at x = 4.8
    d = gt.collision_distances()["pole_0"]
    axis_gap = math.hypot(6.0 - rig_x(w), 0.1)
    assert d == pytest.approx(axis_gap - 0.25 - 0.04, abs=0.01)
    w.advance_to(4.6)
    assert gt.collision_distances()["pole_0"] < d


# -------------------------------------------------------- ground-truth depth
def _pixel_rays(w, step=6):
    K = w.intrinsics
    pos, R = w.camera_pose()
    us = np.arange(0, K["width"], step)
    vs = np.arange(0, K["height"], step)
    uu, vv = np.meshgrid(us, vs)
    dc = np.stack([(uu - K["cx"]) / K["fx"], -(vv - K["cy"]) / K["fy"], -np.ones_like(uu, float)], -1)
    return uu, vv, pos, dc @ R.T


@needs_gl
@pytest.mark.parametrize("scenario,t", [("pole", 2.0), ("stairs_down", 3.0), ("glass_door", 4.0),
                                         ("low_branch", 3.0), ("curb", 3.0), ("approaching_person", 2.0)])
def test_rendered_depth_agrees_with_ray_casting(scenario, t, cfg):
    w = SimWorld(scenario, cfg)
    gt = GroundTruth(w)
    w.advance_to(t)
    depth = gt.depth_msg().depth
    uu, vv, pos, dirs = _pixel_rays(w)
    bad = total = 0
    worst = 0.0
    for u, v, d in zip(uu.ravel(), vv.ravel(), dirs.reshape(-1, 3)):
        n = np.linalg.norm(d)
        gid = np.zeros(1, np.int32)
        s = mujoco.mj_ray(w.model, w.data, pos, d / n, None, 1, w.rig_body, gid)
        expected = s / n if s >= 0 else np.nan                       # ray param -> z-depth
        expected = expected if expected < gt.depth_cutoff else np.nan
        got = depth[v, u]
        if np.isnan(expected) and np.isnan(got):
            continue
        total += 1
        if np.isnan(expected) or np.isnan(got) or abs(got - expected) > 0.02 + 0.01 * expected:
            bad += 1
        else:
            worst = max(worst, abs(got - expected))
    assert total > 500
    assert bad / total < 0.02, f"{bad}/{total} pixels disagree"     # silhouette pixels may differ by one pixel
    w.close()


@needs_gl
def test_floor_depth_matches_analytic_plane(cfg0):
    """Floor z-depth vs the closed-form plane. The renderer's pixel sampling is within
    half a pixel of the ideal pinhole model, so the check is: the render lies inside the
    analytic values at v-0.5 .. v+0.5 (floor depth changes fast near the horizon)."""
    w = SimWorld("clear", cfg0)
    gt = GroundTruth(w)
    w.advance_to(1.0)
    m = gt.depth_msg()
    K = w.intrinsics
    pos, R = w.camera_pose()
    uu, vv, _, _ = _pixel_rays(w, step=4)

    def analytic(u, v):
        dc = np.stack([(u - K["cx"]) / K["fx"], -(v - K["cy"]) / K["fy"], -np.ones_like(u, float)], -1)
        dz = (dc @ R.T)[..., 2]
        return np.where(dz < -1e-6, pos[2] / np.maximum(-dz, 1e-6), np.nan)     # |z_c| = 1 -> z-depth

    a0, a1 = analytic(uu, vv - 0.5), analytic(uu, vv + 0.5)
    mid = analytic(uu, vv)
    got = m.depth[vv, uu]
    sel = (m.labels[vv, uu] == SURFACE_CLASSES["floor"]) & np.isfinite(got) & (mid < 6.0)
    assert sel.sum() > 1000
    inside = (got >= np.minimum(a0, a1) - 0.01) & (got <= np.maximum(a0, a1) + 0.01)
    assert inside[sel].mean() > 0.99
    rel = np.abs(got[sel] - mid[sel]) / mid[sel]
    assert np.median(rel) < 0.005                                   # typical error well under 0.5 %
    w.close()


@needs_gl
def test_label_classes_in_image(cfg0):
    w = SimWorld("pole", cfg0)
    gt = GroundTruth(w)
    w.advance_to(3.0)
    m = gt.depth_msg()
    present = set(np.unique(m.labels))
    assert {SURFACE_CLASSES["floor"], SURFACE_CLASSES["wall_textured"], SURFACE_CLASSES["pole"]} <= present
    assert m.labels[-1, m.labels.shape[1] // 2] == SURFACE_CLASSES["floor"]    # bottom centre looks at the floor
    w.close()


@needs_gl
def test_sensor_rig_is_not_in_its_own_depth(cfg0):
    w = SimWorld("clear", cfg0)
    d = GroundTruth(w).depth_msg().depth
    assert np.nanmin(d) > 1.0                                       # nothing within a metre in an empty corridor
    w.close()


# ------------------------------------------------------------ bus publishing
@needs_gl
def test_ground_truth_node_publishes_at_configured_rates(cfg0):
    clock = SimClock()
    bus = InProcBus(clock)
    w = SimWorld("pole", cfg0)
    got = {topics.GT_POSE: [], topics.GT_HAZARDS: [], topics.GT_DEPTH: []}
    for tp in got:
        bus.subscribe(tp, got[tp].append)
    GroundTruthNode(bus, w, GroundTruth(w)).start(t_end=0.5)
    clock.run_until(0.6)
    assert len(got[topics.GT_POSE]) == 51                           # 100 Hz, t = 0 .. 0.5
    assert len(got[topics.GT_HAZARDS]) == 16 and len(got[topics.GT_DEPTH]) == 16   # 30 Hz
    t = [m.t_capture for m in got[topics.GT_POSE]]
    assert t == sorted(t) and t[-1] == pytest.approx(0.5)
    h0 = got[topics.GT_HAZARDS][0].hazards[0]
    assert h0.name == "pole_0" and h0.distance == pytest.approx(6.0 - 0.04, abs=0.01)
    assert got[topics.GT_DEPTH][0].depth.shape == (200, 320)
    w.close()


def test_pose_and_hazards_publish_without_gl(cfg0):
    clock = SimClock()
    bus = InProcBus(clock)
    w = SimWorld("curb", cfg0)
    poses, haz = [], []
    bus.subscribe(topics.GT_POSE, poses.append)
    bus.subscribe(topics.GT_HAZARDS, haz.append)
    GroundTruthNode(bus, w, GroundTruth(w)).start(t_end=1.0, only={"pose", "hazards"})
    clock.run_until(1.1)
    assert len(poses) == 101 and len(haz) == 31
    assert poses[-1].position[0] == pytest.approx(1.2, abs=1e-6)
    assert poses[-1].velocity == pytest.approx([1.2, 0, 0])


# --------------------------------------------------------------- xml export
def test_exported_xml_loads_directly_in_mujoco(tmp_path, cfg):
    from visionaid.sim.scene_builder import export_scene_xml
    for name in ("pole", "stairs_down", "cabinet_door", "approaching_person"):
        scn = load_scenario(name)
        path = export_scene_xml(scn, cfg, tmp_path / f"{name}.xml")
        m = mujoco.MjModel.from_xml_path(str(path))                 # standalone: no Python needed
        ref = mujoco.MjModel.from_xml_string(build_scene(scn, cfg).xml)
        assert (m.ngeom, m.nbody, m.njnt, m.ncam, m.nmocap) == (ref.ngeom, ref.nbody, ref.njnt, ref.ncam, ref.nmocap)
        text = path.read_text()
        assert text.startswith("<!--") and "hazard" in text
