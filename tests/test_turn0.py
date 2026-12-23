import numpy as np
import pytest

from visionaid.bus.clock import SimClock
from visionaid.bus.inproc import InProcBus
from visionaid.bus.recorder import Recorder, Replayer
from visionaid.config.loader import load_config
from visionaid.contracts import topics
from visionaid.contracts.messages import (
    DetectionBox, DepthImage, ImuSample, ObjectList, ObjectReport, StereoFrame,
    TofFrame, msgs_equal,
)
from visionaid.pipeline.node import Node
from visionaid.plugins.detector.base import Detector, DetectorNode
from visionaid.plugins.detector.null import NullDetector


def make_bus(latency=None):
    clock = SimClock()
    return clock, InProcBus(clock, latency=latency)


def imu(t, v=0.0):
    return ImuSample(t_capture=t, gyro=np.array([v, 0, 0.0]), accel=np.array([0, 0, 9.81]))


# ----------------------------------------------------------- pub / sub basics
def test_publish_subscribe_and_stamping():
    clock, bus = make_bus()
    got = []
    bus.subscribe(topics.SENSOR_IMU, got.append)
    for i in range(3):
        bus.publish(topics.SENSOR_IMU, imu(0.0))
    bus.drain()
    assert [m.seq for m in got] == [0, 1, 2]


def test_t_capture_defaults_to_publish_time():
    clock, bus = make_bus()
    got = []
    bus.subscribe(topics.SENSOR_US, got.append)
    clock.run_until(1.5)
    from visionaid.contracts.messages import UltrasonicReading
    bus.publish(topics.SENSOR_US, UltrasonicReading(range_m=2.0))
    bus.drain()
    assert got[0].t_capture == pytest.approx(1.5)


def test_type_and_topic_checks():
    _, bus = make_bus()
    with pytest.raises(TypeError):
        bus.publish(topics.SENSOR_IMU, TofFrame(ranges=np.zeros((8, 8))))
    with pytest.raises(KeyError):
        bus.publish("nope/topic", imu(0))
    with pytest.raises(KeyError):
        bus.subscribe("nope/topic", lambda m: None)


# ------------------------------------------------------------------- latency
def test_latency_delivers_at_simulated_time():
    clock, bus = make_bus(latency={topics.DEPTH_STEREO: 0.030})
    times = []
    bus.subscribe(topics.DEPTH_STEREO, lambda m: times.append(clock.now()))
    bus.subscribe(topics.SENSOR_IMU, lambda m: times.append(("imu", clock.now())))
    d = DepthImage(depth=np.ones((2, 2), np.float32), fx=1, fy=1, cx=1, cy=1, source="stereo")
    bus.publish(topics.DEPTH_STEREO, d)            # topic latency 30 ms
    bus.publish(topics.SENSOR_IMU, imu(0.0))       # zero latency
    clock.run_until(0.010)
    assert times == [("imu", 0.0)]                  # depth not yet delivered
    clock.run_until(0.050)
    assert times[1] == pytest.approx(0.030)


def test_per_publish_latency_override_and_ordering():
    clock, bus = make_bus()
    order = []
    bus.subscribe(topics.SENSOR_IMU, lambda m: order.append(m.t_capture))
    bus.publish(topics.SENSOR_IMU, imu(2.0), latency=0.02)
    bus.publish(topics.SENSOR_IMU, imu(1.0), latency=0.01)
    bus.publish(topics.SENSOR_IMU, imu(3.0), latency=0.01)   # same time as previous: FIFO
    clock.run_until(1.0)
    assert order == [1.0, 3.0, 2.0]


def test_cannot_schedule_in_the_past():
    clock = SimClock()
    clock.run_until(1.0)
    with pytest.raises(ValueError):
        clock.schedule(0.5, lambda: None)


# --------------------------------------------------------- record and replay
def test_recorded_log_replays_identically(tmp_path):
    clock, bus = make_bus(latency={topics.SENSOR_TOF: 0.02})
    log = tmp_path / "run.log"
    original = []
    bus.subscribe("*", lambda tp, m: original.append((clock.now(), tp, m)))
    rng = np.random.default_rng(0)
    with Recorder(bus, str(log)) as rec:
        for i in range(20):
            clock.run_until(i * 0.01)
            bus.publish(topics.SENSOR_IMU, imu(clock.now(), rng.normal()))
            if i % 5 == 0:
                bus.publish(topics.SENSOR_TOF, TofFrame(t_capture=clock.now(), ranges=rng.uniform(0.5, 4, (8, 8))))
        clock.run_until(1.0)
        assert rec.count == len(original) == 24

    clock2, bus2 = make_bus()
    replayed = []
    bus2.subscribe("*", lambda tp, m: replayed.append((clock2.now(), tp, m)))
    rp = Replayer(str(log))
    assert rp.schedule(bus2) == 24
    clock2.run_until(rp.end_time + 1.0)
    assert len(replayed) == len(original)
    for (t1, tp1, m1), (t2, tp2, m2) in zip(original, replayed):
        assert tp1 == tp2 and t1 == pytest.approx(t2)
        assert m1.seq == m2.seq
        assert msgs_equal(m1, m2)


def test_replay_topic_filter(tmp_path):
    clock, bus = make_bus()
    log = tmp_path / "run.log"
    with Recorder(bus, str(log), topics=[topics.SENSOR_IMU]):
        bus.publish(topics.SENSOR_IMU, imu(0.0))
        bus.publish(topics.SENSOR_TOF, TofFrame(ranges=np.zeros((8, 8))))
        bus.drain()
    assert Replayer(str(log)).schedule(make_bus()[1]) == 1


# ----------------------------------------------------------- detector plug-in
class Consumer(Node):
    """Stand-in for the core (arbiter): only reads scene/objects."""

    def __init__(self, bus):
        super().__init__(bus)
        self.seen = []
        self.subscribe(topics.SCENE_OBJECTS, lambda m: self.seen.append(m))


class FakeDetector(Detector):
    def detect(self, frame):
        return [DetectionBox(class_name="person", confidence=0.9, bbox_px=(1, 2, 3, 4))]


def _frame():
    return StereoFrame(left=np.zeros((4, 4), np.uint8), right=np.zeros((4, 4), np.uint8))


def _objects(bus):
    r = ObjectReport(object_id=1, source="geometric", geometric_kind="pole_like",
                     class_name=None, bearing=0.0, distance=2.0)
    bus.publish(topics.SCENE_OBJECTS, ObjectList(objects=[r]))


def test_null_detector_publishes_nothing():
    clock, bus = make_bus()
    boxes = []
    bus.subscribe(topics.DET_BOXES, boxes.append)
    DetectorNode(bus, NullDetector())
    bus.publish(topics.SENSOR_STEREO, _frame())
    bus.drain()
    assert boxes == []


def test_detector_plugin_added_and_removed_without_touching_core():
    clock, bus = make_bus()
    core = Consumer(bus)
    boxes = []
    bus.subscribe(topics.DET_BOXES, boxes.append)

    _objects(bus); bus.drain()
    before = [m.objects[0].class_name for m in core.seen]

    node = DetectorNode(bus, FakeDetector())          # add plug-in
    bus.publish(topics.SENSOR_STEREO, _frame()); _objects(bus); bus.drain()
    assert len(boxes) == 1 and boxes[0].class_name == "person"
    assert [m.objects[0].class_name for m in core.seen][-1] == before[0]   # core output unchanged

    node.stop()                                        # remove plug-in
    bus.publish(topics.SENSOR_STEREO, _frame()); _objects(bus); bus.drain()
    assert len(boxes) == 1                             # no new boxes
    assert len(core.seen) == 3                         # core kept working throughout


# -------------------------------------------------------------------- config
def test_config_defaults_and_overrides():
    cfg = load_config()
    assert cfg.get("camera.width") == 320
    assert cfg.enabled("stereo") and not cfg.enabled("vio")
    cfg2 = cfg.with_overrides({"modules": {"vio": True}, "lane": {"half_width": 0.5}})
    assert cfg2.enabled("vio") and cfg2.get("lane.half_width") == 0.5
    assert cfg2.get("lane.flare_per_m") == 0.03            # untouched keys survive the merge
    assert not cfg.enabled("vio")                          # original not mutated
    with pytest.raises(KeyError):
        cfg.get("no.such.key")
    assert cfg.get("no.such.key", 7) == 7


def test_derived_view_distances():
    cfg = load_config()
    assert cfg.danger_distance() == pytest.approx(2.02, abs=0.02)
    assert cfg.caution_distance() == pytest.approx(3.42, abs=0.05)
    assert cfg.danger_distance(0.7) < cfg.danger_distance(1.4)
