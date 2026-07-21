"""Unit tests for edge backends, sensors, fusion, HAL and perception."""

import numpy as np

from napc.edge.backend import MockBackend, available_backends, select_backend
from napc.fusion.tracker import Tracker
from napc.hal.vehicle import SimulatedVehicle, VehicleProfile
from napc.perception.perceiver import Perceiver
from napc.sensors.base import Calibration, SyntheticCamera
from napc.types import BoundingBox, ControlCommand, Detection


def test_mock_backend_is_deterministic():
    b1, b2 = MockBackend(seed=1), MockBackend(seed=1)
    inp = {"image": np.ones((240, 320, 3), dtype=np.float32)}
    out1, out2 = b1.infer(inp), b2.infer(inp)
    assert np.array_equal(out1["boxes"], out2["boxes"])
    assert np.array_equal(out1["scores"], out2["scores"])


def test_select_backend_falls_back_to_mock():
    assert "mock" in available_backends()
    assert select_backend("does_not_exist").name == "mock"


def test_bounding_box_iou():
    a = BoundingBox(0, 0, 10, 10)
    b = BoundingBox(5, 5, 15, 15)
    iou = a.iou(b)
    assert 0.0 < iou < 1.0
    assert a.iou(a) == 1.0


def test_perceiver_filters_low_confidence():
    p = Perceiver(conf_threshold=2.0)  # impossible threshold -> no detections
    cam = SyntheticCamera("cam", 320, 240)
    dets, _ = p.perceive(cam.read(0.0))
    assert dets == []


def test_tracker_maintains_identity_across_cycles():
    tracker = Tracker(dt=0.1)
    det = Detection(label="vehicle", confidence=0.9,
                    position=np.array([10.0, 0.0, 0.0]))
    w1 = tracker.update([det], timestamp=0.0)
    assert len(w1.tracks) == 1
    tid = w1.tracks[0].track_id
    # Same object slightly moved next cycle -> same track id, nonzero velocity.
    det2 = Detection(label="vehicle", confidence=0.9,
                     position=np.array([10.5, 0.0, 0.0]))
    w2 = tracker.update([det2], timestamp=0.1)
    assert len(w2.tracks) == 1
    assert w2.tracks[0].track_id == tid


def test_tracker_drops_stale_tracks():
    tracker = Tracker(dt=0.1, max_misses=2)
    det = Detection(label="vehicle", confidence=0.9,
                    position=np.array([10.0, 0.0, 0.0]))
    tracker.update([det], timestamp=0.0)
    for i in range(5):
        tracker.update([], timestamp=0.1 * (i + 1))
    assert tracker._tracks == []


def test_vehicle_profile_clamps_commands():
    profile = VehicleProfile(name="t")
    clamped = profile.clamp_command(ControlCommand(steer=5.0, throttle=2.0, brake=-1.0))
    assert clamped.steer == 1.0
    assert clamped.throttle == 1.0
    assert clamped.brake == 0.0


def test_simulated_vehicle_accelerates():
    v = SimulatedVehicle(VehicleProfile(name="t"), dt=0.1)
    for _ in range(10):
        v.send(ControlCommand(throttle=1.0))
    assert v.read_state().speed > 0.0


def test_calibration_transforms_point():
    extr = np.eye(4)
    extr[0, 3] = 2.0  # translate 2 m forward
    calib = Calibration(extrinsic=extr)
    p = calib.to_ego(np.array([1.0, 0.0, 0.0]))
    assert np.allclose(p, [3.0, 0.0, 0.0])
