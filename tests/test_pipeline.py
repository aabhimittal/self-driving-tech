"""End-to-end and integration tests for the NAPC pipeline."""

import numpy as np

from napc.config.schema import PipelineConfig, build_pipeline
from napc.runtime.pipeline import Pipeline
from napc.sensors.base import SensorRig, SyntheticCamera
from napc.hal.vehicle import SimulatedVehicle, VehicleProfile


def _virtual_clock():
    """Deterministic monotonic clock so tests don't depend on wall time."""
    t = {"v": 0.0}

    def clock():
        t["v"] += 0.001
        return t["v"]

    return clock


def test_build_pipeline_defaults_run():
    pipe = build_pipeline(PipelineConfig())
    results = pipe.run(cycles=5)
    assert len(results) == 5
    assert pipe.perceiver.backend.name == "mock"


def test_pipeline_moves_vehicle_forward():
    profile = VehicleProfile(name="test")
    vehicle = SimulatedVehicle(profile, dt=0.1)
    pipe = Pipeline(
        rig=SensorRig([SyntheticCamera("cam_front")]),
        vehicle=vehicle,
        clock=_virtual_clock(),
    )
    pipe.run(cycles=20)
    # With no braking hazard directly ahead the ego should make forward progress.
    assert vehicle.read_state().x > 0.0
    assert vehicle.read_state().speed > 0.0


def test_command_within_normalised_bounds():
    pipe = build_pipeline(PipelineConfig())
    for res in pipe.run(cycles=15):
        assert -1.0 <= res.command.steer <= 1.0
        assert 0.0 <= res.command.throttle <= 1.0
        assert 0.0 <= res.command.brake <= 1.0


def test_telemetry_tracks_latency():
    pipe = build_pipeline(PipelineConfig())
    pipe.run(cycles=10)
    assert pipe.telemetry.mean_latency_ms >= 0.0
    assert len(pipe.telemetry.results) == 10


def test_config_from_dict_multi_sensor():
    cfg = PipelineConfig.from_dict({
        "vehicle": {"name": "rig", "wheelbase_m": 2.9},
        "sensors": [
            {"sensor_id": "a", "modality": "camera", "width": 320, "height": 240},
            {"sensor_id": "b", "modality": "camera", "width": 320, "height": 240},
        ],
        "target_hz": 20.0,
    })
    pipe = build_pipeline(cfg)
    assert len(pipe.rig.sensors) == 2
    assert pipe.target_hz == 20.0
