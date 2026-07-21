"""Declarative configuration: build a full pipeline from a vehicle profile.

A deployment is described by a small YAML/dict document — which vehicle, which
sensors, which inference backend, loop rate. :func:`build_pipeline` turns that
document into a live :class:`~napc.runtime.pipeline.Pipeline`. This is what lets
the same binary target different cars and sensor suites purely through config.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..control.controller import PurePursuitController
from ..edge.backend import select_backend
from ..fusion.tracker import Tracker
from ..hal.vehicle import SimulatedVehicle, VehicleInterface, VehicleProfile
from ..perception.perceiver import Perceiver
from ..planning.napc_planner import NAPCPlanner
from ..runtime.pipeline import Pipeline
from ..sensors.base import Calibration, SensorRig, SyntheticCamera, Sensor
from ..types import SensorModality


@dataclass
class SensorConfig:
    sensor_id: str
    modality: str = "camera"
    width: int = 320
    height: int = 240
    extrinsic: list | None = None  # 4x4 row-major, sensor->ego


@dataclass
class PipelineConfig:
    vehicle: dict = field(default_factory=dict)
    sensors: list = field(default_factory=list)
    backend: str | None = None
    target_hz: float = 10.0
    compute_budget_ms: float = 80.0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PipelineConfig":
        return cls(
            vehicle=d.get("vehicle", {}),
            sensors=d.get("sensors", []),
            backend=d.get("backend"),
            target_hz=float(d.get("target_hz", 10.0)),
            compute_budget_ms=float(d.get("compute_budget_ms", 80.0)),
        )


def load_config(path: str) -> PipelineConfig:
    """Load a YAML config file (falls back gracefully if PyYAML is absent)."""
    with open(path) as f:
        text = f.read()
    try:
        import yaml
        data = yaml.safe_load(text)
    except ImportError as e:  # pragma: no cover - depends on environment
        raise ImportError(
            "PyYAML is required to load YAML configs; `pip install pyyaml` "
            "or pass a dict to PipelineConfig.from_dict directly."
        ) from e
    return PipelineConfig.from_dict(data)


def _build_sensor(sc: dict) -> Sensor:
    cfg = SensorConfig(**{k: sc[k] for k in sc if k in SensorConfig.__annotations__})
    calib = Calibration()
    if cfg.extrinsic is not None:
        calib = Calibration(extrinsic=np.array(cfg.extrinsic).reshape(4, 4))
    modality = SensorModality(cfg.modality)
    if modality == SensorModality.CAMERA:
        return SyntheticCamera(cfg.sensor_id, cfg.width, cfg.height, calib)
    # Other modalities plug in their own adapters; default to a camera-like
    # synthetic source so configs remain runnable in simulation.
    return SyntheticCamera(cfg.sensor_id, cfg.width, cfg.height, calib)


def build_pipeline(config: PipelineConfig,
                   vehicle: VehicleInterface | None = None) -> Pipeline:
    """Construct a fully-wired :class:`Pipeline` from a config document."""
    profile = VehicleProfile(**config.vehicle) if config.vehicle else \
        VehicleProfile(name="default")
    if vehicle is None:
        vehicle = SimulatedVehicle(profile, dt=1.0 / config.target_hz)

    rig = SensorRig([_build_sensor(s) for s in config.sensors] or
                    [SyntheticCamera("cam_front")])
    backend = select_backend(config.backend)
    return Pipeline(
        rig=rig,
        vehicle=vehicle,
        perceiver=Perceiver(backend=backend),
        tracker=Tracker(dt=1.0 / config.target_hz),
        planner=NAPCPlanner(),
        controller=PurePursuitController(profile),
        target_hz=config.target_hz,
        compute_budget_ms=config.compute_budget_ms,
    )
