"""Imaging-hardware abstraction layer.

Cars ship wildly different sensor suites: a cheap ADAS box might have a single
forward camera, while a robotaxi has a dozen cameras plus lidar and radar. NAPC
handles that spread by making every physical device present the *same*
:class:`Sensor` interface — ``read()`` returns a :class:`~napc.types.Frame`,
and calibration is described once as extrinsics/intrinsics. New hardware is
onboarded by writing a thin adapter subclass, not by touching perception.
"""

from __future__ import annotations

import abc

import numpy as np

from ..types import Frame, SensorModality


class Calibration:
    """Extrinsic + (optional) intrinsic calibration for one sensor.

    ``extrinsic`` is a 4x4 homogeneous transform from the sensor frame to the
    ego frame, so fusion can lift every detection into a common coordinate
    system no matter where the device is physically mounted.
    """

    def __init__(self, extrinsic: np.ndarray | None = None,
                 intrinsic: np.ndarray | None = None):
        self.extrinsic = extrinsic if extrinsic is not None else np.eye(4)
        self.intrinsic = intrinsic

    def to_ego(self, point: np.ndarray) -> np.ndarray:
        """Transform a 3D point from sensor frame into the ego frame."""
        homo = np.array([point[0], point[1], point[2], 1.0])
        return (self.extrinsic @ homo)[:3]


class Sensor(abc.ABC):
    """A single imaging device presented through a uniform interface."""

    def __init__(self, sensor_id: str, modality: SensorModality,
                 calibration: Calibration | None = None):
        self.sensor_id = sensor_id
        self.modality = modality
        self.calibration = calibration or Calibration()

    @abc.abstractmethod
    def read(self, timestamp: float) -> Frame:
        """Capture and return the latest frame for the given cycle timestamp."""

    def close(self) -> None:  # pragma: no cover - optional hook
        """Release any device handles. Adapters override when needed."""


class SyntheticCamera(Sensor):
    """A deterministic synthetic camera for tests, CI and offline demos.

    It renders a stable gradient plus per-cycle noise so downstream perception
    has something structured to consume without any real hardware or dataset.
    """

    def __init__(self, sensor_id: str = "cam_front", width: int = 320,
                 height: int = 240, calibration: Calibration | None = None,
                 seed: int = 0):
        super().__init__(sensor_id, SensorModality.CAMERA, calibration)
        self.width = width
        self.height = height
        self._rng = np.random.default_rng(seed)
        base = np.linspace(0, 1, width, dtype=np.float32)
        self._base = np.tile(base, (height, 1))

    def read(self, timestamp: float) -> Frame:
        noise = self._rng.normal(0, 0.02, size=self._base.shape).astype(np.float32)
        chan = np.clip(self._base + noise, 0, 1)
        image = np.stack([chan, chan * 0.9, chan * 0.8], axis=-1)
        return Frame(
            sensor_id=self.sensor_id,
            modality=self.modality,
            timestamp=timestamp,
            data=(image * 255).astype(np.uint8),
            meta={"width": self.width, "height": self.height},
        )


class SensorRig:
    """A collection of sensors read together each cycle.

    The rig is the single place the runtime asks for "everything the vehicle can
    currently see", which keeps the main loop independent of how many devices
    are installed or what modalities they are.
    """

    def __init__(self, sensors: list[Sensor] | None = None):
        self.sensors: dict[str, Sensor] = {}
        for s in sensors or []:
            self.add(s)

    def add(self, sensor: Sensor) -> None:
        self.sensors[sensor.sensor_id] = sensor

    def read_all(self, timestamp: float) -> list[Frame]:
        return [s.read(timestamp) for s in self.sensors.values()]

    def close(self) -> None:
        for s in self.sensors.values():
            s.close()
