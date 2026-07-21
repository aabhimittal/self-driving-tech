"""Core data types shared across the NAPC pipeline.

These are deliberately framework-free (numpy + stdlib only) so that every
stage — sensing, perception, fusion, planning, control — speaks the same
vocabulary regardless of which hardware backend or ML runtime is plugged in
underneath. Keeping the interchange types small and explicit is what lets the
system stay hardware-agnostic: an adapter only has to translate its native
representation into (and out of) these structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np


class SensorModality(str, Enum):
    """Physical sensing modality of an imaging device."""

    CAMERA = "camera"
    LIDAR = "lidar"
    RADAR = "radar"
    DEPTH = "depth"
    THERMAL = "thermal"


@dataclass
class Frame:
    """A single time-stamped capture from one imaging sensor.

    ``data`` is intentionally untyped-by-shape: a camera yields ``(H, W, 3)``,
    a lidar yields an ``(N, 3+)`` point cloud, radar yields detections. The
    ``modality`` tells downstream code how to interpret it. ``sensor_id`` maps
    back to the calibrated extrinsics registered for that device.
    """

    sensor_id: str
    modality: SensorModality
    timestamp: float  # seconds, monotonic
    data: np.ndarray
    meta: dict = field(default_factory=dict)

    @property
    def age(self) -> float:
        """Seconds since capture, computed against ``meta['now']`` when set."""
        return float(self.meta.get("now", self.timestamp) - self.timestamp)


@dataclass
class BoundingBox:
    """Axis-aligned 2D box in image pixels."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    def iou(self, other: "BoundingBox") -> float:
        ix1, iy1 = max(self.x1, other.x1), max(self.y1, other.y1)
        ix2, iy2 = min(self.x2, other.x2), min(self.y2, other.y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0


@dataclass
class Detection:
    """A single perceived object in one sensor's frame."""

    label: str
    confidence: float
    box: Optional[BoundingBox] = None
    # Position in the ego vehicle frame (metres): x forward, y left, z up.
    position: Optional[np.ndarray] = None
    velocity: Optional[np.ndarray] = None
    sensor_id: str = ""


@dataclass
class Track:
    """A fused, temporally-consistent object in the world model."""

    track_id: int
    label: str
    position: np.ndarray  # ego frame, metres
    velocity: np.ndarray  # ego frame, m/s
    confidence: float
    age: int = 0  # number of cycles this track has survived
    misses: int = 0  # consecutive cycles without an association


@dataclass
class DrivableSpace:
    """Occupancy / drivable-space grid in the ego frame.

    ``grid`` is a float array in ``[0, 1]`` where 1.0 means "freely drivable"
    and 0.0 means "occupied / forbidden". ``resolution`` is metres per cell and
    ``origin`` is the ego-frame position of cell ``(0, 0)``.
    """

    grid: np.ndarray
    resolution: float
    origin: np.ndarray

    def is_free(self, x: float, y: float, threshold: float = 0.5) -> bool:
        gx = int((x - self.origin[0]) / self.resolution)
        gy = int((y - self.origin[1]) / self.resolution)
        if 0 <= gy < self.grid.shape[0] and 0 <= gx < self.grid.shape[1]:
            return bool(self.grid[gy, gx] >= threshold)
        return False


@dataclass
class WorldModel:
    """The fused belief the planner reasons over."""

    timestamp: float
    tracks: list[Track] = field(default_factory=list)
    drivable: Optional[DrivableSpace] = None


@dataclass
class Pose:
    """Ego pose: planar position + heading (radians)."""

    x: float = 0.0
    y: float = 0.0
    heading: float = 0.0
    speed: float = 0.0


@dataclass
class Waypoint:
    x: float
    y: float
    target_speed: float


@dataclass
class Trajectory:
    """A planned path the controller will try to follow."""

    waypoints: list[Waypoint] = field(default_factory=list)
    cost: float = 0.0
    # Free-form annotations from the planner (chosen policy, risk score, ...).
    meta: dict = field(default_factory=dict)


@dataclass
class ControlCommand:
    """Normalised, hardware-agnostic actuation request.

    Values are normalised so the HAL can map them onto whatever range the
    specific vehicle's actuators accept: ``steer`` in ``[-1, 1]`` (left→right),
    ``throttle`` and ``brake`` in ``[0, 1]``.
    """

    steer: float = 0.0
    throttle: float = 0.0
    brake: float = 0.0
    meta: dict = field(default_factory=dict)
