"""NAPC — Neural Adaptive Path Computing.

A hardware-agnostic, edge-compute self-driving stack. The public surface is kept
small and stable; import the pieces you need or build a whole pipeline from a
config document.

Example
-------
>>> from napc.config.schema import PipelineConfig, build_pipeline
>>> pipe = build_pipeline(PipelineConfig())
>>> results = pipe.run(cycles=5)
>>> len(results)
5
"""

from .types import (
    BoundingBox,
    ControlCommand,
    Detection,
    DrivableSpace,
    Frame,
    Pose,
    SensorModality,
    Track,
    Trajectory,
    Waypoint,
    WorldModel,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BoundingBox",
    "ControlCommand",
    "Detection",
    "DrivableSpace",
    "Frame",
    "Pose",
    "SensorModality",
    "Track",
    "Trajectory",
    "Waypoint",
    "WorldModel",
]
