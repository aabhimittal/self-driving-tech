"""Perception stage: frames -> detections + drivable space.

Perception is where a learned model turns raw imaging data into structured
detections. Crucially, it depends only on the :class:`~napc.edge.backend.EdgeBackend`
interface, so the exact same perceiver runs against a real TensorRT engine on a
car or the mock backend in CI. Pre/post-processing that would otherwise be
duplicated in every backend lives here, once.
"""

from __future__ import annotations

import numpy as np

from ..edge.backend import EdgeBackend, select_backend
from ..types import BoundingBox, Detection, DrivableSpace, Frame, SensorModality

# Class-id -> label map the mock/model heads emit. Real models supply their own
# via the model registry; this is the default label set for the demo model.
DEFAULT_LABELS = {0: "vehicle", 1: "pedestrian", 2: "cyclist", 3: "sign"}


class Perceiver:
    """Runs a detection + drivable-space model over camera frames."""

    def __init__(self, backend: EdgeBackend | None = None,
                 labels: dict[int, str] | None = None,
                 conf_threshold: float = 0.5,
                 input_size: tuple[int, int] = (320, 240)):
        self.backend = backend or select_backend()
        self.labels = labels or DEFAULT_LABELS
        self.conf_threshold = conf_threshold
        self.input_size = input_size

    def _preprocess(self, frame: Frame) -> dict[str, np.ndarray]:
        img = frame.data.astype(np.float32)
        if img.max() > 1.0:
            img = img / 255.0
        return {"image": img}

    def perceive(self, frame: Frame) -> tuple[list[Detection], DrivableSpace | None]:
        """Return detections and (for cameras) an ego-frame drivable grid."""
        if frame.modality not in (SensorModality.CAMERA, SensorModality.DEPTH,
                                   SensorModality.THERMAL):
            # Non-image modalities are handled by their own adapters; the
            # perceiver focuses on the imaging pipeline.
            return [], None

        out = self.backend.infer(self._preprocess(frame))
        detections: list[Detection] = []
        boxes = out.get("boxes", np.zeros((0, 4)))
        scores = out.get("scores", np.zeros((0,)))
        classes = out.get("classes", np.zeros((0,), dtype=np.int64))
        for box, score, cls in zip(boxes, scores, classes):
            if score < self.conf_threshold:
                continue
            bb = BoundingBox(*[float(v) for v in box])
            detections.append(Detection(
                label=self.labels.get(int(cls), str(int(cls))),
                confidence=float(score),
                box=bb,
                position=self._box_to_ego(bb, frame),
                sensor_id=frame.sensor_id,
            ))

        drivable = None
        if "drivable" in out:
            grid = np.asarray(out["drivable"], dtype=np.float32)
            drivable = DrivableSpace(
                grid=grid,
                resolution=0.5,
                origin=np.array([0.0, -grid.shape[1] * 0.25]),
            )
        return detections, drivable

    def _box_to_ego(self, box: BoundingBox, frame: Frame) -> np.ndarray:
        """Very rough monocular range estimate from box geometry.

        A real deployment fuses lidar/radar for range; for the reference model
        we approximate distance from vertical box position (objects lower in the
        image are nearer) so the planner has a usable position. The sensor's
        calibration lifts it into the ego frame.
        """
        h = frame.meta.get("height", self.input_size[1]) or self.input_size[1]
        w = frame.meta.get("width", self.input_size[0]) or self.input_size[0]
        cx, cy = box.center
        # Nearer objects sit lower (larger cy); map to 3..60 m forward.
        forward = float(np.interp(cy, [0, h], [60.0, 3.0]))
        lateral = float(np.interp(cx, [0, w], [forward * 0.5, -forward * 0.5]))
        return frame_calibrated_point(frame, np.array([forward, lateral, 0.0]))


def frame_calibrated_point(frame: Frame, point: np.ndarray) -> np.ndarray:
    """Apply calibration extrinsics if the sensor stashed them on the frame."""
    extr = frame.meta.get("extrinsic")
    if extr is not None:
        homo = np.array([point[0], point[1], point[2], 1.0])
        return (np.asarray(extr) @ homo)[:3]
    return point
