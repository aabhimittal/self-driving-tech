"""Multi-sensor fusion into a coherent, temporally-stable world model.

Perception emits per-frame, per-sensor detections that flicker and duplicate
across overlapping fields of view. The planner needs the opposite: a small set
of persistent objects with velocity estimates. This module does greedy
nearest-neighbour association plus a constant-velocity update — deliberately
lightweight so it runs inside the edge compute budget, and dependency-free so it
runs anywhere. It is the natural seam to later swap in a Kalman/JPDA tracker.
"""

from __future__ import annotations

import numpy as np

from ..types import Detection, DrivableSpace, Track, WorldModel


class Tracker:
    """Greedy nearest-neighbour multi-object tracker in the ego frame."""

    def __init__(self, max_assoc_dist: float = 4.0, max_misses: int = 5,
                 dt: float = 0.1):
        self.max_assoc_dist = max_assoc_dist
        self.max_misses = max_misses
        self.dt = dt
        self._tracks: list[Track] = []
        self._next_id = 0

    def _predict(self) -> None:
        for t in self._tracks:
            t.position = t.position + t.velocity * self.dt
            t.age += 1

    def update(self, detections: list[Detection], timestamp: float,
               drivable: DrivableSpace | None = None) -> WorldModel:
        """Associate detections to tracks and return the fused world model."""
        self._predict()
        dets = [d for d in detections if d.position is not None]

        unmatched_tracks = set(range(len(self._tracks)))
        unmatched_dets = set(range(len(dets)))

        # Greedy association by ascending distance among same-label pairs.
        pairs = []
        for ti, tr in enumerate(self._tracks):
            for di, d in enumerate(dets):
                if d.label != tr.label:
                    continue
                dist = float(np.linalg.norm(d.position[:2] - tr.position[:2]))
                if dist <= self.max_assoc_dist:
                    pairs.append((dist, ti, di))
        pairs.sort()
        for dist, ti, di in pairs:
            if ti in unmatched_tracks and di in unmatched_dets:
                self._assign(self._tracks[ti], dets[di])
                unmatched_tracks.discard(ti)
                unmatched_dets.discard(di)

        for di in unmatched_dets:
            self._spawn(dets[di])
        for ti in unmatched_tracks:
            self._tracks[ti].misses += 1

        self._tracks = [t for t in self._tracks if t.misses <= self.max_misses]
        return WorldModel(timestamp=timestamp, tracks=list(self._tracks),
                          drivable=drivable)

    def _assign(self, track: Track, det: Detection) -> None:
        new_vel = (det.position - track.position) / self.dt
        # Exponential smoothing keeps velocity estimates from jumping on noise.
        track.velocity = 0.6 * track.velocity + 0.4 * new_vel
        track.position = det.position.copy()
        track.confidence = det.confidence
        track.misses = 0

    def _spawn(self, det: Detection) -> None:
        self._tracks.append(Track(
            track_id=self._next_id,
            label=det.label,
            position=det.position.copy(),
            velocity=det.velocity.copy() if det.velocity is not None
            else np.zeros(3),
            confidence=det.confidence,
        ))
        self._next_id += 1
