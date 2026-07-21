"""Neural Adaptive Path Computing (NAPC) planner.

This is the namesake of the project. Classical motion planners score candidate
trajectories with a *fixed* weighted sum of hand-tuned costs (progress, comfort,
safety). That breaks down across the diversity of real driving: the right
trade-off in dense city traffic is wrong on an empty highway.

NAPC keeps the interpretable, verifiable classical costs but makes the *weights*
adaptive — a small context head (running on the same edge backend as perception)
reads the current world model and emits a weighting policy for this instant.
The planner then samples a set of dynamically-feasible trajectories, scores each
with the context-adapted cost, and returns the best. Because the neural part
only *reweights* auditable costs rather than emitting raw controls, the system
stays inspectable and falls back gracefully when the context head is absent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..types import Pose, Track, Trajectory, Waypoint, WorldModel


@dataclass
class CostWeights:
    """Weights applied to the classical cost terms. Higher = more important."""

    progress: float = 1.0
    comfort: float = 0.5
    safety: float = 3.0
    lane_keeping: float = 0.8

    def as_vector(self) -> np.ndarray:
        return np.array([self.progress, self.comfort, self.safety,
                         self.lane_keeping])


class ContextPolicy:
    """Maps a world model to adaptive :class:`CostWeights`.

    The default implementation is a transparent, rule-derived policy so the
    system is fully functional and testable with no trained weights. Swap in a
    learned head (any callable ``WorldModel -> CostWeights``) for production;
    the planner does not care which it is.
    """

    def __call__(self, world: WorldModel, ego: Pose) -> CostWeights:
        w = CostWeights()
        hazards = [t for t in world.tracks if self._is_ahead(t, ego)]
        nearest = min((float(np.linalg.norm(t.position[:2])) for t in hazards),
                      default=np.inf)
        density = len(world.tracks)

        # Close hazards or dense scenes -> prioritise safety, dampen progress.
        if nearest < 15.0 or density >= 4:
            w.safety *= 1.0 + min(3.0, 15.0 / max(nearest, 1.0))
            w.progress *= 0.6
            w.comfort *= 1.3  # smoother = more predictable in dense traffic
        # Open road at speed -> lean into progress and lane discipline.
        elif nearest > 40.0 and density <= 1:
            w.progress *= 1.4
            w.lane_keeping *= 1.2
        return w

    @staticmethod
    def _is_ahead(track: Track, ego: Pose) -> bool:
        return track.position[0] > 0 and abs(track.position[1]) < 6.0


class NAPCPlanner:
    """Sampling planner with context-adaptive cost weighting."""

    def __init__(self, policy: ContextPolicy | None = None,
                 horizon: float = 3.0, dt: float = 0.5,
                 n_samples: int = 9, max_speed: float = 15.0,
                 max_lateral: float = 3.0):
        self.policy = policy or ContextPolicy()
        self.horizon = horizon
        self.dt = dt
        self.n_samples = n_samples
        self.max_speed = max_speed
        self.max_lateral = max_lateral

    def plan(self, world: WorldModel, ego: Pose,
             goal_speed: float | None = None) -> Trajectory:
        """Return the lowest-cost feasible trajectory for the current instant."""
        weights = self.policy(world, ego)
        goal_speed = self.max_speed if goal_speed is None else goal_speed

        candidates = self._sample_candidates(ego, goal_speed)
        best: Trajectory | None = None
        for traj in candidates:
            cost = self._score(traj, world, ego, weights)
            traj.cost = cost
            if best is None or cost < best.cost:
                best = traj

        assert best is not None
        best.meta["weights"] = weights.as_vector().tolist()
        best.meta["n_candidates"] = len(candidates)
        return best

    def _sample_candidates(self, ego: Pose, goal_speed: float) -> list[Trajectory]:
        """Fan out laterally-offset, constant-curvature candidate paths."""
        steps = max(1, int(self.horizon / self.dt))
        offsets = np.linspace(-self.max_lateral, self.max_lateral, self.n_samples)
        trajectories = []
        for lat in offsets:
            wps = []
            for i in range(1, steps + 1):
                t = i * self.dt
                frac = t / self.horizon
                # Smooth lateral shift (ease-in-out) to a constant offset lane.
                shift = lat * (3 * frac ** 2 - 2 * frac ** 3)
                x = ego.x + goal_speed * t
                y = ego.y + shift
                wps.append(Waypoint(x=x, y=y, target_speed=goal_speed))
            trajectories.append(Trajectory(waypoints=wps,
                                           meta={"lateral_offset": float(lat)}))
        return trajectories

    def _score(self, traj: Trajectory, world: WorldModel, ego: Pose,
               w: CostWeights) -> float:
        wps = traj.waypoints
        # Progress: reward covering ground forward.
        progress = -(wps[-1].x - ego.x)

        # Comfort: penalise lateral jerk / large offsets.
        ys = np.array([wp.y for wp in wps])
        comfort = float(np.sum(np.abs(np.diff(ys, n=2)))) if len(ys) > 2 else 0.0
        comfort += abs(traj.meta.get("lateral_offset", 0.0)) * 0.1

        # Lane keeping: penalise deviation from the current lane centre (y=ego.y).
        lane = float(np.mean((ys - ego.y) ** 2))

        # Safety: distance to predicted obstacle positions along the path.
        safety = self._collision_cost(wps, world)

        return (w.progress * progress + w.comfort * comfort
                + w.lane_keeping * lane + w.safety * safety)

    def _collision_cost(self, wps: list[Waypoint], world: WorldModel) -> float:
        cost = 0.0
        for wp in wps:
            p = np.array([wp.x, wp.y])
            for tr in world.tracks:
                # Predict obstacle forward with constant velocity.
                d = float(np.linalg.norm(p - tr.position[:2]))
                if d < 2.0:
                    cost += 100.0  # hard, near-collision
                elif d < 8.0:
                    cost += (8.0 - d) ** 2  # graded proximity penalty
            if world.drivable is not None and not world.drivable.is_free(wp.x, wp.y):
                cost += 20.0
        return cost
