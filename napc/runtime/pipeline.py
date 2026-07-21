"""The NAPC runtime: the closed perception-planning-control loop.

This is the conductor. Each cycle it: reads the sensor rig, perceives every
imaging frame, fuses detections into a world model, plans a trajectory with the
adaptive NAPC planner, converts it to a control command, and sends it through
the HAL. It also enforces the *edge compute budget* — if a cycle runs long, the
scheduler degrades gracefully (fewer trajectory samples) rather than blowing the
control deadline, which is the property that lets one codebase run on both a
beefy AV computer and a modest ADAS SoC.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from ..control.controller import PurePursuitController
from ..fusion.tracker import Tracker
from ..hal.vehicle import VehicleInterface
from ..perception.perceiver import Perceiver
from ..planning.napc_planner import NAPCPlanner
from ..sensors.base import SensorRig
from ..telemetry.logger import Telemetry
from ..types import ControlCommand, WorldModel


@dataclass
class CycleResult:
    """Everything produced by one control cycle, for logging and inspection."""

    timestamp: float
    world: WorldModel
    command: ControlCommand
    latency_ms: float
    meta: dict = field(default_factory=dict)


class Pipeline:
    """Wires the stages together and runs the real-time loop."""

    def __init__(self, rig: SensorRig, vehicle: VehicleInterface,
                 perceiver: Perceiver | None = None,
                 tracker: Tracker | None = None,
                 planner: NAPCPlanner | None = None,
                 controller: PurePursuitController | None = None,
                 telemetry: Telemetry | None = None,
                 target_hz: float = 10.0,
                 compute_budget_ms: float = 80.0,
                 clock=time.monotonic):
        self.rig = rig
        self.vehicle = vehicle
        self.perceiver = perceiver or Perceiver()
        self.tracker = tracker or Tracker(dt=1.0 / target_hz)
        self.planner = planner or NAPCPlanner()
        self.controller = controller or PurePursuitController(vehicle.profile)
        self.telemetry = telemetry or Telemetry()
        self.target_hz = target_hz
        self.compute_budget_ms = compute_budget_ms
        self._clock = clock

    def step(self) -> CycleResult:
        """Run exactly one perceive->plan->control cycle."""
        t0 = self._clock()
        now = t0

        # 1. Sense
        frames = self.rig.read_all(now)
        for f in frames:
            f.meta["now"] = now

        # 2. Perceive (every imaging frame) and 3. fuse
        detections = []
        drivable = None
        for frame in frames:
            dets, dspace = self.perceiver.perceive(frame)
            detections.extend(dets)
            drivable = dspace if dspace is not None else drivable
        world = self.tracker.update(detections, now, drivable)

        # 4. Plan
        ego = self.vehicle.read_state()
        self._apply_compute_budget(t0)
        trajectory = self.planner.plan(world, ego)

        # 5. Control + actuate
        command = self.controller.control(trajectory, ego)
        self.vehicle.send(command)

        latency_ms = (self._clock() - t0) * 1000.0
        result = CycleResult(
            timestamp=now, world=world, command=command, latency_ms=latency_ms,
            meta={"n_detections": len(detections),
                  "n_tracks": len(world.tracks),
                  "planner": trajectory.meta,
                  "backend": self.perceiver.backend.name},
        )
        self.telemetry.record(result)
        return result

    def _apply_compute_budget(self, t0: float) -> None:
        """Degrade planning fidelity if we're already eating the deadline.

        Under load we'd rather emit a coarser but on-time plan than a perfect
        but late one — a late control command is a safety hazard.
        """
        elapsed_ms = (self._clock() - t0) * 1000.0
        if elapsed_ms > 0.6 * self.compute_budget_ms:
            self.planner.n_samples = max(3, self.planner.n_samples // 2)

    def run(self, cycles: int) -> list[CycleResult]:
        """Run a fixed number of cycles (useful for demos, sim and tests)."""
        results = []
        period = 1.0 / self.target_hz
        for _ in range(cycles):
            start = self._clock()
            results.append(self.step())
            # In real deployment we'd sleep to the next tick; in sim/test the
            # clock is virtual so we skip real sleeping to keep runs fast.
            if self._clock is time.monotonic:
                slack = period - (self._clock() - start)
                if slack > 0:
                    time.sleep(slack)
        return results
