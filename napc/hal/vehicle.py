"""Hardware Abstraction Layer for the vehicle actuation side.

The other half of "integrates with most car HW infrastructure" is *output*:
translating a normalised :class:`~napc.types.ControlCommand` into whatever the
specific car's drive-by-wire stack accepts — a CAN bus on one platform, a
FlexRay or Ethernet gateway on another, a simulator in the lab.

Every platform is described once by a :class:`VehicleProfile` (its physical
limits and actuator ranges) and driven through the :class:`VehicleInterface`
contract. Porting NAPC to a new car means writing one adapter subclass; nothing
upstream changes.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass

from ..types import ControlCommand, Pose


@dataclass
class VehicleProfile:
    """Physical + actuator description of a concrete vehicle platform.

    These numbers are what make the normalised control commands map correctly
    onto real hardware, and what the planner/controller consult so they never
    request something the chassis cannot do.
    """

    name: str
    wheelbase_m: float = 2.7
    max_steer_rad: float = 0.6      # road-wheel angle at full lock
    max_accel_mps2: float = 3.0
    max_decel_mps2: float = 8.0
    max_speed_mps: float = 40.0
    steer_ratio: float = 15.0       # steering-wheel : road-wheel
    # Which drive-by-wire transport this platform exposes.
    bus: str = "can"

    def clamp_command(self, cmd: ControlCommand) -> ControlCommand:
        """Saturate a command into the ranges this platform can honour."""
        return ControlCommand(
            steer=max(-1.0, min(1.0, cmd.steer)),
            throttle=max(0.0, min(1.0, cmd.throttle)),
            brake=max(0.0, min(1.0, cmd.brake)),
            meta=dict(cmd.meta),
        )


class VehicleInterface(abc.ABC):
    """Contract for sending commands to (and reading state from) a vehicle."""

    def __init__(self, profile: VehicleProfile):
        self.profile = profile

    @abc.abstractmethod
    def apply(self, cmd: ControlCommand) -> None:
        """Actuate a (already-clamped) normalised command on the hardware."""

    @abc.abstractmethod
    def read_state(self) -> Pose:
        """Return the current ego pose/speed as reported by the platform."""

    def send(self, cmd: ControlCommand) -> None:
        """Clamp then apply — the safe entry point the runtime uses."""
        self.apply(self.profile.clamp_command(cmd))


class SimulatedVehicle(VehicleInterface):
    """A simple kinematic-bicycle vehicle for tests, CI and offline demos.

    It integrates the normalised commands through the profile's limits so the
    closed loop (plan -> control -> move -> perceive) actually behaves like a
    car, without any real bus or simulator dependency.
    """

    def __init__(self, profile: VehicleProfile, dt: float = 0.1):
        super().__init__(profile)
        self.dt = dt
        self._pose = Pose()
        self.history: list[Pose] = []

    def apply(self, cmd: ControlCommand) -> None:
        p = self.profile
        accel = cmd.throttle * p.max_accel_mps2 - cmd.brake * p.max_decel_mps2
        speed = max(0.0, min(p.max_speed_mps, self._pose.speed + accel * self.dt))
        steer_angle = cmd.steer * p.max_steer_rad
        # Kinematic bicycle model.
        heading = self._pose.heading + (speed / p.wheelbase_m) * \
            (steer_angle) * self.dt
        import math
        x = self._pose.x + speed * math.cos(heading) * self.dt
        y = self._pose.y + speed * math.sin(heading) * self.dt
        self._pose = Pose(x=x, y=y, heading=heading, speed=speed)
        self.history.append(self._pose)

    def read_state(self) -> Pose:
        return self._pose
