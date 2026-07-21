"""Trajectory-following controller.

Turns the planner's :class:`~napc.types.Trajectory` into a normalised
:class:`~napc.types.ControlCommand`. Lateral control uses a pure-pursuit
geometric law (robust, few parameters, well understood), and longitudinal
control is a proportional speed regulator. Both are expressed against the
:class:`~napc.hal.vehicle.VehicleProfile` so the same controller drives any
platform once its limits are known.
"""

from __future__ import annotations

import math

import numpy as np

from ..hal.vehicle import VehicleProfile
from ..types import ControlCommand, Pose, Trajectory


class PurePursuitController:
    """Geometric path tracker with proportional speed control."""

    def __init__(self, profile: VehicleProfile, lookahead_m: float = 5.0,
                 speed_kp: float = 0.5):
        self.profile = profile
        self.lookahead_m = lookahead_m
        self.speed_kp = speed_kp

    def _lookahead_point(self, traj: Trajectory, ego: Pose):
        for wp in traj.waypoints:
            d = math.hypot(wp.x - ego.x, wp.y - ego.y)
            if d >= self.lookahead_m:
                return wp
        return traj.waypoints[-1] if traj.waypoints else None

    def control(self, traj: Trajectory, ego: Pose) -> ControlCommand:
        if not traj.waypoints:
            return ControlCommand(brake=1.0, meta={"reason": "no_trajectory"})

        target = self._lookahead_point(traj, ego)

        # --- Lateral: pure pursuit --------------------------------------
        dx = target.x - ego.x
        dy = target.y - ego.y
        # Transform target into ego heading frame.
        local_x = math.cos(-ego.heading) * dx - math.sin(-ego.heading) * dy
        local_y = math.sin(-ego.heading) * dx + math.cos(-ego.heading) * dy
        ld = max(1e-3, math.hypot(local_x, local_y))
        curvature = 2.0 * local_y / (ld ** 2)
        steer_angle = math.atan(curvature * self.profile.wheelbase_m)
        steer_norm = steer_angle / self.profile.max_steer_rad

        # --- Longitudinal: proportional speed regulation ----------------
        speed_error = target.target_speed - ego.speed
        accel_cmd = self.speed_kp * speed_error
        throttle = max(0.0, min(1.0, accel_cmd))
        brake = max(0.0, min(1.0, -accel_cmd))

        return ControlCommand(
            steer=float(np.clip(steer_norm, -1.0, 1.0)),
            throttle=float(throttle),
            brake=float(brake),
            meta={"lookahead": [target.x, target.y]},
        )
