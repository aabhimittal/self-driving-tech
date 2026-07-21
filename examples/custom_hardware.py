"""How to onboard new hardware without touching the pipeline.

This example shows the two extension points that make NAPC portable:

1. A custom **inference backend** — wrap any runtime by implementing the three
   ``EdgeBackend`` methods and registering it.
2. A custom **vehicle adapter** — implement ``VehicleInterface`` to speak your
   car's drive-by-wire protocol.

Neither perception, planning, nor control code changes. Run it directly:

    python examples/custom_hardware.py
"""

from __future__ import annotations

import numpy as np

from napc.control.controller import PurePursuitController
from napc.edge.backend import EdgeBackend, register_backend, select_backend
from napc.hal.vehicle import VehicleInterface, VehicleProfile
from napc.perception.perceiver import Perceiver
from napc.runtime.pipeline import Pipeline
from napc.sensors.base import SensorRig, SyntheticCamera
from napc.types import ControlCommand, Pose


# --- 1. A custom inference backend -----------------------------------------
class MyAcceleratorBackend(EdgeBackend):
    """Pretend wrapper around a vendor SDK. Here it just returns empty output."""

    name = "my_accelerator"

    def load(self, model_path: str, **kwargs) -> None:
        self.model_path = model_path  # e.g. hand off to the vendor runtime

    def infer(self, inputs):
        # A real backend runs the vendor engine here. We return well-formed but
        # empty outputs so the pipeline stays valid.
        return {
            "boxes": np.zeros((0, 4), dtype=np.float32),
            "scores": np.zeros((0,), dtype=np.float32),
            "classes": np.zeros((0,), dtype=np.int64),
            "drivable": np.ones((16, 16), dtype=np.float32),
        }


register_backend("my_accelerator", MyAcceleratorBackend)


# --- 2. A custom vehicle adapter -------------------------------------------
class MyCANVehicle(VehicleInterface):
    """Adapter that would translate commands onto a real CAN bus.

    Here it just tracks a pose so the example runs offline; in production
    ``apply`` would pack CAN frames and ``read_state`` would decode odometry.
    """

    def __init__(self, profile: VehicleProfile):
        super().__init__(profile)
        self._pose = Pose(speed=8.0)

    def apply(self, cmd: ControlCommand) -> None:
        # e.g. bus.send(pack_steer(cmd.steer), pack_accel(cmd.throttle))
        self._pose = Pose(
            x=self._pose.x + self._pose.speed * 0.1,
            y=self._pose.y + cmd.steer * 0.5,
            heading=self._pose.heading + cmd.steer * 0.02,
            speed=self._pose.speed,
        )

    def read_state(self) -> Pose:
        return self._pose


def main() -> None:
    profile = VehicleProfile(name="my_car", bus="can")
    backend = select_backend("my_accelerator")
    print("Selected backend:", backend.name)

    pipe = Pipeline(
        rig=SensorRig([SyntheticCamera("cam_front")]),
        vehicle=MyCANVehicle(profile),
        perceiver=Perceiver(backend=backend),
        controller=PurePursuitController(profile),
    )
    results = pipe.run(cycles=10)
    print(f"Ran {len(results)} cycles on custom hardware stack.")
    print("Final pose:", pipe.vehicle.read_state())


if __name__ == "__main__":
    main()
