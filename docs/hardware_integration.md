# Hardware Integration Guide

NAPC is designed so that bringing up a new car or a new sensor is a matter of
writing thin adapters — never editing perception, planning, or control. This
guide walks the three integration points.

## 1. Add a new imaging sensor

Subclass `Sensor` and return a `Frame`. The only contract is: produce a
timestamped array and (optionally) declare calibration extrinsics so fusion can
place your detections in the ego frame.

```python
from napc.sensors.base import Sensor, Calibration
from napc.types import Frame, SensorModality

class MyLidar(Sensor):
    def __init__(self, sensor_id, calibration=None):
        super().__init__(sensor_id, SensorModality.LIDAR, calibration)
        # open the device / socket here

    def read(self, timestamp: float) -> Frame:
        points = self._grab_point_cloud()          # (N, 3+) array
        return Frame(self.sensor_id, self.modality, timestamp, points)
```

Register it in a `SensorRig` (or reference it from a config) and it is read every
cycle alongside everything else.

## 2. Add a new inference backend

Wrap any ML runtime by implementing three methods and registering a factory.
Because the core never imports your runtime, an unavailable backend simply falls
back to the mock — nothing else breaks.

```python
from napc.edge.backend import EdgeBackend, register_backend

class ONNXBackend(EdgeBackend):
    name = "onnxruntime"
    def load(self, model_path, **kw):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(model_path)
    def infer(self, inputs):
        outs = self.sess.run(None, inputs)
        return {"boxes": outs[0], "scores": outs[1],
                "classes": outs[2], "drivable": outs[3]}

register_backend("onnxruntime", lambda: ONNXBackend())
```

`select_backend()` will now discover it. Provide outputs named `boxes`,
`scores`, `classes`, and (optionally) `drivable`; the `Perceiver` handles the
rest.

## 3. Add a new vehicle / drive-by-wire platform

Describe the platform once as a `VehicleProfile`, then implement
`VehicleInterface` to translate normalised commands onto your bus.

```python
from napc.hal.vehicle import VehicleInterface, VehicleProfile
from napc.types import ControlCommand, Pose

class RideSoCVehicle(VehicleInterface):
    def apply(self, cmd: ControlCommand) -> None:
        steer_rad = cmd.steer * self.profile.max_steer_rad
        self.bus.send(pack_steer(steer_rad))
        self.bus.send(pack_long(cmd.throttle, cmd.brake))
    def read_state(self) -> Pose:
        odo = self.bus.read_odometry()
        return Pose(odo.x, odo.y, odo.heading, odo.speed)
```

Because commands arrive already clamped to the profile's limits (via
`VehicleInterface.send`), you never actuate beyond what the chassis can do.

## Putting it together

Wire the pieces directly, or describe them in a YAML config and call
`build_pipeline`. See [`configs/`](../configs) for a full robotaxi suite and a
minimal single-camera ADAS retrofit — the same code drives both.

See [`examples/custom_hardware.py`](../examples/custom_hardware.py) for a
complete, runnable custom backend + custom vehicle example.
