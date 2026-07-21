# NAPC Architecture

NAPC (Neural Adaptive Path Computing) is organized as a linear, inspectable
pipeline behind stable interfaces. Every stage consumes and produces the plain
data types in [`napc/types.py`](../napc/types.py), which is what keeps the stages
swappable and the whole system portable across hardware.

## The cycle

Each control cycle runs the same five stages:

```
┌──────────┐   Frames    ┌────────────┐  Detections  ┌──────────┐  WorldModel  ┌──────────────┐  Trajectory  ┌────────────┐  ControlCommand  ┌──────────┐
│ SensorRig│ ──────────▶ │ Perceiver  │ ───────────▶ │  Tracker │ ───────────▶ │ NAPCPlanner  │ ───────────▶ │ Controller │ ───────────────▶ │ Vehicle  │
│ (imaging │             │ (edge NN)  │              │ (fusion) │              │ (adaptive)   │              │(pure       │                  │ HAL      │
│  HW)     │             │            │              │          │              │              │              │ pursuit)   │                  │ (car HW) │
└──────────┘             └────────────┘              └──────────┘              └──────────────┘              └────────────┘                  └──────────┘
       ▲                        │                                                                                                                  │
       └──────────────────────  the loop is closed: actuation moves the ego, which changes what the sensors see next cycle  ─────────────────────┘
```

Orchestration lives in [`napc/runtime/pipeline.py`](../napc/runtime/pipeline.py).

## The two abstractions that make it hardware-agnostic

The screenshot brief was: *integrate with most car HW infrastructure and
different imaging HW onboard*. Two seams deliver that:

1. **Imaging HW** → [`napc/sensors/base.py`](../napc/sensors/base.py). Every
   device — camera, lidar, radar, thermal — implements `Sensor.read()` and
   returns a `Frame`. Calibration (`extrinsic`) is declared once so fusion can
   lift detections into a common ego frame regardless of mounting.

2. **Car HW** → [`napc/hal/vehicle.py`](../napc/hal/vehicle.py). Every platform
   is described by a `VehicleProfile` (limits + actuator ranges + bus) and
   driven through `VehicleInterface`. Commands are *normalised* (`steer ∈
   [-1,1]`, `throttle/brake ∈ [0,1]`) so the same controller output maps onto a
   CAN car, an Ethernet robotaxi, or a simulator.

A third seam, the **edge inference backend**
([`napc/edge/backend.py`](../napc/edge/backend.py)), abstracts the ML runtime
(TensorRT / ONNX / TFLite / OpenVINO / mock) so perception code never imports a
framework directly.

## Why "Neural Adaptive" path computing

Classical planners score trajectories with a fixed weighted cost. NAPC keeps the
interpretable classical costs (progress, comfort, safety, lane-keeping) but makes
their **weights adaptive**: a lightweight `ContextPolicy` reads the world model
and re-weights the costs for the current instant — safety-dominant in dense or
close-hazard scenes, progress-leaning on open road. See
[`napc/planning/napc_planner.py`](../napc/planning/napc_planner.py).

This design is deliberate: the neural component only *reweights auditable costs*
rather than emitting raw steering, so the planner stays inspectable and degrades
to sane classical behaviour if the policy head is unavailable.

## Edge compute budget

The runtime enforces a per-cycle `compute_budget_ms`. If a cycle is running long,
the scheduler halves the planner's trajectory-sample count rather than miss the
control deadline — a late command is a safety hazard. This is why one codebase
runs on both a 40 ms/20 Hz robotaxi computer and a 90 ms/10 Hz ADAS SoC (see the
two files in [`configs/`](../configs)).

## Observability

[`napc/telemetry/logger.py`](../napc/telemetry/logger.py) keeps bounded rolling
latency stats (mean, p95) and the last N cycle results, and can stream structured
JSON lines for offline analysis — safe to leave on at the edge.
