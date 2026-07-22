# NAPC — Neural Adaptive Path Computing

**A hardware-agnostic, edge-compute AI self-driving stack that integrates with
most car hardware and any imaging sensor suite.**

NAPC is a novel autonomy system built around a simple idea: keep the planning
math *interpretable* and classical, but let a lightweight neural context head
*adapt* how that math trades off safety, progress, and comfort moment-to-moment.
The whole stack runs on the edge — from a modest single-camera ADAS SoC to a
multi-camera robotaxi computer — because it never hard-codes a hardware backend.

```
   sensors ──▶ perception ──▶ fusion ──▶ NAPC planner ──▶ control ──▶ vehicle
  (any imaging   (any edge     (world      (adaptive        (pure       (any
   HW adapter)    ML runtime)   model)      cost weights)    pursuit)     car bus)
```

> Runs anywhere out of the box: the default **mock** inference backend needs no
> GPU, no model weights, and no dataset — so `pytest` and the demo work
> immediately after cloning.

## Why it's different

| Most stacks | NAPC |
|---|---|
| Perception code imports a specific ML runtime | Perception talks to an `EdgeBackend` interface; TensorRT/ONNX/TFLite/OpenVINO/mock are pluggable |
| Fixed, hand-tuned planner cost weights | **Neural Adaptive** weights — a context head re-weights auditable costs per instant |
| End-to-end nets emit raw steering (hard to verify) | Neural part only *reweights inspectable costs*; falls back to classical behaviour |
| Ported to new cars by rewriting control | New car = one `VehicleInterface` adapter + a `VehicleProfile` |
| One target platform | Same code, config-driven, on 10 Hz ADAS or 20 Hz robotaxi |

## Quickstart

```bash
pip install -e ".[dev]"      # numpy only for the core; pyyaml+pytest for dev
pytest -q                    # 18 fast, deterministic tests
python examples/run_demo.py  # run the full closed loop on the mock backend
```

Drive a specific hardware profile straight from config:

```bash
python examples/run_demo.py --config configs/robotaxi_orin.yaml --cycles 40
python examples/run_demo.py --config configs/adas_single_cam.yaml
```

Minimal programmatic use:

```python
from napc.config.schema import PipelineConfig, build_pipeline

pipe = build_pipeline(PipelineConfig())      # sensible defaults + mock backend
results = pipe.run(cycles=30)                # closed perceive→plan→control loop
print(pipe.telemetry.mean_latency_ms, "ms/cycle")
print(pipe.vehicle.read_state())             # where the ego ended up
```

## Architecture at a glance

Every stage speaks the plain data types in [`napc/types.py`](napc/types.py),
which is what keeps stages swappable and the system portable.

- **`napc/sensors/`** — imaging-HW abstraction. Any camera/lidar/radar becomes a
  `Frame` via a thin `Sensor` adapter; calibration is declared once.
- **`napc/edge/`** — backend-agnostic inference. `select_backend()` picks the
  best available runtime and always falls back to the dependency-free mock.
- **`napc/perception/`** — frames → detections + drivable space, backend-neutral.
- **`napc/fusion/`** — greedy multi-object tracker → a temporally-stable
  `WorldModel`.
- **`napc/planning/`** — the **NAPC planner**: samples feasible trajectories and
  scores them with *context-adaptive* cost weights.
- **`napc/control/`** — pure-pursuit + proportional speed control, expressed
  against the vehicle profile.
- **`napc/hal/`** — car-HW abstraction. `VehicleProfile` + `VehicleInterface`
  map normalised commands onto any drive-by-wire bus.
- **`napc/runtime/`** — the real-time loop with an **edge compute budget** that
  degrades planning fidelity rather than miss a control deadline.
- **`napc/telemetry/`** — bounded rolling latency stats + JSONL logging.

Full write-up: [`docs/architecture.md`](docs/architecture.md).

## Integrating your hardware

Bringing up new hardware means writing adapters, never editing the pipeline:

- New **imaging sensor** → subclass `Sensor`.
- New **inference accelerator** → implement `EdgeBackend` + `register_backend`.
- New **car / drive-by-wire** → implement `VehicleInterface` + a `VehicleProfile`.

Step-by-step with runnable code:
[`docs/hardware_integration.md`](docs/hardware_integration.md) and
[`examples/custom_hardware.py`](examples/custom_hardware.py).

## Project status

Alpha / reference implementation. The perception and planning *interfaces* are
production-shaped, but the shipped models are stand-ins (mock backend) meant to
be replaced with your trained weights via the `EdgeBackend` seam. Contributions
welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Working with Claude

This repo ships Claude skills at
[`.claude/skills/napc-dev/`](.claude/skills/napc-dev) (NAPC) and
[`.claude/skills/facial-antifraud/`](.claude/skills/facial-antifraud) (FaceSentry)
that teach AI assistants each project's architecture and the correct extension
patterns, so contributions stay at the right seams. Claude Code picks them up
automatically.

## Also in this repository: FaceSentry

Alongside NAPC, this repo hosts **FaceSentry** — an AI facial-recognition system
with a novel physiological–spectral anti-fraud / **liveness** stage that rejects
printed-photo, replayed-video, 3D-mask and deepfake presentation attacks. It is an
independent project with its own package (`src/facesentry/`), tests, and Claude
skill; the two share only packaging and CI.

- Overview & quickstart: [`docs/facesentry/README.md`](docs/facesentry/README.md)
- Method write-up: [`docs/facesentry/novel-techniques.md`](docs/facesentry/novel-techniques.md)
- Architecture: [`docs/facesentry/architecture.md`](docs/facesentry/architecture.md)

```bash
pip install -e ".[dev]"     # installs both napc and facesentry
facesentry demo -v          # FaceSentry: verify genuine vs every attack family
```

## License

MIT — see [`LICENSE`](LICENSE).
