---
name: napc-dev
description: >-
  Develop, extend, debug, and integrate hardware with the NAPC (Neural Adaptive
  Path Computing) self-driving stack in this repository. Use this skill whenever
  the task touches the `napc/` package or the autonomy pipeline — adding or
  wiring up a camera/lidar/radar or other imaging sensor, writing an inference
  backend (ONNX / TensorRT / TFLite / OpenVINO), porting to a new car or
  drive-by-wire bus, changing the perception / fusion / planning / control /
  runtime stages, tuning the adaptive planner or its cost weights, adding a
  vehicle profile or YAML config, or diagnosing why the demo, the control loop,
  or a cycle's latency behaves unexpectedly. Trigger this even when the user
  doesn't name NAPC by name but is clearly working on this self-driving system,
  edge-inference autonomy code, sensor fusion, motion planning, or car hardware
  integration in this repo. When in doubt and the work is in `napc/`, use it.
---

# Developing the NAPC self-driving stack

NAPC (Neural Adaptive Path Computing) is a hardware-agnostic, edge-compute
autonomy pipeline. Its defining property is that it stays **portable** and
**inspectable**: every stage talks to a small set of interfaces, and new
hardware is onboarded by writing thin adapters — never by editing perception,
planning, or control. Your primary job when using this skill is to preserve that
property. If a change would make the core import a specific ML framework, or make
a pipeline stage depend on a specific car or sensor, that is almost always the
wrong seam — step back and add an adapter instead.

## Orient first

Read [`docs/architecture.md`](../../../docs/architecture.md) before non-trivial
changes — it has the stage-by-stage data flow. The whole pipeline runs on the
dependency-free **mock** backend, so you can always reproduce behaviour with:

```bash
pip install -e ".[dev]"
pytest -q                      # fast, deterministic (seeded RNG, virtual clocks)
python examples/run_demo.py    # the full closed loop
```

Every stage exchanges the plain dataclasses in `napc/types.py`. When you need to
understand a data shape, read that file first — it is the shared vocabulary.

## The three extension seams

Almost every "add hardware X" or "support runtime Y" request is one of these.
Full runnable templates live in
[`docs/hardware_integration.md`](../../../docs/hardware_integration.md); the
short version:

1. **Imaging sensor** → subclass `Sensor` in `napc/sensors/base.py`, implement
   `read(timestamp) -> Frame`. Declare calibration extrinsics so fusion can
   place detections in the ego frame.
2. **Inference backend** → implement `EdgeBackend` (`load`, `infer`) in a new
   module, then `register_backend(name, factory)`. Import the heavyweight
   runtime *lazily inside `load`*, never at module top level — that is what lets
   the core stay installable without a GPU. Return outputs named `boxes`,
   `scores`, `classes`, and optionally `drivable`.
3. **Vehicle / drive-by-wire** → implement `VehicleInterface` (`apply`,
   `read_state`) and describe the platform with a `VehicleProfile`. Commands
   arrive normalised (`steer ∈ [-1,1]`, `throttle`/`brake ∈ [0,1]`) and
   pre-clamped to the profile — map them onto your bus in `apply`.

After adding an adapter, prefer wiring it through a YAML config (see `configs/`)
and `build_pipeline`, rather than hard-wiring it in the runtime.

## Working on the planner (the "Neural Adaptive" part)

The planner in `napc/planning/napc_planner.py` samples feasible trajectories and
scores them with a weighted sum of **auditable** classical costs (progress,
comfort, safety, lane-keeping). The neural adaptation is *only* in the weights: a
`ContextPolicy` reads the `WorldModel` and re-weights those costs per instant.

Keep that boundary. If asked to "make the planner smarter", the right move is
usually a better `ContextPolicy` (or a learned one — any callable
`(WorldModel, Pose) -> CostWeights` drops in), **not** having a network emit raw
steering. That boundary is what keeps the system verifiable and lets it fall back
to sane classical behaviour when the policy head is unavailable. If you must add
a new cost term, add it to both the sampler's scoring and `CostWeights` together,
and keep it interpretable.

## Non-negotiables (safety + portability)

These reflect real invariants of the system — explain them if you change
anything nearby:

- **The control loop must not miss its deadline.** The runtime enforces
  `compute_budget_ms` and degrades planner fidelity (fewer samples) under load,
  because a late command is a hazard. Don't add unbounded work to `Pipeline.step`.
- **Commands are normalised and clamped.** Never actuate raw physical units from
  the controller; the HAL/profile owns the mapping and the limits.
- **The core stays dependency-light** (`numpy`, optional `pyyaml`). Heavyweight
  deps live behind `EdgeBackend` and load lazily.
- **Keep tests deterministic.** Use seeded RNG and virtual clocks like the
  existing suite; add coverage under `tests/` for any new component.

## Definition of done

For any change: `pytest -q` passes, `python examples/run_demo.py` runs clean, new
public APIs have docstrings that explain the *why*, and — if you added hardware
support — there's a short runnable example or config demonstrating it.
