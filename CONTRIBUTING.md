# Contributing to NAPC

Thanks for your interest in improving NAPC. This project aims to stay small,
inspectable, and runnable anywhere — please keep that spirit in mind.

## Development setup

```bash
git clone https://github.com/aabhimittal/self-driving-tech
cd self-driving-tech
pip install -e ".[dev]"
pytest -q
python examples/run_demo.py
```

The full pipeline runs on the CPU-only **mock** inference backend, so you never
need a GPU or model weights to develop or run the tests.

## Ground rules

- **Keep the core dependency-light.** `napc/` depends only on `numpy` (+ optional
  `pyyaml` for configs). Heavyweight ML runtimes must live behind an
  `EdgeBackend` and be imported lazily, never at package import time.
- **Extend at the seams, not in the middle.** New hardware = a new `Sensor`,
  `EdgeBackend`, or `VehicleInterface` adapter. Perception/planning/control code
  should not need to change to support new devices — see
  [`docs/hardware_integration.md`](docs/hardware_integration.md).
- **Add a test.** Every new component or behaviour gets coverage under
  `tests/`. The suite is fast and deterministic (virtual clocks, seeded RNG) —
  keep it that way.
- **Explain the *why*** in docstrings, especially for anything safety-relevant
  (compute budget, command clamping, fallback behaviour).

## Before opening a PR

1. `pytest -q` passes.
2. `python examples/run_demo.py` runs clean.
3. New public APIs have docstrings and, where useful, an example.

## Working with Claude / AI assistants

This repo ships a Claude skill at
[`.claude/skills/napc-dev/`](.claude/skills/napc-dev) that teaches an assistant
the architecture and the correct extension patterns. If you use Claude Code,
it will pick the skill up automatically.
