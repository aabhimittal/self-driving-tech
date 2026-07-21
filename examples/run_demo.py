"""Runnable end-to-end NAPC demo.

Runs the full perceive -> fuse -> plan -> control loop against the simulated
vehicle and synthetic sensors, then prints a summary and the ego trajectory.
Works with zero optional dependencies (uses the mock edge backend), so it is a
good first thing to run after cloning:

    python examples/run_demo.py
    python examples/run_demo.py --config configs/adas_single_cam.yaml --cycles 40
"""

from __future__ import annotations

import argparse

from napc.config.schema import PipelineConfig, build_pipeline, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="NAPC end-to-end demo")
    parser.add_argument("--config", help="Path to a YAML pipeline config")
    parser.add_argument("--cycles", type=int, default=30)
    parser.add_argument("--backend", help="Override inference backend")
    args = parser.parse_args()

    if args.config:
        config = load_config(args.config)
    else:
        config = PipelineConfig()
    if args.backend:
        config.backend = args.backend

    pipe = build_pipeline(config)
    print(f"Backend: {pipe.perceiver.backend.name}  |  "
          f"target {pipe.target_hz:.0f} Hz  |  "
          f"budget {pipe.compute_budget_ms:.0f} ms")

    results = pipe.run(cycles=args.cycles)

    print(f"\nRan {len(results)} cycles.")
    print(f"Mean latency : {pipe.telemetry.mean_latency_ms:6.2f} ms")
    print(f"p95 latency  : {pipe.telemetry.p95_latency_ms:6.2f} ms")
    final = pipe.vehicle.read_state()
    print(f"\nFinal ego pose: x={final.x:6.2f} m  y={final.y:6.2f} m  "
          f"heading={final.heading:6.3f} rad  speed={final.speed:5.2f} m/s")

    last = results[-1]
    print(f"\nLast cycle: {last.meta['n_tracks']} tracks, "
          f"{last.meta['planner']['n_candidates']} trajectory candidates.")
    w = last.meta["planner"].get("weights")
    if w:
        print(f"Adaptive cost weights [progress, comfort, safety, lane]: "
              f"{[round(v, 2) for v in w]}")


if __name__ == "__main__":
    main()
