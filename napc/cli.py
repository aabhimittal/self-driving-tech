"""Console entry point: ``napc-demo``.

A thin wrapper around the example loop so the stack can be exercised straight
from an installed package without cloning the examples directory.
"""

from __future__ import annotations

import argparse

from .config.schema import PipelineConfig, build_pipeline, load_config


def main() -> None:
    parser = argparse.ArgumentParser(prog="napc-demo",
                                     description="Run the NAPC self-driving loop")
    parser.add_argument("--config", help="Path to a YAML pipeline config")
    parser.add_argument("--cycles", type=int, default=30)
    parser.add_argument("--backend", help="Override inference backend")
    args = parser.parse_args()

    config = load_config(args.config) if args.config else PipelineConfig()
    if args.backend:
        config.backend = args.backend

    pipe = build_pipeline(config)
    print(f"Backend: {pipe.perceiver.backend.name} | {pipe.target_hz:.0f} Hz")
    pipe.run(cycles=args.cycles)
    final = pipe.vehicle.read_state()
    print(f"Ran {args.cycles} cycles | mean latency "
          f"{pipe.telemetry.mean_latency_ms:.2f} ms")
    print(f"Final pose: x={final.x:.2f} y={final.y:.2f} speed={final.speed:.2f}")


if __name__ == "__main__":
    main()
