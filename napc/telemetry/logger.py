"""Lightweight telemetry for the runtime loop.

Autonomy systems are only trustworthy if you can see what they did. Telemetry
here is intentionally minimal and dependency-free: it keeps rolling latency
statistics and the last N cycle results in memory, and can emit structured JSON
lines for offline analysis. It is safe to leave enabled on the edge because it
never allocates unboundedly.
"""

from __future__ import annotations

import json
from collections import deque
from typing import TYPE_CHECKING, Optional, TextIO

if TYPE_CHECKING:  # avoid a runtime import cycle with the runtime module
    from ..runtime.pipeline import CycleResult


class Telemetry:
    def __init__(self, history: int = 200, sink: Optional[TextIO] = None):
        self.results: deque = deque(maxlen=history)
        self.sink = sink
        self._latencies: deque = deque(maxlen=history)

    def record(self, result: "CycleResult") -> None:
        self.results.append(result)
        self._latencies.append(result.latency_ms)
        if self.sink is not None:
            self.sink.write(json.dumps(self.summarize(result)) + "\n")

    @staticmethod
    def summarize(result: "CycleResult") -> dict:
        return {
            "t": round(result.timestamp, 4),
            "latency_ms": round(result.latency_ms, 3),
            "steer": round(result.command.steer, 4),
            "throttle": round(result.command.throttle, 4),
            "brake": round(result.command.brake, 4),
            **result.meta,
        }

    @property
    def mean_latency_ms(self) -> float:
        return sum(self._latencies) / len(self._latencies) if self._latencies else 0.0

    @property
    def p95_latency_ms(self) -> float:
        if not self._latencies:
            return 0.0
        s = sorted(self._latencies)
        return s[min(len(s) - 1, int(0.95 * len(s)))]
