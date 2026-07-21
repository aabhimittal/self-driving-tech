"""Backend-agnostic edge inference runtime.

The whole point of NAPC is that the *same* perception and planning code runs on
whatever silicon a given car happens to ship — a laptop-class dev box, an
NVIDIA Orin, a Qualcomm Ride SoC, an Intel/OpenVINO unit, or a bare CPU. We get
there by never importing a concrete ML framework in the pipeline. Instead the
pipeline talks to an :class:`EdgeBackend` interface, and a small registry picks
the best concrete backend available at runtime.

Concrete backends (ONNX Runtime, TensorRT, TFLite, OpenVINO) live behind the
same three methods. When none of the optional heavyweight dependencies are
installed, the :class:`MockBackend` provides a deterministic stand-in so that
the entire system remains importable, testable, and demo-able anywhere.
"""

from __future__ import annotations

import abc
import hashlib
from typing import Callable

import numpy as np


class EdgeBackend(abc.ABC):
    """Minimal contract every inference backend must satisfy."""

    #: Human-readable backend name, used in telemetry and model-registry logs.
    name: str = "abstract"

    @abc.abstractmethod
    def load(self, model_path: str, **kwargs) -> None:
        """Load a serialized model from disk (or a URI) into the accelerator."""

    @abc.abstractmethod
    def infer(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Run a forward pass and return named output tensors."""

    def warmup(self, sample: dict[str, np.ndarray], iterations: int = 3) -> None:
        """Prime kernels/allocators so the first real frame isn't a latency spike."""
        for _ in range(iterations):
            self.infer(sample)


class MockBackend(EdgeBackend):
    """Deterministic reference backend with zero heavyweight dependencies.

    It fabricates plausible, *stable* outputs by hashing the input tensor, so
    tests and demos are reproducible without any real model weights. The shapes
    it returns match what the perception heads expect, which keeps the rest of
    the pipeline exercised end-to-end.
    """

    name = "mock"

    def __init__(self, seed: int = 0):
        self._seed = seed
        self._model_id = "unloaded"

    def load(self, model_path: str, **kwargs) -> None:
        self._model_id = model_path

    def _rng_for(self, inputs: dict[str, np.ndarray]) -> np.random.Generator:
        h = hashlib.sha256(str(self._seed).encode())
        for k in sorted(inputs):
            arr = np.ascontiguousarray(inputs[k])
            h.update(k.encode())
            # Hash a downsampled fingerprint so it's fast but input-sensitive.
            h.update(arr.ravel()[::max(1, arr.size // 256)].tobytes())
        return np.random.default_rng(int.from_bytes(h.digest()[:8], "little"))

    def infer(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        rng = self._rng_for(inputs)
        image = next(iter(inputs.values()))
        h, w = (image.shape[0], image.shape[1]) if image.ndim >= 2 else (100, 100)
        n = int(rng.integers(0, 5))
        boxes = np.zeros((n, 4), dtype=np.float32)
        scores = np.zeros((n,), dtype=np.float32)
        classes = np.zeros((n,), dtype=np.int64)
        for i in range(n):
            cx, cy = rng.uniform(0.1, 0.9) * w, rng.uniform(0.3, 0.9) * h
            bw, bh = rng.uniform(0.05, 0.2) * w, rng.uniform(0.05, 0.2) * h
            boxes[i] = [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]
            scores[i] = rng.uniform(0.55, 0.98)
            classes[i] = rng.integers(0, 4)
        # A coarse drivable-space heatmap, biased toward "free" ahead.
        drivable = rng.uniform(0.4, 1.0, size=(24, 24)).astype(np.float32)
        return {
            "boxes": boxes,
            "scores": scores,
            "classes": classes,
            "drivable": drivable,
        }


# --- Backend registry -------------------------------------------------------

_BACKENDS: dict[str, Callable[[], EdgeBackend]] = {"mock": MockBackend}


def register_backend(name: str, factory: Callable[[], EdgeBackend]) -> None:
    """Register a concrete backend factory under ``name``.

    Concrete backends (e.g. an ONNX Runtime wrapper) call this at import time so
    that :func:`select_backend` can discover them without the core package ever
    importing their heavyweight dependencies.
    """
    _BACKENDS[name] = factory


def available_backends() -> list[str]:
    return sorted(_BACKENDS)


def select_backend(preferred: str | None = None) -> EdgeBackend:
    """Return the best available backend.

    If ``preferred`` is given and registered, it wins. Otherwise we fall back
    through the registry, ending at the always-present mock backend so callers
    never have to special-case a missing accelerator.
    """
    if preferred and preferred in _BACKENDS:
        return _BACKENDS[preferred]()
    for name in ("tensorrt", "onnxruntime", "openvino", "tflite"):
        if name in _BACKENDS:
            return _BACKENDS[name]()
    return _BACKENDS["mock"]()
