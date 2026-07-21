"""Edge inference: backend-agnostic runtime and registry."""
from .backend import (
    EdgeBackend,
    MockBackend,
    available_backends,
    register_backend,
    select_backend,
)

__all__ = [
    "EdgeBackend",
    "MockBackend",
    "available_backends",
    "register_backend",
    "select_backend",
]
