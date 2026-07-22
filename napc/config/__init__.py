"""Declarative configuration."""
from .schema import PipelineConfig, SensorConfig, build_pipeline, load_config

__all__ = ["PipelineConfig", "SensorConfig", "build_pipeline", "load_config"]
