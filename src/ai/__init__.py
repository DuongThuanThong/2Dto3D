"""
src/ai/__init__.py — Gói PHẦN AI.
"""
from .depth_providers import (
    build_depth_provider,
    depth_synthetic,
    depth_gradio_client,
    depth_torch,
)
from .model_zoo import DepthAnythingWrapper, build_depth_model, run_depth_model

__all__ = [
    "build_depth_provider",
    "depth_synthetic",
    "depth_gradio_client",
    "depth_torch",
    "DepthAnythingWrapper",
    "build_depth_model",
    "run_depth_model",
]