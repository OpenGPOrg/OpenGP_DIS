"""Backend registry for multi-backend benchmarking."""

from __future__ import annotations

from .base import BenchmarkBackend
from .ik_llama_cpp import IkLlamaCppBackend
from .llama_cpp import LlamaCppBackend
from .mesh_llm import MeshLlmBackend
from .opengp import OpenGPBackend

BACKEND_REGISTRY: dict[str, type[BenchmarkBackend]] = {
    "opengp": OpenGPBackend,
    "llama_cpp": LlamaCppBackend,
    "ik_llama_cpp": IkLlamaCppBackend,
    "mesh_llm": MeshLlmBackend,
}

DEFAULT_BACKEND_ORDER = ("opengp", "llama_cpp", "ik_llama_cpp", "mesh_llm")


def get_backend(name: str) -> BenchmarkBackend | None:
    cls = BACKEND_REGISTRY.get(name)
    return cls() if cls is not None else None
