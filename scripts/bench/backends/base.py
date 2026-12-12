"""Abstract base class for benchmarked inference backends."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..types import BackendSummary, BenchmarkConfig


class BenchmarkBackend(ABC):
    name: str = ""
    supported_devices: set[str] = {"cpu", "gpu", "auto"}

    def supports_device(self, device: str) -> bool:
        return device in self.supported_devices

    @abstractmethod
    def run(self, config: BenchmarkConfig) -> BackendSummary:
        """Execute warmup + measured iterations and return a BackendSummary."""
