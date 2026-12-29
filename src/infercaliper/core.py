"""Local inference contracts. Memory in bytes, durations in seconds."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol


@dataclass(frozen=True)
class GPU:
    index: int
    name: str
    vendor: str
    driver: str | None = None
    compute: str | None = None
    total: int | None = None
    free: int | None = None
    utilization_pct: int | None = None
    temperature_c: int | None = None
    watts: float | None = None
    clock_mhz: int | None = None
    used_bytes: int | None = None


@dataclass(frozen=True)
class HardwareProfile:
    cpu: str
    logical_threads: int | None
    available_ram: int | None
    free_vram: int | None = None
    os: str = ""
    architecture: str = ""
    manufacturer: str | None = None
    physical_cores: int | None = None
    instructions: tuple[str, ...] | None = None
    total_ram: int | None = None
    gpus: tuple[GPU, ...] | None = None


@dataclass(frozen=True)
class ModelProfile:
    path: Path
    sha256: str
    architecture: str
    size: int = 0
    parameters: int | None = None
    metadata: tuple[tuple[str, str | int | float | bool], ...] = ()


@dataclass(frozen=True)
class BackendCapabilities:
    build: str
    flags: frozenset[str]
    executable: str = ""
    commit: str | None = None
    cuda_devices: tuple[str, ...] | None = None


@dataclass(frozen=True)
class InferenceConfiguration:
    threads: int
    context: int
    gpu_layers: int = 0

    def __post_init__(self) -> None:
        if min(self.threads, self.context) < 1 or self.gpu_layers < 0:
            raise ValueError("Invalid thread, context or GPU layer count")


@dataclass(frozen=True)
class WorkloadDefinition:
    prompt_tokens: int
    generation_tokens: int
    seed: int


@dataclass(frozen=True)
class BenchmarkResult:
    configuration: InferenceConfiguration
    tokens_per_second: tuple[float, ...]
    peak_vram: int | None


@dataclass(frozen=True)
class OptimizationResult:
    baseline: BenchmarkResult
    trials: tuple[BenchmarkResult, ...]
    winner: BenchmarkResult | None


@dataclass(frozen=True)
class ExperimentManifest:
    hardware: HardwareProfile
    model: ModelProfile
    backend: BackendCapabilities
    workload: WorkloadDefinition
    result: OptimizationResult
    schema_version: Literal[1] = 1


class HardwareDetector(Protocol):
    def detect(self) -> HardwareProfile: ...


class ModelInspector(Protocol):
    def inspect(self, path: Path) -> ModelProfile: ...


class InferenceBackend(Protocol):
    def capabilities(self) -> BackendCapabilities: ...
    def run(
        self,
        model: ModelProfile,
        configuration: InferenceConfiguration,
        workload: WorkloadDefinition,
    ) -> BenchmarkResult: ...


class BenchmarkRunner(Protocol):
    def benchmark(
        self,
        backend: InferenceBackend,
        model: ModelProfile,
        configuration: InferenceConfiguration,
        workload: WorkloadDefinition,
    ) -> BenchmarkResult: ...


class ResourceMonitor(Protocol):
    def sample(self, pid: int) -> dict[str, int | None]: ...


class ConstraintEvaluator(Protocol):
    def accepts(self, result: BenchmarkResult) -> bool: ...


class SearchStrategy(Protocol):
    def suggest(
        self, history: tuple[BenchmarkResult, ...]
    ) -> InferenceConfiguration | None: ...


class OptimizationObjective(Protocol):
    def score(self, result: BenchmarkResult) -> float: ...


class ExperimentRepository(Protocol):
    def save(self, manifest: ExperimentManifest) -> str: ...
    def load(self, key: str) -> ExperimentManifest: ...


class ReportGenerator(Protocol):
    def render(self, manifest: ExperimentManifest) -> str: ...
