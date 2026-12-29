"""Local, synchronous Python API. No command parsing, logging setup or rendering."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Literal, NotRequired, TypedDict, cast

from . import experiments, records
from .backend import LlamaBench
from .config import ConfigError, load_config
from .core import BackendCapabilities, HardwareProfile, ModelProfile
from .gguf import GGUF
from .hardware import LocalHardware
from .measurements import Record
from .workloads import Workload

File = str | Path
Format = Literal["json", "manifest", "csv", "markdown", "yaml", "html"]


class Experiment(TypedDict):
    """Local journal snapshot. May contain paths, commands and raw observations."""

    id: str
    created: str
    schema_version: int
    status: str
    compatibility: Record
    resolved_space: NotRequired[list[Record]]
    summary: Record | None
    attempts: list[Record]


def scan_hardware() -> HardwareProfile:
    return LocalHardware().detect()


def inspect_backend(backend: File) -> BackendCapabilities:
    """Probe a caller-selected, trusted local llama-bench executable."""
    return LlamaBench(Path(backend)).capabilities()


def inspect_model(model: File) -> ModelProfile:
    return GGUF().inspect(Path(model))


class Client:
    """Operate on one SQLite journal. Inference requires explicit local files."""

    def __init__(self, database: File | None = None):
        self.database = (
            Path(database)
            if database is not None
            else load_config().data_dir / "experiments.db"
        )

    def list_runs(self) -> list[Record]:
        return records.list_runs(self.database)

    def _read(self, key: str) -> Record:
        return experiments.read(self.database, records.resolve(self.database, key))

    def load(self, key: str = "latest") -> Experiment:
        return cast(Experiment, self._read(key))

    def report(self, key: str = "latest") -> Record:
        return records.report(self._read(key))

    def compare(
        self, reference: str, other: str, *, threshold_pct: float = 5.0
    ) -> Record:
        return records.compare(self._read(reference), self._read(other), threshold_pct)

    def export(self, key: str, fmt: Format = "json") -> str:
        """Return portable text without writing or overwriting a destination."""
        data = records.export(self._read(key), fmt)
        return (
            data
            if isinstance(data, str)
            else json.dumps(data, indent=2, allow_nan=False) + "\n"
        )

    def benchmark(
        self,
        workload: Workload,
        *,
        model: File,
        backend: File,
        cpu_reference: bool = False,
        allow_cuda: bool = False,
        on_start: Callable[[str], None] | None = None,
    ) -> Experiment:
        return self._execute(
            workload, model, backend, cpu_reference, allow_cuda, None, None, on_start
        )

    def optimize(
        self,
        workload: Workload,
        *,
        model: File,
        backend: File,
        strategy: Literal[
            "adaptive", "random", "grid", "compare", "hardware"
        ] = "adaptive",
        objective: Literal["decode", "prefill", "time", "ram"] = "decode",
        trials: int = 4,
        finalists: int = 1,
        allow_cuda: bool = False,
        max_ram_bytes: int | None = None,
        max_vram_bytes: int | None = None,
        max_temperature_c: int | None = None,
        max_step_seconds: float | None = None,
        on_start: Callable[[str], None] | None = None,
    ) -> Experiment:
        limits = {
            "ram": max_ram_bytes,
            "used_bytes": max_vram_bytes,
            "temperature_c": max_temperature_c,
        }
        plan = {
            "version": 1,
            "strategy": strategy,
            "objective": objective,
            "trials": trials,
            "finalists": finalists,
            "cuda": allow_cuda,
            "max_step": max_step_seconds,
            "limits": {k: v for k, v in limits.items() if v is not None},
        }
        return self._execute(
            workload, model, backend, False, allow_cuda, plan, None, on_start
        )

    def reproduce(
        self,
        manifest: File,
        *,
        model: File,
        backend: File,
        allow_cuda: bool = False,
        on_start: Callable[[str], None] | None = None,
    ) -> Experiment:
        """Start a fresh experiment from portable JSON and locally supplied files."""
        from .runs import read_manifest

        return self._saved(
            read_manifest(Path(manifest)), model, backend, allow_cuda, None, on_start
        )

    def resume(
        self,
        key: str,
        *,
        model: File,
        backend: File,
        allow_cuda: bool = False,
        on_start: Callable[[str], None] | None = None,
    ) -> Experiment:
        """Continue an interrupted experiment with the runner's compatibility checks."""
        row = self._read(key)
        if row["status"] not in ("running", "interrupted"):
            raise ConfigError("Only interrupted experiments can resume.")
        return self._saved(row, model, backend, allow_cuda, row["id"], on_start)

    def _saved(
        self,
        row: Record,
        model: File,
        backend: File,
        allow_cuda: bool,
        resume: str | None,
        on_start: Callable[[str], None] | None,
    ) -> Experiment:
        from .runs import load_spec

        workload, plan = load_spec(row, Path(model), Path(backend), allow_cuda)
        cpu = row["compatibility"]["baseline"] == "cpu-reference"
        return self._execute(
            workload, model, backend, cpu, allow_cuda, plan, resume, on_start
        )

    def _execute(
        self,
        workload: Workload,
        model: File,
        backend: File,
        cpu_reference: bool,
        allow_cuda: bool,
        plan: Record | None,
        resume: str | None,
        on_start: Callable[[str], None] | None,
    ) -> Experiment:
        from . import baseline, optimization, optimize

        if not isinstance(workload, Workload):
            raise ConfigError("Expected a Workload.")
        if type(allow_cuda) is not bool or type(cpu_reference) is not bool:
            raise ConfigError("Device options must be booleans.")
        if on_start is not None and not callable(on_start):
            raise ConfigError("Expected an on_start callback.")
        if plan is None:
            result = baseline.run(
                Path(model),
                Path(backend),
                self.database,
                workload,
                cpu_reference=cpu_reference,
                allow_cuda=allow_cuda,
                resume=resume,
                on_start=on_start,
            )
        else:
            optimize.validate(workload, plan)
            result = optimization.run(
                Path(model),
                Path(backend),
                self.database,
                workload,
                plan,
                resume,
                on_start if on_start is not None else lambda key: None,
            )
        return self.load(result["id"])
