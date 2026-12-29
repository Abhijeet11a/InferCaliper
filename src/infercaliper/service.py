from dataclasses import asdict
from pathlib import Path

from .backend import LlamaBench
from .core import InferenceConfiguration, WorkloadDefinition
from .gguf import GGUF, estimate
from .hardware import LocalHardware


def diagnostics(
    command: str, path: Path | None, backend: Path | None, timeout: float, layers: int
) -> dict[str, object]:
    if command == "hardware":
        return asdict(LocalHardware().detect())
    if command == "backend":
        capabilities = asdict(LlamaBench(backend).capabilities())
        capabilities["flags"] = sorted(capabilities["flags"])
        return capabilities
    assert path is not None
    model = GGUF().inspect(path)
    config = InferenceConfiguration(1, 32, layers)
    result = asdict(model)
    result["path"] = str(model.path)
    result["metadata"] = dict(model.metadata)
    result["configuration"] = asdict(config)
    result["estimated_bytes"] = estimate(model, config)
    if command == "smoke":
        trial = LlamaBench(backend, timeout).run(
            model, config, WorkloadDefinition(0, 8, 0)
        )
        result["trial"] = asdict(trial)
    return result
