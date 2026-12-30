"""Bounded local model discovery, runtime probes and advisory memory budgets."""

import json
import os
import re
import stat
from dataclasses import replace
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from threading import Event
from typing import Any

from . import hardware
from .backend import LlamaBench
from .config import BackendError, ConfigError, find_executable
from .core import InferenceConfiguration, ModelProfile
from .gguf import BLOCKS, GGUF, estimate
from .process import execute


def _defaults() -> list[Path]:
    home = Path.home()
    hub = Path(os.getenv("HF_HOME") or home / ".cache/huggingface") / "hub"
    ollama = Path(os.getenv("OLLAMA_MODELS") or home / ".ollama/models")
    return [
        Path.cwd() / "models",
        home / "models",
        home / ".lmstudio/models",
        home / ".cache/lm-studio/models",
        Path(os.getenv("HF_HUB_CACHE") or hub),
        ollama / "blobs",
    ]


def _scan(roots: list[Path]) -> tuple[dict[Path, int], bool]:
    # Bound directory entries as well as results. Never follow directory links.
    found: dict[Path, int] = {}
    remaining = 20_000
    incomplete = False
    for root in dict.fromkeys(roots or _defaults()):
        try:
            root = root.resolve(strict=True)
        except FileNotFoundError:
            incomplete |= bool(roots)
            continue
        except (OSError, RuntimeError):
            incomplete = True
            continue
        pending = [root]
        while pending:
            try:
                with os.scandir(pending.pop()) as entries:
                    for entry in entries:
                        if not remaining or len(found) >= 256:
                            return found, True
                        remaining -= 1
                        path = Path(entry.path)
                        if entry.is_dir(follow_symlinks=False):
                            if os.name != "nt" or not (
                                entry.stat(follow_symlinks=False).st_file_attributes
                                & stat.FILE_ATTRIBUTE_REPARSE_POINT
                            ):
                                pending.append(path)
                            continue
                        if path.suffix.lower() != ".gguf" and not re.fullmatch(
                            r"sha256-[0-9a-f]{64}", entry.name
                        ):
                            continue
                        try:
                            # HF snapshots commonly link to blobs within the cache.
                            target = path.resolve(strict=True)
                            if not target.is_relative_to(root) or not target.is_file():
                                continue
                            size = target.stat().st_size
                            with target.open("rb") as stream:
                                if size >= 24 and stream.read(4) == b"GGUF":
                                    found[target] = size
                        except (OSError, RuntimeError):
                            incomplete = True
            except OSError:
                incomplete = True
    return found, incomplete


def _ollama_models() -> list[str] | None:
    # Direct loopback only. Do not honor proxies, redirects or OLLAMA_HOST.
    client = HTTPConnection("127.0.0.1", 11434, timeout=1)
    try:
        client.request("GET", "/api/tags")
        with client.getresponse() as response:
            if response.status != 200:
                return None
            data = response.read((1 << 20) + 1)
            if len(data) > 1 << 20:
                return None
            models = json.loads(data)["models"]
            if isinstance(models, list) and all(
                isinstance(m, dict)
                and isinstance(m.get("name"), str)
                and 0 < len(m["name"]) <= 512
                and m["name"].isprintable()
                for m in models
            ):
                return sorted({m["name"] for m in models})
    except (OSError, HTTPException, ValueError, TypeError, KeyError, RecursionError):
        pass
    finally:
        client.close()
    return None


def _compatible(name: str, path: str | None) -> bool:
    if not path:
        return False
    try:
        if name == "llama-bench":
            flags = LlamaBench(Path(path)).capabilities().flags
            return all(
                flags.intersection(pair)
                for pair in [
                    ("-m", "--model"),
                    ("-r", "--repetitions"),
                    ("-p", "--n-prompt"),
                    ("-n", "--n-gen"),
                    ("-t", "--threads"),
                    ("-o", "--output"),
                ]
            )
        from .streaming import compatible_server

        out, err = execute([path, "--help"], 10, Event())
        return compatible_server(out + "\n" + err)
    except (BackendError, OSError, RuntimeError):
        return False


def discover(roots: list[Path]) -> dict[str, Any]:
    """Find candidate GGUFs and probe trusted PATH tools without loading a model."""
    found, truncated = _scan(roots)
    engines: dict[str, dict[str, Any]] = {}
    hints = []
    for name in ("llama-server", "llama-bench"):
        path = find_executable(name)
        engines[name] = {"path": path, "compatible": _compatible(name, path)}
        if not engines[name]["compatible"]:
            hints.append(f"Add a compatible trusted {name} build to PATH.")
    tags = _ollama_models()
    engines["ollama"] = {
        "path": find_executable("ollama"),
        "compatible": tags is not None,
        "models": tags or [],
    }
    if tags is None:
        hints.append(
            "For Ollama inventory, start a local Ollama service on 127.0.0.1:11434."
        )
    if not found:
        hints.append(
            "Specify a directory with a local, unsplit GGUF or put one in ./models."
        )
    else:
        hints.append("Check a candidate with infercaliper fit MODEL_PATH.")
        if engines["llama-server"]["compatible"]:
            hints.append(
                "Run infercaliper evaluate --model MODEL_PATH --output study.json for a paired CPU study."
            )
    if truncated:
        hints.append("Scan incomplete. Specify a smaller readable model directory.")
    return {
        "schema_version": 1,
        "models": [{"path": str(p), "size_bytes": found[p]} for p in sorted(found)],
        "engines": engines,
        "hints": hints,
        "truncated": truncated,
    }


def _budget(
    total: int | None, free: int | None, reserve: int, divisor: int
) -> int | None:
    if not total or free is None or not 0 <= free <= total:
        return None
    return max(0, free - max(reserve, total // divisor))


def advise(model: Path, contexts: list[int]) -> dict[str, Any]:
    """Estimate host and device fit for this file and illustrative alternatives."""
    if not 1 <= len(contexts) <= 32 or any(
        type(c) is not int or not 1 <= c <= 2**31 - 1 for c in contexts
    ):
        raise ConfigError("Provide 1–32 positive 32-bit context lengths.")
    profile = GGUF().inspect(model)
    metadata = dict(profile.metadata)
    layers = metadata.get(profile.architecture + ".block_count")
    limit = metadata.get(profile.architecture + ".context_length")
    ram = _budget(*hardware.memory(), 1 << 30, 10)
    cards = hardware.devices()
    card = cards[0] if cards and len(cards) == 1 and cards[0].index == 0 else None
    vram = _budget(card.total, card.free, 512 << 20, 5) if card else None
    temperature = card.temperature_c if card else None
    offloads = [0]
    if type(layers) is int and 0 < layers < 2**31 - 1:
        offloads.extend([max(1, layers // 2), layers + 1])

    def rows(candidate: ModelProfile) -> list[dict[str, Any]]:
        results = []
        for context in dict.fromkeys(contexts):
            for count in offloads:
                needs = estimate(candidate, InferenceConfiguration(1, context, count))
                cpu, gpu = needs["cpu"], needs["gpu"]
                fits: bool | None = None
                if type(limit) is int and context > limit:
                    fits, reason = False, "Exceeds declared model context."
                elif type(limit) is not int or cpu is None or ram is None:
                    reason = "Missing context limit, memory estimate or host telemetry."
                elif cpu > ram:
                    fits, reason = False, "Low RAM. Try a smaller model or context."
                elif count and (
                    temperature is None
                    or vram is None
                    or gpu is None
                    or "CUDA_VISIBLE_DEVICES" in os.environ
                ):
                    reason = (
                        "Require single unmapped CUDA0, telemetry and VRAM estimate."
                    )
                elif count and temperature is not None and not 0 <= temperature < 80:
                    fits, reason = False, "Unsafe GPU temperature."
                elif count and gpu is not None and vram is not None and gpu > vram:
                    fits, reason = False, "Low VRAM. Reduce GPU layers or context."
                else:
                    fits, reason = True, "Within estimated memory budgets."
                results.append(
                    {
                        "context": context,
                        "gpu_layers": count,
                        "estimated_bytes": needs,
                        "fits": fits,
                        "reason": reason,
                    }
                )
        return results

    scenarios = []
    if profile.parameters:
        for kind, name in [(2, "Q4_0"), (8, "Q8_0"), (1, "F16")]:
            block, width = BLOCKS[kind]
            size = (profile.parameters + block - 1) // block * width
            scenarios.append(
                {
                    "quantization": name,
                    "weights_bytes": size,
                    "rows": rows(replace(profile, size=size)),
                }
            )
    return {
        "schema_version": 1,
        "evidence": "estimate",
        "path": str(profile.path),
        "architecture": profile.architecture,
        "parameters": profile.parameters,
        "quantization": metadata.get("quantization"),
        "context_limit": limit,
        "ram_budget_bytes": ram,
        "vram_budget_bytes": vram,
        "rows": rows(profile),
        "quantization_scenarios": scenarios,
        "uncertainty": (
            "Heuristic memory estimates with 25% margin and host/device reserves. "
            "Scenarios assume uniformly encoded weights, excluding metadata, padding "
            "and mixed tensor types. Actual files, runtime support, speed and quality "
            "require separate verification."
        ),
    }
