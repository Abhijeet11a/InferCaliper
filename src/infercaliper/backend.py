"""Local llama-bench adapter for a single generation smoke test."""

import json
import math
import os
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from threading import Event

from platformdirs import user_cache_path

from . import hardware
from .config import BackendError, find_executable
from .core import (
    BackendCapabilities,
    BenchmarkResult,
    InferenceConfiguration,
    ModelProfile,
    WorkloadDefinition,
)
from .gguf import estimate
from .process import execute


@contextmanager
def gpu_lock(index: int) -> Iterator[None]:
    # Keep the inode stable. Closing releases the OS lock even on a crash.
    try:
        directory = user_cache_path("infercaliper", appauthor=False)
        directory.mkdir(parents=True, exist_ok=True)
        file = (directory / f"gpu-{index}.lock").open("a+b")
    except OSError:
        raise BackendError("Cannot open GPU lock.") from None
    with file:
        try:
            file.seek(0)
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise BackendError("GPU busy or lock unavailable.") from None
        yield


def parse(output: str, tokens: int, layers: int) -> tuple[float, ...]:
    try:
        rows = json.loads(output)
        if isinstance(rows, list) and len(rows) == 1:
            row = rows[0]
            if (
                row["n_gen"] == tokens
                and row["n_prompt"] == 0
                and row["n_gpu_layers"] == layers
            ):
                samples = row["samples_ts"]
                if (
                    isinstance(samples, list)
                    and len(samples) == 1
                    and all(
                        type(x) in (float, int) and math.isfinite(x) and x > 0
                        for x in samples
                    )
                ):
                    return tuple(map(float, samples))
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
        pass
    raise BackendError("Invalid llama-bench JSON or mismatched workload.")


class LlamaBench:
    def __init__(
        self, path: Path | None = None, timeout: float = 30, cancel: Event | None = None
    ):
        found = str(path) if path else find_executable("llama-bench")
        if not found:
            raise BackendError(
                "llama-bench missing. Provide --backend or add a trusted build to PATH."
            )
        exe = Path(found).resolve()
        if (
            not exe.is_file()
            or not os.access(exe, os.X_OK)
            or (sys.platform == "win32" and exe.suffix.lower() != ".exe")
        ):
            raise BackendError(
                "Invalid executable. Select a trusted local llama-bench binary."
            )
        if not 0 < timeout <= 3600:
            raise BackendError("Timeout must be positive and at most 3600 seconds.")
        self.exe = str(exe)
        self.timeout = timeout
        self.cancel = cancel or Event()
        self.stopped = False

    def probe(self, flag: str) -> str:
        out, err = execute([self.exe, flag], 10, self.cancel)
        return out + "\n" + err

    def capabilities(self) -> BackendCapabilities:
        help_text = self.probe("--help")
        declarations = re.findall(
            r"(?m)^[ \t]*(--?[a-zA-Z][\w-]*)(?:,[ \t]*(--?[\w-]+))?(?=\s|$)", help_text
        )
        flags = frozenset(flag for pair in declarations for flag in pair if flag)
        if not flags.intersection(
            {"-ngl", "--n-gpu-layers", "--gpu-layers"}
        ) or not re.search(r"(?m)^.*(?:-o\b|--output\b).*\bjson\b", help_text):
            raise BackendError(
                "Incompatible llama-bench. Need JSON output and GPU layer controls."
            )
        version = self.probe("--version") if "--version" in flags else help_text
        build = re.search(
            r"(?im)^(?:llama[-_ ]bench\s+)?(?:version|build)\s*:?\s*([^\n]{1,120})",
            version,
        )
        commit = re.search(r"\b[0-9a-fA-F]{7,40}\b", version)
        devices = None
        if "--list-devices" in flags:
            listing = self.probe("--list-devices")
            devices = tuple(re.findall(r"(?m)^\s*(CUDA\d+):", listing))
        return BackendCapabilities(
            build[1].strip() if build else "unknown",
            flags,
            self.exe,
            commit[0] if commit else None,
            devices,
        )

    def run(
        self,
        model: ModelProfile,
        configuration: InferenceConfiguration,
        workload: WorkloadDefinition,
    ) -> BenchmarkResult:
        if self.stopped:
            raise BackendError("Previous trial failed. Review safety before retrying.")
        self.stopped = True
        c = configuration
        n = workload.generation_tokens
        if (
            workload.prompt_tokens
            or workload.seed
            or not 1 <= n <= c.context
            or c.threads > (os.cpu_count() or 1)
        ):
            raise BackendError(
                "Use generation only, seed 0 (backend default), valid context and available threads."
            )
        limit = dict(model.metadata).get(model.architecture + ".context_length")
        if type(limit) == int and c.context > limit:
            raise BackendError("Context exceeds model limit.")
        estimates = estimate(model, c)
        if "," in str(model.path):
            raise BackendError(
                "Use a model path without commas. llama-bench splits model lists."
            )
        layers = dict(model.metadata).get(model.architecture + ".block_count")
        if c.gpu_layers and (
            type(layers) != int or c.gpu_layers > min(layers + 1, 2147483647)
        ):
            raise BackendError("GPU layer count exceeds model capacity.")
        caps = self.capabilities()
        args = [self.exe]

        def option(value: object, *aliases: str) -> None:
            for flag in aliases:
                if flag in caps.flags:
                    args.extend([flag, str(value)])
                    return
            raise BackendError(f"Backend lacks required option {aliases[0]}.")

        option(model.path, "-m", "--model")
        option("json", "-o", "--output")
        option(1, "-r", "--repetitions")
        option(0, "-p", "--n-prompt")
        option(n, "-n", "--n-gen")
        option(c.threads, "-t", "--threads")
        option(c.gpu_layers, "-ngl", "--n-gpu-layers", "--gpu-layers")
        env = os.environ.copy()
        gpu = bool(c.gpu_layers)
        if gpu:
            if caps.cuda_devices != ("CUDA0",) or "CUDA_VISIBLE_DEVICES" in env:
                raise BackendError("Require one visible, unmapped CUDA0 device.")
            option("CUDA0", "--device", "-dev")
        else:
            env["CUDA_VISIBLE_DEVICES"] = ""
            if caps.flags.intersection({"--device", "-dev"}):
                option("none", "--device", "-dev")

        def check(initial: bool = False) -> None:
            total, free = hardware.memory()
            cpu = estimates["cpu"]
            if (
                total is None
                or free is None
                or cpu is None
                or free < max(1 << 30, total // 10) + (cpu if initial else 0)
            ):
                raise BackendError(
                    "Insufficient RAM headroom or unknown memory estimate."
                )
            if gpu:
                cards = hardware.devices()
                if not cards or len(cards) != 1 or cards[0].index != 0:
                    raise BackendError("Cannot verify single GPU telemetry.")
                card = cards[0]
                need = estimates["gpu"]
                if card.temperature_c is None or not 0 <= card.temperature_c < 80:
                    raise BackendError("GPU temperature unsafe or unknown.")
                if (
                    need is None
                    or card.free is None
                    or not card.total
                    or card.free
                    < max(512 << 20, card.total // 5) + (need if initial else 0)
                ):
                    raise BackendError("GPU memory headroom insufficient or unknown.")

        with gpu_lock(0) if gpu else nullcontext():
            check(True)
            output, _ = execute(args, self.timeout, self.cancel, check, env)
            check()
            result = BenchmarkResult(c, parse(output, n, c.gpu_layers), None)
        self.stopped = False
        return result
