"""Application service for guarded, local, single-configuration experiments."""

import hashlib
import os
import platform
import re
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

from . import __version__, experiments, hardware
from .backend import LlamaBench, gpu_lock
from .config import BackendError, ConfigError
from .core import (
    BackendCapabilities,
    HardwareProfile,
    InferenceConfiguration,
    ModelProfile,
)
from .gguf import GGUF, estimate
from .measurements import Record, configuration, parse_sample, summarize
from .process import execute
from .workloads import Trial, Workload


class Infeasible(BackendError):
    """A required resource or safety condition could not be satisfied."""


def identity(host: HardwareProfile) -> Record:
    profile = asdict(host)
    profile.pop("available_ram")
    profile.pop("free_vram")
    if host.gpus is not None:
        profile["gpus"] = [
            {
                k: v
                for k, v in asdict(card).items()
                if k in {"index", "name", "vendor", "driver", "compute", "total"}
            }
            for card in host.gpus
        ]
    return profile


def manifest(
    host: HardwareProfile,
    model: ModelProfile,
    caps: BackendCapabilities,
    workload: Workload,
    reference: str,
    devices: str,
    allow_cuda: bool,
) -> Record:
    fingerprint = identity(host)
    with Path(caps.executable).open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    specification = {
        "method_version": 1,
        "infercaliper_version": __version__,
        "python": platform.python_version(),
        "os_release": platform.version(),
        "hardware": fingerprint,
        "hardware_sha256": hashlib.sha256(
            experiments.encode(fingerprint).encode()
        ).hexdigest(),
        "model": {
            "sha256": model.sha256,
            "architecture": model.architecture,
            "bytes": model.size,
            "parameters": model.parameters,
        },
        "backend": {
            "sha256": digest,
            "build": caps.build,
            "commit": caps.commit,
            "flags": sorted(caps.flags),
            "devices": devices,
        },
        "workload": asdict(workload),
        "baseline": reference,
        "allow_cuda": allow_cuda,
        "search_space": [],
        "order_seed": workload.seed,
    }
    return {"compatibility": specification, "initial_hardware": asdict(host)}


def device_mode(bench: LlamaBench, caps: BackendCapabilities) -> str:
    if "--list-devices" not in caps.flags:
        return "unknown"
    listing = bench.probe("--list-devices")
    # Stage 2 probes combine stdout and stderr. Windows builds log DLL loads.
    listing = "\n".join(
        line
        for line in listing.splitlines()
        if not line.startswith("load_backend: loaded ")
    )
    if (
        re.fullmatch(r"(?i)\s*Available devices:\s*\(none\)\s*", listing)
        and not caps.cuda_devices
    ):
        return "cpu"
    # b13792 appends its CUDA initialization log on stderr. Admit only the
    # single-device suffix, keeping unexpected devices and diagnostics unknown.
    cuda_log = (
        r"ggml_cuda_init: found 1 CUDA devices \(Total VRAM: \d+ MiB\):\s+"
        r"ggml_cuda_init: driver \d+\.\d+, runtime \d+\.\d+\s+"
        r"Device 0: [^\n]+, compute capability \d+\.\d+, VMM: (?:yes|no), VRAM: \d+ MiB"
    )
    if caps.cuda_devices == ("CUDA0",) and re.fullmatch(
        rf"(?i)\s*Available devices:\s*CUDA0:[^\n]+(?:\s+{cuda_log})?\s*", listing
    ):
        return "cuda0"
    return "unknown"


def command(
    caps: BackendCapabilities,
    model: ModelProfile,
    trial: Trial,
    workload: Workload,
    cpu_reference: bool,
) -> list[str]:
    args = [caps.executable]

    def option(value: object, *flags: str) -> None:
        for name in flags:
            if name in caps.flags:
                args.append(name)
                if value is not None:
                    args.append(str(value))
                return
        raise BackendError(f"Backend lacks required option {flags[0]}.")

    if "," in str(model.path):
        raise ConfigError("llama-bench splits paths containing commas.")
    option(model.path, "-m", "--model")
    option("json", "-o", "--output")
    option(1, "-r", "--repetitions")
    option(trial.tokens if trial.kind == "prefill" else 0, "-p", "--n-prompt")
    option(trial.tokens if trial.kind == "decode" else 0, "-n", "--n-gen")
    option(trial.depth, "-d", "--n-depth")
    if workload.cache == "fresh-process":
        option(None, "--no-warmup")
    if cpu_reference:
        option(0, "-ngl", "--n-gpu-layers", "--gpu-layers")
        option("none", "--device", "-dev")
    return args


class Monitor:
    """System-wide samples, with boundary readings separate from in-run peaks."""

    def __init__(self, gpu: bool, estimates: Record, limits: Record | None = None):
        self.read_cards = gpu or limits is None or bool(limits.keys() - {"ram"})
        self.limits = limits or {}
        self.gpu = gpu
        self.estimates = estimates
        self.start = time.monotonic()
        self.samples: list[Record] = []

    def sample(self, phase: str = "during") -> None:
        total, free = hardware.memory()
        cards = hardware.devices() if self.read_cards else None
        self.samples.append(
            {
                "phase": phase,
                "offset_seconds": time.monotonic() - self.start,
                "ram_unavailable_bytes": total - free
                if total is not None and free is not None
                else None,
                "gpus": [asdict(card) for card in cards] if cards is not None else None,
            }
        )
        sample = self.samples[-1]
        for metric, bound in self.limits.items():
            value = (
                sample["ram_unavailable_bytes"]
                if metric == "ram"
                else getattr(cards[0], metric)
                if cards and len(cards) == 1
                else None
            )
            if value is None or value > bound:
                raise Infeasible(f"Missing or excessive {metric} reading.")
            if phase == "before" and (
                metric == "ram" or (metric == "used_bytes" and self.gpu)
            ):
                estimate = self.estimates["cpu" if metric == "ram" else "gpu"]
                if estimate is None or value + estimate > bound:
                    raise Infeasible(
                        f"Insufficient estimated headroom under {metric} limit."
                    )
        need = self.estimates["cpu"] if phase == "before" else 0
        if (
            not total
            or free is None
            or need is None
            or free < max(1 << 30, total // 10) + need
        ):
            raise Infeasible("Insufficient RAM headroom or unknown estimate.")
        if self.gpu:
            if not cards or len(cards) != 1 or cards[0].index != 0:
                raise Infeasible("Cannot confirm single GPU telemetry.")
            card = cards[0]
            if card.temperature_c is None or not 0 <= card.temperature_c < 80:
                raise Infeasible("Unsafe or unknown GPU temperature.")
            need = self.estimates["gpu"] if phase == "before" else 0
            if (
                not card.total
                or card.free is None
                or need is None
                or card.free < max(512 << 20, card.total // 5) + need
            ):
                raise Infeasible("Insufficient VRAM headroom or unknown estimate.")

    def report(self) -> Record:
        during = [s for s in self.samples if s["phase"] == "during"]
        ram = [
            s["ram_unavailable_bytes"]
            for s in during
            if s["ram_unavailable_bytes"] is not None
        ]
        vram = [
            s["gpus"][0]["used_bytes"]
            for s in during
            if s["gpus"]
            and len(s["gpus"]) == 1
            and s["gpus"][0]["used_bytes"] is not None
        ]
        return {
            "system_samples": self.samples,
            "observed_peak_system_ram_unavailable_bytes": max(ram, default=None),
            "observed_peak_device_vram_used_bytes": max(vram, default=None),
        }


def observed_peaks(attempts: list[Record]) -> Record:
    """Summarize readings taken during measured and confirmation subprocesses."""
    samples = [
        s
        for a in attempts
        if a["phase"] != "warmup"
        for s in a.get("system_samples", [])
        if s["phase"] == "during"
    ]
    cards = [s["gpus"][0] for s in samples if s["gpus"] and len(s["gpus"]) == 1]

    def peak(rows: list[Record], field: str) -> float | None:
        return max((r[field] for r in rows if r[field] is not None), default=None)

    return {
        "sample_count": len(samples),
        "system_ram_unavailable_bytes": peak(samples, "ram_unavailable_bytes"),
        "device_vram_used_bytes": peak(cards, "used_bytes"),
        "gpu_utilization_pct": peak(cards, "utilization_pct"),
        "gpu_temperature_c": peak(cards, "temperature_c"),
        "gpu_power_watts": peak(cards, "watts"),
    }


def measure(
    bench: LlamaBench,
    caps: BackendCapabilities,
    model: ModelProfile,
    workload: Workload,
    trial: Trial,
    deadline: float,
    mode: str,
    cpu_reference: bool,
    allow_cuda: bool,
    observation: Record,
    *,
    extra: list[str] | None = None,
    limits: Record | None = None,
) -> None:
    limit = dict(model.metadata).get(model.architecture + ".context_length")
    if type(limit) is not int or workload.context > limit:
        raise Infeasible(
            "Requested context exceeds model capacity or capacity is unknown."
        )
    gpu = mode == "cuda0" and not cpu_reference
    if (
        not cpu_reference
        and mode != "cpu"
        and not (gpu and allow_cuda and "CUDA_VISIBLE_DEVICES" not in os.environ)
    ):
        raise Infeasible(
            "Default device cannot be admitted. Require a verified CPU build, explicit --allow-cuda for single unmapped CUDA0 or --cpu-reference."
        )
    args = command(caps, model, trial, workload, cpu_reference)
    args.extend(extra or [])
    env = os.environ.copy()
    if cpu_reference:
        env["CUDA_VISIBLE_DEVICES"] = ""
    layers = dict(model.metadata).get(model.architecture + ".block_count")
    if gpu and (type(layers) is not int or layers < 1):
        raise Infeasible("Unknown GPU memory estimate.")
    # Budget a complete offload for the default, without setting any tuning flags.
    budget = InferenceConfiguration(
        1, workload.context, int(layers) + 1 if gpu and isinstance(layers, int) else 0
    )
    estimates = estimate(model, budget)
    observation["estimated_bytes"] = estimates
    monitor = Monitor(gpu, estimates, limits)
    with gpu_lock(0) if gpu else nullcontext():
        try:
            if time.monotonic() >= deadline:
                raise BackendError("Experiment duration exceeded.")
            monitor.sample("before")
            started = time.monotonic()
            remaining = deadline - started
            if remaining <= 0:
                raise BackendError("Experiment duration exceeded.")
            try:
                output, _ = execute(args, remaining, bench.cancel, monitor.sample, env)
            finally:
                observation["process_wall_seconds"] = time.monotonic() - started
            observation.update(parse_sample(output, trial, cpu_reference))
            monitor.sample("after")
        finally:
            observation.update(monitor.report())


def run(
    path: Path,
    backend: Path | None,
    database: Path,
    workload: Workload,
    *,
    cpu_reference: bool = False,
    allow_cuda: bool = False,
    resume: str | None = None,
    on_start: Callable[[str], None] | None = None,
) -> Record:
    if cpu_reference and allow_cuda:
        raise ConfigError(
            "Choose either CPU reference or permission for the default CUDA device."
        )
    model = GGUF().inspect(path)
    bench = LlamaBench(backend)
    caps = bench.capabilities()
    mode = device_mode(bench, caps)
    host = hardware.LocalHardware().detect()
    reference = "cpu-reference" if cpu_reference else "backend-default"
    spec = manifest(host, model, caps, workload, reference, mode, allow_cuda)
    with experiments.journal(database) as db:
        key = experiments.start(db, spec, resume)
        if on_start:
            on_start(key)
        history = experiments.attempts(db, key)
        completed = {a["position"] for a in history if a["status"] == "ok"}
        actual = next(
            (configuration(a["raw"]) for a in history if a["status"] == "ok"), None
        )
        deadline = (
            time.monotonic()
            + workload.max_seconds
            - sum(a.get("elapsed_seconds", 0) for a in history)
        )
        status, reason = "complete", None
        for position, trial in enumerate(workload.schedule()):
            if position in completed:
                continue
            attempt = experiments.begin(db, key, position, trial)
            started = time.monotonic()
            observation: Record = {}
            try:
                measure(
                    bench,
                    caps,
                    model,
                    workload,
                    trial,
                    deadline,
                    mode,
                    cpu_reference,
                    allow_cuda,
                    observation,
                )
                reported = configuration(observation["raw"])
                if actual is not None and reported != actual:
                    raise BackendError(
                        "Reported configuration changed during the experiment."
                    )
                actual = reported
            except KeyboardInterrupt:
                status, reason = "interrupted", "Cancelled."
            except (BackendError, ConfigError) as error:
                status = (
                    "infeasible"
                    if isinstance(error, Infeasible)
                    or "out of memory" in str(error).lower()
                    else "failed"
                )
                reason = str(error)
            observation["elapsed_seconds"] = time.monotonic() - started
            experiments.finish(
                db,
                key,
                attempt,
                "ok" if status == "complete" else status,
                observation,
                reason,
            )
            if status != "complete":
                break
        attempts = experiments.attempts(db, key)
        summary = summarize(attempts, status)
        summary.update(
            {
                "baseline": reference,
                "reported_configuration": actual,
                "reason": reason,
                "observed_system_peaks": observed_peaks(attempts),
            }
        )
        experiments.finalize(db, key, summary)
        return {"id": key, "workload": asdict(workload), **summary}
