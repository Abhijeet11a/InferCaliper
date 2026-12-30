"""Paired, fresh-process chat workloads. Keep these records separate from synthetic runs."""

import hashlib
import json
import math
import os
import re
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

from . import __version__
from .baseline import identity
from .config import ConfigError, find_executable
from .gguf import GGUF
from .hardware import LocalHardware
from .measurements import Record
from .streaming import stream_trial

# Changing prompts, checks, sampling or token budget requires a new suite.
TASKS = {
    "chat": (
        (
            "I'm coordinating a remote workshop. Our 45-minute planning meeting starts "
            "at 14:20 UTC on Tuesday. We need a 10-minute break afterwards. "
            "When can the workshop begin? Reply only with the day and time in the "
            "format Monday HH:MM UTC."
        ),
        "Tuesday 15:15 UTC",
    ),
    "coding": (
        (
            "Debug this Python function. It must preserve order and keep zero and False. "
            "Remove only None entries. Replace the buggy return statement with exactly "
            "one line of Python, no Markdown or explanation.\n"
            "def compact(items):\n    return [x for x in items if x]"
        ),
        "return [x for x in items if x is not None]",
    ),
    "rag": (
        (
            "Answer from the retrieved service notes only. Which team owns the Harbor "
            "production database and what is its recovery target? Use the latest "
            "applicable policy. Reply only as Team, N minutes [source ID].\n"
            "[A3] January handbook: Harbor production belongs to Storage, target 90 minutes.\n"
            "[B2] March staging guide: Harbor test instances belong to Tools, target 60 minutes.\n"
            "[C7] April incident review: Beacon production moved to Atlas, target 15 minutes.\n"
            "[D4] May amendment superseding A3: Harbor production database ownership "
            "transfers to Delta. Restore production within 30 minutes of an outage.\n"
            "[E8] June amendment: Only Harbor staging moves to Platform, target 45 minutes."
        ),
        "Delta, 30 minutes [D4]",
    ),
}
ARMS = ("baseline", "candidate")
SETTINGS = ("context", "gpu_layers", "baseline_threads", "candidate_threads", "repeats")
TOKENS = 64


def _require(ok: bool) -> None:
    if not ok:
        raise ConfigError(
            "Invalid interactive report or settings. Check schema, bounds and paired samples."
        )


def _digest(file: Path) -> str:
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _fingerprint(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _runtime(server: Path) -> str:
    # Windows launcher stubs can remain identical across runtime updates.
    digest = hashlib.sha256(bytes.fromhex(_digest(server)))
    for lib in sorted(server.parent.iterdir()):
        if (
            re.fullmatch(
                r"(?:lib)?(?:llama|ggml|mtmd)[\w.-]*\.(?:dll|so(?:\.\d+)*|dylib)",
                lib.name,
                re.IGNORECASE,
            )
            and lib.is_file()
        ):
            digest.update(lib.name.encode())
            digest.update(bytes.fromhex(_digest(lib)))
    return digest.hexdigest()


def _settings(data: Record) -> None:
    for name, (low, high) in zip(
        SETTINGS, [(512, 32768), (0, 4096), (1, 4096), (1, 4096), (1, 5)], strict=True
    ):
        value = data.get(name)
        _require(type(value) is int and low <= value <= high)
    _require(data["baseline_threads"] != data["candidate_threads"])


def _schedule(repeats: int) -> list[tuple[str, str]]:
    return [
        (arm, name)
        for i in range(repeats)
        for j, name in enumerate(TASKS)
        for arm in (ARMS if (i + j) % 2 == 0 else ARMS[::-1])
    ]


def _summarize(data: Record) -> Record:
    groups = []
    stable = True
    for name in TASKS:
        for arm in ARMS:
            rows = [
                s for s in data["samples"] if s["arm"] == arm and s["workload"] == name
            ]
            latencies = [s["latency_ms"] for s in rows]
            spread = (max(latencies) - min(latencies)) / median(latencies) * 100
            stable &= spread <= 20
            group: Record = {
                "workload": name,
                "arm": arm,
                "passes": sum(s["passed"] for s in rows),
                "latency_range_pct": spread if len(rows) > 1 else None,
            }
            for key in (
                "latency_ms",
                "ttft_ms",
                "tokens_per_second",
                "peak_ram_bytes",
                "peak_vram_bytes",
            ):
                values = [s[key] for s in rows]
                group[key] = (
                    None
                    if None in values
                    else (max(values) if key.startswith("peak") else median(values))
                )
            groups.append(group)
    pairs = list(zip(groups[::2], groups[1::2]))
    quality = all(s["passed"] for s in data["samples"])
    reasons = []
    if data["repeats"] < 3:
        reasons.append("Need at least three pairs per task.")
    if not quality:
        reasons.append("One or more exact-answer checks failed.")
    if not stable:
        reasons.append("Latency range exceeds 20% of median.")
    if not all(
        b["latency_ms"] <= a["latency_ms"] * 0.95
        and b["ttft_ms"] <= a["ttft_ms"] * 1.05
        for a, b in pairs
    ):
        reasons.append(
            "Require 5% lower median latency and at most 5% TTFT increase on every task."
        )
    return {
        "groups": groups,
        "stable": stable if data["repeats"] >= 3 else None,
        "recommended_threads": None if reasons else data["candidate_threads"],
        "reasons": reasons,
        "uncertainty": "Small paired sample, descriptive only. System-wide sampled peaks may miss spikes. Exact answers test fixtures only.",
    }


def validate(data: Record) -> None:
    _require(
        isinstance(data, dict)
        and type(data.get("schema_version")) is int
        and data["schema_version"] == 1
        and data.get("suite") == "interactive-v1"
    )
    _settings(data)
    _require(isinstance(data.get("hardware"), dict))
    _require(data.get("hardware_sha256") == _fingerprint(data["hardware"]))
    _require(
        data.get("settings_sha256") == _fingerprint({k: data[k] for k in SETTINGS})
    )
    for field in ("model_sha256", "runtime_sha256", "hardware_sha256"):
        _require(
            isinstance(data.get(field), str)
            and bool(re.fullmatch("[a-f0-9]{64}", data[field]))
        )
    for field in ("parameters", "model_bytes"):
        _require(type(data.get(field)) is int and data[field] > 0)
    rows = data.get("samples")
    schedule = _schedule(data["repeats"])
    _require(isinstance(rows, list) and len(rows) == len(schedule))
    for row, pair in zip(data["samples"], schedule):
        _require(
            isinstance(row, dict)
            and (row.get("arm"), row.get("workload")) == pair
            and type(row.get("passed")) is bool
        )
        for key in ("ttft_ms", "latency_ms", "tokens_per_second"):
            _require(key in row)
            value = row[key]
            if value is None and key == "tokens_per_second":
                continue
            _require(
                type(value) in (int, float)
                and 0 < value <= 1e9
                and math.isfinite(value)
            )
        _require(row["ttft_ms"] <= row["latency_ms"])
        for key in ("peak_ram_bytes", "peak_vram_bytes"):
            _require(
                key in row
                and (row[key] is None or (type(row[key]) is int and row[key] >= 0))
            )
    _require(data.get("summary") == _summarize(data))


def read(path: Path) -> Record:
    with path.open("rb") as stream:
        raw = stream.read(1_048_577)
    _require(len(raw) <= 1_048_576)
    data: Record = json.loads(raw)
    validate(data)
    return data


def evaluate(
    model: Path,
    server: Path | None = None,
    *,
    context: int = 1024,
    gpu_layers: int = 0,
    baseline_threads: int = 1,
    candidate_threads: int | None = None,
    repeats: int = 3,
) -> Record:
    """Compare two thread settings. Positive GPU layers explicitly select CUDA0."""
    exe = server or find_executable("llama-server")
    if not exe:
        raise ConfigError("Supply --server or add trusted llama-server to PATH.")
    binary = Path(exe).resolve(strict=True)
    host = LocalHardware().detect()
    if candidate_threads is None:
        candidate_threads = min(8, host.physical_cores or host.logical_threads or 1)
    data: Record = {
        "schema_version": 1,
        "suite": "interactive-v1",
        "started_utc": datetime.now(UTC).isoformat(),
        "infercaliper": __version__,
        "context": context,
        "gpu_layers": gpu_layers,
        "baseline_threads": baseline_threads,
        "candidate_threads": candidate_threads,
        "repeats": repeats,
        "samples": [],
    }
    _settings(data)
    if max(baseline_threads, candidate_threads) > (os.cpu_count() or 1):
        raise ConfigError("Thread count exceeds logical CPU count.")
    profile = GGUF().inspect(model)
    fingerprint = identity(host)
    data.update(
        model_sha256=profile.sha256,
        architecture=profile.architecture,
        quantization=dict(profile.metadata).get("quantization"),
        model_bytes=profile.size,
        parameters=profile.parameters,
        runtime_sha256=_runtime(binary),
        hardware=fingerprint,
        hardware_sha256=_fingerprint(fingerprint),
        settings_sha256=_fingerprint({k: data[k] for k in SETTINGS}),
    )
    for arm, name in _schedule(repeats):
        prompt, expected = TASKS[name]
        sample = asdict(
            stream_trial(
                profile.path,
                binary,
                data[arm + "_threads"],
                context,
                gpu_layers,
                prompt,
                TOKENS,
            )
        )
        answer = " ".join(sample.pop("text").split())
        data["samples"].append(
            dict(sample, arm=arm, workload=name, passed=answer == expected)
        )
    if (
        _digest(profile.path) != profile.sha256
        or _runtime(binary) != data["runtime_sha256"]
    ):
        raise ConfigError("Model or runtime changed during evaluation. Discarding run.")
    data["summary"] = _summarize(data)
    validate(data)
    return data


def compare(previous: Record, current: Record) -> Record:
    for report in (previous, current):
        validate(report)
    changes = [
        k
        for k in (
            *SETTINGS,
            "model_sha256",
            "runtime_sha256",
            "hardware_sha256",
            "infercaliper",
        )
        if previous.get(k) != current.get(k)
    ]
    if previous["hardware"].get("gpus") != current["hardware"].get("gpus"):
        changes.append("gpu_or_driver")
    deltas = []
    worse = False
    for old, new in zip(
        previous["summary"]["groups"], current["summary"]["groups"], strict=True
    ):
        delta = 100 * (new["latency_ms"] / old["latency_ms"] - 1)
        ttft_delta = 100 * (new["ttft_ms"] / old["ttft_ms"] - 1)
        worse |= (
            new["latency_ms"] > old["latency_ms"] * 1.05
            or new["ttft_ms"] > old["ttft_ms"] * 1.05
        )
        deltas.append(
            {
                "workload": new["workload"],
                "arm": new["arm"],
                "latency_change_pct": delta,
                "ttft_change_pct": ttft_delta,
                "pass_change": new["passes"] - old["passes"],
            }
        )
    status = "regression" if worse else "no_regression_observed"
    if changes:
        status = "changed"
    elif (
        previous["repeats"] >= 3
        and all(s["passed"] for s in previous["samples"])
        and any(not s["passed"] for s in current["samples"])
    ):
        status = "regression"
    elif not all(
        r["summary"]["stable"] and all(s["passed"] for s in r["samples"])
        for r in (previous, current)
    ):
        status = "inconclusive"
    return {"changes": changes, "status": status, "groups": deltas}


def configuration(data: Record, target: str, *, baseline: bool = False) -> Record:
    """Export inert, portable settings only. Never execute commands from reports."""
    validate(data)
    threads = (
        data["baseline_threads"]
        if baseline
        else _summarize(data)["recommended_threads"]
    )
    if threads is None:
        raise ConfigError(
            "No measured recommendation. Use --baseline to export the reference explicitly."
        )
    context = data["context"]
    layers = data["gpu_layers"]
    if target == "llama-server":
        return {
            "target": target,
            "model_sha256": data["model_sha256"],
            "args": [
                "--threads",
                str(threads),
                "--ctx-size",
                str(context),
                "--gpu-layers",
                str(layers),
                "--device",
                "CUDA0" if layers else "none",
                "--parallel",
                "1",
                "--no-webui",
                "--host",
                "127.0.0.1",
            ],
            "request": {"temperature": 0, "seed": 42, "max_tokens": TOKENS},
        }
    if target == "ollama":
        return {
            "target": target,
            "model_sha256": data["model_sha256"],
            "modelfile": f"FROM ./model.gguf\nPARAMETER num_ctx {context}\nPARAMETER temperature 0\nPARAMETER seed 42\nPARAMETER num_predict {TOKENS}\n",
            "limitations": "Unmeasured translation. Thread count and GPU placement are not transferred.",
        }
    raise ConfigError("Unknown target.")
