"""One fresh, supervised llama-server per local chat completion."""

import json
import os
import re
import secrets
import socket
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing, nullcontext
from dataclasses import dataclass, replace
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter
from typing import Protocol

from .backend import gpu_lock
from .baseline import Monitor
from .config import BackendError, ConfigError
from .core import InferenceConfiguration
from .gguf import GGUF, estimate
from .process import execute

SERVER_FLAGS = frozenset(
    {
        "--model",
        "--alias",
        "--host",
        "--port",
        "--threads",
        "--ctx-size",
        "--gpu-layers",
        "--device",
        "--parallel",
        "--api-key-file",
        "--no-webui",
    }
)
_HOST = "127.0.0.1"


def compatible_server(help_text: str) -> bool:
    return SERVER_FLAGS.issubset(re.findall(r"(?<!\S)--[\w-]+", help_text))


@dataclass(frozen=True)
class Sample:
    text: str
    ttft_ms: float
    latency_ms: float
    tokens_per_second: float | None
    peak_ram_bytes: int | None = None
    peak_vram_bytes: int | None = None


class _Stream(Protocol):
    def readline(self, size: int, /) -> bytes: ...


def _parse(stream: _Stream, start: float, tokens: int) -> Sample:
    """Client-visible TTFT and post-first-content rate, including final framing."""
    first = None
    count = None
    parts: list[str] = []
    size = 0
    try:
        while line := stream.readline(65537):
            size += len(line)
            if size > 1 << 20 or len(line) > 65536:
                break
            line = line.strip()
            if not line or line.startswith(b":"):
                continue
            if not line.startswith(b"data:"):
                break
            data = line[5:].strip()
            if data == b"[DONE]":
                end = perf_counter()
                if first is None or not start < first < end or count is None:
                    break
                return Sample(
                    "".join(parts),
                    (first - start) * 1000,
                    (end - start) * 1000,
                    (count - 1) / (end - first)
                    if count > 1 and len(parts) > 1
                    else None,
                )
            event = json.loads(data)
            if "error" in event or count is not None:
                break
            choices = event["choices"]
            if not isinstance(choices, list) or len(choices) > 1:
                break
            if choices:
                delta = choices[0]["delta"]
                # Usage for reasoning streams may include hidden tokens, which
                # cannot be assigned to the post-first-content interval.
                if delta.get("reasoning_content") or delta.get("reasoning"):
                    raise BackendError(
                        "Reasoning streams lack comparable token timing."
                    )
                content = delta.get("content")
                if content is not None and not isinstance(content, str):
                    break
                if content:
                    if first is None:
                        first = perf_counter()
                    parts.append(content)
            if event.get("usage") is not None:
                count = event["usage"]["completion_tokens"]
                if type(count) is not int or not 1 <= count <= tokens:
                    break
    except (AttributeError, KeyError, TypeError, ValueError, RecursionError):
        pass
    raise BackendError(
        "Invalid or incomplete llama-server stream. Require streamed usage counts."
    )


def _request(port: int, alias: str, key: str, prompt: str, tokens: int) -> Sample:
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    body = json.dumps(
        {
            "model": alias,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": 0,
            "seed": 42,
            "max_tokens": tokens,
        }
    )
    try:
        with closing(HTTPConnection(_HOST, port, timeout=30)) as client:
            start = perf_counter()
            client.request("POST", "/v1/chat/completions", body, headers)
            with client.getresponse() as response:
                if response.status != 200:
                    raise BackendError(
                        f"Local completion failed (HTTP {response.status})."
                    )
                return _parse(response, start, tokens)
    except (HTTPException, OSError):
        raise BackendError("Local completion timed out or disconnected.") from None


def _ready(port: int, alias: str, key: str) -> bool:
    try:
        with closing(HTTPConnection(_HOST, port, timeout=1)) as client:
            client.request("GET", "/health")
            with client.getresponse() as response:
                if response.status == 503:
                    return False
                if response.status != 200:
                    raise BackendError("Unexpected local server health response.")
                response.read(4096)
            client.request(
                "GET", "/v1/models", headers={"Authorization": f"Bearer {key}"}
            )
            with client.getresponse() as response:
                if (
                    response.status == 200
                    and json.loads(response.read(65536))["data"][0]["id"] == alias
                ):
                    return True
    except (ConnectionRefusedError, TimeoutError):
        return False
    except (
        HTTPException,
        OSError,
        KeyError,
        IndexError,
        TypeError,
        ValueError,
        RecursionError,
    ):
        pass
    raise BackendError("Could not verify the local llama-server model alias.")


class _Complete(Exception):
    """Ask execute() to tear down the job after the last telemetry check."""

    def __init__(self, sample: Sample):
        self.sample = sample


def _run(
    args: list[str], env: dict[str, str], monitor: Monitor, prompt: str, tokens: int
) -> Sample:
    with socket.socket() as listener:
        listener.bind((_HOST, 0))
        port = listener.getsockname()[1]
    alias, key = secrets.token_hex(16), secrets.token_hex(32)
    with TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=1) as client:
        auth = Path(tmp) / "key"
        auth.write_bytes((key + "\n").encode("ascii"))
        args.extend(["--host", _HOST, "--port", str(port)])
        args.extend(["--alias", alias, "--api-key-file", str(auth)])
        pending: Future[Sample] | None = None

        def poll() -> None:
            nonlocal pending
            monitor.sample()
            if pending is None:
                if _ready(port, alias, key):
                    pending = client.submit(_request, port, alias, key, prompt, tokens)
            elif pending.done():
                raise _Complete(pending.result())

        try:
            execute(args, 90, Event(), poll, env)
        except _Complete as completed:
            return completed.sample
        raise BackendError("Local server stopped before completion.")


def stream_trial(
    model: Path,
    server: Path,
    threads: int,
    context: int,
    gpu_layers: int,
    prompt: str,
    tokens: int,
) -> Sample:
    """Use a trusted local binary. Positive layer counts explicitly request CUDA0."""
    if (
        any(type(x) is not int for x in (threads, context, gpu_layers, tokens))
        or not 1 <= threads <= (os.cpu_count() or 1)
        or not 256 <= context <= 32768
        or not 1 <= tokens <= min(512, context - 1)
        or gpu_layers < 0
        or not isinstance(prompt, str)
        or not prompt.strip()
        or len(prompt) > 32768
    ):
        raise ConfigError("Invalid streaming workload or configuration.")
    server = server.resolve()
    if (
        not server.is_file()
        or not os.access(server, os.X_OK)
        or (sys.platform == "win32" and server.suffix.lower() != ".exe")
    ):
        raise ConfigError("Select a trusted local llama-server executable.")
    profile = GGUF().inspect(model)
    meta = dict(profile.metadata)
    layers = meta.get(profile.architecture + ".block_count")
    limit = meta.get(profile.architecture + ".context_length")
    if (
        type(limit) is not int
        or context > limit
        or type(layers) is not int
        or gpu_layers > layers + 1
    ):
        raise ConfigError("Context or layers exceed known model capacity.")
    gpu = gpu_layers > 0
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.upper().startswith(("LLAMA_", "HF_", "HUGGING_FACE_"))
    }
    if gpu and "CUDA_VISIBLE_DEVICES" in env:
        raise BackendError("Require an unmapped CUDA0 device.")
    if not gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    config = InferenceConfiguration(threads, context, gpu_layers)
    monitor = Monitor(gpu, estimate(profile, config))
    args = [str(server), "--model", str(profile.path), "--threads", str(threads)]
    args.extend(["--ctx-size", str(context), "--gpu-layers", str(gpu_layers)])
    args.extend(
        ["--device", "CUDA0" if gpu else "none", "--parallel", "1", "--no-webui"]
    )
    with gpu_lock(0) if gpu else nullcontext():
        monitor.sample("before")
        help_out, help_err = execute([str(server), "--help"], 10, Event(), env=env)
        if not compatible_server(help_out + "\n" + help_err):
            raise BackendError("Incompatible llama-server options.")
        if gpu:
            out, err = execute([str(server), "--list-devices"], 10, Event(), env=env)
            if re.findall(r"(?m)^\s*(CUDA\d+):", out + "\n" + err) != ["CUDA0"]:
                raise BackendError("Require one visible CUDA0 device.")
        monitor.sample("before")
        try:
            sample = _run(args, env, monitor, prompt, tokens)
        except OSError:
            raise BackendError(
                "Cannot prepare local server socket or private key file."
            ) from None
        finally:
            monitor.sample("after")
    peaks = monitor.report()
    return replace(
        sample,
        peak_ram_bytes=peaks["observed_peak_system_ram_unavailable_bytes"],
        peak_vram_bytes=peaks["observed_peak_device_vram_used_bytes"],
    )
