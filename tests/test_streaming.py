"""Public streaming contract, using a fake local server and synthetic hardware."""

import sys
from collections.abc import Callable
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
from threading import Event

import pytest

from infercaliper import hardware, streaming
from infercaliper.config import BackendError, ConfigError
from infercaliper.core import GPU, ModelProfile
from infercaliper.gguf import GGUF
from infercaliper.process import execute

FIRST = b'data: {"choices":[{"delta":{"content":"ans"}}]}\n\n'
CONTENT = FIRST + b'data: {"choices":[{"delta":{"content":"wer"}}]}\n\n'
USAGE = b'data: {"choices":[],"usage":{"completion_tokens":2}}\n\n'
DONE = b"data: [DONE]\n\n"


def test_first_visible_content_and_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = iter((10.1, 10.5))
    monkeypatch.setattr(streaming, "perf_counter", lambda: next(clock))
    role = b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
    result = streaming._parse(BytesIO(role + CONTENT + USAGE + DONE), 10, 2)
    assert result.text == "answer"
    assert result.ttft_ms == pytest.approx(100)
    assert result.latency_ms == 500
    assert result.tokens_per_second == pytest.approx(2.5)


@pytest.mark.parametrize(
    "wire",
    [
        b"data: secret\n",
        CONTENT + USAGE,
        CONTENT + DONE,
        USAGE + DONE,
        CONTENT + USAGE.replace(b"2", b"3") + DONE,
        b"data: " + b"x" * 65536,
        CONTENT + b'data: {"error":"secret"}\n',
    ],
)
def test_invalid_stream(wire: bytes) -> None:
    with pytest.raises(BackendError) as error:
        streaming._parse(BytesIO(wire), 0, 2)
    assert "secret" not in str(error.value)


def test_one_token() -> None:
    wire = FIRST + USAGE.replace(b"2", b"1") + DONE
    assert (
        streaming._parse(BytesIO(FIRST + USAGE + DONE), 0, 2).tokens_per_second is None
    )
    assert streaming._parse(BytesIO(wire), 0, 2).tokens_per_second is None


@pytest.fixture()
def model(monkeypatch: pytest.MonkeyPatch) -> Path:
    path = Path("private.gguf")
    m = ModelProfile(
        path,
        "hash",
        "llama",
        1024,
        32,
        (
            ("llama.block_count", 2),
            ("llama.context_length", 512),
            ("llama.embedding_length", 128),
            ("llama.attention.head_count", 4),
        ),
    )
    monkeypatch.setattr(GGUF, "inspect", lambda self, path: m)
    monkeypatch.setattr(hardware, "memory", lambda: (8 << 30, 5 << 30))
    monkeypatch.setattr(hardware, "devices", lambda: None)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    return path


@pytest.mark.parametrize(
    "ctx,layers,tokens", [(513, 0, 1), (512, 4, 1), (512, 0, 512), (512, 0, True)]
)
def test_refuse_invalid(model: Path, ctx: int, layers: int, tokens: int) -> None:
    with pytest.raises(ConfigError):
        streaming.stream_trial(
            model, Path(sys.executable), 1, ctx, layers, "prompt", tokens
        )


@pytest.mark.parametrize("temp", [None, 80])
def test_unsafe_gpu(
    model: Path, monkeypatch: pytest.MonkeyPatch, temp: int | None
) -> None:
    card = GPU(0, "test", "test", total=6 << 30, free=5 << 30, temperature_c=temp)
    monkeypatch.setattr(hardware, "devices", lambda: (card,))
    monkeypatch.setattr(streaming, "gpu_lock", lambda index: nullcontext())
    monkeypatch.setattr(
        streaming, "execute", lambda *args: pytest.fail("unsafe launch")
    )
    with pytest.raises(BackendError, match="temperature"):
        streaming.stream_trial(model, Path(sys.executable), 1, 512, 1, "prompt", 2)


def test_guarded_loopback(
    model: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run an isolated stdlib server in place of a native executable."""
    server = tmp_path / "fake.py"
    server.write_text(
        """
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import json, sys

def arg(name):
    return sys.argv[sys.argv.index(name) + 1]

assert arg('--host') == '127.0.0.1'
assert arg('--device') == 'none'
key = Path(arg('--api-key-file')).read_text().strip()
alias = arg('--alias')

class Handler(BaseHTTPRequestHandler):
    def reply(self, body):
        self.send_response(200)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == '/health':
            self.reply(b'{}')
            return
        assert self.path == '/v1/models'
        assert self.headers.get('Authorization') == 'Bearer ' + key
        self.reply(json.dumps({'data':[{'id':alias}]}).encode())

    def do_POST(self):
        assert self.path == '/v1/chat/completions'
        assert self.headers.get('Authorization') == 'Bearer ' + key
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        assert body['messages'] == [{'role':'user','content':'prompt'}]
        assert body['model'] == alias and body['max_tokens'] == 2
        assert body['stream_options']['include_usage'] and body['temperature'] == 0
        self.reply("""
        + repr(CONTENT + USAGE + DONE)
        + """)

HTTPServer(('127.0.0.1', int(arg('--port'))), Handler).serve_forever()
""",
        encoding="utf-8",
    )
    auth_paths: list[Path] = []

    def fake(
        args: list[str],
        timeout: float,
        cancel: Event,
        monitor: Callable[[], None] | None = None,
        env: dict[str, str] | None = None,
    ) -> tuple[str, str]:
        assert (
            env is not None
            and env["CUDA_VISIBLE_DEVICES"] == ""
            and "LLAMA_ARG_HF_REPO" not in env
        )
        if "--help" in args:
            return "\n".join(streaming.SERVER_FLAGS), ""
        auth_paths.append(Path(args[args.index("--api-key-file") + 1]))
        return execute(
            [sys.executable, str(server), *args[1:]], 12, cancel, monitor, env
        )

    monkeypatch.setenv("LLAMA_ARG_HF_REPO", "secret")
    monkeypatch.setattr(streaming, "execute", fake)
    sample = streaming.stream_trial(model, Path(sys.executable), 1, 512, 0, "prompt", 2)
    assert sample.text == "answer"
    assert sample.tokens_per_second is not None and sample.tokens_per_second > 0
    assert 0 < sample.ttft_ms < sample.latency_ms
    assert sample.peak_ram_bytes == 3 << 30
    assert sample.peak_vram_bytes is None
    assert len(auth_paths) == 1 and not auth_paths[0].exists()


def test_lost_gpu_stops_trial(model: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    card = GPU(0, "test", "test", total=6 << 30, free=5 << 30, temperature_c=40)
    readings = iter(((card,), (card,), None, (card,)))
    monkeypatch.setattr(hardware, "devices", lambda: next(readings))
    monkeypatch.setattr(streaming, "gpu_lock", lambda index: nullcontext())

    def fake(
        args: list[str],
        timeout: float,
        cancel: Event,
        monitor: Callable[[], None] | None = None,
        env: dict[str, str] | None = None,
    ) -> tuple[str, str]:
        if "--help" in args:
            return "\n".join(streaming.SERVER_FLAGS), ""
        if "--list-devices" in args:
            return "Available devices:\n  CUDA0: test", ""
        assert monitor is not None
        monitor()
        pytest.fail("missing GPU telemetry did not stop inference")

    monkeypatch.setattr(streaming, "execute", fake)
    with pytest.raises(BackendError, match="telemetry"):
        streaming.stream_trial(model, Path(sys.executable), 1, 512, 1, "prompt", 2)


def test_missing_memory(model: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hardware, "memory", lambda: (None, None))
    monkeypatch.setattr(
        streaming, "execute", lambda *args: pytest.fail("unsafe launch")
    )
    with pytest.raises(BackendError, match="RAM"):
        streaming.stream_trial(model, Path(sys.executable), 1, 512, 0, "prompt", 2)
