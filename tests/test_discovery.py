import json
import os
from io import BytesIO
from pathlib import Path

import pytest

from infercaliper import discovery, hardware
from infercaliper.config import ConfigError
from infercaliper.core import GPU, ModelProfile
from infercaliper.gguf import GGUF
from infercaliper.streaming import SERVER_FLAGS


def test_server_needs_all_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(discovery, "execute", lambda *args: ("--model --port", ""))
    assert not discovery._compatible("llama-server", "server")
    monkeypatch.setattr(
        discovery, "execute", lambda *args: (" ".join(SERVER_FLAGS), "")
    )
    assert discovery._compatible("llama-server", "server")


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (b'{"models":[{"name":"local:latest"}]}', ["local:latest"]),
        (b'{"models":[{"name":123}]}', None),
        (b'{"models":[]}', []),
        (b'{"models":[]}' + b" " * (1 << 20), None),
        (b'{"error":"denied"}', None),
    ],
)
def test_ollama_inventory(
    body: bytes, expected: list[str] | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Reply(BytesIO):
        status = 200

    class Service:
        def __init__(self, host: str, port: int, timeout: int) -> None:
            assert (host, port, timeout) == ("127.0.0.1", 11434, 1)

        def request(self, method: str, path: str) -> None:
            assert (method, path) == ("GET", "/api/tags")

        def getresponse(self) -> Reply:
            return Reply(body)

        def close(self) -> None:
            pass

    monkeypatch.setenv("OLLAMA_HOST", "https://example.invalid")
    monkeypatch.setattr(discovery, "HTTPConnection", Service)
    assert discovery._ollama_models() == expected


def test_candidates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", ".")
    monkeypatch.setattr(discovery, "_ollama_models", lambda: None)
    (tmp_path / "llama-server").touch(mode=0o755)
    (tmp_path / "llama-server.exe").touch()
    (tmp_path / "bad.gguf").write_bytes(b"oops")
    gguf = tmp_path / "candidate.GGUF"
    gguf.write_bytes(b"GGUF" + bytes(20))
    result = discovery.discover([tmp_path, tmp_path])
    assert result["models"] == [{"path": str(gguf.resolve()), "size_bytes": 24}]
    assert not any(engine["compatible"] for engine in result["engines"].values())
    assert result["hints"]
    json.dumps(result)


@pytest.mark.skipif(os.name == "nt", reason="Creating symlinks requires privileges")
def test_snapshot_links(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(discovery, "_ollama_models", list)
    root = tmp_path / "cache"
    root.mkdir()
    blob = root / "digest"
    blob.write_bytes(b"GGUF" + bytes(20))
    (root / "snapshot.gguf").symlink_to(blob)
    (root / "loop").symlink_to(root)
    outside = tmp_path / "outside"
    outside.write_bytes(blob.read_bytes())
    (root / "escape.gguf").symlink_to(outside)
    result = discovery.discover([root])
    assert result["models"] == [{"path": str(blob), "size_bytes": 24}]
    assert result["engines"]["ollama"]["compatible"]


def test_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    profile = ModelProfile(
        tmp_path / "a.gguf",
        "0" * 64,
        "llama",
        1 << 30,
        2_000_000_000,
        (
            ("llama.block_count", 12),
            ("llama.embedding_length", 512),
            ("llama.attention.head_count", 4),
            ("llama.context_length", 2048),
            ("quantization", "Q4_K_M"),
        ),
    )
    monkeypatch.setattr(GGUF, "inspect", lambda self, p: profile)
    monkeypatch.setattr(hardware, "memory", lambda: (8 << 30, 5 << 30))
    monkeypatch.setattr(hardware, "devices", lambda: None)
    result = discovery.advise(profile.path, [1024, 4096])
    assert result["evidence"] == "estimate"
    assert result["quantization"] == "Q4_K_M"
    assert result["rows"][0]["fits"] is True
    assert all(r["fits"] is False for r in result["rows"] if r["context"] == 4096)
    assert result["quantization_scenarios"][0]["weights_bytes"] == 1_125_000_000
    need = result["rows"][0]["estimated_bytes"]["cpu"]
    monkeypatch.setattr(hardware, "memory", lambda: (8 << 30, need + (1 << 30) - 1))
    assert discovery.advise(profile.path, [1024])["rows"][0]["fits"] is False
    monkeypatch.setattr(hardware, "memory", lambda: (8 << 30, need + (1 << 30)))
    card = GPU(0, "example", "NVIDIA", total=6 << 30, free=5 << 30, temperature_c=80)
    monkeypatch.setattr(hardware, "devices", lambda: (card,))
    rows = discovery.advise(profile.path, [1024])["rows"]
    assert rows[0]["fits"] is True
    assert rows[-1]["fits"] is False and "temperature" in rows[-1]["reason"]
    monkeypatch.setattr(hardware, "memory", lambda: (None, None))
    assert discovery.advise(profile.path, [1024])["rows"][0]["fits"] is None
    invalid: list[list[int]] = [[], [0], [True], [2**32]]
    for bad in invalid:
        with pytest.raises(ConfigError):
            discovery.advise(profile.path, bad)
