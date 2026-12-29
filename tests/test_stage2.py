import json
import struct
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from threading import Event, Thread

import psutil
import pytest

from infercaliper import backend, hardware
from infercaliper.config import BackendError, InferCaliperError
from infercaliper.core import GPU, InferenceConfiguration, WorkloadDefinition
from infercaliper.gguf import GGUF, estimate
from infercaliper.process import execute


def string(s: str) -> bytes:
    return struct.pack("<Q", len(s)) + s.encode()


@pytest.fixture
def model(tmp_path: Path) -> Path:
    p = tmp_path / "tiny & test.gguf"
    data = (
        struct.pack("<4sIQQ", b"GGUF", 3, 1, 6)
        + string("general.architecture")
        + struct.pack("<I", 8)
        + string("llama")
    )
    for k, v in {
        "block_count": 2,
        "embedding_length": 128,
        "attention.head_count": 4,
        "attention.head_count_kv": 2,
        "context_length": 256,
    }.items():
        data += string("llama." + k) + struct.pack("<II", 4, v)
    data += string("weight") + struct.pack("<IQIQ", 1, 32, 0, 0)
    p.write_bytes(data + bytes((-len(data)) % 32 + 128))
    return p


def test_inspect(model: Path) -> None:
    data = json.loads(subprocess.check_output(["infercaliper", "inspect", str(model)]))
    assert data["parameters"] == 32 and data["estimated_bytes"]["kv"] == 131072
    failed = subprocess.run(
        [
            "infercaliper",
            "smoke",
            str(model),
            "--backend",
            str(model.parent / "missing.exe"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert (
        failed.returncode == 3
        and "Invalid executable" in json.loads(failed.stderr)["message"]
    )
    m = GGUF().inspect(model)
    assert (
        estimate(replace(m, architecture="mamba"), InferenceConfiguration(1, 32))["kv"]
        is None
    )
    model.write_bytes(model.read_bytes()[:-1])
    with pytest.raises(InferCaliperError, match="truncated"):
        GGUF().inspect(model)
    model.write_bytes(b"GGUF" + struct.pack("<IQQQ", 3, 1, 1, 2**63))
    with pytest.raises(InferCaliperError):
        GGUF().inspect(model)


def test_invalid_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", "")
    with pytest.raises(BackendError, match="missing"):
        backend.LlamaBench()
    with pytest.raises(BackendError, match="Incompatible"):
        backend.LlamaBench(Path(sys.executable)).capabilities()
    assert hardware.devices() is None


@pytest.mark.parametrize("value", ["NaN", "Infinity", "0", "true", '"1"'])
def test_bad_metrics(value: str) -> None:
    with pytest.raises(BackendError):
        backend.parse(
            '[{"n_gen":8,"n_prompt":0,"n_gpu_layers":0,"samples_ts":[' + value + "]}]",
            8,
            0,
        )


def test_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend, "user_cache_path", lambda *a, **kw: tmp_path)
    with backend.gpu_lock(0), pytest.raises(BackendError), backend.gpu_lock(0):
        pass
    with backend.gpu_lock(0):
        pass


@pytest.mark.parametrize("mode", ["cancel", "timeout"])
def test_tree(mode: str, tmp_path: Path) -> None:
    marker = tmp_path / "pid"
    code = """import subprocess,sys,time,pathlib,os
p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'])
pathlib.Path(sys.argv[1]).write_text(f'{os.getpid()} {p.pid}')
time.sleep(30)"""
    event = Event()
    # Windows launches an isolated Python job supervisor before both children.
    # Leave time for the PID handshake even during concurrent package builds.
    timeout = 8 if sys.platform == "win32" else 2

    def stop() -> None:
        for _ in range(timeout * 100):
            if marker.exists():
                event.set()
                return
            time.sleep(0.01)

    if mode == "cancel":
        Thread(target=stop, daemon=True).start()
    with pytest.raises(
        BackendError, match="Cancelled" if mode == "cancel" else "timed out"
    ):
        execute([sys.executable, "-c", code, str(marker)], timeout, event)
    for pid in map(int, marker.read_text().split()):
        for _ in range(50):
            if not psutil.pid_exists(pid):
                break
            time.sleep(0.02)
        assert not psutil.pid_exists(pid)


def test_output_limit() -> None:
    with pytest.raises(BackendError, match="output"):
        execute([sys.executable, "-c", "print('x'*1200000)"], 5, Event())


def test_adapter(model: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    help_text = (
        "-m\n-o <json|csv>\n-r\n-p\n-n\n--threads\n-ngl\n--version\n--list-devices"
    )
    calls = []

    def fake(args: list[str], *a: object) -> tuple[str, str]:
        if args[1] == "--help":
            return help_text, ""
        if args[1] == "--version":
            return "version: 123 (deadbeef)", ""
        if args[1] == "--list-devices":
            return "", ""
        calls.append(args)
        return '[{"n_gen":8,"n_prompt":0,"n_gpu_layers":0,"samples_ts":[1.2]}]', ""

    monkeypatch.setattr(backend, "execute", fake)
    monkeypatch.setattr(hardware, "memory", lambda: (8 << 30, 5 << 30))
    monkeypatch.setattr(backend, "user_cache_path", lambda *a, **kw: tmp_path)
    b = backend.LlamaBench(Path(sys.executable))
    m = GGUF().inspect(model)
    w = WorkloadDefinition(0, 8, 0)
    assert b.capabilities().commit == "deadbeef"
    assert b.run(m, InferenceConfiguration(1, 32), w).tokens_per_second == (1.2,)
    assert (
        calls[0][2] == str(model)
        and "--threads" in calls[0]
        and "--device" not in calls[0]
    )
    with pytest.raises(BackendError, match="CUDA"):
        b.run(m, InferenceConfiguration(1, 32, 1), w)
    with pytest.raises(BackendError, match="Previous"):
        b.run(m, InferenceConfiguration(1, 32), w)
    help_text = help_text.replace("--threads", "")
    with pytest.raises(BackendError, match="option"):
        backend.LlamaBench(Path(sys.executable)).run(
            m, InferenceConfiguration(1, 32), w
        )
    assert len(calls) == 1
    help_text += "\n--threads\n--device"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(
        backend.LlamaBench,
        "probe",
        lambda self, flag: help_text if flag == "--help" else "CUDA0: test",
    )
    for temp in (None, 81):
        monkeypatch.setattr(
            hardware,
            "devices",
            lambda temp=temp: (GPU(0, "test", "NVIDIA", temperature_c=temp),),
        )
        with pytest.raises(BackendError, match="temperature"):
            backend.LlamaBench(Path(sys.executable)).run(
                m, InferenceConfiguration(1, 32, 1), w
            )
    assert len(calls) == 1
    monkeypatch.setattr(hardware, "memory", lambda: (8 << 30, 1 << 30))
    with pytest.raises(BackendError, match="RAM"):
        backend.LlamaBench(Path(sys.executable)).run(
            m, InferenceConfiguration(1, 32), w
        )
    assert len(calls) == 1


def test_monitor_interrupt() -> None:
    def pressure() -> None:
        raise BackendError("pressure")

    with pytest.raises(BackendError, match="pressure"):
        execute(
            [sys.executable, "-c", "import time; time.sleep(20)"], 4, Event(), pressure
        )


def test_deadline_during_probe(tmp_path: Path) -> None:
    marker = tmp_path / "late"
    code = "import pathlib,sys,time;time.sleep(1.8);pathlib.Path(sys.argv[1]).touch()"
    with pytest.raises(BackendError, match="timed out"):
        execute(
            [sys.executable, "-c", code, str(marker)], 1, Event(), lambda: time.sleep(2)
        )
    assert not marker.exists()
