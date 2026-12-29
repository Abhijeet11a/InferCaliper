"""Exercise the installed console and the CLI to guarded-runner boundary."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
from test_stage3 import local as stage3_backend

from infercaliper import baseline, cli, console, experiments
from infercaliper.backend import LlamaBench
from infercaliper.measurements import Record

local = stage3_backend


def test_cuda_listing_with_startup_diagnostics(
    local: list[list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    bench = LlamaBench(Path(sys.executable))
    original = bench.probe
    listing = (
        "Available devices:\r\r\n  CUDA0: NVIDIA GPU (6140 MiB, 5080 MiB free)\r\r\n"
        "ggml_cuda_init: found 1 CUDA devices (Total VRAM: 6140 MiB):\r\r\n"
        "ggml_cuda_init: driver 13.3, runtime 12.4\r\r\n"
        "  Device 0: NVIDIA GPU, compute capability 8.9, VMM: yes, VRAM: 6140 MiB\r\r\n"
        "load_backend: loaded CUDA backend from ggml-cuda.dll\r\r\n"
    )
    monkeypatch.setattr(
        bench,
        "probe",
        lambda flag: listing if flag == "--list-devices" else original(flag),
    )
    caps = bench.capabilities()
    assert baseline.device_mode(bench, caps) == "cuda0"
    valid = listing
    for listing in (
        valid + "CUDA1: second",
        valid + "Vulkan0: other",
        valid.replace("found 1", "found 2"),
        valid + "unexpected error",
    ):
        assert baseline.device_mode(bench, caps) == "unknown"


def invoke(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["infercaliper", *args], check=False, capture_output=True, text=True, timeout=20
    )


def test_automation(tmp_path: Path) -> None:
    target = tmp_path / "runs Ω"
    plan = invoke(
        "--output-dir",
        str(target),
        "optimize",
        "--model",
        "unused.gguf",
        "--dry-run",
        "--json",
        "-q",
    )
    assert plan.returncode == 0 and not plan.stderr and not target.exists()
    assert json.loads(plan.stdout)["optimization"]["trials"] == 4
    config = tmp_path / "test.toml"
    config.write_text('data_dir="a b"')
    result = invoke("benchmark", "x", "--dry-run", "--config", str(config), "--json")
    assert (
        Path(json.loads(result.stdout)["database"])
        == tmp_path / "a b" / "experiments.db"
    )
    board = invoke(
        "dashboard", "--non-interactive", "--output-dir", str(target), "--no-color"
    )
    assert json.loads(board.stdout) == {"experiments": []} and not target.exists()
    error = invoke("optimize", "--trials", "0", "--model", "x", "--dry-run", "--json")
    assert (
        error.returncode == 2
        and not error.stdout
        and "trials" in json.loads(error.stderr)["message"]
    )


@pytest.mark.parametrize("shell", ["powershell", "bash", "zsh"])
def test_completion(shell: str) -> None:
    script = invoke("completion", shell)
    assert (
        script.returncode == 0
        and "experiments" in script.stdout
        and "--strategy" in script.stdout
    )


def test_reproduce_and_resume(
    local: list[list[str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model = tmp_path / "name & spaces.gguf"
    model.write_bytes(b"fixture")
    path = tmp_path / "run.db"

    def call(*args: str, expected: int = 0) -> Record:
        monkeypatch.setattr(
            sys,
            "argv",
            ["infercaliper", "--json", "--quiet", *args, "--database", str(path)],
        )
        code = cli.main()
        io = capsys.readouterr()
        assert code == expected, io
        parsed = json.loads(io.err if code else io.out)
        assert isinstance(parsed, dict)
        return parsed

    paths = ("--model", str(model), "--backend", sys.executable)
    result = call(
        "benchmark",
        str(model),
        "--backend",
        sys.executable,
        "--warmups",
        "0",
        "--repetitions",
        "1",
        "--holdouts",
        "1",
    )
    assert len(local) == 4
    export = call("export", "latest")
    export["commands"] = ["must never be executed"]
    manifest = tmp_path / "test.json"
    manifest.write_text(json.dumps(export))
    assert "SHA-256" in call("reproduce", str(manifest), *paths, expected=2)["message"]
    assert len(local) == 4
    export["compatibility"]["model"]["sha256"] = hashlib.sha256(
        model.read_bytes()
    ).hexdigest()
    manifest.write_text(json.dumps(export))
    fresh = call("experiments", "reproduce", str(manifest), *paths)
    assert len(local) == 8 and fresh["id"] != result["id"]
    export["compatibility"]["optimization"] = {"version": 2}
    manifest.write_text(json.dumps(export))
    assert call("reproduce", str(manifest), *paths, expected=2)["message"]
    export["compatibility"].pop("optimization")
    export["compatibility"]["allow_cuda"] = True
    manifest.write_text(json.dumps(export))
    assert "CUDA" in call("reproduce", str(manifest), *paths, expected=2)["message"]
    assert len(local) == 8
    assert "interrupted" in call("resume", "latest", *paths, expected=2)["message"]
    assert len(experiments.read(path, result["id"])["attempts"]) == 4


def test_human_optimization() -> None:
    raw: Record = {
        "id": "abc",
        "verdict": "inconclusive",
        "confirmation": [
            {
                "index": 1,
                "classification": "inconclusive",
                "settings": {"n_threads": 2},
                "summary": {},
            }
        ],
        "reason": "unsafe\x1b[2J",
    }
    text = console.human("optimize", raw, 32)
    assert (
        "Candidate 1" in text
        and "\x1b" not in text
        and all(len(line) <= 32 for line in text.splitlines())
    )
