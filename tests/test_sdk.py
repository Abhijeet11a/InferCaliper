"""SDK integration with a real journal and synthetic process observations."""

import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from test_stage3 import EXE, HOST
from test_stage3 import local as stage3_backend
from test_stage4 import command as stage4_backend

import infercaliper as ic
from infercaliper import baseline
from infercaliper.gguf import GGUF

local = stage3_backend
command = stage4_backend


def test_independent_import(tmp_path: Path) -> None:
    code = """
import sys
from infercaliper import Client, Workload
assert Client('missing.db').list_runs() == []
assert not {'infercaliper.cli', 'infercaliper.console', 'infercaliper.dashboard'} & sys.modules.keys()
"""
    result = subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, cwd=tmp_path
    )
    assert not result.stdout and not result.stderr and not list(tmp_path.iterdir())


@pytest.fixture
def model(
    local: list[list[str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    path = tmp_path / "private.gguf"
    path.write_bytes(b"fixture")
    info = replace(
        GGUF().inspect(path),
        path=path,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    monkeypatch.setattr(GGUF, "inspect", lambda self, path: info)
    return path


def test_research_flow(
    model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    client = ic.Client(tmp_path / "runs.db")
    assert ic.scan_hardware() == HOST
    assert ic.inspect_model(model).path == model
    assert "-ngl" in ic.inspect_backend(EXE).flags
    w = ic.Workload("custom", 12, 8, 32, warmups=0)
    run = client.benchmark(w, model=model, backend=EXE)
    key = run["id"]
    assert run["status"] == "complete" and run == client.load(key)
    assert client.report(key)["successful_attempts"] == len(w.schedule())
    manifest = tmp_path / "manifest.json"
    manifest.write_text(client.export(key, "manifest"), encoding="utf-8")
    assert (
        json.loads(manifest.read_text(encoding="utf-8"))["compatibility"]["model"][
            "sha256"
        ]
        == ic.inspect_model(model).sha256
    )
    replay = client.reproduce(manifest, model=model, backend=EXE)
    assert replay["id"] != key and replay["status"] == "complete"
    comparison = client.compare(key, replay["id"], threshold_pct=7.5)
    assert (
        comparison["compatible"]
        and comparison["tokens_per_second"]["decode"] == "inconclusive"
    )
    with pytest.raises(ic.ConfigError):
        client.resume(key, model=model, backend=EXE)
    model.write_bytes(b"changed")
    with pytest.raises(ic.ConfigError):
        client.reproduce(manifest, model=model, backend=EXE)
    assert len(client.list_runs()) == 2
    assert capsys.readouterr() == ("", "")


def test_optimizer(command: list[str], model: Path, tmp_path: Path) -> None:
    client = ic.Client(tmp_path / "sdk.db")
    w = ic.Workload("custom", 12, 8, 20, repetitions=1, warmups=0)
    with pytest.raises(ic.ConfigError):
        client.optimize(w, model=model, backend=EXE, trials=True)
    with pytest.raises(ic.ConfigError):
        client.benchmark(w, model=model, backend=EXE, allow_cuda=1)  # type: ignore[arg-type]
    assert not client.list_runs()
    run = client.optimize(w, model=model, backend=EXE, strategy="compare", trials=2)
    assert run["summary"] and run["summary"]["verdict"] == "improved"
    assert len(run["summary"]["search"]["random"]) == 2
    manifest = tmp_path / "search.json"
    manifest.write_text(client.export(run["id"], "manifest"), encoding="utf-8")
    exported = json.loads(manifest.read_text(encoding="utf-8"))
    invalid = tmp_path / "invalid.json"
    for indices in ([True, 1], [-1, 0], [0, 0], [], [0, 1, 2]):
        exported["screening_order"]["random"] = indices
        invalid.write_text(json.dumps(exported), encoding="utf-8")
        with pytest.raises(ic.ConfigError):
            client.reproduce(invalid, model=model, backend=EXE)
    assert len(client.list_runs()) == 1
    replay = client.reproduce(manifest, model=model, backend=EXE)
    assert replay["status"] == "complete" and replay["summary"]
    for arm, trials in run["summary"]["search"].items():
        repeated = replay["summary"]["search"][arm]
        assert [r["index"] for r in repeated] == [r["index"] for r in trials]


def test_resume(model: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = ic.Client(tmp_path / "resume.db")
    w = ic.Workload("custom", 12, 8, 32, repetitions=1, warmups=0, holdouts=1)

    def cancel(*args: object) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(baseline, "execute", cancel)
        run = client.benchmark(w, model=model, backend=EXE)
    assert run["status"] == "interrupted"
    resumed = client.resume(run["id"], model=model, backend=EXE)
    assert resumed["id"] == run["id"] and resumed["status"] == "complete"
    assert len(resumed["attempts"]) == len(w.schedule()) + 1
