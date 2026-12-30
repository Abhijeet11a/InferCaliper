import json
import os
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from infercaliper import cli, community, interactive
from infercaliper.config import ConfigError
from infercaliper.core import HardwareProfile, ModelProfile
from infercaliper.gguf import GGUF
from infercaliper.hardware import LocalHardware
from infercaliper.measurements import Record
from infercaliper.streaming import Sample


@pytest.fixture
def study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Record:
    server = tmp_path / "server"
    server.write_bytes(b"runtime")
    model = tmp_path / "secret.gguf"
    model.write_bytes(b"test")
    profile = ModelProfile(model, interactive._digest(model), "llama", 4, 400)
    monkeypatch.setattr(GGUF, "inspect", lambda self, path: profile)
    monkeypatch.setattr(os, "cpu_count", lambda: 4)
    monkeypatch.setattr(
        LocalHardware,
        "detect",
        lambda self: HardwareProfile("private", 4, None, None),
    )

    def trial(
        path: Path,
        binary: Path,
        threads: int,
        context: int,
        layers: int,
        prompt: str,
        tokens: int,
    ) -> Sample:
        assert (
            path == model
            and binary == server
            and context == 1024
            and layers == 0
            and tokens == 64
        )
        answer = dict(interactive.TASKS.values())[prompt]
        return Sample(answer, 20, 100 if threads == 1 else 80, 50, 1024, None)

    monkeypatch.setattr(interactive, "stream_trial", trial)
    return interactive.evaluate(model, server)


def test_paired(study: Record) -> None:
    assert len(study["samples"]) == 18
    assert [row["arm"] for row in study["samples"][::6]] == [
        "baseline",
        "candidate",
        "baseline",
    ]
    assert study["summary"]["recommended_threads"] == 4
    assert "secret.gguf" not in json.dumps(study)
    assert "Tuesday" not in json.dumps(study)
    assert interactive.configuration(study, "llama-server")["args"][:2] == [
        "--threads",
        "4",
    ]
    assert "num_ctx 1024" in interactive.configuration(study, "ollama")["modelfile"]
    assert interactive.compare(study, study)["status"] == "no_regression_observed"


@pytest.mark.parametrize(
    "case", ["quality", "timing", "unstable", "model", "driver", "settings", "runtime"]
)
def test_retest(study: Record, case: str) -> None:
    other = deepcopy(study)
    if case == "quality":
        other["samples"][0]["passed"] = False
    elif case == "timing":
        for sample in other["samples"]:
            sample["latency_ms"] *= 1.10
    elif case == "unstable":
        other["samples"][0]["latency_ms"] *= 2
    elif case == "driver":
        other["hardware"]["gpus"] = [{"driver": "other"}]
        other["hardware_sha256"] = interactive._fingerprint(other["hardware"])
    elif case == "settings":
        other["context"] = 2048
        other["settings_sha256"] = interactive._fingerprint(
            {k: other[k] for k in interactive.SETTINGS}
        )
    else:
        other[case + "_sha256"] = "a" * 64
    other["summary"] = interactive._summarize(other)
    result = interactive.compare(study, other)
    assert result["status"] == {
        "quality": "regression",
        "timing": "regression",
        "unstable": "inconclusive",
    }.get(case, "changed")
    if case in ("quality", "unstable"):
        with pytest.raises(ConfigError):
            interactive.configuration(other, "llama-server")
    if case == "driver":
        assert "gpu_or_driver" in result["changes"]


@pytest.mark.parametrize(
    "field", ["summary", "samples", "context", "hardware", "schema_version"]
)
def test_tamper(study: Record, field: str) -> None:
    study[field] = {
        "summary": {},
        "samples": study["samples"][:-1],
        "context": 512,
        "hardware": {},
        "schema_version": True,
    }[field]
    with pytest.raises(ConfigError):
        interactive.configuration(study, "ollama")


def test_cli(
    study: Record,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "report.json"
    path.write_text(json.dumps(study))
    out = tmp_path / "aggregate.json"
    args = ["infercaliper", "community", str(path), "--output", str(out)]
    monkeypatch.setattr(sys, "argv", args)
    assert cli.main() == 2 and not out.exists()
    args.append("--consent")
    assert cli.main() == 0
    community.validate(json.loads(out.read_text()))
    assert "private" not in out.read_text()
    assert cli.main() == 2
    monkeypatch.setattr(
        sys, "argv", ["infercaliper", "dashboard", "--study", str(path), "--human"]
    )
    assert cli.main() == 0
    assert "Interactive study" in capsys.readouterr().out
    monkeypatch.setattr(
        sys,
        "argv",
        ["infercaliper", "retest", str(path), "--model", "fake", "--gpu-layers", "1"],
    )
    assert cli.main() == 2
    assert "allow-cuda" in capsys.readouterr().err


def test_runtime_library_change(tmp_path: Path) -> None:
    server = tmp_path / "server"
    server.touch()
    before = interactive._runtime(server)
    (tmp_path / "llama-server-impl.dll").write_bytes(b"new build")
    assert before != interactive._runtime(server)
