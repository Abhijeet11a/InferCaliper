"""Optimizer properties and command-level tests with synthetic process output."""

import json
import sys
from pathlib import Path

import pytest
from test_stage3 import local as stage3_backend

from infercaliper import baseline, cli, experiments, search
from infercaliper.backend import LlamaBench
from infercaliper.core import HardwareProfile
from infercaliper.measurements import Record

local = stage3_backend


@pytest.mark.parametrize("n", [1, 2, 5, 16])
def test_space(n: int) -> None:
    host = HardwareProfile("test", n, None)
    base = {
        "n_threads": 1,
        "n_batch": 512,
        "n_ubatch": 256,
        "flash_attn": -1,
        "n_gpu_layers": -1,
        "no_kv_offload": False,
    }
    flags = frozenset(search.FLAGS.values())
    assert not search.space(host, frozenset(), base, 16)
    for ctx in [2, 32, 257, 4096]:
        choices = search.space(host, flags, base, ctx, 3)
        assert len({experiments.encode(o) for o in choices}) == len(choices)
        for delta in choices:
            settings = base | delta
            assert delta and 1 <= settings["n_threads"] <= n
            assert settings["n_ubatch"] <= settings["n_batch"]
            assert settings["n_gpu_layers"] or not settings["no_kv_offload"]
            assert set(search.arguments(delta)[::2]) <= flags


@pytest.mark.parametrize("strategy", search.STRATEGIES)
def test_seeded(strategy: str) -> None:
    options = [{"a": i, "b": i % 2} for i in range(15)]

    def order() -> list[int]:
        h: list[Record] = []
        for _ in options:
            i = search.suggest(strategy, options, h, 17)
            h.append({"index": i, "score": i if i % 2 else None})
        return [r["index"] for r in h]

    assert order() == order()
    assert sorted(order()) == list(range(15))


def test_tradeoffs() -> None:
    rows = [
        {"index": i, "x": x, "y": y}
        for i, (x, y) in enumerate([(2, 3), (1, 5), (4, 4)])
    ]
    assert search.frontier(rows, ["x", "y"]) == [0, 1]


@pytest.fixture
def command(
    local: list[list[str]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> list[str]:
    probe = LlamaBench.probe
    monkeypatch.setattr(
        LlamaBench,
        "probe",
        lambda self, flag: (
            probe(self, flag) + ("\n--threads" if flag == "--help" else "")
        ),
    )
    execute = vars(baseline)["execute"]

    def backend(*args: object) -> tuple[str, str]:
        raw, _ = execute(*args)
        row = json.loads(raw)[0]
        cmd = local[-1]
        if "--threads" in cmd:
            row["n_threads"] = int(cmd[cmd.index("--threads") + 1])
            row["samples_ns"][0] //= 2
            row["samples_ts"][0] *= 2
        return json.dumps([row]), ""

    monkeypatch.setattr(baseline, "execute", backend)
    argv = [
        "infercaliper",
        "optimize",
        "--model",
        "x",
        "--backend",
        sys.executable,
        "--database",
        str(tmp_path / "run.db"),
        "--strategy",
        "compare",
        "--trials",
        "2",
        "--warmups",
        "0",
        "--input-tokens",
        "12",
        "--output-tokens",
        "8",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    return argv


def test_command(command: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["improvement_pct"] == 100
    assert result["selected_configuration"]["n_threads"] in (1, 2)
    assert [len(h) for h in result["search"].values()] == [2, 2]
    command.extend(["--show", result["id"]])
    assert cli.main() == 0
    saved = json.loads(capsys.readouterr().out)
    assert saved["resolved_space"] == result["search_space"]
    assert result["powershell"]["decode"].startswith("& ")
    assert "--threads" in result["posix"]["decode"]
    assert len(saved["attempts"]) == 10 + 24 * (1 + len(result["confirmation"]))
    assert saved["summary"]["verdict"] == "improved"


def test_no_gain(
    command: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    execute = vars(baseline)["execute"]

    def equal(*args: object) -> tuple[str, str]:
        raw, _ = execute(*args)
        row = json.loads(raw)[0]
        row["samples_ns"] = [250000000]
        row["samples_ts"] = [4 * (row["n_prompt"] + row["n_gen"])]
        return json.dumps([row]), ""

    monkeypatch.setattr(baseline, "execute", equal)
    assert cli.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["confirmation"] and report["selected_configuration"] is None
    assert report["arm_results"] == {"random": None, "adaptive": None}


@pytest.mark.parametrize(
    "option,value",
    [
        ("--max-step-seconds", "0.01"),
        ("--max-ram-bytes", "1"),
        ("--confirmation", "5"),
        ("--trials", "0"),
    ],
)
def test_bounds(
    command: list[str], option: str, value: str, capsys: pytest.CaptureFixture[str]
) -> None:
    command.extend([option, value])
    status = cli.main()
    if status == 2:
        assert option in ("--confirmation", "--trials")
    else:
        assert json.loads(capsys.readouterr().out)["selected_configuration"] is None


def test_resume(
    command: list[str],
    local: list[list[str]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    execute = vars(baseline)["execute"]

    def cancel(*args: object) -> tuple[str, str]:
        if len(local) == 11:
            raise KeyboardInterrupt
        output: tuple[str, str] = execute(*args)
        return output

    monkeypatch.setattr(baseline, "execute", cancel)
    assert cli.main() == 130
    key = json.loads(capsys.readouterr().out)["id"]
    command.extend(["--resume", key, "--seed", "12"])
    assert cli.main() == 2
    capsys.readouterr()
    del command[-2:]
    monkeypatch.setattr(baseline, "execute", execute)
    assert cli.main() == 0
    result = json.loads(capsys.readouterr().out)
    assert len(local) == 10 + 24 * (1 + len(result["confirmation"]))
    saved = experiments.read(Path(command[7]), key)
    assert sum(r["status"] == "interrupted" for r in saved["attempts"]) == 1


def test_missing_telemetry(
    command: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    command.extend(["--max-ram-bytes", str(8 << 30)])
    original = baseline.Monitor.sample

    def boundary(self: baseline.Monitor, phase: str = "during") -> None:
        if phase != "during":
            original(self, phase)

    monkeypatch.setattr(baseline.Monitor, "sample", boundary)
    assert cli.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["selected_configuration"] is None
    assert report["baseline"]["classification"] == "inconclusive"


def test_ignored_flags(
    command: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(search, "arguments", lambda delta: [])
    assert cli.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["selected_configuration"] is None
    assert all(
        r["classification"] == "failed" for h in report["search"].values() for r in h
    )


def test_deadline(command: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    command.extend(["--max-seconds", "0.00000001"])
    assert cli.main() == 3
    assert json.loads(capsys.readouterr().out)["selected_configuration"] is None
