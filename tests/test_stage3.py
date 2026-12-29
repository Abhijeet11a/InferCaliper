"""Deterministic synthetic fixtures. No model, network, device or live backend required."""

import json
import sqlite3
import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from threading import Event

import pytest

from infercaliper import baseline, benchmark, experiments, hardware
from infercaliper.backend import LlamaBench
from infercaliper.config import BackendError, ConfigError, InferCaliperError
from infercaliper.core import GPU, HardwareProfile, ModelProfile
from infercaliper.gguf import GGUF
from infercaliper.measurements import (
    Record,
    compare_rates,
    distribution,
    parse_sample,
    summarize,
)
from infercaliper.workloads import PROFILES, Trial, Workload

W = Workload("custom", 12, 8, 32, repetitions=3, warmups=1, holdouts=3)
T = Trial("measurement", 0, "decode", 8, 24)
HOST = HardwareProfile("host", 4, 5 << 30, total_ram=8 << 30)
EXE = Path(sys.executable)


def row(p: int = 0, n: int = 8, d: int = 24) -> Record:
    return {
        "n_prompt": p,
        "n_gen": n,
        "n_depth": d,
        "n_threads": 4,
        "n_gpu_layers": 0,
        "samples_ns": [250000000],
        "samples_ts": [4 * (n + p)],
        "model_filename": "private.gguf",
    }


@pytest.fixture
def local(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    model = ModelProfile(
        Path("local & model.gguf"),
        "digest",
        "llama",
        128,
        32,
        (
            ("llama.block_count", 2),
            ("llama.embedding_length", 128),
            ("llama.attention.head_count", 4),
            ("llama.context_length", 256),
        ),
    )
    monkeypatch.setattr(GGUF, "inspect", lambda self, path: model)
    monkeypatch.setattr(hardware.LocalHardware, "detect", lambda self: HOST)
    monkeypatch.setattr(hardware, "memory", lambda: (8 << 30, 5 << 30))
    monkeypatch.setattr(hardware, "devices", lambda: None)

    def probe(self: object, flag: str) -> str:
        return {
            "--help": "-m\n-o <json|csv>\n-r\n-p\n-n\n-d\n-ngl\n--version\n--list-devices\n--device\n--no-warmup",
            "--version": "version: 123 (deadbeef)",
            "--list-devices": "Available devices:\r\n  (none)\r\n\nload_backend: loaded CPU backend from cpu.dll\r\n",
        }[flag]

    monkeypatch.setattr(LlamaBench, "probe", probe)
    calls: list[list[str]] = []

    def fake(
        args: list[str],
        timeout: float,
        cancel: Event,
        monitor: Callable[[], None],
        env: dict[str, str],
    ) -> tuple[str, str]:
        calls.append(args)
        assert 0 < timeout <= 300 and not cancel.is_set()
        monitor()
        return json.dumps(
            [row(*(int(args[args.index(k) + 1]) for k in ("-p", "-n", "-d")))]
        ), ""

    monkeypatch.setattr(baseline, "execute", fake)
    return calls


@pytest.mark.parametrize(
    "change",
    [
        {"input_tokens": -1},
        {"context": 19},
        {"context": 2**31},
        {"max_seconds": float("nan")},
        {"repetitions": 0},
        {"holdouts": 0},
        {"warmups": -1},
        {"seed": -1},
        {"sampling_seed": 2},
        {"cache": "cold"},
        {"concurrency": 2},
        {"mode": "replay"},
        {"sampling": "greedy"},
        {"input_tokens": True},
        {"profile": "invalid"},
    ],
)
def test_refuse(change: Record) -> None:
    with pytest.raises(ConfigError):
        replace(W, **change)


def test_schedule() -> None:
    assert len(PROFILES) == 8
    plan = W.schedule()
    assert plan == W.schedule() and plan != replace(W, seed=4).schedule()
    assert len(plan) == 14 and plan[-1].phase == "holdout"
    assert {(t.kind, t.depth, t.tokens) for t in plan} == {
        ("prefill", 12, 12),
        ("decode", 24, 8),
    }
    assert all(t.kind == "decode" for t in replace(W, input_tokens=0).schedule())


@pytest.mark.parametrize(
    "change",
    [
        {"n_prompt": False},
        {"n_gen": 7},
        {"n_depth": 0},
        {"n_gpu_layers": 1},
        {"samples_ns": [0]},
        {"samples_ns": [True]},
        {"samples_ns": [123, 456]},
        {"samples_ts": [1]},
        {"samples_ts": [float("inf")]},
        {"samples_ts": ["32"]},
    ],
)
def test_reject_malformed(change: Record) -> None:
    with pytest.raises(BackendError):
        parse_sample(json.dumps([{**row(), **change}]), T, True)


def test_units_and_statistics() -> None:
    sample = parse_sample(json.dumps([row()]), T, True)
    assert sample["tokens_per_second"] == 32
    assert sample["seconds_per_output_token"] == 0.03125
    assert sample["backend_seconds"] == 0.25
    assert "model_filename" not in sample["raw"]
    assert distribution([1.0])["sample_sd"] is None
    assert distribution([1.0] * 5)["median_ci95"] is None
    stats = distribution([1, 2, 3, 4, 5, 100])
    assert stats["median_ci95"] == [1, 100] and stats["median"] == 3.5
    assert (
        stats["mad"] == 1.5 and stats["p95"] == 100 and stats["outlier_indices"] == [5]
    )
    assert distribution([1, 1, 1, 2])["outlier_indices"] == [3]


def test_comparison() -> None:
    def measured(values: list[float]) -> Record:
        return {
            "compatibility": {"cache": "fresh-process"},
            "summary": summarize(
                [
                    {
                        "phase": phase,
                        "id": i,
                        "kind": "decode",
                        "status": "ok",
                        "tokens_per_second": value,
                        "backend_seconds": 8 / value,
                        "seconds_per_output_token": 1 / value,
                    }
                    for phase in ("measurement", "holdout")
                    for i, value in enumerate(values)
                ],
                "complete",
            ),
        }

    base = measured([100] * 6)
    assert (
        compare_rates(base, measured([101, 99, 102, 100, 103, 98]), "decode")
        == "inconclusive"
    )
    assert compare_rates(base, measured([120] * 6), "decode") == "faster"
    assert measured([50, 150, 50])["summary"]["stability"] == "unstable"
    with pytest.raises(ValueError, match="Incompatible"):
        compare_rates(base, {**base, "compatibility": {}}, "decode")
    base["summary"]["status"] = "infeasible"
    assert compare_rates(base, measured([120] * 6), "decode") == "inconclusive"


def test_cli(
    local: list[list[str]], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "experiment space.db"
    args = [
        "local.gguf",
        "--backend",
        str(EXE),
        "--database",
        str(path),
        "--profile",
        "custom",
        "--input-tokens",
        "12",
        "--output-tokens",
        "8",
        "--context",
        "32",
        "--repetitions",
        "3",
        "--holdouts",
        "3",
    ]
    assert benchmark.main(args) == 0
    out = capsys.readouterr()
    summary = json.loads(out.out)
    assert json.loads(out.err)["experiment_id"] == summary["id"]
    assert summary["status"] == "complete" and summary["stability"] == "stable"
    assert (
        summary["trial_failure_rate"] == 0
        and summary["application"]["ttft_seconds"] is None
    )
    assert (
        summary["energy_joules_per_output_token"] is None
        and summary["selected_configuration"] is None
    )
    assert (
        summary["backend"]["measurement"]["prefill"]["tokens_per_second"]["median"]
        == 48
    )
    assert summary["backend"]["holdout"]["decode"]["tokens_per_second"]["n"] == 3
    assert len(local) == 14 and all("-ngl" not in a and "-t" not in a for a in local)
    saved = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-m",
                "infercaliper.benchmark",
                "--show",
                summary["id"],
                "--database",
                str(path),
            ]
        )
    )
    assert (
        len(saved["attempts"]) == 14
        and saved["summary"]["reported_configuration"]["n_threads"] == 4
    )
    assert saved["compatibility"]["backend"]["commit"] == "deadbeef"
    assert saved["attempts"][0]["raw"]["samples_ns"] == [250000000]
    assert saved["attempts"][0]["observed_peak_system_ram_unavailable_bytes"] == 3 << 30
    assert saved["attempts"][0]["observed_peak_device_vram_used_bytes"] is None
    assert saved["compatibility"]["search_space"] == []


def test_reference(local: list[list[str]], tmp_path: Path) -> None:
    result = baseline.run(
        EXE,
        EXE,
        tmp_path / "a.db",
        replace(W, cache="fresh-process"),
        cpu_reference=True,
    )
    assert result["baseline"] == "cpu-reference"
    assert all(
        "--no-warmup" in a and a[a.index("-ngl") + 1] == "0" and "none" in a
        for a in local
    )


def test_fail_closed(
    local: list[list[str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "a.db"
    monkeypatch.setattr(hardware, "memory", lambda: (8 << 30, 1 << 30))
    result = baseline.run(EXE, EXE, db, W)
    assert (
        not local
        and result["status"] == "infeasible"
        and result["trial_failure_rate"] == 1
    )
    assert "RAM" in experiments.read(db, result["id"])["attempts"][0]["reason"]
    assert "context" in baseline.run(EXE, EXE, db, replace(W, context=512))["reason"]
    with pytest.raises(ConfigError):
        baseline.run(EXE, EXE, db, W, resume=result["id"])


def test_vram_reserve(monkeypatch: pytest.MonkeyPatch) -> None:
    monitor = baseline.Monitor(True, {"cpu": 1, "gpu": 1 << 20})
    monkeypatch.setattr(hardware, "memory", lambda: (8 << 30, 5 << 30))
    card = GPU(0, "gpu", "vendor", total=5 << 30, temperature_c=40)
    required = (1 << 30) + (1 << 20)
    monkeypatch.setattr(hardware, "devices", lambda: (replace(card, free=required),))
    monitor.sample("before")
    required -= 1
    with pytest.raises(baseline.Infeasible, match="VRAM"):
        monitor.sample("before")


def test_thermal(monkeypatch: pytest.MonkeyPatch) -> None:
    monitor = baseline.Monitor(True, {"cpu": 1, "gpu": 1})
    monkeypatch.setattr(hardware, "memory", lambda: (8 << 30, 5 << 30))
    monkeypatch.setattr(
        hardware, "devices", lambda: (GPU(0, "gpu", "vendor", temperature_c=80),)
    )
    with pytest.raises(baseline.Infeasible, match="temperature"):
        monitor.sample("before")
    assert monitor.report()["observed_peak_system_ram_unavailable_bytes"] is None


def test_resume(
    local: list[list[str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "a.db"
    sample = baseline.Monitor.sample

    def stop(self: baseline.Monitor, phase: str = "during") -> None:
        if len(local) == 3 and phase == "before":
            raise KeyboardInterrupt
        sample(self, phase)

    with monkeypatch.context() as patch:
        patch.setattr(baseline.Monitor, "sample", stop)
        first = baseline.run(EXE, EXE, db, W)
    assert first["status"] == "interrupted"
    key = first["id"]
    with pytest.raises(ConfigError, match="Incompatible"):
        baseline.run(EXE, EXE, db, replace(W, seed=9), resume=key)
    with monkeypatch.context() as patch:
        patch.setattr(
            hardware.LocalHardware,
            "detect",
            lambda self: replace(HOST, cpu="different"),
        )
        with pytest.raises(ConfigError, match="Incompatible"):
            baseline.run(EXE, EXE, db, W, resume=key)
    monkeypatch.setattr(
        hardware.LocalHardware,
        "detect",
        lambda self: replace(HOST, available_ram=4 << 30),
    )
    result = baseline.run(EXE, EXE, db, W, resume=key)
    assert result["status"] == "complete" and result["trial_failure_rate"] == 1 / 15
    assert len(local) == 14 and result["stability"] == "inconclusive"
    assert experiments.read(db, key)["attempts"][3]["status"] == "interrupted"


def test_crash_and_transaction(tmp_path: Path) -> None:
    path = tmp_path / "test.db"
    spec = {"compatibility": {"model": "sha"}}
    with experiments.journal(path) as db:
        with pytest.raises(InferCaliperError, match="busy"), experiments.journal(path):
            pass
        key = experiments.start(db, spec, None)
        attempt = experiments.begin(db, key, 0, T)
        db.execute("""CREATE TRIGGER full BEFORE UPDATE ON experiments
                    BEGIN SELECT RAISE(ABORT,'disk full'); END""")
        with pytest.raises(sqlite3.IntegrityError):
            experiments.finish(db, key, attempt, "failed", {}, "reason")
        assert experiments.attempts(db, key)[0]["status"] == "running"
        db.execute("DROP TRIGGER full")
    with experiments.journal(path) as db:
        experiments.start(db, spec, key)
        assert experiments.attempts(db, key)[0]["status"] == "interrupted"
        db.execute("PRAGMA user_version=42")
    with pytest.raises(ConfigError, match="schema"), experiments.journal(path):
        pass
    with pytest.raises(ConfigError, match="schema"):
        experiments.read(path, key)


def test_cli_errors() -> None:
    failure = subprocess.run(
        [
            sys.executable,
            "-m",
            "infercaliper.benchmark",
            "missing.gguf",
            "--context",
            "1",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert (
        failure.returncode == 2 and "Context" in json.loads(failure.stderr)["message"]
    )
