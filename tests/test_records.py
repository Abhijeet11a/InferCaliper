"""Public read commands against a real SQLite journal with synthetic observations."""

import argparse
import csv
import json
from pathlib import Path

import pytest

from infercaliper import experiments, records
from infercaliper.config import ConfigError
from infercaliper.measurements import Record, summarize
from infercaliper.workloads import Trial


def invoke(db: Path, *words: str) -> Record | str:
    parser = argparse.ArgumentParser()
    records.register(parser.add_subparsers(dest="command"))
    args = parser.parse_args([*words, "--database", str(db)])
    return records.run(args, args.database)


def sample(db: Path, rate: int = 10, seed: int = 0, tuning: bool = False) -> str:
    spec: Record = {"workload": {"seed": seed}}
    if tuning:
        spec["optimization"] = {"strategy": "adaptive"}
    with experiments.journal(db) as conn:
        key = experiments.start(
            conn, {"compatibility": spec, "initial_hardware": {"name": "private"}}, None
        )
        for pos in range(12):
            phase = "measurement" if pos < 6 else "holdout"
            trial = Trial(phase, pos % 6, "decode", 1, 0)
            attempt = experiments.begin(conn, key, pos, trial)
            experiments.finish(
                conn,
                key,
                attempt,
                "ok",
                {
                    "backend_seconds": 1 / rate,
                    "tokens_per_second": rate,
                    "seconds_per_output_token": 1 / rate,
                    "raw": {"data": "private"},
                },
                None,
            )
        summary = summarize(experiments.attempts(conn, key), "complete")
        if tuning:
            summary = {
                "status": "complete",
                "verdict": "inconclusive",
                "confirmation_baseline": {"summary": summary, "commands": ["private"]},
            }
        experiments.finalize(conn, key, summary)
    return key


def test_browse(tmp_path: Path) -> None:
    db = tmp_path / "results #1.db"
    assert invoke(db, "experiment", "list") == {"experiments": []}
    assert not db.exists()
    key = sample(db)
    second = sample(db, tuning=True)
    before = db.read_bytes()
    assert records.resolve(db, "latest") == second
    assert [(item["kind"], item["id"]) for item in records.list_runs(db)] == [
        ("optimize", second),
        ("benchmark", key),
    ]
    detail = invoke(db, "experiments", "show", key)
    assert isinstance(detail, dict) and len(detail["attempts"]) == 12
    with pytest.raises(ConfigError):
        invoke(db, "experiment", "show", "' OR 1=1")
    assert db.read_bytes() == before


def test_compare(tmp_path: Path) -> None:
    db = tmp_path / "runs.db"
    result = invoke(db, "compare", sample(db), sample(db, 20))
    assert isinstance(result, dict)
    assert result["tokens_per_second"] == {
        "decode": "faster",
        "prefill": "inconclusive",
    }
    different = invoke(db, "compare", sample(db), sample(db, 20, seed=1))
    assert isinstance(different, dict) and not different["compatible"]
    assert "faster" not in json.dumps(different)


@pytest.mark.parametrize("tuning", [True, False])
def test_export(tmp_path: Path, tuning: bool) -> None:
    db = tmp_path / "runs.db"
    key = sample(db, tuning=tuning)
    report = invoke(db, "report", key)
    assert isinstance(report, dict) and "private" not in json.dumps(report)
    assert report["attempt_count"] == 12
    target = tmp_path / "output.json"
    invoke(db, "export", key, "--output", str(target))
    exported = target.read_text(encoding="utf-8")
    assert "private" not in exported
    assert len(json.loads(exported)["attempts"]) == 12
    with pytest.raises(ConfigError):
        invoke(db, "export", key, "--format", "csv", "--output", str(target))
    assert target.read_text(encoding="utf-8") == exported
    csv_data = invoke(db, "export", key, "--format", "csv")
    assert isinstance(csv_data, str) and "private" not in csv_data
    rows = list(csv.DictReader(csv_data.splitlines()))
    assert len(rows) == 12 and rows[0]["tokens_per_second"] == "10"


def test_running_experiment_is_inconclusive(tmp_path: Path) -> None:
    db = tmp_path / "history.db"
    with pytest.raises(ConfigError, match="No experiments"):
        invoke(db, "report", "latest")
    assert not db.exists()
    reference = sample(db)
    with experiments.journal(db) as writer:
        key = experiments.start(
            writer, {"compatibility": {"workload": {"seed": 0}}}, None
        )
        trial = Trial("measurement", 0, "decode", 8, 0)
        experiments.begin(writer, key, 0, trial, design={"arm": "=1+2"})
        result = invoke(db, "compare", reference, "latest")
        assert isinstance(result, dict) and result["other"]["status"] == "running"
        assert result["tokens_per_second"]["decode"] == "inconclusive"
        data = invoke(db, "export", key, "--format", "csv")
        assert isinstance(data, str)
        assert next(csv.DictReader(data.splitlines()))["arm"] == "'=1+2"


@pytest.mark.parametrize(
    "rate,threshold,code",
    [(95, 5, 4), (95, 6, 0), (100, 5, 0), (99, 1, 4), (100, 0, 6)],
)
def test_regression_cli(tmp_path: Path, rate: int, threshold: int, code: int) -> None:
    import subprocess

    db = tmp_path / "ci.db"
    old, new = sample(db, 100), sample(db, rate)
    result = subprocess.run(
        [
            "infercaliper",
            "--json",
            "compare",
            old,
            new,
            "--database",
            str(db),
            "--check",
            "--threshold-pct",
            str(threshold),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == code, result.stderr
    data = json.loads(result.stdout)
    assert data["change_pct"]["decode"] == {
        "measurement": rate - 100,
        "holdout": rate - 100,
    }
    assert (
        data["verdict"]
        == {0: "within_threshold", 4: "regression", 6: "inconclusive"}[code]
    )


def test_comparison_guards(tmp_path: Path) -> None:
    db = tmp_path / "runs.db"
    a, b = [experiments.read(db, sample(db, rate)) for rate in (100, 80)]
    for value in (float("nan"), float("inf"), -1, 100, True):
        with pytest.raises(ConfigError):
            records.compare(a, b, value)
    stats = b["summary"]["backend"]["holdout"]["decode"]["tokens_per_second"]
    stats["median_ci95"] = [79, 98]
    assert records.compare(a, b)["verdict"] == "inconclusive"
    b["summary"]["reported_configuration"] = {"n_threads": 4}
    assert records.compare(a, b)["differences"] == ["reported_configuration"]
    for field in (
        "hardware",
        "backend",
        "model",
        "workload",
        "baseline",
        "method_version",
    ):
        altered = dict(b, compatibility={**b["compatibility"], field: None})
        result = records.compare(a, altered)
        assert result["verdict"] == "incompatible" and field in result["differences"]


def test_portable_formats(tmp_path: Path) -> None:
    db = tmp_path / "runs.db"
    run = experiments.read(db, sample(db))
    run["summary"]["reported_configuration"] = {"model_path": "private", "n_threads": 2}
    run["compatibility"]["backend"] = {
        "executable": "private",
        "sha256": "abc",
        "build": "1.0 /private/path",
    }
    run["summary"]["reason"] = "private"
    run["attempts"][0]["settings"] = {"password": "private"}
    for fmt in ("json", "csv", "manifest", "markdown", "yaml", "html"):
        data = records.export(run, fmt)
        assert "private" not in str(data)
        assert data == records.export(run, fmt)
    yaml = records.export(run, "yaml")
    assert isinstance(yaml, str) and json.loads(
        yaml.removeprefix("---")
    ) == records.manifest(run)
    with pytest.raises(ConfigError):
        records.export(run, "bogus")
