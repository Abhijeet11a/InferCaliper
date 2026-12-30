"""Community projection privacy, coverage and schema boundaries."""

import json
from copy import deepcopy

import pytest

from infercaliper import ConfigError, community
from infercaliper.measurements import Record


def study(repeats: int = 2) -> Record:
    return {
        "schema_version": 1,
        "suite": "interactive-v1",
        "parameters": 1_200_000_001,
        "model_bytes": 900 << 20,
        "context": 2048,
        "gpu_layers": 0,
        "baseline_threads": 1,
        "candidate_threads": 4,
        "path": "/Users/private/my-model.gguf",
        "sha256": "private-hash",
        "driver": "private-driver",
        "samples": [
            {
                "arm": arm,
                "workload": workload,
                "ttft_ms": 2.4 + i,
                "latency_ms": 17 + 4 * i,
                "tokens_per_second": 24.2 + i,
                "peak_ram_bytes": (513 + i) << 20,
                "peak_vram_bytes": None,
                "passed": i == 0,
                "prompt": "private-question",
                "text": "private-answer",
                "metadata": {"token": "private-key"},
            }
            for i in range(repeats)
            for workload in ("chat", "coding", "rag")
            for arm in ("baseline", "candidate")
        ],
    }


def test_local_projection() -> None:
    report = study()
    before = deepcopy(report)
    result = community.project(report, consent=True)
    assert report == before
    encoded = json.dumps(result, allow_nan=False)
    assert "private" not in encoded
    community.validate(json.loads(encoded))
    assert result["parameters_100m"] == 13
    assert result["model_mib"] == 1024
    assert result["repeats"] == 2
    assert len(result["results"]) == 6
    assert result["results"][0] == {
        "arm": "baseline",
        "workload": "chat",
        "median_ttft_ms": 3,
        "median_latency_ms": 19,
        "median_tps_tenths": 247,
        "peak_ram_mib": 768,
        "peak_vram_mib": None,
        "passes": 1,
    }
    report["samples"].reverse()
    assert community.project(report, consent=True) == result


def test_explicit_consent_before_processing() -> None:
    for consent in (False, 1, "yes", None):
        with pytest.raises(ConfigError, match="consent"):
            community.project({}, consent=consent)  # type: ignore[arg-type]


def test_unknown_metrics_remain_unknown() -> None:
    report = study(5)
    report["samples"][0].update(peak_ram_bytes=None, tokens_per_second=None)
    rows = community.project(report, consent=True)["results"]
    assert rows[0]["peak_ram_mib"] is rows[0]["median_tps_tenths"] is None
    assert rows[1]["peak_ram_mib"] == 768


@pytest.mark.parametrize("repeats", [0, 6])
def test_out_of_range_repeats(repeats: int) -> None:
    with pytest.raises(ConfigError):
        community.project(study(repeats), consent=True)


def test_unbalanced_samples() -> None:
    report = study()
    report["samples"][1] = report["samples"][0]
    with pytest.raises(ConfigError):
        community.project(report, consent=True)


@pytest.mark.parametrize(
    "key, value",
    [
        ("schema_version", 2),
        ("suite", "synthetic"),
        ("model_bytes", False),
        ("parameters", "private-label"),
        ("samples", [None] * 6),
        ("context", 1024.1),
        ("candidate_threads", "private-name"),
    ],
)
def test_wrong_report(key: str, value: object) -> None:
    report = study()
    report[key] = value
    with pytest.raises(ConfigError) as exc:
        community.project(report, consent=True)
    assert "private" not in str(exc.value)


@pytest.mark.parametrize(
    "key, value",
    [
        ("arm", "private-user"),
        ("workload", "private-prompt"),
        ("ttft_ms", float("nan")),
        ("latency_ms", 0.1),
        ("tokens_per_second", float("inf")),
        ("peak_ram_bytes", True),
        ("peak_vram_bytes", -1),
        ("passed", 1),
    ],
)
def test_invalid_measurement(key: str, value: object) -> None:
    report = study()
    report["samples"][0][key] = value
    with pytest.raises(ConfigError) as exc:
        community.project(report, consent=True)
    assert "private" not in str(exc.value)


@pytest.mark.parametrize(
    "field, value",
    [
        ("schema_version", True),
        ("schema_version", 2),
        ("provenance", "private-id"),
        ("model_mib", 1000),
        ("context", "private-name"),
        ("candidate_threads", 0),
        ("baseline_threads", 1.0),
        ("gpu_layers", -1),
        ("repeats", 6),
        ("results", []),
        ("path", "/private/file"),
    ],
)
def test_closed_schema(field: str, value: object) -> None:
    result = community.project(study(), consent=True)
    result[field] = value
    with pytest.raises(ConfigError):
        community.validate(result)


@pytest.mark.parametrize(
    "field, value",
    [
        ("workload", "coding"),
        ("arm", "candidate"),
        ("prompt", "private"),
        ("passes", 2),
        ("median_ttft_ms", 100),
        ("median_tps_tenths", 10.1),
        ("peak_vram_mib", "private"),
    ],
)
def test_closed_row_schema(field: str, value: object) -> None:
    result = community.project(study(1), consent=True)
    result["results"][0][field] = value
    with pytest.raises(ConfigError):
        community.validate(result)
