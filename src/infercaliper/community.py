"""Opt-in, local-only projection of validated interactive reports.

Version 1 contains no free text, timestamps, identifiers or individual samples.
Sizes are upper buckets. Missing observations suppress the entire group's
metric. Provenance describes the method and does not attest authenticity.
"""

from statistics import median
from typing import Any

from .config import ConfigError
from .measurements import Record

_PROVENANCE = "infercaliper/interactive-v1/llama-server"
_GROUPS = tuple(
    (arm, workload)
    for arm in ("baseline", "candidate")
    for workload in ("chat", "coding", "rag")
)
_SETTINGS = ("context", "gpu_layers", "baseline_threads", "candidate_threads")
_MAX_MIB = 1 << 24
_MAX_MS = 3_600_000


def _require(condition: bool) -> None:
    if not condition:
        raise ConfigError("Invalid or incomplete community benchmark data.")


def _integer(value: object, low: int, high: int) -> None:
    _require(type(value) is int and low <= value <= high)


def _size(mib: int) -> None:
    _integer(mib, 0, _MAX_MIB)
    _require(mib % 256 == 0)


def validate(payload: Record) -> None:
    """Reject unknown versions, extra fields and noncanonical aggregate rows."""
    _require(
        type(payload) is dict
        and payload.keys()
        == {
            "schema_version",
            "provenance",
            "parameters_100m",
            "model_mib",
            *_SETTINGS,
            "repeats",
            "results",
        }
    )
    _integer(payload["schema_version"], 1, 1)
    _require(payload["provenance"] == _PROVENANCE)
    _integer(payload["parameters_100m"], 1, 1_000_000)
    _size(payload["model_mib"])
    _require(payload["model_mib"] > 0)
    _integer(payload["context"], 256, 32768)
    _integer(payload["gpu_layers"], 0, 4096)
    for name in ("baseline_threads", "candidate_threads"):
        _integer(payload[name], 1, 4096)
    repeats = payload["repeats"]
    _integer(repeats, 1, 5)
    rows = payload["results"]
    _require(type(rows) is list and len(rows) == len(_GROUPS))
    for row, group in zip(rows, _GROUPS):
        _require(
            type(row) is dict
            and row.keys()
            == {
                "arm",
                "workload",
                "median_ttft_ms",
                "median_latency_ms",
                "median_tps_tenths",
                "peak_ram_mib",
                "peak_vram_mib",
                "passes",
            }
        )
        _require((row["arm"], row["workload"]) == group)
        _integer(row["passes"], 0, repeats)
        _integer(row["median_latency_ms"], 0, _MAX_MS)
        _integer(row["median_ttft_ms"], 0, row["median_latency_ms"])
        if row["median_tps_tenths"] is not None:
            _integer(row["median_tps_tenths"], 0, 10_000_000)
        for key in ("peak_ram_mib", "peak_vram_mib"):
            if row[key] is not None:
                _size(row[key])


def _bucket(size: int) -> int:
    return ((size + (256 << 20) - 1) // (256 << 20)) * 256


def _peak(rows: list[Record], key: str) -> int | None:
    values: list[Any] = [row.get(key) for row in rows]
    for value in values:
        if value is not None:
            _integer(value, 0, _MAX_MIB << 20)
    return None if None in values else _bucket(max(values))


def _aggregate(arm: str, workload: str, rows: list[Record]) -> Record:
    rates = []
    for row in rows:
        _require(type(row.get("passed")) is bool)
        for key in ("latency_ms", "ttft_ms"):
            value: Any = row.get(key)
            _require(type(value) in (int, float) and 0 <= value <= _MAX_MS)
        _require(row["ttft_ms"] <= row["latency_ms"])
        rate = row.get("tokens_per_second")
        if rate is not None:
            _require(type(rate) in (int, float) and 0 < rate <= 1_000_000)
            rates.append(rate)
    return {
        "arm": arm,
        "workload": workload,
        "median_ttft_ms": round(median(row["ttft_ms"] for row in rows)),
        "median_latency_ms": round(median(row["latency_ms"] for row in rows)),
        "median_tps_tenths": round(10 * median(rates))
        if len(rates) == len(rows)
        else None,
        "peak_ram_mib": _peak(rows, "peak_ram_bytes"),
        "peak_vram_mib": _peak(rows, "peak_vram_bytes"),
        "passes": sum(row["passed"] for row in rows),
    }


def project(report: Record, *, consent: bool) -> Record:
    """Create a fresh aggregate for local review. No consent to upload is implied."""
    if consent is not True:
        raise ConfigError("Community export requires explicit consent.")
    _require(type(report) is dict and report.get("suite") == "interactive-v1")
    _integer(report.get("schema_version"), 1, 1)
    _integer(report.get("parameters"), 1, 100_000_000_000_000)
    _integer(report.get("model_bytes"), 1, _MAX_MIB << 20)
    samples: Any = report.get("samples")
    _require(type(samples) is list and 6 <= len(samples) <= 30)
    groups: dict[tuple[str, str], list[Record]] = {pair: [] for pair in _GROUPS}
    for sample in samples:
        _require(type(sample) is dict)
        pair = (sample.get("arm"), sample.get("workload"))
        _require(pair in _GROUPS)
        groups[pair].append(sample)
    repeats = len(samples) // len(groups)
    _require(all(len(rows) == repeats for rows in groups.values()))
    payload = {
        "schema_version": 1,
        "provenance": _PROVENANCE,
        "parameters_100m": (report["parameters"] + 99_999_999) // 100_000_000,
        "model_mib": _bucket(report["model_bytes"]),
        **{key: report.get(key) for key in _SETTINGS},
        "repeats": repeats,
        "results": [
            _aggregate(arm, workload, rows) for (arm, workload), rows in groups.items()
        ],
    }
    validate(payload)
    return payload
