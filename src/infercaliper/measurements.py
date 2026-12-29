"""llama-bench sample validation and analysis. No inferred application timings."""

import json
import math
from statistics import median, stdev
from typing import Any

from .config import BackendError
from .workloads import Trial

Record = dict[str, Any]


def _unique(pairs: list[tuple[str, Any]]) -> Record:
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError
    return row


def parse_sample(output: str, trial: Trial, cpu_reference: bool) -> Record:
    """Retain original numeric observations, omitting the local model filename."""
    try:
        rows = json.loads(output, object_pairs_hook=_unique)
        if (
            not isinstance(rows, list)
            or len(rows) != 1
            or not isinstance(rows[0], dict)
        ):
            raise ValueError
        row = rows[0]
        json.dumps(row, allow_nan=False)
        row.pop("model_filename", None)
        expected = {
            "n_prompt": trial.tokens if trial.kind == "prefill" else 0,
            "n_gen": trial.tokens if trial.kind == "decode" else 0,
            "n_depth": trial.depth,
        }
        for key, value in expected.items():
            if type(row[key]) is not int or row[key] != value:
                raise ValueError
        if (
            type(row["n_threads"]) is not int
            or row["n_threads"] < 1
            or type(row["n_gpu_layers"]) is not int
        ):
            raise ValueError
        if row["n_gpu_layers"] < -1 or (cpu_reference and row["n_gpu_layers"] != 0):
            raise ValueError
        ns, ts = row["samples_ns"], row["samples_ts"]
        if (
            not isinstance(ns, list)
            or not isinstance(ts, list)
            or len(ns) != 1
            or len(ts) != 1
        ):
            raise ValueError
        if (
            type(ns[0]) is not int
            or not 0 < ns[0] < 2**63
            or type(ts[0]) not in (float, int)
            or ts[0] <= 0
        ):
            raise ValueError
        seconds = ns[0] / 1e9
        rate = trial.tokens / seconds
        if not math.isclose(rate, ts[0], rel_tol=1e-5, abs_tol=1e-6):
            raise ValueError
        return {
            "raw": row,
            "backend_seconds": seconds,
            "tokens_per_second": rate,
            "seconds_per_output_token": seconds / trial.tokens
            if trial.kind == "decode"
            else None,
        }
    except (TypeError, KeyError, ValueError, RecursionError, OverflowError):
        raise BackendError(
            "Invalid llama-bench metrics or mismatched token counts, depth or configuration."
        ) from None


def configuration(row: Record) -> Record:
    dynamic = {
        "test_time",
        "n_prompt",
        "n_gen",
        "n_depth",
        "avg_ns",
        "stddev_ns",
        "avg_ts",
        "stddev_ts",
        "samples_ns",
        "samples_ts",
    }
    return {k: v for k, v in row.items() if k not in dynamic}


def distribution(values: list[float]) -> Record:
    """Nearest rank percentiles and a distribution-free median interval."""
    ordered = sorted(values)
    n = len(values)
    center = median(values)
    deviations = [abs(v - center) for v in values]
    mad = median(deviations)
    # Invert the two-sided sign test. No finite order-statistic CI at n < 6.
    tail = 0
    interval = None
    for i in range(n // 2):
        tail += math.comb(n, i)
        if 40 * tail > 2**n:
            break
        interval = [ordered[i], ordered[-i - 1]]
    return {
        "n": n,
        "median": center,
        "mad": mad,
        "sample_sd": stdev(values) if n > 1 else None,
        "median_ci95": interval,
        "p95": ordered[math.ceil(0.95 * n) - 1],
        "p99": ordered[math.ceil(0.99 * n) - 1],
        "outlier_indices": [
            i for i, d in enumerate(deviations) if n >= 3 and 0.67449 * d > 3.5 * mad
        ],
    }


def summarize(attempts: list[Record], status: str) -> Record:
    samples = [a for a in attempts if a["status"] == "ok"]
    failures = sum(
        a["status"] in ("failed", "infeasible", "interrupted") for a in attempts
    )
    phases: Record = {}
    unstable = False
    for phase in ("measurement", "holdout"):
        phases[phase] = {}
        for kind in ("prefill", "decode"):
            group = [a for a in samples if a["phase"] == phase and a["kind"] == kind]
            if not group:
                continue
            rates = distribution([a["tokens_per_second"] for a in group])
            phases[phase][kind] = {
                "tokens_per_second": rates,
                "backend_seconds": distribution([a["backend_seconds"] for a in group]),
                "seconds_per_output_token": distribution(
                    [a["seconds_per_output_token"] for a in group]
                )
                if kind == "decode"
                else None,
                "attempt_ids": [a["id"] for a in group],
            }
            sd = rates["sample_sd"]
            if sd is not None and sd > 0.10 * rates["median"]:
                unstable = True
            if phase == "holdout" and kind in phases["measurement"]:
                reference = phases["measurement"][kind]["tokens_per_second"]["median"]
                if abs(reference - rates["median"]) > 0.10 * reference:
                    unstable = True
    stability = "inconclusive"
    if status == "complete":
        if unstable:
            stability = "unstable"
        elif (
            not failures
            and all(phases.values())
            and all(
                g["tokens_per_second"]["n"] >= 3
                for p in phases.values()
                for g in p.values()
            )
        ):
            stability = "stable"
    return {
        "status": status,
        "stability": stability,
        "trial_failure_rate": failures / len(attempts) if attempts else None,
        "attempt_count": len(attempts),
        "backend": phases,
        "application": {
            "ttft_seconds": None,
            "request_latency_seconds": None,
            "latency_percentiles_seconds": None,
        },
        "kernel": None,
        "model_load_seconds": None,
        "initialization_seconds": None,
        "energy_joules_per_output_token": None,
        "selected_configuration": None,
    }


def compare_rates(baseline: Record, other: Record, kind: str) -> str:
    """Conservative evidence check on compatible completed experiments only."""
    if baseline["compatibility"] != other["compatibility"]:
        raise ValueError("Incompatible workload, cache conditions or environment.")
    direction = set()
    for phase in ("measurement", "holdout"):
        stats = []
        for experiment in (baseline, other):
            summary = experiment["summary"]
            if (
                not summary
                or summary["status"] != "complete"
                or summary["stability"] != "stable"
                or kind not in summary["backend"][phase]
            ):
                return "inconclusive"
            stats.append(summary["backend"][phase][kind]["tokens_per_second"])
        a, b = stats
        low, high = a["median_ci95"], b["median_ci95"]
        if (
            not low
            or not high
            or abs(b["median"] - a["median"]) <= max(a["sample_sd"], b["sample_sd"])
        ):
            return "inconclusive"
        if low[1] < high[0]:
            direction.add("faster")
        elif high[1] < low[0]:
            direction.add("slower")
        else:
            return "inconclusive"
    return direction.pop() if len(direction) == 1 else "inconclusive"
