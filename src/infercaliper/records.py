"""Read-only experiment browsing and path-minimized synthetic measurement exports."""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
from pathlib import Path

from . import experiments, reporting
from .config import ConfigError
from .measurements import Record, compare_rates
from .search import FLAGS


def register(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> argparse._SubParsersAction[argparse.ArgumentParser]:
    group = commands.add_parser(
        "experiments", aliases=["experiment"], help="browse local runs"
    )
    actions = group.add_subparsers(dest="action", required=True)
    for parent, name, help_text in (
        (actions, "list", "list runs, newest first"),
        (actions, "show", "inspect the full local record, including any saved paths"),
        (commands, "compare", "compare a second run against a reference"),
        (commands, "report", "summarize measurements and confirmation evidence"),
        (
            commands,
            "export",
            "export portable measurements, reports or a replay manifest",
        ),
    ):
        parser = parent.add_parser(
            name, help=help_text, description=help_text.capitalize()
        )
        parser.add_argument(
            "--database", type=Path, help="local SQLite experiment journal"
        )
        if name != "list":
            parser.add_argument("id", metavar="ID", help="experiment ID or latest")
        if name == "compare":
            parser.add_argument(
                "--threshold-pct",
                type=float,
                default=5.0,
                help="minimum confirmed throughput drop in both phases (default 5)",
            )
            parser.add_argument(
                "--check",
                action="store_true",
                help="exit 4 on regression, 5 on incompatibility, 6 on inconclusive evidence",
            )
            parser.add_argument("other", metavar="OTHER", help="second ID or latest")
        if name == "export":
            parser.add_argument(
                "--format",
                choices=("json", "csv", "manifest", "yaml", "markdown", "html"),
                default="json",
            )
            parser.add_argument("--output", type=Path, help="new file (default stdout)")
    return actions


def list_runs(db: Path) -> list[Record]:
    if not db.exists():
        return []
    with experiments.reader(db) as conn:
        rows = conn.execute("""
            SELECT id,created,status,schema_version,manifest FROM experiments
            ORDER BY created DESC, rowid DESC""").fetchall()
    runs: list[Record] = []
    for row in rows:
        if row["schema_version"] != experiments.SCHEMA:
            raise ConfigError("Unknown experiment schema version.")
        spec = json.loads(row["manifest"])["compatibility"]
        runs.append(
            {
                "id": row["id"],
                "created": row["created"],
                "status": row["status"],
                "kind": "optimize" if "optimization" in spec else "benchmark",
            }
        )
    return runs


def resolve(db: Path, key: str) -> str:
    if key != "latest":
        return key
    if not db.exists():
        raise ConfigError("No experiments in this journal.")
    with experiments.reader(db) as conn:
        row = conn.execute(
            "SELECT id FROM experiments ORDER BY created DESC, rowid DESC LIMIT 1"
        ).fetchone()
        if row is None:
            raise ConfigError("No experiments in this journal.")
        return str(row["id"])


def _rates(summary: Record) -> Record:
    return {
        phase: {kind: stats["tokens_per_second"] for kind, stats in groups.items()}
        for phase, groups in summary.get("backend", {}).items()
    }


def confirmations(summary: Record) -> list[Record]:
    confirmations = []
    for item in [
        summary.get("confirmation_baseline"),
        *summary.get("confirmation", []),
    ]:
        if item:
            confirmations.append(
                {
                    "index": item.get("index"),
                    "settings": item.get("settings"),
                    "classification": item.get("classification"),
                    "tokens_per_second": _rates(item.get("summary", {})),
                    "observed_system_peaks": item.get("peaks"),
                }
            )
    return confirmations


def report(run: Record) -> Record:
    summary = run["summary"] or {}
    spec = run["compatibility"]
    result: Record = {
        "id": run["id"],
        "created": run["created"],
        "status": run["status"],
        "workload": spec["workload"],
        "baseline": spec.get("baseline"),
        "attempt_count": len(run["attempts"]),
        "successful_attempts": sum(a["status"] == "ok" for a in run["attempts"]),
    }
    if "optimization" not in spec:
        return dict(
            result,
            kind="benchmark",
            stability=summary.get("stability"),
            tokens_per_second=_rates(summary),
            observed_system_peaks=summary.get("observed_system_peaks"),
        )
    return dict(
        result,
        kind="optimize",
        plan=spec["optimization"],
        verdict=summary.get("verdict"),
        selected_configuration={
            k: v
            for k, v in (summary.get("selected_configuration") or {}).items()
            if k in FLAGS
        }
        or None,
        improvement_pct=summary.get("improvement_pct"),
        quality=summary.get("quality"),
        arm_results=summary.get("arm_results"),
        confirmation=confirmations(summary),
    )


def compare(first: Record, other: Record, threshold_pct: float = 5.0) -> Record:
    if type(threshold_pct) not in (int, float) or not 0 <= threshold_pct < 100:
        raise ConfigError(
            "Regression threshold must be between 0 (inclusive) and 100 (exclusive)."
        )
    a, b = first["compatibility"], other["compatibility"]
    missing = object()
    differences = sorted(
        k for k in a.keys() | b.keys() if a.get(k, missing) != b.get(k, missing)
    )
    if first.get("resolved_space") != other.get("resolved_space"):
        differences.append("resolved_space")
    if first["status"] == other["status"] == "complete":
        for field in ("reported_configuration", "reported_default"):
            if (first["summary"] or {}).get(field) != (other["summary"] or {}).get(
                field
            ):
                differences.append(field)
    result: Record = {
        "threshold_pct": threshold_pct,
        "verdict": "incompatible" if differences else "inconclusive",
        "reference": report(first),
        "other": report(other),
        "compatible": not differences,
        "differences": differences,
    }
    if not differences and "optimization" not in a:
        result["tokens_per_second"] = {
            kind: compare_rates(first, other, kind) for kind in ("prefill", "decode")
        }
        changes: Record = {}
        decisions: Record = {}
        for kind, direction in result["tokens_per_second"].items():
            phases: Record = {}
            margins = []
            for phase in ("measurement", "holdout"):
                pair = [
                    _rates(r["summary"] or {}).get(phase, {}).get(kind)
                    for r in (first, other)
                ]
                if not all(pair):
                    continue
                ref, current = pair
                phases[phase] = (
                    100 * (current["median"] - ref["median"]) / ref["median"]
                )
                left, right = ref["median_ci95"], current["median_ci95"]
                if left and right:
                    # Bound the drop even at the least favorable interval endpoints.
                    margins.append(
                        (
                            100 * (left[0] - right[1]) / left[0],
                            100 * (left[1] - right[0]) / left[1],
                        )
                    )
            if not phases and not a["workload"].get(
                "input_tokens" if kind == "prefill" else "output_tokens"
            ):
                continue
            changes[kind] = phases
            decisions[kind] = "inconclusive"
            if len(margins) != 2 or any(
                r["status"] != "complete" or r["summary"]["stability"] != "stable"
                for r in (first, other)
            ):
                continue
            if direction == "slower" and all(
                low >= threshold_pct for low, high in margins
            ):
                decisions[kind] = "regression"
            elif all(high < threshold_pct for low, high in margins):
                decisions[kind] = "within_threshold"
        result.update(change_pct=changes, checks=decisions)
        if "regression" in decisions.values():
            result["verdict"] = "regression"
        elif decisions and "inconclusive" not in decisions.values():
            result["verdict"] = "within_threshold"
    return result


_FIELDS = (
    "id",
    "position",
    "arm",
    "index",
    "confirmation",
    "phase",
    "repetition",
    "kind",
    "tokens",
    "depth",
    "status",
    "tokens_per_second",
    "backend_seconds",
    "seconds_per_output_token",
    "process_wall_seconds",
    "elapsed_seconds",
    "settings",
    "n_gpu_layers",
    "observed_peak_system_ram_unavailable_bytes",
    "observed_peak_device_vram_used_bytes",
)


def _settings(values: Record | None) -> Record:
    return {k: v for k, v in (values or {}).items() if k in FLAGS}


def _summary(summary: Record) -> Record:
    # Project known scientific fields. Backend diagnostics, commands and raw
    # configurations can contain local paths or arbitrary environment data.
    clean: Record = {
        k: summary[k]
        for k in (
            "status",
            "stability",
            "trial_failure_rate",
            "attempt_count",
            "backend",
            "observed_system_peaks",
            "verdict",
            "quality",
            "elapsed_seconds",
            "pareto",
            "pareto_axes",
            "minima",
            "arm_results",
            "finalists",
            "improvement_pct",
        )
        if k in summary
    }
    for name in (
        "reported_configuration",
        "reported_default",
        "selected_configuration",
    ):
        if summary.get(name):
            clean[name] = _settings(summary[name])
    if summary.get("reason") in (
        "No independently demonstrated improvement.",
        "No eligible screening results.",
        "No supported alternatives.",
        "Duration budget exhausted.",
        "Cancelled.",
    ):
        clean["reason"] = summary["reason"]

    def trial(item: Record) -> Record:
        result: Record = {
            k: item[k]
            for k in (
                "index",
                "arm",
                "classification",
                "score",
                "peaks",
                "time",
                "decode",
                "prefill",
                "ram",
                "memory",
                "comparison",
                "improvement_pct",
            )
            if k in item
        }
        result["settings"] = _settings(item.get("settings"))
        if item.get("reason") in (
            "Missing in-run telemetry.",
            "Backend step duration exceeded.",
            "Unstable or insufficient measurements.",
        ):
            result["reason"] = item["reason"]
        if "summary" in item:
            result["summary"] = _summary(item["summary"])
        return result

    for name in ("baseline", "confirmation_baseline", "stopped_trial"):
        if isinstance(summary.get(name), dict):
            clean[name] = trial(summary[name])
    if "search" in summary:
        clean["search"] = {
            arm: [trial(t) for t in items] for arm, items in summary["search"].items()
        }
        clean["confirmation"] = [trial(t) for t in summary.get("confirmation", [])]
    return clean


def manifest(run: Record) -> Record:
    spec = run["compatibility"]
    portable = {
        k: spec[k]
        for k in (
            "method_version",
            "infercaliper_version",
            "python",
            "os_release",
            "hardware",
            "hardware_sha256",
            "model",
            "backend",
            "workload",
            "baseline",
            "allow_cuda",
            "search_space",
            "order_seed",
            "optimization",
        )
        if k in spec
    }
    for key, fields in (
        ("model", ("sha256", "architecture", "bytes", "parameters")),
        ("backend", ("sha256", "build", "commit", "flags", "devices")),
        (
            "hardware",
            (
                "cpu",
                "logical_threads",
                "os",
                "architecture",
                "manufacturer",
                "physical_cores",
                "instructions",
                "total_ram",
                "gpus",
            ),
        ),
    ):
        if key in portable:
            portable[key] = {k: v for k, v in spec[key].items() if k in fields}
    # Version lines and model metadata are free-form, even for local files.
    for field, name in (
        ("backend", "build"),
        ("model", "architecture"),
        ("hardware", "cpu"),
        ("hardware", "manufacturer"),
    ):
        value = portable.get(field, {}).get(name)
        if isinstance(value, str) and (
            not re.fullmatch(r"[\w .(),+-]{1,160}", value)
            or re.search(r"(?i)\b(password|secret|token|bearer|api.key)\b", value)
        ):
            portable[field][name] = "redacted"
    result: Record = {
        "schema_version": run["schema_version"],
        "compatibility": portable,
        "resolved_space": run.get("resolved_space"),
    }
    summary = run["summary"] or {}
    if run["status"] == "complete" and summary.get("search"):
        result["screening_order"] = {
            arm: [t["index"] for t in items] for arm, items in summary["search"].items()
        }
    return result


def export(run: Record, fmt: str) -> Record | str:
    config = manifest(run)
    if fmt == "manifest":
        return config
    if fmt == "yaml":
        return (
            "---\n"
            + json.dumps(config, indent=2, allow_nan=False, sort_keys=True)
            + "\n"
        )
    rows = [{k: a.get(k) for k in _FIELDS} for a in run["attempts"]]
    for row, attempt in zip(rows, run["attempts"], strict=True):
        row["settings"] = _settings(row["settings"])
        layers = attempt.get("raw", {}).get("n_gpu_layers")
        if type(layers) is int and layers >= 0:
            row["n_gpu_layers"] = layers
    if fmt in ("json", "markdown", "html"):
        data = {
            **report(run),
            **config,
            "attempts": rows,
            "summary": _summary(run["summary"] or {}),
        }
        return data if fmt == "json" else reporting.render(data, fmt)
    if fmt != "csv":
        raise ConfigError("Unknown export format.")
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=_FIELDS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        row["settings"] = experiments.encode(row["settings"])
        for field, value in row.items():
            if isinstance(value, str) and value.lstrip().startswith(
                ("=", "+", "-", "@")
            ):
                row[field] = "'" + value
        writer.writerow(row)
    return stream.getvalue()


def run(args: argparse.Namespace, db: Path) -> Record | str:
    if getattr(args, "action", None) == "list":
        return {"experiments": list_runs(db)}
    record = experiments.read(db, resolve(db, args.id))
    if args.command == "compare":
        return compare(
            record, experiments.read(db, resolve(db, args.other)), args.threshold_pct
        )
    if args.command == "report":
        return report(record)
    if args.command != "export":
        return record
    data = export(record, args.format)
    if args.output is None:
        return data
    content = (
        data
        if isinstance(data, str)
        else json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    try:
        with args.output.open("x", encoding="utf-8", newline="") as target:
            target.write(content)
    except FileExistsError:
        raise ConfigError(
            "Export destination already exists. Choose a new file."
        ) from None
    return {"id": record["id"], "format": args.format, "output": str(args.output)}
