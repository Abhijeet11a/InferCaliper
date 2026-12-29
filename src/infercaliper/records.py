"""Read-only experiment browsing and path-minimized synthetic measurement exports."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

from . import experiments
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
            "export a JSON run or CSV attempts without local commands",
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
            parser.add_argument("other", metavar="OTHER", help="second ID or latest")
        if name == "export":
            parser.add_argument("--format", choices=("json", "csv"), default="json")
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


def _compare(first: Record, other: Record) -> Record:
    a, b = first["compatibility"], other["compatibility"]
    missing = object()
    differences = sorted(
        k for k in a.keys() | b.keys() if a.get(k, missing) != b.get(k, missing)
    )
    if first.get("resolved_space") != other.get("resolved_space"):
        differences.append("resolved_space")
    result: Record = {
        "reference": report(first),
        "other": report(other),
        "compatible": not differences,
        "differences": differences,
    }
    if not differences and "optimization" not in a:
        result["tokens_per_second"] = {
            kind: compare_rates(first, other, kind) for kind in ("prefill", "decode")
        }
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
    "observed_peak_system_ram_unavailable_bytes",
    "observed_peak_device_vram_used_bytes",
)


def _export(run: Record, fmt: str) -> Record | str:
    rows = [{k: a.get(k) for k in _FIELDS} for a in run["attempts"]]
    if fmt == "json":
        return {
            **report(run),
            "schema_version": run["schema_version"],
            "compatibility": run["compatibility"],
            "resolved_space": run.get("resolved_space"),
            "attempts": rows,
        }
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=_FIELDS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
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
        return _compare(record, experiments.read(db, resolve(db, args.other)))
    if args.command == "report":
        return report(record)
    if args.command != "export":
        return record
    data = _export(record, args.format)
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
