"""Translate CLI requests and saved settings to the existing guarded runners."""

import argparse
import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from . import baseline, benchmark, experiments, optimization, optimize, records
from .config import ConfigError
from .measurements import Record
from .workloads import Workload


def read_manifest(path: Path) -> Record:
    with path.open("rb") as stream:
        data = stream.read(32 * 1024 * 1024 + 1)
    if len(data) > 32 * 1024 * 1024:
        raise ConfigError("Manifest exceeds 32 MiB. Use a local experiment ID.")
    try:
        row = json.loads(data)
    except (ValueError, RecursionError) as exc:
        raise ConfigError("Invalid JSON manifest.") from exc
    if not isinstance(row, dict):
        raise ConfigError("Expected a manifest object.")
    return row


def saved(args: argparse.Namespace, db: Path) -> tuple[Workload, Record | None]:
    path = Path(args.id)
    if args.action == "reproduce" and path.is_file():
        row = read_manifest(path)
    else:
        row = experiments.read(db, records.resolve(db, args.id))
    if args.action == "resume":
        if row["status"] not in ("interrupted", "running"):
            raise ConfigError(
                "Only interrupted experiments can resume. Use reproduce for a fresh run."
            )
        args.resume = row["id"]
    result = load_spec(row, args.model, args.backend, args.allow_cuda)
    args.cpu_reference = row["compatibility"]["baseline"] == "cpu-reference"
    return result


def load_spec(
    row: Record, model: Path, backend: Path, allow_cuda: bool
) -> tuple[Workload, Record | None]:
    try:
        return _validate(row, model, backend, allow_cuda)
    except (
        KeyError,
        TypeError,
        AttributeError,
        ValueError,
        RecursionError,
        OverflowError,
    ) as exc:
        raise ConfigError("Invalid experiment manifest or search settings.") from exc


def _validate(
    row: Record, model: Path, backend: Path, allow_cuda: bool
) -> tuple[Workload, Record | None]:
    if (
        not isinstance(row, dict)
        or type(row.get("schema_version")) is not int
        or row["schema_version"] != experiments.SCHEMA
    ):
        raise ConfigError("Expected a version 1 InferCaliper export.")
    spec = row["compatibility"]
    if (
        type(spec["method_version"]) is not int
        or spec["method_version"] != 1
        or spec["baseline"]
        not in (
            "backend-default",
            "cpu-reference",
        )
    ):
        raise ConfigError("Unsupported method or reference.")
    if spec["allow_cuda"] is not allow_cuda:
        raise ConfigError(
            "CUDA permission must match the saved run. Pass --allow-cuda only for a trusted CUDA run."
        )
    w = Workload(**spec["workload"])
    if asdict(w) != spec["workload"]:
        raise ConfigError("Incomplete workload.")
    plan = spec.get("optimization")
    if "optimization" in spec:
        if (
            not isinstance(plan, dict)
            or spec["baseline"] == "cpu-reference"
            or plan["cuda"] is not allow_cuda
        ):
            raise ConfigError("Invalid saved device settings.")
        if "screening_order" in row:
            plan = dict(
                plan,
                replay=row["screening_order"],
                space_digest=hashlib.sha256(
                    experiments.encode(row["resolved_space"]).encode()
                ).hexdigest(),
            )
        optimize.validate(w, plan)
    for field in ("model", "backend"):
        local = model if field == "model" else backend
        if not local.is_file():
            raise ConfigError(f"Select a local --{field} file.")
        with local.open("rb") as stream:
            if (
                hashlib.file_digest(stream, "sha256").hexdigest()
                != spec[field]["sha256"]
            ):
                raise ConfigError(
                    f"Selected {field} differs from the saved SHA-256 digest."
                )
    return w, plan


def execute(
    args: argparse.Namespace, db: Path, started: Callable[[str], None]
) -> Record:
    if args.show is not None:
        return experiments.read(db, args.show)
    if not args.model:
        raise ConfigError("Provide a local GGUF model. See --help for usage.")
    if args.command == "optimize":
        w, plan = optimize.build(args)
    elif args.command == "benchmark":
        w, plan = benchmark.build(args), None
    else:
        w, plan = saved(args, db)
    if args.dry_run:
        return {
            "dry_run": True,
            "database": str(db),
            "model": str(args.model),
            "backend": str(args.backend or "PATH"),
            "workload": asdict(w),
            "optimization": plan,
            "cpu_reference": args.cpu_reference,
            "allow_cuda": args.allow_cuda,
            "resume": args.resume,
        }
    if plan:
        return optimization.run(
            args.model, args.backend, db, w, plan, args.resume, started
        )
    return baseline.run(
        args.model,
        args.backend,
        db,
        w,
        cpu_reference=args.cpu_reference,
        allow_cuda=args.allow_cuda,
        resume=args.resume,
        on_start=started,
    )
