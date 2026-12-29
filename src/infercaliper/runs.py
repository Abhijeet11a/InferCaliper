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


def saved(args: argparse.Namespace, db: Path) -> tuple[Workload, Record | None]:
    source = args.id
    path = Path(source)
    if args.action == "reproduce" and path.is_file():
        with path.open("rb") as stream:
            data = stream.read(32 * 1024 * 1024 + 1)
        if len(data) > 32 * 1024 * 1024:
            raise ConfigError("Manifest exceeds 32 MiB. Use a local experiment ID.")
        row = json.loads(data)
    else:
        row = experiments.read(db, records.resolve(db, source))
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
    if spec["allow_cuda"] is not args.allow_cuda:
        raise ConfigError(
            "CUDA permission must match the saved run. Pass --allow-cuda only for a trusted CUDA run."
        )
    args.cpu_reference = spec["baseline"] == "cpu-reference"
    if args.action == "resume":
        if row["status"] not in ("interrupted", "running"):
            raise ConfigError(
                "Only interrupted experiments can resume. Use reproduce for a fresh run."
            )
        args.resume = row["id"]
    w = Workload(**spec["workload"])
    if asdict(w) != spec["workload"]:
        raise ConfigError("Incomplete workload.")
    plan = spec.get("optimization")
    if "optimization" in spec:
        if (
            not isinstance(plan, dict)
            or args.cpu_reference
            or plan["cuda"] is not args.allow_cuda
        ):
            raise ConfigError("Invalid saved device settings.")
        optimize.validate(w, plan)
    for field in ("model", "backend"):
        local = getattr(args, field)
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
        try:
            w, plan = saved(args, db)
        except (
            KeyError,
            TypeError,
            AttributeError,
            ValueError,
            RecursionError,
        ) as exc:
            raise ConfigError(
                "Invalid experiment manifest or search settings."
            ) from exc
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
