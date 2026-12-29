"""Run a Stage 3 baseline with python -m infercaliper.benchmark."""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from . import baseline, experiments
from .config import ConfigError, InferCaliperError, load_config
from .workloads import PROFILES, Workload


def register(parser: argparse.ArgumentParser, *, standalone: bool = True) -> None:
    parser.add_argument("model", nargs="?", type=Path, help="local GGUF file")
    parser.add_argument("--backend", type=Path)
    parser.add_argument("--database", type=Path)
    if standalone:
        parser.add_argument("--config", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", metavar="ID")
    mode.add_argument(
        "--show",
        metavar="ID",
        help="read all persisted observations without running inference",
    )
    device = parser.add_mutually_exclusive_group()
    device.add_argument(
        "--cpu-reference",
        action="store_true",
        help="explicit CPU alternative, overrides backend device defaults",
    )
    device.add_argument(
        "--allow-cuda",
        action="store_true",
        help="permit a verified single CUDA0 backend default",
    )
    parser.add_argument("--profile", choices=PROFILES, default="chat")
    parser.add_argument("--input-tokens", type=int)
    parser.add_argument("--output-tokens", type=int)
    parser.add_argument(
        "--context",
        type=int,
        help="total occupied tokens including any synthetic history prefix",
    )
    parser.add_argument("--repetitions", type=int, default=Workload.repetitions)
    parser.add_argument(
        "--warmups",
        type=int,
        default=Workload.warmups,
        help="extra rounds retained in SQLite and excluded from summaries",
    )
    parser.add_argument("--holdouts", type=int, default=Workload.holdouts)
    parser.add_argument("--concurrency", type=int, default=Workload.concurrency)
    parser.add_argument(
        "--cache", choices=["backend-warmup", "fresh-process"], default=Workload.cache
    )
    parser.add_argument("--seed", type=int, default=0, help="order randomization only")
    parser.add_argument(
        "--sampling", default="synthetic", help="only synthetic is supported"
    )
    parser.add_argument("--sampling-seed", type=int, help="unsupported by llama-bench")
    parser.add_argument(
        "--mode",
        choices=["synthetic", "replay"],
        default="synthetic",
        help="text replay requires a request backend and is unavailable",
    )
    parser.add_argument("--max-seconds", type=float, default=Workload.max_seconds)


def build(args: argparse.Namespace) -> Workload:
    prompt, generation = PROFILES[args.profile]
    if args.profile == "custom" and (
        args.input_tokens is None or args.output_tokens is None
    ):
        raise ConfigError("custom requires both token counts")
    if args.input_tokens is not None:
        prompt = args.input_tokens
    if args.output_tokens is not None:
        generation = args.output_tokens
    return Workload(
        args.profile,
        prompt,
        generation,
        args.context if args.context is not None else prompt + generation,
        repetitions=args.repetitions,
        warmups=args.warmups,
        holdouts=args.holdouts,
        concurrency=args.concurrency,
        cache=args.cache,
        seed=args.seed,
        max_seconds=args.max_seconds,
        sampling=args.sampling,
        sampling_seed=args.sampling_seed,
        mode=args.mode,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m infercaliper.benchmark",
        description="Local synthetic llama-bench baseline. No application latency measurements.",
    )
    register(parser)
    args = parser.parse_args(argv)
    try:
        db = args.database or load_config(args.config).data_dir / "experiments.db"
        if args.show:
            print(
                json.dumps(experiments.read(db, args.show), indent=2, allow_nan=False)
            )
            return 0
        if not args.model:
            parser.error("a local GGUF model is required")
        workload = build(args)
        result = baseline.run(
            args.model,
            args.backend,
            db,
            workload,
            cpu_reference=args.cpu_reference,
            allow_cuda=args.allow_cuda,
            resume=args.resume,
            on_start=lambda key: print(
                json.dumps({"experiment_id": key}), file=sys.stderr, flush=True
            ),
        )
        print(json.dumps(result, indent=2, allow_nan=False))
        return {"complete": 0, "interrupted": 130}.get(result["status"], 3)
    except KeyboardInterrupt:
        return 130
    except InferCaliperError as error:
        print(json.dumps({"message": str(error)}), file=sys.stderr)
        return error.exit_code
    except (sqlite3.Error, OSError, ValueError):
        print(
            json.dumps(
                {
                    "message": "Cannot read or write local experiment data. Check database, files, free space and permissions."
                }
            ),
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
