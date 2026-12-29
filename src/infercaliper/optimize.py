"""Command boundary for local optimization."""

import argparse
import json
import math
import sqlite3
import sys
from pathlib import Path

from . import experiments, optimization, search
from .config import ConfigError, InferCaliperError
from .workloads import Workload

PRESETS = {"quick": (4, 1, 1, 6), "balanced": (12, 3, 2, 8), "research": (32, 6, 4, 12)}


def register(p: argparse.ArgumentParser) -> None:
    p.description = (
        "Synthetic llama-bench only. No application latency or quality measurements."
    )
    p.add_argument("--model", type=Path)
    p.add_argument("--backend", type=Path)
    p.add_argument("--database", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--show")
    mode.add_argument("--resume")
    p.add_argument(
        "--profile",
        choices=PRESETS,
        default="quick",
        help=str(PRESETS)
        + " (trials per arm, repetitions, finalists, samples per confirmation phase)",
    )
    p.add_argument(
        "--strategy", choices=[*search.STRATEGIES, "compare"], default="adaptive"
    )
    p.add_argument(
        "--objective", choices=["decode", "prefill", "time", "ram"], default="decode"
    )
    for name, default in [
        ("trials", None),
        ("repetitions", None),
        ("finalists", None),
        ("confirmation", None),
        ("input-tokens", 128),
        ("output-tokens", 64),
        ("context", None),
        ("seed", 42),
        ("warmups", 1),
        ("max-ram-bytes", None),
        ("max-vram-bytes", None),
        ("max-temperature-c", None),
    ]:
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--max-seconds", type=float, default=300.0)
    p.add_argument(
        "--max-step-seconds",
        type=float,
        help="Maximum measured synthetic prefill or decode step",
    )
    p.add_argument("--allow-cuda", action="store_true")


def main(a: argparse.Namespace, data: Path) -> int:
    db = a.database or data / "experiments.db"
    try:
        if a.show:
            result = experiments.read(db, a.show)
        else:
            if not a.model:
                raise ConfigError("--model is required.")
            for k, n in zip(
                ("trials", "repetitions", "finalists", "confirmation"),
                PRESETS[a.profile],
                strict=True,
            ):
                if getattr(a, k) is None:
                    setattr(a, k, n)
            limits = {
                k: v
                for k, v in {
                    "ram": a.max_ram_bytes,
                    "used_bytes": a.max_vram_bytes,
                    "temperature_c": a.max_temperature_c,
                }.items()
                if v is not None
            }
            if (
                min(
                    a.input_tokens,
                    a.output_tokens,
                    a.trials,
                    a.finalists,
                    *limits.values(),
                )
                < 1
                or a.trials > 1000
                or a.confirmation < 6
                or (
                    a.max_step_seconds is not None
                    and not 0 < a.max_step_seconds < math.inf
                )
            ):
                raise ConfigError(
                    "Use positive limits and token counts, 1–1000 trials and at least six confirmation samples."
                )
            w = Workload(
                "custom",
                a.input_tokens,
                a.output_tokens,
                a.context
                if a.context is not None
                else a.input_tokens + a.output_tokens,
                repetitions=a.repetitions,
                holdouts=a.confirmation,
                warmups=a.warmups,
                seed=a.seed,
                max_seconds=a.max_seconds,
            )
            plan = {
                "version": 1,
                "strategy": a.strategy,
                "objective": a.objective,
                "trials": a.trials,
                "finalists": a.finalists,
                "limits": limits,
                "max_step": a.max_step_seconds,
                "cuda": a.allow_cuda,
            }
            result = optimization.run(
                a.model,
                a.backend,
                db,
                w,
                plan,
                a.resume,
                lambda key: print(
                    json.dumps({"experiment_id": key}), file=sys.stderr, flush=True
                ),
            )
        print(json.dumps(result, indent=2, allow_nan=False))
        return (
            0
            if a.show
            else {"complete": 0, "interrupted": 130}.get(result["status"], 3)
        )
    except (sqlite3.Error, OSError, ValueError) as err:
        raise InferCaliperError("Cannot process local optimization data.") from err
