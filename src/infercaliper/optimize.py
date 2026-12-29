"""Command boundary for local optimization."""

import argparse
import math
from pathlib import Path

from . import search
from .config import ConfigError
from .measurements import Record
from .workloads import Workload

OBJECTIVES = ("decode", "prefill", "time", "ram")
STRATEGIES = (*search.STRATEGIES, "compare")
PRESETS = {"quick": (4, 1, 1, 6), "balanced": (12, 3, 2, 8), "research": (32, 6, 4, 12)}


def register(p: argparse.ArgumentParser) -> None:
    p.description = (
        "Synthetic llama-bench only. No application latency or quality measurements."
    )
    p.add_argument(
        "--model", type=Path, help="local GGUF file (required for inference)"
    )
    p.add_argument(
        "--backend", type=Path, help="trusted llama-bench executable (default: PATH)"
    )
    p.add_argument(
        "--database",
        type=Path,
        help="SQLite journal (default: experiments.db in data directory)",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--show", metavar="ID", help="read saved results without inference"
    )
    mode.add_argument(
        "--resume",
        metavar="ID",
        help="continue with matching options, or use infercaliper resume ID",
    )
    p.add_argument(
        "--profile",
        choices=PRESETS,
        default="quick",
        help=str(PRESETS)
        + " (trials per arm, repetitions, finalists, samples per confirmation phase)",
    )
    p.add_argument(
        "--strategy",
        choices=STRATEGIES,
        default="adaptive",
        help="compare runs random and adaptive with equal budgets",
    )
    p.add_argument(
        "--objective",
        choices=OBJECTIVES,
        default="decode",
        help="maximize token rate or minimize step time or system RAM",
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
    p.add_argument(
        "--max-seconds",
        type=float,
        default=300.0,
        help="experiment budget in seconds (default: 300)",
    )
    p.add_argument(
        "--max-step-seconds",
        type=float,
        help="Maximum measured synthetic prefill or decode step",
    )
    p.add_argument(
        "--allow-cuda",
        action="store_true",
        help="permit a verified single CUDA0 device",
    )


def build(a: argparse.Namespace) -> tuple[Workload, Record]:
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
    w = Workload(
        "custom",
        a.input_tokens,
        a.output_tokens,
        a.context if a.context is not None else a.input_tokens + a.output_tokens,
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
    validate(w, plan)
    return w, plan


def validate(w: Workload, plan: Record) -> None:
    if (
        set(plan) - ({"replay", "space_digest"} if "replay" in plan else set())
        != {
            "version",
            "strategy",
            "objective",
            "trials",
            "finalists",
            "limits",
            "max_step",
            "cuda",
        }
        or type(plan["version"]) is not int
        or plan["version"] != 1
        or plan["strategy"] not in STRATEGIES
        or plan["objective"] not in OBJECTIVES
        or not isinstance(plan["limits"], dict)
        or plan["limits"].keys() - {"ram", "used_bytes", "temperature_c"}
        or w.profile != "custom"
        or w.cache != "backend-warmup"
    ):
        raise ConfigError("Invalid search plan.")
    step = plan["max_step"]
    if (
        any(
            type(n) is not int or n < 1
            for n in (
                w.input_tokens,
                w.output_tokens,
                plan["trials"],
                plan["finalists"],
                *plan["limits"].values(),
            )
        )
        or plan["trials"] > 1000
        or w.holdouts < 6
        or (
            step is not None
            and (type(step) not in (int, float) or not 0 < step < math.inf)
        )
    ):
        raise ConfigError(
            "Use positive limits and token counts, 1-1000 trials and at least six confirmation samples."
        )
    if "replay" in plan:
        if (
            not isinstance(plan.get("space_digest"), str)
            or len(plan["space_digest"]) != 64
        ):
            raise ConfigError("Missing replay space digest.")
        order = plan["replay"]
        arms = (
            {"random", "adaptive"}
            if plan["strategy"] == "compare"
            else {plan["strategy"]}
        )
        if not isinstance(order, dict) or set(order) != arms:
            raise ConfigError("Invalid replay arms.")
        for indices in order.values():
            if (
                not isinstance(indices, list)
                or not 1 <= len(indices) <= plan["trials"]
                or any(type(i) is not int or i < 0 for i in indices)
                or len(set(indices)) != len(indices)
            ):
                raise ConfigError("Invalid screening order.")
