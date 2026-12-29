"""Finite conditional search over reported llama-bench settings."""

from collections.abc import Callable
from itertools import product
from random import Random

from .core import HardwareProfile
from .measurements import Record

FLAGS = {
    "n_threads": "--threads",
    "n_batch": "--batch-size",
    "n_ubatch": "--ubatch-size",
    "flash_attn": "--flash-attn",
    "load_mode": "--load-mode",
    "n_gpu_layers": "--n-gpu-layers",
    "no_kv_offload": "--no-kv-offload",
}


def space(
    host: HardwareProfile,
    flags: frozenset[str],
    base: Record,
    context: int,
    layers: int = 0,
) -> list[Record]:
    n = host.logical_threads or 1
    cores = min(n, host.physical_cores or n)
    batch = min(512, max(32, 1 << (context - 1).bit_length()))
    choices: Record = {
        "n_threads": [1, max(1, cores // 2), cores, n],
        "n_batch": [batch, 2 * batch],
        "n_ubatch": [min(batch, 128), batch],
        "flash_attn": [0, 1],
        "load_mode": ["mmap"],
    }
    if layers:
        choices.update(
            n_gpu_layers=[0, max(1, layers // 2), layers + 1], no_kv_offload=[True]
        )
    axes = {
        k: list(dict.fromkeys([base[k], *vs]))
        for k, vs in choices.items()
        if FLAGS[k] in flags and type(base.get(k)) is type(vs[0])
    }
    result = []
    for values in product(*axes.values()):
        row: Record = dict(zip(axes, values, strict=True))
        full = base | row
        if full.get("n_ubatch", 1) > full.get("n_batch", 2**31):
            continue
        if row.get("n_gpu_layers") == 0 and row.get("no_kv_offload"):
            continue
        delta = {k: v for k, v in row.items() if v != base[k]}
        if delta:
            result.append(delta)
    return sorted(result, key=lambda r: (len(r), str(r)))


def arguments(delta: Record) -> list[str]:
    args = []
    for k, v in delta.items():
        value = (
            ("on" if v else "off")
            if k == "flash_attn"
            else str(int(v))
            if type(v) is bool
            else str(v)
        )
        args.extend([FLAGS[k], value])
    return args


Strategy = Callable[[list[int], list[Record], list[Record], Random], int]


def adaptive(
    pool: list[int], options: list[Record], history: list[Record], rng: Random
) -> int:
    # Sequential randomized coordinate search with periodic global exploration.
    valid = [r for r in history if r["score"] is not None]
    if not history:
        return rng.choice([i for i in pool if len(options[i]) == 1] or pool)
    if not valid or len(history) % 4 == 3:
        return rng.choice(pool)
    best = options[max(valid, key=lambda r: r["score"])["index"]]

    def distance(i: int) -> int:
        other = options[i]
        return sum(best.get(k) != other.get(k) for k in best.keys() | other.keys())

    rng.shuffle(pool)
    return min(pool, key=distance)


STRATEGIES: dict[str, Strategy] = {
    "grid": lambda p, o, h, r: p[0],
    "random": lambda p, o, h, r: r.choice(p),
    "adaptive": adaptive,
    "hardware": adaptive,
}


def suggest(
    name: str,
    options: list[Record],
    history: list[Record],
    seed: int,
    physical_cores: int | None = None,
) -> int:
    if name == "hardware" and not history and physical_cores:
        # Probe a smaller CPU team before adaptive search, changing only threads.
        target = {"n_threads": max(1, physical_cores // 2)}
        if target in options:
            return options.index(target)
    used = {r["index"] for r in history}
    pool = [i for i in range(len(options)) if i not in used]
    return STRATEGIES[name](pool, options, history, Random(f"{seed}/{len(history)}"))


def frontier(rows: list[Record], metrics: list[str]) -> list[int]:
    """All metrics minimized. Missing dimensions cannot dominate measured ones."""

    def dominates(a: Record, b: Record) -> bool:
        return all(a[k] <= b[k] for k in metrics) and any(a[k] < b[k] for k in metrics)

    return [r["index"] for r in rows if not any(dominates(a, r) for a in rows)]
