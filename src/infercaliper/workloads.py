"""Synthetic benchmark contracts. A depth prefix is outside the timed region."""

from dataclasses import dataclass
from random import Random
from typing import Literal

from .config import ConfigError

PROFILES = {
    "chat": (128, 64),
    "coding": (768, 256),
    "long-context": (7936, 256),
    "summarization": (3072, 256),
    "batch": (1024, 128),
    "prefill": (2048, 16),
    "decode": (16, 512),
    "custom": (0, 0),
}


@dataclass(frozen=True)
class Trial:
    phase: str
    repetition: int
    kind: Literal["prefill", "decode"]
    tokens: int
    depth: int


@dataclass(frozen=True)
class Workload:
    profile: str
    input_tokens: int
    output_tokens: int
    context: int
    repetitions: int = 6
    warmups: int = 1
    holdouts: int = 6
    concurrency: int = 1
    cache: str = "backend-warmup"
    seed: int = 0
    max_seconds: float = 300.0
    sampling: str = "synthetic"
    mode: str = "synthetic"
    sampling_seed: int | None = None

    def __post_init__(self) -> None:
        if self.profile not in PROFILES:
            raise ConfigError("Unknown profile.")
        counts = (
            self.input_tokens,
            self.output_tokens,
            self.context,
            self.repetitions,
            self.holdouts,
            self.warmups,
            self.concurrency,
            self.seed,
        )
        if any(type(n) is not int or n < 0 for n in counts):
            raise ConfigError("Counts and order seed must be nonnegative integers.")
        if not 0 < self.input_tokens + self.output_tokens <= self.context <= 2**31 - 1:
            raise ConfigError(
                "Context must fit all tokens and be a positive signed 32-bit value."
            )
        if not (
            1 <= self.repetitions <= 1000
            and 1 <= self.holdouts <= 1000
            and self.warmups <= 100
        ):
            raise ConfigError("Use 1–1000 repetitions and holdouts, and 0–100 warmups.")
        if (
            type(self.max_seconds) not in (int, float)
            or not 0 < self.max_seconds <= 3600
        ):
            raise ConfigError("Duration must be positive and at most 3600 seconds.")
        if self.concurrency != 1:
            raise ConfigError("llama-bench supports only serial trials here.")
        if self.cache not in ("fresh-process", "backend-warmup"):
            raise ConfigError(
                "Cannot guarantee cold OS caches or reuse a live server cache."
            )
        if (
            self.mode != "synthetic"
            or self.sampling != "synthetic"
            or self.sampling_seed is not None
        ):
            raise ConfigError(
                "Synthetic llama-bench cannot replay text or control token sampling. Seed controls trial order only."
            )

    def schedule(self) -> list[Trial]:
        random = Random(self.seed)
        result: list[Trial] = []
        prefix = self.context - self.input_tokens - self.output_tokens
        for phase, count in (
            ("warmup", self.warmups),
            ("measurement", self.repetitions),
            ("holdout", self.holdouts),
        ):
            for index in range(count):
                pair: list[Trial] = []
                if self.input_tokens:
                    pair.append(
                        Trial(phase, index, "prefill", self.input_tokens, prefix)
                    )
                if self.output_tokens:
                    pair.append(
                        Trial(
                            phase,
                            index,
                            "decode",
                            self.output_tokens,
                            prefix + self.input_tokens,
                        )
                    )
                random.shuffle(pair)
                result.extend(pair)
        return result
