"""Measure a synthetic CPU workload using trusted local files."""

from argparse import ArgumentParser
from pathlib import Path

from infercaliper import Client, Workload


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("backend", type=Path)
    parser.add_argument("--database", type=Path, default=Path("study.db"))
    args = parser.parse_args()
    client = Client(args.database)
    workload = Workload(
        "custom",
        input_tokens=16,
        output_tokens=8,
        context=24,
        repetitions=6,
        holdouts=6,
        warmups=0,
        seed=42,
        max_seconds=120,
    )
    run = client.benchmark(
        workload,
        model=args.model,
        backend=args.backend.resolve(strict=True),
        cpu_reference=True,
        on_start=lambda key: print(f"Started {key}", flush=True),
    )
    if run["status"] != "complete":
        raise SystemExit(f"Experiment {run['id']} ended with status {run['status']}")
    report = client.report(run["id"])
    print(f"{report['successful_attempts']} successful attempts")
    print("Stability", report["stability"])


if __name__ == "__main__":
    main()
