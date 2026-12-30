"""Plain terminal output and a bounded, read-only foreground progress view."""

import _thread
import json
import shutil
import sqlite3
import sys
import textwrap
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from threading import Event, Thread
from time import monotonic

import psutil

from . import records
from .measurements import Record


def safe(value: object) -> str:
    return "".join(c if c.isprintable() else " " for c in str(value))


def human(title: str, data: Record, width: int) -> str:
    width = max(12, width)
    lines = [f"InferCaliper / {title}"]

    def render(key: str, value: object, depth: int) -> None:
        prefix = "  " * min(depth, 3)
        label = safe(key).replace("_", " ").capitalize()
        if isinstance(value, dict) and value:
            if label:
                lines.append(prefix + label)
            for k, v in value.items():
                render(k, v, depth + 1)
        elif isinstance(value, (list, tuple)) and value and isinstance(value[0], dict):
            lines.append(prefix + label + f" ({len(value)})")
            for i, item in enumerate(value):
                render(str(i + 1), item, depth + 1)
        else:
            if isinstance(value, (list, tuple)):
                value = ", ".join(map(str, value)) or "none"
            if isinstance(value, float):
                value = f"{value:.6g}"
            lines.append(
                prefix
                + f"{label:<{min(24, width // 2)}}  "
                + ("unknown" if value is None else safe(value))
            )

    def rates(groups: Record) -> Record:
        return {
            f"{phase} {kind}": f"{stats['median']:.2f} tok/s (n={stats['n']})"
            for phase, group in groups.items()
            for kind, stats in group.items()
        }

    def summary(row: Record) -> Record:
        view = {
            k: row[k]
            for k in (
                "id",
                "status",
                "stability",
                "verdict",
                "reason",
                "improvement_pct",
                "attempt_count",
                "successful_attempts",
                "selected_configuration",
                "quality",
                "elapsed_seconds",
                "stopped_trial",
            )
            if row.get(k) is not None
        }
        if "tokens_per_second" in row:
            view.update(rates(row["tokens_per_second"]))
        if row.get("confirmation"):
            for candidate in row["confirmation"]:
                name = (
                    "Default"
                    if candidate["index"] == -1
                    else f"Candidate {candidate['index']}"
                )
                view[name] = {
                    "result": candidate["classification"],
                    "settings": candidate["settings"],
                    **rates(candidate["tokens_per_second"]),
                }
        return view

    if (
        title in ("dashboard", "evaluate", "retest")
        and isinstance(data.get("summary"), dict)
        and "groups" in data["summary"]
    ):
        summary_data = data["summary"]
        lines.append("Interactive study / medians and sampled system peaks")
        for row in summary_data["groups"]:

            def metric(key: str, scale: int = 1, row: Record = row) -> str:
                value = row[key]
                return "?" if value is None else f"{value / scale:.1f}"

            lines.append(f"{row['workload']} / {row['arm']}   {row['passes']} passed")
            lines.append(
                f"  First {metric('ttft_ms')} ms   Total {metric('latency_ms')} ms   {metric('tokens_per_second')} tok/s"
            )
            lines.append(
                f"  RAM {metric('peak_ram_bytes', 1 << 20)} MiB   VRAM {metric('peak_vram_bytes', 1 << 20)} MiB"
            )
        data = {
            k: v
            for k, v in data.items()
            if k not in ("hardware", "samples", "summary") and not k.endswith("_sha256")
        }
        data.update({k: v for k, v in summary_data.items() if k != "groups"})
    if "attempts" in data and "compatibility" in data:
        data = records.report(data)
    if "compatible" in data:
        data = {
            **data,
            "reference": summary(data["reference"]),
            "other": summary(data["other"]),
        }
    elif "kind" in data and "workload" in data:
        data = summary(data)
    elif "stability" in data and "backend" in data:
        data = summary(data) | rates(
            {
                phase: {k: v["tokens_per_second"] for k, v in group.items()}
                for phase, group in data["backend"].items()
            }
        )
    elif "verdict" in data:
        data = summary({**data, "confirmation": records.confirmations(data)})
    for k, v in data.items():
        render(k, v, 0)
    return "\n".join(
        part
        for line in lines
        for part in textwrap.wrap(line, width, subsequent_indent="  ")
    )


def watch(db: Path, key: str, stop: Event) -> None:
    start = monotonic()
    psutil.cpu_percent()
    paused = False
    due = start + 1
    while not stop.wait(0.1 if sys.platform == "win32" else 1):
        if sys.platform == "win32":
            import msvcrt

            if msvcrt.kbhit():
                keypress = msvcrt.getwch().lower()
                if keypress == "q" and not stop.is_set():
                    _thread.interrupt_main()
                    return
                if keypress == "p":
                    paused = not paused
                    if paused:
                        print(
                            "\rDisplay paused | p resume display | q cancel",
                            file=sys.stderr,
                            flush=True,
                        )
        if paused or monotonic() < due:
            continue
        due = monotonic() + 1
        try:
            with closing(
                sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True, timeout=0)
            ) as conn:
                row = conn.execute(
                    "SELECT position,trial,status FROM attempts WHERE experiment=? ORDER BY id DESC LIMIT 1",
                    (key,),
                ).fetchone()
            if row:
                trial = json.loads(row[1])
                state = f"#{row[0] + 1} {trial.get('arm', '')} {trial['phase']} {trial['kind']} {row[2]}"
                metrics = f"CPU {psutil.cpu_percent():.0f}%  RAM {psutil.virtual_memory().percent:.0f}%"
                width = shutil.get_terminal_size().columns - 1
                line = safe(
                    f"{monotonic() - start:.0f}s  {state}  {metrics}  Ctrl+C cancel"
                )
                print(
                    "\r" + line[:width].ljust(width),
                    end="",
                    file=sys.stderr,
                    flush=True,
                )
        except (sqlite3.Error, OSError, psutil.Error, ValueError, KeyError):
            continue


@contextmanager
def progress(db: Path, live: bool, quiet: bool) -> Iterator[Callable[[str], None]]:
    stop = Event()
    worker = None

    def started(key: str) -> None:
        nonlocal worker
        if quiet:
            return
        if not live:
            print(json.dumps({"experiment_id": key}), file=sys.stderr, flush=True)
            return
        keys = (
            "q cancel | p pause display | Ctrl+C cancel"
            if sys.platform == "win32"
            else "Ctrl+C cancel"
        )
        print(f"Experiment {safe(key)}  |  {keys}", file=sys.stderr, flush=True)
        worker = Thread(target=watch, args=(db, key, stop), daemon=True)
        worker.start()

    try:
        yield started
    finally:
        stop.set()
        if worker:
            worker.join(timeout=0.2)
            print(file=sys.stderr)
