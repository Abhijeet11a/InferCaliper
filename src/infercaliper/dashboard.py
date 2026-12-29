"""Read-only journal viewer. The experiment process never waits for this UI."""

import os
import shutil
import sys
import textwrap
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import psutil

from . import experiments, hardware, records
from .config import ConfigError
from .measurements import Record

HELP = [
    "j/k or arrows    Move or scroll",
    "Enter            Open experiment",
    "Esc              Back",
    "p                Pause/resume display",
    "?                Toggle help",
    "q                Close dashboard",
    "Ctrl+C in the runner cancels inference.",
    "CPU and RAM are live host readings. GPU readings come from the journal.",
    "Rates and times are synthetic backend samples, not request latency.",
]


def _number(value: float | None, unit: str, scale: float = 1) -> str:
    return "unknown" if value is None else f"{value * scale:.1f}{unit}"


def _details(run: Record) -> list[str]:
    spec = run["compatibility"]
    cpu, model, backend = (spec.get(k, {}) for k in ("hardware", "model", "backend"))
    attempts = run["attempts"]
    summary = run["summary"] or {}
    verdict = summary.get("verdict") or summary.get("stability") or ""
    ok = sum(r["status"] == "ok" for r in attempts)
    lines = [f"{run['status']}  {ok} ok / {len(attempts)} attempts  {verdict}"]
    if summary.get("reason"):
        lines.append(summary["reason"])
    if attempts:
        last = attempts[-1]
        lines.append(f"Latest  {last['phase']}  {last['kind']}  {last['status']}")
    if "optimization" in spec:
        plan = spec["optimization"]
        lines.append(
            f"{plan['strategy']}  {plan['objective']}  {plan['trials']} trials/arm"
        )
        best = summary.get("selected_configuration")
        if best:
            changes = [
                f"{k}={v}"
                for k, v in best.items()
                if summary["reported_default"].get(k) != v
            ]
            lines.append("Selected  " + "  ".join(changes))
        elif not summary.get("reason"):
            lines.append("No confirmed improvement")
        for candidate in [
            summary.get("confirmation_baseline"),
            *summary.get("confirmation", []),
        ]:
            if not candidate:
                continue
            label = "Default" if candidate["index"] == -1 else f"#{candidate['index']}"
            lines.append(f"{label:<8} {candidate['classification']}")
            for kind, stats in (
                candidate.get("summary", {})
                .get("backend", {})
                .get("holdout", {})
                .items()
            ):
                rate = stats["tokens_per_second"]["median"]
                ms = 1000 * stats["backend_seconds"]["median"]
                lines.append(
                    f"  {kind:<8} holdout median {rate:>9.1f} tok/s   {ms:>8.2f} ms"
                )
            if candidate.get("reason"):
                lines.append("  " + candidate["reason"])
    if model:
        lines += [
            f"Model   {model['architecture']}  {model['parameters']} parameters",
            f"CPU     {cpu['cpu']}  {cpu['logical_threads']} threads",
            f"Engine  {backend['devices']}  {backend['build']}",
        ]
        flags = [
            f
            for f in ("--threads", "--batch-size", "--flash-attn", "--n-gpu-layers")
            if f in backend["flags"]
        ]
        if flags:
            lines.append("Tuning  " + " ".join(flags))
    sample: Record = next(
        (
            r["system_samples"][-1]
            for r in reversed(attempts)
            if r.get("system_samples")
        ),
        {},
    )
    cards = sample.get("gpus") or []
    if not cards:
        lines.append("GPU     No reading in latest sample")
    for card in cards:
        lines.append(
            f"Recorded GPU  {card['name']}  "
            + _number(card.get("utilization_pct"), "%")
            + "  VRAM "
            + _number(card.get("used_bytes"), " MiB", 2**-20)
            + "  Temp "
            + _number(card.get("temperature_c"), " C")
        )
    lines.append("  ID Step    State       tok/s         ms  Phase (newest first)")
    for row in reversed(attempts):
        rate = _number(row.get("tokens_per_second"), "")
        ms = _number(row.get("backend_seconds"), "", 1000)
        source = f" {row['arm']}" if "arm" in row else ""
        if row.get("index", -1) >= 0:
            source += f" #{row['index']}"
        lines.append(
            f"{row['id']:>4} {row['kind']:<7} {row['status']:<7} {rate:>9} {ms:>10}  {row['phase']}{source}"
        )
        if row.get("reason"):
            lines.append("  " + row["reason"])
    return lines


class Board:
    def __init__(self, key: str | None = None):
        self.selected = key
        self.detail = key is not None
        self.help = self.paused = False
        self.scroll = self.help_scroll = 0
        self.rows: list[Record] = []
        self.lines: list[str] = []
        self.host = ""
        self.loaded: str | None = None
        self.wrapped: list[str] = []
        self.wrap_width = 0

    def refresh(self, db: Path) -> None:
        if not self.paused:
            self.rows = records.list_runs(db)
            ids = [r["id"] for r in self.rows]
            if not self.detail and self.selected not in ids:
                self.selected = ids[0] if ids else None
            _, free = hardware.memory()
            try:
                cpu = psutil.cpu_percent()
            except (psutil.Error, OSError):
                cpu = None
            self.host = (
                f"CPU {_number(cpu, '%')}  RAM {_number(free, ' GiB', 2**-30)} free"
            )
        if (
            self.detail
            and self.selected
            and (
                self.loaded is None
                or (not self.paused and self.loaded in ("running", "interrupted"))
            )
        ):
            run = experiments.read(db, self.selected)
            self.lines = _details(run)
            self.loaded = run["status"]
            self.wrap_width = 0

    def press(self, key: str) -> bool:
        if key == "q":
            return True
        if key == "p":
            self.paused = not self.paused
        elif key == "?" or (self.help and key == "\x1b"):
            self.help = not self.help
            self.help_scroll = 0
        elif key in ("j", "k"):
            delta = 1 if key == "j" else -1
            if self.help:
                self.help_scroll = max(0, self.help_scroll + delta)
            elif self.detail:
                self.scroll = max(0, self.scroll + delta)
            elif self.rows:
                ids = [r["id"] for r in self.rows]
                self.selected = ids[
                    max(0, min(len(ids) - 1, ids.index(self.selected) + delta))
                ]
        elif not self.help:
            if key == "\x1b":
                self.detail = False
            elif key in ("\r", "\n") and self.selected and not self.detail:
                self.detail = True
                self.scroll = 0
                self.lines = []
                self.loaded = None
        return False

    def render(self, width: int, height: int) -> str:
        w = max(1, width - 1)
        if height < 3:
            return "q quit"[:w]
        title = (
            "Help"
            if self.help
            else str(self.selected)
            if self.detail
            else f"Experiments ({len(self.rows)})"
        )
        title = ("Paused  " if self.paused else "") + title
        header = ["InferCaliper   /   " + title if w > 38 else title]
        if height >= 8 and self.host:
            header.append(self.host)
        n = height - len(header) - 1
        if self.help or self.detail:
            if self.help:
                body = [s for line in HELP for s in textwrap.wrap(line, w)]
            else:
                if self.wrap_width != w:
                    self.wrapped = [
                        s
                        for line in self.lines
                        for s in (textwrap.wrap(line, w) if len(line) > w else [line])
                    ]
                    self.wrap_width = w
                body = self.wrapped
            start = min(
                self.help_scroll if self.help else self.scroll, max(0, len(body) - n)
            )
            if self.help:
                self.help_scroll = start
            else:
                self.scroll = start
            body = body[start : start + n]
        else:
            index = next(
                (i for i, r in enumerate(self.rows) if r["id"] == self.selected), 0
            )
            start = max(0, index - n + 1)
            body = []
            for row in self.rows[start : start + n]:
                mark = ">" if self.selected == row["id"] else " "
                stamp = (
                    "  " + row["created"][:16].replace("T", " ") + " UTC"
                    if w >= 64
                    else ""
                )
                size = 32 if w >= 86 else 8 if w >= 24 else 4
                body.append(
                    f"{mark} {row['id'][:size]}  {row['status']:<11}  {row['kind']}{stamp}"
                )
            if not body:
                body = ["No experiments yet. Run infercaliper benchmark or optimize."]
        action = "Esc back" if self.help or self.detail else "Enter open"
        footer = (
            f"q quit   ? help   j/k move   {action}   p pause"
            if w >= 40
            else f"q quit  ?  j/k  {action}"
        )
        lines = header + body + [""] * (n - len(body)) + [footer]
        return "\n".join(
            "".join(c if " " <= c <= "~" else "?" for c in line[:w]) for line in lines
        )


@contextmanager
def _keyboard() -> Iterator[Callable[[], str]]:
    if sys.platform == "win32":
        import ctypes
        import msvcrt

        kernel = ctypes.WinDLL("kernel32")
        output = ctypes.c_void_p(msvcrt.get_osfhandle(sys.stdout.fileno()))
        mode = ctypes.c_ulong()
        if not kernel.GetConsoleMode(
            output, ctypes.byref(mode)
        ) or not kernel.SetConsoleMode(output, mode.value | 4):
            raise ConfigError("Console cannot display the dashboard. Use --json.")

        def windows() -> str:
            if not msvcrt.kbhit():
                time.sleep(0.05)
                return ""
            key = msvcrt.getwch()
            if key in ("\x00", "\xe0"):
                return {"H": "k", "P": "j"}.get(msvcrt.getwch(), "")
            return key

        try:
            yield windows
        finally:
            kernel.SetConsoleMode(output, mode.value)
    else:
        import select
        import termios
        import tty

        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)

        def posix() -> str:
            if not select.select([fd], [], [], 0.1)[0]:
                return ""
            key = os.read(fd, 1)
            if not key:
                return "q"
            if key == b"\x1b" and select.select([fd], [], [], 0.03)[0]:
                return {b"[A": "k", b"[B": "j"}.get(os.read(fd, 2), "")
            return key.decode("ascii", "ignore")

        try:
            tty.setcbreak(fd)
            yield posix
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)


def run(db: Path, key: str | None, *, color: bool = True) -> None:
    board = Board(key)
    psutil.cpu_percent()
    with _keyboard() as read:
        try:
            print("\x1b[?1049h\x1b[?25l", end="", flush=True)
            due = 0.0
            previous = ""
            while True:
                if time.monotonic() >= due or (board.detail and board.loaded is None):
                    board.refresh(db)
                    due = time.monotonic() + 1
                frame = board.render(*shutil.get_terminal_size())
                if frame != previous:
                    lines = frame.split("\n")
                    if color:
                        for i, line in enumerate(lines):
                            if i == 0 or line.startswith(">"):
                                lines[i] = f"\x1b[1;36m{line}\x1b[0m"
                    print(
                        "\x1b[H" + "\x1b[K\n".join(lines) + "\x1b[J", end="", flush=True
                    )
                    previous = frame
                while time.monotonic() < due:
                    pressed = read()
                    if pressed:
                        if board.press(pressed.lower()):
                            return
                        break
        finally:
            print("\x1b[?25h\x1b[?1049l", end="", flush=True)
