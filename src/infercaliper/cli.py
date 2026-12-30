"""InferCaliper console entry point."""

import argparse
import json
import os
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Never

from . import (
    __version__,
    benchmark,
    completion,
    console,
    dashboard,
    experiments,
    guided,
    optimize,
    records,
    runs,
)
from .config import (
    ConfigError,
    InferCaliperError,
    configure_logging,
    doctor,
    find_executable,
    load_config,
)
from .measurements import Record
from .service import diagnostics


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        raise ConfigError(f"{self.prog}: {message}. See {self.prog} --help.")


def common() -> Parser:
    shared = Parser(add_help=False, allow_abbrev=False)
    shared.add_argument("--config", type=Path, help="read a local TOML file")
    shared.add_argument(
        "--output-dir", type=Path, help="override the journal directory"
    )
    fmt = shared.add_mutually_exclusive_group()
    fmt.add_argument(
        "--json",
        action="store_true",
        help="machine-readable results (automatic when piped)",
    )
    fmt.add_argument(
        "--human", action="store_true", help="print readable text even when redirected"
    )
    log = shared.add_mutually_exclusive_group()
    log.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="suppress progress and informational logs",
    )
    log.add_argument(
        "-v", "--verbose", action="store_true", help="log command activity to stderr"
    )
    shared.add_argument(
        "--no-color", action="store_true", help="disable dashboard colors"
    )
    shared.add_argument(
        "--non-interactive",
        action="store_true",
        help="disable live views, print one result",
    )
    shared.add_argument(
        "--dry-run",
        action="store_true",
        help="preview a run without launching a backend or writing files",
    )
    return shared


def build_parser(shared: Parser) -> Parser:
    p = Parser(
        prog="infercaliper",
        parents=[shared],
        allow_abbrev=False,
        description="InferCaliper | Measure and tune local GGUF inference.",
        epilog="Start with infercaliper discover, then infercaliper evaluate --help. Global options work before or after a command.",
    )
    p.add_argument("--version", action="version", version=f"InferCaliper {__version__}")
    root: argparse.ArgumentParser = p
    p.set_defaults(action=None, cpu_reference=False)
    commands = root.add_subparsers(dest="command", required=True, metavar="COMMAND")
    guided.register(commands)
    commands.add_parser("doctor", help="check Python and llama-bench discovery")
    commands.add_parser(
        "scan",
        aliases=["hardware"],
        help="inspect this host and available accelerators",
    )
    for group, legacy in (("models", "inspect"), ("backends", "backend")):
        family = commands.add_parser(
            group,
            help="inspect a GGUF"
            if group == "models"
            else "discover or probe llama-bench",
        )
        verbs = family.add_subparsers(dest="action", required=True)
        if group == "backends":
            verbs.add_parser("list", help="check PATH without running binaries")
        for sub in (
            verbs.add_parser(
                "inspect",
                help="read metadata"
                if group == "models"
                else "probe build, flags and devices",
            ),
            commands.add_parser(legacy, help=f"alias for {group} inspect"),
        ):
            if group == "models":
                model_options(sub)
            else:
                sub.add_argument(
                    "--backend", type=Path, help="trusted executable (default: PATH)"
                )
    smoke = commands.add_parser("smoke", help="generate eight tokens with one thread")
    model_options(smoke)
    smoke.add_argument("--backend", type=Path, help="trusted llama-bench executable")
    smoke.add_argument(
        "--timeout",
        type=float,
        default=30,
        help="inference deadline in seconds (default: 30)",
    )
    bench = commands.add_parser(
        "benchmark",
        help="measure a baseline with separate holdouts",
        description="Synthetic prefill and decode. Example: infercaliper benchmark model.gguf --cpu-reference --backend ./llama-bench",
    )
    benchmark.register(bench, standalone=False)
    opt = commands.add_parser(
        "optimize",
        help="search settings and confirm finalists",
        epilog="First CPU run: infercaliper optimize --model model.gguf --backend ./llama-bench --profile quick --max-seconds 300. Use a trusted CPU build. Preview with --dry-run.",
    )
    optimize.register(opt)
    actions = records.register(commands)
    for name, help_text in (
        ("resume", "continue an interrupted run by ID"),
        ("reproduce", "repeat settings from an ID or exported JSON in a new run"),
    ):
        for parent in (commands, actions):
            sub = parent.add_parser(
                name, help=help_text, description=help_text.capitalize()
            )
            sub.set_defaults(action=name, resume=None, show=None)
            sub.add_argument("id", metavar="ID" if name == "resume" else "ID_OR_FILE")
            sub.add_argument(
                "--model", type=Path, required=True, help="matching local GGUF"
            )
            sub.add_argument(
                "--backend",
                type=Path,
                required=True,
                help="matching trusted llama-bench executable",
            )
            sub.add_argument("--database", type=Path)
            sub.add_argument(
                "--allow-cuda",
                action="store_true",
                help="explicitly renew saved CUDA permission",
            )
    config = commands.add_parser(
        "config", help="show effective settings or validate TOML"
    )
    config.add_argument(
        "action", choices=["show", "validate"], default="show", nargs="?"
    )
    board = commands.add_parser(
        "dashboard", help="browse experiments live or print a snapshot"
    )
    source = board.add_mutually_exclusive_group()
    source.add_argument("id", nargs="?", help="open a run by ID or latest")
    source.add_argument(
        "--study", type=Path, help="show a saved interactive study snapshot"
    )
    board.add_argument("--database", type=Path)
    commands.add_parser(
        "completion", help="print a shell completion script"
    ).add_argument("shell", choices=["bash", "zsh", "powershell"])
    return p


def model_options(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("model", type=Path, help="local GGUF path")
    sub.add_argument(
        "--gpu-layers", type=int, default=0, help="layers to offload (default: 0)"
    )


def dispatch(
    a: argparse.Namespace, db: Path, interactive: bool
) -> tuple[Record | str | None, int]:
    cmd = a.command
    if cmd in ("benchmark", "optimize") or a.action in ("resume", "reproduce"):
        with console.progress(
            db, interactive and sys.stderr.isatty(), a.quiet
        ) as started:
            result = runs.execute(a, db, started)
        return result, 0 if a.show is not None or a.dry_run else {
            "complete": 0,
            "interrupted": 130,
        }.get(result["status"], 3)
    if a.dry_run:
        if cmd == "export":
            experiments.read(db, records.resolve(db, a.id))
            if a.output and a.output.exists():
                raise ConfigError(
                    "Export destination already exists. Choose a new file."
                )
        return {
            "dry_run": True,
            "command": cmd,
            "action": a.action,
            "database": str(db),
            "options": {
                k: str(v)
                for k, v in vars(a).items()
                if k
                in (
                    "backend",
                    "server",
                    "report",
                    "context",
                    "contexts",
                    "repeats",
                    "baseline_threads",
                    "candidate_threads",
                    "target",
                    "model",
                    "gpu_layers",
                    "timeout",
                    "id",
                    "output",
                    "format",
                )
                and v is not None
            },
        }, 0
    if cmd in guided.COMMANDS:
        return guided.run(a)
    if cmd == "dashboard":
        if a.study:
            return guided.snapshot(a.study), 0
        key = records.resolve(db, a.id) if a.id else None
        if interactive:
            dashboard.run(
                db, key, color=not a.no_color and "NO_COLOR" not in os.environ
            )
            return None, 0
        return (
            records.report(experiments.read(db, key))
            if key
            else {"experiments": records.list_runs(db)}
        ), 0
    if cmd in ("experiments", "experiment", "export", "compare", "report"):
        if (
            cmd == "export"
            and a.json
            and a.format not in ("json", "manifest")
            and not a.output
        ):
            raise ConfigError("Use --output for text formats with --json.")
        output = records.run(a, db)
        if cmd == "compare" and a.check and isinstance(output, dict):
            return output, {"regression": 4, "incompatible": 5, "inconclusive": 6}.get(
                output["verdict"], 0
            )
        return output, 0
    if cmd == "doctor":
        return doctor(), 0
    if cmd == "backends" and a.action == "list":
        return {
            "backends": [
                {"name": "llama-bench", "executable": find_executable("llama-bench")}
            ]
        }, 0
    alias = {"scan": "hardware", "models": "inspect", "backends": "backend"}
    return diagnostics(
        alias.get(cmd, cmd),
        getattr(a, "model", None),
        getattr(a, "backend", None),
        getattr(a, "timeout", 30),
        getattr(a, "gpu_layers", 0),
    ), 0


def main() -> int:
    human = sys.stdout.isatty() and "--json" not in sys.argv[1:]
    try:
        shared = common()
        parser = build_parser(shared)
        global_args, rest = shared.parse_known_args()
        human = global_args.human or (human and not global_args.json)
        args = parser.parse_args(rest, namespace=global_args)

        if args.command == "completion":
            print(completion.script(parser, args.shell), end="")
            return 0

        if (getattr(args, "gpu_layers", 0) or 0) < 0:
            raise ConfigError("GPU layers must be nonnegative.")
        if not 0 < getattr(args, "timeout", 30) <= 3600:
            raise ConfigError("Timeout must be positive and at most 3600 seconds.")
        config = load_config(global_args.config)
        data = args.output_dir or config.data_dir
        db = getattr(args, "database", None) or data / "experiments.db"
        level = "ERROR" if args.quiet else "DEBUG" if args.verbose else config.log_level
        logger = configure_logging(level)
        logger.info("Running %s", args.command)
        interactive = (
            human
            and not args.non_interactive
            and sys.stdout.isatty()
            and sys.stdin.isatty()
            and os.getenv("TERM") != "dumb"
        )
        if args.command == "config":
            result: Record | str | None = {
                "data_dir": str(data),
                "log_level": config.log_level,
                "database": str(db),
                "valid": True,
            }
            code = 0
        else:
            result, code = dispatch(args, db, interactive)
        if isinstance(result, str):
            print(result, end="")
        elif result is not None:
            if human and args.command != "export":
                print(
                    console.human(
                        args.command, result, shutil.get_terminal_size().columns
                    )
                )
            else:
                print(json.dumps(result, indent=2, allow_nan=False))
        return code
    except KeyboardInterrupt:
        code, message = 130, "Cancelled."
    except InferCaliperError as error:
        code, message = error.exit_code, str(error)
    except (
        sqlite3.Error,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        OverflowError,
        RecursionError,
    ):
        code, message = (
            1,
            "Cannot process local data. Check files, database format and permissions.",
        )
    if human:
        print(f"InferCaliper: {console.safe(message)}", file=sys.stderr)
    else:
        configure_logging("ERROR").error(message)
    return code
