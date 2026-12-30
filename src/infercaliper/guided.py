"""Command surface for local interactive studies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import community, discovery, interactive
from .config import ConfigError
from .measurements import Record

COMMANDS = {
    "discover": "find local GGUFs and probe trusted tools on PATH",
    "fit": "estimate memory by context, quantization and placement",
    "evaluate": "measure paired chat, coding and retrieval workloads",
    "retest": "repeat a local study and check for changes or regressions",
    "settings": "export llama-server arguments or an Ollama Modelfile",
    "community": "create an opt-in local aggregate, with no upload",
}


def register(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parsers = {
        name: commands.add_parser(
            name, help=help_text, description=help_text, allow_abbrev=False
        )
        for name, help_text in COMMANDS.items()
    }
    parsers["discover"].add_argument(
        "roots", type=Path, nargs="*", help="replace common model folders"
    )
    parsers["fit"].add_argument("model", type=Path)
    parsers["fit"].add_argument(
        "--contexts", type=int, nargs="+", default=[1024, 2048, 4096]
    )
    for name in ("retest", "settings", "community"):
        parsers[name].add_argument(
            "report", type=Path, help="local interactive JSON report"
        )
    for name in ("evaluate", "retest", "community", "settings"):
        parsers[name].add_argument("--output", type=Path, help="new file only")
    for name in ("evaluate", "retest"):
        parser = parsers[name]
        parser.add_argument("--model", type=Path, required=True)
        parser.add_argument(
            "--server", type=Path, help="trusted llama-server (default PATH)"
        )
        for flag in interactive.SETTINGS:
            parser.add_argument(
                "--" + flag.replace("_", "-"),
                type=int,
                help="positive GPU layers explicitly enable CUDA0"
                if flag == "gpu_layers"
                else None,
            )
    parsers["retest"].add_argument(
        "--allow-cuda",
        action="store_true",
        help="renew GPU permission for saved settings",
    )
    parsers["settings"].add_argument(
        "--target", choices=["llama-server", "ollama"], required=True
    )
    parsers["settings"].add_argument("--baseline", action="store_true")
    parsers["community"].add_argument(
        "--consent", action="store_true", help="create a local anonymized summary only"
    )


def snapshot(path: Path) -> Record:
    study = interactive.read(path)
    return {
        "suite": study["suite"],
        **{key: study[key] for key in interactive.SETTINGS},
        "summary": study["summary"],
    }


def run(a: argparse.Namespace) -> tuple[Record, int]:
    if a.command == "discover":
        return discovery.discover(a.roots), 0
    if a.command == "fit":
        return discovery.advise(a.model, a.contexts), 0
    if a.output and a.output.exists():
        raise ConfigError("Choose a new output file.")
    if a.command == "community" and not a.consent:
        raise ConfigError("Local community export requires --consent.")
    prior = interactive.read(a.report) if a.command != "evaluate" else None
    code = 0
    if a.command == "settings" and prior:
        result = interactive.configuration(prior, a.target, baseline=a.baseline)
    elif a.command == "community" and prior:
        result = community.project(prior, consent=a.consent)
    else:
        options = {
            k: getattr(a, k) for k in interactive.SETTINGS if getattr(a, k) is not None
        }
        if prior:
            options = {k: options.get(k, prior[k]) for k in interactive.SETTINGS}
            if options["gpu_layers"] and not a.allow_cuda:
                raise ConfigError("Retest with --allow-cuda or specify --gpu-layers 0.")
        result = interactive.evaluate(a.model, a.server, **options)
        if prior:
            comparison = interactive.compare(prior, result)
            result["comparison"] = comparison
            code = {"regression": 4, "changed": 5, "inconclusive": 6}.get(
                comparison["status"], 0
            )
    if a.output:
        content = (
            result.get("modelfile")
            or json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        with a.output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
        if a.command != "community":
            return {
                "output": str(a.output),
                **{
                    k: result[k]
                    for k in (
                        *interactive.SETTINGS,
                        "summary",
                        "comparison",
                        "limitations",
                    )
                    if k in result
                },
            }, code
    return result, code
