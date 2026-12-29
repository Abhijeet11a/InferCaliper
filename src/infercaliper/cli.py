"""Command-line entry point."""

import argparse
import json
from pathlib import Path

from . import __version__, optimize
from .config import InferCaliperError, configure_logging, doctor, load_config
from .service import diagnostics


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="infercaliper", description="InferCaliper — Inference, engineered better."
    )
    parser.add_argument(
        "--version", action="version", version=f"InferCaliper {__version__}"
    )
    parser.add_argument("--config", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    optimize.register(commands.add_parser("optimize"))
    commands.add_parser("doctor")
    commands.add_parser("hardware")
    for name in ("backend", "inspect", "smoke"):
        sub = commands.add_parser(name)
        if name != "backend":
            sub.add_argument("model", type=Path)
            sub.add_argument("--gpu-layers", type=int, default=0)
        if name != "inspect":
            sub.add_argument("--backend", type=Path)
        if name == "smoke":
            sub.add_argument("--timeout", type=float, default=30)
    args = parser.parse_args()
    if getattr(args, "gpu_layers", 0) < 0:
        parser.error("GPU layers must be nonnegative")
    try:
        config = load_config(args.config)
        if args.command == "optimize":
            return optimize.main(args, config.data_dir)
        logger = configure_logging(config.log_level)
        logger.info("Checking local environment")
        result = (
            doctor()
            if args.command == "doctor"
            else diagnostics(
                args.command,
                getattr(args, "model", None),
                getattr(args, "backend", None),
                getattr(args, "timeout", 30),
                getattr(args, "gpu_layers", 0),
            )
        )
        print(json.dumps(result, indent=2))
        return 0
    except KeyboardInterrupt:
        configure_logging("ERROR").error("Cancelled.")
        return 130
    except InferCaliperError as error:
        configure_logging("ERROR").error(str(error))
        return error.exit_code
