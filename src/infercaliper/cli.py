"""Command-line entry point."""

import argparse
import json
from pathlib import Path

from . import __version__
from .config import InferCaliperError, configure_logging, doctor, load_config


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="infercaliper", description="InferCaliper — Inference, engineered better."
    )
    parser.add_argument(
        "--version", action="version", version=f"InferCaliper {__version__}"
    )
    parser.add_argument("--config", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        logger = configure_logging(config.log_level)
        logger.info("Checking local environment")
        result = doctor()
        print(json.dumps(result, indent=2))
        return 0
    except KeyboardInterrupt:
        configure_logging("ERROR").error("Cancelled.")
        return 130
    except InferCaliperError as error:
        configure_logging("ERROR").error(str(error))
        return error.exit_code
