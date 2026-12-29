"""Local configuration, diagnostic checks and CLI error conventions."""

import json
import logging
import os
import platform
import tomllib
from dataclasses import dataclass
from pathlib import Path

from platformdirs import user_config_path, user_data_path


class InferCaliperError(Exception):
    """An anticipated failure with a user-facing message."""

    exit_code = 1


class ConfigError(InferCaliperError):
    exit_code = 2


class BackendError(InferCaliperError):
    exit_code = 3


@dataclass(frozen=True)
class Config:
    data_dir: Path
    log_level: str = "WARNING"


def load_config(path: Path | None = None) -> Config:
    """Only the default configuration file is optional. Reading never creates directories."""
    source = path or user_config_path("infercaliper", appauthor=False) / "config.toml"
    default_dir = user_data_path("infercaliper", appauthor=False)
    try:
        with source.open("rb") as stream:
            options = tomllib.load(stream)
    except FileNotFoundError:
        if path is None:
            return Config(default_dir)
        raise ConfigError("Configuration file not found.") from None
    except (UnicodeError, tomllib.TOMLDecodeError):
        raise ConfigError("Expected a valid UTF-8 TOML configuration.") from None
    except OSError:
        raise ConfigError(
            "Cannot read configuration. Check file permissions."
        ) from None
    if options.keys() - {"data_dir", "log_level"}:
        raise ConfigError("Only data_dir and log_level are supported.")
    level = options.get("log_level", "WARNING")
    if not isinstance(level, str) or level not in ("DEBUG", "INFO", "WARNING", "ERROR"):
        raise ConfigError("log_level must be DEBUG, INFO, WARNING or ERROR.")
    directory = options.get("data_dir", str(default_dir))
    if not isinstance(directory, str) or not directory.strip() or "\x00" in directory:
        raise ConfigError("data_dir must be a nonempty path.")
    return Config(source.absolute().parent / directory, level)


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return json.dumps(
            {
                "time": record.created,
                "level": record.levelname,
                "message": record.getMessage(),
            }
        )


def configure_logging(level: str) -> logging.Logger:
    """Route CLI events to stderr without modifying the root logger."""
    logger = logging.getLogger("infercaliper")
    logger.setLevel(level)
    logger.propagate = False
    handler = logging.StreamHandler()
    handler.setFormatter(_JsonFormatter())
    logger.handlers[:] = [handler]
    return logger


def find_executable(name: str) -> str | None:
    """Search absolute PATH entries only, without implicit Windows cwd lookup."""
    filename = name + ".exe" if os.name == "nt" else name
    for directory in os.get_exec_path():
        base = Path(directory)
        if base.is_absolute():
            candidate = base / filename
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
    return None


def doctor() -> dict[str, object]:
    """Check local executable discovery without executing an untrusted binary."""
    return {
        "schema_version": 1,
        "python": platform.python_version(),
        "os": platform.system(),
        "architecture": platform.machine(),
        "llama_bench_available": find_executable("llama-bench") is not None,
    }
