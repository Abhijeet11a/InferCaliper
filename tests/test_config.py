import json
import logging
import os
from pathlib import Path

import pytest

from infercaliper.config import (
    ConfigError,
    configure_logging,
    doctor,
    find_executable,
    load_config,
)


def test_relative_storage_uses_config_location(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text('data_dir = "runs"\nlog_level = "DEBUG"', encoding="utf-8")
    settings = load_config(path)
    assert settings.data_dir == tmp_path / "runs"
    assert settings.log_level == "DEBUG"
    assert not settings.data_dir.exists()


@pytest.mark.parametrize(
    "source",
    [
        b"\xff",
        b"[",
        b"secret = 22",
        b"log_level = []",
        b'data_dir = ""',
        b"data_dir = 1",
    ],
)
def test_bad_config_is_actionable_and_private(tmp_path: Path, source: bytes) -> None:
    path = tmp_path / "config.toml"
    path.write_bytes(source)
    with pytest.raises(ConfigError) as error:
        load_config(path)
    assert error.value.exit_code == 2
    assert "secret" not in str(error.value)


def test_explicit_missing_file_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(tmp_path / "missing.toml")


def test_doctor_handles_absent_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", "")
    result = json.loads(json.dumps(doctor()))
    assert result["llama_bench_available"] is False
    assert result["python"]


def test_log_is_single_json_record(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    original = logging.getLogger("infercaliper")
    monkeypatch.setattr(original, "handlers", [])
    monkeypatch.setattr(original, "propagate", False)
    monkeypatch.setattr(original, "level", logging.INFO)
    logger = configure_logging("INFO")
    configure_logging("INFO")
    logger.info("hello\nworld")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert json.loads(captured.err)["message"] == "hello\nworld"


@pytest.mark.parametrize("program", ["llama-bench", "nvidia-smi"])
def test_discovery_ignores_implicit_and_relative_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, program: str
) -> None:
    monkeypatch.chdir(tmp_path)
    trusted = tmp_path / "trusted"
    trusted.mkdir()
    name = program + ".exe" if os.name == "nt" else program
    local = tmp_path / name
    local.touch(mode=0o755)
    monkeypatch.setenv("PATH", str(trusted))
    assert find_executable(program) is None
    monkeypatch.setenv("PATH", os.pathsep.join([".", "", str(trusted)]))
    assert find_executable(program) is None
    (trusted / name).touch(mode=0o755)
    assert find_executable(program) == str(trusted / name)
