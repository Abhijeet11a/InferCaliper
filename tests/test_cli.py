import json
import subprocess
from importlib.metadata import entry_points
from pathlib import Path

import pytest

import infercaliper
from infercaliper.core import InferenceConfiguration


def test_entrypoint(tmp_path: Path) -> None:
    (entry,) = entry_points(group="console_scripts", name="infercaliper")
    assert entry.value == "infercaliper.cli:main"
    assert infercaliper.__version__.startswith("0.")
    config = tmp_path / "config.toml"
    config.write_text('log_level="INFO"')
    result = subprocess.run(
        ["infercaliper", "--config", str(config), "doctor"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout)["schema_version"] == 1
    assert json.loads(result.stderr)["level"] == "INFO"
    config.write_text("bad=true")
    assert (
        subprocess.run(
            ["infercaliper", "--config", str(config), "doctor"],
            check=False,
            cwd=tmp_path,
        ).returncode
        == 2
    )


def test_invalid_configuration() -> None:
    with pytest.raises(ValueError):
        InferenceConfiguration(0, 1024)
