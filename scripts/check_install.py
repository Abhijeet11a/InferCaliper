"""Exercise each candidate in a clean environment outside the source tree."""

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
SUFFIX = ".exe" if os.name == "nt" else ""


def run(*args: str | Path) -> str:
    return subprocess.check_output(args, text=True).strip()


def check(cli: Path) -> None:
    if run(cli, "--version") != f"InferCaliper {VERSION}":
        raise ValueError("Wrong CLI version")
    plan = run(cli, "optimize", "--model", "test model.gguf", "--dry-run", "--json")
    if json.loads(plan)["dry_run"] is not True:
        raise ValueError("Unexpected plan")


def install(artifact: Path, work: Path, manager: str) -> None:
    print(manager, artifact.name, flush=True)
    os.chdir(work)
    if manager == "pipx":
        os.environ.update(
            PIP_NO_CACHE_DIR="1",
            PIPX_HOME=str(work / "px"),
            PIPX_BIN_DIR=str(work / "bin"),
            PIPX_MAN_DIR=str(work / "man"),
            PIPX_DEFAULT_PYTHON=sys.executable,
        )
        run(sys.executable, "-m", "pipx", "install", str(artifact))
        check(work / "bin" / ("infercaliper" + SUFFIX))
        return
    env = work / "clean env"
    run(sys.executable, "-m", "venv", "--without-pip", env)
    bin_dir = env / ("Scripts" if os.name == "nt" else "bin")
    python = bin_dir / ("python" + SUFFIX)
    pip = [sys.executable, "-m", "pip", "--python", str(python)]
    run(*pip, "install", "--no-cache-dir", artifact)
    run(*pip, "check")
    check(bin_dir / ("infercaliper" + SUFFIX))
    version = run(
        python,
        "-I",
        "-c",
        "from infercaliper import Client, Workload, __version__; print(__version__)",
    )
    if version != VERSION:
        raise ValueError("Wrong SDK version")
    run(python, ROOT / "examples/cpu.py", "--help")
    run(python, ROOT / "examples/report.py", "missing.db")


if __name__ == "__main__":
    os.environ.pop("PYTHONPATH", None)
    for manager in ("pip", "pipx"):
        for suffix in ("-py3-none-any.whl", ".tar.gz"):
            with TemporaryDirectory() as tmp:
                try:
                    install(
                        ROOT / "dist" / f"infercaliper-{VERSION}{suffix}",
                        Path(tmp),
                        manager,
                    )
                finally:
                    os.chdir(ROOT)
