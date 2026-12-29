# Installing InferCaliper

Use Python 3.11 or newer. Check with `python --version` or `python3 --version`. Choose **pip** if you plan to import the SDK, or **pipx** if you only need the command. The registry release is upcoming. Use a trusted local checkout or artifact.

## Create a Python environment

Run from the checkout. On Linux or macOS use a POSIX shell.

~~~sh
python3 -m venv .venv
. .venv/bin/activate
~~~

On Windows use PowerShell.

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
~~~

If activation is restricted, invoke `.\.venv\Scripts\python.exe` and `.\.venv\Scripts\infercaliper.exe` directly. You can also use `.venv/bin/python` and `.venv/bin/infercaliper` on Unix.

## Install with pip

Choose **one** command below. Run the first from the source tree. The others assume the matching file is in `dist/` under your current directory.

~~~sh
python -m pip install .
python -m pip install ./dist/infercaliper-0.1.0rc1-py3-none-any.whl
python -m pip install ./dist/infercaliper-0.1.0rc1.tar.gz
~~~

The wheel skips the package build step. The checkout and source archive require build dependencies. All routes can require network access to obtain missing dependencies, including a compatible psutil build. For an offline install, prepare a local directory containing the wheel and all dependency wheels for the target Python, operating system and CPU architecture. Use `python -m pip install --no-index --find-links ./wheels ./wheels/infercaliper-0.1.0rc1-py3-none-any.whl`.

~~~sh
python -m pip check
python -c "import infercaliper; print(infercaliper.__version__)"
~~~

## Install only the command with pipx

From a shell with pipx available, choose one local source. Use a Python 3.11+ interpreter for pipx environments. If the default is older, pass `--python` with the path to a suitable interpreter.

~~~sh
pipx install .
pipx install ./dist/infercaliper-0.1.0rc1-py3-none-any.whl
pipx install ./dist/infercaliper-0.1.0rc1.tar.gz
~~~

If the command cannot be found, check `pipx list` and make sure the reported applications directory is on PATH. The SDK in pipx's private environment is unavailable to unrelated Python interpreters.

## Verify either install

~~~sh
infercaliper --version
infercaliper doctor
infercaliper optimize --model model.gguf --dry-run --json
~~~

Expect version `0.1.0rc1` and a plan with `"dry_run": true`. A missing backend is expected until you set one up. Doctor checks PATH without executing the backend. The preview does not validate the presence of the model.

## Add a local runtime

Obtain a trusted llama-bench build for your OS and processor from the official llama.cpp releases. Verify the publisher's digest before extracting it and keep its libraries beside the executable. Select a CPU build for the first run. Supply an absolute executable path with `--backend` or use a trusted PATH. InferCaliper does not bundle a model, runtime or driver. Use a trusted, unsplit local GGUF. Quote paths with spaces and avoid commas in model paths.

~~~sh
infercaliper hardware
infercaliper inspect model.gguf
infercaliper backend --backend /path/to/llama-bench
infercaliper smoke model.gguf --backend /path/to/llama-bench --timeout 30
~~~

Replace the executable path, including the `.exe` suffix on Windows. Backend inspection and smoke execute that program with your privileges. Hardware discovery uses psutil and optional nvidia-smi. A null reading means unknown. An empty `backend.cuda_devices` list means no CUDA device was reported.

Smoke requests one thread, eight generated tokens, no prompt and one repetition. The context of 32 is a planning budget. llama-bench manages its actual context and warmup. CPU is the default. Request `--gpu-layers 1` only for an intentional CUDA trial. Ctrl+C cancels. The timeout covers inference and excludes inspection, capability probes and cleanup. See [runtime limits](../ARCHITECTURE.md#stage-2-runtime).

Historical Windows CPU and CUDA smoke trials used llama-bench build 13792 and stories260K.gguf. A verbose check confirmed one layer on an RTX 4050 Laptop GPU. See [Stage 5 checks](stage5.md) for limitations. Follow the [terminal workflow](terminal.md) for your first measurement.

## Troubleshooting and removal

- **Unexpected version** — Use `Get-Command infercaliper -All` in PowerShell or `command -v infercaliper` in a POSIX shell. Compare the result with `python -m pip show infercaliper` or `pipx list`.
- **Backend fails to start** — Check executable permissions, architecture and companion libraries. Inspect the exact file with `infercaliper backends inspect --backend PATH` before retrying.
- **Missing runs** — Check `infercaliper config` and the journal path. Relative `--database` paths depend on the working directory. Back up your journal before changing versions. A version change can make comparisons or resume incompatible.
- **Uninstall** — Use `python -m pip uninstall infercaliper` in the original environment or `pipx uninstall infercaliper`. Manage journals, models, backends and exports separately.
