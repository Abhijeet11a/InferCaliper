# InferCaliper

Measure local GGUF inference, compare settings and save the evidence behind a tuning decision. Use llama-server for streamed requests or llama-bench for synthetic experiments. Both workflows are available from the terminal and Python.

**0.1.0rc1 · Local release candidate** · Registry publication is upcoming. Install from this checkout or a local distribution. Inference needs no hosted service or API key.

[Installation](docs/installation.md) · [CLI](docs/terminal.md) · [Python SDK](docs/sdk.md) · [Research and reports](docs/research.md) · [Changelog](CHANGELOG.md)

## Install from source

Use a fresh Python 3.11+ virtual environment in the checkout. The preview below needs neither a model nor a backend. It validates the requested settings without running inference.

~~~sh
python -m pip install .
infercaliper --version
infercaliper doctor
infercaliper optimize --model model.gguf --profile quick --dry-run --json
~~~

For a CLI-only install, use `pipx install .` instead. See [installation](docs/installation.md) for platform-specific commands, wheel and source archive installation, and troubleshooting.

## Find models and measure requests

Use trusted tools on PATH. Discovery probes llama.cpp executables and checks the local Ollama inventory. It never pulls a model. Replace `model.gguf` with a discovered instruction model.

~~~sh
infercaliper discover
infercaliper fit model.gguf --contexts 1024 2048
infercaliper evaluate --model model.gguf --output study.json
infercaliper dashboard --study study.json
~~~

The default study runs 18 short CPU requests. [Interactive studies](docs/interactive.md) explains the answer checks, recommendation rules, CUDA safeguards, retesting, configuration exports and optional local community summary.

## Make a synthetic measurement

Start with an unsplit GGUF and a trusted CPU build of llama-bench. Replace the paths below with your files. On Windows select `./llama-bench.exe`. Keep the backend libraries together and avoid commas in the model path. Backend inspection and inference execute the chosen binary with your privileges.

~~~sh
infercaliper models inspect "model.gguf"
infercaliper backends inspect --backend "./llama-bench"
infercaliper smoke "model.gguf" --backend "./llama-bench" --timeout 30
infercaliper benchmark "model.gguf" --backend "./llama-bench" --cpu-reference --database study.db
infercaliper report latest --database study.db
infercaliper export latest --database study.db --format html --output baseline.html
~~~

Smoke generates eight tokens. A benchmark measures synthetic prompt processing and token generation separately. Open `baseline.html` offline to inspect the results. For a shared journal, select a specific ID from `infercaliper experiments list --database study.db` instead of `latest`. Existing report files are protected against overwrites.

Read the same journal from Python in the environment where you installed the package.

~~~python
from infercaliper import Client

study = Client("study.db")
for run in study.list_runs():
    print(run["id"], run["status"], study.report(run["id"])["successful_attempts"])
~~~

Try the [CPU benchmark](examples/cpu.py) and [offline report](examples/report.py) examples, or use the [SDK guide](docs/sdk.md) to replay a manifest and compare two runs.

## Decide whether to change a setting

Use `infercaliper optimize --help` to explore grid, random, adaptive and hardware-seeded searches. Set resource limits and preview the plan before launching a search. InferCaliper screens alternatives, then measures finalists and the backend default again. A completed run can be inconclusive.

In a [Windows CPU study](research/stage6.md) on stories260K, the hardware-seeded finalist measured 4,194.7 decode tokens/s against 2,989.6 for the default. **Keep the default** was still the supported decision. Repeated controls were unstable and none of the four strategies confirmed a gain. This tiny synthetic workload cannot predict application latency or generated text quality.

- [Benchmark methodology](docs/benchmark.md) and [CPU baselines](docs/results.md) explain workloads, holdouts and uncertainty.
- [Optimization](docs/optimization.md) covers objectives, constraints and confirmation.
- [Terminal guide](docs/terminal.md) covers the live dashboard, cancellation, recovery and JSON automation.
- [Research guide](docs/research.md) explains reproducibility, regression checks and shareable exports. Review hardware identifiers and file digests before sharing. Keep raw journals private.

## Development

Install with `python -m pip install -e ".[dev]"` in a dedicated environment and run `python -m pytest`. The [architecture](ARCHITECTURE.md), [requirements](docs/requirements.md) and [prior work](research/competition.md) describe the design and its limits.

## License

InferCaliper is distributed under the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for dependencies and separately supplied software.
