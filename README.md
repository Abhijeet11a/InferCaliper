# InferCaliper

**Work in progress. This is an unfinished development build.**

InferCaliper measures and tunes local GGUF inference with llama-bench. Start with the [optimization guide](docs/optimization.md) for a bounded CPU comparison, constraints and interpretation of inconclusive results.

Use `infercaliper optimize --help` to explore grid, random and adaptive search. The optimizer checks resource limits and repeats measurements for finalists and the default. In our tiny-model CPU comparison, neither random nor adaptive search demonstrated a reliable speedup. The result was inconclusive.

## Install from source

In a fresh Python 3.11+ virtual environment, run these commands from the checkout.

~~~sh
python -m pip install .
infercaliper --version
infercaliper doctor
~~~

For development, install with `python -m pip install -e ".[dev]"` and run `python -m pytest`. No package registry release is provided.

[Architecture](ARCHITECTURE.md) · [Requirements](docs/requirements.md) · [Prior work](research/competition.md)

## Local diagnostics and smoke trial

Use a trusted local llama-bench from the [official llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases). Choose the matching OS and CPU or CUDA build, verify the release digest before extraction and keep its libraries beside the executable. Supply the absolute executable path via --backend or use a trusted PATH. InferCaliper installs nothing. Use a local unsplit GGUF from a trusted source. Avoid commas in its path.

~~~sh
infercaliper hardware
infercaliper inspect model.gguf
infercaliper backend --backend /path/to/llama-bench
infercaliper smoke model.gguf --backend /path/to/llama-bench --timeout 30
~~~

On Windows substitute the path to llama-bench.exe. Doctor checks PATH without executing the backend. Backend and smoke execute the selected program with your privileges. Hardware uses psutil and optional nvidia-smi. A null value indicates unknown telemetry. Check backend.cuda_devices in the backend command output for CUDA support (an empty list means none reported).

Smoke requests one thread, eight generated tokens, no prompt and one repetition. The context of 32 is a planning budget. llama-bench manages its actual context and warmup. CPU is the default. Only request --gpu-layers 1 for an intentional small CUDA trial. Ctrl+C cancels. The timeout applies to inference, excluding inspection, capability probes and cleanup. See [safety limits](ARCHITECTURE.md#stage-2-runtime).

A Windows CPU smoke trial completed with llama-bench build 13792 and stories260K.gguf. It verified eight generated tokens with one thread. GPU execution and Linux remain unverified.

## Synthetic baselines

Run `python -m infercaliper.benchmark --help` for the standalone benchmark command. See [usage and methodology](docs/benchmark.md) and [measured CPU results](docs/results.md). The tiny-model results were unstable.
