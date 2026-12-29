# InferCaliper Python SDK

Use the same local installation and trusted CPU build as the [terminal workflow](terminal.md). The Python API runs synchronously and requires no terminal. Supply a local GGUF and an executable that you trust. Even inspection runs the selected executable.

## Benchmark and replay

Replace the two example paths with your files. Each benchmark below requests 24 synthetic observations, split equally between measurement and holdout. A new experiment gets its own ID even when its settings match an earlier one.

```python
from pathlib import Path
from infercaliper import Client, Workload, inspect_backend, inspect_model, scan_hardware

model = Path("model.gguf")
backend = Path("llama-bench.exe")  # e.g. Path("./llama-bench") on Linux
client = Client("infercaliper.db")
print(scan_hardware().logical_threads)
print(inspect_backend(backend).build, inspect_model(model).sha256)

work = Workload("custom", input_tokens=12, output_tokens=8, context=32,
                repetitions=6, holdouts=6, warmups=0, seed=42, max_seconds=120)
original = client.benchmark(work, model=model, backend=backend)
if original["status"] != "complete":
    raise RuntimeError(original["status"])
key = original["id"]
manifest = Path(f"infercaliper-{key}.json")
with manifest.open("x", encoding="utf-8", newline="") as out:
    out.write(client.export(key, "manifest"))

repeat = client.reproduce(manifest, model=model, backend=backend)
comparison = client.compare(key, repeat["id"], threshold_pct=5)
print(comparison["verdict"], comparison["differences"])
```

Reproduction checks the local files against the saved digests. Review the manifest and budget before running it. A digest confirms identity. Only run trusted binaries. New hardware, driver builds, background activity and temperature can affect throughput. A compatible run can still be inconclusive. Check both phases and avoid interpreting an inconclusive verdict as a pass.

## Search and reuse

```python
from dataclasses import replace

screen = replace(work, repetitions=1)
tuned = client.optimize(screen, model=model, backend=backend,
                        strategy="compare", objective="decode", trials=2, finalists=1)
print(tuned["status"], client.report(tuned["id"])["verdict"])
```

Optimization requires a custom workload with both token counts positive, backend warmup and at least six holdouts. The search uses repetitions for screening and holdouts for each confirmation phase. Choose `grid`, `random`, `adaptive`, `hardware` or `compare` (random and adaptive, with the trial budget per arm). Objectives are `decode`, `prefill`, `time` and `ram`. Optional bounds are `max_ram_bytes`, `max_vram_bytes`, `max_temperature_c` and `max_step_seconds`. A completed search may produce no credible winner.

For interrupted runs, use `client.resume(key, model=model, backend=backend)` after the previous writer stops. Resume checks compatibility in the journal before reusing observations. The recovered run keeps its ID. An incompatible environment requires a fresh run. For long jobs, pass `on_start=print` to receive the ID when recording begins. CUDA requires explicit `allow_cuda=True` on each call, including replay and resume. A CPU reference benchmark uses `cpu_reference=True` with CUDA disabled.

## Reading results and handling errors

- `Client()` follows the default local configuration. An explicit database path bypasses it. `list_runs()` returns newest first. Pin IDs for repeatable comparisons. `load()` and `report()` default to the latest ID.
- `load(key)` returns an `Experiment` dictionary. Treat the journal, inspection results and raw attempts as private. They can contain commands and paths. Use `export(key, fmt)` for portable text. Formats are `json` (default), `manifest`, `csv`, `markdown`, `yaml` and `html`. Replay accepts JSON. The SDK never writes an export destination itself.
- Check `status` before using the summary, which can be absent while running. A trial failure or cancellation can be recorded in a returned experiment. Catch `InferCaliperError` for anticipated setup errors, including `ConfigError` and `BackendError`. File and SQLite errors can propagate as `OSError` and `sqlite3.Error`.
- The typed top-level imports, Client methods and Experiment fields are the supported Python surface during Stage 6. Internal modules, nested backend observations, optimizer diagnostics and chart layout are experimental. Treat this development build as pre-release. Check schema versions before consuming saved data across releases.
