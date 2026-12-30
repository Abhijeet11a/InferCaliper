# InferCaliper Python SDK

Use a [pip installation](installation.md) in the interpreter that runs your code. The Python API runs synchronously and requires no terminal. For inference, use the same local GGUF and trusted CPU build as the [terminal workflow](terminal.md). Backend inspection executes the selected binary. Reading a journal requires neither a model nor a backend.

## Streamed studies

Use the [interactive study](interactive.md) services directly with `Path` objects. They return dictionaries separate from the SQLite journal.

~~~python
from pathlib import Path

from infercaliper import discovery, interactive

print(discovery.discover([]))
model = Path("model.gguf")
print(discovery.advise(model, [1024, 2048]))
study = interactive.evaluate(model, server=Path("./llama-server"))
print(study["summary"])
if study["summary"]["recommended_threads"] is not None:
    print(interactive.configuration(study, "llama-server"))
~~~

Use `interactive.read(path)` to validate a saved study and `interactive.compare(previous, current)` to check a repeat. Use `community.project(study, consent=True)` only for an explicitly requested local aggregate and `community.validate(payload)` to check its schema. Import `community` from `infercaliper`. Neither sends data.

## Try the examples

From the repository root, list experiments in a local SQLite file. An absent file returns an empty list without creating a database.

~~~sh
python examples/report.py study.db
~~~

To populate it, run the [CPU example](../examples/cpu.py) with your local files. Then replace ID with the printed experiment ID and open the resulting HTML offline.

~~~sh
python examples/cpu.py model.gguf ./llama-bench --database study.db
python examples/report.py study.db --id ID --output study.html
~~~

## API reference

Import from `infercaliper`. File arguments accept a string or `pathlib.Path`. Runner options following the first positional argument are keyword-only.

| Call | Result |
|---|---|
| `scan_hardware()` | `HardwareProfile` with local hardware observations |
| `inspect_model(model)` | `ModelProfile` including the GGUF digest |
| `inspect_backend(backend)` | `BackendCapabilities` for the probed executable |
| `Client(database=None)` | Client bound to one journal |
| `client.benchmark(workload, model=…, backend=…)` | New baseline `Experiment` |
| `client.optimize(workload, model=…, backend=…)` | New search `Experiment`, defaulting to adaptive decode search with four trials and one finalist |
| `client.reproduce(manifest, model=…, backend=…)` | New `Experiment` based on a JSON file |
| `client.resume(key, model=…, backend=…)` | Updated `Experiment` under the same ID |
| `client.list_runs()` | List of summary dictionaries, newest first |
| `client.load(key="latest")` | Full `Experiment` snapshot |
| `client.report(key="latest")` | Dictionary containing attempt counts and benchmark stability or optimization verdict |
| `client.compare(reference, other, threshold_pct=5.0)` | Dictionary with `differences`, both reports and a `verdict` |
| `client.export(key, fmt="json")` | Portable text as a string |

`Workload(profile, input_tokens, output_tokens, context)` requires explicit counts even for named profiles. The total token count must be positive and fit the context. The default schedule uses one warmup, six measurement and six holdout rounds with serial execution, backend warmup enabled and a 300-second budget. Use `work.schedule()` to inspect the trial order without running it. The seed controls that order. See [workloads](benchmark.md#workloads) for token depths and cache behavior.

An `Experiment` includes `id`, `created`, `schema_version`, `status`, `compatibility`, `summary` and `attempts`. Search records can also include `resolved_space`. Comparison accepts a finite threshold in [0, 100). Handle all four verdicts explicitly — `within_threshold`, `regression`, `incompatible` and `inconclusive`. See the [decision rules](research.md#reading-evidence) before using a verdict in automation.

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

work = Workload(
    "custom",
    input_tokens=12,
    output_tokens=8,
    context=32,
    repetitions=6,
    holdouts=6,
    warmups=0,
    seed=42,
    max_seconds=120,
)
original = client.benchmark(work, model=model, backend=backend)
if original["status"] != "complete":
    raise RuntimeError(original["status"])
key = original["id"]
manifest = Path(f"infercaliper-{key}.json")
with manifest.open("x", encoding="utf-8", newline="") as out:
    out.write(client.export(key, "manifest"))

repeat = client.reproduce(manifest, model=model, backend=backend)
if repeat["status"] != "complete":
    raise RuntimeError(repeat["status"])
comparison = client.compare(key, repeat["id"], threshold_pct=5)
print(comparison["verdict"], comparison["differences"])
```

Reproduction checks the local files against the saved digests. Review the manifest and budget before running it. A digest confirms identity. Only run trusted binaries. New hardware, driver builds, background activity and temperature can affect throughput. A compatible run can still be inconclusive. Check both phases and avoid interpreting an inconclusive verdict as a pass.

## Search and reuse

```python
from dataclasses import replace

screen = replace(work, repetitions=1)
tuned = client.optimize(
    screen,
    model=model,
    backend=backend,
    strategy="compare",
    objective="decode",
    trials=2,
    finalists=1,
)
print(tuned["status"], client.report(tuned["id"])["verdict"])
```

Optimization requires a custom workload with both token counts positive, backend warmup and at least six holdouts. The search uses repetitions for screening and holdouts for each confirmation phase. Choose `grid`, `random`, `adaptive`, `hardware` or `compare` (random and adaptive, with the trial budget per arm). Objectives are `decode`, `prefill`, `time` and `ram`. Optional bounds are `max_ram_bytes`, `max_vram_bytes`, `max_temperature_c` and `max_step_seconds`. A completed search may produce no credible winner.

For interrupted runs, use `client.resume(key, model=model, backend=backend)` after the previous writer stops. Resume checks compatibility in the journal before reusing observations. The recovered run keeps its ID. An incompatible environment requires a fresh run. For long jobs, pass `on_start=print` to receive the ID when recording begins. CUDA requires explicit `allow_cuda=True` on each call, including replay and resume. A CPU reference benchmark uses `cpu_reference=True` with CUDA disabled.

## Reading results and handling errors

- `Client()` follows the default local configuration. An explicit database path bypasses it. `list_runs()` returns newest first. Pin IDs for repeatable comparisons. `load()` and `report()` default to the latest ID.
- `load(key)` returns an `Experiment` dictionary. Treat the journal, inspection results and raw attempts as private. They can contain commands and paths. Use `export(key, fmt)` for portable text. Formats are `json` (default), `manifest`, `csv`, `markdown`, `yaml` and `html`. Replay accepts JSON. The SDK never writes an export destination itself.
- Check `status` before using the summary, which can be absent while running. A trial failure or cancellation can be recorded in a returned experiment. Catch `InferCaliperError` for anticipated setup errors, including `ConfigError` and `BackendError`. File and SQLite errors can propagate as `OSError` and `sqlite3.Error`.
- The typed top-level imports, Client methods and Experiment fields form the public Python surface of this release candidate. Internal modules, nested backend observations, optimizer diagnostics and chart layout are experimental. Check schema versions before consuming saved data across releases.
