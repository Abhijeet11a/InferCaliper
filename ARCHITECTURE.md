# InferCaliper architecture

Stage 1 defines contracts in [core.py](src/infercaliper/core.py). Stage 2 adds diagnostic services and a single guarded smoke trial.

```text
CLI → validated TOML → doctor or service.py → JSON stdout
                    ↘ structured events → stderr
```

## Optimization

Interactive studies use a separate versioned JSON contract. The CLI calls guided.py, which routes to discovery.py, interactive.py and community.py. The Python API calls those services directly. streaming.py supervises one authenticated loopback llama-server per request via the existing process and monitor boundaries. Only fixed prompts are used. Replies are checked in memory and discarded. Synthetic SQLite experiments keep their existing format. See [interactive studies](docs/interactive.md).

The optimize subcommand validates options in optimize.py. The application service in optimization.py reuses baseline.measure for one guarded observation at a time. It stores the arm, candidate, phase and settings alongside each trial in the existing SQLite journal. search.py implements finite search strategies and Pareto filtering without a native runtime. Stage 1 protocols below describe the broader architecture. The synthetic backend needs richer observations than the minimal BenchmarkResult contract.

## Planned experiment flow

```text
CLI or SDK → application service → HardwareDetector + ModelInspector
              ↓                     ↓ HardwareProfile + ModelProfile
         SearchStrategy ← history + BackendCapabilities
              ↓ InferenceConfiguration + fixed WorkloadDefinition
         BenchmarkRunner → InferenceBackend ← ResourceMonitor
              ↓ BenchmarkResult
         ConstraintEvaluator → OptimizationObjective → OptimizationResult
              ↓ ExperimentManifest v1
         ExperimentRepository → ReportGenerator
```

The search loop receives measured trial history. Missing GPU memory readings remain unknown. A required bound without evidence must fail closed. A null winner indicates no demonstrated improvement.

## ADR 001 — Boundaries

Use immutable records and structural protocols so the optimizer can operate on recorded results without importing native libraries. The core imports only the standard library. CLI and SDK may call application services, never concrete inference adapters. Keep diagnostics on argparse until command complexity justifies more dependencies.

## ADR 002 — Execution and storage

Plan one isolated local subprocess per trial for crash containment and cancellation. Record startup separately from steady-state inference. SQLite will commit trial records transactionally. Version 1 manifests describe the model digest, backend build, environment, workload, baseline and trials. Readers must reject unknown versions. No experiment storage is implemented in Stage 1.

## Diagnostics

Use `infercaliper --config path/to/config.toml doctor` to override the platform-specific user configuration file. Relative data_dir paths resolve against the file. log_level accepts DEBUG, INFO, WARNING or ERROR. Exit codes are 0 for success, 1 for general failure, 2 for usage or configuration errors and 3 for backend errors. Missing llama-bench is a diagnostic finding.

[Requirements and risks](docs/requirements.md) · [Research](research/competition.md)

## Stage 2 runtime

The CLI calls service.py. hardware.py reads system memory, CPU features and NVIDIA telemetry. gguf.py bounds little-endian v2/v3 metadata, validates supported tensor spans and hashes the file. Parameter count is stored tensor elements. Inspection cannot prove semantic integrity. Unsupported tensor encodings and split files are rejected.

For dense llama, mistral, qwen2 and gemma with scalar attention dimensions, estimate FP16 KV bytes as 2 × layers × KV heads × (key + value dimensions) × context rounded up to 256 tokens. Use file size for weights and a heuristic 256 MiB plus activation and attention workspace for buffers. Budget the full model on host, a proportional share plus one extra layer on GPU and 25% uncertainty on both. Unknown estimates block trials. These estimates have no measurement calibration.

backend.py probes local help before selecting aliases, version and device listing. This adapter handles generation smoke tests. The baseline service uses its capability probes and locks. Require free RAM above the estimate plus max(1 GiB, 10% total). Single CUDA0 trials also require one NVIDIA device, known temperature below 80 °C and free VRAM above estimate plus max(512 MiB, 20% total). Check reserves during execution and after exit. Per-user OS locks in the user cache release on close. Lock files remain to avoid inode races. After failure the adapter refuses further trials. Review the cause before a new invocation.

process.py bounds each output stream to 1 MiB, uses no temporary result files and monitors deadlines independently of sampling. Windows _job.py joins a kill-on-close job before starting the binary. Linux uses a private session and process group. Use trusted, non-daemonizing binaries only. Sampling can miss spikes or brief trials and cannot guarantee protection from hardware damage. An in-flight telemetry query may take up to six seconds to finish during cleanup. Peak VRAM remains unknown.

References consulted for the adapter and format include the [llama-bench guide](https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench), [argument and JSON implementation](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/llama-bench.cpp) and [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md). Verified local executable help with Windows CPU build b13792.

## Stage 3 baselines

The benchmark module calls baseline.py for guarded trials. workloads.py defines the schedule, measurements.py validates samples and experiments.py journals attempts in SQLite. See the [methodology](docs/benchmark.md) and [CPU verification](docs/results.md).
