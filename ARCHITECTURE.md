# InferCaliper architecture

Stage 1 defines contracts in [core.py](src/infercaliper/core.py).

```text
CLI → validated TOML → doctor → JSON stdout
                    ↘ structured events → stderr
```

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
