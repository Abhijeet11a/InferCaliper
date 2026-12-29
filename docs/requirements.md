# InferCaliper product requirements

**Inference, engineered better.**

A developer selects a local GGUF, workload, objective and resource limits. InferCaliper should measure the default, test feasible alternatives, explain its selection and preserve enough information for another run. Researchers need the raw observations behind every comparison. Automation needs stable exit codes and machine-readable results.

All inference runs on the user's hardware. Once dependencies, backend and model are installed, core workflows must work offline without credentials, telemetry or a hosted service. Preserve model identity, prompt and generation requirements, context and quality constraints. Treat unsupported measurements as unknown. Report uncertainty and retain the default when the evidence is inconclusive.

## Delivery gates

These are acceptance targets. Check project verification records for current status.

1. **Foundation.** Install in isolation, check formatting, lint and types, document typed dependency boundaries and [prior work](../research/competition.md).
2. **Hardware and backend.** Scan a real host, inspect GGUF safely, probe supported flags and complete real llama.cpp inference. Exercise CPU operation, unavailable CUDA, corrupt inputs, missing binaries and process-tree cancellation.
3. **Benchmarking.** Repeat a real baseline, verify units and statistics against raw persisted observations and preserve unsupported metrics.
4. **Optimization.** Enforce hard constraints, compare random and adaptive strategies at equal budgets, resume after interruption and independently confirm finalists.
5. **Terminal.** Exercise every documented command after clean installation, including JSON automation, cancellation and narrow interactive views. Quantify rendering overhead.
6. **Research and SDK.** Replay a manifest independently of the CLI, reconcile reports with raw data, detect regressions and flag incompatible comparisons.
7. **Distribution.** Test built artifacts, entry points, documentation build, CI and package contents. Resolve registry ownership and naming conflicts before public release.
8. **Release audit.** Run unit, property, integration, fault, privacy, security and platform checks. Cover fresh install, standard and advanced optimization, reproduction, interrupted runs, headless use, CPU-only, incompatible backend, export and SDK integration. Publish measured results, limitations and a release decision.

## Initial compatibility matrix

| Target | Evidence required before claiming support |
|---|---|
| Windows 11 and Linux | Clean wheel installation, paths containing spaces, real backend execution and cancellation on each OS |
| CPU-only | Successful measurement without GPU libraries or devices |
| Single NVIDIA CUDA GPU, including RTX 4050 Laptop 6 GB | Driver and device identification, verified offload, resource sampling and low-memory failure recovery |
| Local GGUF and llama.cpp | Model digest, parser checks, executable version, supported flags and genuine measurements for each tested build |
| AMD, Intel accelerators, Apple Silicon, multiple GPUs, other engines | Future evaluation only |

## Threat model and validation

The local process can read user files and execute the selected backend with user privileges. A malicious executable can exercise those privileges. Subprocess isolation alone cannot make an untrusted binary safe.

| Boundary | Required control and negative test |
|---|---|
| GGUF and backend output | Bound lengths, counts and captured data. Reject truncation, malformed metrics and nonfinite values without hanging. |
| Configuration and replay | Validate schema versions and ranges. Treat manifests as data. Require locally selected trusted executables and never execute embedded commands. Test shell metacharacters and hostile paths. |
| Processes and resources | Use argument vectors, deadlines and descendant cleanup. Inject hangs, cancellation and allocation failures and verify no orphan remains. |
| Experiment storage | Parameterize SQL, use transactions and recover interrupted trials. Simulate disk failures and concurrent access. |
| Logs and exports | Minimize prompt, path and identifier exposure. Inspect artifacts for sensitive data and test core workflows with networking disabled. |
| Distribution | Check package identity, dependencies, wheel contents and installed entry points before publication. Never bundle model weights or credentials. |
