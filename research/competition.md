# Where InferCaliper can add value

**Inference, engineered better.**

For one fixed local GGUF and workload, can a user reproduce an improvement over the installed backend's default while meeting a memory limit? That is the question to test. Automated flag search already exists. The proposed contribution is a reproducible decision about whether to keep a change, including the evidence for keeping the baseline.

| Prior work and evidence | Consequence for InferCaliper |
|---|---|
| [llama.cpp fit-params](https://github.com/ggml-org/llama.cpp/blob/master/tools/fit-params/README.md) projects memory use and can adjust context and model parameters. | Record effective settings. Reject any run that changes required context. Fitting memory alone says little about decode speed. |
| [llama-bench](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md) supports repeat measurements, parameter sweeps, prompt processing, generation and structured output. | Reuse the executable for microbenchmarks. Preserve raw samples and distinguish prompt from generation throughput. A generation rate cannot establish end-to-end time to first token. |
| [llmfit](https://github.com/AlexsJones/llmfit) ranks model fit and incorporates locally measured throughput. | Hardware discovery and measured speed are existing capabilities. Keep the chosen model fixed during a configuration comparison. |
| [llama-benchy](https://github.com/eugr/llama-benchy/blob/main/README.md) benchmarks an OpenAI-compatible endpoint with configurable token counts and context depth. | Workload shape matters. Keep server and engine measurements separate and require no endpoint for local tuning. |
| [llama-optimus](https://github.com/BrunoArsioli/llama-optimus) already uses Optuna to tune llama.cpp throughput and offloading. | The closest overlap. Evaluate the extra value of hard constraints, explicit uncertainty, independent confirmation and replay before claiming an advantage. |
| [Optuna TPE](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html) supports seeded suggestions and trial constraints. | Use a sampler through a strategy interface. Reject invalid proposals before execution and separately check measured limits. |
| [vLLM sweeps](https://docs.vllm.ai/en/stable/benchmarking/sweeps/) automate server configurations and workload comparisons. | Persist factors separately so a workload change cannot masquerade as a runtime improvement. Server concurrency remains outside the first adapter. |
| [NVIDIA NVML](https://docs.nvidia.com/deploy/nvml-api/group__nvmlDeviceQueries.html) exposes device memory and utilization subject to driver support. | Label device-wide samples. Background allocations confound attribution, and polling can miss short peaks. Missing readings cannot certify a hard limit. |
| [SCOOT](https://arxiv.org/abs/2408.04323) studies automatic engine tuning against service objectives across workloads. | Test workload sensitivity on local hardware. Results from serving systems cannot establish gains for laptop inference. |

## Validation design

Freeze model digest, backend build, host, context, token counts, seed and objective. Capture the effective default first. Compare random and adaptive search under identical trial budgets, recording failed attempts and elapsed cost. Repeat across seeds. Reserve fresh interleaved baseline and finalist measurements for confirmation, excluding warmups. Predeclare a meaningful effect threshold and uncertainty method. Publish all samples, constraint violations and inconclusive outcomes. If the baseline violates a hard constraint, report feasibility separately from speedup.

This review establishes overlap and a hypothesis. It does not establish novelty or measured superiority.
