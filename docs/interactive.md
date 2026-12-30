# Interactive studies

## Select a model

Install InferCaliper from the checkout. Put a trusted local llama.cpp build and its libraries together on PATH or pass the absolute path of llama-server with `--server`. Windows builds use `llama-server.exe`. Use a supported unsplit instruction GGUF with a chat template. Keep an existing copy of the file. No command downloads models.

~~~sh
infercaliper discover
infercaliper discover ./my-models --json
infercaliper fit model.gguf --contexts 1024 2048 4096
~~~

Discovery searches ./models, user models, LM Studio, Hugging Face Hub and Ollama blob directories. Explicit folders replace the defaults. It reads GGUF magic and size, follows file links within a root, skips nested directory links and stops at 20,000 entries or 256 candidates. Inspect incomplete scans using narrower roots. Paths and installed tags are private. Discovery runs trusted llama-bench and llama-server probes from absolute PATH entries. A matching help listing indicates flag support only. Ollama compatibility means the direct loopback inventory at 127.0.0.1:11434/api/tags answered successfully. It ignores remote hosts and proxies. No Ollama inference is performed.

Fit validates the file and estimates RAM and VRAM for CPU, half and full layer placement. Compare available files by running fit on each. Prefer a context within the model limit and a row with fits=true. Unknown means evidence is missing. Q4_0, Q8_0 and F16 scenarios replace only the weight size using uniform tensor encoding. Mixed formats, quality changes and runtime overhead require real testing. See [memory assumptions](../ARCHITECTURE.md).

## Measure and inspect

~~~sh
infercaliper evaluate --model model.gguf --repeats 1 --output smoke.json
infercaliper evaluate --model model.gguf --context 1024 --output study.json
infercaliper dashboard --study study.json --human
~~~

Choose a new output file each time. Without an output path use `--json` for the full report. The dashboard shows a saved snapshot. The default compares one thread against physical cores capped at eight, falling back to logical threads. Override with `--baseline-threads` and `--candidate-threads` using distinct positive counts. Choose 1–5 repeats and a 512–32768 context within the model limit. A repeat is six fresh server launches. The first arm alternates by task and repeat. No prompt cache is shared. Each request uses temperature zero, seed 42 and up to 64 generated tokens. A server has a 90-second deadline plus capability probes and cleanup. Ctrl+C cancels. A failed trial stops the study without a completed report.

CPU is the default. Positive `--gpu-layers` explicitly requests CUDA0. Use a compatible build, a single visible GPU, unmapped device indices and working NVIDIA telemetry. Each trial checks memory reserves and stops on unsafe or missing required readings, including GPU temperature at or above 80 °C. Requested layers describe launch settings. Actual kernel placement is unverified. Polling can miss spikes. Never rely on these checks as hardware protection.

The chat task schedules a meeting, coding repairs a Python filter, and retrieval answers from supplied notes with distractors and a source citation. Retrieval itself is outside the timer. Exact text after whitespace normalization determines a pass. Equivalent alternatives can fail. Generated code is never executed. These are narrow instruction-following tests.

* TTFT runs from the loopback request to the first nonempty content delta. Latency ends at the stream terminator. Both exclude server startup.
* Approximate generation rate uses reported completion tokens minus one divided by time after first content, including final framing. Chunking can bias it. One token or one content chunk yields unknown. Missing usage and separate reasoning streams are rejected.
* Group metrics are medians except sampled peaks, which are maxima of system RAM unavailable and device VRAM used. Other processes contribute. Missing group coverage yields unknown.
* A candidate needs at least three repeats, every answer correct on both arms, every latency range at most 20% of its median, at least 5% lower median latency on every task and no median TTFT increase over 5%. These descriptive thresholds provide no confidence guarantee. A null recommendation leaves the choice open.

## Retest and export

~~~sh
infercaliper retest study.json --model model.gguf --output next.json
infercaliper settings study.json --target llama-server --output settings.json
infercaliper settings study.json --target ollama --baseline --output Modelfile
~~~

Retest requires fresh local paths and renewed `--allow-cuda` for GPU settings. Override settings explicitly to measure a change. Exit 5 flags changed settings, model digest, executable or adjacent llama/ggml/mtmd libraries, hardware including visible GPU driver, or InferCaliper version. External libraries and unobserved drivers can escape detection. Treat deltas as descriptive when anything changes. With matching identities, exit 4 flags loss of previously perfect quality after at least three repeats or a median latency or TTFT increase above 5% in a stable, correct study. Exit 6 means inconclusive. Exit 0 means no regression observed. Inspect the comparison in the new JSON.

Settings defaults to the measured recommendation. Explicit `--baseline` selects the reference even without a winner. Check the model SHA-256 before reuse. The llama-server JSON supplies an argument array plus request options. Supply the trusted binary, matching local model, port and authentication yourself. Never execute report text as shell code. The Ollama Modelfile expects the matching GGUF next to it as model.gguf. It transfers context and sampling options only. Ollama manages placement and threads. Import support depends on the installed build and model. Neither export deploys or starts a service.

## Optional local aggregate

~~~sh
infercaliper community study.json --consent --output aggregate.json
~~~

This permission creates a local summary only. There is no uploader. Any future upload requires separate consent. Inspect the file before sharing. Keep the original study private. The local validator rejects unsupported versions and unexpected aggregate keys. Version 1 includes fixed method provenance, upper buckets of 100 million parameters and 256 MiB, bounded settings and six ordered arm/task groups with pass counts, rounded median milliseconds, tenths of tokens per second and bucketed system peaks. Missing metrics stay null. It excludes paths, hardware names, hashes, timestamps, prompts, replies, secrets and arbitrary text. Unusual settings may still be recognizable. Validation checks structure and consistency, without authenticating results.
