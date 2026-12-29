# InferCaliper Stage 3 local baselines

Use the editable checkout and trusted local runtime described in [setup](../README.md). Verify the Stage 2 CPU smoke trial first. [Windows CPU evidence](results.md) covers a tiny model with unstable throughput.

~~~powershell
python -m infercaliper.benchmark --help
python -m infercaliper.benchmark model.gguf --backend ./llama-bench.exe --database baseline.db --profile custom --input-tokens 16 --output-tokens 8 --context 32 --warmups 1 --repetitions 6 --holdouts 6 --seed 42 --max-seconds 180
python -m infercaliper.benchmark --database baseline.db --show ID
~~~

The ID prints to stderr before trials. Stdout contains JSON. Repeat the original command with `--resume ID` after cancellation or a crash. Inspect the cause of a failed or infeasible baseline before starting a new experiment. Exit codes are 0 for completion, 1 for storage or general errors, 2 for invalid requests, 3 for backend failures or infeasibility and 130 for interruption. Without a database argument, InferCaliper uses experiments.db in the configured data directory.

## Workloads

| Profile | Input tokens | Output tokens |
|---|---:|---:|
| chat | 128 | 64 |
| coding | 768 | 256 |
| long-context | 7936 | 256 |
| summarization | 3072 | 256 |
| batch | 1024 | 128 |
| prefill | 2048 | 16 |
| decode | 16 | 512 |
| custom | required | required |

Token overrides are exact. Zero omits one phase. Context defaults to their sum. Extra context is occupied by synthetic history. In the example, prefill times 16 tokens after 8 history tokens. Decode independently times 8 tokens after a depth of 24. Each uses a new process. Check raw n_prompt, n_gen and n_depth against this plan. The backend controls internal padding. These are synthetic token operations. Batch models serial throughput. Concurrency above one, text replay, sampler settings and token seeds are rejected.

Each round shuffles the two phases using the order seed. Extra warmup rounds are stored separately. The default backend-warmup policy retains llama-bench's internal warmup on every invocation. fresh-process requests --no-warmup. Neither policy flushes OS caches. The monotonic duration budget covers trial execution including checks, excluding setup. Cleanup and telemetry may overrun it. Resume deducts recorded elapsed time. Time lost in a hard crash is unknown.

## Admission and evidence

The default leaves tuning flags untouched and records the configuration returned by llama-bench. It requires a confirmed CPU-only listing or explicit --allow-cuda with a single unmapped CUDA0. The latter budgets a full offload and uses the Stage 2 GPU lock and [safety thresholds](../ARCHITECTURE.md#stage-2-runtime). Use --cpu-reference to request a separately labelled alternative with device none and zero GPU layers. Unsupported required flags stop the run. No automatic fallback or speedup claim.

Follow the [upstream timing and depth implementation](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/llama-bench.cpp). Divide samples_ns by 1e9 for backend seconds and divide timed tokens by seconds for throughput. Cross-check samples_ts. Decode seconds per output token is an average. Process wall time includes launch and cleanup. Application TTFT, request latency, kernel timings, load and initialization breakdowns and energy remain null.

System samples include before and after readings for background activity. Observed peaks use only periodic samples during the subprocess, which may miss short trials and spikes. RAM is total minus available. GPU readings are device-wide, including unrelated activity. Memory fields are bytes, temperature °C, utilization percent, clock MHz and power watts. Sampling can affect timing.

Measurement and holdout summaries remain separate. Each reports median, MAD, sample standard deviation, nearest-rank p95/p99 and a conservative 95% sign-test median interval assuming independent observations. Fewer than six samples give no finite interval. Modified absolute z scores above 3.5 flag outliers from three observations onward. With zero MAD, any deviation is flagged. Indices refer to the ordered attempt IDs. All observations remain stored.

Throughput SD above 10% of the median or holdout drift above 10% flags instability. This is a screening heuristic. Fewer than three samples per phase or interrupted attempts prevent a stable verdict. Failure rate includes interrupted, failed and refused attempts across all rounds. The comparison helper requires compatible environments and cache policies, stable complete runs, disjoint intervals and a difference exceeding both SDs in the same direction in both phases.

SQLite v1 stores immutable inputs, UTC timestamps and individual attempt outcomes. Keep the adjacent writer database in place for mutual exclusion. Resume checks model and executable digests, detected hardware and driver, software versions, settings and workload. Volatile readings stay in observations. Reported configuration changes stop the run. Linked library changes and background interference may escape detection. Search space is empty and selection is null at Stage 3.
