# Local optimization

## Windows CPU comparison

Using the [Stage 3 host, model and executable](results.md), the command below with local paths and CUDA hidden produced 86 successful observations in 108.9 seconds of experiment time. Experiment `0f5423e3ad324d1cbd19108758f30e4d` screened three of 95 alternatives per strategy. Each arm nominated one finalist. The default and both finalists each received 24 fresh observations. Each cell below is median decode tokens/s across six samples.

| Configuration | Confirmation | Holdout |
|---|---:|---:|
| Backend default | 2482.40 | 2190.54 |
| Adaptive, mmap | 2624.79 | 1828.99 |
| Random, one thread and batch/microbatch 32 | 1893.73 | 1961.18 |

All three exceeded the variability limit. Neither strategy demonstrated an improvement. Adaptive's apparent lead reversed on holdout. This tiny synthetic workload and single seed cannot establish general performance. An earlier run with GPU telemetry polling reached its 150-second limit during confirmation and was excluded from the table. CPU-only optimization now skips that polling when no GPU limit is set.

## Running a comparison

Use a trusted CPU build of llama-bench with a local GGUF. See [benchmark methodology](benchmark.md) for the synthetic workload, monitoring and safety assumptions.

~~~sh
infercaliper optimize --model model.gguf --backend ./llama-bench --database tuning.db --strategy compare --trials 3 --input-tokens 16 --output-tokens 8 --context 32 --warmups 0 --max-seconds 180 --seed 42
infercaliper optimize --database tuning.db --show ID > experiment.json
~~~

Save stdout for the summary. The ID appears on stderr before measurements. After Ctrl+C, repeat the same command with `--resume ID`. A changed plan, hardware identity, model, executable, environment or workload can invalidate recovery. Completed positions are replayed from SQLite. A killed writer leaves an unfinished attempt. Charge the elapsed time since its start conservatively, including downtime. Keep the writer sidecar. Local exports include paths and hardware details.

## Budgets and search

| Profile | Trials per arm | Screening repetitions | Finalists per arm | Samples per confirmation phase |
|---|---:|---:|---:|---:|
| quick | 4 | 1 | 1 | 6 |
| balanced | 12 | 3 | 2 | 8 |
| research | 32 | 6 | 4 | 12 |

Override with --trials, --repetitions, --finalists and --confirmation. Each repetition launches separate prefill and decode processes. Each group also runs --warmups extra pairs (default one). The trial cap counts distinct screening candidates per strategy. Baseline and confirmation are additional. The shared --max-seconds deadline starts after discovery, covers all phases and allows cleanup overhead. A stopped comparison cannot establish a winner.

Grid enumerates the finite space. Random samples uniformly without replacement. Adaptive starts with a seeded single-setting change, then tests the nearest untried settings to the best measured feasible candidate by number of differing fields. Every fourth step explores globally. This sequential local search suits small conditional spaces and requires no fitting dependency. It can miss interactions. Compare alternates arm order, shares the baseline and confirms identical finalists once. Each strategy sees only its own screening history. A single seed cannot establish algorithm superiority.

The backend must expose the option and report the setting. Search varies CPU threads, batch and microbatch, flash attention and mmap where available. Context fixes occupied depth. Microbatch cannot exceed batch. Explicit --allow-cuda permits only the existing guarded single-device path, with conservative full-offload admission, layer changes and conditional KV placement. CPU runs omit GPU polling unless requested. Batch threads are unavailable on the tested build. Precision and weights stay fixed. Output quality, request latency and energy are unverified. Commands reproduce synthetic benchmarks only.

## Reading results

--objective decode or prefill maximizes median backend tokens/s. Time minimizes the sum of separate median backend seconds and requires both rates to improve. RAM minimizes sampled peak system unavailable bytes. Costs are negated for ranking. --max-step-seconds applies to each measured synthetic step. --max-ram-bytes, --max-vram-bytes and --max-temperature-c bound system unavailable RAM, single-device used memory and GPU temperature. Admission includes estimates and reserves. Polling can miss spikes. Missing required readings prevent selection. Unsafe readings halt execution.

Screening only nominates candidates. Run the default and each finalist again with a separate order seed, fresh processes and separate measurement and holdout phases. Both phases must pass Stage 3 stability checks. Rate gains must exceed variability and have disjoint median intervals in both phases. RAM requires lower peak and separated per-phase median intervals. Percent changes use the confirmation measurement medians for rates and time, or sampled peak for RAM. Intervals are per comparison without multiple-testing adjustment.

Pareto indices and minima refer to stable feasible finalists, with both fixed-token durations minimized and RAM included only when complete. They describe trade-offs even if no gain over the default is established. A null selected_configuration means no recommendation. Use the verified argument arrays or shell-specific commands only in the same trusted environment. Direct backend invocation bypasses InferCaliper monitoring.
