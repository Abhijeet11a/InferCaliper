# InferCaliper CPU baseline verification

On 2026-12-29, a Windows x64 host with an Intel Core i5-13420H ran llama-bench 1.2.0-dev build 13792 (4ce0974e7) with the tiny stories260K.gguf F32 model (292,800 stored parameters). Model SHA-256 was `270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d`. The executable SHA-256 was `c189e3710f81963c1de4678a4a8fa086f70a815c88a2162c1f528b3b2b590360`. These measurements predate the package rename.

The [example workload](benchmark.md) used synthetic prefill of 16 tokens at depth 8 and decode of 8 tokens at depth 24. Each run used a single warmup round and six rounds each for measurement and confirmation, order seed 42, backend warmup enabled and a 180-second limit. The CPU-only backend selected eight threads, batch 2048 and microbatch 512. No accelerators were listed.

Each cell gives median / median absolute deviation in tokens per second. Warmups are excluded. All outliers are retained.

| Run | Prefill | Decode | Holdout prefill | Holdout decode | Successful attempts |
|---|---:|---:|---:|---:|---:|
| First | 14395.268 / 5911.426 | 2445.675 / 436.112 | 17670.834 / 8556.630 | 1049.300 / 264.873 | 26/26 |
| Resumed | 12998.656 / 2847.040 | 1269.919 / 365.600 | 10593.483 / 2491.163 | 1534.494 / 415.584 | 26/27 |
| Fresh repeat | 14912.265 / 3929.765 | 2136.028 / 573.148 | 9270.386 / 1942.905 | 2941.038 / 158.653 | 26/26 |

The second experiment encountered a storage error while an external reader held a transaction. After the reader closed, resume preserved the interruption and completed the schedule. The first and last runs were uninterrupted. Verification checked token counts and depths, recomputed throughput from nanoseconds and reconciled medians and deviations for all 78 successful observations. SQLite integrity and foreign key checks passed.

All three runs were unstable. This exercise verifies execution and recovery. It cannot establish application latency, speed improvements, GPU performance or representative throughput for larger models. Raw device telemetry, databases, binaries and weights stay local.
