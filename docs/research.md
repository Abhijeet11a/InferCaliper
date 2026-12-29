# Research workflow

Start with two completed local benchmark IDs from `infercaliper experiments list`. Pin both IDs for CI. The comparison reads one local journal. Add `--database FILE` to each command for a nondefault journal. Use your own machine or a self-hosted runner with controlled background load and a fixed power policy.

~~~sh
infercaliper compare REFERENCE CURRENT --threshold-pct 5 --check --json
infercaliper export latest --format manifest --output infercaliper-run.json
infercaliper reproduce infercaliper-run.json --model model.gguf --backend ./llama-bench
infercaliper export latest --format html --output infercaliper-report.html
infercaliper export latest --format markdown --output infercaliper-report.md
infercaliper export latest --format yaml --output infercaliper-config.yaml
infercaliper export latest --format csv --output infercaliper-samples.csv
infercaliper export latest --format json --output infercaliper-results.json
~~~

Use new filenames. Without an output file, export writes to stdout. HTML contains inline SVG, keyboard-accessible data pairs and no script or external resources. Markdown contains the evidence tables. JSON adds the summary and per-attempt observations to the configuration. CSV has one row per attempt, including failed and warmup rows, with settings encoded as JSON overrides. Blank metrics are unavailable. YAML is a YAML 1.2 document with flow-style JSON configuration. Use JSON for replay. Inspect artifacts before sharing because hardware identifiers, model hashes and build metadata are deliberate research fields. Keep the journal, local command output and raw SDK snapshots private.

## Reading evidence

Rates are synthetic prefill and decode tokens per second. Use successful measurement and holdout observations separately. Step duration measures backend execution. Application latency, generated text quality and energy efficiency cannot be inferred. Memory is sampled system-wide and may include other processes. GPU layer plots require recorded layer counts. Missing data produces no point. The Pareto plot projects the eligible nondominated set onto two step times, even when memory is a third axis. Negative optimizer scores for minimized objectives are displayed as positive costs.

Compatibility requires the same recorded method, package, Python, OS, hardware fingerprint and driver, model and executable identity, backend capabilities, device permissions, reference, workload including cache mode and order seed, search plan and resolved space. Completed runs also require identical reported defaults. Differences suppress rate comparisons. Changing the binary requires establishing a new reference. Results from searches are descriptive side by side because selected configurations can differ. Only like-for-like benchmark runs receive regression decisions.

For each requested step, both runs must be complete and stable with finite median intervals in measurement and holdout. The Stage 3 sign-test intervals need at least six observations per group. For a regression, the existing slower-direction test must pass in both phases, including separation beyond the larger sample SD. In each phase the current upper median bound must fall at least the configured percentage below the reference lower bound. A within-threshold decision requires even the current lower bound to imply less than that drop against the reference upper bound in both phases. Remaining cases are inconclusive. These are conservative screening rules using individual 95% intervals, without a joint confidence guarantee or correction for repeated searches. Holdout repeats the same synthetic workload and cannot establish generalization across tasks.

The default threshold is 5%, with finite values from 0 inclusive to 100 exclusive. With `--check`, any confirmed regression returns 4, incompatible runs return 5, insufficient or conflicting evidence returns 6 and all requested steps within threshold return 0. Ordinary comparison returns 0 for a successfully produced comparison. Separate setup and execution failures retain existing error codes. See the [Python API](sdk.md) for the same checks.

## Replay and reuse

A version 1 manifest records the workload, methodology, identities, strategy, seed, limits and budget. Reproduction requires matching SHA-256 digests of both explicitly selected local files and fresh CUDA consent when applicable. Use trusted files. The runner ignores embedded commands. A completed optimizer export additionally freezes screening indices per arm. The runner regenerates candidates locally, verifies the space digest and validates the indices before screening. It reranks finalists and remeasures the control. This replay is marked in the new plan and differs from a fresh adaptive search. A journal ID or older manifest without a frozen order reruns the strategy, which can follow a different path. Resume alone reuses already measured positions after compatibility checks. No measurements from a previous experiment are credited to a new one.

Thermals, background activity, dynamic libraries and live memory conditions can change even when recorded identities match. Reproducibility covers the configuration and protocol. See the [CPU evaluation](../research/stage6.md) for an example with no supported winner.
