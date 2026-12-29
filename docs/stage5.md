# Stage 5 · Professional CLI and interactive terminal

Windows AMD64, Python 3.11.9, based on Stage 4 commit `5d88f26`. This remains a development build.

[Terminal guide](terminal.md) covers setup, commands, keyboard controls, safety and output contracts. The CLI routes to the same diagnostics, benchmark and optimization services. The standalone benchmark and experiment schema are unchanged. A shared read-only SQLite reader powers records and the dashboard. Completion scripts follow the parser command tree. Saved settings flow through workload and plan validation before a run. Only user-selected local binaries are executed.

## Verification on Windows

- Installed the project from source into an isolated virtual environment using cached build and runtime wheels. A long sandbox temporary path broke the initial wheel build. A shorter project-local temporary directory resolved it. `python -m pip check` found no broken requirements.
- Ran `ruff format --check src tests`, `ruff check src tests`, `mypy src tests` and `python -m pytest -q --tb=short` with the development environment on PATH. All passed, including 98 tests and the 19-test terminal subset. New coverage lives in test_terminal.py, test_dashboard.py and test_records.py.
- Exercised every command family from the guide through the installed executable, including redirected JSON, a Unicode journal directory with spaces, JSON and CSV exports, dashboard snapshots and a live Windows terminal. Checked Command Prompt with JSON doctor. Bash and PowerShell suggested show for the experiments subcommand. Zsh was unavailable locally.
- Used the previously verified CPU build 13792 and stories260K.gguf with CUDA hidden. Smoke generated eight tokens. A CPU reference with 16 input tokens, eight output tokens, no extra warmups, one repetition and one holdout completed four attempts. Reproducing the JSON export completed four new attempts. Compare found compatible settings.
- Ran `infercaliper optimize --model model.gguf --backend llama-bench.exe --trials 1 --warmups 0 --input-tokens 16 --output-tokens 8 --max-seconds 100` with the local paths substituted. All 52 observations succeeded. The verdict was inconclusive. Verified the exported optimization plan with reproduce and `--dry-run`. No general speedup or quality claim.
- Windows foreground **q** cancelled a live benchmark with exit 130. Resume completed all ten unique scheduled positions. The terminal harness forcibly ended a separate Ctrl+C session before graceful finalization. Resume recovered all twelve positions. Each retained one interrupted attempt. All three test journals passed SQLite integrity and foreign-key checks. No llama-bench process remained.
- Measured cached dashboard rendering against an existing 86-attempt optimizer record using five batches of 300 frames. Median per frame was 0.262 ms at 80×24 and 0.087 ms at 31×11. A separate refresh plus render check at 80×24 took 6.41 ms cached and 14.74 ms opening a fresh view, median over five batches of ten. The viewer refreshes once per second and on key events. Timings exclude terminal I/O.

- Four additional short CPU runs used two eight-token decode samples each. With dashboard refresh off, on, on and off, elapsed times from the experiment start notification to exit were 5.625, 5.016, 4.203 and 4.828 seconds. A separate process read the active journal and rendered five frames per monitored run, spending 123 and 61 ms respectively, excluding terminal writes. The samples were too variable to establish a slowdown or speedup. Use headless mode for sensitive measurements.

## Bounded CUDA verification

Verified the Windows x64 CUDA 12.4 build and runtime archives against the SHA-256 digests from the [official b13792 release](https://github.com/ggml-org/llama.cpp/releases/tag/b13792). Used the same stories260K.gguf and an RTX 4050 Laptop GPU, compute capability 8.9, driver 610.91. No driver or system changes.

The installed `infercaliper smoke` command with `--gpu-layers 1 --timeout 20` completed eight generated tokens on one thread. A matching verbose llama-bench invocation confirmed CUDA0, one of six layers offloaded (the output layer), and a 0.13 MiB CUDA0 model buffer. This verifies offload for that invocation. It does not establish a peak VRAM value or a speed advantage.

An initial monitor cancelled when utilization returned an unknown reading, also observed at idle. For the successful runs an independent monitor sampled temperature, free memory and power at a requested 150 ms interval, with cancellation on invalid or stale telemetry, temperature reaching 70 °C or free memory below 2 GiB. Smoke started at 33 °C with 5,920 MiB free. Across 38 smoke and seven verbose readings, temperatures were 31–34 °C and free memory stayed at or above 5,844 MiB.

The benchmark originally treated the build's appended CUDA initialization messages as an unknown device listing. The parser now accepts the observed single-device suffix and rejects additional devices and unexpected messages. After reinstalling, `infercaliper benchmark` with `--allow-cuda --input-tokens 0 --output-tokens 8 --warmups 0 --repetitions 1 --holdouts 1 --max-seconds 30` completed both samples. The journal recorded CUDA0, backend-default layer policy and seven in-run GPU samples at 32–33 °C. No sustained GPU test or GPU optimization was performed.

## Platform coverage

The only local WSL distribution was Docker Desktop's internal environment. [Terminal checks](../.github/workflows/terminal.yml) exercises the installed package, regression suite, Bash and Zsh tab completion and dashboard keys on Ubuntu. Check the workflow result for the specific commit. These checks do not run Linux inference. Graceful Windows Ctrl+C through this harness and a full second optimizer search from export remain unverified.
