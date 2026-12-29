# InferCaliper terminal guide

## First CPU run

[Install the CLI](installation.md) with pipx or activate your pip environment. Use an unsplit local GGUF and a trusted CPU build of llama-bench. Keep its libraries beside it. Replace the two example paths below. On Windows use the executable name `llama-bench.exe`. Quote paths with spaces. Avoid commas in model paths.

~~~sh
infercaliper --version
infercaliper --help
infercaliper doctor
infercaliper scan
infercaliper models inspect "model.gguf"
infercaliper backends list
infercaliper backends inspect --backend "./llama-bench"
infercaliper smoke "model.gguf" --backend "./llama-bench"
infercaliper benchmark "model.gguf" --backend "./llama-bench" --cpu-reference
infercaliper optimize --model "model.gguf" --backend "./llama-bench" --profile quick --dry-run
infercaliper optimize --model "model.gguf" --backend "./llama-bench" --profile quick
infercaliper report latest
~~~

Doctor and backends list only check discovery. Backend inspection and inference execute the selected binary with your privileges. The smoke command generates eight tokens. Benchmark measures synthetic prefill and decode. Quick optimization screens up to four alternatives, then checks the default and a finalist independently. The default budget is 300 seconds excluding setup. For larger models review the [benchmark](benchmark.md) and [optimization](optimization.md) guides before running. When the verdict is inconclusive, keep the default. No application latency or output quality is measured.

The original `hardware`, `inspect`, `backend`, `python -m infercaliper.benchmark` and optimizer `--show` and `--resume` interfaces remain available.

## Follow a run

Run `infercaliper dashboard` in another terminal using the same journal. Open a specific experiment with `infercaliper dashboard latest`. Use arrows or **j/k** to select and scroll, **Enter** for details, **Esc** to go back, **?** for help, **p** to freeze or resume the display and **q** to exit. The dashboard never stops the owner process. It shows current host CPU and free RAM and labels recorded GPU observations. Missing readings stay unknown. Times are synthetic backend step durations. Only confirmed improvements produce a selected configuration.

Use **Ctrl+C** in the foreground runner to cancel. On Windows with live progress, **q** also cancels and **p** pauses display updates. The experiment clock keeps running. For a longer pause cancel and resume the run. A hard termination can leave the journal marked running. Resume only after the previous writer exits.

## Manage experiments

Replace ID and OTHER with full IDs from the list. `latest` selects the most recently created experiment. Pass `--database PATH` on a leaf command to choose a specific journal.

~~~sh
infercaliper experiments list
infercaliper experiments show ID --json
infercaliper compare ID OTHER
infercaliper resume ID --model "model.gguf" --backend "./llama-bench"
infercaliper export ID --output run.json
infercaliper export ID --format csv --output attempts.csv
infercaliper reproduce run.json --model "model.gguf" --backend "./llama-bench"
~~~

Resume reuses completed positions and enforces the original compatibility checks. Reproduce accepts an ID or a JSON export up to 32 MiB and creates a new run using saved settings. It checks model and backend SHA-256, ignores embedded commands and requires renewed `--allow-cuda` permission for CUDA runs. Review trusted inputs with `--dry-run` first. The current hardware can change the available search space and measurements. Compare lists mismatches and applies the existing rate test only to compatible benchmarks. Optimizations are displayed side by side. Both resume and reproduce are also under `experiments`.

Exports refuse existing destinations. Omit `--output` to stream the chosen format. See [research exports and CI checks](research.md) for manifest, YAML, Markdown, HTML and regression options. JSON includes hardware identity, file digests, settings, summaries and selected sample fields. CSV includes attempt measurements. Neither includes raw backend output or local command lines. Review exports before sharing. The full local record from `experiments show --json` can include private paths.

## Configuration and automation

Use `infercaliper config` to see effective paths and `infercaliper --config settings.toml config validate` to check TOML. Example file

~~~toml
data_dir = "local results"
log_level = "WARNING"
~~~

Relative TOML directories resolve beside the file. `--output-dir DIR` overrides the journal directory for this invocation. Explicit `--database` takes precedence. Export destinations use the path you give.

- Terminal output defaults to readable text. Redirection defaults to JSON. Force either with `--human` or `--json`. Help, version and completion print text. When combining `--json` with CSV, Markdown, HTML or YAML export, use `--output` for the document. Stdout then contains a JSON receipt with `id`, `format` and `output`.
- `--non-interactive` disables live views. Dashboard then returns a list or a single report. For scripts use `--json --non-interactive --quiet`. Use `--verbose` for diagnostic logging to stderr. `--no-color` or `NO_COLOR` disables dashboard colors.
- `--dry-run` previews arguments without launching the backend or writing files. New plans validate workload settings only. Saved plans also read the source and verify file digests.
- Exit codes are 0 for success, 1 for local data or I/O errors, 2 for usage or configuration, 3 for backend failure or stopped trials and 130 for handled cancellation. A completed inconclusive search succeeds.

For a regression gate, run `infercaliper compare ID OTHER --check --threshold-pct 5 --json` with the reference ID first. Check the exit code before consuming stdout. A completed comparison returns 0 for within threshold, 4 for regression, 5 for incompatible runs and 6 for inconclusive evidence. Without `--check` a successfully produced comparison returns 0 regardless of verdict. Keep stderr separate from the JSON stream. See [decision rules](research.md#reading-evidence).

Generate completion scripts with `infercaliper completion powershell`, `infercaliper completion bash` or `infercaliper completion zsh`. Review the generated text and load it in the matching shell. For example, in Bash use `source <(infercaliper completion bash)`. Command Prompt supports the CLI without shell completion.

## Implementation and verification

Stage 5 keeps argparse and uses a standard-library terminal viewer with psutil. This keeps the existing installation dependencies and isolates dashboard rendering from the runner. Keyboard events redraw the view, with automatic refresh at most once per second. Foreground progress uses a separate read-only monitor. Headless runs skip it. See [Stage 5 checks](stage5.md) for evidence and limitations.
