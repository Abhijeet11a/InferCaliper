# Bounded CPU search evaluation

On 2026-12-29, four equal-budget searches on Windows x64 found **no confirmed improvement** over the default. Every repeated default control was unstable. Keep the default pending a better-controlled experiment.

## Protocol

The Intel Core i5-13420H host had 8 physical cores and 12 logical threads. CPU llama-bench 1.2.0-dev build 13792 (4ce0974e7) ran stories260K F32, 292,800 parameters. The model SHA-256 was `270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d` and executable SHA-256 was `c189e3710f81963c1de4678a4a8fa086f70a815c88a2162c1f528b3b2b590360`.

Run the following once per strategy, substituting grid, random, adaptive and hardware in that order. Use an empty local journal for a new study.

~~~sh
infercaliper optimize --model stories260K.gguf --backend ./llama-bench --database infercaliper-eval.db --strategy grid --trials 2 --input-tokens 16 --output-tokens 8 --warmups 0 --max-seconds 90
~~~

Each run screened the backend default and two alternatives with one prefill and one decode observation each. The quick profile used synthetic context 24, backend warmup enabled, no separate warmup rounds, seed 42, and decode throughput as the objective. Grid used the first two candidates in deterministic order. Random sampled without replacement. Adaptive started with a single override and then searched nearby. Hardware used the same adaptive rule after initializing threads to half the physical cores when supported. This is a small grid prefix and a single seed.

Each arm independently repeated the default and its top screening candidate with six observations per step for measurement and six for holdout, using seed 43. Each cell below gives measurement / holdout median decode tokens per second. Time covers the optimizer session after setup. Failures count subprocess attempts across screening and confirmation. All reported medians were checked against the journal and all 215 successful rates against backend nanoseconds.

| Strategy | Screening indices | Finalist overrides | Default | Finalist | Seconds | Failed attempts |
|---|---|---|---:|---:|---:|---:|
| Grid | 0, 1 | flash attention on | 2534.4 / 3615.0 | failed | 52.49 | 1/54 |
| Random | 34, 68 | batch 32, threads 1, microbatch 32 | 2435.8 / 2872.7 | 2857.2 / 2912.0 | 86.39 | 0/54 |
| Adaptive | 2, 25 | mmap, microbatch 32 | 2996.0 / 3170.4 | 1539.7 / 1731.7 | 88.14 | 0/54 |
| Hardware | 5, 3 | threads 4 | 2989.6 / 2382.7 | 4194.7 / 5207.7 | 82.25 | 0/54 |

The grid finalist had a backend exit code of 1 during confirmation. The cause was not established. The other three finalists were unstable. No strategy reached a confirmed improvement within two trials. A separate installed-wheel replay of the hardware manifest repeated indices 5 and 3 and completed 54 observations in 69.06 seconds. Its verdict was also inconclusive.

These searches ran serially on a shared development laptop with other local engineering work in progress. Background load, thermal state and execution order were uncontrolled. The same tiny workload was repeated on holdout. Differences in elapsed time and candidate medians cannot establish a ranking, performance on other models or application responsiveness. A larger study would need isolated runs, randomized arm order, more seeds and independent workloads.

## Stage 6 live CUDA verification

On 2026-12-29 the Windows wheel CLI ran a decode-only benchmark with stories260K and the b13792 CUDA build on one RTX 4050 Laptop GPU. The installed SDK replayed its exported manifest with renewed CUDA consent. Both used backend defaults, eight output tokens at depth zero, one measurement, one holdout, zero extra warmups and a 30-second experiment budget. A separate matching verbose probe confirmed 6/6 layers offloaded and a 0.99 MiB CUDA0 model buffer. The journal records CUDA and automatic placement. The layer count comes from the probe.

| Run | Phase | Backend ms | ms per token | Tokens/s | Process wall s | Peak device used MiB |
|---|---|---:|---:|---:|---:|---:|
| CLI | Measurement | 20.5978 | 2.5747 | 388.39 | 2.922 | 297 |
| CLI | Holdout | 4.3992 | 0.5499 | 1818.51 | 2.203 | 229 |
| SDK replay | Measurement | 7.9212 | 0.9902 | 1009.95 | 2.937 | 295 |
| SDK replay | Holdout | 30.6770 | 3.8346 | 260.78 | 4.406 | 295 |

An external watchdog polled every 150 ms during the probe and runs. It was set to cancel at 70 °C, below 2048 MiB free or on stale telemetry, in addition to the runner's existing resource checks. The observed range was 30–39 °C with at least 5844 MiB free of 6141 MiB. Device totals include unrelated allocations and sampled peaks can miss spikes. Synthetic step time excludes application latency.

All four durations, per-token times and rates reconciled with raw backend nanoseconds and reported rates. CLI and SDK reports, exports and comparison agreed. The two manifests matched. The regression check returned 6 (inconclusive). The direction reversed between phases and one sample per phase cannot establish an improvement or regression.

## Linux verification on Docker Desktop

On 2026-12-29 the Stage 6 checkout built and installed a wheel offline in a fresh virtual environment on Debian trixie, Linux x86_64, Python 3.11.18. Docker Engine 29.10.2 ran the official Python slim image as UID 65534 with no network, no additional capabilities, a read-only root and input mount, two CPUs, 1536 MiB RAM and a 480 MiB temporary filesystem. The image digest was `sha256:460ebf263e489b10d56154d7e3f4380623a3dbbb28c1c71d49a0a9766864801d`. The slim image needed Debian libgomp1 14.2.0-19, extracted into temporary storage. The verified b13792 Ubuntu x64 archive SHA-256 was `7529fb6e7737c5cabea88703ca02d604482d3557c81c079ae6a5c9054fac32b5`. The llama-bench executable SHA-256 was `64811efd5028cc7929dca66a3e56fd03fa42462bc92a4fd1f3ba1cc265a7e612`.

The installed CLI benchmarked stories260K on CPU. The installed SDK replayed the JSON manifest into a distinct experiment. Each run recorded one eight-token decode measurement and one holdout. The four journal rates were checked against backend nanoseconds and reported rates. Each CLI export of the replay matched its SDK equivalent byte for byte across JSON, manifest, CSV, Markdown, YAML and HTML. The CLI comparison matched the SDK and returned exit 6. These small samples verify execution only.

| Run | Measurement ns | Measurement tokens/s | Holdout ns | Holdout tokens/s |
|---|---:|---:|---:|---:|
| CLI | 2156646 | 3709.464 | 2848453 | 2808.542 |
| SDK replay | 6020520 | 1328.789 | 15407643 | 519.223 |

All 19 focused tests passed. Initially 92 of 94 remaining tests passed. Without an init process, both process-tree checks still saw child PIDs after cancellation or timeout. With Docker `--init` all 94 passed, including both cleanup checks. Use an init process that reaps orphaned children when testing in a container. No application code changed. This run covers Linux CPU execution inside Docker Desktop. It does not establish native-host or Linux GPU behavior.

## Reproduce the Stage 6 checks on Linux

Run from this checkout in Bash on Linux with Python 3.11+, a trusted CPU-only b13792 llama-bench, the small GGUF above and an offline wheelhouse containing setuptools 68+, the runtime dependencies and pytest. Set WHEELHOUSE, MODEL and BACKEND to their absolute paths. The temporary directory retains the wheel, journal and reports for inspection.

~~~bash
set -eu
: "${WHEELHOUSE:?}" "${MODEL:?}" "${BACKEND:?}"
export PIP_NO_INDEX=1 PIP_FIND_LINKS="$WHEELHOUSE"
work=$(mktemp -d)
python3 -m venv "$work/venv"
source "$work/venv/bin/activate"
python -m pip wheel --no-deps --wheel-dir "$work" .
python -m pip install "$work"/infercaliper-*.whl pytest
python -m pip check
infercaliper --version
python -m pytest -q tests/test_sdk.py tests/test_records.py tests/test_reporting.py
cd "$work"
infercaliper benchmark "$MODEL" --backend "$BACKEND" --database runs.db \
  --input-tokens 0 --output-tokens 8 --warmups 0 --repetitions 1 --holdouts 1 \
  --max-seconds 30 --json > original.json
infercaliper export latest --database runs.db --format manifest --output infercaliper-run.json
python - "$MODEL" "$BACKEND" <<'PY'
import json, subprocess, sys
from pathlib import Path
from infercaliper import Client

client = Client("runs.db")
original = json.loads(Path("original.json").read_text())
assert original["status"] == "complete"
first = original["id"]
manifest = Path("infercaliper-run.json")
assert client.export(first, "manifest").encode() == manifest.read_bytes()
replay = client.reproduce(manifest, model=sys.argv[1], backend=sys.argv[2])
second = replay["id"]
assert second != first and replay["status"] == "complete"
for fmt in ("json", "manifest", "csv", "markdown", "yaml", "html"):
    target = Path("infercaliper-report." + fmt)
    subprocess.run(["infercaliper", "export", second, "--database", "runs.db",
                    "--format", fmt, "--output", str(target)], check=True)
    assert target.read_bytes() == client.export(second, fmt).encode()
check = subprocess.run(["infercaliper", "compare", first, second, "--database",
                        "runs.db", "--check", "--json"], capture_output=True, check=False)
assert check.returncode == 6
assert json.loads(check.stdout) == client.compare(first, second)
print("Verified replay and inconclusive comparison in", Path.cwd())
PY
~~~
