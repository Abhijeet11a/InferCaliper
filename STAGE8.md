# Stage 8 candidate review

**Hold public release.** The integrated revision
`7c4bc3c124d44c18b0172068e3c774fd94d87519` includes the Stage 6 research
and both Stage 7 commits. The Stage 8 changes address its Windows executable discovery issue.
Require successful hosted checks on the new revision before lifting any gate.

## Evidence from 29 December 2026

| Check | Integrated revision | Stage 8 changes |
| --- | --- | --- |
| Installed wheel, Windows Python 3.11.9 | 112 passed, cancellation timed out | 115 passed in 73.27 s |
| Installed wheel, Linux Python 3.11 slim trixie, Docker with init and no network | 113 passed in 21.30 s | 115 passed in 20.27 s |
| Windows pip and pipx, each with wheel and sdist | 4 passed | 4 passed before the last two test-only edits |
| Strict Twine checks, package inventory, license files and private classifier | Passed | Passed, including final rebuild |
| Documentation and site | 55 relative Markdown targets and 16 site links/assets resolved | Same |

After the suite run, the discovery fixture was expanded to cover both
programs with absolute-only and mixed PATH values. All 12 configuration
tests passed on Windows. No runtime code changed after the full runs.

The verification rebuild used the local build environment without isolation.
Every extracted wheel member matched the installed patched wheel. The
rebuilt sdist includes the updated process and VRAM tests and predates
the final discovery fixture expansion. It did not get
another four-install run. Ruff lint and format checks passed on 40 files,
and strict mypy passed on 25 source files.

### What changed

* On Windows Python 3.11, automatic executable lookup could select a program
  in the working directory. A scan can invoke nvidia-smi even with an explicit
  benchmark backend. An inert file reproduced unsafe discovery. The shared
  resolver now checks only absolute PATH entries, using literal .exe names on
  Windows. Explicit backend paths still work. Use trusted PATH directories
  and binaries. Child processes inherit the environment, including any secrets.
* Two of three focused Windows runs failed before the test children could
  write their PID marker. The Windows fixture now allows eight seconds for
  the supervised process tree. Both cancellation and timeout still require
  child cleanup. Two more focused runs passed. Product timeouts are unchanged.
* The new simulated GPU test accepts the exact reserve and rejects one byte
  less. Existing tests cover 80 °C, interrupted transactions, resume, invalid
  inputs, dashboard selection, help, resizing, pause and refresh.

The installed CLI refused an existing export destination reached through
a parent directory component and rejected a path-like experiment ID. The
original file survived and the next report succeeded. Explicit destination
paths remain user-controlled. A synthetic token and local path markers were
absent from six CPU exports. A selected pattern scan of 103 archive and site
files per build found no matching private paths or credential patterns.
These checks cannot exclude every secret or network action by a supplied backend.

### Live checks on the patched Windows wheel

Only one distinct small model was available, stories260K F32, SHA-256
`270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d`.
Both backends used build 13792. Each observation generated eight tokens
at depth zero. Times below are backend sample times, excluding startup.

| Backend | Measurement (ms) | Holdout (ms) |
| --- | --- | --- |
| CPU | 25.9216, 10.8687 | 39.0704 |
| CUDA CLI | 5.6639 | 5.0844 |
| CUDA SDK replay | 3.4446 | 4.1580 |

The RAM guard rejected the first CPU attempt. A fresh run completed after
memory became available. The CPU build reported automatic placement (-1),
CPU only and no GPU information. Recalculation gave 522.34 tokens/s median,
213.72 MAD and 204.76 holdout. SQLite integrity and foreign keys passed.
The matching verbose CUDA probe confirmed 6/6 layers on the RTX 4050.
Readings across checks were 31–42 °C with at least 5844 MiB free. An
external watchdog sampled every 150 ms and cancelled on stale telemetry,
70 °C or less than 2048 MiB free. CPU package temperature was unavailable.

All seven rates matched raw nanoseconds. CUDA CLI and SDK reports and JSON
exports matched structurally. CSV, YAML, HTML, Markdown and manifest exports
matched byte for byte. Comparison returned 6, inconclusive. These samples
do not support a performance recommendation. See [the existing study](research/stage6.md)
for the earlier four search configurations and the unresolved grid failure.

## Reproduction

Use a fresh checkout with the Stage 8 changes and an activated dedicated
environment. Follow [the candidate procedure](RELEASE.md) for build,
installation checks and site generation. Then run these commands from the
root with the built wheel installed and test dependencies available.

~~~sh
python -m pip check
python -m pytest -q tests --tb=short
python -m mypy src
ruff check src tests scripts examples
ruff format --check src tests scripts examples
docker run --rm --init --network none --pull never --cpus 2 --memory 1g \
  -v "$PWD/dist:/dist:ro" -v "$PWD/tests:/tests:ro" -v "$WHEELHOUSE:/wheels:ro" \
  python:3.11-slim-trixie sh -ec 'cd /tmp && pip install --no-index --find-links=/wheels /dist/*.whl pytest && pip check && cp -r /tests . && python -m pytest -q tests'
~~~

Use an existing Linux wheelhouse with pytest and runtime dependencies.
For live runs use fresh journals, trusted local paths and active thermal
and memory monitoring. Stop on abnormal readings or loss of monitoring.

~~~sh
infercaliper benchmark "$MODEL" --backend "$CPU" --database cpu.db --input-tokens 0 --output-tokens 8 --repetitions 2 --warmups 0 --holdouts 1 --max-seconds 30 --json
infercaliper benchmark "$MODEL" --backend "$CUDA" --database gpu.db --allow-cuda --input-tokens 0 --output-tokens 8 --repetitions 1 --warmups 0 --holdouts 1 --max-seconds 30 --json
infercaliper export latest --database gpu.db --format manifest --output replay.json
python -c 'from infercaliper import Client; from pathlib import Path; import sys; print(Client(Path("gpu.db")).reproduce(Path("replay.json"),model=Path(sys.argv[1]),backend=Path(sys.argv[2]),allow_cuda=True)["status"])' "$MODEL" "$CUDA"
~~~

## Browser, dependency and CI review

Offline Edge rendered both pages at 320, 360, 390, 580, 581, 650, 651,
930, 931 and 1366 CSS pixels with no page overflow. At 360 pixels the
keyboard check exercised skip navigation, visible focus, replay, pause,
all three steps, install disclosure, report navigation and return.
Reduced motion opened on the completed transcript. With local assets
served from memory the browser logged no errors. axe-core 4.13.0 reported
no violations on either page at 320 or 1366 pixels. Homepage contrast
needed manual review because of gradients. The muted text color against
the chart grid gives 5.29 to 1, and dark button text against mint gives
14.13 to 1. This is a sample, not a claim of WCAG conformance.

On the review date PyPI version metadata and OSV returned no listed
vulnerabilities for [psutil 7.2.2](https://pypi.org/pypi/psutil/7.2.2/json)
or [platformdirs 4.16.0](https://pypi.org/pypi/platformdirs/4.16.0/json).
Repeat with the installed versions at release time. POST the package name,
PyPI ecosystem and version to the [OSV query API](https://api.osv.dev/v1/query).
These results cover the tested runtime versions only. The dependency ranges
permit other versions.

On the integrated parent, hosted terminal checks passed, as did packaging
on Ubuntu and Windows with Python 3.11 and 3.14. Both macOS jobs were
queued at review time. Check all jobs again on the Stage 8 revision.
Native Linux, Linux GPU, macOS and screen-reader behavior were not verified
locally. Confirm registry ownership, visibility, registry README rendering
and release authorization before publication. Keep the private upload
blocker in place.
