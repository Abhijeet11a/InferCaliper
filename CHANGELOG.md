# Changelog

## 0.1.0rc1 — Unreleased

First local release candidate. No package registry publication has taken place.

- Inspect hardware, GGUF metadata and llama-bench capabilities. Run a smoke test before committing to a longer workload.
- Measure synthetic prefill and decode separately, with recorded trial order, warmups and holdouts. Store attempts in a local SQLite journal.
- Screen bounded configurations using grid, random, adaptive or hardware-seeded search. Recheck finalists against the backend default.
- Monitor experiments in the terminal, recover interrupted runs and replay portable JSON manifests. Use machine-readable results and regression exit codes in automation.
- Run the same experiments through the typed Python SDK. Export JSON, manifests, CSV, Markdown, YAML and self-contained HTML.
- Install from a checkout, wheel or source archive. See [installation](docs/installation.md) and the [Python examples](docs/sdk.md#try-the-examples).

### Compatibility

Python 3.11+ is required. Models and llama-bench are supplied separately. Package version is part of experiment compatibility. Preserve development journals and establish a new baseline if a version change prevents resume or comparison. See [research limitations](research/stage6.md) before interpreting tuning results.
