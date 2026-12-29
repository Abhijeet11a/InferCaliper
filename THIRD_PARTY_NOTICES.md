# Third-party notices

InferCaliper installs two runtime dependencies separately. Their distributions
carry the full copyright and license texts. Preserve those notices when
redistributing a bundled environment.

| Component | Version checked | License | Purpose |
| --- | --- | --- | --- |
| platformdirs | 4.16.0 | MIT | Per-user data directories |
| psutil | 7.2.2 | BSD-3-Clause | Process management and system measurements |

The package contains no llama.cpp binaries, NVIDIA tools, model weights or
datasets. Users supply llama-bench and GGUF files separately. Check the terms
of each model and backend build before using or redistributing them. Optional
nvidia-smi comes from the installed NVIDIA driver.
