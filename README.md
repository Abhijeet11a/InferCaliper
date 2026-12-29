# InferCaliper

**Work in progress. This is an unfinished development build.**

InferCaliper is a local Python toolkit for measuring model inference on your own hardware. Automated tuning is still planned. These first three development checkpoints are reconstructed from the working source and tested separately.

## Install from source

In a fresh Python 3.11+ virtual environment, run these commands from the checkout.

~~~sh
python -m pip install .
infercaliper --version
infercaliper doctor
~~~

For development, install with `python -m pip install -e ".[dev]"` and run `python -m pytest`. No package registry release is provided.

[Architecture](ARCHITECTURE.md) · [Requirements](docs/requirements.md) · [Prior work](research/competition.md)
