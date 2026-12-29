"""Inference, engineered better."""

from importlib.metadata import version

from .config import BackendError, ConfigError, InferCaliperError
from .core import BackendCapabilities, HardwareProfile, ModelProfile
from .sdk import Client, Experiment, inspect_backend, inspect_model, scan_hardware
from .workloads import Workload

__version__ = version("infercaliper")

__all__ = [
    "BackendCapabilities",
    "BackendError",
    "Client",
    "ConfigError",
    "Experiment",
    "HardwareProfile",
    "InferCaliperError",
    "ModelProfile",
    "Workload",
    "__version__",
    "inspect_backend",
    "inspect_model",
    "scan_hardware",
]
