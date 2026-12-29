"""Read-only local probes. CUDA support is determined by the selected backend."""

import csv
import math
import platform
import subprocess
import sys
from pathlib import Path

import psutil

from .config import find_executable
from .core import GPU, HardwareProfile

MIB = 1 << 20


def memory() -> tuple[int | None, int | None]:
    try:
        m = psutil.virtual_memory()
        return m.total, m.available
    except (OSError, psutil.Error):
        return None, None


def number(value: str) -> int | None:
    return int(value) if value.isdecimal() else None


def devices() -> tuple[GPU, ...] | None:
    exe = find_executable("nvidia-smi")
    if not exe:
        return None
    fields = "index,name,driver_version,compute_cap,memory.total,memory.free,utilization.gpu,temperature.gpu,power.draw,clocks.gr"
    result = []
    try:
        output = subprocess.run(
            [exe, "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=6,
            check=True,
        )
        for row in csv.reader(output.stdout.splitlines(), skipinitialspace=True):
            i, name, driver, cap, t, f, u, temp, power, clock = row
            total, free = number(t), number(f)
            if total is not None:
                total *= MIB
            if free is not None:
                free *= MIB
            used = total - free if total is not None and free is not None else None
            try:
                watts: float | None = float(power)
            except ValueError:
                watts = None
            result.append(
                GPU(
                    int(i),
                    name,
                    "NVIDIA",
                    driver if driver[:1].isdigit() else None,
                    cap if cap[:1].isdigit() else None,
                    total,
                    free,
                    number(u),
                    number(temp),
                    watts if watts is not None and math.isfinite(watts) else None,
                    number(clock),
                    used,
                )
            )
        return tuple(result)
    except (OSError, subprocess.SubprocessError, ValueError, csv.Error):
        return None


class LocalHardware:
    def detect(self) -> HardwareProfile:
        cpu = platform.processor() or "unknown"
        vendor = None
        features = None
        try:
            if sys.platform == "win32":
                import ctypes
                import winreg

                with winreg.OpenKey(
                    winreg.HKEY_LOCAL_MACHINE,
                    r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
                ) as key:
                    cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
                    vendor = winreg.QueryValueEx(key, "VendorIdentifier")[0]
                features = tuple(
                    name
                    for i, name in [
                        (10, "sse2"),
                        (13, "sse3"),
                        (36, "ssse3"),
                        (37, "sse4.1"),
                        (38, "sse4.2"),
                        (39, "avx"),
                        (40, "avx2"),
                        (41, "avx512f"),
                    ]
                    if ctypes.windll.kernel32.IsProcessorFeaturePresent(i)
                )
            elif sys.platform == "linux":
                info = dict(
                    line.split(":", 1)
                    for line in Path("/proc/cpuinfo")
                    .read_text()
                    .split("\n\n")[0]
                    .splitlines()
                    if ":" in line
                )
                info = {k.strip(): v.strip() for k, v in info.items()}
                cpu = info.get("model name", cpu)
                vendor = info.get("vendor_id")
                features = (
                    tuple(info.get("flags", info.get("Features", "")).split()) or None
                )
        except (OSError, UnicodeError):
            pass
        total, available = memory()
        gpus = devices()
        try:
            physical = psutil.cpu_count(logical=False)
        except (OSError, psutil.Error):
            physical = None
        return HardwareProfile(
            cpu,
            psutil.cpu_count(),
            available,
            gpus[0].free if gpus and len(gpus) == 1 else None,
            platform.system(),
            platform.machine(),
            vendor,
            physical,
            features,
            total,
            gpus,
        )
