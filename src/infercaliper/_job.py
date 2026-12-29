"""Windows supervisor. The only job handle dies with this process."""

import ctypes as ct
import subprocess
import sys
from ctypes import wintypes as w


class Basic(ct.Structure):
    _fields_ = [
        ("process", ct.c_int64),
        ("job", ct.c_int64),
        ("flags", w.DWORD),
        ("min", ct.c_size_t),
        ("max", ct.c_size_t),
        ("active", w.DWORD),
        ("affinity", ct.c_size_t),
        ("priority", w.DWORD),
        ("schedule", w.DWORD),
    ]


class Extended(ct.Structure):
    _fields_ = [("basic", Basic), ("io", ct.c_uint64 * 6), ("memory", ct.c_size_t * 4)]


def main() -> int:
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = w.HANDLE
    kernel.GetCurrentProcess.restype = w.HANDLE
    job = w.HANDLE(kernel.CreateJobObjectW(None, None))
    info = Extended()
    info.basic.flags = 0x2000
    if (
        not job
        or not kernel.SetInformationJobObject(job, 9, ct.byref(info), ct.sizeof(info))
        or not kernel.AssignProcessToJobObject(
            job, w.HANDLE(kernel.GetCurrentProcess())
        )
    ):
        return 125
    try:
        return subprocess.call(sys.argv[1:], stdin=subprocess.DEVNULL)
    except OSError:
        return 126


if __name__ == "__main__":
    sys.exit(main())
