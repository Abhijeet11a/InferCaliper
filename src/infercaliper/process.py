"""One isolated process group or Windows job per invocation."""

import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event, Thread
from typing import BinaryIO

from .config import BackendError


def execute(
    args: list[str],
    timeout: float,
    cancel: Event,
    monitor: Callable[[], None] | None = None,
    env: dict[str, str] | None = None,
) -> tuple[str, str]:
    if cancel.is_set():
        raise BackendError("Cancelled.")
    windows = sys.platform == "win32"
    if sys.platform == "win32":
        args = [sys.executable, "-I", "-m", "infercaliper._job", *args]
    try:
        proc = subprocess.Popen(
            args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            start_new_session=not windows,
            creationflags=512 if windows else 0,
        )
    except OSError:
        raise BackendError(
            "Cannot start executable. Check permissions and platform."
        ) from None
    overflow = Event()

    def collect(stream: BinaryIO, buf: bytearray) -> None:
        with stream:
            while chunk := stream.read(16384):
                if len(buf) + len(chunk) > 2**20:
                    overflow.set()
                    return
                buf.extend(chunk)

    out, err = bytearray(), bytearray()
    readers = []
    sampler = ThreadPoolExecutor(max_workers=1)
    pending: Future[None] | None = None
    try:
        for stream, buf in [(proc.stdout, out), (proc.stderr, err)]:
            thread = Thread(target=collect, args=(stream, buf), daemon=True)
            thread.start()
            readers.append(thread)
        deadline = time.monotonic() + timeout
        sample = time.monotonic() + 0.5
        while True:
            if cancel.is_set():
                raise BackendError("Cancelled.")
            if overflow.is_set():
                raise BackendError("Backend output limit exceeded.")
            now = time.monotonic()
            if now >= deadline:
                raise BackendError("Backend timed out.")
            if pending is not None and pending.done():
                pending.result()
                pending = None
            if proc.poll() is not None:
                break
            if monitor and pending is None and now >= sample:
                pending = sampler.submit(monitor)
                sample = now + 0.5
            cancel.wait(0.03)
    finally:
        if sys.platform == "win32":
            if proc.poll() is None:
                try:
                    proc.send_signal(signal.CTRL_BREAK_EVENT)
                    proc.wait(0.3)
                except (OSError, subprocess.TimeoutExpired):
                    proc.kill()
        else:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                time.sleep(0.05)
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        proc.wait()
        for thread in readers:
            thread.join(1)
        sampler.shutdown()
    if pending is not None:
        pending.result()
    if overflow.is_set() or any(t.is_alive() for t in readers):
        raise BackendError("Excessive or incomplete backend output.")
    stderr = err.decode(errors="replace")
    if proc.returncode:
        detail = stderr.lower()
        if "out of memory" in detail or "failed to allocate" in detail:
            raise BackendError("Backend out of memory. Reduce workload.")
        if "gguf" in detail or "load model" in detail:
            raise BackendError("Model load failed. Verify GGUF compatibility.")
        if "unknown argument" in detail or "invalid option" in detail:
            raise BackendError("Incompatible backend options.")
        if windows and proc.returncode in (125, 126):
            raise BackendError(
                "Cannot isolate or start executable. Check Windows job permissions and binary."
            )
        raise BackendError(
            f"Backend exited with code {proc.returncode}. Check build and runtime libraries."
        )
    return out.decode(errors="replace"), stderr
