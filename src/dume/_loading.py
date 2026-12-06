"""A spinner for the slow part of startup (importing lerobot/torch/placo: ~8 s on a Jetson
with docker/dume's bytecode cache warm, ~24 s on the first start after an image build).

On exit it also discards anything typed while loading, so an impatient Enter can't silently
answer the first interactive prompt (e.g. calibration's "move to the middle, press ENTER").
"""

from __future__ import annotations

import contextlib
import itertools
import sys
import threading
import time

_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


def flush_typeahead() -> None:
    """Drop pending keyboard input on the controlling terminal (no-op without a TTY)."""
    if sys.stdin.isatty():
        import termios

        termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)


@contextlib.contextmanager
def loading(message: str = "Loading lerobot"):
    tty = sys.stderr.isatty()
    stop = threading.Event()
    t0 = time.monotonic()

    def spin():
        for frame in itertools.cycle(_FRAMES):
            if stop.wait(0.1):
                return
            sys.stderr.write(f"\r{frame} {message}... {time.monotonic() - t0:4.0f}s  (don't press anything yet)")
            sys.stderr.flush()

    thread = threading.Thread(target=spin, daemon=True) if tty else None
    if thread:
        thread.start()
    else:
        print(f"{message}...", file=sys.stderr, flush=True)
    try:
        yield
    finally:
        stop.set()
        if thread:
            thread.join()
            sys.stderr.write(f"\r\033[K✓ {message} ({time.monotonic() - t0:.0f}s)\n")
            sys.stderr.flush()
        flush_typeahead()
