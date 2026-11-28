"""Keyboard teleop from a plain terminal — works over SSH, needs no display or pygame window.

A terminal never reports key *release*, only key presses and the OS's auto-repeat of a held
key. So "held" is inferred: a key counts as down while its repeats keep arriving. The first
press moves for a short ``tap_s`` nudge only, then waits for auto-repeat to kick in (typically
250-600 ms later) before moving continuously. That makes a single tap a small, predictable step
and a hold a smooth jog, at the price of a brief hitch at the start of a hold. Motion stops
``release_s`` after the last repeat.

Keymap (Shift / Caps = turbo, like holding RB)::

    w / s        +X / -X   (forward / back)
    a / d        +Y / -Y   (left / right)
    r / f        +Z / -Z   (up / down)
    arrows       wrist pitch (up/down) and roll (left/right); i/k and j/l also work
    o / c        gripper open / close (RATE mode: integrated while held)
    g            toggle gripper mode (squeeze / rate)   (tap)
    m            toggle velocity / freeze               (tap)
    space, 0-9   passed through to the run loop (limp gripper, macros) via ``get()``
    q            passed through too: the run loop stows and quits

``TerminalKeyboard`` doubles as the run loop's raw-key reader (same ``get()`` as
``macros.RawKeys``), so one object owns stdin and nothing races for bytes.
"""

from __future__ import annotations

import os
import select
import sys
import time
from collections import deque
from typing import Callable

import numpy as np

from dume.input_xbox import Command

# Held-key actions: key char -> action name. Uppercase variants are added below as turbo.
_HOLD_KEYS = {
    "w": "x+", "s": "x-", "a": "y+", "d": "y-", "r": "z+", "f": "z-",
    "i": "pitch-", "k": "pitch+", "j": "roll+", "l": "roll-",
    "o": "open", "c": "close",
}
# CSI final byte of an arrow escape (ESC [ A, or ESC [ 1 ; 2 A with Shift) -> action.
_ARROWS = {"A": "pitch-", "B": "pitch+", "D": "roll+", "C": "roll-"}
_TAP_KEYS = {"m": "toggle_mode", "g": "gripper_mode_toggle"}
_EVENT_KEYS = set(" 0123456789qQ")


class _Held:
    __slots__ = ("first", "last", "repeating", "turbo")

    def __init__(self, now: float, turbo: bool):
        self.first = now
        self.last = now
        self.repeating = False
        self.turbo = turbo


class TerminalKeyboard:
    """Terminal key reader that emits :class:`Command` from ``poll()`` and pass-through keys
    from ``get()``. Use as a context manager (puts the TTY in cbreak mode; Ctrl-C still works).

    ``speed`` scales every jog axis (0-1) — keyboard input is all-or-nothing, so it is the only
    analogue control there is. ``read``/``clock`` are injectable for tests.
    """

    name = "terminal keyboard"

    def __init__(
        self,
        *,
        speed: float = 0.35,
        tap_s: float = 0.12,
        repeat_wait_s: float = 0.9,
        release_s: float = 0.15,
        read: Callable[[], str] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.speed = float(speed)
        self.tap_s = tap_s
        self.repeat_wait_s = repeat_wait_s
        self.release_s = release_s
        self._read = read
        self._clock = clock
        self._held: dict[str, _Held] = {}
        self._taps: set[str] = set()
        self._events: deque[str] = deque()
        self._esc = ""  # partial escape sequence carried across reads
        self._fd = None
        self._saved = None

    # ---- lifecycle (parity with XboxController / RawKeys) ----
    def __enter__(self) -> "TerminalKeyboard":
        if self._read is None and sys.stdin.isatty():
            import termios
            import tty

            self._fd = sys.stdin.fileno()
            self._saved = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
        return self

    def __exit__(self, *exc) -> None:
        if self._fd is not None:
            import termios

            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved)
            self._fd = None

    def connect(self) -> None:
        pass

    def disconnect(self) -> None:
        pass

    # ---- input ----
    def _read_available(self) -> str:
        if self._read is not None:
            return self._read()
        if self._fd is None:
            return ""
        chunks = []
        while select.select([self._fd], [], [], 0)[0]:
            data = os.read(self._fd, 1024)
            if not data:
                break
            chunks.append(data.decode("utf-8", "ignore"))
        return "".join(chunks)

    def _press(self, action: str, turbo: bool, now: float) -> None:
        h = self._held.get(action)
        if h is None or now - h.last > self.repeat_wait_s:
            self._held[action] = _Held(now, turbo)
        else:
            h.last = now
            h.repeating = True
            h.turbo = turbo

    def feed(self, text: str) -> None:
        """Parse raw terminal bytes into held keys, taps and pass-through events."""
        now = self._clock()
        buf = self._esc + text
        self._esc = ""
        i = 0
        while i < len(buf):
            ch = buf[i]
            if ch == "\x1b":
                # CSI: ESC [ params final. Incomplete at the end of the buffer -> carry over.
                j = i + 1
                if j >= len(buf):
                    self._esc = buf[i:]
                    break
                if buf[j] == "O":  # SS3 arrows (application cursor mode): ESC O A
                    if j + 1 >= len(buf):
                        self._esc = buf[i:]
                        break
                    if buf[j + 1] in _ARROWS:
                        self._press(_ARROWS[buf[j + 1]], False, now)
                    i = j + 2
                    continue
                if buf[j] != "[":
                    i = j  # lone ESC / Alt-key: drop the ESC
                    continue
                k = j + 1
                while k < len(buf) and not ("@" <= buf[k] <= "~"):
                    k += 1
                if k >= len(buf):
                    self._esc = buf[i:]
                    break
                final, params = buf[k], buf[j + 1:k]
                if final in _ARROWS:
                    # ";2" = Shift modifier (also ";4", ";6", ";8": any combo with Shift).
                    mod = params.split(";")[1] if ";" in params else "1"
                    turbo = mod.isdigit() and (int(mod) - 1) & 1 == 1
                    self._press(_ARROWS[final], turbo, now)
                i = k + 1
                continue
            low = ch.lower()
            if low in _HOLD_KEYS:
                self._press(_HOLD_KEYS[low], ch != low, now)
            elif low in _TAP_KEYS:
                self._taps.add(_TAP_KEYS[low])
            elif ch in _EVENT_KEYS:
                self._events.append(ch)
            i += 1

    def _pump(self) -> None:
        text = self._read_available()
        if text:
            self.feed(text)

    def _active(self, now: float) -> dict[str, bool]:
        """action -> turbo, for every action currently considered held."""
        out = {}
        for action, h in list(self._held.items()):
            if h.repeating:
                live = now - h.last <= self.release_s
            else:
                live = now - h.first <= self.tap_s
            if live:
                out[action] = h.turbo
            elif h.repeating or now - h.first > self.repeat_wait_s:
                del self._held[action]  # released (or a tap that never repeated)
        return out

    def get(self) -> str | None:
        """Next pass-through key (space or a digit), or None. Same contract as RawKeys.get."""
        self._pump()
        return self._events.popleft() if self._events else None

    def poll(self) -> Command:
        self._pump()
        act = self._active(self._clock())

        def axis(pos: str, neg: str) -> float:
            return (1.0 if pos in act else 0.0) - (1.0 if neg in act else 0.0)

        s = self.speed
        lin = np.array([axis("x+", "x-"), axis("y+", "y-"), axis("z+", "z-")]) * s
        taps, self._taps = self._taps, set()
        return Command(
            lin=lin,
            wrist_pitch=axis("pitch+", "pitch-") * s,
            wrist_roll=axis("roll+", "roll-") * s,
            lt=1.0 if "open" in act else 0.0,
            rt=1.0 if "close" in act else 0.0,
            toggle_mode="toggle_mode" in taps,
            gripper_mode_toggle="gripper_mode_toggle" in taps,
            turbo=any(act.values()),
        )


HELP = (
    "Keyboard: w/s = X, a/d = Y, r/f = Z, arrows (or i/k j/l) = wrist pitch/roll,\n"
    "o/c = gripper open/close, g = gripper mode, m = velocity/freeze, Shift = turbo,\n"
    "space = limp gripper, 0-9 = macros, q = stow + quit, Ctrl-C = quit in place.\n"
    "Tap = small nudge; hold = jog."
)
