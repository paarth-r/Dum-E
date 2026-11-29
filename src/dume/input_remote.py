"""Remote Xbox pad: read the controller on one machine, drive the arm from another.

The Jetson has no Bluetooth, so the pad stays paired to the Mac. ``dume pad-send HOST`` on the
Mac reads it with pygame and streams the *raw* SDL state (every axis and button, unshaped) as
small UDP datagrams at ~100 Hz. ``dume run --remote-pad`` on the Jetson receives them with
:class:`RemoteXboxController`, a drop-in :class:`XboxController` whose only difference is where
``_axis``/``_button`` read from. Deadzone, expo, trigger latching, edge detection and the
:class:`XboxMap` indices are therefore identical to a locally paired pad — and the indices are
the macOS SDL ones they were tuned against, whatever OS the arm host runs.

Why UDP: a lost or late joystick sample is worthless once the next one exists, so there is no
point retransmitting it (TCP's head-of-line blocking would turn a dropped packet into a stall).
Each datagram carries a sender session id and sequence number; stragglers are dropped and a
restarted sender is accepted at once.

Dead-man: if no datagram arrives for ``timeout_s`` (default 0.25 s — Wi-Fi hiccup, Mac asleep,
sender killed, pad out of range) every motion axis goes to zero so the arm holds where it is.
The triggers keep their last value so a held object is neither dropped nor crushed harder.
"""

from __future__ import annotations

import json
import os
import select
import socket
import sys
import time
import uuid
from dataclasses import dataclass
from typing import Callable


from dume.config import XboxMap
from dume.input_xbox import Command, XboxController

DEFAULT_PORT = 47100
_VERSION = 1


@dataclass
class PadState:
    session: str
    seq: int
    name: str
    axes: list[float]
    buttons: list[bool]


def encode_state(s: PadState) -> bytes:
    return json.dumps(
        {
            "v": _VERSION,
            "session": s.session,
            "seq": s.seq,
            "name": s.name,
            "axes": [round(a, 4) for a in s.axes],
            "buttons": [1 if b else 0 for b in s.buttons],
        },
        separators=(",", ":"),
    ).encode()


def decode_state(data: bytes) -> PadState | None:
    try:
        d = json.loads(data)
        if d.get("v") != _VERSION:
            return None
        return PadState(
            str(d["session"]),
            int(d["seq"]),
            str(d["name"]),
            [float(a) for a in d["axes"]],
            [bool(b) for b in d["buttons"]],
        )
    except (ValueError, KeyError, TypeError):
        return None


class RemoteXboxController(XboxController):
    """:class:`XboxController` fed by ``dume pad-send`` over UDP instead of a local joystick."""

    def __init__(
        self,
        mapping: XboxMap | None = None,
        *,
        port: int = DEFAULT_PORT,
        bind: str = "0.0.0.0",
        timeout_s: float = 0.25,
        clock: Callable[[], float] = time.monotonic,
        on_link_change: Callable[[bool], None] | None = None,
    ):
        super().__init__(mapping=mapping)
        self._bind = (bind, port)
        self.timeout_s = timeout_s
        self._clock = clock
        self._on_link_change = on_link_change
        self._sock: socket.socket | None = None
        self._state: PadState | None = None
        self._last_rx: float | None = None
        self._sender: tuple[str, int] | None = None
        self._link_ok = False
        self._last_cmd = Command()

    # -- socket -------------------------------------------------------------------------------

    def open(self) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(self._bind)
        self._sock.setblocking(False)

    @property
    def port(self) -> int:
        return self._sock.getsockname()[1] if self._sock else self._bind[1]

    def wait_for_packet(self, timeout_s: float | None) -> bool:
        """Block up to ``timeout_s`` (None = forever) for a datagram; True once state is live."""
        if self._sock is None:
            self.open()
        if self._receive():
            return True
        r, _, _ = select.select([self._sock], [], [], timeout_s)
        return bool(r) and self._receive()

    def connect(self) -> None:
        """Bind, then block until the first datagram arrives (Ctrl-C to give up)."""
        if self._sock is None:
            self.open()
        if self._state is not None:
            return
        print(
            f"Waiting for the pad on UDP :{self.port} — on the Mac run "
            f"`dume pad-send {socket.gethostname()}.local` (Ctrl-C to cancel)...",
            flush=True,
        )
        while not self.wait_for_packet(1.0):
            pass

    def _receive(self) -> bool:
        """Drain every queued datagram, keeping the newest. True if anything new was taken."""
        got = False
        while True:
            try:
                data, addr = self._sock.recvfrom(4096)
            except (BlockingIOError, InterruptedError):
                return got
            s = decode_state(data)
            if s is None:
                continue
            cur = self._state
            if cur is not None and s.session == cur.session and s.seq <= cur.seq:
                continue  # straggler from the same sender
            self._state, self._sender, self._last_rx = s, addr, self._clock()
            got = True

    # -- XboxController seam ------------------------------------------------------------------

    def _pump(self) -> None:
        if self._sock is not None:
            self._receive()

    def _axis(self, idx: int) -> float:
        s = self._state
        return s.axes[idx] if s is not None and 0 <= idx < len(s.axes) else 0.0

    def _button(self, idx: int) -> bool:
        s = self._state
        return s.buttons[idx] if s is not None and 0 <= idx < len(s.buttons) else False

    @property
    def link_ok(self) -> bool:
        return self._link_ok

    @property
    def name(self) -> str:
        if self._state is None:
            return f"remote pad (waiting on :{self.port})"
        src = f" from {self._sender[0]}" if self._sender else ""
        return f"{self._state.name} (remote{src})"

    def poll(self) -> Command:
        self._pump()
        fresh = self._last_rx is not None and self._clock() - self._last_rx <= self.timeout_s
        if fresh != self._link_ok:
            self._link_ok = fresh
            if self._on_link_change is not None:
                self._on_link_change(fresh)
        if not fresh:
            # Dead-man: hold position, keep the jaw where it was, fire no button edges.
            last = self._last_cmd
            return Command(lt=last.lt, rt=last.rt)
        self._last_cmd = super().poll()
        return self._last_cmd

    def disconnect(self) -> None:
        if self._sock is not None:
            self._sock.close()
            self._sock = None


# -- Mac side ---------------------------------------------------------------------------------


def run_sender(
    host: str,
    port: int = DEFAULT_PORT,
    *,
    hz: float = 100.0,
    joystick_index: int = 0,
    resolve_every_s: float = 5.0,
) -> int:
    """Read the local pad with pygame and stream it to ``host:port`` until Ctrl-C.

    Survives the pad sleeping/reconnecting and the target's address changing (mDNS is
    re-resolved every few seconds). Sends nothing while no pad is attached, so the receiver's
    dead-man stops the arm.
    """
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    # Keep reading the pad while the terminal (not a pygame window) has focus.
    os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")
    import pygame

    pygame.display.init()
    pygame.joystick.init()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    session = uuid.uuid4().hex[:8]
    seq = 0
    js = None
    addr: tuple[str, int] | None = None
    next_resolve = 0.0
    period = 1.0 / hz
    sent = 0
    t_report = time.monotonic()
    print(f"Streaming pad to {host}:{port} at {hz:.0f} Hz. Ctrl-C to stop.", flush=True)

    try:
        next_t = time.monotonic()
        while True:
            now = time.monotonic()
            if now >= next_resolve:
                try:
                    ip = socket.getaddrinfo(host, port, socket.AF_INET, socket.SOCK_DGRAM)[0][4][0]
                    if addr is None or addr[0] != ip:
                        print(f"\n{host} -> {ip}", flush=True)
                    addr = (ip, port)
                except OSError as e:
                    if addr is None:
                        print(f"\rcan't resolve {host}: {e}   ", end="", flush=True)
                next_resolve = now + resolve_every_s

            for ev in pygame.event.get():
                if ev.type == pygame.JOYDEVICEREMOVED and js is not None:
                    print(f"\nPad disconnected: {js.get_name()} — arm will hold.", flush=True)
                    js = None
            if js is None and pygame.joystick.get_count() > joystick_index:
                js = pygame.joystick.Joystick(joystick_index)
                js.init()
                print(
                    f"\nPad: {js.get_name()} ({js.get_numaxes()} axes, "
                    f"{js.get_numbuttons()} buttons)",
                    flush=True,
                )

            if js is not None and addr is not None:
                seq += 1
                state = PadState(
                    session,
                    seq,
                    js.get_name(),
                    [float(js.get_axis(i)) for i in range(js.get_numaxes())],
                    [bool(js.get_button(i)) for i in range(js.get_numbuttons())],
                )
                try:
                    sock.sendto(encode_state(state), addr)
                    sent += 1
                except OSError as e:  # network down / no route: keep trying
                    print(f"\rsend failed: {e}   ", end="", flush=True)

            if now - t_report >= 1.0:
                rate = sent / (now - t_report)
                status = "no pad — pair it in System Settings > Bluetooth" if js is None else "ok"
                print(f"\r{rate:5.0f} pkt/s  {status}   ", end="", flush=True)
                sent, t_report = 0, now

            next_t += period
            delay = next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.monotonic()  # fell behind; don't burst to catch up
    except KeyboardInterrupt:
        pass
    finally:
        sock.close()
        pygame.quit()
        print("\nSender stopped.", file=sys.stderr)
    return 0


__all__ = [
    "DEFAULT_PORT",
    "PadState",
    "RemoteXboxController",
    "decode_state",
    "encode_state",
    "run_sender",
]
