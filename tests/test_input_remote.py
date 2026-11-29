"""Remote pad: Mac reads the Xbox pad and streams raw state over UDP; the Jetson shapes it.

Everything runs over real loopback UDP sockets — no pygame, no hardware.
"""

from __future__ import annotations

import socket

import numpy as np
import pytest

from dume.config import XboxMap
from dume.input_remote import PadState, RemoteXboxController, decode_state, encode_state

M = XboxMap()
REST_AXES = [0.0, 0.0, 0.0, 0.0, -1.0, -1.0]  # sticks centred, triggers released


def _buttons(*pressed: int, n: int = 16) -> list[bool]:
    return [i in pressed for i in range(n)]


class FakeClock:
    def __init__(self):
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def rig():
    clock = FakeClock()
    rx = RemoteXboxController(mapping=M, port=0, bind="127.0.0.1", timeout_s=0.25, clock=clock)
    rx.open()
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    addr = ("127.0.0.1", rx.port)
    seq = {"n": 0}

    def send(axes, buttons, *, session="s1", seq_no=None, name="Xbox Wireless Controller"):
        if seq_no is None:
            seq["n"] += 1
            seq_no = seq["n"]
        tx.sendto(encode_state(PadState(session, seq_no, name, list(axes), list(buttons))), addr)

    yield rx, send, clock
    tx.close()
    rx.disconnect()


def _drain(rx, clock=None):
    # Loopback delivery is effectively instant but not synchronous; poll until it lands.
    import time

    for _ in range(200):
        if rx.wait_for_packet(0.0):
            return
        time.sleep(0.005)
    raise AssertionError("no packet arrived")


def test_encode_decode_roundtrip():
    s = PadState("abc", 7, "pad", [0.5, -1.0], [True, False, True])
    assert decode_state(encode_state(s)) == s


def test_decode_rejects_garbage():
    assert decode_state(b"not json") is None
    assert decode_state(b'{"v": 99}') is None


def test_stick_maps_through_the_same_shaping_as_a_local_pad(rig):
    rx, send, _ = rig
    axes = list(REST_AXES)
    axes[M.axis_left_y] = -1.0  # stick fully up -> +X
    send(axes, _buttons())
    _drain(rx)
    cmd = rx.poll()
    assert cmd.lin[0] == pytest.approx(1.0)
    assert cmd.lin[1] == pytest.approx(0.0)
    assert rx.link_ok


def test_dpad_turbo_and_trigger(rig):
    rx, send, _ = rig
    send(REST_AXES, _buttons())  # trigger seen at rest first (SDL latch)
    _drain(rx)
    rx.poll()
    axes = list(REST_AXES)
    axes[M.axis_rt] = 1.0
    send(axes, _buttons(M.btn_dpad_down, M.btn_rb))
    _drain(rx)
    cmd = rx.poll()
    assert cmd.wrist_pitch == 1.0
    assert cmd.turbo
    assert cmd.rt == pytest.approx(1.0)


def test_button_edges_fire_once(rig):
    rx, send, _ = rig
    send(REST_AXES, _buttons(M.btn_b))
    _drain(rx)
    assert rx.poll().toggle_mode
    send(REST_AXES, _buttons(M.btn_b))
    _drain(rx)
    assert not rx.poll().toggle_mode


def test_stale_link_stops_motion_but_keeps_the_gripper(rig):
    rx, send, clock = rig
    send(REST_AXES, _buttons())
    _drain(rx)
    rx.poll()
    axes = list(REST_AXES)
    axes[M.axis_left_x] = 1.0
    axes[M.axis_rt] = 0.0  # half-squeezed
    send(axes, _buttons(M.btn_dpad_up, M.btn_rb))
    _drain(rx)
    live = rx.poll()
    assert np.abs(live.lin).sum() > 0

    clock.t += 0.3  # past the 0.25 s dead-man timeout, nothing new arrived
    cmd = rx.poll()
    assert not rx.link_ok
    assert np.all(cmd.lin == 0.0)
    assert cmd.wrist_pitch == 0.0 and cmd.wrist_roll == 0.0
    assert not cmd.turbo
    assert cmd.rt == pytest.approx(live.rt)  # jaw holds what it had, doesn't snap shut/open


def test_link_recovers_when_packets_resume(rig):
    rx, send, clock = rig
    send(REST_AXES, _buttons())
    _drain(rx)
    rx.poll()
    clock.t += 1.0
    rx.poll()
    assert not rx.link_ok
    axes = list(REST_AXES)
    axes[M.axis_left_y] = -1.0
    send(axes, _buttons())
    _drain(rx)
    cmd = rx.poll()
    assert rx.link_ok
    assert cmd.lin[0] == pytest.approx(1.0)


def test_out_of_order_packets_are_dropped(rig):
    rx, send, _ = rig
    axes = list(REST_AXES)
    axes[M.axis_left_y] = -1.0
    send(axes, _buttons(), seq_no=10)
    _drain(rx)
    send(REST_AXES, _buttons(), seq_no=5)  # late straggler with centred sticks
    import time

    time.sleep(0.05)
    assert rx.poll().lin[0] == pytest.approx(1.0)


def test_sender_restart_is_accepted_despite_lower_seq(rig):
    rx, send, _ = rig
    send(REST_AXES, _buttons(), session="old", seq_no=1000)
    _drain(rx)
    rx.poll()
    axes = list(REST_AXES)
    axes[M.axis_left_y] = -1.0
    send(axes, _buttons(), session="new", seq_no=1)
    _drain(rx)
    assert rx.poll().lin[0] == pytest.approx(1.0)


def test_never_connected_is_neutral(rig):
    rx, _, _ = rig
    cmd = rx.poll()
    assert not rx.link_ok
    assert np.all(cmd.lin == 0.0) and cmd.rt == 0.0 and cmd.lt == 0.0


def test_name_reports_the_mac_pad(rig):
    rx, send, _ = rig
    send(REST_AXES, _buttons(), name="Xbox Wireless Controller")
    _drain(rx)
    rx.poll()
    assert "Xbox Wireless Controller" in rx.name
