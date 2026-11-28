"""Terminal keyboard -> Command: hold inference from auto-repeat, escapes, pass-through keys."""

import numpy as np

from dume.input_terminal import TerminalKeyboard


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def make(speed=1.0):
    clock = Clock()
    pending = []
    kb = TerminalKeyboard(speed=speed, read=lambda: pending.pop(0) if pending else "", clock=clock)
    return kb, clock, pending


def test_tap_is_a_short_nudge_then_stops():
    kb, clock, pending = make()
    pending.append("w")
    assert kb.poll().lin[0] == 1.0
    clock.t = 0.1
    assert kb.poll().lin[0] == 1.0  # still inside tap_s
    clock.t = 0.2
    assert kb.poll().lin[0] == 0.0  # tap over, no repeat yet -> stopped


def test_hold_via_autorepeat_jogs_until_repeats_stop():
    kb, clock, pending = make()
    pending.append("w")
    kb.poll()
    clock.t = 0.5  # OS auto-repeat starts
    pending.append("w")
    assert kb.poll().lin[0] == 1.0
    for t in (0.53, 0.56, 0.59):
        clock.t = t
        pending.append("w")
        assert kb.poll().lin[0] == 1.0
    clock.t = 0.59 + 0.1
    assert kb.poll().lin[0] == 1.0  # within release_s of the last repeat
    clock.t = 0.59 + 0.2
    assert kb.poll().lin[0] == 0.0  # released


def test_axes_signs_and_speed_scale():
    kb, _, pending = make(speed=0.5)
    pending.append("sdf")
    cmd = kb.poll()
    np.testing.assert_allclose(cmd.lin, [-0.5, -0.5, -0.5])
    assert not cmd.turbo


def test_uppercase_is_turbo():
    kb, _, pending = make()
    pending.append("W")
    cmd = kb.poll()
    assert cmd.lin[0] == 1.0 and cmd.turbo


def test_arrows_csi_ss3_and_shift():
    kb, _, pending = make()
    pending.append("\x1b[A")  # up -> pitch -
    assert kb.poll().wrist_pitch == -1.0
    kb, _, pending = make()
    pending.append("\x1bOD")  # SS3 left -> roll +
    assert kb.poll().wrist_roll == 1.0
    kb, _, pending = make()
    pending.append("\x1b[1;2C")  # Shift+right -> roll -, turbo
    cmd = kb.poll()
    assert cmd.wrist_roll == -1.0 and cmd.turbo


def test_escape_split_across_reads():
    kb, _, pending = make()
    pending.extend(["\x1b[", "B"])
    kb.poll()  # gets "\x1b[" only: incomplete, carried over
    assert kb.poll().wrist_pitch == 1.0


def test_gripper_keys_and_taps_fire_once():
    kb, _, pending = make()
    pending.append("om")
    cmd = kb.poll()
    assert cmd.lt == 1.0 and cmd.rt == 0.0 and cmd.toggle_mode
    assert not kb.poll().toggle_mode  # edge-triggered
    pending.append("g")
    assert kb.poll().gripper_mode_toggle


def test_space_and_digits_pass_through_get_not_poll():
    kb, _, pending = make()
    pending.append(" 3w")
    assert kb.get() == " "
    assert kb.get() == "3"
    assert kb.get() is None
    assert kb.poll().lin[0] == 1.0  # the w was still parsed as a jog


def test_no_tty_reads_nothing():
    kb = TerminalKeyboard()  # not entered, no injected reader
    assert kb.get() is None
    assert not kb.poll().lin.any()
