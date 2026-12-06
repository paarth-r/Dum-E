"""`dume run` start/quit sequence: folded at zero -> rise to READY -> teleop -> q -> fold back to
zero -> exit. No stow/unstow macros. Dry-run (SimArm), keyboard fed from a script."""

import sys

import numpy as np
import pytest

import dume.input_terminal as it
from dume import gravity_sweep as gs
from dume import sag
from dume.cli import build_parser, cmd_run
from dume.poses import HOME_JOINTS

RESTING = np.array([0.1, -100.0, 90.4, 74.3, 0.0, 4.2])  # as read on the arm, inside the sim's limits


@pytest.fixture
def stores(tmp_path):
    return tmp_path


def _run(monkeypatch, stores, script, extra=(), start=RESTING):
    """Run `dume run --dry-run --keyboard` with ``script`` = per-poll keyboard bytes."""
    seen = []
    feed = list(script)

    class ScriptedKeyboard(it.TerminalKeyboard):
        # One script entry per *teleop* tick, delivered for the next tick's get(): macro playback
        # also reads keys (its space-abort check) every tick and must not drain the script.
        def __init__(self, **kw):
            super().__init__(read=lambda: "", **kw)

        def poll(self):
            seen.append(self._arm.get_joints().copy())
            if not feed:
                raise KeyboardInterrupt  # script exhausted: stop like Ctrl-C would
            cmd = super().poll()
            self.feed(feed.pop(0))
            return cmd

    import dume.service

    monkeypatch.setattr(dume.service, "HOME_JOINTS", np.asarray(start, float))

    real_init = dume.service.DumeArm.__init__

    def capture_init(self, *a, **kw):
        real_init(self, *a, **kw)
        ScriptedKeyboard._arm = self

    monkeypatch.setattr(dume.service.DumeArm, "__init__", capture_init)
    monkeypatch.setattr(it, "TerminalKeyboard", ScriptedKeyboard)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    args = build_parser().parse_args([
        "run", "--dry-run", "--keyboard",
        "--macro-file", str(stores / "macros.json"),
        *extra,
    ])
    assert cmd_run(args) == 0
    return seen, ScriptedKeyboard._arm


def test_rises_from_zero_and_q_folds_back_and_exits(monkeypatch, stores):
    seen, arm = _run(monkeypatch, stores, ["", "", "q", "w", "w"])
    np.testing.assert_allclose(seen[0][:5], gs.READY[:5], atol=0.5)  # control starts at READY
    assert len(seen) == 3  # q stowed and quit; the trailing w's never ran
    np.testing.assert_allclose(arm.get_joints()[:5], sag.REST_POSE[:5], atol=0.5)
    np.testing.assert_allclose(arm.controller.home_joints[:5], gs.READY[:5])


def test_no_stow_flag_starts_and_quits_in_place(monkeypatch, stores):
    seen, arm = _run(monkeypatch, stores, ["", "q"], extra=["--no-stow"])
    np.testing.assert_allclose(seen[0][:5], RESTING[:5], atol=0.5)
    np.testing.assert_allclose(arm.get_joints()[:5], RESTING[:5], atol=0.5)


def test_not_at_zero_starts_where_it_is_and_q_still_stows(monkeypatch, stores):
    seen, arm = _run(monkeypatch, stores, ["", "q"], start=HOME_JOINTS)
    np.testing.assert_allclose(seen[0][:5], HOME_JOINTS[:5], atol=0.5)
    np.testing.assert_allclose(arm.get_joints()[:5], sag.REST_POSE[:5], atol=0.5)
