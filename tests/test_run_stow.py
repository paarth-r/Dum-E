"""`dume run` start/quit sequence: saved 'stowed' pose -> 'unstow' macro -> teleop -> q ->
'stow' macro -> 'stowed' pose -> exit. Dry-run (SimArm), keyboard fed from a script."""

import sys

import numpy as np
import pytest

import dume.input_terminal as it
from dume.cli import build_parser, cmd_run
from dume.macros import Macro, MacroStore
from dume.poses import HOME_JOINTS, JointPoseStore

STOWED = np.array([0.0, -60.0, 70.0, 40.0, 0.0, 10.0])
READY = np.array([10.0, -20.0, 20.0, 0.0, 0.0, 50.0])


@pytest.fixture
def stores(tmp_path):
    poses = JointPoseStore(tmp_path / "poses.json")
    poses.set("stowed", STOWED)
    macros = MacroStore(tmp_path / "macros.json")
    macros.set(Macro("unstow", "9", 0.02, np.linspace(STOWED, READY, 30)))
    macros.set(Macro("stow", "0", 0.02, np.linspace(READY, STOWED + [0, 2, 0, 0, 0, 0], 30)))
    return tmp_path


def _run(monkeypatch, stores, script, extra=()):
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

    real_init = dume.service.DumeArm.__init__

    def capture_init(self, *a, **kw):
        real_init(self, *a, **kw)
        ScriptedKeyboard._arm = self

    monkeypatch.setattr(dume.service.DumeArm, "__init__", capture_init)
    monkeypatch.setattr(it, "TerminalKeyboard", ScriptedKeyboard)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    args = build_parser().parse_args([
        "run", "--dry-run", "--keyboard",
        "--start-file", str(stores / "poses.json"),
        "--macro-file", str(stores / "macros.json"),
        *extra,
    ])
    assert cmd_run(args) == 0
    return seen, ScriptedKeyboard._arm


def test_starts_stowed_then_unstows_and_q_stows_and_exits(monkeypatch, stores):
    seen, arm = _run(monkeypatch, stores, ["", "", "q", "w", "w"])
    # First teleop tick: the unstow macro's end pose (we went stowed -> unstow before control).
    np.testing.assert_allclose(seen[0][:5], READY[:5], atol=0.5)
    # q stowed, settled into the saved 'stowed' pose, and quit (the trailing w's never ran).
    assert len(seen) == 3
    np.testing.assert_allclose(arm.get_joints()[:5], STOWED[:5], atol=0.5)


def test_no_stow_flag_skips_both_macros(monkeypatch, stores):
    seen, arm = _run(monkeypatch, stores, ["", "q"], extra=["--no-stow"])
    np.testing.assert_allclose(seen[0][:5], STOWED[:5], atol=0.5)  # start pose, no unstow
    np.testing.assert_allclose(arm.get_joints()[:5], STOWED[:5], atol=0.5)  # q quit in place


def test_missing_start_pose_starts_where_it_is(monkeypatch, tmp_path):
    seen, _ = _run(monkeypatch, tmp_path, ["", "q"])
    np.testing.assert_allclose(seen[0][:5], HOME_JOINTS[:5], atol=0.5)
