"""Sag probe: pose solver, knee fit, droop curve, and the probe end to end on a fake arm."""

import json

import numpy as np
import pytest

from dume import sag
from dume.kinematics import Kinematics


@pytest.fixture(scope="module")
def kin():
    return Kinematics()


def true_droop(reach):
    """The fake arm's height error: 1 mm near the base growing to about 9 mm at 0.26 m reach."""
    return 0.001 + 0.12 * max(reach - 0.05, 0.0) ** 2 + 0.012 * max(reach - 0.05, 0.0)


# ---- pose solver -------------------------------------------------------------------------

@pytest.mark.parametrize("x", [0.12, 0.20, 0.26])
@pytest.mark.parametrize("z", [-0.04, 0.03])
def test_solve_down_puts_the_tip_where_asked_pointing_down(kin, x, z):
    q = sag.solve_down(kin, x, z)
    assert q is not None
    T = kin.fk(q)
    assert T[0, 3] == pytest.approx(x, abs=1e-4)
    assert T[2, 3] == pytest.approx(z, abs=1e-4)
    assert q[0] == 0.0 and q[4] == 0.0
    assert q[1] + q[2] + q[3] == pytest.approx(sag.PROBE_PITCH)
    assert T[2, 2] < -0.99  # the gripper's approach axis points straight down


def test_solve_down_refuses_what_it_cannot_reach(kin):
    assert sag.solve_down(kin, 0.45, 0.0) is None


def test_reach_is_the_distance_from_the_pan_axis(kin):
    q = sag.solve_down(kin, 0.2, 0.0)
    r0 = sag.reach_of(kin, kin.fk(q)[:3, 3])
    q_turned = q.copy()
    q_turned[0] = 70.0
    assert sag.reach_of(kin, kin.fk(q_turned)[:3, 3]) == pytest.approx(r0, abs=1e-6)
    assert 0.1 < r0 < 0.2


def test_rest_pose_is_recognised_and_backed_off_its_stops():
    rest = np.array([-3.7, -105.5, 97.5, 74.6, -0.7, 4.0])
    assert sag.is_resting(rest)
    assert not sag.is_resting(np.array([0.0, -18.0, 43.0, 63.0, 0.0, 4.0]))  # READY
    assert not sag.is_resting(np.array([-90.0, -105.0, 97.0, 70.0, 0.0, 4.0]))  # stowed side
    back = sag.rest_return_pose(rest)
    assert back[1] == pytest.approx(-101.5) and back[2] == pytest.approx(93.5)


# ---- knee fit ----------------------------------------------------------------------------

def test_find_knee_recovers_the_contact_height_between_steps():
    z_cmd = np.arange(0.020, -0.0125, -0.001)
    contact, lag = 0.00437, 0.003
    z_meas = np.where(z_cmd > contact, z_cmd - lag, contact - lag - 0.15 * (contact - z_cmd))
    z_meas = z_meas + np.random.default_rng(0).normal(0, 1e-4, z_cmd.size)
    knee = sag.find_knee(z_cmd, z_meas)
    assert knee.found
    assert knee.z_cmd == pytest.approx(contact, abs=3e-4)
    assert knee.z_meas == pytest.approx(contact - lag, abs=3e-4)


def test_find_knee_reports_no_contact_on_a_straight_descent():
    z_cmd = np.arange(0.020, -0.010, -0.001)
    assert not sag.find_knee(z_cmd, z_cmd - 0.002).found


# First real touch (2026-12-06, tip 18 cm out): measured tip height in mm for commanded
# heights 30, 29, ... -15 mm. The arm sat low and stuck for the first steps, tracked, then
# landed near -10.5 mm and kept sinking at about half rate.
REAL_Z_MEAS_MM = [25.64, 25.32, 25.1, 24.85, 24.78, 24.12, 23.75, 22.67, 21.76, 21.14, 20.39, 18.74,
                  18.16, 16.73, 16.63, 15.2, 13.78, 13.69, 12.13, 10.75, 10.26, 9.48, 7.73, 6.67, 5.56,
                  5.17, 4.26, 2.85, 2.1, 0.71, -0.36, -1.16, -2.15, -3.24, -3.78, -4.77, -6.24, -7.01,
                  -8.31, -8.92, -9.93, -10.53, -11.13, -11.74, -12.11, -12.66]


def test_real_trace_skips_the_stuck_start_and_finds_the_desk():
    z_meas = np.array(REAL_Z_MEAS_MM) / 1000.0
    z_cmd = np.arange(30, -16, -1) / 1000.0
    skip = sag.tracking_start(z_meas)
    assert 5 <= skip <= 9
    assert not sag.find_knee(z_cmd[skip:-5], z_meas[skip:-5]).found  # free air only: no contact
    knee = sag.find_knee(z_cmd[skip:], z_meas[skip:])
    assert knee.found
    assert knee.z_cmd == pytest.approx(-0.0105, abs=0.0015)
    assert knee.slope_above == pytest.approx(1.0, abs=0.05)


# ---- droop curve -------------------------------------------------------------------------

def test_curve_interpolates_holds_the_ends_and_clamps():
    c = sag.SagCurve([0.10, 0.20, 0.30], [0.0, 0.004, 0.050])
    assert c(0.15) == pytest.approx(0.002)
    assert c(0.05) == 0.0
    assert c(0.20) == pytest.approx(0.004)
    assert c(0.40) == sag.MAX_CORRECTION  # 50 mm asked for, clamped
    assert sag.SagCurve([0.1, 0.2], [0.0, -0.01])(0.2) == 0.0  # never pushes the tip down


def test_curve_round_trips_through_its_file(tmp_path):
    path = tmp_path / "sag.json"
    path.write_text(json.dumps({"reach": [0.1, 0.2], "droop": [0.0, 0.006]}))
    assert sag.SagCurve.load(path)(0.15) == pytest.approx(0.003)
    assert sag.SagCurve.load(tmp_path / "missing.json") is None


# ---- probe, end to end on the fake -------------------------------------------------------

def test_probe_recovers_the_fake_arms_droop(kin):
    desk = -0.031
    arm = sag.SaggyArm(kin, true_droop, desk_z=desk, visible=0.6, encoder_noise_deg=0.03)
    xs = sag.default_reaches()
    descents = sag.run_probe(arm, kin, xs, realtime=False)
    assert len(descents) == len(xs) and all(d.knee.found for d in descents)
    fit = sag.fit_probe(descents)
    want = np.array([true_droop(r) for r in fit.reach])
    # Droop is reported relative to the closest reach.
    np.testing.assert_allclose(fit.droop, want - want[0], atol=5e-4)
    np.testing.assert_allclose(fit.visible, 0.6 * (want - want[0]), atol=5e-4)
    np.testing.assert_allclose(fit.invisible, 0.4 * (want - want[0]), atol=5e-4)
    # The arm never pressed far into the desk.
    assert all(d.z_cmd[-1] > d.knee.z_cmd - 0.012 for d in descents)


def test_probe_gives_up_at_the_floor_when_there_is_no_desk(kin):
    arm = sag.SaggyArm(kin, true_droop, desk_z=-1.0)
    d = sag.run_probe(arm, kin, [0.2], realtime=False, z_start=0.0, floor=-0.02)[0]
    assert not d.knee.found and d.stop == "floor"
    assert min(d.z_cmd) >= -0.02 - 1e-9


def test_probe_stops_when_aborted(kin):
    arm = sag.SaggyArm(kin, true_droop, desk_z=-0.031)
    calls = {"n": 0}

    def abort():
        calls["n"] += 1
        return calls["n"] > 40

    descents = sag.run_probe(arm, kin, sag.default_reaches(), realtime=False, abort=abort)
    assert len(descents) < len(sag.default_reaches())


def test_a_person_can_flag_contact_and_the_descent_stops_soon_after(kin):
    arm = sag.SaggyArm(kin, true_droop, desk_z=-1.0)  # no desk: only the press stops it
    ticks = {"n": 0}

    def mark():
        ticks["n"] += 1
        return ticks["n"] == 200

    d = sag.run_probe(arm, kin, [0.2], realtime=False, z_start=0.0, floor=-0.05, mark=mark)[0]
    assert d.stop == "marked" and d.z_mark is not None
    assert d.z_cmd[-1] == pytest.approx(d.z_mark - 0.003, abs=1e-6)
    assert d.z_mark_meas < d.z_mark  # the fake arm droops, so it reads lower than commanded


def test_gliding_descent_still_finds_the_desk(kin):
    arm = sag.SaggyArm(kin, true_droop, desk_z=-0.031, encoder_noise_deg=0.03)
    d = sag.run_probe(arm, kin, [0.2], realtime=False, glide=0.004)[0]
    step = sag.run_probe(sag.SaggyArm(kin, true_droop, desk_z=-0.031), kin, [0.2], realtime=False)[0]
    assert d.knee.found and d.stop == "contact"
    assert d.knee.z_cmd == pytest.approx(step.knee.z_cmd, abs=5e-4)
    assert d.z_cmd[-1] > d.knee.z_cmd - 0.012


# ---- CLI ---------------------------------------------------------------------------------

def test_cli_sim_probe_saves_a_usable_curve_only_where_told(tmp_path, monkeypatch, capsys):
    from dume import cli

    active = tmp_path / "active.json"
    monkeypatch.setattr(sag, "DEFAULT_SAG_FILE", active)
    out = tmp_path / "probe.json"
    assert cli.cmd_sag_probe(cli.build_parser().parse_args(["sag-probe", "--sim", "--out", str(out)])) == 0
    curve = sag.SagCurve.load(out)
    far = curve.reach[-1]
    assert curve(far) == pytest.approx(sag.demo_droop(far) - sag.demo_droop(curve.reach[0]), abs=5e-4)
    assert "droop mm" in capsys.readouterr().out
    # A simulated run never becomes the real arm's calibration.
    assert cli.cmd_sag_probe(cli.build_parser().parse_args(["sag-probe", "--sim"])) == 0
    assert not active.exists()


# ---- the correction in the controller ----------------------------------------------------

def _goto_on_saggy_arm(kin, tmp_path, *, compensate: bool):
    from dume.config import ControllerConfig
    from dume.service import DumeArm

    grid = np.linspace(0.05, 0.25, 21)
    curve_file = tmp_path / "sag.json"
    curve_file.write_text(json.dumps({"reach": grid.tolist(), "droop": [true_droop(r) for r in grid]}))
    cfg = ControllerConfig(sag_file=str(curve_file), sag_compensation=compensate)
    fake = sag.SaggyArm(kin, true_droop, desk_z=-1.0, initial_joints=sag.solve_down(kin, 0.22, 0.05))
    goal = kin.fk(sag.solve_down(kin, 0.22, 0.0))
    with DumeArm(config=cfg, arm=fake) as arm:
        arm.goto(goal)
        return fake.true_tip(), goal[:3, 3], arm.controller


def test_goto_lands_at_the_asked_height_with_the_curve(kin, tmp_path):
    tip, asked, ctrl = _goto_on_saggy_arm(kin, tmp_path, compensate=True)
    assert ctrl.sag_curve is not None
    assert tip[2] == pytest.approx(asked[2], abs=5e-4)
    assert tip[0] == pytest.approx(asked[0], abs=5e-4)


def test_goto_droops_without_it(kin, tmp_path):
    tip, asked, ctrl = _goto_on_saggy_arm(kin, tmp_path, compensate=False)
    assert ctrl.sag_curve is None
    assert asked[2] - tip[2] > 0.003


def test_no_curve_file_means_no_correction(kin, tmp_path):
    from dume.config import ControllerConfig
    from dume.controller import Controller

    cfg = ControllerConfig(sag_file=str(tmp_path / "missing.json"))
    assert Controller(cfg, sag.SaggyArm(kin, true_droop), kin).sag_curve is None


def test_the_test_suite_never_reads_the_real_curve():
    from dume.config import ControllerConfig

    assert ControllerConfig().sag_file == ""  # conftest points DUME_SAG_FILE at nothing
