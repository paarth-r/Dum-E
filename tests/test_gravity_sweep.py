"""Automated gravity sweep: workspace rules, pose choice, planning, and the fit."""

import numpy as np
import pytest

from dume import gravity_sweep as gs
from dume.kinematics import Kinematics


@pytest.fixture(scope="module")
def kin():
    return Kinematics()


@pytest.fixture(scope="module")
def poses(kin):
    return gs.choose_poses(kin, 12)


def test_ready_pose_is_inside_the_workspace(kin):
    assert gs.check_pose(kin, gs.READY) is None


@pytest.mark.parametrize(
    "q, reason",
    [
        ([20, 0, 60, 0, 0, 4], "pan"),            # anything off pan 0 (the monitor is on the left)
        ([0, -90, 0, 0, 0, 4], "behind"),         # upper arm laid back = extending backward
        ([0, 60, 0, 0, 0, 4], "desk"),            # reaching down into the desk
        ([0, -90, 90, 0, 0, 4], "limit"),         # too close to the elbow's software limit
    ],
)
def test_check_pose_rejects_unsafe_poses(kin, q, reason):
    msg = gs.check_pose(kin, np.array(q, float))
    assert msg is not None and reason in msg


def test_straight_up_is_allowed(kin):
    assert gs.check_pose(kin, np.array([0, 0, -80, 0, 0, 4.0])) is None


def test_chosen_poses_are_safe_pan_zero_and_spread(kin, poses):
    assert len(poses) == 12
    for q in poses:
        assert q[0] == 0.0 and q[4] == 0.0
        for s in (-1, 0, 1):
            assert gs.check_pose(kin, q + s * gs._approach_offset(5.0)) is None
    tau = np.array([kin.gravity_torques(q) for q in poses])
    assert np.ptp(tau[:, 1]) > 0.6   # shoulder_lift spread, N*m
    assert np.ptp(tau[:, 2]) > 0.3   # elbow_flex


def test_plan_visits_each_pose_from_both_sides_on_safe_segments(kin, poses):
    wps = gs.plan(kin, poses, gs.READY)
    meas = [(w.pose_index, w.approach) for w in wps if w.measure]
    assert sorted(meas) == sorted((i, s) for i in range(len(poses)) for s in (+1, -1))
    prev = gs.READY
    for w in wps:
        assert gs.segment_ok(kin, prev, w.q)
        prev = w.q
    assert np.allclose(wps[-1].q, gs.READY)


def test_plan_refuses_a_start_with_no_safe_path(kin, poses):
    stowed_on_left = np.array([-91.4, 103.6, -97.5, 24.4, 6.7, 4.6])
    with pytest.raises(ValueError):
        gs.plan(kin, poses, stowed_on_left)


def test_move_slow_respects_speed_and_ends_on_target():
    sent = []

    class IO:
        def write_joints(self, q):
            sent.append(np.asarray(q, float).copy())

    gs.move_slow(IO(), np.zeros(6), np.array([0, 10, -5, 0, 0, 0.0]), speed_dps=25, dt=0.02, realtime=False)
    steps = np.diff(np.array([np.zeros(6)] + sent), axis=0)
    assert np.max(np.abs(steps)) <= 25 * 0.02 + 1e-9
    assert np.allclose(sent[-1], [0, 10, -5, 0, 0, 0])


def test_move_slow_stops_on_abort():
    n = {"w": 0}

    class IO:
        def write_joints(self, q):
            n["w"] += 1

    done = gs.move_slow(IO(), np.zeros(6), np.full(6, 30.0), speed_dps=25, dt=0.02,
                        realtime=False, abort=lambda: n["w"] >= 3)
    assert done is False and n["w"] == 3


class FrictionServo:
    """Perfect tracking; load = scale*tau + offset, plus friction that depends on which way
    the joint last moved (the servo comes to rest on the far side of its friction band)."""

    def __init__(self, kin, q0, *, scale, offset, friction):
        self.kin, self.q = kin, np.asarray(q0, float).copy()
        self.scale, self.offset, self.friction = scale, offset, friction
        self.dirn = np.zeros(6)

    def write_joints(self, q):
        q = np.asarray(q, float)
        d = np.sign(q - self.q)
        self.dirn = np.where(d != 0, d, self.dirn)
        self.q = q.copy()

    def read_joints(self):
        return self.q.copy()

    def read_loads(self):
        return self.scale * self.kin.gravity_torques(self.q) + self.offset + self.friction * self.dirn


def test_run_and_fit_recover_scale_offset_and_friction(kin, poses):
    io = FrictionServo(kin, gs.READY, scale=-105.0, offset=8.0, friction=20.0)
    wps = gs.plan(kin, poses, gs.READY)
    samples = gs.run(io, kin, wps, gs.READY, settle_s=0.1, sample_s=0.1, realtime=False)
    assert len(samples) == 2 * len(poses)
    f = gs.fit(samples)
    for jf in f.joints:
        assert jf.scale == pytest.approx(-105.0, rel=1e-3)
        assert jf.offset == pytest.approx(8.0, abs=0.5)
        assert jf.friction == pytest.approx(20.0, abs=0.5)
    assert f.shared_scale == pytest.approx(-105.0, rel=1e-3)


def test_fit_with_too_few_poses_reports_nan(kin, poses):
    io = FrictionServo(kin, gs.READY, scale=-100.0, offset=0.0, friction=0.0)
    wps = gs.plan(kin, poses[:2], gs.READY)
    f = gs.fit(gs.run(io, kin, wps, gs.READY, settle_s=0.02, sample_s=0.02, realtime=False))
    assert all(np.isnan(jf.scale) for jf in f.joints)
