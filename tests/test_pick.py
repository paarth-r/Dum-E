"""Seeing an object on the mat and picking it: synthetic pictures through the real lens model
and camera pose, and the grasp sequence on a fake arm."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from dume import intrinsics, pick, sag  # noqa: E402
from dume.kinematics import Kinematics  # noqa: E402

W, H = 1280, 800


@pytest.fixture(scope="module")
def view():
    intr = intrinsics.Intrinsics.from_values(
        [[908.9, 0, 675.4], [0, 909.5, 352.1], [0, 0, 1]], [0.0436, -0.0615, -0.0003, -0.0005, 0.0001], (W, H))
    return pick.MatView(intr, pick.CameraPose.right_mount_from_cad())


@pytest.fixture(scope="module")
def kin():
    return Kinematics()


def scene(view, objects=()):
    """A mat that shades from dark to lighter across the picture, with upright cylinders
    (x, y, diameter, height, BGR colour) standing on it."""
    v, u = np.mgrid[0:H, 0:W]
    shade = 45 + 35 * (u / W) + 15 * (v / H)
    img = np.stack([shade + 6, shade, shade - 4], axis=-1)
    img += np.random.default_rng(0).normal(0, 2.0, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    for x, y, dia, height, colour in objects:
        ang = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        ring = np.column_stack([x + dia / 2 * np.cos(ang), y + dia / 2 * np.sin(ang)])
        pts = np.vstack([np.column_stack([ring, np.full(40, view.mat_z)]),
                         np.column_stack([ring, np.full(40, view.mat_z + height)])])
        cv2.fillConvexPoly(img, cv2.convexHull(view.to_pixels(pts).astype(np.int32)), colour)
    return img


def test_pixels_and_mat_points_round_trip(view):
    pts = np.array([[0.15, 0.0, view.mat_z], [0.25, -0.04, view.mat_z], [0.2, 0.04, view.mat_z]])
    np.testing.assert_allclose(view.on_plane(view.to_pixels(pts)), pts, atol=2e-4)


def test_an_empty_shaded_mat_has_nothing_on_it(view):
    assert pick.detect(scene(view), view) == []


@pytest.mark.parametrize("x,y,dia,height", [(0.18, 0.0, 0.03, 0.04), (0.24, -0.02, 0.04, 0.06), (0.17, 0.03, 0.025, 0.02)])
def test_an_object_is_found_where_it_stands_with_about_the_right_size(view, x, y, dia, height):
    found = pick.detect(scene(view, [(x, y, dia, height, (60, 90, 220))]), view)
    assert len(found) == 1
    d = found[0]
    np.testing.assert_allclose(d.center, [x, y], atol=0.008)
    assert d.width == pytest.approx(dia, rel=0.3)
    assert d.height == pytest.approx(height, rel=0.4)
    assert not d.problem


def test_objects_come_nearest_first_and_unpickable_ones_say_why(view):
    # Side by side as the camera sees them (one behind the other would merge into one blob).
    found = pick.detect(scene(view, [(0.26, -0.03, 0.03, 0.04, (220, 220, 220)),
                                     (0.19, 0.05, 0.075, 0.03, (40, 200, 60))]), view)
    assert len(found) == 2 and found[0].reach < found[1].reach
    assert "too wide" in found[0].problem and not found[1].problem


def _jaws(kin, plan, d):
    """Where the planned grasp puts the fixed jaw relative to the object's centre (along and
    across the gap direction it was aimed in), the angle between the gap and ``d.axis`` (deg),
    and the tip pose."""
    T = kin.fk(pick._pose(kin, plan, plan.z_grasp, plan.open))
    gap = -T[:2, 0] / np.linalg.norm(T[:2, 0])       # fixed jaw -> moving jaw, on the mat
    off = T[:2, 3] - d.center
    along, across = off @ gap, off @ np.array([-gap[1], gap[0]])
    angle = None if d.axis is None else np.degrees(np.arcsin(abs(gap[0] * d.axis[1] - gap[1] * d.axis[0])))
    return along, across, angle, T


def test_a_detection_knows_which_way_its_width_runs(view):
    d = pick.detect(scene(view, [(0.2, -0.03, 0.03, 0.04, (60, 90, 220))]), view)[0]
    sight = d.contact - view.pose.t[:2]
    sight /= np.linalg.norm(sight)
    assert np.linalg.norm(d.axis) == pytest.approx(1.0)
    assert abs(d.axis @ sight) < np.sin(np.radians(5))


def test_the_plan_puts_the_gripper_over_the_object_and_never_into_the_mat(view, kin):
    d = pick.detect(scene(view, [(0.2, -0.03, 0.03, 0.04, (60, 90, 220))]), view)[0]
    plan = pick.plan_grasp(d, kin)
    along, across, angle, T = _jaws(kin, plan, d)
    # The tip (the fixed jaw) is beside the object on the line its width runs along, and the
    # moving jaw closes toward it across that width.
    assert along == pytest.approx(-(d.width / 2 + pick.BACK_OFF), abs=0.002) and abs(across) < 0.002
    assert angle < 2.0 and abs(plan.roll) <= 95.0
    assert plan.open == 100.0
    assert T[2, 2] < -0.99  # pointing straight down
    assert T[2, 3] == pytest.approx(plan.z_grasp, abs=0.001)
    assert plan.z_grasp - sag.JAW_PAST_TIP >= pick.MAT_Z + 0.003 - 1e-9
    assert plan.z_hover > plan.z_grasp + 0.02
    d.problem = "too wide"
    with pytest.raises(ValueError):
        pick.plan_grasp(d, kin)


def test_a_far_object_is_reached_by_leaning_the_gripper_forward(view, kin):
    d = pick.detect(scene(view, [(0.33, 0.02, 0.03, 0.04, (60, 90, 220))]), view)[0]
    assert not d.problem and d.reach > 0.27          # beyond what the arm reaches pointing straight down
    plan = pick.plan_grasp(d, kin)
    assert plan.pitch < 90
    along, across, angle, T = _jaws(kin, plan, d)
    assert along == pytest.approx(-(d.width / 2 + pick.BACK_OFF), abs=0.002) and abs(across) < 0.002
    assert angle < 2.0
    assert T[2, 3] == pytest.approx(plan.z_grasp, abs=0.001) and T[2, 3] > pick.MAT_Z + 0.003


def test_without_a_width_direction_the_jaws_open_along_the_line_from_the_base(view, kin):
    d = pick.detect(scene(view, [(0.2, -0.03, 0.03, 0.04, (60, 90, 220))]), view)[0]
    d.axis = None
    plan = pick.plan_grasp(d, kin)
    T = kin.fk(pick._pose(kin, plan, plan.z_grasp, plan.open))
    axis = np.array(sag._pan_axis_xy(kin))
    out = (d.center - axis) / np.linalg.norm(d.center - axis)
    along, across = (T[:2, 3] - d.center) @ out, (T[:2, 3] - d.center) @ np.array([-out[1], out[0]])
    assert along == pytest.approx(-(d.width / 2 + pick.BACK_OFF), abs=0.002) and abs(across) < 0.002
    assert abs(plan.roll) < 5.0


@pytest.mark.parametrize("deg", [0.0, 45.0, 90.0, 135.0])
def test_the_jaws_turn_to_whichever_way_the_width_runs(view, kin, deg):
    d = pick.detect(scene(view, [(0.2, 0.0, 0.03, 0.04, (60, 90, 220))]), view)[0]
    d.axis = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
    plan = pick.plan_grasp(d, kin)
    along, across, angle, _ = _jaws(kin, plan, d)
    assert along == pytest.approx(-(d.width / 2 + pick.BACK_OFF), abs=0.002) and abs(across) < 0.002
    assert angle < 2.0
    lo, hi = kin.joint_limits_deg()[4]
    assert lo + 3.0 <= plan.roll <= hi - 3.0 and abs(plan.roll) <= 95.0


def test_the_workspace_is_the_reachable_ring_cut_to_the_mat(kin):
    ring = pick.workspace_outline(kin)
    axis = np.array(sag._pan_axis_xy(kin))
    r = np.linalg.norm(ring - axis, axis=1)
    assert r.max() == pytest.approx(pick.REACH[1] + pick.BACK_OFF + 0.01, abs=1e-6) and r.min() > 0.1
    assert ring[:, 1].min() == pytest.approx(pick.WORKSPACE["y"][0]) and ring[:, 1].max() > 0.3
    assert ring[:, 0].max() > 0.37                   # far more than the old 28.5 cm strip


class FakeArm:
    """Records what it is sent. Its jaws lag the command a little and cannot close past
    ``stops_at`` (an object between them; None = nothing there)."""

    def __init__(self, stops_at=None):
        self.sent, self.stops_at, self.jaw = [], stops_at, 100.0

    def write_joints(self, q):
        q = np.array(q, float)
        self.sent.append(q)
        self.jaw += np.clip(q[5] - self.jaw, -12.0, 12.0)   # the jaw takes several ticks to get there
        if self.stops_at is not None:
            self.jaw = max(self.jaw, self.stops_at)

    def read_joints(self):
        return np.r_[self.sent[-1][:5], self.jaw]

    def read_loads(self):
        if self.stops_at is None:
            return np.array([0, 0, 0, 0, 0, 32.0])
        # Like the real servo: pushes harder the further short of the command it is held, up to its limit.
        return np.array([0, 0, 0, 0, 0, min(500.0, 32.0 + 54.0 * max(self.jaw - self.sent[-1][5], 0.0))])


def test_the_arm_waits_for_the_jaws_to_stop_before_lifting(view, kin):
    d = pick.detect(scene(view, [(0.2, 0.0, 0.03, 0.04, (60, 90, 220))]), view)[0]
    plan = pick.plan_grasp(d, kin)
    io = FakeArm(stops_at=38.0)
    pick.run_grasp(io, kin, plan, pick.LOOK_POSE, realtime=False, lift_hold_s=0.1, put_back=False)
    sent = np.array(io.sent)
    z = np.array([kin.fk(q)[2, 3] for q in sent])
    at_bottom = np.nonzero(z < plan.z_grasp + 1e-4)[0]
    closing_cmd_done = np.nonzero(sent[:, 5] <= plan.closed + 1e-9)[0][0]
    assert at_bottom[-1] - closing_cmd_done >= 10      # it stayed down well after commanding closed
    assert plan.held and plan.grip_load == 500.0 and sent[-1][5] == plan.closed


def test_jaws_that_shut_on_nothing_mean_no_lift_and_no_carry(view, kin):
    d = pick.detect(scene(view, [(0.2, 0.0, 0.03, 0.04, (60, 90, 220))]), view)[0]
    plan = pick.plan_grasp(d, kin)
    io = FakeArm(stops_at=None)
    end = pick.run_grasp(io, kin, plan, pick.LOOK_POSE, realtime=False, put_back=False)
    assert not plan.held and plan.grip_at == pytest.approx(plan.closed)
    assert end[5] == plan.open and kin.fk(end)[2, 3] == pytest.approx(plan.z_hover, abs=1e-3)


@pytest.mark.parametrize("pos,load,held", [
    (5, 32, False), (6, 56, False), (5, 0, False),          # shut on nothing (real readings)
    (7, 140, True),                                          # the thin Lego piece that was misread
    (10, 320, True), (16, 500, True), (32, 500, True),       # ordinary objects
])
def test_real_gripper_readings_are_judged_correctly(pos, load, held):
    assert pick.is_held(pos, load) is held


def test_a_thin_object_that_lets_the_jaws_nearly_shut_still_counts_as_held(view, kin):
    d = pick.detect(scene(view, [(0.2, 0.0, 0.03, 0.04, (60, 90, 220))]), view)[0]
    plan = pick.plan_grasp(d, kin)
    io = FakeArm(stops_at=7.0)
    end = pick.run_grasp(io, kin, plan, pick.LOOK_POSE, realtime=False, lift_hold_s=0.1, put_back=False)
    assert plan.held and plan.grip_at == pytest.approx(7.0) and end[5] == plan.closed


def test_the_grasp_closes_at_the_bottom_lifts_and_puts_back(view, kin):
    d = pick.detect(scene(view, [(0.2, 0.0, 0.03, 0.04, (60, 90, 220))]), view)[0]
    plan = pick.plan_grasp(d, kin)
    io = FakeArm(stops_at=38.0)
    pick.run_grasp(io, kin, plan, pick.LOOK_POSE, realtime=False, lift_hold_s=0.1)
    assert plan.held and plan.grip_at == pytest.approx(38.0)
    z = np.array([kin.fk(q)[2, 3] for q in io.sent])
    grip = np.array([q[5] for q in io.sent])
    closing = np.nonzero(np.diff(grip) < -1)[0]
    assert z[closing].max() < plan.z_grasp + 1e-3            # the jaws only close at the bottom
    lifted = np.nonzero((grip < 10) & (z > plan.z_hover - 1e-3))[0]
    assert lifted.size > 0                                   # it was carried up closed
    assert grip[-1] == pytest.approx(plan.open) and z[-1] == pytest.approx(plan.z_hover, abs=1e-3)
    assert z.min() > pick.MAT_Z                              # the tip frame never reached the mat
    assert np.max(np.abs(np.diff(np.array(io.sent)[:, :5], axis=0))) < 3.5  # no jumps between ticks


def test_looking_only_lifts_the_arm_it_does_not_swing_the_base(kin):
    from dume import gravity_sweep as gs

    at = np.array([-70.0, 20.0, 40.0, 30.0, 0.0, 100.0])
    q = pick.look_pose(at)
    assert q[0] == -70.0 and q[5] == 100.0                       # same heading, jaws untouched
    np.testing.assert_allclose(q[1:5], pick.LOOK_POSE[1:5])
    heights = [p[2] for p in gs._frame_positions(kin, q).values()]
    assert min(gs._frame_positions(kin, q)[f][2] for f in gs.CHAIN_FRAMES) > 0.15, heights  # above the camera's view


def test_carry_and_drop_keeps_hold_until_it_is_down_in_the_box(view, kin):
    class Log:
        def __init__(self):
            self.sent = []

        def write_joints(self, q):
            self.sent.append(np.array(q, float))

    d = pick.detect(scene(view, [(0.2, 0.0, 0.03, 0.04, (60, 90, 220))]), view)[0]
    plan = pick.plan_grasp(d, kin)
    drop = np.array([-89.0, -28.1, 16.6, 90.3, 0.0, 4.2])   # the pose saved on the real arm
    start = pick._pose(kin, plan, plan.z_hover, plan.closed)
    io = Log()
    end = pick.run_carry_and_drop(io, kin, plan, start, drop, lower=0.04, realtime=False)
    sent = np.array(io.sent)
    z = np.array([kin.fk(q)[2, 3] for q in sent])
    opening = np.nonzero(np.diff(sent[:, 5]) > 1)[0]
    z_drop = kin.fk(drop)[2, 3]
    assert z[opening].max() < z_drop - 0.035                  # it only lets go once lowered
    assert np.all(sent[: opening[0], 5] <= plan.closed + 1e-9)  # and held on all the way there
    low = kin.fk(sent[opening[0]])
    np.testing.assert_allclose(low[:2, 3], kin.fk(drop)[:2, 3], atol=0.004)  # straight down
    np.testing.assert_allclose(end[:5], drop[:5])
    assert end[5] == plan.open
    assert np.max(np.abs(np.diff(sent[:, :5], axis=0))) < 3.5  # no jumps between ticks
