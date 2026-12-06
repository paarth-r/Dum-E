"""``read_loads`` on every ArmIO, plus the drive_mode sign guard (force-sensing SP1)."""

import numpy as np
import pytest

from dume.arm import MOTOR_ORDER, SimArm, SO101Arm, assert_zero_drive_modes


class _Bus:
    def __init__(self, load, voltage=120):
        self.load, self.voltage = load, voltage
        self.calls = []

    def sync_read(self, name, motors=None, *, normalize=True):
        self.calls.append((name, list(motors), normalize))
        if name == "Present_Load":
            return {m: self.load[m] for m in motors}
        if name == "Present_Voltage":
            return {m: self.voltage for m in motors}
        raise AssertionError(name)


class _Robot:
    def __init__(self, bus):
        self.bus = bus


def test_sim_arm_loads_default_to_zero():
    arm = SimArm()
    loads = arm.read_loads()
    assert loads.shape == (6,)
    assert np.all(loads == 0.0)


def test_sim_arm_loads_come_from_injected_source():
    arm = SimArm(load_source=lambda q: np.arange(6.0) * 10 + q[1])
    arm.write_joints([0, -20, 20, 0, 0, 50])
    assert np.allclose(arm.read_loads(), [-20, -10, 0, 10, 20, 30])


def test_so101_read_loads_returns_raw_signed_units_in_motor_order():
    load = {m: v for m, v in zip(MOTOR_ORDER, [5, -420, 310, -12, 0, 77])}
    bus = _Bus(load)
    arm = SO101Arm("/dev/null", "test")
    arm._robot = _Robot(bus)
    assert np.array_equal(arm.read_loads(), [5, -420, 310, -12, 0, 77])
    # Raw: Present_Load is not in lerobot's normalized_data, so normalisation must be off.
    assert bus.calls == [("Present_Load", MOTOR_ORDER, False)]


def test_so101_read_voltage_is_volts():
    bus = _Bus({}, voltage=123)  # register unit is 0.1 V
    arm = SO101Arm("/dev/null", "test")
    arm._robot = _Robot(bus)
    assert arm.read_voltage() == pytest.approx(12.3)


def _calib(drive_modes):
    class C:
        def __init__(self, dm):
            self.drive_mode = dm
    return {m: C(dm) for m, dm in zip(MOTOR_ORDER, drive_modes)}


def test_drive_mode_guard_passes_on_all_zero():
    assert_zero_drive_modes(_calib([0] * 6))


def test_drive_mode_guard_names_the_inverted_motor():
    with pytest.raises(RuntimeError, match="elbow_flex"):
        assert_zero_drive_modes(_calib([0, 0, 1, 0, 0, 0]))


def test_pybullet_arm_loads_hold_gravity():
    """Holding a pose under physics, the applied motor torque on shoulder_lift is non-zero and
    has the sign of the modelled gravity torque — the sim is a truth source for the estimator."""
    pytest.importorskip("pybullet")
    from dume.kinematics import Kinematics
    from dume.poses import HOME_JOINTS
    from dume.sim_world import PyBulletArm, SimRenderer

    renderer = SimRenderer(gui=False, dynamic=True)  # gravity is only on in dynamic mode
    try:
        arm = PyBulletArm(renderer)
        arm.connect()
        for _ in range(25):
            arm.write_joints(HOME_JOINTS)
        loads = arm.read_loads()
        tau_g = Kinematics().gravity_torques(arm.read_joints())
        assert loads.shape == (6,)
        assert abs(loads[1]) > 0.05
        assert np.sign(loads[1]) == np.sign(tau_g[1])
    finally:
        renderer.disconnect()


def test_mixed_firmware_warns_and_reads_each_version_separately(capsys):
    """A spare motor on newer firmware must not block connect, and must never share a group
    read with the others (its reply timing corrupts theirs; lerobot hard-fails on both)."""
    from lerobot.motors.feetech import FeetechMotorsBus

    from dume.arm import tolerate_mixed_firmware

    saved = (FeetechMotorsBus._assert_same_firmware, FeetechMotorsBus._sync_read)
    calls = []

    def fake_sync_read(self, addr, length, motor_ids, **kwargs):
        calls.append(list(motor_ids))
        return {i: 100 + i for i in motor_ids}, 0

    FeetechMotorsBus._sync_read = fake_sync_read
    try:
        tolerate_mixed_firmware()
        tolerate_mixed_firmware()  # idempotent

        class _Bus:
            ids = [1, 2, 3, 4]
            fw = {1: "3.9", 2: "3.9", 3: "3.10", 4: "3.9"}

            def _read_firmware_version(self, ids, raise_on_error=False):
                return dict(self.fw)

            def _is_comm_success(self, comm):
                return comm == 0

        bus = _Bus()
        FeetechMotorsBus._assert_same_firmware(bus)  # must not raise
        err = capsys.readouterr().err
        assert "3.10" in err and "firmware" in err

        values, comm = FeetechMotorsBus._sync_read(bus, 56, 2, [1, 2, 3, 4], num_retry=0)
        assert calls == [[1, 2, 4], [3]]
        assert values == {1: 101, 2: 102, 3: 103, 4: 104} and list(values) == [1, 2, 3, 4]
        assert comm == 0

        calls.clear()
        FeetechMotorsBus._sync_read(bus, 56, 2, [1, 2])  # one version in the request: one read
        assert calls == [[1, 2]]

        class _Same(_Bus):
            fw = {1: "3.9", 2: "3.9", 3: "3.9", 4: "3.9"}

        same = _Same()
        FeetechMotorsBus._assert_same_firmware(same)
        assert capsys.readouterr().err == ""
        calls.clear()
        FeetechMotorsBus._sync_read(same, 56, 2, [1, 2, 3, 4])
        assert calls == [[1, 2, 3, 4]]
    finally:
        FeetechMotorsBus._assert_same_firmware, FeetechMotorsBus._sync_read = saved


def test_joint_trim_shifts_readings_and_commands_in_opposite_directions(tmp_path):
    """True angle = servo angle + trim: reads add it, writes take it off, so a pose read back
    and re-sent lands on the same servo position."""
    import json

    import numpy as np

    from dume.arm import MOTOR_ORDER, SO101Arm, load_joint_trim

    f = tmp_path / "trim.json"
    f.write_text(json.dumps({"elbow_flex": -7.3}))
    trim = load_joint_trim(f)
    assert trim[MOTOR_ORDER.index("elbow_flex")] == -7.3 and np.count_nonzero(trim) == 1
    assert not load_joint_trim("").any() and not load_joint_trim(tmp_path / "missing.json").any()

    class FakeRobot:
        def __init__(self):
            self.sent = None

        def get_observation(self):
            return {f"{m}.pos": 10.0 for m in MOTOR_ORDER}

        def send_action(self, action):
            self.sent = action

    arm = SO101Arm("/dev/null", "x", joint_trim=trim)
    arm._robot = FakeRobot()
    q = arm.read_joints()
    assert q[2] == 10.0 - 7.3 and q[1] == 10.0
    arm.write_joints(q)
    assert arm._robot.sent["elbow_flex.pos"] == 10.0


def test_the_test_suite_never_reads_a_real_joint_trim():
    from dume.config import ControllerConfig

    assert ControllerConfig().joint_trim_file == ""
