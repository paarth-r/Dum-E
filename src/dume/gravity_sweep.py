"""Automated gravity sweep: drive the arm through a fixed set of poses and measure servo load.

The force-sensing calibration needs the arm *still* at many poses whose gravity torques differ,
so the fit ``load = a * tau_model + b`` can separate the unit conversion ``a`` from an offset
``b``. Gearbox friction lets a servo come to rest anywhere inside a band around the true
gravity load, so every pose is approached twice: once from above and once from below. The
mean of the two readings is the gravity load; half their gap is the friction band.

Workspace rules (Paarth's desk, 2026-11-29): shoulder_pan stays at 0 for every measured pose
(the monitor is on the left, so nothing extends sideways); a long reach must point forward or
up, never backward or below level; every link stays above the desk. Moves are slow
joint-space lines, checked for safety along their whole length; a segment that fails is
routed through the folded READY pose (where the ``unstow`` macro ends).
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field, asdict

import numpy as np

# Joint order everywhere: arm.MOTOR_ORDER (pan, lift, elbow, wrist_flex, wrist_roll, gripper).
FIT_JOINTS = (1, 2, 3)  # shoulder_lift, elbow_flex, wrist_flex: the joints gravity loads
READY = np.array([0.0, -18.0, 43.0, 63.0, 0.0, 4.0])  # end of the `unstow` macro, pan zeroed

CHAIN_FRAMES = ("lower_arm_link", "wrist_link", "gripper_link", "gripper_frame_link")
SHOULDER_FRAME = "upper_arm_link"
TIP_FRAME = "gripper_frame_link"


@dataclass(frozen=True)
class Workspace:
    # Heights are in the URDF base frame, whose z=0 is NOT the desk: on the real arm the
    # gripper tip sits at z=+0.003 in the `start` pose and z=-0.034 when stowed, so the desk
    # is at or below -0.034. The tip keeps >=3.4 cm above the lowest point it already reaches.
    z_min_tip: float = 0.0       # m, gripper_frame_link
    z_min: float = 0.02          # m, every other chain frame
    x_min: float = -0.02         # m: nothing behind the base
    pan_tol: float = 1.0         # deg: measured poses keep pan at 0
    long_reach: float = 0.75     # fraction of max reach that counts as "extended"
    min_elev: float = -20.0      # deg: an extended arm may point at most this far below level
    limit_margin: float = 8.0    # deg kept from every software joint limit


def _frame_positions(kin, q) -> dict[str, np.ndarray]:
    kin._set_state(q)
    robot = kin._kin.robot
    return {f: np.asarray(robot.get_T_world_frame(f))[:3, 3].copy()
            for f in (*CHAIN_FRAMES, SHOULDER_FRAME)}


def max_reach(kin) -> float:
    p = _frame_positions(kin, np.zeros(6))
    return float(np.linalg.norm(p[TIP_FRAME] - p[SHOULDER_FRAME]))


def check_pose(kin, q, ws: Workspace = Workspace(), *, require_pan_zero: bool = True,
               reach: float | None = None) -> str | None:
    """None if ``q`` is inside the workspace rules, else a short reason it is not."""
    q = np.asarray(q, dtype=float)
    lim = kin.joint_limits_deg()
    for j in range(1, 4):
        if not (lim[j, 0] + ws.limit_margin <= q[j] <= lim[j, 1] - ws.limit_margin):
            return f"joint {j} within {ws.limit_margin} deg of its limit"
    if require_pan_zero and abs(q[0]) > ws.pan_tol:
        return "pan not at 0"
    p = _frame_positions(kin, q)
    for f in CHAIN_FRAMES:
        if p[f][2] < (ws.z_min_tip if f == TIP_FRAME else ws.z_min):
            return f"{f} below the desk margin"
        if p[f][0] < ws.x_min:
            return f"{f} behind the base"
    d = p[TIP_FRAME] - p[SHOULDER_FRAME]
    r = float(np.linalg.norm(d))
    reach = max_reach(kin) if reach is None else reach
    if r > ws.long_reach * reach:
        elev = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
        if d[0] < 0 and elev < 80:
            return "extended backward"
        if elev < ws.min_elev:
            return "extended below level"
    return None


def segment_ok(kin, a, b, ws: Workspace = Workspace(), *, step_deg: float = 2.0, reach=None) -> bool:
    """True if every point on the straight joint-space line a->b passes ``check_pose``.

    Pan is not required to be 0 along the way (the stow/unstow side is handled by macros), but
    a segment that rotates pan is never planned by this module.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(2, int(np.ceil(np.max(np.abs(b[:5] - a[:5])) / step_deg)) + 1)
    reach = max_reach(kin) if reach is None else reach
    return all(check_pose(kin, a + (b - a) * t, ws, require_pan_zero=False, reach=reach) is None
               for t in np.linspace(0.0, 1.0, n))


def choose_poses(kin, n: int = 12, ws: Workspace = Workspace(), *, approach_deg: float = 5.0):
    """Pick ``n`` safe poses whose (lift, elbow, wrist) gravity torques are as spread as possible.

    Greedy farthest-point selection over a joint grid, in torque space. A pose qualifies only
    if it and both approach points (+/- ``approach_deg`` on the fit joints) are safe.
    """
    reach = max_reach(kin)
    cands, taus = [], []
    for lift in range(-90, 91, 10):
        for elbow in range(-90, 91, 10):
            for wrist in (-60, -30, 0, 30, 60):
                q = np.array([0.0, lift, elbow, wrist, 0.0, READY[5]])
                ok = all(check_pose(kin, q + s * _approach_offset(approach_deg), ws, reach=reach) is None
                         for s in (-1.0, 0.0, 1.0))
                if ok:
                    cands.append(q)
                    taus.append(kin.gravity_torques(q)[list(FIT_JOINTS)])
    if not cands:
        return []
    T = np.array(taus)
    T = (T - T.mean(0)) / (T.std(0) + 1e-9)
    chosen = [int(np.argmax(np.linalg.norm(T, axis=1)))]
    dist = np.linalg.norm(T - T[chosen[0]], axis=1)
    while len(chosen) < min(n, len(cands)):
        i = int(np.argmax(dist))
        chosen.append(i)
        dist = np.minimum(dist, np.linalg.norm(T - T[i], axis=1))
    poses = [cands[i] for i in chosen]
    poses.sort(key=lambda q: (q[1], q[2], q[3]))  # sweep order: short hops between neighbours
    return poses


def _approach_offset(deg: float) -> np.ndarray:
    off = np.zeros(6)
    off[list(FIT_JOINTS)] = deg
    return off


@dataclass
class Waypoint:
    q: np.ndarray
    measure: bool = False
    pose_index: int = -1
    approach: int = 0  # +1 came from above (joint angles larger), -1 from below


def plan(kin, poses, start, ws: Workspace = Workspace(), *, approach_deg: float = 5.0) -> list[Waypoint]:
    """Waypoints from ``start`` through every pose (approached from both sides) back to READY.

    Any hop whose straight line is unsafe goes via READY. Raises if even that is unsafe.
    """
    reach = max_reach(kin)
    off = _approach_offset(approach_deg)
    out: list[Waypoint] = []
    cur = np.asarray(start, float)

    def hop(target: Waypoint):
        nonlocal cur
        if not segment_ok(kin, cur, target.q, ws, reach=reach):
            if not (segment_ok(kin, cur, READY, ws, reach=reach) and segment_ok(kin, READY, target.q, ws, reach=reach)):
                raise ValueError(f"no safe path to {np.round(target.q, 1)}")
            out.append(Waypoint(READY.copy()))
        out.append(target)
        cur = target.q

    for i, q in enumerate(poses):
        for s in (+1, -1):
            hop(Waypoint(q + s * off))
            hop(Waypoint(q.copy(), measure=True, pose_index=i, approach=s))
    hop(Waypoint(READY.copy()))
    return out


@dataclass
class Sample:
    pose_index: int
    approach: int
    target: list
    q: list
    load: list
    tau: list


def move_slow(io, q_from, q_to, *, speed_dps: float, dt: float, realtime: bool, abort=None) -> bool:
    """Straight joint-space line at ``speed_dps``; returns False if ``abort()`` fired."""
    q_from, q_to = np.asarray(q_from, float), np.asarray(q_to, float)
    span = float(np.max(np.abs(q_to[:5] - q_from[:5])))
    n = max(1, int(np.ceil(span / (speed_dps * dt))))
    for t in np.linspace(0.0, 1.0, n + 1)[1:]:
        io.write_joints(q_from + (q_to - q_from) * t)
        if realtime:
            time.sleep(dt)
        if abort is not None and abort():
            return False
    return True


def run(io, kin, waypoints, start, *, speed_dps=25.0, settle_s=1.5, sample_s=1.0, dt=0.02,
        realtime=True, abort=None, on_progress=None) -> list[Sample]:
    """Execute ``waypoints``; at each measuring waypoint hold, settle, then average load.

    The hold keeps re-sending the target every tick (the physics sim only advances on a
    write; the real servo just keeps holding).
    """
    samples: list[Sample] = []
    cur = np.asarray(start, float)
    n_meas = sum(w.measure for w in waypoints)
    for w in waypoints:
        if not move_slow(io, cur, w.q, speed_dps=speed_dps, dt=dt, realtime=realtime, abort=abort):
            break
        cur = w.q
        if not w.measure:
            continue
        for _ in range(int(round(settle_s / dt))):
            io.write_joints(w.q)
            if realtime:
                time.sleep(dt)
        qs, ls = [], []
        for _ in range(max(1, int(round(sample_s / dt)))):
            io.write_joints(w.q)
            qs.append(io.read_joints())
            ls.append(io.read_loads())
            if realtime:
                time.sleep(dt)
        q_mean = np.mean(qs, axis=0)
        samples.append(Sample(w.pose_index, w.approach, w.q.tolist(), q_mean.tolist(),
                              np.mean(ls, axis=0).tolist(), kin.gravity_torques(q_mean).tolist()))
        if on_progress is not None:
            on_progress(len(samples), n_meas, samples[-1])
        if abort is not None and abort():
            break
    return samples


@dataclass
class JointFit:
    joint: int
    scale: float          # load units per N*m (sign included)
    offset: float         # load units at zero modelled torque
    friction: float       # median half-gap between above/below approaches, load units
    sag_k: float          # deg of position error per N*m of modelled gravity
    n_poses: int
    resid_sd: float


@dataclass
class SweepFit:
    joints: list[JointFit] = field(default_factory=list)
    shared_scale: float = float("nan")

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


def fit(samples: list[Sample], joints=FIT_JOINTS) -> SweepFit:
    """Fit per-joint ``load = scale * tau + offset`` on the above/below mean at each pose."""
    by_pose: dict[int, dict[int, Sample]] = {}
    for s in samples:
        by_pose.setdefault(s.pose_index, {})[s.approach] = s
    pairs = [(v[+1], v[-1]) for v in by_pose.values() if +1 in v and -1 in v]
    out = SweepFit()
    xs_all, ys_all = [], []
    for j in joints:
        tau = np.array([(a.tau[j] + b.tau[j]) / 2 for a, b in pairs])
        load = np.array([(a.load[j] + b.load[j]) / 2 for a, b in pairs])
        gap = np.array([abs(a.load[j] - b.load[j]) / 2 for a, b in pairs])
        err = np.array([((a.q[j] - a.target[j]) + (b.q[j] - b.target[j])) / 2 for a, b in pairs])
        if len(pairs) < 3 or np.ptp(tau) < 1e-6:
            out.joints.append(JointFit(j, float("nan"), float("nan"), float("nan"), float("nan"), len(pairs), float("nan")))
            continue
        a_, b_ = np.polyfit(tau, load, 1)
        k_ = np.polyfit(tau, err, 1)[0]
        resid = load - (a_ * tau + b_)
        out.joints.append(JointFit(j, float(a_), float(b_), float(np.median(gap)), float(k_), len(pairs), float(resid.std())))
        xs_all.append(tau - tau.mean())
        ys_all.append(load - load.mean())
    if xs_all:
        x, y = np.concatenate(xs_all), np.concatenate(ys_all)
        out.shared_scale = float((x @ y) / (x @ x)) if x @ x > 0 else float("nan")
    return out
