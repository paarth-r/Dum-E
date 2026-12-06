"""Sag compensation: measure how far the tip droops across the reach, then correct for it.

The tip ends up lower than the kinematics say. Part of that the encoders see (the servo's
proportional loop stops short under load); part they cannot (link flex, horn and gearbox slop,
base tilt). Nothing here uses the gravity model: the droop is *measured* by lowering the tip
onto the desk at several reaches. The desk is flat, so any change in the commanded height at
which the tip lands is height error.

Contact is found from position, not force: above the desk the measured tip height (FK of the
measured joints) follows the commanded height one for one; on the desk it stops following. The
knee of that curve is the contact, located to well under one step by a two-segment line fit.
At the knee the commanded height carries the whole error, and the FK-of-measured height
carries only the part the encoders cannot see.

Every descent arrives from above, gripper pointing straight down, jaw closed, pan at 0. The
curve is therefore right for moves that come down onto a target, with an empty gripper.

Lengths are metres, angles degrees, joint order is ``arm.MOTOR_ORDER``. Droop is positive when
the tip sits lower than asked. See docs/superpowers/specs/2026-12-05-sag-compensation-design.md.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from dume import gravity_sweep as gs

PROBE_PITCH = 90.0      # lift + elbow + wrist_flex: the gripper points straight down
PROBE_GRIPPER = float(gs.READY[5])
MAX_CORRECTION = 0.020  # m: a curve never raises a target by more than this
DEFAULT_SAG_FILE = Path.home() / ".dume" / "sag.json"
LOAD_JOINTS = (1, 2, 3)  # shoulder_lift, elbow_flex, wrist_flex


BASE_BOTTOM_Z = -0.0024   # underside of the base in the arm's frame: the desk it is screwed to
JAW_PAST_TIP = 0.0063     # the fixed jaw's physical end, past the model's tip point


def height_error(z_contact_cmd: float, surface: float = 0.0) -> float:
    """How far above the model the real jaw tip is (m), from one touch on a surface ``surface``
    metres above the desk the base sits on. Positive: the arm is higher than it believes."""
    return (BASE_BOTTOM_Z + surface) - (z_contact_cmd - JAW_PAST_TIP)


# The "zero" pose: folded in front of the base at pan 0, just off the stops it lies on with
# torque off. `dume run` stows here on q, so releasing torque lets the arm settle, not fall.
REST_POSE = np.array([0.0, -99.5, 90.0, 74.0, 0.0, PROBE_GRIPPER])


def is_resting(q) -> bool:
    """True if the arm is folded on its stops in front of the base (torque-off rest pose)."""
    q = np.asarray(q, dtype=float)
    return bool(abs(q[0]) <= 15.0 and q[1] <= -80.0 and q[2] >= 80.0)


def rest_return_pose(q, back_off: float = 4.0) -> np.ndarray:
    """The measured rest pose, backed off its stops so folding back never pushes into them."""
    out = np.asarray(q, dtype=float).copy()
    out[1] += back_off
    out[2] -= back_off
    return out


def default_reaches() -> list[float]:
    """Tip x positions (m, base frame, pan 0) the probe visits, closest first."""
    return [round(float(x), 3) for x in np.linspace(0.12, 0.26, 8)]


# ---- geometry ----------------------------------------------------------------------------

def _pan_axis_xy(kin) -> np.ndarray:
    """Where the shoulder_pan axis crosses the xy plane: the centre of the circle the tip
    draws as pan turns."""
    cached = getattr(kin, "_sag_pan_axis", None)
    if cached is not None:
        return cached
    q = np.array(gs.READY, dtype=float)
    pts = []
    for pan in (-60.0, 0.0, 60.0):
        q[0] = pan
        pts.append(kin.fk(q)[:2, 3])
    (ax, ay), (bx, by), (cx, cy) = pts
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    ux = ((ax**2 + ay**2) * (by - cy) + (bx**2 + by**2) * (cy - ay) + (cx**2 + cy**2) * (ay - by)) / d
    uy = ((ax**2 + ay**2) * (cx - bx) + (bx**2 + by**2) * (ax - cx) + (cx**2 + cy**2) * (bx - ax)) / d
    kin._sag_pan_axis = np.array([ux, uy])
    return kin._sag_pan_axis


def reach_of(kin, position) -> float:
    """Horizontal distance (m) of a base-frame point from the pan axis."""
    p = np.asarray(position, dtype=float)
    return float(np.linalg.norm(p[:2] - _pan_axis_xy(kin)))


def solve_down(kin, x: float, z: float, *, pitch: float = PROBE_PITCH, seed=None,
               limit_margin: float = 3.0) -> np.ndarray | None:
    """Joints putting the tip at ``(x, 0, z)`` with the gripper pitched ``pitch`` deg down.

    Pan and roll are 0; lift and elbow are solved by Newton steps on FK and the wrist takes up
    the rest of the pitch. Returns None when the point is out of reach or needs a joint within
    ``limit_margin`` deg of its limit.
    """
    seed = gs.READY if seed is None else seed
    lift, elbow = float(seed[1]), float(seed[2])
    lim = kin.joint_limits_deg()

    def pose(lift_, elbow_):
        return np.array([0.0, lift_, elbow_, pitch - lift_ - elbow_, 0.0, PROBE_GRIPPER])

    def tip(lift_, elbow_):
        T = kin.fk(pose(lift_, elbow_))
        return np.array([T[0, 3], T[2, 3]])

    target = np.array([x, z], dtype=float)
    h = 0.05
    for _ in range(40):
        p = tip(lift, elbow)
        e = target - p
        if np.linalg.norm(e) < 2e-6:
            break
        J = np.column_stack([(tip(lift + h, elbow) - p) / h, (tip(lift, elbow + h) - p) / h])
        try:
            d = np.linalg.solve(J, e)
        except np.linalg.LinAlgError:
            return None
        d = np.clip(d, -10.0, 10.0)
        lift, elbow = lift + d[0], elbow + d[1]
    else:
        return None
    q = pose(lift, elbow)
    for j in (1, 2, 3):
        if not (lim[j, 0] + limit_margin <= q[j] <= lim[j, 1] - limit_margin):
            return None
    return q


# ---- knee fit ----------------------------------------------------------------------------

@dataclass
class Knee:
    found: bool
    z_cmd: float = float("nan")        # commanded tip height at contact
    z_meas: float = float("nan")       # FK-of-measured-joints tip height at contact
    slope_above: float = float("nan")  # d z_meas / d z_cmd in free air (about 1)
    slope_below: float = float("nan")  # the same once on the desk (0 to 0.5)
    rms: float = float("nan")          # fit residual, m


def tracking_start(z_meas, moved: float = 0.003) -> int:
    """Index of the first sample where the arm is really following the descent.

    The real arm arrives at the top of a descent sitting a few millimetres low and stays put
    (stiction) until the commanded height catches up with it. Those samples say nothing about
    free-air tracking, so the descent only counts from where the measured height has fallen
    ``moved`` below where it started. Returns ``len(z_meas)`` if it never has.
    """
    zm = np.asarray(z_meas, dtype=float)
    hit = np.nonzero(zm[0] - zm >= moved)[0]
    return int(hit[0]) if hit.size else int(zm.size)


def find_knee(z_cmd, z_meas, *, min_side: int = 3, min_drop: float = 0.3) -> Knee:
    """Locate the contact on a descent: the break in measured-versus-commanded height.

    Fits ``z_meas = a + b*z_cmd + c*max(k - z_cmd, 0)``, continuous at the break ``k``, trying
    ``k`` on a 0.05 mm grid with at least ``min_side`` samples either side. Contact is declared
    only if the slope falls by at least ``min_drop`` across the break (on the real arm the
    measured height keeps sinking at about half rate after landing, so the fall is near 0.5).
    """
    zc, zm = np.asarray(z_cmd, dtype=float), np.asarray(z_meas, dtype=float)
    if zc.size < 2 * min_side + 2:
        return Knee(False)
    s = np.sort(zc)
    lo, hi = s[min_side - 1], s[-min_side]
    if hi - lo < 1e-4:
        return Knee(False)
    best = None
    for k in np.arange(lo, hi + 1e-9, 5e-5):
        A = np.column_stack([np.ones_like(zc), zc, np.maximum(k - zc, 0.0)])
        coef, *_ = np.linalg.lstsq(A, zm, rcond=None)
        sse = float(np.sum((A @ coef - zm) ** 2))
        if best is None or sse < best[0]:
            best = (sse, float(k), coef)
    sse, k, (a, b, c) = best
    knee = Knee(False, k, float(a + b * k), float(b), float(b - c), math.sqrt(sse / zc.size))
    knee.found = bool(c >= min_drop and b >= 0.5)
    return knee


# ---- the probe ---------------------------------------------------------------------------

@dataclass
class Descent:
    x: float
    reach: float
    z_cmd: list = field(default_factory=list)
    z_meas: list = field(default_factory=list)
    load: list = field(default_factory=list)   # LOAD_JOINTS, raw units, per step
    stop: str = ""                             # contact | load | floor | unreachable | aborted
    skip: int = 0                              # leading samples ignored (arm not yet following)
    z_mark: float | None = None                # commanded height when a person flagged contact
    z_mark_meas: float | None = None           # FK-of-measured height at that moment
    knee: Knee = field(default_factory=lambda: Knee(False))


def _hold(io, q, seconds: float, dt: float, realtime: bool) -> None:
    for _ in range(max(1, int(round(seconds / dt)))):
        io.write_joints(q)
        if realtime:
            time.sleep(dt)


def move_line(io, kin, q_from, x1: float, z1: float, *, speed: float, dt: float, realtime: bool,
              abort=None) -> np.ndarray | None:
    """Straight Cartesian line (tip stays pointing down) from the pose ``q_from`` is at to
    ``(x1, z1)``. Returns the final joints, or None if a point was unreachable or abort fired."""
    T = kin.fk(q_from)
    x0, z0 = float(T[0, 3]), float(T[2, 3])
    n = max(1, int(math.ceil(math.hypot(x1 - x0, z1 - z0) / (speed * dt))))
    q = np.asarray(q_from, dtype=float)
    for t in np.linspace(0.0, 1.0, n + 1)[1:]:
        nxt = solve_down(kin, x0 + (x1 - x0) * t, z0 + (z1 - z0) * t, seed=q)
        if nxt is None:
            return None
        q = nxt
        io.write_joints(q)
        if realtime:
            time.sleep(dt)
        if abort is not None and abort():
            return None
    return q


def descend(io, kin, x: float, q_start, *, floor: float, step: float = 0.001,
            settle_s: float = 0.2, sample_s: float = 0.14, dt: float = 0.02, realtime: bool = True,
            overtravel: float = 0.003, load_stop: float = 150.0, baseline_n: int = 5,
            abort=None, mark=None, glide: float | None = None) -> tuple[Descent, np.ndarray]:
    """Step the tip down from ``q_start`` until it has clearly landed, or ``floor`` is reached.

    Each step settles, then averages the measured joints and loads. The descent stops once the
    measured height has fallen ``overtravel`` behind where free-air tracking would put it, or a
    loaded joint's reading has moved ``load_stop`` units off its free-air level. Returns the
    trace and the last commanded joints.

    ``mark()`` is polled every tick; the first time it returns True (a person watching saw
    the tip touch) the commanded and measured heights are recorded, and the descent stops
    ``overtravel`` below that at the latest.

    ``glide`` (m/s) replaces the step-and-settle with one continuous descent at that speed,
    sampled every tick: smoother and quicker to watch, at the cost of a small moving lag.
    """
    d = Descent(x=float(x), reach=reach_of(kin, [x, 0.0, 0.0]))
    q = np.asarray(q_start, dtype=float)
    z = float(kin.fk(q)[2, 3])
    lj = list(LOAD_JOINTS)
    if glide:
        step = glide * dt
        baseline_n = max(baseline_n, int(round(0.002 / step)))
    while True:
        def marked() -> None:
            if mark is not None and d.z_mark is None and mark():
                d.z_mark = z
                d.z_mark_meas = float(kin.fk(io.read_joints())[2, 3])

        for _ in range(0 if glide else max(1, int(round(settle_s / dt)))):
            io.write_joints(q)
            if realtime:
                time.sleep(dt)
            marked()
        qs, ls = [], []
        for _ in range(1 if glide else max(1, int(round(sample_s / dt)))):
            io.write_joints(q)
            qs.append(io.read_joints())
            ls.append(io.read_loads())
            if realtime:
                time.sleep(dt)
            marked()
        d.z_cmd.append(z)
        d.z_meas.append(float(kin.fk(np.mean(qs, axis=0))[2, 3]))
        d.load.append(np.mean(ls, axis=0)[lj].tolist())
        if abort is not None and abort():
            d.stop = "aborted"
            break
        d.skip = tracking_start(d.z_meas)
        if len(d.z_cmd) > d.skip + baseline_n:
            lag = (np.array(d.z_cmd) - np.array(d.z_meas))[d.skip:]
            if abs(lag[-1] - np.median(lag[:baseline_n])) > overtravel:
                d.stop = "contact"
                break
        if len(d.z_cmd) > baseline_n:
            loads = np.array(d.load)
            if np.max(np.abs(loads[-1] - np.median(loads[:baseline_n], axis=0))) > load_stop:
                d.stop = "load"
                break
        if d.z_mark is not None and z <= d.z_mark - overtravel + 1e-12:
            d.stop = "marked"
            break
        if z - step < floor - 1e-12:
            d.stop = "floor"
            break
        nxt = solve_down(kin, x, z - step, seed=q)
        if nxt is None:
            d.stop = "unreachable"
            break
        z, q = z - step, nxt
    d.knee = find_knee(d.z_cmd[d.skip:], d.z_meas[d.skip:])
    return d, q


def run_probe(io, kin, xs, *, start=None, z_start: float = 0.03, floor: float = -0.07,
              margin: float = 0.018, speed: float = 0.03, joint_speed_dps: float = 25.0,
              dt: float = 0.02, realtime: bool = True, abort=None, on_progress=None,
              **descend_kw) -> list[Descent]:
    """Probe the desk at each tip x in ``xs``. The arm must already be at ``start`` (READY).

    The first reach descends from ``z_start``; later ones start ``margin`` above the previous
    contact. A descent that lands before it has a free-air baseline is retried from higher up.
    Between reaches the tip travels at ``z_start``. Stops early (returning the finished
    descents) on abort or an unreachable point; ends hovering over the last reach.
    """
    start = np.array(gs.READY if start is None else start, dtype=float)
    out: list[Descent] = []
    q = solve_down(kin, xs[0], z_start, seed=start)
    if q is None:
        raise ValueError(f"cannot reach x={xs[0]} at z={z_start}")
    if not gs.move_slow(io, start, q, speed_dps=joint_speed_dps, dt=dt, realtime=realtime, abort=abort):
        return out
    kw = dict(speed=speed, dt=dt, realtime=realtime, abort=abort)
    top = z_start
    for x in xs:
        q = move_line(io, kin, q, x, z_start, **kw)
        if q is None:
            break
        d = None
        for attempt in range(3):
            q_top = move_line(io, kin, q, x, min(top + attempt * margin, z_start), **kw)
            if q_top is None:
                break
            d, q = descend(io, kin, x, q_top, floor=floor, dt=dt, realtime=realtime, abort=abort,
                           **descend_kw)
            early = d.knee.found and d.knee.z_cmd > d.z_cmd[min(d.skip, len(d.z_cmd) - 1)] - 0.004
            if d.stop == "aborted" or not (early or (d.stop in ("contact", "load") and not d.knee.found)):
                break
            if min(top + attempt * margin, z_start) >= z_start:
                break  # already started from the top; nothing higher to retry from
        up = move_line(io, kin, q, x, z_start, **kw)
        if d is None or d.stop == "aborted" or up is None:
            break
        q = up
        out.append(d)
        if on_progress is not None:
            on_progress(len(out), len(xs), d)
        if d.knee.found:
            top = min(d.knee.z_cmd + margin, z_start)
    return out


@dataclass
class SagFit:
    reach: list           # m from the pan axis, closest first
    droop: list           # m, total height error relative to the closest reach
    visible: list         # m, the part the encoders see
    invisible: list       # m, the part they cannot (flex, slop)
    z_contact_cmd: list   # commanded tip height at contact, per reach
    z_contact_meas: list  # FK-of-measured tip height at contact, per reach


def fit_probe(descents) -> SagFit:
    """Turn the descents that found the desk into a droop-versus-reach curve."""
    ds = sorted((d for d in descents if d.knee.found), key=lambda d: d.reach)
    if not ds:
        return SagFit([], [], [], [], [], [])
    cmd = np.array([d.knee.z_cmd for d in ds])
    meas = np.array([d.knee.z_meas for d in ds])
    droop, invisible = cmd - cmd[0], meas - meas[0]
    return SagFit([d.reach for d in ds], droop.tolist(), (droop - invisible).tolist(),
                  invisible.tolist(), cmd.tolist(), meas.tolist())


def save(path, fit: SagFit, descents, *, meta: dict | None = None) -> None:
    from dataclasses import asdict

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**asdict(fit), "meta": meta or {},
                                "descents": [asdict(d) for d in descents]}, indent=1))


# ---- the correction ----------------------------------------------------------------------

class SagCurve:
    """Droop (m) as a function of reach (m): linear between the measured points, constant
    outside them, never negative and never more than ``MAX_CORRECTION``."""

    def __init__(self, reach, droop):
        order = np.argsort(np.asarray(reach, dtype=float))
        self.reach = np.asarray(reach, dtype=float)[order]
        self.droop = np.asarray(droop, dtype=float)[order]

    def __call__(self, reach: float) -> float:
        return float(np.clip(np.interp(reach, self.reach, self.droop), 0.0, MAX_CORRECTION))

    @classmethod
    def load(cls, path) -> "SagCurve | None":
        """The curve saved at ``path``, or None if there is no usable file."""
        try:
            data = json.loads(Path(path).read_text())
            reach, droop = data["reach"], data["droop"]
        except (OSError, ValueError, KeyError):
            return None
        if len(reach) < 2 or len(reach) != len(droop):
            return None
        return cls(reach, droop)


# ---- a fake arm that sags (tests and `dume sag-probe --sim`) ------------------------------

def demo_droop(reach: float) -> float:
    """The droop `dume sag-probe --sim` gives its fake arm: about 1 mm close in, 7 mm far out."""
    r = max(reach - 0.05, 0.0)
    return 0.001 + 0.012 * r + 0.12 * r * r


class SaggyArm:
    """``ArmIO`` whose tip droops by ``droop(reach)`` and cannot go below ``desk_z``.

    ``visible`` is the share of the droop the encoders report; the rest is flex they cannot
    see. On the desk the encoders stop following the command and the loaded joints report a
    load proportional to how far the command has pushed past contact.
    """

    name = "saggy"

    def __init__(self, kin, droop, *, desk_z: float = -0.031, visible: float = 0.6,
                 encoder_noise_deg: float = 0.0, load_per_m: float = 11000.0, initial_joints=None,
                 seed: int = 0):
        self.kin, self.droop, self.desk_z, self.visible = kin, droop, float(desk_z), float(visible)
        self.noise, self.load_per_m = float(encoder_noise_deg), float(load_per_m)
        self._q = np.array(gs.READY if initial_joints is None else initial_joints, dtype=float)
        self._rng = np.random.default_rng(seed)

    def _state(self):
        p = self.kin.fk(self._q)[:3, 3]
        d = float(self.droop(reach_of(self.kin, p)))
        z_free = p[2] - d
        return p, d, z_free, z_free < self.desk_z

    def true_tip(self) -> np.ndarray:
        """Where the tip really is (what a ruler would say)."""
        p, _, z_free, _ = self._state()
        return np.array([p[0], p[1], max(z_free, self.desk_z)])

    def connect(self) -> None: ...
    def disconnect(self) -> None: ...
    def relax(self) -> None: ...
    def engage(self) -> None: ...
    def relax_gripper(self) -> None: ...
    def engage_gripper(self) -> None: ...

    def is_calibrated(self) -> bool:
        return True

    def write_joints(self, joints) -> None:
        self._q = np.asarray(joints, dtype=float).copy()

    def read_joints(self) -> np.ndarray:
        p, d, _, on_desk = self._state()
        z_enc = self.desk_z + (1.0 - self.visible) * d if on_desk else p[2] - self.visible * d
        q = self._q.copy()
        for _ in range(3):  # nudge lift/elbow (least motion) until FK reports z_enc
            z = self.kin.fk(q)[2, 3]
            if abs(z_enc - z) < 1e-7:
                break
            g = np.zeros(2)
            for i, j in enumerate((1, 2)):
                dq = q.copy()
                dq[j] += 0.05
                g[i] = (self.kin.fk(dq)[2, 3] - z) / 0.05
            q[[1, 2]] += g * (z_enc - z) / float(g @ g)
        if self.noise > 0.0:
            q[:5] += self._rng.normal(0.0, self.noise, size=5)
        return q

    def read_loads(self) -> np.ndarray:
        _, _, z_free, on_desk = self._state()
        loads = np.zeros(6)
        if on_desk:
            loads[list(LOAD_JOINTS)] = -self.load_per_m * (self.desk_z - z_free)
        return loads
