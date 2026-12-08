"""See an object on the dark desk mat and pick it up.

The camera is fixed beside the base, looking across the mat. An object is whatever stands out
from the mat's colour. Its bottom centre in the picture is where it meets the mat, and a pixel
on the mat maps to one point on the desk (a plane-to-plane homography, done here as a ray
through the lens meeting the mat plane), so that gives the object's near edge in the arm's
frame. Its width in the picture gives a rough size, the centre is taken half a width further
along the line of sight, and the gripper comes straight down around that with the wrist
turned so the jaws close across that width: the one size the camera actually measures.

Limits: dark objects on the dark mat are invisible, size is rough, and how deep an object runs
along the camera's line of sight is not seen at all (it is guessed to be as deep as it is
wide), so a long object lying across the view reads as too wide for the jaws.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from dume import gravity_sweep as gs
from dume import sag

# The mat's top surface in the arm's frame: the desk the base is screwed to, plus the mat
# (3.24 mm, measured with calipers 2026-12-06).
MAT_Z = sag.BASE_BOTTOM_Z + 0.00324
# Where the arm waits while the camera looks: lifted up out of the picture. The camera sees
# almost nothing higher than about 8 cm above the desk, and in this pose every link past the
# shoulder is 20 cm up or more (checked on the real camera, 2026-12-06).
LOOK_POSE = np.array([0.0, -60.0, 10.0, 60.0, 0.0, 5.0])


def look_pose(q_now=None) -> np.ndarray:
    """The lifted pose to look from, facing the way the arm already faces: only the arm goes
    up, the base does not swing, and the jaws stay as they are."""
    q = LOOK_POSE.copy()
    if q_now is not None:
        q[0], q[5] = float(q_now[0]), float(q_now[5])
    return q
# Where objects are looked for: the part of the mat the gripper can reach. The tip reaches
# 8.5 to 20.5 cm from the pan axis pointing straight down (hovering lower when close in), and out to 34.5 cm by leaning the
# gripper forward (down to 50 degrees from level), so the reachable floor is a ring segment
# around the pan axis. It is cut off at the mat's stitched edge on the right; on the left it
# runs as far as the arm reaches (Paarth lifted the keep-clear-of-the-monitor rule 2026-12-06).
REACH = (0.085, 0.345)        # metres from the pan axis, for the tip
PITCHES = (90.0, 80.0, 70.0, 60.0, 50.0)   # gripper tilts tried, steepest first (90 = straight down)
WORKSPACE = dict(x=(0.0, 0.42), y=(-0.048, 0.32), swing_deg=100.0)


def _clip(poly, inside, cross):
    """One pass of Sutherland-Hodgman: keep the part of ``poly`` where ``inside(p)`` holds."""
    out = []
    for i, cur in enumerate(poly):
        prev = poly[i - 1]
        if inside(cur):
            if not inside(prev):
                out.append(cross(prev, cur))
            out.append(cur)
        elif inside(prev):
            out.append(cross(prev, cur))
    return out


def workspace_outline(kin=None) -> np.ndarray:
    """The reachable floor as a polygon of (x, y) points in the arm's frame."""
    ax, ay = sag._pan_axis_xy(kin or _kin())
    # The object's centre sits in front of the tip, so the ring is pushed out by the back-off.
    r0, r1 = REACH[0] + BACK_OFF + 0.01, REACH[1] + BACK_OFF + 0.01
    ang = np.radians(np.linspace(-WORKSPACE["swing_deg"], WORKSPACE["swing_deg"], 33))
    ring = [(ax + r1 * math.cos(a), ay + r1 * math.sin(a)) for a in ang]
    ring += [(ax + r0 * math.cos(a), ay + r0 * math.sin(a)) for a in ang[::-1]]
    (x0, x1), (y0, y1) = WORKSPACE["x"], WORKSPACE["y"]
    for axis, limit, keep_above in ((0, x0, True), (0, x1, False), (1, y0, True), (1, y1, False)):
        def inside(p, axis=axis, limit=limit, keep_above=keep_above):
            return p[axis] >= limit if keep_above else p[axis] <= limit

        def cross(a, b, axis=axis, limit=limit):
            t = (limit - a[axis]) / (b[axis] - a[axis])
            return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))

        ring = _clip(ring, inside, cross)
    return np.array(ring)
MAX_HEIGHT = 0.08             # objects taller than this are cut off (the camera sees little higher)
MAX_WIDTH = 0.055             # wider than this will not fit between the jaws
# The fixed jaw sits at the tip point and the moving jaw swings open away from it (away from
# the base when the wrist is not rolled). The fixed jaw is put this far clear of the object's
# side: too far only means the closing jaw sweeps the object in, too close lands on it.
BACK_OFF = 0.012
ROLL_MARGIN = 3.0             # deg kept clear of the wrist roll's limits
GRIP_OPEN = 100.0             # all the way
DEFAULT_POSE_FILE = Path.home() / ".dume" / "camera_pose.json"


@dataclass
class CameraPose:
    """Where the camera is in the arm's frame. ``R``'s columns are the camera's right, down and
    forward axes; ``t`` is its position (m)."""
    R: np.ndarray
    t: np.ndarray

    @classmethod
    def right_mount_from_cad(cls) -> "CameraPose":
        """The base mount on the robot's right, from the mount's CAD (good to about 5 mm and a
        few degrees; on 2026-12-06 it put the jaw tip within about 20 px of where it appears)."""
        R = np.array([[0.4331, -0.8827, -0.1820], [-0.3874, 0.0, -0.9219], [0.8138, 0.4698, -0.3420]]).T
        return cls(R, np.array([0.027, -0.123, 0.072]))

    @classmethod
    def load(cls, path=DEFAULT_POSE_FILE) -> "CameraPose":
        """A measured pose from ``path`` if there is one, else the CAD pose."""
        try:
            d = json.loads(Path(path).read_text())
            return cls(np.asarray(d["R"], float).reshape(3, 3), np.asarray(d["t"], float).reshape(3))
        except (OSError, ValueError, KeyError, TypeError):
            return cls.right_mount_from_cad()


class MatView:
    """Maps between pixels and points in the arm's frame for one camera."""

    def __init__(self, intr, pose: CameraPose, mat_z: float = MAT_Z):
        self.intr, self.pose, self.mat_z = intr, pose, mat_z

    def to_pixels(self, points) -> np.ndarray:
        import cv2

        pc = (self.pose.R.T @ (np.atleast_2d(np.asarray(points, float)) - self.pose.t).T).T
        px, _ = cv2.projectPoints(pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.intr.K, self.intr.dist)
        return px.reshape(-1, 2)

    def rays(self, pixels) -> np.ndarray:
        """Unit directions in the arm's frame through each pixel."""
        return (self.pose.R @ self.intr.rays(pixels).T).T

    def on_plane(self, pixels, z: float | None = None) -> np.ndarray:
        """The point each pixel sees on the horizontal plane at height ``z`` (default: the mat)."""
        z = self.mat_z if z is None else z
        d = self.rays(pixels)
        s = (z - self.pose.t[2]) / d[:, 2]
        return self.pose.t + s[:, None] * d

    def workspace_masks(self, shape):
        """(floor, volume): pixels showing the workspace's mat, and pixels an object standing in
        it could cover (the floor swept up to ``MAX_HEIGHT``)."""
        import cv2

        corners = workspace_outline()
        floor_px = self.to_pixels([(x, y, self.mat_z) for x, y in corners])
        top_px = self.to_pixels([(x, y, self.mat_z + MAX_HEIGHT) for x, y in corners])
        floor = np.zeros(shape[:2], np.uint8)
        cv2.fillPoly(floor, [np.round(floor_px).astype(np.int32)], 255)
        volume = np.zeros(shape[:2], np.uint8)
        cv2.fillConvexPoly(volume, cv2.convexHull(np.vstack([floor_px, top_px]).astype(np.int32)), 255)
        return floor, volume


@dataclass
class Detection:
    center: np.ndarray        # (x, y) of the object's middle on the mat, arm frame, m
    contact: np.ndarray       # (x, y) where its near edge meets the mat
    width: float              # m, across the line of sight
    height: float             # m, rough
    bottom_px: np.ndarray     # the bottom-centre pixel
    box_px: tuple             # x, y, w, h in the picture
    area_px: int
    reach: float = 0.0        # m from the pan axis
    problem: str = ""         # why it cannot be picked, if it cannot
    axis: np.ndarray | None = None  # unit (x, y) the width runs along; None: not known


def foreground(image, floor_mask, *, threshold: float = 14.0) -> np.ndarray:
    """Pixels that do not look like the mat.

    The mat is one colour but not evenly lit (it shades and tints across the picture), so its
    appearance is modelled as a smooth surface: a quadratic in pixel position per colour
    channel, fitted to the workspace's mat with the pixels that do not fit (objects) dropped
    and refitted. Whatever is further than ``threshold`` from that surface is foreground.
    """
    import cv2

    small = cv2.resize(cv2.GaussianBlur(image, (5, 5), 0), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    v, u = np.mgrid[0:h, 0:w]
    un, vn = u / w - 0.5, v / h - 0.5
    basis = np.stack([np.ones_like(un), un, vn, un * vn, un ** 2, vn ** 2], axis=-1).reshape(-1, 6)
    values = lab.reshape(-1, 3)
    use = cv2.resize(floor_mask, (w, h), interpolation=cv2.INTER_NEAREST).reshape(-1) > 0
    weight = np.array([0.5, 1.0, 1.0])  # lightness counts half: glare changes it far more than hue
    # Start from the darker half of the workspace: the mat is the darkest thing on it, so a
    # large bright object cannot drag the first fit toward itself.
    floor_idx = np.nonzero(use)[0]
    use = np.zeros_like(use)
    use[floor_idx[values[floor_idx, 0] <= np.median(values[floor_idx, 0])]] = True
    floor_use = np.zeros_like(use)
    floor_use[floor_idx] = True
    for _ in range(4):
        coef, *_ = np.linalg.lstsq(basis[use], values[use], rcond=None)
        dist = np.linalg.norm((values - basis @ coef) * weight, axis=1)
        keep = floor_use & (dist < max(0.6 * threshold, 2.5 * np.median(dist[use])))
        if keep.sum() < 200:
            break
        use = keep
    coef, *_ = np.linalg.lstsq(basis[use], values[use], rcond=None)
    dist = np.linalg.norm((values - basis @ coef) * weight, axis=1).reshape(h, w)
    mask = cv2.resize((dist > threshold).astype(np.uint8) * 255, (image.shape[1], image.shape[0]),
                      interpolation=cv2.INTER_NEAREST)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k, iterations=2)


def detect(image, view: MatView, *, min_area: int = 500, threshold: float = 14.0) -> list[Detection]:
    """Objects standing on the workspace's mat, nearest the base first."""
    import cv2

    floor, volume = view.workspace_masks(image.shape)
    mask = cv2.bitwise_and(foreground(image, floor, threshold=threshold), volume)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    blobs = [np.nonzero(labels == i) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    return _measure(blobs, view, floor)


def detect_outlines(polygons, view: MatView, shape, *, min_area: int = 500, max_floor_share: float = 0.4,
                    inside: float = 0.7) -> list[Detection]:
    """Objects standing on the workspace's mat, from a segmenter's outlines (``dume.segment``).

    An outline is an object if it stands in the workspace. Dropped: specks; anything covering
    more than ``max_floor_share`` of the workspace (that is the mat itself, or the desk); and
    outlines lying mostly inside a bigger kept one (an object's own markings and parts).
    """
    import cv2

    floor, _ = view.workspace_masks(shape)
    floor_area = max(int((floor > 0).sum()), 1)
    fx, fy, fw, fh = cv2.boundingRect(floor)
    masks = []
    for poly in polygons:
        pts = np.round(np.asarray(poly)).astype(np.int32)
        x, y, w, h = cv2.boundingRect(pts)
        # Cheap rejections first: specks, and outlines nowhere near the workspace.
        if cv2.contourArea(pts) < min_area or x > fx + fw or x + w < fx or y > fy + fh or y + h < fy:
            continue
        m = np.zeros(shape[:2], np.uint8)
        cv2.fillPoly(m, [pts], 1)
        area = int(m.sum())
        if area < min_area or int((m & (floor > 0)).sum()) > max_floor_share * floor_area:
            continue
        masks.append((area, m))
    masks.sort(key=lambda t: -t[0])
    kept = []
    for area, m in masks:
        if any(int((m & k).sum()) > inside * area for k in kept):
            continue
        kept.append(m)
    return _measure([np.nonzero(m) for m in kept], view, floor)


def _measure(blobs, view: MatView, floor) -> list[Detection]:
    """Turn pixel blobs (``(ys, xs)`` index arrays) into detections, nearest the base first."""
    ax, ay = sag._pan_axis_xy(_kin())
    out = []
    for ys, xs in blobs:
        pts = np.column_stack([xs, ys]).astype(float)
        # "Down" in the picture at this object: the camera is rolled, so it is not the y axis.
        base = view.on_plane([pts.mean(axis=0)])[0]
        up = np.diff(view.to_pixels([base, base + [0, 0, 0.02]]), axis=0)[0]
        down = -up / np.linalg.norm(up)
        across = np.array([-down[1], down[0]])
        a, d = pts @ across, pts @ down
        a0, a1 = np.percentile(a, [2, 98])
        d_top, d_bot = np.percentile(d, [2, 98])
        bottom = 0.5 * (a0 + a1) * across + d_bot * down
        if not floor[int(np.clip(bottom[1], 0, floor.shape[0] - 1)), int(np.clip(bottom[0], 0, floor.shape[1] - 1))]:
            continue  # stands outside the workspace (only its upper part pokes into view)
        contact, left, right = view.on_plane([bottom, a0 * across + d_bot * down, a1 * across + d_bot * down])
        width = float(np.linalg.norm(right - left))
        sight = contact[:2] - view.pose.t[:2]
        sight /= np.linalg.norm(sight)
        center = contact[:2] + 0.5 * width * sight
        # Height: where the ray through the top of the blob crosses the upright plane through the centre.
        top_ray = view.rays([0.5 * (a0 + a1) * across + d_top * down])[0]
        s = ((center - view.pose.t[:2]) @ sight) / (top_ray[:2] @ sight)
        height = float(max(view.pose.t[2] + s * top_ray[2] - view.mat_z, 0.0))
        box = (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
        det = Detection(center, contact[:2], width, height, bottom, box, int(len(xs)),
                        reach=float(math.hypot(center[0] - ax, center[1] - ay)),
                        axis=(right - left)[:2] / max(width, 1e-9))
        if width > MAX_WIDTH:
            det.problem = f"too wide for the jaws ({width * 1000:.0f} mm)"
        elif not any(REACH[0] <= math.hypot(f[0] - ax, f[1] - ay) <= REACH[1] for f, _ in _jaw_sides(det)):
            det.problem = f"out of reach ({det.reach * 100:.0f} cm from the pan axis)"
        out.append(det)
    return sorted(out, key=lambda d: d.reach)


def annotate(image, view: MatView, detections) -> np.ndarray:
    """The picture with the workspace outline and each detection drawn on it."""
    import cv2

    img = image.copy()
    ring = view.to_pixels([(x, y, view.mat_z) for x, y in workspace_outline()])
    cv2.polylines(img, [np.round(ring).astype(np.int32)], True, (0, 255, 0), 1)
    for d in detections:
        colour = (0, 0, 255) if d.problem else (0, 255, 255)
        x, y, w, h = d.box_px
        cv2.rectangle(img, (x, y), (x + w, y + h), colour, 1)
        cv2.circle(img, tuple(int(v) for v in d.bottom_px), 5, colour, -1)
        if d.axis is not None:  # the line the jaws close along
            ends = [np.r_[d.center + s * d.width / 2 * d.axis, view.mat_z] for s in (-1.0, 1.0)]
            e0, e1 = np.round(view.to_pixels(ends)).astype(int)
            cv2.line(img, tuple(int(v) for v in e0), tuple(int(v) for v in e1), (255, 0, 255), 2)
        c = view.to_pixels([[d.center[0], d.center[1], view.mat_z]])[0]
        cv2.drawMarker(img, tuple(int(v) for v in c), (255, 0, 255), cv2.MARKER_CROSS, 16, 2)
        cv2.putText(img, f"({d.center[0] * 100:.1f},{d.center[1] * 100:.1f})cm w{d.width * 1000:.0f} h{d.height * 1000:.0f}",
                    (x, max(y - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)
    return img


_KIN = None


def _kin():
    global _KIN
    if _KIN is None:
        from dume.kinematics import Kinematics

        _KIN = Kinematics()
    return _KIN


# ---- the grasp ---------------------------------------------------------------------------

@dataclass
class GraspPlan:
    pan: float                # deg
    x: float                  # tip distance in front of the base origin at pan 0, m
    z_hover: float            # tip-frame heights, m
    z_grasp: float
    pitch: float = 90.0       # gripper tilt, deg: 90 straight down, less leans it forward to reach further
    roll: float = 0.0         # wrist roll, deg: turns the jaws to close across the object's width
    dz: float = 0.0           # m the roll lifts the tip by; taken off the height asked of the arm
    held: bool = False        # set by run_grasp: the jaws stopped on something and kept it through the lift
    grip_at: float = 0.0      # where the jaws stopped, 0-100 (near ``closed`` means they shut on nothing)
    grip_load: float = 0.0    # the gripper servo's load when they stopped, raw units
    open: float = GRIP_OPEN   # gripper, 0-100
    closed: float = 5.0
    steps: list = field(default_factory=list)


def _jaw_sides(det: Detection) -> list:
    """The ways the jaws can go around an object: ``(fixed jaw (x, y), unit direction from the
    fixed jaw to the moving one)``. Across its width from either side; or, when the direction
    of the width is not known, along the line from the base with the fixed jaw on the base side."""
    if det.axis is None:
        ax, ay = sag._pan_axis_xy(_kin())
        out = (det.center - [ax, ay]) / max(float(np.hypot(det.center[0] - ax, det.center[1] - ay)), 1e-9)
        gaps = [out]
    else:
        gaps = [np.asarray(det.axis, float), -np.asarray(det.axis, float)]
    return [(det.center - g * (det.width / 2 + BACK_OFF), g) for g in gaps]


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _aim(kin, target_xy, gap_xy, pitch: float):
    """``(pan deg, x, roll deg, dz)`` for a ``GraspPlan`` whose tip (the fixed jaw) comes down
    on ``target_xy`` with the moving jaw in direction ``gap_xy`` from it, as seen from above.
    None when that needs the wrist rolled to within ``ROLL_MARGIN`` of a limit.

    Rolling the wrist turns the jaws but also carries the tip, which sits about 8 mm off the
    roll axis: sideways, and upward too when the gripper leans. That offset depends only on
    pitch and roll, so the reach and pan are corrected for it here and ``dz`` is the height
    to take off what the arm is asked for.
    """
    ax, ay = sag._pan_axis_xy(kin)

    def tool(roll):
        return kin.fk(np.array([0.0, 0.0, 0.0, pitch, roll, sag.PROBE_GRIPPER]))

    T0 = tool(0.0)
    rho = math.hypot(target_xy[0] - ax, target_xy[1] - ay)
    bearing = math.atan2(target_xy[1] - ay, target_xy[0] - ax)
    want = math.atan2(gap_xy[1], gap_xy[0])
    pan, roll, x, d = -math.degrees(bearing), 0.0, ax + rho, np.zeros(3)
    for _ in range(8):
        # Positive pan swings the tip toward -y, so the gap's heading before the pan is turned
        # back by it. The heading follows the roll about one for one (0.77 to 1.3 when leaning).
        for _ in range(30):
            T = tool(roll)
            err = _wrap(want + math.radians(pan) - math.atan2(-T[1, 0], -T[0, 0]))
            if abs(err) < 1e-5:
                break
            roll += 0.75 * math.degrees(err)
        roll = math.degrees(_wrap(math.radians(roll)))
        d = tool(roll)[:3, 3] - T0[:3, 3]
        side = d[1] - ay
        if abs(side) >= rho:
            return None
        x = ax + math.sqrt(rho ** 2 - side ** 2) - d[0]
        pan = -math.degrees(bearing - math.atan2(side, x + d[0] - ax))
    lo, hi = kin.joint_limits_deg()[4]
    if not lo + ROLL_MARGIN <= roll <= hi - ROLL_MARGIN:
        return None
    return pan, x, roll, float(d[2])


def plan_grasp(det: Detection, kin=None, *, hover: float = 0.06, mat_z: float = MAT_Z) -> GraspPlan:
    """Gripper straight down with the wrist turned so the jaws close across the object's width:
    the fixed jaw just clear of one side, the moving jaw open all the way past the other,
    down, close onto it, lift."""
    kin = kin or _kin()
    if det.problem:
        raise ValueError(f"Cannot pick this: {det.problem}.")
    # Hold it at half height (at most 30 mm up); the gripping pads sit about 10 mm above the
    # jaw's end, which never comes closer than 3 mm to the mat.
    jaw_end = mat_z + max(0.003, min(det.height / 2, 0.03) - 0.010)
    # Straight down if the arm can; otherwise lean the gripper forward just enough to get there.
    # Close to the base the arm cannot hover as high, so lower hover heights are tried too
    # (never less than 15 mm above the object). Of the two sides the fixed jaw can go, the one
    # needing less wrist roll is tried first.
    hovers = [h for h in (hover, 0.05, 0.04) if h >= det.height + 0.015] or [hover]
    sides = _jaw_sides(det)
    for pitch in PITCHES:
        z_grasp = jaw_end + sag.JAW_PAST_TIP * math.sin(math.radians(pitch))
        aims = [a for a in (_aim(kin, f, g, pitch) for f, g in sides) if a is not None]
        for pan, x, roll, dz in sorted(aims, key=lambda a: abs(a[2])):
            for h in hovers:
                if all(sag.solve_down(kin, x, z - dz, pitch=pitch) is not None for z in (mat_z + h, z_grasp)):
                    return GraspPlan(pan, x, mat_z + h, z_grasp, pitch=pitch, roll=roll, dz=dz)
    ax, ay = sag._pan_axis_xy(kin)
    reach = min(math.hypot(f[0] - ax, f[1] - ay) for f, _ in sides)
    raise ValueError(f"The arm cannot get its gripper to {reach * 100:.0f} cm reach at any tilt.")


def _pose(kin, plan: GraspPlan, z: float, grip: float, seed=None) -> np.ndarray:
    q = sag.solve_down(kin, plan.x, z - plan.dz, pitch=plan.pitch, seed=seed)
    q[0], q[4], q[5] = plan.pan, plan.roll, grip
    return q


def _line(io, kin, plan, z0, z1, grip, *, speed, dt, realtime, seed):
    q = seed
    for z in np.linspace(z0, z1, max(2, int(abs(z1 - z0) / (speed * dt)) + 1)):
        pan0 = q.copy()
        pan0[0] = 0.0
        q = _pose(kin, plan, float(z), grip, seed=pan0)
        io.write_joints(q)
        if realtime:
            time.sleep(dt)
    return q


def _grip(io, q, value, *, seconds, dt, realtime):
    q = q.copy()
    for g in np.linspace(q[5], value, max(2, int(seconds / dt))):
        q[5] = g
        io.write_joints(q)
        if realtime:
            time.sleep(dt)
    return q


# Telling a grasp from an empty close, from the real arm's logs (2026-12-06, 60-odd closes):
#   shut on nothing      jaws stop at 5 to 6, load 20 to 56
#   on a thin Lego piece jaws stop at 7, load 140   (five in a row were wrongly called empty)
#   on a normal object   jaws stop at 10 to 32, load 320 to 500 (500 is the servo's torque limit)
# The load is the servo pushing against whatever stops it, so it rises with how far short of
# shut the jaws are held: both readings say the same thing, and the load says it more finely.
# Something is held if the jaws stop clearly short of where they stop empty, or push clearly
# harder than they do empty. ``EMPTY`` is the usual empty reading; `dume cleanup` measures the
# real one by closing the jaws in the air before it starts.
EMPTY = (5.0, 40.0)           # (jaw position, load) when the jaws shut on nothing
HELD_POS_MARGIN = 1.2
HELD_LOAD_MARGIN = 60.0


def is_held(pos: float, load: float, empty=EMPTY) -> bool:
    return pos > empty[0] + HELD_POS_MARGIN or load > empty[1] + HELD_LOAD_MARGIN


def close_until_stopped(io, q, closed: float, *, dt: float, realtime: bool, ramp_s: float = 0.4,
                        still_s: float = 0.25, timeout_s: float = 2.5) -> tuple[np.ndarray, float, float]:
    """Close the jaws and wait until they have actually stopped moving, on an object or on
    each other. Returns (last command, where the jaws stopped, the gripper servo's load).

    The command ramps to ``closed`` and is then held while the measured jaw position is
    watched: it has stopped once it changes by less than 0.5 for ``still_s``. An arm that
    cannot be read (a plain recorder in tests) is taken to have closed fully.
    """
    q = np.asarray(q, float).copy()
    start = q[5]
    read = getattr(io, "read_joints", None)
    n_ramp, n_still, n_max = max(1, int(ramp_s / dt)), max(1, int(still_s / dt)), int(timeout_s / dt)
    history: list[float] = []
    for i in range(n_max):
        q[5] = start + (closed - start) * min(1.0, (i + 1) / n_ramp)
        io.write_joints(q)
        if realtime:
            time.sleep(dt)
        if read is None:
            if i + 1 >= n_ramp:
                return q, float(closed), 0.0
            continue
        history.append(float(read()[5]))
        if i + 1 >= n_ramp + n_still and max(history[-n_still:]) - min(history[-n_still:]) < 0.5:
            break
    load = float(io.read_loads()[5]) if hasattr(io, "read_loads") else 0.0
    return q, (history[-1] if history else float(closed)), load


def run_grasp(io, kin, plan: GraspPlan, start, *, lift_hold_s: float = 2.0, put_back: bool = True,
              joint_speed_dps: float = 135.0, speed: float = 0.15, dt: float = 0.02, realtime: bool = True,
              say=lambda s: None, empty=EMPTY) -> np.ndarray:
    """Carry out ``plan`` from the joints ``start``. Returns the last commanded joints.

    The arm does not lift until the jaws have stopped closing. If they stopped apart, something
    is between them: it is lifted, and checked again at the top (``plan.held``). If they shut
    all the way, nothing was grasped: the jaws open, the arm rises, and ``plan.held`` is False.
    Ends hovering over the spot: jaws closed on the object if it is held and ``put_back`` is
    False, open otherwise.
    """
    move = dict(speed_dps=joint_speed_dps, dt=dt, realtime=realtime)
    line = dict(speed=speed, dt=dt, realtime=realtime)
    hover_open = _pose(kin, plan, plan.z_hover, plan.open)
    say("moving over the object")
    gs.move_slow(io, start, hover_open, **move)
    say("coming down around it")
    q = _line(io, kin, plan, plan.z_hover, plan.z_grasp, plan.open, seed=hover_open, **line)
    say("closing")
    q, plan.grip_at, plan.grip_load = close_until_stopped(io, q, plan.closed, dt=dt, realtime=realtime)
    plan.held = is_held(plan.grip_at, plan.grip_load, empty)
    if not plan.held:
        say(f"the jaws shut all the way (at {plan.grip_at:.1f}, load {plan.grip_load:.0f}): nothing grasped")
        q = _grip(io, q, plan.open, seconds=0.3, dt=dt, realtime=realtime)
        return _line(io, kin, plan, plan.z_grasp, plan.z_hover, plan.open, seed=q, **line)
    say(f"holding something (jaws stopped at {plan.grip_at:.1f}, load {plan.grip_load:.0f}); lifting")
    q = _line(io, kin, plan, plan.z_grasp, plan.z_hover, plan.closed, seed=q, **line)
    for _ in range(int(lift_hold_s / dt)):
        io.write_joints(q)
        if realtime:
            time.sleep(dt)
    if hasattr(io, "read_joints"):
        plan.grip_at = float(io.read_joints()[5])
        plan.grip_load = float(io.read_loads()[5]) if hasattr(io, "read_loads") else plan.grip_load
        plan.held = is_held(plan.grip_at, plan.grip_load, empty)
        if not plan.held:
            say(f"it slipped out on the way up (jaws now at {plan.grip_at:.1f}, load {plan.grip_load:.0f})")
            return _grip(io, q, plan.open, seconds=0.3, dt=dt, realtime=realtime)
    if put_back:
        say("putting it back")
        q = _line(io, kin, plan, plan.z_hover, plan.z_grasp, plan.closed, seed=q, **line)
        q = _grip(io, q, plan.open, seconds=0.3, dt=dt, realtime=realtime)
        q = _line(io, kin, plan, plan.z_grasp, plan.z_hover, plan.open, seed=q, **line)
    return q


def run_release(io, kin, plan: GraspPlan, start, *, speed: float = 0.15, dt: float = 0.02,
                realtime: bool = True) -> np.ndarray:
    """Lower a held object back to the mat, let go, and rise to the hover height."""
    line = dict(speed=speed, dt=dt, realtime=realtime)
    q = _line(io, kin, plan, plan.z_hover, plan.z_grasp, plan.closed, seed=np.asarray(start, float), **line)
    q = _grip(io, q, plan.open, seconds=0.3, dt=dt, realtime=realtime)
    return _line(io, kin, plan, plan.z_grasp, plan.z_hover, plan.open, seed=q, **line)


def see(image, view: MatView, segmenter=None) -> list[Detection]:
    """What is on the mat: from the segmenter's outlines if there is one and it works, else
    from the colour detector (which clutter and coloured light confuse)."""
    if segmenter is not None:
        try:
            return detect_outlines(segmenter(image), view, image.shape)
        except ImportError:
            segmenter.source = "none"  # the model is not installed on this machine
    return detect(image, view)


def run_carry_and_drop(io, kin, plan: GraspPlan, start, drop_q, *, lower: float = 0.04, carry_z: float = 0.12,
                       joint_speed_dps: float = 135.0, speed: float = 0.15, dt: float = 0.02,
                       realtime: bool = True, say=lambda s: None) -> np.ndarray:
    """Carry a held object from above the pick spot to the saved ``drop_q`` pose, lower it
    ``lower`` metres straight down (as far as the arm can), let go, and come back up.

    The object is first raised to ``carry_z`` (or as high as the arm can point down there) so
    the swing over to the drop pose clears what is on the desk. The gripper stays closed the
    whole way whatever ``drop_q`` says, and keeps the tilt it has in ``drop_q`` while lowering.
    Returns the last commanded joints (at the drop pose, jaws open).
    """
    move = dict(speed_dps=joint_speed_dps, dt=dt, realtime=realtime)
    line = dict(speed=speed, dt=dt, realtime=realtime)
    q = np.asarray(start, float)
    top = next((z for z in (carry_z, carry_z - 0.02, carry_z - 0.04)
                if sag.solve_down(kin, plan.x, z, pitch=plan.pitch) is not None),
               plan.z_hover)
    if top > plan.z_hover + 1e-6:
        say("raising it clear")
        q = _line(io, kin, plan, plan.z_hover, top, plan.closed, seed=q, **line)
    say("carrying it to the drop pose")
    drop = np.asarray(drop_q, float).copy()
    drop[5] = plan.closed
    gs.move_slow(io, q, drop, **move)
    # Straight down from the drop pose, keeping its tilt.
    T = kin.fk(drop)
    ax, ay = sag._pan_axis_xy(kin)
    x = ax + math.hypot(T[0, 3] - ax, T[1, 3] - ay)
    z0, pitch = float(T[2, 3]), float(drop[1] + drop[2] + drop[3])
    path = []
    for z in np.linspace(z0, z0 - lower, max(2, int(lower / (speed * dt)) + 1))[1:]:
        seed = path[-1] if path else drop
        nxt = sag.solve_down(kin, x, float(z), pitch=pitch, seed=np.r_[0.0, seed[1:]])
        if nxt is None:
            break  # as low as the arm goes here
        nxt[0], nxt[4], nxt[5] = drop[0], drop[4], plan.closed
        if np.max(np.abs(nxt[:5] - seed[:5])) > 5.0:
            break  # the solver jumped to another posture: stop lowering rather than lurch
        path.append(nxt)
    say(f"lowering it {abs(z0 - kin.fk(path[-1])[2, 3]) * 1000:.0f} mm" if path else "cannot lower here; dropping from the drop pose")
    q = drop
    for q in path:
        io.write_joints(q)
        if realtime:
            time.sleep(dt)
    say("letting go")
    q = _grip(io, q, plan.open, seconds=0.3, dt=dt, realtime=realtime)
    for nxt in reversed(path[:-1]):
        q = np.r_[nxt[:5], plan.open]
        io.write_joints(q)
        if realtime:
            time.sleep(dt)
    up = np.r_[drop[:5], plan.open]
    gs.move_slow(io, q, up, **move)
    return up
