# Wrist-roll grasp alignment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `dume pick` closes the jaws across the object's measured width (the dimension the side camera sees) instead of along the base-to-object line.

**Architecture:** `_measure` records the width direction on the `Detection`. `plan_grasp` aims the gripper with a new helper `_aim`, which finds the pan, reach, wrist roll and height correction that put the fixed jaw on a point with the jaw gap along a given direction. `_pose` applies the roll and height correction after `sag.solve_down`.

**Tech Stack:** Python, numpy, the repo's `Kinematics` FK. Tests with `.venv/bin/python -m pytest` (not `uv run`).

**Spec:** `docs/superpowers/specs/2026-12-07-wrist-roll-grasp-alignment-design.md`

## Global Constraints

- All product changes in `src/dume/pick.py`; tests in `tests/test_pick.py`.
- No changes to `sag.solve_down`.
- Wrist roll stays 3 degrees inside the URDF limits (-157.2 to 162.8).
- A `Detection` with `axis=None` plans exactly the old radial grasp.
- `BACK_OFF` stays 0.012 m; `MAX_WIDTH` stays 0.055 m.
- No emojis, no Claude trailers in commits.

## Measured facts the design rests on (FK, 2026-12-07)

- At roll 0 the fixed jaw is on the base side and the moving jaw away from the base: fixed-to-moving direction is minus the gripper frame's x axis.
- The tip is about 8 mm off the roll axis: roll 90 moves the tip about 11 mm sideways, and up to 5 mm in height when the gripper leans to 50 degrees. The tip offset depends only on pitch and roll, not on reach or height.
- Heading of the gap changes one for one with roll at pitch 90, and by a factor of 0.77 to 1.3 when leaning.

## Review Focus

- A width axis nearly along the base-to-object line (object far to the side of the camera): the plan must still be the smaller-roll side and inside limits.
- An object only reachable by leaning: the rolled grasp must still land the fixed jaw within 2 mm and above the mat.
- One jaw side out of reach, the other in reach: the plan must use the reachable side, not fail.
- `axis=None` detections (hand-built in other code or tests): unchanged behaviour.
- The carry after a rolled grasp: `run_carry_and_drop` must still run (it moves joint to joint, so a rolled start is fine).

---

### Task 1: The detection carries its width direction

**Files:** Modify `src/dume/pick.py` (`Detection`, `_measure`); Test `tests/test_pick.py`

**Interfaces:**
- Produces: `Detection.axis: np.ndarray | None = None`, a unit (x, y) vector along the measured width (`right - left` on the mat), last field of the dataclass.

- [ ] Test `test_a_detection_knows_which_way_its_width_runs`: for a cylinder at (0.2, -0.03), `d.axis` has norm 1 and is perpendicular to the camera's line of sight (`d.contact - view.pose.t[:2]`) within 5 degrees.
- [ ] Run it, see it fail; set `axis` in `_measure`; run it, see it pass; commit.

### Task 2: Aim the gripper with roll

**Files:** Modify `src/dume/pick.py` (`GraspPlan`, new `_aim`, new `_jaw_sides`, `plan_grasp`, `_pose`, `_measure` reach check, docstrings); Test `tests/test_pick.py`

**Interfaces:**
- `GraspPlan` gains `roll: float = 0.0` (deg) and `dz: float = 0.0` (m; how far the roll lifts the tip, subtracted from the commanded height). `z_hover`/`z_grasp` stay true tip heights.
- `_aim(kin, target_xy, gap_xy, pitch) -> tuple[float, float, float, float] | None`: `(pan_deg, x, roll_deg, dz)` such that `_pose` puts the tip over `target_xy` with the fixed-to-moving jaw direction, projected on the mat, along `gap_xy`. None if the roll is within 3 degrees of a limit. Fixed-point iteration on FK of `[0, 0, 0, pitch, roll, sag.PROBE_GRIPPER]`: solve roll for the heading (damped steps on the wrapped heading error), then correct reach and pan for the tip offset.
- `_jaw_sides(det) -> list[tuple[np.ndarray, np.ndarray]]`: `(fixed_jaw_xy, gap_xy)` candidates. With an axis `a`: `(center - g * (width / 2 + BACK_OFF), g)` for `g` in `(a, -a)`. Without: the one radial candidate with `g` pointing away from the pan axis.
- `_pose`: `solve_down(kin, plan.x, z - plan.dz, ...)`, then `q[0], q[4], q[5] = plan.pan, plan.roll, grip`.
- `plan_grasp`: for each pitch, aim every jaw side, try them smallest `|roll|` first, return the first whose hover and grasp heights solve.
- `_measure`: "out of reach" when no jaw side has its fixed-jaw point within `REACH` of the pan axis.

- [ ] Rewrite `test_the_plan_puts_the_gripper_over_the_object_and_never_into_the_mat`: fixed jaw is `width / 2 + BACK_OFF` from the centre along `d.axis` (either sign) within 2 mm and within 2 mm across it; the gap direction `-T[:2, 0]` is parallel to `d.axis` within 2 degrees and points from the tip toward the centre; `abs(plan.roll) <= 95`; existing height and straight-down assertions kept.
- [ ] Rewrite `test_a_far_object_is_reached_by_leaning_the_gripper_forward` with the same position and direction assertions at `plan.pitch < 90`, tip height equal to `plan.z_grasp` within 1 mm.
- [ ] Add `test_without_a_width_direction_the_jaws_open_along_the_line_from_the_base`: `d.axis = None` gives the old radial placement (along = `-(width / 2 + BACK_OFF)`, across < 2 mm) and `abs(plan.roll) < 5`.
- [ ] Add `test_the_jaws_turn_to_whichever_way_the_width_runs`: for hand-set axes at 0, 45, 90 and 135 degrees on a detection at (0.2, 0.0), the planned gap is parallel to the axis within 2 degrees and roll is inside limits less 3 degrees.
- [ ] Run, see them fail; implement; run the whole of `tests/test_pick.py`, see it pass; commit.

### Task 3: Show the grasp line, and say what changed

**Files:** Modify `src/dume/pick.py` (`annotate`, module docstring, `BACK_OFF` comment), `README.md` (where the pick limits are described)

- [ ] `annotate` draws a magenta line from `center - axis * width / 2` to `center + axis * width / 2` for each detection that has an axis (the line the jaws close along), so the dashboard shows it before the arm moves.
- [ ] Module docstring and README: the jaws close across the width the camera measures; depth along the line of sight is still a guess (half a width).
- [ ] Run `tests/test_pick.py` and `tests/test_dashboard.py`; commit.

### On the arm (Paarth)

Stand a Lego bar pointing at the camera, then at 45 degrees, on `sauron.local/camA`: the magenta line should cross its short visible side, and `dume pick` should turn the jaws to that line and hold it through the lift. If the jaws turn the wrong way, the roll sign is off; if a leaning grasp misses, report the pitch printed.
