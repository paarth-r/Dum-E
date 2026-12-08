# Wrist-roll grasp alignment

Short design. Small change, confined to `src/dume/pick.py`.

## Intent / why

`dume pick` measures an object's `width` as its extent *across the camera's line
of sight* (`_measure`, `pick.py:277`) — the one footprint dimension a single
side-camera, looking across the mat, can actually see. But the jaws open along
the *radial* line (base->object): `solve_down` pins wrist-roll to 0
(`sag.py:105`), so the gap is oriented base-side/far-side and the dimension that
must fit between the jaws is the object's radial *depth*, which is foreshortened
and self-occluded — never measured. Today `width` is used as if it were that
depth (`MAX_WIDTH` fit-check `pick.py:288`, half-width back-off `pick.py:356,280`).
For round objects the two dimensions are equal and it works; for anything
elongated the grasp is checked and placed against the wrong axis.

Fix: rotate wrist-roll (joint 4) so the jaw gap spans the measured `width`
direction. Then the jaws clamp the two cross-sight extremes (`left`, `right`),
which the camera measures directly, and `width` becomes the real graspable
metric.

## Goals

- Jaws close across the measured width axis, not the radial axis.
- Grasp center and jaw placement come from measured points (`left`, `right`),
  not from guessing radial depth.
- `MAX_WIDTH` check becomes semantically correct (it already tests `width`).

## Non-goals / anti-goals

- No hardware. No second camera.
- Not choosing the *best* grasp axis from the true footprint — a side camera
  can't see it. Always grasping across-sight is accepted; objects lying
  tangentially (long axis across sight) read as very wide and are rejected by
  `MAX_WIDTH` rather than grabbed across their hidden short axis. Accepted limit.
- Top-down camera + GraspNet-style 5-DOF grasp selection is the **next project**,
  not this one. This change is designed to remain useful as the occlusion
  fallback when the overhead view is blocked by the arm.

## Constraints

- One side camera; radial depth unobservable.
- Wrist-roll is a real servo with finite range; exploit the gap's 180-degree
  symmetry (rolling 180 degrees gives the same gap orientation, swapping which
  jaw is fixed/moving) to keep the commanded roll inside limits.
- Cannot test on the arm from here; on-robot verification is Paarth's. Geometry
  is covered by a unit test (below).

## Approaches considered

1. **Wrist-roll align (chosen).** Near-free, ships today, correct for what one
   side camera can see, and compatible with the future top-down work.
2. **Top-down camera.** The real fix for the depth gap, but hardware +
   extrinsic calibration + two-view fusion. Deferred to the next project.
3. **Wrist camera, look-then-grasp.** Footprint without a fixed overhead mount,
   but wrist cam + hand-eye calibration + two-stage motion. More parts, same
   information as (2). Dropped.

## The how (decided)

Wrist-roll does not change the approach pitch, but it does move the tip: FK
(2026-12-07) shows the tip about 8 mm off the roll axis, so roll 90 shifts it
about 11 mm sideways and up to 5 mm in height when leaning. The offset depends
only on pitch and roll, so it is corrected once in the plan (pan, reach, and a
height offset `dz`).

- `_pose` (`pick.py:370`): `solve_down` at `z - plan.dz`, then set
  `q[4] = plan.roll` alongside the existing `q[0], q[5]` assignment.
- `plan_grasp` (`pick.py:344`): compute and store `roll` and `dz` on `GraspPlan`.

Grasp axis and roll:
- Grasp axis = the measured width direction `unit(right - left)` on the mat,
  carried on `Detection.axis`.
- `roll` makes the gap (fixed jaw to moving jaw), projected on the mat, lie
  along the axis, solved numerically from FK for any pitch. Both jaw sides are
  candidates (the gap's 180-degree symmetry); the smaller roll that is reachable
  wins.

Center and placement:
- The center is unchanged: `contact + 0.5*width*sight`. The midpoint of
  `left`/`right` is the near edge, not the middle, and half a width is still the
  best depth guess one side camera allows (exact for round objects).
- The tip (fixed jaw) sits `width/2 + BACK_OFF` from the center along the
  grasp axis; the moving jaw closes toward it across the width.
- A detection with no axis plans the old radial grasp.

Fit-check: keep `width > MAX_WIDTH` — now the correct test.

## Verification

- **Unit test (here):** for a spread of object positions/orientations and
  pitches, assert the computed `roll` aligns the FK gap axis with the target
  width axis within tolerance, and that the commanded roll is inside joint
  limits.
- **On-robot (Paarth):** pick an elongated object (e.g. a Lego bar) in several
  orientations on `sauron.local/camA`; confirm the jaws rotate to clamp its
  short visible dimension and hold through the lift.

## Left to the builder

- Lateral margin constant (the across-sight `BACK_OFF`): seed from the current
  12 mm, tune on the arm.
- Wrist-roll sign and units to the real servo: verify direction on the arm;
  the unit test pins the geometry but not the servo convention.
- Whether best-effort alignment at pitch < 90 is good enough or should fall back
  to roll 0 when leaning: decide after the first on-robot test.
