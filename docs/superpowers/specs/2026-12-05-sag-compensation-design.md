# Sag compensation: measure the tip droop, correct for it

Date: 2026-12-05. Status: approved by Paarth in conversation ("ok go for it").

## Intent

The SO-101 droops: the tip ends up lower than the kinematics say, more so the further it
reaches. Some of that the encoders see (the servo's proportional loop stops short under load)
and some they cannot (link flex, horn and gearbox slop, base tilt). Paarth wants the arm to
account for its own physical sag the way the checkers-playing SO-101 he saw does (that one
corrects about 7 mm).

## Goals

- Measure the tip's real height error across the reach, with one command and no ruler.
- Raise Cartesian targets by that error so the tip lands where it was asked to.
- Report how the error splits between what the encoders see and what they do not.

## Non-goals

- No gravity model anywhere in the loop. It failed its only real-world test (the float spike,
  2026-11-29) and is not trusted until that works.
- No payload compensation: the curve is for an empty gripper.
- No correction of the tip tilting, only its height.
- Recorded macros and joint-space moves are untouched; they were recorded on the sagging arm.

## Anti-goal

A correction that silently makes the arm less accurate. With no calibration file the arm
behaves exactly as today, and the correction is clamped to a small maximum.

## Approaches considered

1. **Springy-joint model**: real angle = commanded minus `c * gravity torque`, three fitted
   numbers, valid everywhere and under payload. Rejected for now: it stands on the gravity
   model.
2. **Measured droop-versus-reach curve (chosen)**: probe the desk at several reaches, store
   the height error, add it to the target z. No model. Only valid where it was measured.
3. **Camera closes the loop**: most accurate, far bigger, depends on perception.

Paarth picked 2, with 1 to be revisited once float mode works.

## Design

### Measure: `dume sag-probe`

- Pan stays at 0. The gripper points straight down (lift + elbow + wrist = 90 deg), jaw
  closed, the pose a pick uses. Eight reaches, tip x from 0.12 to 0.26 m (as far as the tip can point straight down).
- At each reach the tip starts above the desk and steps down 1 mm at a time. Each step
  settles, then averages the measured joints and `Present_Load`.
- Contact shows up as the measured tip height (FK of the measured joints) no longer following
  the commanded height: slope 1 above the desk, about 0 on it. A two-segment line fit finds
  the knee to well under the step size. Load rising past its pre-contact level is the
  cross-check and the stop condition.
- Descent stops a few millimetres after contact, or at a hard floor if nothing is found.
- At the knee, per reach:
  - commanded tip height = total error (plus the unknown desk height);
  - FK-of-measured-joints height = the part the encoders cannot see (plus the desk height);
  - their difference = the part the encoders can see.
- The desk height is unknown, so droop is reported relative to the closest reach, which is
  treated as zero (Claude's call; one ruler reading can pin the absolute value later).
- Result goes to `~/.dume/sag.json`: reaches, droop per reach, the visible / invisible split,
  and the raw descent traces.

The curve also absorbs joint-zero calibration error, which is fine: it is the same kind of
reach-dependent height error and is corrected the same way.

Every descent arrives from above. The 2026-11-30 sweep showed the shoulder stopping up to
4.6 deg short arriving from one side and under 1 deg from the other, so the curve is only
right for moves that come down onto the target.

### Apply

- `SagCurve` (pure): reach in metres to droop in metres, linear between measured points, held
  constant outside them, clamped to a maximum (20 mm).
- `Controller._solve_and_limit` (pose mode: `goto` and programmatic targets) raises the IK
  target's z by `curve(reach)`, reach being the tip's horizontal distance from the pan axis.
  Telemetry still shows the target the caller asked for.
- Velocity jog (stick teleop) is left alone: the human closes that loop by eye (Claude's
  call).
- `ControllerConfig.sag_file` defaults to `~/.dume/sag.json`; `sag_compensation: bool = True`
  turns it off. No file means no correction.

### Safety on the real arm

Pan 0 only, forward, at most 0.26 m. 1 mm steps. Stop on contact. Hard floor on commanded
height. Ctrl-C holds in place. From stowed it plays `unstow` first and `stow` after, like
`gravity-sweep`.

### Testing

A fake arm in the tests droops by a known function of reach and stops at a desk plane; the
probe must recover that function to within 0.5 mm, and a corrected `goto` must land within
0.5 mm of the asked height. `dume sag-probe --sim` runs the same fake end to end.

## Build order

1. Pure module (`sag.py`): pose solver, knee fit, curve. Tests.
2. Probe runner and `dume sag-probe --sim`. Tests, README.
3. Real arm probe: look at the numbers. Run twice on 2026-12-06 after recalibration. Invalid
   as a droop measurement: the touches crossed a mousepad edge between 14 and 16 cm reach and
   the 1.5 mm step is the pad. Either side of it the landing height is flat to about 1 mm. The
   curve was not kept. Known limit: a droop that is the same at every reach cancels out.
4. Correction in the controller. Tests, README.

## Left to the builder

Step size, settle and sample times, knee-fit details, the load threshold, file layout.
