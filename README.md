# Dum-E

A smooth inverse-kinematics controller for the [LeRobot SO-101](https://github.com/huggingface/lerobot)
arm, driven from an Xbox pad or keyboard, with a physics simulator, hand-guided macros, and
servo-load force sensing. Built as a library first: `DumeArm` is the API, the CLI is one consumer.
Named after DUM-E, Tony Stark's clumsy robot arm.

<!-- GIF goes here: `dume run` on hardware or `./run_sim.sh`. Drop it at docs/dume.gif and use
![Dum-E teleop](docs/dume.gif) -->

## What it does

- **Plan-then-solve motion.** Every move generates an explicit Cartesian path (straight line +
  SLERP, trapezoidal timing) and solves IK along it. That seam is where obstacle avoidance and
  contact-aware planning will plug in.
- **No jitter.** The loop tracks an internal commanded reference instead of noisy servo
  feedback (the [TidyBot++](https://tidybot2.github.io/) lesson), with a damped-least-squares
  jog solver, deadzone/expo shaping, and velocity + jerk limits. Near full extension a
  nullspace posture bias keeps the arm from folding into a singularity and locking up.
- **Two modes.** Real-time Cartesian velocity jog, and absolute `goto` / named-pose recall.
- **Hand-guided macros.** Cut torque, move the arm by hand, replay it from a digit key.
- **Force sensing without sensors.** `dume feel` reads servo load, subtracts modelled gravity
  from the URDF's CAD masses, and shows what is left: a hand, a collision, a held object.
- **Physics sim.** `dume sim` runs the identical control stack over a PyBullet arm with real
  contacts and a grabbable box.
- **Safe by default.** Workspace box, joint and step limits, `--dry-run` moves nothing.

## What you need

- A LeRobot **SO-101 follower** arm (Feetech STS3215 servos) on USB, calibrated once with
  `dume calibrate`. A replacement servo on a different firmware version (say 3.10 among 3.9s)
  is fine: `dume` prints a warning where lerobot alone would refuse to connect, and reads each
  firmware version as its own group (mixed in one group read, their replies collide).
- An **Xbox controller** (wireless Series X pad tested) or just the keyboard for the sim.
- **macOS on Apple silicon** is the tested platform. Linux should work but is unverified.
- **Python 3.12+** (lerobot 0.5 requires it) and [uv](https://github.com/astral-sh/uv).

## Install

```bash
uv venv --python 3.12 && uv pip install -e ".[dev]"
.venv/bin/python -m pytest -q     # 169 tests, no hardware needed
```

Two platform quirks, both handled or documented:

- **placo's macOS wheel is broken** (0.9.23 links `liburdfdom_*.4.0` but ships `6.0.0`).
  `dume` symlinks the sonames itself on first import (`src/dume/_placo_fix.py`); nothing to do.
- **pybullet has no macOS arm64 wheel**, so pip builds it from source. On recent macOS SDKs the
  build fails in `zutil.h` on a `#define fdopen` that clashes with the system `stdio.h`; remove
  that define and build with `CFLAGS="-std=gnu17 -Wno-deprecated-non-prototype"`. The compiled
  module lives in `.venv`, so a fresh venv repeats the build.

lerobot ships no URDF, so the SO-ARM100 `so101_new_calib.urdf` and meshes are vendored in `urdf/`.

## Quick start

```bash
.venv/bin/dume find-port            # confirm the serial port
.venv/bin/dume calibrate            # one-time SO-101 calibration (wraps lerobot)
.venv/bin/dume save-pose            # hand-pose the arm, hit Enter to save the start pose
.venv/bin/dume run --dry-run        # validate IK + feel, no motion
.venv/bin/dume run                  # live control (rises from the folded zero pose; q folds back)
```

## Controls

Xbox, in `dume run` and `dume sim`. Button indices are SDL's Xbox layout; if a pad maps
differently, `dume axes` shows live indices and `XboxMap` in `config.py` is the single place
to change them.

| Input | Action |
|---|---|
| Left stick | X / Y (positions the wrist pivot) |
| Right stick Y, or L3 / R3 click | Z up / down |
| D-pad up / down | wrist pitch (`wrist_flex`) |
| D-pad left / right | wrist roll (`wrist_roll`) |
| RT | gripper: **squeeze** mode maps trigger travel 1:1 to jaw opening |
| LT / RT | gripper in **rate** mode: LT opens, RT closes, integrated over time |
| X | toggle gripper mode (squeeze / rate) |
| B | toggle velocity jog / freeze (pose hold) |
| RB (hold) | turbo, 2.5x speed |
| 0-9 keys | play the macro bound to that digit (space aborts) |
| Space | toggle a limp gripper (torque off on the jaw only) |
| Ctrl-C | quit; torque is released on disconnect |

Keyboard, in `dume sim --keyboard` (focus the PyBullet window): `WASD` X/Y, `R`/`F` Z,
arrows wrist pitch/roll, `O`/`C` gripper open/close, `[`/`]` snap closed/open, `M` mode,
hold `Shift` for turbo.

## Headless host: Jetson over SSH

The arm can hang off a Linux box with no display or Bluetooth (tested on a Jetson AGX Xavier, JetPack 4).
Its OS is too old for lerobot's wheels, so `docker/` builds an Ubuntu 24.04 runtime and
`docker/dume` runs any `dume` command inside it with the arm, `/dev/input`, `~/.dume` and the
calibration passed through. The repo is bind-mounted, so code changes need no rebuild.
Compiled Python bytecode is kept in `~/.cache/dume-pyc` on the host, so only the first start
after a build pays to compile the libraries (about 24 s to load lerobot, then about 8 s).

```bash
docker build -t dume -f docker/Dockerfile docker     # once, on the Jetson
ln -s ~/Dum-E/docker/dume ~/.local/bin/dume
dume run --keyboard                                  # teleop from the SSH terminal
```

**Xbox pad from the Mac.** The pad stays paired to the Mac; the Mac streams its raw stick and
button state to the Jetson over UDP (port 47100, 100 Hz), and the Jetson runs it through the
same deadzone/expo/`XboxMap` as a local pad. One command on the Mac does both halves:

```bash
scripts/jetson-teleop.sh             # pad-send here + `dume run --remote-pad` over ssh -t
scripts/jetson-teleop.sh --dry-run   # extra args go to `dume run`
```

or by hand: `dume pad-send sauron-desktop.local` on the Mac, `dume run --remote-pad` on the
Jetson. q, digits and space still come from the SSH terminal. If packets stop for 0.25 s
(`--pad-timeout`) the arm holds position and the gripper keeps its last opening; it resumes
as soon as they return. Both machines must be on the same network.

## Saving poses

`save-pose` cuts motor torque so you can move the arm by hand, then snapshots all six motor
positions to `~/.dume/joint_poses.json` (readable `{motor: value}` JSON) when you press Enter:

```bash
.venv/bin/dume save-pose                 # save as "start" (what `run` launches into)
.venv/bin/dume save-pose --name pickup   # save any other named setpoint
.venv/bin/dume save-pose --no-relax      # keep torque on; snapshot the held pose as-is
```

`run` starts from "zero": the arm folded in front of the base at pan 0, where it lies with
torque off. From there it rises to a ready pose and hands over control; from any other pose it
starts in place. `q` folds it back to zero and quits, so releasing torque lets it settle
instead of fall. The old stowed pose and the stow / unstow macros are no longer part of `run`
(they still play from their digit keys).

```bash
.venv/bin/dume run --no-stow             # no rise on start, q quits in place
```

`start` is just one named setpoint — you can save and recall as many as you like. See
[`docs/setpoints.md`](docs/setpoints.md) for full setpoint usage and flags.

## Macros (`dume record`)

Record a whole motion by hand and replay it during teleop. `record` (or `./record-macro.sh`)
prompts for a name and a digit keybind (0-9), counts down 3-2-1, cuts torque so the arm goes
limp, and samples the measured joints at 50 Hz while you demonstrate the motion — hit space to
stop the take. Macros persist in `~/.dume/macros.json`.

```bash
./record-macro.sh                        # prompts: name, keybind, 3-2-1, record until space
.venv/bin/dume run                       # press the digit to play it back
```

During `run`, pressing a bound digit moves the arm to the macro's start pose, replays the
recording in its original timing, then holds the end pose and hands you back the sticks —
space aborts a macro mid-flight and holds wherever it is. The hold is exact: with nothing
pressed the arm stays put, even in a folded pose right against its joint limits (a stow), and
the gripper keeps the macro's last opening until you move the trigger.

Outside a macro, space toggles a **limp gripper**: torque is cut on the jaw only so you can
position it (or the object) by hand while the arm keeps holding; space re-grips, and starting
a macro re-grips automatically. In squeeze mode the jaw then returns to the trigger position.

## Force sensing (`dume feel`)

The servos have no torque sensor, but each STS3215 reports `Present_Load` — the PWM duty its
position loop is applying, which at rest is proportional to torque. `dume feel` reads it on
every joint, subtracts the torque gravity demands at the measured pose (from the URDF's CAD
link masses, via placo), and shows the residual: a hand on the arm, a collision, a held object.

```bash
.venv/bin/dume feel                          # live table: angle / load / gravity / resid / ext
.venv/bin/dume feel --log sweep.csv --seconds 5   # record samples at this pose for calibration
.venv/bin/dume feel --dry-run                # sim self-check: residual must read exactly 0
```

The arm holds wherever it is while `feel` runs (load reads 0 with torque off), so push on a
link and the joints upstream of it light up. Everything is in **raw servo load units** until
`--scale` (N*m per unit) is fitted: log a grid of static poses with `--log`, regress load
against the `grav_*` columns, and the slope is the scale. The status line's Hz is the achieved
loop rate *with* the extra load read on the bus (measured on the Jetson: 50 Hz, worst 44).

### Calibrating it (`dume gravity-sweep`)

Hand-posed sweeps barely vary the gravity load, so the sweep is automated:

```bash
.venv/bin/dume gravity-sweep --sim           # whole run against the PyBullet arm (fits scale 1.0)
.venv/bin/dume gravity-sweep                 # real arm: ~2 min, prompts before moving
```

It picks 12 poses whose shoulder/elbow/wrist gravity torques are as spread as possible, and
approaches each one from above and from below: the mean load is the gravity load, and half the
gap is the gearbox friction band. Workspace rules: pan stays at 0 (nothing swings sideways),
a long reach must point forward or up, every link stays above the desk, and each move is a
slow (25 deg/s) joint-space line checked along its whole length. From stowed it plays the
`unstow` macro first and `stow` at the end; Ctrl-C stops in place with the arm holding. The
per-joint scale, offset, friction and sag land in `~/.dume/gravity/sweep-<time>.json`. Design and the follow-ons (grasp sensing, collision detection, compliance,
zero-g) live in `docs/superpowers/specs/2026-09-08-force-sensing-design.md`.

## Sag compensation (`dume sag-probe`)

The tip ends up lower than the kinematics say, more so the further it reaches: the servos stop
short under load, and the links and gearboxes flex in ways the encoders never see. `sag-probe`
measures the total by touching the desk, with no gravity model involved:

```bash
.venv/bin/dume sag-probe --sim               # fake arm with a known droop; prints truth to compare
.venv/bin/dume sag-probe                     # real arm: about 3 min, prompts before moving
.venv/bin/dume sag-probe --manual            # tip glides down at 4 mm/s; press c at each touch
```

With the gripper pointing straight down and pan at 0, it lowers the tip 1 mm at a time at eight
reaches (tip 12 to 26 cm in front of the base). Above the desk the measured tip height follows
the commanded one; once the tip lands it stops following, and the break between the two is the
contact. The desk is flat, so the change in landing height from reach to reach is the droop.
The table it prints splits that into the part the encoders see and the part they do not. The
curve lands in `~/.dume/sag.json` (a run with fewer than three clean touches, or an aborted
one, is saved aside and does not replace it).

The curve is relative to the closest reach, it is for an empty gripper pointing down, and it
is only right for moves that come down onto their target (the servos stop short by different
amounts depending on which side they arrive from). From stowed the command plays `unstow`
first and `stow` after. From folded at rest in front of the base (where it lies with torque off,
for example straight after `dume calibrate`) it rises to READY and folds back after. Ctrl-C stops
in place with the arm holding.

`--surface-mm T` (0 for the bare desk the base is screwed to, or a mat's thickness) turns the
landing heights into an absolute error: how far above the model the real jaw tip is. A constant
error at every reach points at a joint zero, not sag: the elbow moves the tip about 2 mm per
degree at any reach. `~/.dume/joint_trim.json` (`{"elbow_flex": -7.3}`, degrees by motor name)
corrects a zero without redoing the calibration: the trim is added to what the servos report
and taken off what they are sent. `DUME_JOINT_TRIM_FILE=` (empty) turns it off.

Once `~/.dume/sag.json` exists, pose moves (`dume goto`, `DumeArm.goto` / `follow_path`) aim
above the asked height by the droop at that reach, so the tip lands where it was asked to. The
correction is capped at 20 mm and never lowers a target. Stick teleop, macros and joint-space
moves are not corrected. To turn it off, set `sag_compensation=False` in `ControllerConfig`,
run with `DUME_SAG_FILE=` (empty), or delete the file.

## Camera (`dume camera`)

A UVC colour camera (Arducam, fixed focus) on a mount pegged into the base. `docker/dume` passes
every `/dev/video*` into the container (`DUME_NO_CAMERA=1` skips it).

```bash
dume camera                       # open it, print size / brightness / frame rate, save one frame
dume camera --exposure 150        # manual exposure (auto is the default)
dume camera --joints              # also read the arm: saves <name>.jpg + <name>.json (joints, timestamps)
```

Frames are 1280x800 BGR over MJPG: about 60 fps on the Jetson itself, about 30 decoded inside
the container. Uncompressed (YUYV) is capped at 10 fps by the camera. Frames land in
`~/.dume/camera/`. `dume.camera.Camera` is the capture wrapper (each frame carries a
`time.monotonic()` stamp) and `dume.camera.snap(camera, arm)` returns a frame with the joints
read right after it, the pair camera-to-arm calibration is built from.

Lens calibration uses a ChArUco board (DICT_4X4_50, 7 x 5 squares of 30 mm, one Letter sheet):

```bash
dume camera board                        # writes ~/.dume/camera/charuco-board.pdf; print at 100%
dume camera calibrate --square-mm 29.8   # the square size as measured with a ruler
```

Another board works too: `--squares 11x8 --dict 5X5_100 --marker-mm 15` (and `--legacy` for boards
made with OpenCV older than 4.6). `calibrate` needs no display: wave the board through the picture 10 to 35 cm away, tilted and
into the corners, and it takes a view each time the board is seen somewhere new, printing
which regions of the picture are covered. It solves the camera matrix and distortion (plain
model, or the rational one if that fits better), reports the error and field of view, and
saves `~/.dume/camera_intrinsics.json` (not if the error is over 1 px). The views are kept
beside it. Loose tags for locating things in the arm's frame use ids 40-49 of the same
dictionary. Not done yet: the camera's pose in the arm's frame.

## Picking by sight (`dume pick`)

```bash
dume pick --look     # lift out of view, report what is on the mat, save the annotated picture
dume pick            # ... then grasp the nearest object that fits, lift it, put it back
dume pick --keep     # hold it up until Enter
```

From wherever it is, the arm first lifts up out of the camera's view (it does not swing to a
set pose), then one frame is searched for anything that does
not look like the mat (the mat's shading is modelled as a smooth surface, so uneven light is
not an object). An object's bottom centre in the picture is where it meets the mat, and a
pixel on the mat maps to one point on the desk (the plane-to-plane homography, computed as a
ray through the calibrated lens meeting the mat plane). Its width in the picture gives a rough
size; the centre is taken half a width further along the line of sight. The gripper comes
straight down with its fixed jaw just behind the object (the base side) and the moving jaw
open all the way in front of it, closes onto it, lifts, and puts it back.

Limits today: the camera pose is the mount's CAD pose (`~/.dume/camera_pose.json` overrides
it), so expect up to a centimetre of error; dark objects on the dark mat are invisible; the
workspace is the ring of mat the gripper reaches (tip 10.5 to 34.5 cm from the pan axis,
straight down when it can, leaning forward when the object is further out), cut at the mat's
right edge; objects wider than 55 mm are refused; two objects one
behind the other merge into one. The wrist turns so the jaws close across the width the
camera measures (the magenta line on the dashboard picture), with the fixed jaw on whichever
side needs less wrist roll. How deep an object runs along the camera's line of sight is not
seen, so it is guessed to be as deep as it is wide, and a long object lying across the view
reads as too wide.

## Clearing the mat (`dume cleanup`)

```bash
dume save-pose --name drop    # once: hold the gripper over the box
dume cleanup                  # pick up everything reachable and drop it in the box
dume cleanup --lower-mm 60    # lower further into the box before letting go (default 40)
```

It lifts up out of the camera's view, looks once, then works through what it saw: pick the next object,
raise it, swing to the `drop` pose, lower it straight down, let go, straight on to the next.
The arm does not lift until the jaws have stopped closing, and where they stopped says whether
anything is held: jaws that shut all the way grasped nothing, so nothing is carried to the box
and the arm lifts up where it is to look again. It also looks again when the list is
finished, to confirm the mat is clear. It stops when nothing reachable is left, when the same
spot has come up empty three times, or after `--max` objects. Then it folds to zero and
waits with the arm powered: press `c` to clean up again, `q` to quit. Each look is
saved as `~/.dume/camera/cleanup-<time>.jpg`.

## Camera dashboard (`dume dashboard`)

A live page of what the camera sees, with the workspace outline and every object `dume pick`
would find drawn on it (bottom-centre dot, estimated centre, size), plus a table of positions.

```bash
dume dashboard                    # http://<machine>.local:8000/camA until Ctrl-C
sudo deploy/install-dashboard.sh  # on the Jetson: runs it at boot, at http://sauron.local/camA
```

The installer adds two services: the dashboard itself (port 80 is redirected to 8000 so it
runs as an ordinary user) and an mDNS alias so the machine also answers to `sauron.local`.
The dashboard owns the camera while it runs; `dume pick` notices and looks through it
(`/camA/frame.jpg`), and `dume camera` will fail until it is stopped
(`sudo systemctl stop dume-dashboard`). The arm itself counts as an object when it is in view.
Other paths: `/camA/stream.mjpg` (the annotated video), `/camA/state.json` (the numbers).

## Simulation (`dume sim`)

A PyBullet harness that runs the exact control stack over a kinematic arm — no hardware needed.
It doubles as the teleop-feel test rig and the cockpit for recording demonstrations.

```bash
./run_sim.sh                 # keyboard + demo scene
.venv/bin/dume sim --keyboard --scene
.venv/bin/dume sim --noise 0.5    # inject servo-feedback noise to feel the smoothing
```

- **Drive:** keyboard (`WASD` = X/Y, `R`/`F` = Z, arrows = wrist, `O`/`C` = gripper, `M` = mode, hold `Shift` = turbo) or an Xbox pad (hold `RB` = turbo).
- **Grab:** a dynamic box rests on the ground; close the gripper near it to pick it up, open to drop it.
- **Navigate:** OnShape-style — left-drag orbit, `Ctrl`+left-drag pan, scroll to zoom.

## Architecture

```
input_xbox / input_keyboard  -->  Command  -->  controller  -->  arm (ArmIO)
                                                  |  ^
                               planning, kinematics, forces
```

| Module | Owns |
|---|---|
| `service.py` | `DumeArm`, the public facade: `goto`, `follow_path`, `jog`, `home`, `goto_joints`, `run_teleop` |
| `controller.py` | the 50 Hz control core: commanded reference, jog solver, slew/jerk limits, joint moves |
| `kinematics.py` | FK / IK / Jacobian / gravity torques over lerobot's placo solver, plus the DLS jog solver |
| `planning.py` | Cartesian trajectories with trapezoidal timing |
| `arm.py` | `ArmIO` protocol; `SO101Arm` (hardware via lerobot) and `SimArm` (kinematic stand-in) |
| `sim_world.py` | PyBullet scene, renderer, `PyBulletArm` (physics-backed `ArmIO`), GUI navigation |
| `forces.py` | `ForceEstimator`: load minus gravity, filtered, mapped to an end-effector wrench |
| `sag.py` | desk-touch droop probe, the droop-versus-reach curve, and a fake sagging arm for tests |
| `macros.py`, `poses.py` | hand-guided recordings and named joint setpoints, persisted under `~/.dume/` |
| `input_xbox.py`, `input_keyboard.py`, `input_terminal.py` | pad, sim keyboard and SSH-terminal keyboard into a shared `Command` |
| `input_remote.py` | Xbox pad streamed over UDP from another machine (`pad-send` / `run --remote-pad`) |
| `config.py` | every tunable: feel, limits, gripper, sag compensation, the Xbox map |
| `dataset.py`, `policy.py` | episode recording and the policy interface for imitation learning |
| `geometry.py` | pure 4x4 pose math |
| `cli.py` | the `dume` command |

Joint vectors are length 6 in URDF order: `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex,
wrist_roll, gripper`. The first five are degrees; the gripper is normalised 0-100.

## Status

| Area | State |
|---|---|
| Teleop, goto, named poses, macros | live on hardware |
| Physics sim with grasping | live |
| Force sensing (`dume feel`) | built; 50 Hz confirmed on hardware; `dume gravity-sweep` calibration verified in sim, first hardware run pending |
| Sag compensation (`dume sag-probe`) | built; probe runs on the arm, but the 2026-12-06 runs crossed a mousepad edge and measured its 1.5 mm step, not droop, so no curve is active. Either side of the edge the landing height is flat to about 1 mm. The probe needs a flat surface and cannot see a droop that is the same at every reach |
| Grasp sensing, collision detection, compliance, zero-g | designed, not built ([design](docs/superpowers/specs/2026-09-08-force-sensing-design.md)) |
| Perception | camera and lens calibration up on the Jetson 2026-12-06; `dume pick` finds an object on the mat and grasps it (camera pose from CAD, not yet measured). The earlier end-effector camera stack was removed on 2026-09-14 |
| Imitation learning | recording format and policy interface exist; diffusion-policy training is a stub |

Design notes for each feature live in `docs/superpowers/specs/`.

## License

[MIT](LICENSE).
