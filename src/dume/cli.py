"""``dume`` command-line entry point — a thin consumer of :class:`dume.service.DumeArm`.

    dume find-port              discover the arm's serial port (wraps lerobot)
    dume calibrate              one-time SO-101 calibration (wraps lerobot)
    dume axes                   print live controller axes/buttons (verify mapping)
    dume save-pose [--name N]   hand-pose the arm, hit Enter to save its joints (default: start)
    dume run [--dry-run]        Xbox teleoperation (velocity jog + pose mode)
    dume record                 record a hand-guided macro onto a digit key (played in `run`)
    dume goto X Y Z R P Y       move to an absolute pose (metres, radians)
    dume feel [--log F.csv]     live per-joint load / modelled gravity / residual readout
    dume pad-send HOST          stream this machine's Xbox pad to `dume run --remote-pad` on HOST
    dume shell (or bare dume)   load lerobot once, then run any of the above at a prompt
"""

from __future__ import annotations

import argparse
import contextlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from dume._loading import loading
from dume.config import ControllerConfig


def _lerobot_script(name: str) -> str:
    candidate = Path(sys.executable).parent / name
    return str(candidate) if candidate.exists() else (shutil.which(name) or name)


def cmd_find_port(args) -> int:
    return subprocess.call([_lerobot_script("lerobot-find-port")])


def cmd_calibrate(args) -> int:
    from dume.arm import resolve_serial_port, tolerate_mixed_firmware

    cfg = ControllerConfig()
    # Resolve like SO101Arm.connect does, so a missing default (e.g. the by-id path inside the
    # container, where the arm is /dev/ttyACM0) still finds the arm.
    port = resolve_serial_port(args.port or cfg.port)
    # In-process rather than a lerobot-calibrate subprocess, so the slow import runs under the
    # spinner and keys typed meanwhile are flushed before lerobot's first "press ENTER".
    with loading():
        from lerobot.scripts import lerobot_calibrate
    sys.argv = [
        "lerobot-calibrate",
        "--robot.type=so101_follower",
        f"--robot.port={port}",
        f"--robot.id={args.id or cfg.robot_id}",
    ]
    tolerate_mixed_firmware()
    lerobot_calibrate.main()
    return 0


def cmd_axes(args) -> int:
    from dume.config import XboxMap
    from dume.input_xbox import XboxController
    from dume.padview import render_pad

    xb = XboxController()
    xb.connect()
    m = XboxMap()
    print(f"Connected: {xb.name}. Move sticks/triggers/buttons. Ctrl-C to quit.\n")

    import pygame

    def trig(idx: int) -> float:
        return float(np.clip((xb._axis(idx) + 1.0) / 2.0, 0.0, 1.0))

    sys.stdout.write("\033[?25l")  # hide cursor while we repaint in place
    first = True
    try:
        while True:
            pygame.event.pump()
            buttons = {
                "X:gmode": xb._button(m.btn_x),
                "B:mode": xb._button(m.btn_b),
                "L3:Zup": xb._button(m.btn_l3),
                "R3:Zdn": xb._button(m.btn_r3),
                "D-Up": xb._button(m.btn_dpad_up),
                "D-Down": xb._button(m.btn_dpad_down),
                "D-Left": xb._button(m.btn_dpad_left),
                "D-Right": xb._button(m.btn_dpad_right),
            }
            frame = render_pad(
                xb._axis(m.axis_left_x),
                xb._axis(m.axis_left_y),
                xb._axis(m.axis_right_x),
                xb._axis(m.axis_right_y),
                trig(m.axis_lt),
                trig(m.axis_rt),
                buttons,
            )
            lines = frame.split("\n")
            if not first:
                sys.stdout.write(f"\033[{len(lines)}A")  # back up to the top of the block
            sys.stdout.write("\r" + "\n".join(line + "\033[K" for line in lines) + "\n")
            sys.stdout.flush()
            first = False
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\033[?25h\n")  # restore cursor
        sys.stdout.flush()
        xb.disconnect()
    return 0


def _status_printer(every: int = 5):
    state = {"i": 0, "t": None, "hz": 0.0}

    def on_tick(tel):
        # Effective loop rate (EMA-smoothed) — if this sits well below 50 Hz, stepped motion is a
        # timing/serial-latency problem, not the control pipeline.
        now = time.perf_counter()
        if state["t"] is not None:
            inst = 1.0 / max(now - state["t"], 1e-6)
            state["hz"] = inst if state["hz"] == 0 else 0.9 * state["hz"] + 0.1 * inst
        state["t"] = now
        state["i"] += 1
        if state["i"] % every:
            return
        x, y, z = tel.target_xyzrpy[:3]
        lock = "LOCK" if tel.orientation_lock else "free"
        traj = "traj" if tel.trajectory_active else "hold"
        sing = " SINGULAR" if tel.near_singular else ""
        print(
            f"[{tel.mode.value:8}] xyz=({x:+.3f},{y:+.3f},{z:+.3f}) "
            f"grip={tel.gripper:5.1f} {traj} err={tel.tracking_pos_err_mm:4.0f}mm "
            f"margin={tel.min_joint_margin_deg:4.0f}°({tel.margin_joint}) {state['hz']:4.0f}Hz{sing}   ",
            end="\r",
            flush=True,
        )

    return on_tick


def cmd_save_pose(args) -> int:
    from dume.arm import MOTOR_ORDER, SO101Arm, load_joint_trim
    from dume.poses import DEFAULT_JOINT_STORE, JointPoseStore

    cfg = ControllerConfig()
    arm = SO101Arm(args.port or cfg.port, args.id or cfg.robot_id,
                   joint_trim=load_joint_trim(cfg.joint_trim_file))
    arm.connect()
    try:
        if not arm.is_calibrated():
            print("Arm is not calibrated. Run `dume calibrate` first.", file=sys.stderr)
            return 2
        if args.relax:
            arm.relax()
            print("Torque disabled — move the arm by hand to the pose you want.")
        else:
            print("Torque held — pose the arm however you like (e.g. via teleop).")
        try:
            input(f"Press Enter to save '{args.name}' (Ctrl-C to cancel)... ")
        except (EOFError, KeyboardInterrupt):
            print("\nCancelled — nothing saved.")
            return 1
        joints = arm.read_joints()
    finally:
        arm.disconnect()

    store = JointPoseStore(args.file or DEFAULT_JOINT_STORE)
    store.set(args.name, joints)
    pretty = ", ".join(f"{m}={joints[i]:.1f}" for i, m in enumerate(MOTOR_ORDER))
    print(f"Saved '{args.name}' to {store.path}\n  {pretty}")
    return 0


def cmd_record(args) -> int:
    """Record a hand-guided macro: name it, bind it to a digit, count down, then the arm
    goes limp and samples its measured joints every tick until space stops the take."""
    from dume.macros import Macro, MacroStore, RawKeys, trim_idle
    from dume.service import DumeArm

    store = MacroStore(args.file) if args.file else MacroStore()
    name = input("Macro name: ").strip()
    if not name:
        print("A macro needs a name.", file=sys.stderr)
        return 2
    while True:
        key = input("Keybind (0-9): ").strip()
        if len(key) == 1 and key.isdigit():
            break
        print("Pick a single digit 0-9.")
    existing = store.get(key)
    if existing and input(f"Key {key} holds '{existing.name}'. Overwrite? [y/N] ").lower() != "y":
        return 0

    with DumeArm() as arm:
        if not arm.arm.is_calibrated():
            print("Arm is not calibrated. Run `dume calibrate` first.", file=sys.stderr)
            return 2
        for n in (3, 2, 1):
            print(f"Recording in {n}...")
            time.sleep(1.0)
        arm.arm.relax()
        print("RECORDING — move the arm by hand. Space stops the take.")
        dt = arm.config.dt
        frames = []
        with RawKeys() as keys:
            while keys.get() != " ":
                t0 = time.perf_counter()
                frames.append(arm.arm.read_joints().copy())
                sleep = dt - (time.perf_counter() - t0)
                if sleep > 0:
                    time.sleep(sleep)
        arm.arm.engage()
        arm.arm.write_joints(frames[-1])  # hold where the hand left it
        arm.controller._sync_to_joints(frames[-1].copy())
        kept = trim_idle(np.array(frames))
        store.set(Macro(name=name, key=key, dt=dt, frames=kept))
        cut = (len(frames) - len(kept)) * dt
        print(f"Saved '{name}' to key {key}: {len(kept)} frames, {len(kept) * dt:.1f}s"
              + (f" ({cut:.1f}s of idle head/tail trimmed)." if cut > 0.05 else "."))
    return 0


class _QuitTeleop(Exception):
    """Raised from the teleop poll to leave the loop cleanly (q: stow, then quit)."""


def cmd_run(args) -> int:
    from dume.config import GripperMode
    from dume.input_xbox import XboxController
    from dume.macros import MacroStore, RawKeys, play_macro
    from dume import gravity_sweep as gs
    from dume import sag
    from dume.service import DumeArm

    cfg = ControllerConfig()
    if args.keyboard:
        # SQUEEZE maps trigger travel 1:1 to the jaw, which a key can't express (released = shut).
        # RATE integrates while o/c are held, which is what a keyboard can do.
        cfg.gripper_mode_default = GripperMode.RATE
    with DumeArm(config=cfg, dry_run=args.dry_run) as arm:
        if not args.dry_run and not arm.arm.is_calibrated():
            print("Arm is not calibrated. Run `dume calibrate` first.", file=sys.stderr)
            return 2
        print(f"Mode: {'DRY-RUN (no motion)' if args.dry_run else 'LIVE'}")
        if args.dry_run:
            print("No hardware will move. Use this to feel out IK + smoothing.")
        if args.keyboard:
            from dume.input_terminal import HELP, TerminalKeyboard

            if not sys.stdin.isatty():
                print("--keyboard needs an interactive terminal (ssh -t / docker -it).", file=sys.stderr)
                return 2
            xb = TerminalKeyboard(speed=args.kb_speed)
            print(f"Controller: {xb.name} (speed {args.kb_speed:.2f})\n{HELP}")
        else:
            if args.remote_pad:
                from dume.input_remote import RemoteXboxController

                def _link(ok: bool) -> None:
                    print("\nPad link restored." if ok else "\nPad link LOST — holding position.", flush=True)

                xb = RemoteXboxController(
                    mapping=arm.config.xbox, port=args.pad_port, timeout_s=args.pad_timeout,
                    on_link_change=_link,
                )
            else:
                xb = XboxController(mapping=arm.config.xbox)
            xb.connect()
            print(f"Controller: {xb.name}")
            print(
                "Left stick: X/Y  |  Right stick: Z (L3 up / R3 down)  |  D-pad: pitch (U/D), roll (L/R)\n"
                "RT: gripper (squeeze)  |  X: gripper mode (squeeze/rate)  |  B: velocity/freeze  |  q: stow + quit  |  Ctrl-C: quit in place"
            )
        macros = MacroStore(args.macro_file) if args.macro_file else MacroStore()
        if macros.items():
            bound = "  ".join(f"[{k}] {m.name}" for k, m in macros.items())
            print(f"Macros: {bound}  (press the digit to play; space aborts mid-macro)")
        print("Space: toggle a limp gripper (torque off — position the jaw by hand; space or a macro re-grips)")
        try:
            with contextlib.ExitStack() as stack:
                on_tick = _status_printer()
                # The terminal keyboard owns stdin itself (jog keys + space/digits), so it is
                # also the raw-key reader; two readers would steal each other's bytes.
                keys = stack.enter_context(xb if args.keyboard else RawKeys())
                gripper_limp = False
                abort = lambda: keys.get() == " "  # noqa: E731 — space aborts any scripted motion
                keep_going = lambda: not abort()  # noqa: E731

                # Startup: the arm lives folded at pan 0 ("zero"). From there it rises to READY so
                # control starts clear of its joint stops; from anywhere else it starts in place.
                if not args.no_stow and sag.is_resting(arm.get_joints()):
                    print("Rising from zero — space aborts.")
                    arm.goto_joints(gs.READY, on_tick=keep_going)
                    arm.controller.home_joints = gs.READY.copy()  # 'home' returns here, not onto the stops
                    print("You have control.")

                def engage_gripper_if_limp():
                    nonlocal gripper_limp
                    if gripper_limp:
                        arm.arm.engage_gripper()
                        gripper_limp = False

                def poll():
                    nonlocal gripper_limp
                    k = keys.get()
                    if k == " ":
                        if gripper_limp:
                            engage_gripper_if_limp()
                            print("\nGripper re-engaged (following the trigger).")
                        else:
                            arm.arm.relax_gripper()
                            gripper_limp = True
                            print("\nGripper limp — space re-grips.")
                    elif k in ("q", "Q"):
                        engage_gripper_if_limp()
                        if not args.no_stow:
                            print("\nStowing to zero — space aborts and keeps control.")
                            for leg in (gs.READY, sag.REST_POSE):
                                arm.goto_joints(leg, on_tick=keep_going)
                                if np.max(np.abs(arm.get_joints()[:5] - leg[:5])) > 2.0:
                                    print("Stow aborted — holding here; q to try again.")
                                    return xb.poll()
                            print("Stowed.")
                        raise _QuitTeleop
                    elif k is not None and k.isdigit():
                        macro = macros.get(k)
                        if macro is not None:
                            engage_gripper_if_limp()
                            print(f"\nMacro '{macro.name}' [{k}] — space aborts.")
                            done = play_macro(arm, macro, abort=lambda: keys.get() == " ")
                            print("Macro done." if done else "Macro aborted — holding here.")
                    return xb.poll()
                try:
                    arm.run_teleop(poll, on_tick=on_tick)
                except _QuitTeleop:
                    pass
        finally:
            xb.disconnect()
            print("\nStopped.")
    return 0


def cmd_pad_send(args) -> int:
    """Mac side of --remote-pad: read the local Xbox pad and stream it to the arm host."""
    from dume.input_remote import run_sender

    return run_sender(args.host, args.port, hz=args.hz)


def cmd_sim(args) -> int:
    """Interactive PyBullet sim: drive the SO-101 in a 3D window with the Xbox controller.

    One faithful path — the control stack drives a *physics-backed* arm (``PyBulletArm``: motors +
    real contacts), so the sim shows how the code behaves IRL. ``--scene`` spawns a graspable box
    (jaws close, friction holds it, opening drops it — fully emergent, no magnet).
    """
    import pybullet as pb

    from dume.input_xbox import XboxController
    from dume.poses import HOME_JOINTS
    from dume.service import DumeArm
    from dume.sim_world import (
        OrbitCameraNav, PyBulletArm, SceneObject, SimRenderer, SimScene,
    )

    cfg = ControllerConfig()
    has_scene = args.scene
    # Physics always on (gravity + ground); a scene just adds a box. The control stack drives the
    # PyBulletArm directly, so the GUI shows the physical arm — no separate commanded-joint mirror.
    renderer = SimRenderer(urdf_path=cfg.urdf_path, gui=True, dynamic=True)
    renderer.set_joints(HOME_JOINTS)  # start posed at HOME; connect() then holds it with motors
    arm = DumeArm(config=cfg, arm=PyBulletArm(renderer, dt=cfg.dt))
    arm.connect()
    if args.noise > 0:
        print("--noise is ignored in the physics sim (feedback is real); use `run --dry-run` for it.")
    # Lighten the GUI: no shadows, no side panels, no extra software renderer pass. Also kill
    # PyBullet's built-in keyboard shortcuts: they bind w=wireframe, a=AABB, g=grid, which collide
    # with our WASD/G control keys (pressing W to drive forward would flip the view to wireframe).
    # getKeyboardEvents still delivers the keys to our KeyboardController; only PyBullet's own
    # handling is suppressed.
    for flag in (
        pb.COV_ENABLE_SHADOWS,
        pb.COV_ENABLE_GUI,
        pb.COV_ENABLE_TINY_RENDERER,
        pb.COV_ENABLE_KEYBOARD_SHORTCUTS,
    ):
        pb.configureDebugVisualizer(flag, 0, physicsClientId=renderer.client)
    nav = OrbitCameraNav(renderer)  # OnShape-style: left-drag orbit, Ctrl+left-drag pan, wheel zoom
    CTRL_KEY = getattr(pb, "B3G_CONTROL", None)

    box_id = None
    if has_scene:
        scene = SimScene()
        # Dynamic (mass > 0) so it rests on the ground plane and can be grabbed.
        scene.add(SceneObject("target", "box", half_extents=[0.025, 0.025, 0.025],
                              position=[0.28, 0.0, 0.05], rgba=[0.1, 0.6, 1.0, 1.0], mass=0.05))
        renderer.load_scene(scene)
        box_id = renderer.scene_bodies["target"]

    def on_tick(tel):
        # The physics arm moves itself — motors are stepped inside PyBulletArm.write_joints, so
        # there's no commanded-joint mirror to apply here. OnShape-style camera: reuse the keyboard
        # controller's last events (getKeyboardEvents consumes on read) for the Ctrl check; fall
        # back to a fresh read under an Xbox pad.
        keys = getattr(source, "last_keys", None)
        if keys is None:
            keys = pb.getKeyboardEvents(physicsClientId=renderer.client)
        ctrl = CTRL_KEY is not None and bool(keys.get(CTRL_KEY, 0) & pb.KEY_IS_DOWN)
        nav.update(ctrl)
        if box_id is not None:  # grip readout: real contact points + normal force, and box height
            n, f = renderer.contact_points(renderer.arm_body, box_id)
            bz = pb.getBasePositionAndOrientation(box_id, physicsClientId=renderer.client)[0][2]
            print(f"grip: contacts={n} force={f:5.1f}N  box_z={bz:+.3f}m   ", end="\r", flush=True)

    from dume.input_keyboard import KeyboardController

    _KB_HELP = (
        "Keyboard (focus the PyBullet window): WASD = X/Y, R/F = Z up/down, "
        "arrows = wrist pitch/roll, O/C = gripper open/close, [ / ] = snap closed/open, "
        "M = velocity/freeze, Ctrl-C in this terminal = quit"
    )
    _PAD_HELP = (
        "Left stick: X/Y | Right stick: Z | D-pad: wrist pitch/roll | LT/RT: gripper | "
        "X: gripper mode | B: velocity/freeze | RB: turbo | Ctrl-C: quit"
    )
    _MOUSE_HELP = "Camera: drag = orbit, Ctrl+drag = pan, scroll = zoom"

    if args.keyboard:
        source = KeyboardController(renderer.client)
        source.connect()
        print("Input: keyboard.\n" + _KB_HELP)
    else:
        try:
            source = XboxController(mapping=arm.config.xbox)
            source.connect()
            print(f"Controller: {source.name}\n" + _PAD_HELP)
        except Exception as exc:  # no pad attached — fall back to keyboard
            source = KeyboardController(renderer.client)
            source.connect()
            print(f"No pad ({exc}); using keyboard.\n" + _KB_HELP)

    print(_MOUSE_HELP)
    try:
        arm.run_teleop(source.poll, on_tick=on_tick)
    except KeyboardInterrupt:
        pass
    finally:
        source.disconnect()
        renderer.disconnect()
        arm.disconnect()
        print("\nStopped.")
    return 0


def cmd_goto(args) -> int:
    from dume.service import DumeArm

    target = np.array(args.pose, dtype=float)
    with DumeArm(dry_run=args.dry_run) as arm:
        if not args.dry_run and not arm.arm.is_calibrated():
            print("Arm is not calibrated. Run `dume calibrate` first.", file=sys.stderr)
            return 2
        print("start xyzrpy:", np.round(arm.get_xyzrpy(), 4))
        arm.goto(target, wait=True)
        print("final xyzrpy:", np.round(arm.get_xyzrpy(), 4))
    return 0


def cmd_feel(args) -> int:
    """Live force readout: raw servo load, modelled gravity, and their residual, per joint.

    The arm holds wherever it is (torque on — load is meaningless with torque off), so pushing
    on a link shows up as residual on the joints upstream of it. ``--log`` records every sample
    for the calibration sweep that fits ``scale`` (see the force-sensing design doc). The status
    line's Hz is the achieved rate *with* the extra load read on the bus.
    """
    from dume.arm import SimArm
    from dume.forces import ForceEstimator, LoadLogger, format_feel
    from dume.kinematics import Kinematics
    from dume.poses import HOME_JOINTS
    from dume.service import DumeArm

    sim = None
    if args.dry_run:
        # A perfect servo holding a perfect model: load == modelled gravity, residual == 0.
        # Non-zero residual in dry-run therefore means the pipeline itself is broken.
        model = Kinematics()
        sim = SimArm(initial_joints=HOME_JOINTS, load_source=lambda q: model.gravity_torques(q))
    with DumeArm(dry_run=args.dry_run, arm=sim) as arm:
        if not args.dry_run and not arm.arm.is_calibrated():
            print("Arm is not calibrated. Run `dume calibrate` first.", file=sys.stderr)
            return 2
        est = ForceEstimator(arm.kin, scale=args.scale, friction_floor=args.floor, alpha=args.alpha)
        read_voltage = getattr(arm.arm, "read_voltage", None)
        names = arm.kin.joint_names
        n_lines = len(names) + 2
        print(f"Mode: {'DRY-RUN (synthetic load = modelled gravity; residual must read 0)' if args.dry_run else 'LIVE'}")
        print("Holding position. Push on the arm to see residual load. Ctrl-C to quit.")
        if args.log:
            print(f"Logging samples to {args.log}")
        period = 1.0 / args.hz
        with contextlib.ExitStack() as stack:
            log = stack.enter_context(LoadLogger(args.log, names)) if args.log else None
            voltage = None
            hz = 0.0
            t_start = t_prev = time.perf_counter()
            tick = 0
            print("\n" * (n_lines - 1), end="")
            try:
                while args.seconds is None or time.perf_counter() - t_start < args.seconds:
                    t0 = time.perf_counter()
                    q = arm.arm.read_joints()
                    reading = est.update(q, arm.arm.read_loads())
                    if read_voltage is not None and tick % 25 == 0:
                        voltage = read_voltage()
                    if tick > 0:  # first interval is just setup time, not a loop period
                        inst = 1.0 / max(t0 - t_prev, 1e-6)
                        hz = inst if tick == 1 else 0.9 * hz + 0.1 * inst
                    t_prev = t0
                    if log is not None:
                        log.write(round(t0 - t_start, 4), reading, voltage=voltage)
                    if tick % args.every == 0:
                        sys.stdout.write(f"\033[{n_lines}F\033[J")
                        print(format_feel(names, reading, voltage=voltage, hz=hz), flush=True)
                    tick += 1
                    sleep = period - (time.perf_counter() - t0)
                    if sleep > 0:
                        time.sleep(sleep)
            except KeyboardInterrupt:
                pass
    print("Stopped.")
    return 0


def cmd_gravity_sweep(args) -> int:
    """Drive the arm through the gravity-calibration poses and fit servo load to the model.

    Each pose (pan 0, nothing extended left or backward) is approached once from above and
    once from below; the mean load is the gravity load and half the gap is the friction band.
    From stowed it plays the ``unstow`` macro first and ``stow`` at the end. Ctrl-C stops
    in place (the arm holds). Results go to ``~/.dume/gravity/sweep-<time>.json``.
    """
    import json
    from dataclasses import asdict

    from dume import gravity_sweep as gs
    from dume.macros import MacroStore, play_macro
    from dume.service import DumeArm

    cfg = ControllerConfig()
    if args.sim:
        from dume.sim_world import PyBulletArm, SimRenderer

        renderer = SimRenderer(urdf_path=cfg.urdf_path, gui=args.gui, dynamic=True)
        renderer.set_joints(gs.READY)
        ctx = DumeArm(config=cfg, arm=PyBulletArm(renderer, dt=cfg.dt))
    else:
        ctx = DumeArm(config=cfg)
    with ctx as arm:
        io, kin = arm.arm, arm.kin
        if not args.sim and not io.is_calibrated():
            print("Arm is not calibrated. Run `dume calibrate` first.", file=sys.stderr)
            return 2
        poses = gs.choose_poses(kin, args.poses, approach_deg=args.approach)
        q = io.read_joints()
        macros = MacroStore()
        unstowed = False
        if q[0] < -60:  # parked on the stow side
            unstow = macros.by_name("unstow")
            if unstow is None:
                print("Arm looks stowed but there is no 'unstow' macro. Unstow it first.", file=sys.stderr)
                return 2
            print("Unstowing (macro 'unstow')...")
            if not play_macro(arm, unstow):
                print("Unstow did not finish; stopping.", file=sys.stderr)
                return 1
            unstowed = True
            q = io.read_joints()
        if not gs.segment_ok(kin, q, gs.READY):
            print(f"No safe straight path from the current pose {np.round(q, 1)} to READY "
                  f"{np.round(gs.READY, 1)}. Move the arm near READY (or stow it) first.", file=sys.stderr)
            return 2
        waypoints = gs.plan(kin, poses, gs.READY, approach_deg=args.approach)
        n_meas = sum(w.measure for w in waypoints)
        est = n_meas * (args.settle + args.sample) + 1.2 * sum(
            float(np.max(np.abs(b.q[:5] - a.q[:5]))) for a, b in zip([gs.Waypoint(gs.READY)] + waypoints[:-1], waypoints)
        ) / args.speed
        print(f"{len(poses)} poses, {n_meas} measurements, about {est:.0f} s at {args.speed:.0f} deg/s.")
        print("Pan stays at 0 the whole time. Ctrl-C stops in place (the arm holds).")
        if not args.sim and not args.yes:
            input("Clear the space in front of and above the arm, then press Enter to start... ")
        realtime = not args.sim

        def progress(i, n, s):
            j = list(gs.FIT_JOINTS)
            print(f"  [{i:2d}/{n}] pose {s.pose_index:2d} from {'above' if s.approach > 0 else 'below'}"
                  f"  load {np.round(np.array(s.load)[j]).astype(int)}  tau {np.round(np.array(s.tau)[j], 3)}")

        samples, aborted = [], False
        try:
            if gs.move_slow(io, q, gs.READY, speed_dps=args.speed, dt=cfg.dt, realtime=realtime):
                samples = gs.run(io, kin, waypoints, gs.READY, speed_dps=args.speed, settle_s=args.settle,
                                 sample_s=args.sample, dt=cfg.dt, realtime=realtime, on_progress=progress)
        except KeyboardInterrupt:
            aborted = True
            print("\nStopped; the arm is holding where it is.")
        fit = gs.fit(samples)
        names = kin.joint_names
        print(f"\n{'joint':<14}{'scale/Nm':>10}{'offset':>8}{'friction':>10}{'sag deg/Nm':>12}{'resid sd':>10}")
        for jf in fit.joints:
            print(f"{names[jf.joint]:<14}{jf.scale:10.1f}{jf.offset:8.1f}{jf.friction:10.1f}{jf.sag_k:12.2f}{jf.resid_sd:10.1f}")
        print(f"shared scale: {fit.shared_scale:.1f} load units per N*m")
        out = Path(args.out) if args.out else Path.home() / ".dume" / "gravity" / time.strftime("sweep-%Y%m%d-%H%M%S.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"sim": bool(args.sim), "aborted": aborted,
                                   "settings": {k: getattr(args, k) for k in ("speed", "settle", "sample", "approach", "poses")},
                                   "fit": asdict(fit), "samples": [asdict(s) for s in samples]}, indent=1))
        print(f"Saved {out}")
        if unstowed and not aborted:
            stow = macros.by_name("stow")
            if stow is not None:
                arm.controller._sync_to_joints(io.read_joints())
                print("Stowing (macro 'stow')...")
                play_macro(arm, stow)
    return 1 if aborted else 0

def cmd_sag_probe(args) -> int:
    """Measure how far the tip droops across the reach by touching the desk.

    Gripper straight down, pan at 0: the tip is lowered 1 mm at a time at each reach until the
    measured height stops following the commanded one (it has landed). The desk is flat, so
    the change in landing height from reach to reach is the droop. Saved to ``~/.dume/sag.json``,
    which pose moves (``goto``) then use to raise their targets. No gravity model involved.
    From stowed it plays ``unstow`` first and ``stow`` after. Ctrl-C stops in place.
    """
    from dume import gravity_sweep as gs
    from dume import sag
    from dume.macros import MacroStore, play_macro
    from dume.service import DumeArm

    cfg = ControllerConfig()
    xs = [float(x) for x in args.reach] if args.reach else sag.default_reaches()
    if args.sim:
        from dume.kinematics import Kinematics

        fake = sag.SaggyArm(Kinematics(cfg.urdf_path, cfg.ee_frame), sag.demo_droop, encoder_noise_deg=0.03)
        ctx = DumeArm(config=cfg, arm=fake)
    else:
        ctx = DumeArm(config=cfg)
    with ctx as arm:
        io, kin = arm.arm, arm.kin
        if not args.sim and not io.is_calibrated():
            print("Arm is not calibrated. Run `dume calibrate` first.", file=sys.stderr)
            return 2
        q = io.read_joints()
        macros = MacroStore()
        unstowed = False
        if q[0] < -60:  # parked on the stow side
            unstow = macros.by_name("unstow")
            if unstow is None:
                print("Arm looks stowed but there is no 'unstow' macro. Unstow it first.", file=sys.stderr)
                return 2
            print("Unstowing (macro 'unstow')...")
            if not play_macro(arm, unstow):
                print("Unstow did not finish; stopping.", file=sys.stderr)
                return 1
            unstowed = True
            q = io.read_joints()
        # Folded on its stops in front of the base (where it lies with torque off, e.g. after
        # `dume calibrate`): the workspace check rejects that pose, but rising straight to READY
        # from it only unfolds the arm forward and up.
        resting = sag.is_resting(q)
        if not resting and not gs.segment_ok(kin, q, gs.READY):
            print(f"No safe straight path from the current pose {np.round(q, 1)} to READY "
                  f"{np.round(gs.READY, 1)}. Move the arm near READY (or stow it) first.", file=sys.stderr)
            return 2
        rest_pose = sag.rest_return_pose(q) if resting else None
        if resting:
            print("Arm is folded at rest in front of the base; it will rise to READY and fold back after.")
        print(f"{len(xs)} touches, tip {xs[0] * 100:.0f} to {xs[-1] * 100:.0f} cm in front of the base, "
              f"about {len(xs) * 25} s. Pan stays at 0.")
        print("The tip presses the desk lightly each time. Ctrl-C stops in place (the arm holds).")
        if not args.sim and not args.yes:
            input("Clear the desk in front of the arm, then press Enter to start... ")
        realtime = not args.sim
        done: list = []

        def progress(i, n, d):
            done.append(d)
            where = f"landed at z {d.knee.z_cmd * 1000:+6.1f} mm" if d.knee.found else f"no contact ({d.stop})"
            print(f"  [{i}/{n}] reach {d.reach * 100:4.1f} cm  {where}")

        aborted = False
        from dume.macros import RawKeys

        extra = {}
        if args.manual:
            print(f"Manual contact: press c the moment the tip touches. The tip glides down at "
                  f"{args.descent_speed:g} mm/s.")
            extra = dict(glide=args.descent_speed / 1000.0)
        try:
            with RawKeys() as keys:
                if args.manual:
                    extra["mark"] = lambda: keys.get() == "c"
                if gs.move_slow(io, q, gs.READY, speed_dps=args.speed, dt=cfg.dt, realtime=realtime):
                    finished = sag.run_probe(io, kin, xs, z_start=args.z_start, floor=args.floor,
                                             step=args.step / 1000.0, joint_speed_dps=args.speed, dt=cfg.dt,
                                             realtime=realtime, on_progress=progress, **extra)
                    aborted = len(finished) < len(xs)
                    gs.move_slow(io, io.read_joints(), gs.READY, speed_dps=args.speed, dt=cfg.dt,
                                 realtime=realtime)
        except KeyboardInterrupt:
            aborted = True
            print("\nStopped; the arm is holding where it is.")
        fit = sag.fit_probe(done)
        print(f"\n{'reach cm':>9}{'droop mm':>10}{'encoders see':>14}{'unseen (flex)':>15}")
        for r, d, v, u in zip(fit.reach, fit.droop, fit.visible, fit.invisible):
            print(f"{r * 100:9.1f}{d * 1000:10.1f}{v * 1000:14.1f}{u * 1000:15.1f}")
        print("Reach is measured from the pan axis. Droop is relative to the closest reach.")
        if args.surface_mm is not None and fit.z_contact_cmd:
            errs = [sag.height_error(z, args.surface_mm / 1000.0) * 1000 for z in fit.z_contact_cmd]
            print(f"\nAgainst a surface {args.surface_mm:g} mm above the desk the base sits on, the real jaw tip is "
                  f"{np.mean(errs):+.1f} mm above where the model puts it (per reach: "
                  + " ".join(f"{e:+.1f}" for e in errs) + ").")
        if args.manual:
            print(f"\n{'reach cm':>9}{'your press mm':>15}{'measured mm':>13}{'auto fit mm':>13}{'fit - press':>13}")
            for d in sorted(done, key=lambda d: d.reach):
                press = f"{d.z_mark * 1000:15.1f}{d.z_mark_meas * 1000:13.1f}" if d.z_mark is not None else f"{'-':>15}{'-':>13}"
                auto = f"{d.knee.z_cmd * 1000:13.1f}" if d.knee.found else f"{'-':>13}"
                both = f"{(d.knee.z_cmd - d.z_mark) * 1000:13.1f}" if d.knee.found and d.z_mark is not None else ""
                print(f"{d.reach * 100:9.1f}{press}{auto}{both}")
            print("Heights are commanded tip heights at contact, in the arm's own frame.")
        if args.sim:
            truth = [sag.demo_droop(r) - sag.demo_droop(fit.reach[0]) for r in fit.reach]
            print("sim truth mm:", " ".join(f"{t * 1000:.1f}" for t in truth))
        meta = {"sim": bool(args.sim), "aborted": aborted, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "settings": {k: getattr(args, k) for k in ("speed", "step", "z_start", "floor")}}
        good = len(fit.reach) >= 3 and not aborted
        if args.out:
            out = Path(args.out)
        elif args.sim:
            out = None  # a simulated curve must never become the real arm's calibration
        elif good:
            out = sag.DEFAULT_SAG_FILE
        else:
            out = Path.home() / ".dume" / time.strftime("sag-partial-%Y%m%d-%H%M%S.json")
            print("Too few clean touches to trust; not replacing the active curve.")
        if out is not None:
            sag.save(out, fit, done, meta=meta)
            print(f"Saved {out}")
        if unstowed and not aborted:
            stow = macros.by_name("stow")
            if stow is not None:
                arm.controller._sync_to_joints(io.read_joints())
                print("Stowing (macro 'stow')...")
                play_macro(arm, stow)
        elif rest_pose is not None and not aborted:
            print("Folding back to rest...")
            gs.move_slow(io, io.read_joints(), rest_pose, speed_dps=args.speed, dt=cfg.dt, realtime=realtime)
    return 1 if aborted else 0


def cmd_camera(args) -> int:
    """Check the camera: open it, report size and frame rate, save one frame.

    With ``--joints`` the arm is connected too (it holds its pose while connected) and the
    frame is saved with the joints read at the same moment, as ``<name>.jpg`` + ``<name>.json``.
    """
    from dume import camera

    if args.action == "board":
        return _camera_board(args)
    if args.action == "calibrate":
        return _camera_calibrate(args)
    out = Path(args.save or Path.home() / ".dume" / "camera" / time.strftime("frame-%Y%m%d-%H%M%S"))
    try:
        with camera.Camera(args.device, exposure=args.exposure) as cam:
            frame = cam.settle()
            h, w = frame.image.shape[:2]
            print(f"Camera {cam.device}: {w}x{h}, exposure "
                  f"{'auto' if args.exposure is None else args.exposure}, brightness {frame.image.mean():.0f}/255")
            if not args.no_fps:
                print(f"Frame rate: {cam.measure_fps():.0f} fps")
            if args.joints:
                from dume.arm import SO101Arm, load_joint_trim

                cfg = ControllerConfig()
                arm = SO101Arm(cfg.port, cfg.robot_id, joint_trim=load_joint_trim(cfg.joint_trim_file))
                arm.connect()
                try:
                    s = camera.snap(cam, arm)
                finally:
                    arm.disconnect()
                print("Joints (deg):", np.round(s.joints, 1).tolist())
            else:
                s = camera.Snap(cam.read(), np.full(6, np.nan), time.monotonic())
            jpg = camera.save_snap(out, s)
            if not args.joints:
                jpg.with_suffix(".json").unlink()
            print(f"Saved {jpg}")
    except RuntimeError as exc:
        print(f"Camera error: {exc}", file=sys.stderr)
        return 2
    return 0


def cmd_pick(args) -> int:
    """Look at the mat, find an object standing on it, and pick it up.

    The arm goes to the calibration middle pose (every joint mid-range, clear of the camera's
    view), one frame is searched for anything that does not
    look like the mat, and the nearest object that fits the jaws is grasped from above, lifted,
    and (unless ``--keep``) put back. ``--look`` stops after reporting what it sees. The
    annotated picture is saved to ``~/.dume/camera/``. Ctrl-C stops in place.
    """
    import cv2

    from dume import camera, dashboard, intrinsics, pick, sag, segment
    from dume import gravity_sweep as gs
    from dume.service import DumeArm

    intr = intrinsics.Intrinsics.load()
    if intr is None:
        print("No lens calibration (~/.dume/camera_intrinsics.json). Run `dume camera calibrate` first.",
              file=sys.stderr)
        return 2
    view = pick.MatView(intr, pick.CameraPose.load())
    cfg = ControllerConfig()
    move = dict(speed_dps=args.speed, dt=cfg.dt, realtime=True)
    # A running dashboard owns the camera; look through it. Otherwise open the camera here.
    shared = dashboard.fetch_frame() is not None
    with contextlib.ExitStack() as stack:
        arm = stack.enter_context(DumeArm(config=cfg))
        if shared:
            print("Looking through the running dashboard's camera.")

            def look_now():
                time.sleep(0.6)  # let a frame taken after the arm stopped arrive
                image = dashboard.fetch_frame()
                if image is None:
                    raise ValueError("The dashboard stopped answering.")
                return image
        else:
            cam = stack.enter_context(camera.Camera(exposure=args.exposure))

            def look_now():
                return cam.settle(15).image
        io, kin = arm.arm, arm.kin
        if not io.is_calibrated():
            print("Arm is not calibrated. Run `dume calibrate` first.", file=sys.stderr)
            return 2
        q = io.read_joints()
        try:
            # From wherever the arm is, straight to the middle pose: no need to start folded.
            look = pick.look_pose(getattr(io, "joint_trim", None))
            look[5] = q[5]
            print("Moving to the calibration middle pose to look.")
            gs.move_slow(io, q, look, **move)
            at = look
            time.sleep(0.4)
            image = look_now()
            seg = segment.Segmenter()
            found = pick.see(image, view, seg)
            print({"remote": f"Outlines from the Mac in {seg.last_ms:.0f} ms.",
                   "local": f"The Mac's segmenter did not answer; ran the model here in {seg.last_ms / 1000:.1f} s.",
                   }.get(seg.source, "No segmenter available; using the colour detector."))
            out = Path.home() / ".dume" / "camera" / time.strftime("pick-%Y%m%d-%H%M%S.jpg")
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), pick.annotate(image, view, found))
            print(f"Saw {len(found)} object(s). Picture: {out}")
            for d in found:
                print(f"  at x {d.center[0] * 100:5.1f} cm, y {d.center[1] * 100:+5.1f} cm: about "
                      f"{d.width * 1000:.0f} mm wide, {d.height * 1000:.0f} mm tall"
                      + (f"  [{d.problem}]" if d.problem else ""))
            # The nearest object the arm can actually get its jaws around.
            target = plan = None
            for d in found:
                if d.problem:
                    continue
                try:
                    target, plan = d, pick.plan_grasp(d, kin)
                    break
                except ValueError as exc:
                    print(f"  skipping the one at x {d.center[0] * 100:.1f} cm: {exc}")
            code = 0
            if args.look:
                pass
            elif target is None:
                print("Nothing here I can pick up.")
                code = 1
            else:
                print(f"Picking the one at x {target.center[0] * 100:.1f} cm, y {target.center[1] * 100:+.1f} cm "
                      f"(pan {plan.pan:+.0f} deg, jaw end {(plan.z_grasp - sag.JAW_PAST_TIP - pick.MAT_Z) * 1000:.0f} mm "
                      "above the mat).")
                if not args.yes:
                    input("Press Enter to go (Ctrl-C to cancel)... ")
                at = pick.run_grasp(io, kin, plan, at, put_back=not args.keep, dt=cfg.dt, lift_hold_s=1.0,
                                    joint_speed_dps=args.speed, speed=0.15 * args.speed / 135.0,
                                    say=lambda s: print("  " + s))
            if target is not None and not args.look and not plan.held:
                print("Nothing was grasped.")
                code = 1
            elif args.keep and target is not None and not args.look:
                print("Holding it. The arm stays up with torque on until you press Enter, then lowers and lets go.")
                input()
                plan_q = pick.run_release(io, kin, plan, at, dt=cfg.dt)
                at = plan_q
            look = look.copy()
            look[5] = at[5]
            gs.move_slow(io, at, look, **move)
            gs.move_slow(io, look, gs.READY, **move)
            gs.move_slow(io, gs.READY, sag.REST_POSE, **move)
        except KeyboardInterrupt:
            print("\nStopped; the arm is holding where it is until this exits.")
            return 1
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 1
    return code


def cmd_cleanup(args) -> int:
    """Clear the mat: pick up every object the arm can reach and drop it in the box.

    Looks once from the calibration middle pose, then works through what it saw: pick the next
    object, carry it to the saved ``drop`` pose (`dume save-pose --name drop`), lower it into
    the box, let go, straight on to the next. It goes back to the middle pose to look again
    only when the jaws closed on nothing or the list is finished (a last look confirms the mat
    is clear). Stops when nothing reachable is left, when the same spot has come up empty
    three times, or after ``--max`` objects. It then folds to zero and waits with the arm
    powered: c runs another round, q quits. Ctrl-C stops in place.
    """
    import cv2

    from dume import camera, dashboard, intrinsics, pick, sag, segment
    from dume import gravity_sweep as gs
    from dume.macros import RawKeys
    from dume.poses import DEFAULT_JOINT_STORE, JointPoseStore
    from dume.service import DumeArm

    intr = intrinsics.Intrinsics.load()
    if intr is None:
        print("No lens calibration (~/.dume/camera_intrinsics.json).", file=sys.stderr)
        return 2
    poses = JointPoseStore(DEFAULT_JOINT_STORE)
    if not poses.has(args.drop_pose):
        print(f"No saved pose named '{args.drop_pose}'. Hold the gripper over the box and run "
              f"`dume save-pose --name {args.drop_pose}`.", file=sys.stderr)
        return 2
    drop_q = np.asarray(poses.get(args.drop_pose), float)
    view = pick.MatView(intr, pick.CameraPose.load())
    seg = segment.Segmenter()
    cfg = ControllerConfig()
    move = dict(speed_dps=args.speed, dt=cfg.dt, realtime=True)
    shared = dashboard.fetch_frame() is not None
    with contextlib.ExitStack() as stack:
        arm = stack.enter_context(DumeArm(config=cfg))
        cam = None if shared else stack.enter_context(camera.Camera())

        def look_now():
            if cam is not None:
                return cam.settle(15).image
            time.sleep(0.6)  # let a frame taken after the arm stopped arrive
            image = dashboard.fetch_frame()
            if image is None:
                raise ValueError("The dashboard stopped answering.")
            return image

        io, kin = arm.arm, arm.kin
        if not io.is_calibrated():
            print("Arm is not calibrated. Run `dume calibrate` first.", file=sys.stderr)
            return 2
        at = io.read_joints()
        look = pick.look_pose(getattr(io, "joint_trim", None))
        total = 0
        try:
            # What the jaws read when they shut on nothing, measured now: the yardstick for
            # telling a grasp (even of something thin) from an empty close.
            closed_q, e_pos, e_load = pick.close_until_stopped(io, at, 5.0, dt=cfg.dt, realtime=True)
            empty = (e_pos, e_load)
            at = closed_q
            print(f"Jaws shut on nothing read {e_pos:.1f} with load {e_load:.0f}.")
            with RawKeys() as keys:
                while True:
                    tried: list = []
                    moved = 0
                    # One look from the middle pose lists everything; the arm then works through the list,
                    # going straight from the box to the next object. It only goes back to the middle pose
                    # to look again when a grasp came up empty or the list has run out.
                    queue: list = []
                    while moved < args.max:
                        if not queue:
                            look[5] = at[5]
                            gs.move_slow(io, at, look, **move)
                            at = look.copy()
                            image = look_now()
                            found = pick.see(image, view, seg)
                            out = Path.home() / ".dume" / "camera" / time.strftime("cleanup-%Y%m%d-%H%M%S.jpg")
                            out.parent.mkdir(parents=True, exist_ok=True)
                            cv2.imwrite(str(out), pick.annotate(image, view, found))
                            for d in found:
                                if d.problem or sum(np.linalg.norm(d.center - t) < 0.02 for t in tried) >= 3:
                                    continue
                                try:
                                    queue.append((d, pick.plan_grasp(d, kin)))
                                except ValueError:
                                    continue
                            if not queue:
                                print(f"Nothing left that I can pick up ({len(found)} thing(s) still in view)." if found
                                      else "The mat is clear.")
                                break
                            print(f"Looked: {len(queue)} object(s) to pick up.")
                        target, plan = queue.pop(0)
                        tried.append(target.center)
                        print(f"[{moved + 1}] object at x {target.center[0] * 100:.1f} cm, y {target.center[1] * 100:+.1f} cm, "
                              f"about {target.width * 1000:.0f} mm wide ({len(queue)} more on the list)")
                        say = lambda s: print("    " + s)  # noqa: E731
                        fast = dict(joint_speed_dps=args.speed, speed=0.15 * args.speed / 135.0, dt=cfg.dt, say=say)
                        at = pick.run_grasp(io, kin, plan, at, put_back=False, lift_hold_s=0.15, empty=empty, **fast)
                        if not plan.held:
                            print("    nothing in the jaws; going back to look again")
                            queue.clear()  # the picture is stale: something moved, or the aim was off
                            continue
                        at = pick.run_carry_and_drop(io, kin, plan, at, drop_q, lower=args.lower_mm / 1000.0, **fast)
                        moved += 1
                    total += moved
                    print(f"Moved {moved} object(s) to the box this round, {total} in all.")
                    # Fold down but stay powered, and wait: c runs another round, q quits.
                    gs.move_slow(io, at, np.r_[gs.READY[:5], at[5]], **move)
                    gs.move_slow(io, np.r_[gs.READY[:5], at[5]], sag.REST_POSE, **move)
                    at = sag.REST_POSE.copy()
                    if not sys.stdin.isatty():
                        break  # nobody to press a key (run from a script): one round only
                    print("Waiting, arm powered. Press c to clean up again, q to quit.", flush=True)
                    key = None
                    while key not in ("c", "C", "q", "Q"):
                        key = keys.get()
                        time.sleep(0.05)
                    if key in ("q", "Q"):
                        break
        except KeyboardInterrupt:
            print("\nStopped; the arm is holding where it is until this exits.")
            return 1
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 1
    return 0


def cmd_dashboard(args) -> int:
    """Serve the live camera page (http://<this machine>:<port>/camA) until Ctrl-C."""
    from dume import dashboard

    try:
        feed, cam = dashboard.camera_feed("camA", args.device, args.exposure)
    except RuntimeError as exc:
        print(f"Camera error: {exc}", file=sys.stderr)
        return 2
    feed.start()
    server = dashboard.serve({"camA": feed}, port=args.port)
    print(f"Camera page: http://{os.uname().nodename}.local:{args.port}/camA   (Ctrl-C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        feed.stop()
        cam.close()
    return 0


def cmd_segment_server(args) -> int:
    """Run the object-outline model here for the arm's computer to use (start this on the Mac)."""
    from dume import segment

    print("Loading the model...", flush=True)
    segment.run_local(np.zeros((480, 640, 3), np.uint8))  # load and warm up before the first real frame
    server = segment.make_server(args.port)
    print(f"Segmenter ready: http://{os.uname().nodename}:{args.port}/segment   (Ctrl-C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


def _camera_board(args) -> int:
    from dume import intrinsics

    out = intrinsics.write_board_pdf(args.save or Path.home() / ".dume" / "camera" / "charuco-board.pdf")
    print(f"Saved {out}")
    print("Print it at 100% (no fit-to-page), tape it flat to something stiff, then measure one "
          "square with a ruler and pass that to `dume camera calibrate --square-mm`.")
    return 0


def _camera_calibrate(args) -> int:
    """Collect views of the printed board and solve the lens. Runs without a display: move the
    board around and a view is taken whenever it is seen somewhere new. Ctrl-C solves early."""
    import cv2

    from dume import camera, intrinsics

    exposure = 150.0 if args.exposure is None else args.exposure
    folder = Path(args.save or Path.home() / ".dume" / "camera" / time.strftime("intrinsics-%Y%m%d-%H%M%S"))
    folder.mkdir(parents=True, exist_ok=True)
    sx, sy = (int(n) for n in args.squares.lower().split("x"))
    board = intrinsics.make_board(args.square_mm, squares=(sx, sy), marker_mm=args.marker_mm,
                                  dictionary=args.dict, legacy=args.legacy)
    views, size = [], None
    print(f"Hold the board 10 to 35 cm from the camera. Tilt it, and take it into every corner of the "
          f"picture. Collecting {args.views} views (Ctrl-C to solve with what there is).")
    try:
        with camera.Camera(args.device, exposure=exposure) as cam:
            cam.settle()
            deadline, last_note = time.monotonic() + args.timeout, 0.0
            while len(views) < args.views and time.monotonic() < deadline:
                frame = cam.read(fresh=True)
                size = (frame.image.shape[1], frame.image.shape[0])
                v = intrinsics.detect(frame.image, board)
                if v is not None and intrinsics.moved_enough(v, views):
                    views.append(v)
                    cv2.imwrite(str(folder / f"view-{len(views):02d}.jpg"), frame.image)
                    cells = intrinsics.coverage(views, size)
                    grid = " / ".join(" ".join("#" if c else "." for c in row) for row in cells)
                    print(f"  view {len(views):2d}/{args.views}: {len(v.ids):2d} corners   picture covered: {grid}")
                elif v is None and time.monotonic() - last_note > 5.0:
                    last_note = time.monotonic()
                    print("  (board not seen)")
    except KeyboardInterrupt:
        print("\nStopping early.")
    except RuntimeError as exc:
        print(f"Camera error: {exc}", file=sys.stderr)
        return 2
    try:
        r = intrinsics.solve(views, size, args.square_mm, board=board)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    r.meta = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "exposure": exposure, "images": str(folder),
              "board": {"squares": [sx, sy], "dict": args.dict, "marker_mm": args.marker_mm, "legacy": args.legacy}}
    K = np.array(r.camera_matrix)
    print(f"\nSolved from {r.views} views ({r.model} model): error {r.rms_px:.2f} px RMS, "
          f"worst view {max(r.per_view_px):.2f} px")
    print(f"Field of view {r.fov_h_deg:.1f} x {r.fov_v_deg:.1f} deg; focal {K[0, 0]:.0f} / {K[1, 1]:.0f} px; "
          f"centre ({K[0, 2]:.0f}, {K[1, 2]:.0f})")
    empty = int((intrinsics.coverage(views, size) == 0).sum())
    if empty:
        print(f"{empty} of 12 picture regions had no corners; the fit is weaker there.")
    out = Path(args.out) if args.out else intrinsics.DEFAULT_FILE
    if r.rms_px > 1.0 and not args.out:
        out = folder / "intrinsics-rejected.json"
        print("Error is over 1 px, so this was not made the active calibration.")
    print(f"Saved {r.save(out)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dume", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command")  # none -> the interactive shell

    sub.add_parser("find-port", help="discover the arm's serial port")

    pc = sub.add_parser("calibrate", help="one-time SO-101 calibration")
    pc.add_argument("--port")
    pc.add_argument("--id")

    sub.add_parser("axes", help="print live controller axes/buttons")

    ps = sub.add_parser("save-pose", help="hand-pose the arm and save its joints to JSON")
    ps.add_argument("--name", default="start", help="name to save under (default: start)")
    ps.add_argument("--file", help="JSON store path (default: ~/.dume/joint_poses.json)")
    ps.add_argument("--port")
    ps.add_argument("--id")
    ps.add_argument(
        "--no-relax",
        dest="relax",
        action="store_false",
        help="keep motor torque on (don't free the arm for hand-posing)",
    )

    pr = sub.add_parser("run", help="Xbox teleoperation")
    pr.add_argument("--dry-run", action="store_true", help="no motor motion (simulation)")
    pr.add_argument("--no-stow", action="store_true",
                    help="don't rise from zero on start or fold back to it on q (q then quits in place)")
    pr.add_argument("--macro-file", help="macro store path (default: ~/.dume/macros.json)")
    pr.add_argument("--keyboard", action="store_true",
                    help="drive from this terminal's keyboard instead of an Xbox pad (works over SSH)")
    pr.add_argument("--kb-speed", type=float, default=0.35,
                    help="keyboard jog speed as a fraction of full stick, 0-1 (default 0.35)")

    pr.add_argument("--remote-pad", action="store_true",
                    help="take the Xbox pad from `dume pad-send` on another machine (UDP)")
    pr.add_argument("--pad-port", type=int, default=47100, help="UDP port for --remote-pad (default 47100)")
    pr.add_argument("--pad-timeout", type=float, default=0.25,
                    help="seconds without a pad packet before the arm holds (default 0.25)")

    pps = sub.add_parser("pad-send", help="stream this machine's Xbox pad to `dume run --remote-pad`")
    pps.add_argument("host", help="arm host, e.g. sauron-desktop.local")
    pps.add_argument("--port", type=int, default=47100, help="UDP port (default 47100)")
    pps.add_argument("--hz", type=float, default=100.0, help="send rate (default 100)")

    prc = sub.add_parser("record", help="record a hand-guided macro onto a digit key (0-9)")
    prc.add_argument("--file", help="macro store path (default: ~/.dume/macros.json)")

    pg = sub.add_parser("goto", help="move to an absolute pose")
    pg.add_argument("pose", nargs=6, type=float, metavar=("X", "Y", "Z", "ROLL", "PITCH", "YAW"))
    pg.add_argument("--dry-run", action="store_true")

    pf = sub.add_parser("feel", help="live per-joint load / gravity / residual readout")
    pf.add_argument("--dry-run", action="store_true", help="simulated arm (loads read as zero)")
    pf.add_argument("--log", help="CSV path to record every sample (for the calibration sweep)")
    pf.add_argument("--hz", type=float, default=50.0, help="sample rate to attempt (default: 50)")
    pf.add_argument("--seconds", type=float, help="stop after this long (default: run until Ctrl-C)")
    pf.add_argument("--every", type=int, default=5, help="redraw the table every N samples")
    pf.add_argument("--scale", type=float, default=1.0,
                    help="N*m per raw load unit (default 1.0 = uncalibrated, raw units)")
    pf.add_argument("--floor", type=float, default=0.0, help="friction deadband, raw units")
    pf.add_argument("--alpha", type=float, default=0.3, help="residual low-pass (1 = none)")

    pg = sub.add_parser("gravity-sweep", help="drive through calibration poses; fit servo load to the gravity model")
    pg.add_argument("--sim", action="store_true", help="run against the PyBullet physics arm instead of hardware")
    pg.add_argument("--gui", action="store_true", help="with --sim: show the PyBullet window")
    pg.add_argument("--poses", type=int, default=12, help="number of poses (default: 12)")
    pg.add_argument("--speed", type=float, default=25.0, help="joint speed between poses, deg/s (default: 25)")
    pg.add_argument("--settle", type=float, default=1.5, help="seconds to settle at each pose before sampling")
    pg.add_argument("--sample", type=float, default=1.0, help="seconds of load averaged per measurement")
    pg.add_argument("--approach", type=float, default=5.0, help="deg past each pose to approach from (default: 5)")
    pg.add_argument("--out", help="JSON path (default: ~/.dume/gravity/sweep-<time>.json)")
    pg.add_argument("--yes", action="store_true", help="skip the clear-the-space prompt")

    psg = sub.add_parser("sag-probe", help="touch the desk across the reach; measure and save the tip droop")
    psg.add_argument("--sim", action="store_true", help="run against a fake arm with a known droop")
    psg.add_argument("--reach", type=float, nargs="+", metavar="X",
                     help="tip distances in front of the base, m (default: 8 from 0.12 to 0.26)")
    psg.add_argument("--step", type=float, default=1.0, help="descent step, mm (default: 1)")
    psg.add_argument("--z-start", type=float, default=0.03, help="height the first descent starts from, m")
    psg.add_argument("--floor", type=float, default=-0.07, help="lowest height ever commanded, m")
    psg.add_argument("--speed", type=float, default=25.0, help="joint speed to and from READY, deg/s")
    psg.add_argument("--out", help="JSON path (default: ~/.dume/sag.json; --sim saves only if given)")
    psg.add_argument("--yes", action="store_true", help="skip the clear-the-desk prompt")
    psg.add_argument("--surface-mm", type=float, default=None, metavar="T",
                     help="height of the touched surface above the desk the base is screwed to (0 = bare "
                          "desk, or a mat's thickness); reports the absolute height error")
    psg.add_argument("--manual", action="store_true",
                     help="you press c when the tip touches; printed beside the automatic contact fit")
    psg.add_argument("--descent-speed", type=float, default=4.0,
                     help="--manual only: how fast the tip glides down, mm/s (default: 4)")

    pcam = sub.add_parser("camera", help="check the camera, or calibrate its lens (board, calibrate)")
    pcam.add_argument("action", nargs="?", default="check", choices=["check", "board", "calibrate"],
                      help="check (default): save a frame; board: write the printable target; "
                           "calibrate: solve the lens from views of it")
    pcam.add_argument("--square-mm", type=float, default=30.0, help="calibrate: measured size of one printed square")
    pcam.add_argument("--squares", default="7x5", metavar="XxY", help="calibrate: board squares across x down")
    pcam.add_argument("--marker-mm", type=float, default=None, help="calibrate: marker size (default: 22/30 of the square)")
    pcam.add_argument("--dict", default="4X4_50", help="calibrate: ArUco dictionary, e.g. 4X4_50, 5X5_100, 6X6_250")
    pcam.add_argument("--legacy", action="store_true", help="calibrate: board made with OpenCV older than 4.6")
    pcam.add_argument("--views", type=int, default=25, help="calibrate: how many views to collect")
    pcam.add_argument("--timeout", type=float, default=300.0, help="calibrate: give up collecting after this many s")
    pcam.add_argument("--out", help="calibrate: result path (default: ~/.dume/camera_intrinsics.json)")
    pcam.add_argument("--device", help="device path (default: the first /dev/v4l/by-id camera)")
    pcam.add_argument("--exposure", type=float, default=None, help="manual exposure value (default: auto)")
    pcam.add_argument("--save", help="output path without extension (default: ~/.dume/camera/frame-<time>)")
    pcam.add_argument("--joints", action="store_true", help="also connect the arm and save its joints with the frame")
    pcam.add_argument("--no-fps", action="store_true", help="skip the 2 s frame-rate measurement")

    ppk = sub.add_parser("pick", help="look at the mat and pick up an object standing on it")
    ppk.add_argument("--look", action="store_true", help="only look: report what is seen, save the picture")
    ppk.add_argument("--keep", action="store_true", help="hold the object up until Enter, then put it down")
    ppk.add_argument("--yes", action="store_true", help="skip the press-Enter before grasping")
    ppk.add_argument("--exposure", type=float, default=None, help="manual camera exposure (default: auto)")
    ppk.add_argument("--speed", type=float, default=135.0,
                     help="joint speed, deg/s (default 135, about half the servos' top speed); "
                          "straight-line moves scale with it, 15 cm/s at 135")

    pcl = sub.add_parser("cleanup", help="pick up every reachable object on the mat and drop it in the box")
    pcl.add_argument("--drop-pose", default="drop", help="saved pose above the box (default: drop)")
    pcl.add_argument("--lower-mm", type=float, default=40.0, help="how far to lower into the box before letting go")
    pcl.add_argument("--max", type=int, default=10, help="stop after this many objects (default 10)")
    pcl.add_argument("--speed", type=float, default=135.0,
                     help="joint speed, deg/s (default 135, about half the servos' top speed); "
                          "straight-line moves scale with it, 15 cm/s at 135")

    pdb = sub.add_parser("dashboard", help="serve a live camera page with detected objects drawn on it")
    pdb.add_argument("--port", type=int, default=8000, help="port to serve on (default 8000)")
    pdb.add_argument("--device", help="camera device path (default: the first /dev/v4l/by-id camera)")
    pdb.add_argument("--exposure", type=float, default=None, help="manual camera exposure (default: auto)")

    pss = sub.add_parser("segment-server", help="run the object-outline model here for the arm's computer (Mac)")
    pss.add_argument("--port", type=int, default=8001, help="port to serve on (default 8001)")

    sub.add_parser("shell", help="load once, then run commands at a dume> prompt (also: bare `dume`)")

    psim = sub.add_parser("sim", help="interactive PyBullet sim, Xbox-driven")
    psim.add_argument("--noise", type=float, default=0.0,
                      help="inject N deg servo-feedback noise to feel the smoothing (default 0)")
    psim.add_argument("--scene", action="store_true", help="spawn a demo target object")
    psim.add_argument("--keyboard", action="store_true",
                      help="drive with the keyboard instead of an Xbox pad (also the no-pad fallback)")
    return p


_HARDWARE_COMMANDS = {"save-pose", "run", "record", "goto", "feel", "gravity-sweep", "sag-probe", "pick", "cleanup"}


def _preload() -> None:
    """Import the heavy stack (lerobot -> torch, placo) up front, under the spinner."""
    import dume.service  # noqa: F401
    from lerobot.model import kinematics  # noqa: F401  (placo)
    from lerobot.robots.so_follower import so_follower  # noqa: F401


_SHELL_HELP = """\
Commands (same flags as on the command line; `<command> -h` for details):
  run [--keyboard | --remote-pad] [--dry-run]        teleop (--remote-pad: pad on another machine)
  save-pose [--name NAME] [--no-relax]               save a joint setpoint
  record                                             record a macro onto a digit key
  calibrate                                          SO-101 calibration
  feel | goto X Y Z R P Y | find-port | axes
  gravity-sweep | sag-probe                          calibration runs
  camera [--joints] [--exposure N]                    check the camera, save a frame
  camera board | camera calibrate --square-mm N       print the target, solve the lens
  pick [--look] [--keep]                              see an object on the mat and pick it up
  cleanup [--lower-mm N]                              pick up everything reachable, drop it in the box
  dashboard [--port N]                                live camera page with detections drawn on it
  help, exit (or Ctrl-D)"""


def cmd_shell(args) -> int:
    """Load lerobot once, then run dume commands at a ``dume>`` prompt with no reload.

    Every command still opens and closes the arm itself (same as one-shot ``dume <cmd>``), so
    torque is released between commands and a failed command can't wedge the next one.
    """
    import shlex
    import traceback

    try:
        import readline  # noqa: F401  (line editing + up-arrow history for input())
    except ImportError:
        pass

    with loading():
        _preload()
        from lerobot.scripts import lerobot_calibrate  # noqa: F401
    print("dume shell — lerobot is loaded, commands start instantly. `help` lists them.")
    parser = build_parser()
    while True:
        try:
            line = input("dume> ").strip()
        except EOFError:
            print()
            return 0
        except KeyboardInterrupt:
            print()
            continue
        if not line:
            continue
        if line in ("exit", "quit", "q"):
            return 0
        if line in ("help", "?"):
            print(_SHELL_HELP)
            continue
        try:
            argv = shlex.split(line)
            sub = parser.parse_args(argv)
            if sub.command == "shell":
                print("Already in the dume shell.")
                continue
            rc = _COMMANDS[sub.command](sub)
            if rc:
                print(f"(exit {rc})")
        except SystemExit:
            pass  # argparse already printed usage/the error (or -h output)
        except KeyboardInterrupt:
            print("\nInterrupted.")
        except Exception:  # noqa: BLE001 — report and stay in the shell
            traceback.print_exc()


_COMMANDS = {
    "find-port": cmd_find_port,
    "calibrate": cmd_calibrate,
    "axes": cmd_axes,
    "save-pose": cmd_save_pose,
    "run": cmd_run,
    "pad-send": cmd_pad_send,
    "record": cmd_record,
    "goto": cmd_goto,
    "sim": cmd_sim,
    "feel": cmd_feel,
    "gravity-sweep": cmd_gravity_sweep,
    "sag-probe": cmd_sag_probe,
    "camera": cmd_camera,
    "pick": cmd_pick,
    "cleanup": cmd_cleanup,
    "dashboard": cmd_dashboard,
    "segment-server": cmd_segment_server,
    "shell": cmd_shell,
}


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command is None:  # bare `dume`: the interactive shell
        args.command = "shell"
    if args.command in _HARDWARE_COMMANDS:
        with loading():
            _preload()
    return _COMMANDS[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
