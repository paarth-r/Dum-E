"""Xbox controller input via pygame, shaped into a generic :class:`Command`.

Input shaping (deadzone + cubic expo) lives here; velocity *scaling* and integration live in
the controller. Buttons are edge-triggered (a flag is True only on the press that started it)
so one push = one action.

Semantic mapping (the only bindings):
- Left stick      -> base-plane translation (up = +X forward, left/right = +/-Y)
- Right stick Y   -> Z (up = +Z)
- L3 / R3 click   -> Z up / Z down (summed with right-stick Y)
- D-pad up/down   -> wrist pitch (wrist_flex), while held
- D-pad left/right-> wrist roll (wrist_roll), while held
- RT (+ LT)       -> gripper (SQUEEZE: released = closed, squeezed = open; RATE: lt opens, rt closes)
- X               -> toggle gripper mode (squeeze <-> rate)
- B               -> toggle velocity / pose (freeze) mode
- RB (held)       -> turbo: multiplies translation and wrist-jog speed
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from dume.config import XboxMap


@dataclass
class Command:
    """One control sample. Stick axes are shaped, normalised to [-1, 1]; wrist is -1/0/+1.

    Triggers are reported as absolute positions (``lt``/``rt`` in [0, 1]); the controller
    interprets them per its gripper mode (SQUEEZE = rt is absolute openness; RATE = lt opens,
    rt closes, integrated). This keeps the input layer ignorant of the mode.
    """

    lin: np.ndarray = field(default_factory=lambda: np.zeros(3))  # x, y, z
    wrist_pitch: float = 0.0  # signed wrist_flex jog (D-pad down = +, up = -)
    wrist_roll: float = 0.0  # signed wrist_roll jog (D-pad left = +, right = -)
    lt: float = 0.0  # left trigger position [0, 1]
    rt: float = 0.0  # right trigger position [0, 1]
    toggle_mode: bool = False  # B: velocity <-> freeze
    gripper_mode_toggle: bool = False  # X: squeeze <-> rate
    turbo: bool = False  # RB held: speed multiplier on translation and wrist jog


def apply_deadzone(v: float, dz: float) -> float:
    if abs(v) <= dz:
        return 0.0
    return (v - np.sign(v) * dz) / (1.0 - dz)


def apply_expo(v: float, expo: float) -> float:
    """Blend linear and cubic: expo=0 -> linear, expo=1 -> pure cubic. Smoother near centre."""
    return (1.0 - expo) * v + expo * v**3


def shape_axis(v: float, dz: float, expo: float) -> float:
    return apply_expo(apply_deadzone(v, dz), expo)


def latch_trigger(raw: float, seen: bool, *, deadzone: float) -> tuple[float, bool]:
    """Trigger axis -> [0, 1], guarding SDL's init quirk: an axis reports exactly 0.0 until
    its first real event, and raw 0.0 maps to a phantom half-pull (the gripper "initialises"
    half open). Until the trigger has been seen at rest (raw near -1), report released."""
    if not seen:
        if raw > -0.5:
            return 0.0, False
        seen = True
    n = float(np.clip((raw + 1.0) / 2.0, 0.0, 1.0))
    return (0.0 if n < deadzone else n), seen


def combine_z(stick_z: float, l3: bool, r3: bool) -> float:
    """Z velocity = right-stick Y (already shaped, +up) plus stick clicks (L3 up, R3 down),
    clamped to [-1, 1]."""
    click = (1.0 if l3 else 0.0) - (1.0 if r3 else 0.0)
    return float(np.clip(stick_z + click, -1.0, 1.0))


class XboxController:
    """Polls a pygame joystick and returns a shaped :class:`Command` each tick."""

    def __init__(self, mapping: XboxMap | None = None, joystick_index: int = 0):
        self.map = mapping or XboxMap()
        self.joystick_index = joystick_index
        self._js = None
        self._prev_buttons: dict[int, bool] = {}
        self._trigger_seen: dict[int, bool] = {}

    def connect(self) -> None:
        import os

        # We never open a window; force SDL's dummy video driver so init can't block or
        # pop up a window in a headless terminal.
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        import pygame

        pygame.display.init()
        pygame.joystick.init()
        if pygame.joystick.get_count() == 0:
            raise RuntimeError(
                "No joystick detected. Pair the Xbox controller (System Settings > Bluetooth) "
                "and confirm with `dume axes`."
            )
        self._js = pygame.joystick.Joystick(self.joystick_index)
        self._js.init()

    @property
    def name(self) -> str:
        return self._js.get_name() if self._js else "<disconnected>"

    def _axis(self, idx: int) -> float:
        try:
            return float(self._js.get_axis(idx))
        except Exception:
            return 0.0

    def _button(self, idx: int) -> bool:
        try:
            return bool(self._js.get_button(idx))
        except Exception:
            return False

    def _rising(self, idx: int) -> bool:
        cur = self._button(idx)
        prev = self._prev_buttons.get(idx, False)
        self._prev_buttons[idx] = cur
        return cur and not prev

    def _trigger(self, idx: int) -> float:
        # Triggers rest near -1, full press near +1 -> [0, 1], latched against SDL's
        # zero-until-first-event init (see latch_trigger).
        v, self._trigger_seen[idx] = latch_trigger(
            self._axis(idx), self._trigger_seen.get(idx, False), deadzone=self.map.trigger_deadzone
        )
        return v

    def _pump(self) -> None:
        """Refresh the joystick state that ``_axis``/``_button`` read (remote pads override)."""
        import pygame

        pygame.event.pump()

    def poll(self) -> Command:
        self._pump()
        m = self.map
        dz, ex = m.deadzone, m.expo

        # Z = right-stick Y (analog) summed with the stick clicks (L3 up, R3 down), clamped.
        z = combine_z(
            -shape_axis(self._axis(m.axis_right_y), dz, ex),
            self._button(m.btn_l3),
            self._button(m.btn_r3),
        )
        lin = np.array(
            [
                -shape_axis(self._axis(m.axis_left_y), dz, ex),  # up = +X forward
                -shape_axis(self._axis(m.axis_left_x), dz, ex),  # left = +Y
                z,
            ]
        )
        # D-pad held (continuous), not edge-triggered. Signs match observed arm direction.
        wrist_pitch = (1.0 if self._button(m.btn_dpad_down) else 0.0) - (
            1.0 if self._button(m.btn_dpad_up) else 0.0
        )
        wrist_roll = (1.0 if self._button(m.btn_dpad_left) else 0.0) - (
            1.0 if self._button(m.btn_dpad_right) else 0.0
        )

        return Command(
            lin=lin,
            wrist_pitch=wrist_pitch,
            wrist_roll=wrist_roll,
            lt=self._trigger(m.axis_lt),
            rt=self._trigger(m.axis_rt),
            toggle_mode=self._rising(m.btn_b),
            gripper_mode_toggle=self._rising(m.btn_x),
            turbo=self._button(m.btn_rb),
        )

    def disconnect(self) -> None:
        try:
            import pygame

            if self._js:
                self._js.quit()
            pygame.joystick.quit()
            pygame.quit()
        except Exception:
            pass
