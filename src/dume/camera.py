"""The arm's camera: a UVC (V4L2) colour camera read through OpenCV.

Bring-up facts for the Arducam on the Jetson (2026-12-06): MJPG is the only useful format
(1280x800 at about 60 fps on the host, about 30 decoded in the container; YUYV is capped at
10 fps), focus is fixed, and exposure can be set by hand. Frames come back BGR.

OpenCV is imported lazily so machines without it can still drive the arm.
"""

from __future__ import annotations

import glob
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WIDTH, HEIGHT, FOURCC = 1280, 800, "MJPG"
# V4L2's UVC auto-exposure menu as OpenCV exposes it: 1 = manual, 3 = aperture-priority auto.
_AE_MANUAL, _AE_AUTO = 1, 3


def find_device() -> str | None:
    """The camera's device path: a stable by-id name if there is one, else the first node."""
    # /hostdev is the host's whole /dev as the container sees it: a camera that is replugged
    # gets a new /dev/videoN, which only exists there.
    for pattern in ("/hostdev/v4l/by-id/*-video-index0", "/dev/v4l/by-id/*-video-index0", "/dev/video*"):
        found = sorted(glob.glob(pattern))
        if found:
            return found[0]
    return None


@dataclass
class Frame:
    image: np.ndarray   # BGR, (height, width, 3), uint8
    t: float            # time.monotonic() when the frame was handed over by the driver


class ReconnectingCamera:
    """Reads frames from a camera and, when it stops answering (unplugged, USB reset, renumbered),
    closes it and looks for it again. ``read()`` raises while the camera is away."""

    def __init__(self, device: str | None = None, *, retry_s: float = 1.0, make=None, **camera_kw):
        self._device, self._retry_s, self._kw = device, retry_s, camera_kw
        self._make = make or (lambda: Camera(self._device, **self._kw))
        self._cam = None
        self._next_try = 0.0
        self.reconnects = -1

    def read(self) -> Frame:
        if self._cam is None:
            if time.monotonic() < self._next_try:
                raise RuntimeError("Camera is not connected.")
            self._next_try = time.monotonic() + self._retry_s
            cam = self._make()
            cam.open()  # raises RuntimeError if it is not there
            self._cam, self.reconnects = cam, self.reconnects + 1
        try:
            return self._cam.read()
        except RuntimeError:
            self.close()
            raise

    def close(self) -> None:
        if self._cam is not None:
            self._cam.close()
            self._cam = None


class Camera:
    """Context manager around one camera. ``exposure=None`` leaves auto-exposure on; a number
    switches to manual exposure at that value (driver units, about 50 to 400 indoors)."""

    def __init__(self, device: str | None = None, *, width: int = WIDTH, height: int = HEIGHT,
                 fourcc: str = FOURCC, exposure: float | None = None, capture=None):
        self.device, self.width, self.height = device, width, height
        self.fourcc, self.exposure = fourcc, exposure
        self._cap = capture  # injected in tests

    def __enter__(self) -> "Camera":
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def open(self) -> None:
        import cv2

        if self._cap is None:
            self.device = self.device or find_device()
            if self.device is None:
                raise RuntimeError("No camera found (no /dev/video* device).")
            self._cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open camera {self.device}.")
        self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if self.exposure is None:
            self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, _AE_AUTO)
        else:
            self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, _AE_MANUAL)
            self._cap.set(cv2.CAP_PROP_EXPOSURE, float(self.exposure))

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def read(self, *, fresh: bool = False) -> Frame:
        """The next frame. ``fresh`` first drains the driver's queue (a frame that arrives in
        under 5 ms was already waiting), so the frame returned was exposed after this call.
        Shrinking the queue to one frame instead halves the frame rate on this camera."""
        if fresh:
            for _ in range(8):
                start = time.monotonic()
                if not self._cap.grab() or time.monotonic() - start > 0.005:
                    break
        ok, image = self._cap.read()
        t = time.monotonic()
        if not ok or image is None:
            raise RuntimeError("Camera returned no frame.")
        return Frame(image, t)

    def settle(self, frames: int = 10) -> Frame:
        """Throw away the first frames (exposure and white balance still moving), keep the last."""
        frame = self.read()
        for _ in range(frames - 1):
            frame = self.read()
        return frame

    def measure_fps(self, seconds: float = 2.0) -> float:
        n, start = 0, time.monotonic()
        while time.monotonic() - start < seconds:
            self.read()
            n += 1
        return n / (time.monotonic() - start)


@dataclass
class Snap:
    """One frame with the arm's joints read right after it: the pair camera-to-arm
    calibration is built from."""
    frame: Frame
    joints: np.ndarray   # degrees, MOTOR_ORDER
    t_joints: float      # time.monotonic() when the joints were read


def snap(camera: Camera, io) -> Snap:
    frame = camera.read(fresh=True)
    joints = np.asarray(io.read_joints(), dtype=float)
    return Snap(frame, joints, time.monotonic())


def save_snap(path, s: Snap) -> Path:
    """Write ``<path>.jpg`` and ``<path>.json`` (joints and both timestamps)."""
    import cv2

    base = Path(path).with_suffix("")
    base.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(base.with_suffix(".jpg")), s.frame.image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    base.with_suffix(".json").write_text(json.dumps(
        {"joints_deg": s.joints.tolist(), "t_frame": s.frame.t, "t_joints": s.t_joints,
         "shape": list(s.frame.image.shape)}, indent=1))
    return base.with_suffix(".jpg")
