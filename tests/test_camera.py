"""Camera wrapper against a fake capture device (no hardware, no /dev/video)."""

import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from dume import camera  # noqa: E402


class FakeCapture:
    def __init__(self, frames=100):
        self.props, self.left, self.released = {}, frames, False

    def isOpened(self):
        return True

    def set(self, prop, value):
        self.props[prop] = value
        return True

    def read(self):
        if self.left <= 0:
            return False, None
        self.left -= 1
        return True, np.full((800, 1280, 3), self.left % 255, np.uint8)

    def grab(self):
        self.left -= 1
        return self.left > 0

    def release(self):
        self.released = True


def test_open_asks_for_mjpg_at_full_size_and_leaves_auto_exposure_on():
    cap = FakeCapture()
    with camera.Camera(capture=cap) as cam:
        frame = cam.read()
    assert frame.image.shape == (800, 1280, 3) and frame.t > 0
    assert cap.props[cv2.CAP_PROP_FOURCC] == cv2.VideoWriter_fourcc(*"MJPG")
    assert (cap.props[cv2.CAP_PROP_FRAME_WIDTH], cap.props[cv2.CAP_PROP_FRAME_HEIGHT]) == (1280, 800)
    assert cap.props[cv2.CAP_PROP_AUTO_EXPOSURE] == 3 and cv2.CAP_PROP_EXPOSURE not in cap.props
    assert cap.released


def test_a_given_exposure_switches_to_manual():
    cap = FakeCapture()
    with camera.Camera(capture=cap, exposure=150):
        pass
    assert cap.props[cv2.CAP_PROP_AUTO_EXPOSURE] == 1 and cap.props[cv2.CAP_PROP_EXPOSURE] == 150.0


def test_a_dead_camera_raises_instead_of_returning_nothing():
    with camera.Camera(capture=FakeCapture(frames=1)) as cam:
        cam.read()
        with pytest.raises(RuntimeError):
            cam.read()


def test_snap_pairs_a_frame_with_the_joints_and_saves_both(tmp_path):
    class Arm:
        def read_joints(self):
            return [0.0, -18.0, 43.0, 63.0, 0.0, 4.0]

    with camera.Camera(capture=FakeCapture()) as cam:
        s = camera.snap(cam, Arm())
    assert s.t_joints >= s.frame.t and s.joints[2] == 43.0
    jpg = camera.save_snap(tmp_path / "pair_001", s)
    assert cv2.imread(str(jpg)).shape == (800, 1280, 3)
    meta = json.loads((tmp_path / "pair_001.json").read_text())
    assert meta["joints_deg"][1] == -18.0 and meta["t_joints"] >= meta["t_frame"]


def test_a_camera_that_drops_out_is_reopened():
    caps = []

    def make():
        caps.append(FakeCapture(frames=2))
        return camera.Camera(capture=caps[-1])

    cam = camera.ReconnectingCamera(make=make, retry_s=0.0)
    cam.read()
    with pytest.raises(RuntimeError):
        cam.read(), cam.read()          # the first capture runs dry: the camera has gone away
    assert caps[0].released
    assert cam.read().image.shape == (800, 1280, 3) and len(caps) == 2 and cam.reconnects == 1
