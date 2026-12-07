"""Segmenter client and server with a fake model, and detections from outlines."""

import threading

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from dume import pick, segment  # noqa: E402
from test_pick import H, W, scene  # noqa: E402
from test_pick import view  # noqa: E402,F401  (fixture)

SQUARE = [np.array([[10, 10], [60, 10], [60, 50], [10, 50]], np.float32)]


@pytest.fixture
def remote():
    server = segment.make_server(port=0, host="127.0.0.1", run=lambda image: SQUARE)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def test_the_remote_segmenter_is_used_when_it_answers(remote):
    seg = segment.Segmenter(remote, local=lambda image: pytest.fail("should not run here"))
    polys = seg(np.zeros((80, 100, 3), np.uint8))
    assert seg.source == "remote" and len(polys) == 1
    np.testing.assert_allclose(polys[0], SQUARE[0])


def test_it_falls_back_to_this_machine_and_leaves_a_dead_remote_alone_for_a_while():
    calls = []
    seg = segment.Segmenter("http://127.0.0.1:9", timeout=0.3, local=lambda image: calls.append(1) or SQUARE)
    assert len(seg(np.zeros((80, 100, 3), np.uint8))) == 1 and seg.source == "local"
    seg._remote = lambda image: pytest.fail("asked the dead remote again too soon")
    seg(np.zeros((80, 100, 3), np.uint8))
    assert len(calls) == 2
    assert segment.Segmenter("", local=lambda image: SQUARE)(np.zeros((8, 8, 3), np.uint8)) == SQUARE


def outline_of(view, x, y, dia, height):  # noqa: F811
    blank = np.zeros((H, W, 3), np.uint8)
    img = scene(view, [(x, y, dia, height, (255, 255, 255))])
    mask = (np.abs(img.astype(int) - scene(view).astype(int)).sum(axis=2) > 200).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float32), blank.shape


def test_outlines_become_objects_and_the_mat_and_inner_parts_are_dropped(view):  # noqa: F811
    obj, shape = outline_of(view, 0.2, 0.0, 0.03, 0.04)
    x, y, w, h = cv2.boundingRect(obj.astype(np.int32))
    part = np.array([[x + w * 0.3, y + h * 0.3], [x + w * 0.6, y + h * 0.3], [x + w * 0.6, y + h * 0.6],
                     [x + w * 0.3, y + h * 0.6]], np.float32)                    # a marking on the object
    mat = np.array([[0, 100], [W - 1, 100], [W - 1, H - 1], [0, H - 1]], np.float32)  # the whole mat
    far = np.array([[1100, 20], [1200, 20], [1200, 90], [1100, 90]], np.float32)      # clutter off the mat
    found = pick.detect_outlines([mat, part, far, obj], view, shape)
    assert len(found) == 1
    np.testing.assert_allclose(found[0].center, [0.2, 0.0], atol=0.008)
    assert found[0].width == pytest.approx(0.03, rel=0.3)


def test_see_uses_the_segmenter_and_survives_it_being_missing(view):  # noqa: F811
    obj, shape = outline_of(view, 0.2, 0.0, 0.03, 0.04)
    img = scene(view, [(0.2, 0.0, 0.03, 0.04, (60, 90, 220))])
    assert len(pick.see(img, view, lambda image: [obj])) == 1

    class Missing:
        source = ""

        def __call__(self, image):
            raise ImportError("no ultralytics")

    seg = Missing()
    assert len(pick.see(img, view, seg)) == 1 and seg.source == "none"  # the colour detector took over
