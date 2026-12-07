"""The camera page served from a fake camera: pages, numbers, raw frame, and the video stream."""

import json
import threading
import time
import urllib.request
from types import SimpleNamespace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from dume import dashboard  # noqa: E402


@pytest.fixture
def site():
    image = np.full((80, 128, 3), 40, np.uint8)
    found = [SimpleNamespace(center=np.array([0.2, -0.01]), width=0.03, height=0.04, problem="")]

    def annotate(img, dets):
        out = img.copy()
        out[:10, :10] = 255 if dets else 0
        return out

    feed = dashboard.Feed("camA", lambda: image.copy(), detect=lambda img: found, annotate=annotate,
                          stream_fps=50).start()
    server = dashboard.serve({"camA": feed}, port=0, host="127.0.0.1")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", server.server_address[1]
    feed.stop()
    server.shutdown()


def get(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return r.status, r.headers.get("Content-Type"), r.read()


def test_the_page_names_the_camera_and_points_at_its_stream(site):
    status, kind, body = get(site[0] + "/camA")
    assert status == 200 and kind.startswith("text/html")
    assert b"/camA/stream.mjpg" in body and b"/camA/state.json" in body


def test_state_reports_what_is_seen_in_metres(site):
    for _ in range(50):
        state = json.loads(get(site[0] + "/camA/state.json")[2])
        if state["objects"]:
            break
        time.sleep(0.05)
    assert state["objects"] == [{"x": 0.2, "y": -0.01, "width": 0.03, "height": 0.04, "problem": ""}]
    assert state["camera"] == "camA" and state["error"] == ""


def test_the_raw_frame_is_unannotated_and_fetchable_by_pick(site):
    for _ in range(50):
        frame = dashboard.fetch_frame("camA", port=site[1])
        if frame is not None:
            break
        time.sleep(0.05)
    assert frame.shape == (80, 128, 3) and frame[:10, :10].mean() < 60  # no annotation painted on it
    assert dashboard.fetch_frame("camA", port=1) is None                # nothing listening there


def test_the_stream_sends_annotated_jpegs(site):
    with urllib.request.urlopen(site[0] + "/camA/stream.mjpg", timeout=5) as r:
        assert r.headers.get("Content-Type").startswith("multipart/x-mixed-replace")
        data = b""
        while data.count(b"\xff\xd9") < 2:
            data += r.read(2000)
    start, end = data.index(b"\xff\xd8"), data.index(b"\xff\xd9") + 2
    shown = cv2.imdecode(np.frombuffer(data[start:end], np.uint8), cv2.IMREAD_COLOR)
    assert shown.shape == (80, 128, 3)


def test_unknown_pages_are_404_and_the_root_lists_cameras(site):
    assert b"camA" in get(site[0] + "/")[2]
    with pytest.raises(urllib.error.HTTPError) as e:
        get(site[0] + "/camZ")
    assert e.value.code == 404
