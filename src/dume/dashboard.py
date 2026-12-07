"""Live camera page: what the camera sees, with the objects `dume pick` would find drawn on it.

One process owns the camera. Pages:

    /camA                 the page (video + a list of what is seen)
    /camA/stream.mjpg     the annotated video, as a multipart JPEG stream
    /camA/frame.jpg       the newest raw frame (what `dume pick` fetches while this is running)
    /camA/state.json      the detections, as numbers

Only the Python standard library is used for serving, so this runs anywhere the arm does.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

DEFAULT_PORT = 8000

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dum-E {name}</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{ margin: 0; background: #111; color: #ddd; font: 14px/1.5 -apple-system, system-ui, sans-serif; }}
  header {{ padding: 10px 16px; display: flex; gap: 16px; align-items: baseline; flex-wrap: wrap; }}
  h1 {{ font-size: 16px; margin: 0; }}
  #status {{ color: #999; }}
  img {{ display: block; width: 100%; max-width: 1280px; height: auto; background: #000; }}
  table {{ border-collapse: collapse; margin: 10px 16px 24px; }}
  th, td {{ text-align: right; padding: 3px 14px 3px 0; }}
  th {{ color: #999; font-weight: normal; }}
  td.note {{ text-align: left; color: #e88; }}
  .empty {{ margin: 10px 16px; color: #999; }}
</style></head>
<body>
<header><h1>Dum-E {name}</h1><span id="status">connecting</span></header>
<img src="/{name}/stream.mjpg" alt="Live camera view with detected objects outlined">
<div id="seen"></div>
<script>
async function tick() {{
  try {{
    const s = await (await fetch('/{name}/state.json', {{cache: 'no-store'}})).json();
    document.getElementById('status').textContent =
      s.objects.length + ' object' + (s.objects.length === 1 ? '' : 's') + ' on the mat, ' +
      s.camera_fps.toFixed(0) + ' fps camera, looked ' + s.age_s.toFixed(1) + ' s ago' +
      (s.segmenter ? ', outlines from ' + (s.segmenter === 'remote' ? 'the Mac' : s.segmenter === 'local' ?
        'this machine (slow)' : 'colour only') + ' in ' + s.segment_ms + ' ms' : '');
    const rows = s.objects.map(o => '<tr><td>' + (o.x * 100).toFixed(1) + '</td><td>' + (o.y * 100).toFixed(1) +
      '</td><td>' + (o.width * 1000).toFixed(0) + '</td><td>' + (o.height * 1000).toFixed(0) +
      '</td><td class="note">' + (o.problem || '') + '</td></tr>').join('');
    document.getElementById('seen').innerHTML = rows
      ? '<table><tr><th>x cm</th><th>y cm</th><th>width mm</th><th>height mm</th><th></th></tr>' + rows + '</table>'
      : '<p class="empty">Nothing seen on the mat.</p>';
  }} catch (e) {{ document.getElementById('status').textContent = 'no answer from the arm computer'; }}
}}
tick(); setInterval(tick, 500);
</script>
</body></html>
"""


class Feed:
    """Reads one camera continuously and keeps the newest frame, the newest annotated JPEG and
    the detections behind it. ``detect`` and ``annotate`` are injected so this can run without
    a lens calibration (plain video) and be tested without a camera."""

    def __init__(self, name: str, read, *, detect=None, annotate=None, stream_fps: float = 12.0,
                 jpeg_quality: int = 80):
        self.name, self._read, self._detect, self._annotate = name, read, detect, annotate
        self.stream_period, self.jpeg_quality = 1.0 / stream_fps, jpeg_quality
        self._lock = threading.Condition()
        self._frame = None            # newest raw image
        self._detections: list = []
        self._detected_at = 0.0
        self._jpeg = b""              # newest annotated JPEG
        self._jpeg_n = 0
        self._fps = 0.0
        self.error = ""
        self.info: dict = {}          # extra facts for the page (which segmenter answered, how fast)
        self._stop = threading.Event()
        self._threads = [threading.Thread(target=f, daemon=True) for f in (self._capture, self._look, self._draw)]

    def start(self) -> "Feed":
        for t in self._threads:
            t.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def _capture(self) -> None:
        n, since = 0, time.monotonic()
        while not self._stop.is_set():
            try:
                image = self._read()
            except Exception as exc:  # noqa: BLE001 - keep serving, say what is wrong
                self.error = str(exc)
                time.sleep(0.5)
                continue
            self.error = ""
            n += 1
            now = time.monotonic()
            if now - since >= 1.0:
                self._fps, n, since = n / (now - since), 0, now
            with self._lock:
                self._frame = image

    def _look(self) -> None:
        while not self._stop.is_set():
            frame = self._frame
            if frame is None or self._detect is None:
                time.sleep(0.05)
                continue
            try:
                found = self._detect(frame)
            except Exception as exc:  # noqa: BLE001
                self.error, found = f"detection failed: {exc}", []
            with self._lock:
                self._detections, self._detected_at = found, time.monotonic()
            time.sleep(0.02)

    def _draw(self) -> None:
        import cv2

        while not self._stop.is_set():
            start = time.monotonic()
            frame = self._frame
            if frame is not None:
                shown = self._annotate(frame, self._detections) if self._annotate else frame
                ok, buf = cv2.imencode(".jpg", shown, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
                if ok:
                    with self._lock:
                        self._jpeg, self._jpeg_n = buf.tobytes(), self._jpeg_n + 1
                        self._lock.notify_all()
            time.sleep(max(0.0, self.stream_period - (time.monotonic() - start)))

    def next_jpeg(self, after: int, timeout: float = 2.0) -> tuple[int, bytes]:
        """The annotated JPEG newer than number ``after`` (waits for one)."""
        with self._lock:
            self._lock.wait_for(lambda: self._jpeg_n > after, timeout)
            return self._jpeg_n, self._jpeg

    def raw_jpeg(self) -> bytes:
        import cv2

        frame = self._frame
        if frame is None:
            return b""
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return buf.tobytes() if ok else b""

    def state(self) -> dict:
        with self._lock:
            found, at = list(self._detections), self._detected_at
        return {
            "camera": self.name, "camera_fps": round(self._fps, 1), "error": self.error,
            "age_s": round(time.monotonic() - at, 2) if at else -1.0, **self.info,
            "objects": [{"x": float(d.center[0]), "y": float(d.center[1]), "width": float(d.width),
                         "height": float(d.height), "problem": d.problem} for d in found],
        }


def make_handler(feeds: dict):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:  # quiet: one line per frame request is noise
            pass

        def _send(self, code: int, kind: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 - http.server's name
            parts = [p for p in self.path.split("?")[0].split("/") if p]
            if not parts:
                links = "".join(f'<li><a href="/{n}">{n}</a></li>' for n in feeds)
                return self._send(200, "text/html; charset=utf-8", f"<h1>Dum-E cameras</h1><ul>{links}</ul>".encode())
            feed = feeds.get(parts[0])
            if feed is None:
                return self._send(404, "text/plain", b"No such camera.\n")
            what = parts[1] if len(parts) > 1 else ""
            if what == "":
                return self._send(200, "text/html; charset=utf-8", PAGE.format(name=feed.name).encode())
            if what == "state.json":
                return self._send(200, "application/json", json.dumps(feed.state()).encode())
            if what == "frame.jpg":
                body = feed.raw_jpeg()
                return self._send(200 if body else 503, "image/jpeg" if body else "text/plain", body or b"No frame yet.\n")
            if what == "stream.mjpg":
                return self._stream(feed)
            self._send(404, "text/plain", b"Not found.\n")

        def _stream(self, feed: Feed) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            n = 0
            try:
                while True:
                    n, jpeg = feed.next_jpeg(n)
                    if not jpeg:
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass  # the page was closed
            self.close_connection = True

    return Handler


def serve(feeds: dict, port: int = DEFAULT_PORT, host: str = "0.0.0.0") -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(feeds))
    server.daemon_threads = True
    return server


def camera_feed(name: str = "camA", device: str | None = None, exposure: float | None = None) -> tuple[Feed, object]:
    """A feed on a real camera, with detections drawn if the lens calibration exists."""
    from dume import camera, intrinsics, pick

    cam = camera.ReconnectingCamera(device, exposure=exposure)
    intr = intrinsics.Intrinsics.load()
    detect = annotate = None
    feed_info = {}
    if intr is not None:
        from dume import segment

        view = pick.MatView(intr, pick.CameraPose.load())
        seg = segment.Segmenter()

        def detect(image):
            found = pick.see(image, view, seg)
            feed_info.update(segmenter=seg.source, segment_ms=round(seg.last_ms))
            return found

        annotate = lambda image, found: pick.annotate(image, view, found)  # noqa: E731
    feed = Feed(name, lambda: cam.read().image, detect=detect, annotate=annotate)
    feed.info = feed_info
    return feed, cam


def fetch_frame(name: str = "camA", port: int = DEFAULT_PORT, timeout: float = 2.0) -> np.ndarray | None:
    """The newest raw frame from a dashboard running on this machine, or None if there is none.
    Lets `dume pick` look through the camera while the dashboard holds it."""
    import urllib.request

    import cv2

    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/{name}/frame.jpg", timeout=timeout) as r:
            data = r.read()
    except OSError:
        return None
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
