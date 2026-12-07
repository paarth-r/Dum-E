"""Outlines of everything in a picture, from FastSAM ("segment anything", fast).

The arm's computer is too slow to run the model live (about 2 s a frame on its CPU), so by
default the picture is sent to a segmenter running on another machine with a GPU
(`dume segment-server` on the Mac: about 30 ms a frame) and the outlines come back. If that
machine does not answer, the model runs here on the CPU instead.

An outline is a polygon in pixel coordinates; outlines may overlap (an object and its parts).
"""

from __future__ import annotations

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

DEFAULT_PORT = 8001
MODEL_DIR = Path.home() / ".dume" / "models"
CONFIG_FILE = Path.home() / ".dume" / "segmenter.json"   # {"url": "http://<gpu machine>.local:8001"}

_model = {}
_model_lock = threading.Lock()


def run_local(image, *, model: str | None = None, imgsz: int = 640, conf: float = 0.4, iou: float = 0.9) -> list:
    """Run FastSAM in this process: a list of (n, 2) float arrays, one polygon per outline.

    ``model`` defaults to the large model where there is a GPU (Apple's or CUDA) and the small
    one on a CPU. Weights live in ``~/.dume/models`` and are downloaded on first use.
    """
    import torch
    from ultralytics import FastSAM

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    name = model or ("FastSAM-s.pt" if device == "cpu" else "FastSAM-x.pt")
    with _model_lock:
        if name not in _model:
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            _model[name] = FastSAM(str(MODEL_DIR / name))
        result = _model[name](image, imgsz=imgsz, device=device, conf=conf, iou=iou, verbose=False)[0]
    if result.masks is None:
        return []
    return [np.asarray(p, dtype=np.float32) for p in result.masks.xy if len(p) >= 3]


def server_url() -> str:
    """Where the remote segmenter is: DUME_SEGMENTER, else ``~/.dume/segmenter.json``, else nowhere."""
    if "DUME_SEGMENTER" in os.environ:
        return os.environ["DUME_SEGMENTER"]
    try:
        return str(json.loads(CONFIG_FILE.read_text()).get("url", ""))
    except (OSError, ValueError, AttributeError):
        return ""


class Segmenter:
    """Outlines for a picture: the remote segmenter if it answers, else the model here.

    After a failed attempt the remote is left alone for ``retry_s`` so a machine that is off
    costs one short timeout, not one per frame. ``source`` says where the last answer came from.
    """

    def __init__(self, url: str | None = None, *, timeout: float = 1.5, retry_s: float = 20.0,
                 local=run_local, jpeg_quality: int = 90):
        self.url = server_url() if url is None else url
        self.timeout, self.retry_s, self._local, self.jpeg_quality = timeout, retry_s, local, jpeg_quality
        self._skip_until = 0.0
        self.source = ""
        self.last_ms = 0.0

    def _remote(self, image) -> list:
        import urllib.request

        import cv2

        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        req = urllib.request.Request(self.url.rstrip("/") + "/segment", data=buf.tobytes(),
                                     headers={"Content-Type": "image/jpeg"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = json.loads(r.read())
        return [np.asarray(p, dtype=np.float32).reshape(-1, 2) for p in data["polygons"]]

    def __call__(self, image) -> list:
        start = time.monotonic()
        if self.url and start >= self._skip_until:
            try:
                polys = self._remote(image)
                self.source, self.last_ms = "remote", (time.monotonic() - start) * 1000
                return polys
            except (OSError, ValueError, KeyError):
                self._skip_until = time.monotonic() + self.retry_s
        polys = self._local(image)
        self.source, self.last_ms = "local", (time.monotonic() - start) * 1000
        return polys


def make_server(port: int = DEFAULT_PORT, host: str = "0.0.0.0", run=run_local) -> ThreadingHTTPServer:
    """POST /segment with a JPEG body -> {"polygons": [[[x, y], ...], ...], "ms": ...}. GET / -> a status line."""
    import cv2

    stats = {"n": 0, "ms": 0.0}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:
            pass

        def _send(self, code: int, body: bytes, kind: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            self._send(200, json.dumps({"ok": True, "frames": stats["n"], "last_ms": round(stats["ms"], 1)}).encode())

        def do_POST(self) -> None:  # noqa: N802
            if self.path.split("?")[0] != "/segment":
                return self._send(404, b'{"error": "not found"}')
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            image = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                return self._send(400, b'{"error": "not an image"}')
            start = time.monotonic()
            polys = run(image)
            stats["n"], stats["ms"] = stats["n"] + 1, (time.monotonic() - start) * 1000
            out = {"polygons": [np.round(p, 1).tolist() for p in polys], "ms": round(stats["ms"], 1)}
            self._send(200, json.dumps(out).encode())

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server
