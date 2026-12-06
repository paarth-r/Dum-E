"""Lens calibration from a printed ChArUco board.

Board (agreed with the camera-placement work): DICT_4X4_50, 7 x 5 squares, 30 mm squares with
22 mm markers (ids 0-16), 210 x 150 mm so it fits a Letter or A4 sheet at 100%. Printers
scale, so the solve takes the square size as measured with a ruler. Loose single tags for
locating things in the arm's frame use ids 40-49 of the same dictionary and never clash.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

SQUARES_X, SQUARES_Y = 7, 5
SQUARE_MM, MARKER_MM = 30.0, 22.0
MIN_CORNERS = 8          # of 24 inner corners, for a view to count
DEFAULT_FILE = Path.home() / ".dume" / "camera_intrinsics.json"


def make_board(square_mm: float = SQUARE_MM, *, squares=(SQUARES_X, SQUARES_Y), marker_mm: float | None = None,
               dictionary: str = "4X4_50", legacy: bool = False):
    """The default board, or any other ChArUco layout: ``squares`` across and down, the marker
    size (default: the same 22/30 share of the square), the ArUco dictionary by name
    ("4X4_50", "5X5_100", "6X6_250", ...), and ``legacy`` for boards made with OpenCV before
    4.6 (an even number of rows starts on the other colour)."""
    import cv2

    marker_mm = square_mm * MARKER_MM / SQUARE_MM if marker_mm is None else marker_mm
    board = cv2.aruco.CharucoBoard((int(squares[0]), int(squares[1])), square_mm / 1000.0, marker_mm / 1000.0,
                                   cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, "DICT_" + dictionary)))
    board.setLegacyPattern(bool(legacy))
    return board


DICTIONARIES = [f"{n}X{n}_{k}" for n in (4, 5, 6, 7) for k in (50, 100, 250, 1000)] + ["ARUCO_ORIGINAL"]


def identify_markers(image) -> list[tuple[str, int, list[int]]]:
    """Which ArUco dictionaries find markers in ``image``: (name, how many, their ids), best
    first. For working out what an unlabelled printed board is."""
    import cv2

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    found = []
    for name in DICTIONARIES:
        det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, "DICT_" + name)))
        _, ids, _ = det.detectMarkers(gray)
        if ids is not None and len(ids):
            found.append((name, len(ids), sorted(int(i) for i in ids.reshape(-1))))
    return sorted(found, key=lambda f: -f[1])


def write_board_pdf(path, *, dpi: int = 300, page_in=(11.0, 8.5)) -> Path:
    """A landscape page with the board centred at true size (print at 100%, no scaling)."""
    import cv2
    from PIL import Image

    px = round(SQUARE_MM / 25.4 * dpi)
    board = make_board().generateImage((SQUARES_X * px, SQUARES_Y * px), marginSize=0, borderBits=1)
    page = np.full((round(page_in[1] * dpi), round(page_in[0] * dpi)), 255, np.uint8)
    y0, x0 = (page.shape[0] - board.shape[0]) // 2, (page.shape[1] - board.shape[1]) // 2
    page[y0:y0 + board.shape[0], x0:x0 + board.shape[1]] = board
    cv2.putText(page, f"dume ChArUco 7x5 DICT_4X4_50, {SQUARE_MM:g} mm squares. Print at 100%, then measure "
                "one square.", (x0, y0 - 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 2)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(page).save(str(path), resolution=float(dpi))
    return path


@dataclass
class View:
    corners: np.ndarray   # (n, 2) pixel positions of the inner chessboard corners found
    ids: np.ndarray       # (n,) which corners they are


def detect(image, board=None) -> View | None:
    """The board's corners in one image, or None if fewer than ``MIN_CORNERS`` were found."""
    import cv2

    board = board or make_board()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    corners, ids, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(gray)
    if ids is None or len(ids) < MIN_CORNERS:
        return None
    return View(corners.reshape(-1, 2).astype(np.float32), ids.reshape(-1).astype(np.int32))


def moved_enough(view: View, kept: list[View], min_px: float = 40.0) -> bool:
    """True if ``view`` differs from every kept view: the corners they share moved by more than
    ``min_px`` on average (so holding the board still does not pile up copies)."""
    for k in kept:
        common, ia, ib = np.intersect1d(view.ids, k.ids, return_indices=True)
        if common.size >= 4 and np.mean(np.linalg.norm(view.corners[ia] - k.corners[ib], axis=1)) < min_px:
            return False
    return True


def coverage(views: list[View], image_size, grid=(4, 3)) -> np.ndarray:
    """How many corners landed in each cell of a grid over the image (rows x columns)."""
    w, h = image_size
    cells = np.zeros((grid[1], grid[0]), int)
    for v in views:
        cx = np.clip((v.corners[:, 0] / w * grid[0]).astype(int), 0, grid[0] - 1)
        cy = np.clip((v.corners[:, 1] / h * grid[1]).astype(int), 0, grid[1] - 1)
        np.add.at(cells, (cy, cx), 1)
    return cells


@dataclass
class Intrinsics:
    camera_matrix: list
    distortion: list
    image_size: list          # [width, height]
    rms_px: float
    per_view_px: list
    fov_h_deg: float
    fov_v_deg: float
    model: str                # "plain" (5 terms) or "rational" (8 terms)
    square_mm: float
    views: int
    meta: dict = field(default_factory=dict)

    def save(self, path=DEFAULT_FILE) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=1))
        return path

    @classmethod
    def load(cls, path=DEFAULT_FILE) -> "Intrinsics | None":
        try:
            return cls(**json.loads(Path(path).read_text()))
        except (OSError, ValueError, TypeError):
            return None


def solve(views: list[View], image_size, square_mm: float = SQUARE_MM, *, rational_above: float = 0.5,
          board=None) -> Intrinsics:
    """Fit the camera matrix and distortion. Uses the plain 5-term model, and switches to the
    rational 8-term one if that leaves more than ``rational_above`` pixels RMS and does better."""
    import cv2

    if len(views) < 6:
        raise ValueError(f"Need at least 6 views of the board, have {len(views)}.")
    all_obj = (board or make_board(square_mm)).getChessboardCorners()
    obj = [all_obj[v.ids].reshape(-1, 1, 3).astype(np.float32) for v in views]
    img = [v.corners.reshape(-1, 1, 2).astype(np.float32) for v in views]
    size = (int(image_size[0]), int(image_size[1]))

    def run(flags):
        rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj, img, size, None, None, flags=flags)
        per = [float(np.sqrt(np.mean(np.sum((cv2.projectPoints(o, r, t, K, dist)[0] - i) ** 2, axis=2))))
               for o, i, r, t in zip(obj, img, rvecs, tvecs)]
        return float(rms), K, dist, per

    model = "plain"
    rms, K, dist, per = run(0)
    if rms > rational_above:
        alt = run(cv2.CALIB_RATIONAL_MODEL)
        if alt[0] < 0.9 * rms:
            model, (rms, K, dist, per) = "rational", alt
    fov_h = 2 * math.degrees(math.atan(size[0] / (2 * K[0, 0])))
    fov_v = 2 * math.degrees(math.atan(size[1] / (2 * K[1, 1])))
    return Intrinsics(K.tolist(), dist.reshape(-1).tolist(), list(size), rms, per, fov_h, fov_v, model,
                      float(square_mm), len(views))
