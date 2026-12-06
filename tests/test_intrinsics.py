"""Lens calibration against synthetic views of the board rendered through a known camera."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
if not hasattr(cv2, "aruco") or not hasattr(cv2.aruco, "CharucoDetector"):
    pytest.skip("OpenCV without ChArUco support", allow_module_level=True)

from dume import intrinsics  # noqa: E402

W, H, F = 1280, 800, 900.0
K_TRUE = np.array([[F, 0, 640.0], [0, F, 400.0], [0, 0, 1.0]])


def render(rx, ry, tx, ty, tz, px_per_m=4000.0):
    """The board as a camera with K_TRUE sees it, tilted (rx, ry rad) and placed at (tx, ty, tz) m."""
    sq = intrinsics.SQUARE_MM / 1000.0
    size = (int(intrinsics.SQUARES_X * sq * px_per_m), int(intrinsics.SQUARES_Y * sq * px_per_m))
    flat = intrinsics.make_board().generateImage(size, marginSize=0, borderBits=1)
    R, _ = cv2.Rodrigues(np.array([rx, ry, 0.0]))
    plane = np.column_stack([R[:, 0], R[:, 1], np.array([tx, ty, tz])])   # board metres -> camera
    Hm = K_TRUE @ plane @ np.diag([1 / px_per_m, 1 / px_per_m, 1.0])      # board pixels -> image
    return cv2.warpPerspective(flat, Hm, (W, H), borderValue=255)


@pytest.fixture(scope="module")
def views():
    rng = np.random.default_rng(1)
    out = []
    for _ in range(14):
        tz = rng.uniform(0.25, 0.45)
        img = render(rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5),
                     rng.uniform(-0.16, -0.02), rng.uniform(-0.12, -0.02), tz)
        v = intrinsics.detect(img)
        if v is not None:
            out.append(v)
    return out


def test_the_board_is_found_in_rendered_views(views):
    assert len(views) >= 10
    assert all(len(v.ids) >= intrinsics.MIN_CORNERS for v in views)


def test_solve_recovers_the_camera_that_rendered_the_views(views):
    r = intrinsics.solve(views, (W, H))
    K = np.array(r.camera_matrix)
    assert K[0, 0] == pytest.approx(F, rel=0.02) and K[1, 1] == pytest.approx(F, rel=0.02)
    assert K[0, 2] == pytest.approx(640, abs=15) and K[1, 2] == pytest.approx(400, abs=15)
    assert r.rms_px < 0.5 and r.model == "plain" and len(r.per_view_px) == len(views)
    assert r.fov_h_deg == pytest.approx(2 * np.degrees(np.arctan(640 / F)), abs=1.5)


def test_a_wrongly_sized_print_does_not_change_the_lens_answer(views):
    a, b = intrinsics.solve(views, (W, H), 30.0), intrinsics.solve(views, (W, H), 28.5)
    assert np.array(a.camera_matrix)[0, 0] == pytest.approx(np.array(b.camera_matrix)[0, 0], rel=1e-3)


def test_too_few_views_is_refused(views):
    with pytest.raises(ValueError):
        intrinsics.solve(views[:3], (W, H))


def test_a_still_board_is_not_counted_twice_and_coverage_counts_corners(views):
    assert not intrinsics.moved_enough(views[0], [views[0]])
    assert intrinsics.moved_enough(views[0], [])
    cells = intrinsics.coverage(views, (W, H))
    assert cells.shape == (3, 4) and cells.sum() == sum(len(v.ids) for v in views)


def test_result_round_trips_through_its_file_and_the_board_pdf_is_written(views, tmp_path):
    r = intrinsics.solve(views, (W, H))
    back = intrinsics.Intrinsics.load(r.save(tmp_path / "k.json"))
    assert back.camera_matrix == r.camera_matrix and back.image_size == [W, H]
    assert intrinsics.Intrinsics.load(tmp_path / "missing.json") is None
    pdf = intrinsics.write_board_pdf(tmp_path / "board.pdf")
    assert pdf.read_bytes()[:4] == b"%PDF"


def test_an_unlabelled_board_is_identified_and_other_layouts_solve():
    img = render(0.1, -0.1, -0.1, -0.07, 0.3)
    name, count, ids = intrinsics.identify_markers(img)[0]
    assert name.startswith("4X4") and count >= 12 and max(ids) <= 16
    other = intrinsics.make_board(25.0, squares=(5, 4), marker_mm=18.0, dictionary="5X5_100")
    flat = other.generateImage((1000, 800), marginSize=0, borderBits=1)
    page = np.full((H, W), 255, np.uint8)
    page[0:800, 100:1100] = flat
    v = intrinsics.detect(page, other)
    assert v is not None and len(v.ids) == 12
    assert intrinsics.detect(page) is None  # not the default board


def test_a_calibration_from_another_tool_is_accepted_and_checked():
    r = intrinsics.Intrinsics.from_values(K_TRUE, [0.1, -0.2, 0, 0, 0.05], (W, H), rms_px=0.3, source="pasted")
    assert r.model == "plain" and r.fov_h_deg == pytest.approx(70.8, abs=0.2)
    centre = r.rays([[640.0, 400.0], [640.0 + F, 400.0]])
    assert centre[0] == pytest.approx([0, 0, 1], abs=1e-9) and centre[1][0] > 0.6
    with pytest.raises(ValueError):  # solved at 640x400, pasted as 1280x800
        intrinsics.Intrinsics.from_values([[450, 0, 320], [0, 450, 200], [0, 0, 1]], [0] * 5, (W, H))
    with pytest.raises(ValueError):  # fisheye's four terms
        intrinsics.Intrinsics.from_values(K_TRUE, [0.1, 0.0, 0.0, 0.0], (W, H))
