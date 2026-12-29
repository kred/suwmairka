from __future__ import annotations

import numpy as np

from pcbrebuild.features import HoleParams, detect_holes
from pcbrebuild.geometry import solve_board_dimensions
from pcbrebuild.rectify import rectify_image


def _rectified(standard_image, standard_truth, standard_measurements):
    from pcbrebuild.geometry import order_quad

    corners = order_quad(standard_truth["corners_px"])
    cal, H = solve_board_dimensions(corners, standard_measurements)
    return rectify_image(standard_image, H, cal.width_mm, cal.height_mm, px_per_mm=10.0)


def _match(holes, truth):
    out = []
    used = set()
    for h in holes:
        best = None
        for j, g in enumerate(truth):
            if j in used:
                continue
            d = float(np.hypot(h.x_mm - g["x_mm"], h.y_mm - g["y_mm"]))
            if best is None or d < best[0]:
                best = (d, j)
        if best is not None and best[0] < 1.0:
            used.add(best[1])
            out.append((h, truth[best[1]], best[0]))
    return out


def test_detects_all_holes_on_rectified_standard_board(standard_image, standard_truth, standard_measurements) -> None:
    rect = _rectified(standard_image, standard_truth, standard_measurements)
    holes = detect_holes(rect, HoleParams())
    assert len(holes) == len(standard_truth["holes"]) == 6
    matches = _match(holes, standard_truth["holes"])
    assert len(matches) == 6
    for h, g, center_err in matches:
        # The radial refinement must choose the drilled hole wall, not the larger gold pad.
        assert center_err < 0.15, (h, g, center_err)
        assert abs(h.diameter_mm - g["diameter_mm"]) < 0.2, (h.id, h.diameter_mm, g["diameter_mm"])
        assert h.confidence >= 0.8
        assert h.x_mm > 0 and h.y_mm > 0 and h.x_mm < rect.width_mm and h.y_mm < rect.height_mm
    # IDs are stable reading order
    assert [h.id for h in holes] == [f"H{i + 1}" for i in range(6)]


def test_hole_radius_limits_filter_correctly(standard_image, standard_truth, standard_measurements) -> None:
    rect = _rectified(standard_image, standard_truth, standard_measurements)
    # Mounting holes have radius 1.6 mm; only the three larger interior holes (>= 2.2 mm) should remain.
    holes = detect_holes(rect, HoleParams(min_radius_mm=2.0, max_radius_mm=4.0))
    truth_large = [g for g in standard_truth["holes"] if g["radius_mm"] >= 2.0]
    assert len(holes) == len(truth_large)
    assert len(_match(holes, truth_large)) == len(truth_large)
    # With a range that excludes every hole, no detections should be returned.
    assert detect_holes(rect, HoleParams(min_radius_mm=5.0, max_radius_mm=6.0)) == []


def test_invalid_radius_limits_raise(standard_image, standard_truth, standard_measurements) -> None:
    rect = _rectified(standard_image, standard_truth, standard_measurements)
    import pytest

    with pytest.raises(ValueError):
        detect_holes(rect, HoleParams(min_radius_mm=3.0, max_radius_mm=2.0))
    with pytest.raises(ValueError):
        detect_holes(rect, HoleParams(min_radius_mm=0.0, max_radius_mm=2.0))


def test_hough_radius_bounds_are_stable_under_float_scale_noise(monkeypatch) -> None:
    """A scale like 550 / 55.000000000000014 must not shrink minRadius from 10 to 9."""
    import cv2

    from pcbrebuild.rectify import RectifiedImage

    seen = {}

    def fake_hough(blurred, method, **kwargs):
        seen.update(kwargs)
        return None

    monkeypatch.setattr(cv2, "HoughCircles", fake_hough)
    rect = RectifiedImage(np.zeros((100, 100, 3), dtype=np.uint8), 9.999999999999998, 9.999999999999998, 55.0, 40.0)
    assert detect_holes(rect, HoleParams(min_radius_mm=1.0, max_radius_mm=4.0)) == []
    assert seen["minRadius"] == 10 and seen["maxRadius"] == 40, seen


def test_hole_candidates_carry_pillow_interior_evidence(standard_image, standard_truth, standard_measurements) -> None:
    from pcbrebuild.features import detect_holes
    from pcbrebuild.geometry import order_quad

    corners = order_quad(standard_truth["corners_px"])
    cal, H = solve_board_dimensions(corners, standard_measurements)
    rect = rectify_image(standard_image, H, cal.width_mm, cal.height_mm, px_per_mm=10.0)
    holes = detect_holes(rect, HoleParams())
    assert len(holes) == 6
    ev = holes[0].evidence
    for key in ("interior_luma_mean", "interior_luma_std", "interior_bright_fraction", "interior_dark_fraction", "interior_saturation_mean", "ring_contrast", "label"):
        assert key in ev, (key, ev)
    # Cluttered synthetic tables are not bright uniform backdrops, so no background filter labels appear.
    assert all("background_match_fraction" not in h.evidence for h in holes)


def test_detection_handles_light_hole_interiors(tmp_path) -> None:
    """Holes showing a bright table through the board must be found as well as dark ones."""
    from pcbrebuild.geometry import apply_homography, order_quad
    from pcbrebuild.pipeline import load_image_rgb
    from pcbrebuild.synth import CASES, make_case

    # The steep case uses a bright table showing through the holes, strong tilt and rotation.
    truth = make_case(CASES["steep_120x80"], tmp_path / "steep", write_annotated=False)
    image = load_image_rgb(tmp_path / "steep" / "photo.jpg")
    corners = order_quad(truth["corners_px"])
    W, H = truth["board"]["width_mm"], truth["board"]["height_mm"]
    # Use truth calibration: map mm points back to the photo to build exact measurement spans.
    from pcbrebuild.geometry import board_to_image_homography

    H_b2i = board_to_image_homography(corners, W, H)
    pts = apply_homography(H_b2i, [[0, 0], [W, 0], [0, H]])
    from pcbrebuild.models import Measurement

    ms = [Measurement("w", tuple(pts[0]), tuple(pts[1]), W), Measurement("h", tuple(pts[0]), tuple(pts[2]), H)]
    cal, H_i2b = solve_board_dimensions(corners, ms)
    rect = rectify_image(image, H_i2b, cal.width_mm, cal.height_mm, 10.0)
    holes = detect_holes(rect)
    matches = _match(holes, truth["holes"])
    assert len(matches) == len(truth["holes"]) == 7
    assert len(holes) == 7
    for h, g, err in matches:
        assert err < 0.15
        assert abs(h.diameter_mm - g["diameter_mm"]) < 0.2


def test_hole_detection_is_stable_across_rectification_resolution(standard_image, standard_truth, standard_measurements) -> None:
    from pcbrebuild.geometry import order_quad
    from pcbrebuild.geometry import solve_board_dimensions

    corners = order_quad(standard_truth["corners_px"])
    cal, H = solve_board_dimensions(corners, standard_measurements)
    results = {}
    for ppm in (10.0, 16.0, 20.0, 24.0):
        rect = rectify_image(standard_image, H, cal.width_mm, cal.height_mm, px_per_mm=ppm)
        holes = detect_holes(rect, HoleParams())
        assert len(holes) == 6, (ppm, len(holes))
        results[ppm] = [(h.x_mm, h.y_mm, h.diameter_mm) for h in holes]
    base = results[10.0]
    for ppm, rows in results.items():
        for (x, y, d), (bx, by, bd) in zip(rows, base):
            assert abs(x - bx) < 0.12 and abs(y - by) < 0.12 and abs(d - bd) < 0.15, (ppm, x, y, d, bx, by, bd)
