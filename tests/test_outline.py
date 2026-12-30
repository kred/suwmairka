from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from suwmairka.geometry import order_quad
from suwmairka.outline import BoardDetectionError, detect_board_quad, parse_points, refine_quad
from suwmairka.synth import CASES, make_case


def test_parse_points_accepts_common_separators() -> None:
    expected = np.array([[10, 20], [300, 25], [290, 200], [15, 190]], dtype=float)
    assert np.allclose(parse_points("10,20; 300,25; 290,200; 15,190"), expected)
    assert np.allclose(parse_points("10,20 300,25 290,200 15,190"), expected)
    with pytest.raises(ValueError):
        parse_points("1,2,3")


def test_detect_board_quad_on_standard_synthetic_photo(standard_image: np.ndarray, standard_truth: dict) -> None:
    quad = detect_board_quad(standard_image)
    truth = order_quad(standard_truth["corners_px"])
    assert quad.shape == (4, 2)
    error = np.linalg.norm(quad - truth, axis=1)
    assert error.max() < 1.5, f"corner errors px: {error}"
    # Refined corners must preserve TL, TR, BR, BL order.
    assert quad[0, 0] < quad[1, 0] and quad[0, 1] < quad[3, 1]


def test_detect_board_quad_survives_dark_table_and_noise(tmp_path) -> None:
    for name in ("landscape_160x100", "noisy_90x55"):
        truth = make_case(CASES[name], tmp_path / name, write_annotated=False)
        from suwmairka.pipeline import load_image_rgb

        img = load_image_rgb(tmp_path / name / "photo.jpg")
        quad = detect_board_quad(img)
        error = np.linalg.norm(quad - order_quad(truth["corners_px"]), axis=1)
        assert error.max() < 1.5, f"{name}: {error}"


def test_edge_support_is_high_for_truth_corners_on_synthetic_photo(standard_image, standard_truth) -> None:
    from suwmairka.outline import assess_edge_support

    report = assess_edge_support(standard_image, standard_truth["corners_px"])
    assert len(report) == 4
    assert min(e["support"] for e in report) >= 0.9, report
    assert all(e["median_contrast"] > 40 for e in report)


def test_edge_support_flags_wrong_quad_inside_uniform_board(standard_image, standard_truth) -> None:
    from suwmairka.outline import assess_edge_support

    corners = np.asarray(standard_truth["corners_px"], dtype=float)
    center = corners.mean(axis=0)
    # A quad shrunk far inside the green board has no strong boundary contrast on its sides (except where it crosses details).
    tiny = center + 0.18 * (corners - center)
    truth_support = sum(e["support"] for e in assess_edge_support(standard_image, corners))
    tiny_support = sum(e["support"] for e in assess_edge_support(standard_image, tiny))
    assert tiny_support < truth_support - 1.0, (tiny_support, truth_support)


def test_refine_quad_falls_back_when_given_blank_image() -> None:
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    quad = np.array([[20, 20], [280, 20], [280, 180], [20, 180]], dtype=float)
    got = refine_quad(img, quad)
    assert np.allclose(got, quad)


def test_detection_has_clear_failure_message_on_blank_image() -> None:
    with pytest.raises(BoardDetectionError, match="could not find|detection failed"):
        detect_board_quad(np.zeros((400, 400, 3), dtype=np.uint8))


def test_perspective_quad_refit_corrects_keystone_on_chamfered_board() -> None:
    """A minAreaRect parallelogram leaves keystone; four independent side lines fix it."""
    import numpy as np
    from PIL import Image, ImageDraw
    from suwmairka.geometry import apply_homography, homography_4pt
    from suwmairka.outline import detect_board_quad

    rng = np.random.default_rng(0)
    bg = np.full((600, 900, 3), (120, 95, 115), dtype=np.uint8)
    bg = (bg + rng.integers(-35, 35, bg.shape, dtype=np.int16)).clip(0, 255).astype(np.uint8)
    for x in range(0, 900, 90):
        bg[:, x : x + 2] = (155, 150, 160)
    for y in range(0, 600, 90):
        bg[y : y + 2, :] = (155, 150, 160)
    flat = Image.fromarray(bg)
    dr = ImageDraw.Draw(flat)
    dr.polygon(
        [(100, 180), (150, 130), (750, 130), (800, 180), (800, 430), (760, 470), (140, 470), (100, 430)],
        fill=(45, 130, 80),
    )
    dr.rectangle([250, 250, 360, 350], fill=(180, 175, 165))
    dr.rectangle([500, 200, 620, 300], fill=(40, 40, 45))
    photo_quad = np.array([[80, 90], [850, 40], [810, 560], [110, 520]], dtype=float)
    H = homography_4pt(np.array([[0, 0], [900, 0], [900, 600], [0, 600]], dtype=float), photo_quad)
    warped = cv2.warpPerspective(np.asarray(flat), H, (960, 640), borderMode=cv2.BORDER_REPLICATE)
    detected = detect_board_quad(warped)
    true = apply_homography(H, np.array([[100, 130], [800, 130], [800, 470], [100, 470]], dtype=float))
    assert float(np.linalg.norm(detected - true, axis=1).max()) < 3.0
    # Genuine perspective: opposite sides are not parallel / equal-angle like a parallelogram.
    angles = []
    for i in range(4):
        v1 = detected[(i + 1) % 4] - detected[i]
        v2 = detected[(i + 2) % 4] - detected[(i + 1) % 4]
        angles.append(math.degrees(math.atan2(v1[0] * v2[1] - v1[1] * v2[0], np.dot(v1, v2))))
    assert max(angles) - min(angles) > 1.0


def test_fit_line_tls_degenerate_identical_points_is_finite() -> None:
    import numpy as np
    from suwmairka.outline import _fit_line_tls
    pts = np.zeros((10, 2), dtype=np.float64)
    pts[:, 0] = 5.0
    pts[:, 1] = 7.0
    normal, offset = _fit_line_tls(pts)
    assert np.allclose(normal, [0.0, 1.0])  # deterministic horizontal fallback
    assert float(np.linalg.norm(normal)) == pytest.approx(1.0)
    assert float(offset) == pytest.approx(7.0)
