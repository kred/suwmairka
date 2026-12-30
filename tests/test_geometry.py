from __future__ import annotations

import random

import numpy as np
import pytest

from suwmairka.geometry import (
    CalibrationError,
    apply_homography,
    board_to_image,
    board_to_image_homography,
    homography_4pt,
    image_to_board,
    is_convex_quad,
    order_quad,
    signed_area,
    solve_board_dimensions,
)
from suwmairka.models import Measurement


def test_order_quad_handles_rotated_and_shuffled_points() -> None:
    tl, tr, br, bl = (100, 100), (800, 140), (760, 600), (60, 560)
    expected = np.array([tl, tr, br, bl], dtype=float)
    for perm in ([bl, tr, tl, br], [br, bl, tr, tl], [tr, tl, bl, br]):
        got = order_quad(np.array(perm, dtype=float))
        assert np.allclose(got, expected)
        assert signed_area(got) > 0
        assert is_convex_quad(got)


def test_homography_round_trip_exact() -> None:
    src = np.array([[0, 0], [100, 0], [100, 60], [0, 60]], dtype=float)
    dst = np.array([[120, 80], [900, 160], [820, 700], [80, 620]], dtype=float)
    H = homography_4pt(src, dst)
    assert np.allclose(apply_homography(H, src), dst, atol=1e-8)
    back = np.linalg.inv(H)
    pts = np.array([[13.5, 42.0], [88.0, 17.25], [50.0, 30.0]])
    assert np.allclose(apply_homography(back, apply_homography(H, pts)), pts, atol=1e-8)


def test_rectangular_board_calibration_is_exact() -> None:
    corners = np.array([[120, 80], [900, 160], [820, 700], [80, 620]], dtype=float)
    W, H = 120.0, 80.0
    H_b2i = board_to_image_homography(corners, W, H)
    # spans cover the full outer width and height
    m_width = Measurement("width", (120, 80), (900, 160), W)
    m_height = Measurement("height", (120, 80), (80, 620), H)
    cal, H_i2b = solve_board_dimensions(corners, [m_width, m_height])
    assert np.isclose(cal.width_mm, W, atol=1e-8)
    assert np.isclose(cal.height_mm, H, atol=1e-8)
    assert cal.max_abs_residual_mm < 1e-8
    assert cal.rank_indicator > 0.99
    assert np.allclose(board_to_image([[0, 0], [W, H], [W / 2, H / 2]], H_i2b), apply_homography(H_b2i, [[0, 0], [W, H], [W / 2, H / 2]]), atol=1e-6)
    assert np.allclose(image_to_board(corners, H_i2b), [[0, 0], [W, 0], [W, H], [0, H]], atol=1e-7)


def test_zero_measurements_and_single_measurement_are_rejected() -> None:
    corners = np.array([[0, 0], [800, 50], [760, 600], [40, 540]], dtype=float)
    with pytest.raises(CalibrationError, match="at least two"):
        solve_board_dimensions(corners, [])
    with pytest.raises(CalibrationError, match="at least two"):
        solve_board_dimensions(corners, [Measurement("width", (0, 0), (800, 50), 100.0)])


def test_parallel_measurements_cannot_determine_height() -> None:
    corners = np.array([[0, 0], [800, 50], [760, 600], [40, 540]], dtype=float)
    H_b2i = board_to_image_homography(corners, 100.0, 60.0)
    p = apply_homography(H_b2i, [[10, 10], [80, 10], [20, 30], [70, 30]])
    ms = [
        Measurement("top", tuple(p[0]), tuple(p[1]), 70.0),
        Measurement("middle", tuple(p[2]), tuple(p[3]), 50.0),
    ]
    with pytest.raises(CalibrationError, match="too parallel|only constrain one board direction"):
        solve_board_dimensions(corners, ms)


def test_two_diagonals_are_still_degenerate() -> None:
    # Both diagonals of a rectangle are proportional in normalised coordinates
    # (du=dv=1), so together they constrain only W^2 + H^2, not W and H separately.
    corners = np.array([[0, 0], [900, 0], [900, 600], [0, 600]], dtype=float)
    W, H = 100.0, 40.0
    diag = float(np.hypot(W, H))
    ms = [
        Measurement("diag1", (0, 0), (900, 600), diag),
        Measurement("diag2", (900, 0), (0, 600), diag),
    ]
    with pytest.raises(CalibrationError, match="too parallel|only constrain one board direction"):
        solve_board_dimensions(corners, ms)


def test_extra_independent_measurement_is_least_squares_checked() -> None:
    rng = random.Random(7)
    corners = np.array([[100, 60], [980, 120], [920, 720], [70, 650]], dtype=float)
    W, H = 110.0, 70.0
    H_b2i = board_to_image_homography(corners, W, H)
    # width, height, and a slanted hole-pitch measurement with small caliper noise
    mm = [
        ((0.0, 0.0), (W, 0.0), W + 0.04),
        ((0.0, 0.0), (0.0, H), H - 0.03),
        ((10.0, 10.0), (80.0, 45.0), float(np.hypot(70.0, 35.0)) + 0.02),
        ((20.0, 55.0), (95.0, 20.0), float(np.hypot(75.0, 35.0)) - 0.01),
    ]
    ms = []
    for i, (a, b, length) in enumerate(mm):
        pts = apply_homography(H_b2i, [a, b])
        ms.append(Measurement(f"m{i}", tuple(pts[0]), tuple(pts[1]), length))
    cal, _ = solve_board_dimensions(corners, ms)
    assert len(cal.residuals_mm) == 4
    assert cal.rms_mm < 0.1
    assert abs(cal.width_mm - W) < 0.15
    assert abs(cal.height_mm - H) < 0.15
    assert any("redundant" in w for w in cal.warnings)


def test_aspect_ratio_only_known_with_square_board_is_not_supported_and_documented() -> None:
    # Two spans along the same direction must never silently return a number.
    corners = np.array([[0, 0], [500, 0], [500, 500], [0, 500]], dtype=float)
    ms = [
        Measurement("a", (100, 100), (200, 100), 10.0),
        Measurement("b", (100, 200), (200, 200), 10.0),
    ]
    with pytest.raises(CalibrationError):
        solve_board_dimensions(corners, ms)


def test_bad_inputs_raise_clear_errors() -> None:
    corners = np.array([[0, 0], [500, 0], [500, 500], [0, 500]], dtype=float)
    with pytest.raises(CalibrationError, match="positive"):
        solve_board_dimensions(corners, [Measurement("a", (0, 0), (500, 0), 0.0), Measurement("b", (0, 0), (0, 500), 50.0)])
    with pytest.raises(CalibrationError, match="identical endpoints"):
        solve_board_dimensions(corners, [Measurement("a", (0, 0), (0, 0), 10.0), Measurement("b", (0, 0), (0, 500), 50.0)])
    bowtie = np.array([[0, 0], [500, 500], [500, 0], [0, 500]], dtype=float)
    with pytest.raises(CalibrationError, match="convex"):
        solve_board_dimensions(bowtie, [Measurement("a", (0, 0), (500, 0), 10.0), Measurement("b", (0, 0), (0, 500), 50.0)])


def test_inverted_homography_rejects_singular_matrix() -> None:
    from suwmairka.geometry import inverted_homography
    with pytest.raises(ValueError):
        inverted_homography(np.zeros((3, 3)))
