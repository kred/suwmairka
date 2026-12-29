from __future__ import annotations

import cv2
import numpy as np

from pcbrebuild.shape import (
    detect_board_polygon,
    normalize_outline_mm,
    point_in_polygon,
    polygon_signed_area,
    rectangle_outline,
)


def _board_image(points_mm, width_mm, height_mm, ppm=10.0):
    W, H = int(round(width_mm * ppm)), int(round(height_mm * ppm))
    img = np.full((H, W, 3), 55, dtype=np.uint8)
    poly = np.round(np.asarray(points_mm, dtype=np.float64) * ppm).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(img, [poly], (25, 125, 70))
    # Add dark components on the green board; the tracer should ignore them.
    cv2.rectangle(img, (int(0.28 * W), int(0.25 * H)), (int(0.48 * W), int(0.62 * H)), (24, 26, 30), -1)
    cv2.rectangle(img, (int(0.72 * W), int(0.55 * H)), (int(0.9 * W), int(0.82 * H)), (150, 155, 160), -1)
    cv2.circle(img, (int(0.15 * W), int(0.7 * H)), int(0.06 * H), (12, 14, 18), -1)
    return img


def test_detect_board_polygon_traces_clipped_corner_shape_and_ignores_components() -> None:
    width, height = 100.0, 60.0
    # Non-rectangular shape: clipped top-left + diagonal right corner.
    truth = [[7, 0], [92, 0], [100, 12], [100, 60], [0, 60], [0, 9]]
    img = _board_image(truth, width, height, ppm=10.0)
    res = detect_board_polygon(img, width, height, 10.0, 10.0)
    assert res is not None
    assert res["is_rectangular"] is False
    assert res["vertex_count"] == len(res["polygon_mm"]) >= 5
    assert 0.80 < res["area_ratio"] < 0.99
    # Every detected vertex should be close to the real outline (within ~1.2 mm).
    for x, y in res["polygon_mm"]:
        d = []
        for i in range(len(truth)):
            ax, ay = truth[i]
            bx, by = truth[(i + 1) % len(truth)]
            vx, vy = bx - ax, by - ay
            t = max(0.0, min(1.0, ((x - ax) * vx + (y - ay) * vy) / (vx * vx + vy * vy)))
            d.append(float(np.hypot(x - (ax + t * vx), y - (ay + t * vy))))
        assert min(d) <= 1.2, (x, y, min(d))
    assert point_in_polygon(50, 30, res["polygon_mm"])
    # Top-right cut corner must be outside the traced shape.
    assert not point_in_polygon(99.5, 1.0, res["polygon_mm"])


def test_detect_board_polygon_keeps_rectangular_board_as_rectangle() -> None:
    width, height = 100.0, 65.0
    img = _board_image([[0, 0], [100, 0], [100, 65], [0, 65]], width, height, ppm=10.0)
    res = detect_board_polygon(img, width, height, 10.0, 10.0)
    assert res is not None
    assert res["is_rectangular"] is True and res["vertex_count"] == 4
    assert res["area_ratio"] >= 0.985


def test_detect_board_polygon_returns_none_without_green_board() -> None:
    gray = np.full((240, 360, 3), 120, dtype=np.uint8)
    assert detect_board_polygon(gray, 36.0, 24.0, 10.0, 10.0) is None


def test_outline_helpers() -> None:
    rect = rectangle_outline(55.0, 18.0)
    assert polygon_signed_area(rect) == 55.0 * 18.0
    # Counter-clockwise input is normalised to clockwise (y-down positive area).
    ccw = [[0, 0], [0, 18], [55, 18], [55, 0]]
    norm = normalize_outline_mm(ccw)
    assert polygon_signed_area(norm) > 0
    assert point_in_polygon(27.5, 9.0, norm)
    assert not point_in_polygon(60.0, 9.0, norm)
    # Margin tolerance accepts a point just outside an edge.
    assert point_in_polygon(55.1, 9.0, norm, margin_mm=0.2)
