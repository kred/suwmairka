"""Regression checks for the 2026-12-29 multi-angle photo set.

The photos are local-only files in the project root; tests skip cleanly on a
fresh checkout while running locally when the files are present.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pcbrebuild.models import Measurement
from pcbrebuild.outline import BoardDetectionError, detect_board_quad
from pcbrebuild.pipeline import load_image_rgb, reconstruct

ROOT = Path(__file__).resolve().parents[1]
FRONT = ROOT / "IMG_20261229_110851673_HDR.jpg"
BACK = ROOT / "IMG_20261229_110903672_HDR.jpg"
SIDE_VIEWS = [
    ROOT / "IMG_20261229_110929992_HDR.jpg",
    ROOT / "IMG_20261229_110957910_HDR.jpg",
    ROOT / "IMG_20261229_111056886_HDR.jpg",
    ROOT / "IMG_20261229_111409226_HDR.jpg",
]

pytestmark = pytest.mark.skipif(
    not FRONT.is_file() or not BACK.is_file(),
    reason="local multi-view photos are not committed",
)


def _metrics(img: np.ndarray, quad: np.ndarray) -> tuple[float, float, float]:
    h, w = img.shape[:2]
    area = abs(float(0.5 * (np.dot(quad[:, 0], np.roll(quad[:, 1], -1)) - np.dot(quad[:, 1], np.roll(quad[:, 0], -1)))))
    sides = [float(np.linalg.norm(quad[(i + 1) % 4] - quad[i])) for i in range(4)]
    return area / (w * h), max(sides) / min(sides), float(quad[:, 1].mean())


def test_top_down_front_and_back_auto_align_to_board_not_paper_or_wires() -> None:
    for path in (FRONT, BACK):
        img = load_image_rgb(path)
        quad = detect_board_quad(img)
        assert quad.shape == (4, 2) and np.all(np.isfinite(quad))
        area_frac, aspect, ymean = _metrics(img, quad)
        # Board envelope is ~17% of the 3060x4080 frame near the top, aspect ~3.1;
        # reject paper/wires quads covering ~60% and the full frame height.
        assert 0.12 <= area_frac <= 0.24, (path.name, area_frac)
        assert 2.8 <= aspect <= 3.6, (path.name, aspect)
        assert 900.0 <= ymean <= 1600.0, (path.name, ymean)


def test_top_down_photos_reconstruct_55x18_shape_and_part_planes() -> None:
    for path in (FRONT, BACK):
        img = load_image_rgb(path)
        quad = detect_board_quad(img)
        measurements = [
            Measurement("width", tuple(quad[0]), tuple(quad[1]), 55.0),
            Measurement("height", tuple(quad[0]), tuple(quad[3]), 18.0),
        ]
        rec = reconstruct(img, measurements, corners=quad, detect_holes_enabled=False)
        report = rec.to_report()
        board = report["board"]
        assert abs(board["width_mm"] - 55.0) < 0.05 and abs(board["height_mm"] - 18.0) < 0.05
        assert board["outline_kind"] == "polygon"
        assert len(board["outline_mm"]) >= 18
        assert board["outline_area_ratio"] >= 0.65
        planes = report["planes"]
        assert len(planes) >= 2
        assert any(p["kind"] == "connector" for p in planes)
        # Every plane fits inside the envelope and has editable height/z.
        for p in planes:
            assert 0.0 <= p["x_mm"] and p["x_mm"] + p["w_mm"] <= 55.05
            assert 0.0 <= p["y_mm"] and p["y_mm"] + p["h_mm"] <= 18.05
            assert p["height_mm"] > 0.0


def test_side_and_edge_photos_refuse_plan_corner_detection_cleanly() -> None:
    present = [p for p in SIDE_VIEWS if p.is_file()]
    if not present:
        pytest.skip("local side-view photos not present")
    for path in present:
        img = load_image_rgb(path)
        with pytest.raises(BoardDetectionError) as exc:
            detect_board_quad(img)
        assert "side/edge view" in str(exc.value).lower() or "manual corners" in str(exc.value).lower()
