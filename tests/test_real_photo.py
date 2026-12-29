"""Validation against a real PCB photo fixture.

The fixture is a populated, irregularly cut PCB inside an open enclosure,
photographed on a green cutting-mat grid with wires, LEDs and overhanging
connectors. Reference caliper dimensions for the nominal rectangular envelope
(ignoring corner cuts) are 55 mm by 18 mm. There are no caliper readings for
holes or grid spacing, so the cutting-mat check remains approximate.

Covers EXIF orientation, green-solder-mask outline segmentation near the
annotated envelope, cutting-mat calibration sanity, the manual-corner workflow
with 55 x 18 mm spans and exports, and cluttered-background hole
recovery/triage. Image cleanup, edge and geometry diagnostics are exercised
through the pipeline.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import ezdxf
import numpy as np
import pytest
from PIL import Image

from pcbrebuild.benchmark import _validate_dxf, _validate_svg
from pcbrebuild.geometry import image_to_board, solve_board_dimensions
from pcbrebuild.models import Measurement
from pcbrebuild.outline import detect_board_quad
from pcbrebuild.pipeline import load_image_rgb, reconstruct

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_DIR = REPO_ROOT / "fixtures" / "real"
PHOTO = REAL_DIR / "IMG_20261225_104626330_HDR.jpg"
ANN = json.loads((REAL_DIR / "annotations.json").read_text())

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


@pytest.fixture(scope="module")
def real_image() -> np.ndarray:
    return load_image_rgb(PHOTO)


@pytest.fixture(scope="module")
def manual_case() -> dict:
    return ANN["pcb_manual"]


def _manual_measurements(case: dict) -> list[Measurement]:
    return [Measurement(m["label"], tuple(m["p1"]), tuple(m["p2"]), float(m["length_mm"])) for m in case["measurements"]]


def test_real_photo_fixture_hash_and_exif_orientation(real_image: np.ndarray) -> None:
    assert PHOTO.is_file(), "real photo fixture is missing"
    assert hashlib.sha256(PHOTO.read_bytes()).hexdigest() == ANN["sha256"]
    # The source file stores 4080x3060 with EXIF orientation 6; the loader must transpose it.
    assert Image.open(PHOTO).getexif().get(274) == 6
    assert real_image.shape == (4080, 3060, 3)
    assert list(real_image.shape[1::-1]) == ANN["oriented_size_px"]


def test_real_photo_auto_detection_segments_green_board_near_envelope(real_image: np.ndarray) -> None:
    """Cluttered-scene fallback: green-solder-mask segmentation gives a usable board envelope."""
    from pcbrebuild.geometry import signed_area

    quad = detect_board_quad(real_image)
    assert quad.shape == (4, 2) and np.all(np.isfinite(quad))
    truth = np.asarray(ANN["pcb_manual"]["corners_px"], dtype=float)
    dists = np.linalg.norm(quad - truth, axis=1)
    # Segmentation envelope is a coarse outline for review; it must stay close
    # to the manually edge-fitted nominal rectangle, not jump to mat/housing.
    # Perspective side-line refit can shift chamfer-heavy corner estimates a few
    # percent, so allow <75 px mean (~2.5% of the 3060 px frame).
    assert float(dists.mean()) < 75.0, dists
    assert float(dists.max()) < 120.0, dists
    area_ratio = abs(float(signed_area(quad))) / abs(float(signed_area(truth)))
    assert 0.85 <= area_ratio <= 1.15, area_ratio


def test_real_photo_auto_detection_goal(real_image: np.ndarray) -> None:
    quad = detect_board_quad(real_image)
    assert quad.shape == (4, 2) and np.all(np.isfinite(quad))


def test_real_photo_cutting_mat_grid_calibration_sanity() -> None:
    """Real-lens sanity check on the mat plane (assumed 10 mm grid, approximate intersections)."""
    grid = ANN["cutting_mat_grid"]
    corners = np.asarray(grid["calibration_corners_px"], dtype=float)
    ms = [Measurement(m["label"], tuple(m["p1"]), tuple(m["p2"]), m["length_mm"]) for m in grid["calibration_measurements"]]
    cal, H = solve_board_dimensions(corners, ms)
    nw, nh = grid["calibration_nominal_mm"]
    # Coarse sanity bounds (5%); the recorded errors are -0.44% / +1.87% with this rough annotation.
    assert abs(cal.width_mm - nw) / nw < 0.05
    assert abs(cal.height_mm - nh) / nh < 0.05
    assert cal.condition_number < 5
    errors = []
    for ref in grid["reference_points"]:
        mapped = image_to_board([ref["px"]], H)[0]
        errors.append(float(np.linalg.norm(mapped - np.asarray(ref["mm"], dtype=float))))
    assert max(errors) < 2.0, f"real grid reference points deviate too much: {errors}"


def test_real_photo_edge_support_flags_occluded_right_side(real_image: np.ndarray, manual_case: dict, tmp_path: Path) -> None:
    """Edges, not just corner clicks, matter: the right side here hides under the S1 connector."""
    from pcbrebuild.outline import assess_edge_support

    corners = np.asarray(manual_case["corners_px"], dtype=float)
    edges = assess_edge_support(real_image, corners)
    by_side = {e["side"].split()[0]: e for e in edges}
    assert set(by_side) == {"top", "right", "bottom", "left"}
    # Bottom and left follow clear PCB edges; the right side under S1 has low edge support.
    assert by_side["bottom"]["support"] >= 0.6
    assert by_side["left"]["support"] >= 0.55
    assert by_side["right"]["support"] < 0.5
    assert by_side["right"]["support"] < by_side["bottom"]["support"]
    # The pipeline surfaces this as a review warning and includes the diagnostics in the report.
    rec = reconstruct(real_image, _manual_measurements(manual_case), corners=corners, detect_holes_enabled=False, out_dir=tmp_path / "edge")
    rep = rec.to_report()
    assert len(rep["board"]["edge_support"]) == 4
    assert any("weak image-edge contrast" in w and "right" in w for w in rep["warnings"])


def test_real_photo_manual_workflow_exports(real_image: np.ndarray, manual_case: dict, tmp_path: Path) -> None:
    corners = np.asarray(manual_case["corners_px"], dtype=float)
    ms = _manual_measurements(manual_case)
    out = tmp_path / "real_out"
    rec = reconstruct(real_image, ms, corners=corners, px_per_mm=10.0, out_dir=out)
    assert rec.board.corners_source == "manual"
    assert rec.board.width_mm == pytest.approx(manual_case["approx_envelope_mm"][0], abs=0.05)
    assert rec.board.height_mm == pytest.approx(manual_case["approx_envelope_mm"][1], abs=0.05)
    for name in ("report.json", "board.dxf", "outline.svg", "rectified.png", "preview_rectified.png", "preview_photo.png"):
        assert (out / name).is_file(), name
    report = json.loads((out / "report.json").read_text())
    holes = report["holes"]
    assert len(holes) >= 1, "expected at least some circular candidates on the real board"
    assert all(0 <= h["x_mm"] <= report["board"]["width_mm"] + 1.0 for h in holes)
    # Geometry exports must round-trip for whatever candidates were produced.
    assert _validate_svg(out / "outline.svg", report["board"]["width_mm"], report["board"]["height_mm"], holes)["ok"]
    assert _validate_dxf(out / "board.dxf", report["board"]["width_mm"], report["board"]["height_mm"], holes)["ok"]
    # Rectified image dimensions follow the calibrated envelope (550 x 180 px at 10 px/mm).
    with Image.open(out / "rectified.png") as rect_img:
        assert abs(rect_img.width - 550) <= 1 and abs(rect_img.height - 180) <= 1


def test_real_photo_hole_precision_goal(real_image: np.ndarray, manual_case: dict) -> None:
    corners = np.asarray(manual_case["corners_px"], dtype=float)
    rec = reconstruct(real_image, _manual_measurements(manual_case), corners=corners, px_per_mm=10.0)
    report = rec.to_report()
    expected_true_holes = int(manual_case["visible_true_hole_like_features_expected"])
    assert len(rec.holes) <= expected_true_holes, (
        f"hole detector returned {len(rec.holes)} candidates for a populated board with about {expected_true_holes} true hole-like features"
    )
    # Border-adjacent centre refinement + cluttered-scene triage recovers both
    # clearly visible mounting holes (bottom-left neighbourhood and top-right)
    # and retains the other candidates for review.
    assert len(rec.holes) == 2
    # Visual references from the rectified board; centre refinement lands on the
    # drilled hole wall rather than the inner shadow.
    visible = [(2.3, 15.2), (49.1, 1.2)]
    matched = []
    for h in rec.holes:
        d = [float(np.hypot(h.x_mm - tx, h.y_mm - ty)) for tx, ty in visible]
        j = int(np.argmin(d))
        assert d[j] < 0.5, (h.id, h.x_mm, h.y_mm, d)
        matched.append(j)
    assert sorted(matched) == [0, 1], f"expected one accepted candidate per visible hole, got {matched}"
    assert len(report["hole_candidates"]) == 20
    assert report["hole_review"] == {"accepted": 2, "rejected": 18, "total": 20}
    ring_values = [float(c["evidence"]["ring_contrast"]) for c in report["hole_candidates"]]
    assert [c["accepted"] for c in report["hole_candidates"]].count(True) == 2
    assert any("cluttered background:" in w and "18 other candidate(s) retained for review" in w for w in report["warnings"])
    # Every candidate reports its distance to the nearest board corner; accepted
    # mounting-hole candidates must be corner-proximate with strong ring contrast.
    assert all("corner_distance_mm" in c for c in report["hole_candidates"])
    assert all(float(c["corner_distance_mm"]) <= 8.0 for c in report["hole_candidates"] if c["accepted"])
    assert all(float(c["evidence"]["ring_contrast"]) >= 80.0 for c in report["hole_candidates"] if c["accepted"])


def test_real_photo_holes_and_artifacts_are_resolution_invariant(real_image: np.ndarray, manual_case: dict, tmp_path: Path) -> None:
    """Preview ppm changes resolution, not hole geometry/review pool or skew diagnostics."""
    corners = np.asarray(manual_case["corners_px"], dtype=float)
    ms = _manual_measurements(manual_case)
    r10 = reconstruct(real_image, ms, corners=corners, px_per_mm=10.0).to_report()
    r20 = reconstruct(real_image, ms, corners=corners, px_per_mm=20.0, out_dir=tmp_path / "r20").to_report()
    assert r20["image_processing"]["geometry"]["rectified_size_px"] == [1100, 360]
    assert r10["holes"] == r20["holes"]
    assert len(r10["hole_candidates"]) == len(r20["hole_candidates"]) == 20
    assert r10["image_processing"]["rectangularity"] == r20["image_processing"]["rectangularity"]
    for name in ("straightening_proof.jpg", "hole_candidates_sheet.jpg"):
        assert (tmp_path / "r20" / name).is_file(), name


def test_real_photo_auto_traces_non_rectangular_shape(real_image: np.ndarray, manual_case: dict, tmp_path: Path) -> None:
    """Irregular green PCB: auto shape mode traces a non-rectangular polygon, rectangle mode stays rectangular."""
    corners = np.asarray(manual_case["corners_px"], dtype=float)
    ms = _manual_measurements(manual_case)
    out = tmp_path / "poly"
    rec = reconstruct(real_image, ms, corners=corners, px_per_mm=20.0, shape_mode="auto", out_dir=out)
    report = rec.to_report()
    board = report["board"]
    assert board["width_mm"] == pytest.approx(55.0, abs=0.05)
    assert board["height_mm"] == pytest.approx(18.0, abs=0.05)
    assert board["outline_kind"] == "polygon"
    assert board["outline_source"] == "auto_green_mask"
    assert len(board["outline_mm"]) >= 18
    assert board["outline_mm"] == rec.board.outline_mm
    assert 0.70 <= board["outline_area_ratio"] < 0.99
    assert (report.get("image_processing") or {}).get("shape", {}).get("concave_count", 0) > 0
    # The cut top-right corner is inside the envelope but outside the traced shape.
    poly = board["outline_mm"]
    assert any(x <= 0.1 for x, _ in poly) and any(y >= 17.9 for _, y in poly)
    shape = report["image_processing"]["shape"]
    assert shape["detected_non_rectangular"] is True
    assert shape["method"] in ("green_solder_mask_detailed_contour", "green_solder_mask_close_convex_hull")
    assert shape["vertex_count"] >= 18 and shape["concave_count"] > 0
    # Holes are unchanged by shape tracing.
    assert [(h["id"], round(h["x_mm"], 2), round(h["y_mm"], 2)) for h in report["holes"]] == [
        ("H1", 49.13, 1.24), ("H17", 2.24, 15.24)
    ]
    svg = (out / "outline.svg").read_text()
    assert '<polygon id="board-outline"' in svg and '<rect id="board-outline"' not in svg
    doc = ezdxf.readfile(out / "board.dxf")
    line = list(doc.modelspace().query("LWPOLYLINE"))[0]
    assert len(list(line.get_points())) == len(board["outline_mm"]) and len(list(line.get_points())) >= 18
    preview = (out / "proposal_preview.svg").read_text()
    assert '<polygon id="proposed-board"' in preview and f"traced real shape · {len(board['outline_mm'])} points" in preview
    # Explicit rectangle mode remains available and yields the calibrated envelope.
    rect = reconstruct(real_image, ms, corners=corners, px_per_mm=20.0, shape_mode="rectangle").to_report()
    assert rect["board"]["outline_kind"] == "rectangle"
    assert len(rect["board"]["outline_mm"]) == 4
    assert rect["holes"] == report["holes"]
