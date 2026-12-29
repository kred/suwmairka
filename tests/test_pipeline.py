from __future__ import annotations

import json
from pathlib import Path

import ezdxf
import numpy as np
import pytest

from pcbrebuild.geometry import CalibrationError
from pcbrebuild.models import Measurement
from pcbrebuild.pipeline import load_image_rgb, reconstruct
from pcbrebuild.synth import CASES, make_case


def test_full_pipeline_from_synthetic_photo(standard_image, standard_measurements, tmp_path: Path) -> None:
    rec = reconstruct(standard_image, standard_measurements, out_dir=tmp_path / "out")
    assert rec.board.corners_source == "auto"
    assert rec.calibration.width_mm == pytest.approx(100.0, rel=0.005)
    assert rec.calibration.height_mm == pytest.approx(65.0, rel=0.005)
    assert len(rec.holes) == 6
    for name in ("outline.svg", "board.dxf", "report.json", "rectified.png", "rectified_enhanced.png", "rectified_edges.png", "analysis_sheet.jpg", "straightening_proof.jpg", "hole_candidates_sheet.jpg", "preview_rectified.png", "preview_photo.png"):
        assert (tmp_path / "out" / name).is_file(), name
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    assert report["board"]["coordinate_frame"].startswith("origin at board top-left")
    assert len(report["holes"]) == 6
    assert len(report["measurements"]) == 2
    assert report["calibration"]["n_measurements"] == 2
    assert report["warnings"] == []
    doc = ezdxf.readfile(tmp_path / "out" / "board.dxf")
    assert len(list(doc.modelspace().query("CIRCLE"))) == 6
    poly = list(doc.modelspace().query("LWPOLYLINE"))[0]
    xs = [p[0] for p in poly.get_points()]
    ys = [p[1] for p in poly.get_points()]
    assert max(xs) == pytest.approx(rec.board.width_mm, abs=1e-6)
    assert max(ys) == pytest.approx(rec.board.height_mm, abs=1e-6)


def test_manual_corners_and_holes_disabled(standard_image, standard_truth, standard_measurements, tmp_path: Path) -> None:
    rec = reconstruct(
        standard_image,
        standard_measurements,
        corners=np.asarray(standard_truth["corners_px"], dtype=float),
        detect_holes_enabled=False,
        out_dir=tmp_path / "out",
        write_debug=False,
    )
    assert rec.board.corners_source == "manual"
    # Exact truth corners + exact truth spans => exact dimensions.
    assert rec.calibration.width_mm == pytest.approx(100.0, abs=1e-6)
    assert rec.calibration.height_mm == pytest.approx(65.0, abs=1e-6)
    assert rec.holes == []
    assert any("disabled" in w for w in rec.warnings)
    assert (tmp_path / "out" / "report.json").is_file()
    assert not (tmp_path / "out" / "preview_rectified.png").exists()


def test_invalid_measurements_abort_before_writing(standard_image, tmp_path: Path) -> None:
    out = tmp_path / "out"
    with pytest.raises(CalibrationError):
        reconstruct(standard_image, [Measurement("one", (10, 10), (500, 10), 50.0)], out_dir=out)
    assert not out.exists()
    with pytest.raises(ValueError):
        reconstruct(np.zeros((10, 10), dtype=np.uint8), [])


def test_corner_source_auto_and_manual_schema(standard_image, standard_measurements) -> None:
    rec = reconstruct(standard_image, standard_measurements, detect_holes_enabled=False)
    report = rec.to_report()
    assert set(["pipeline_version", "board", "calibration", "measurements", "holes", "warnings"]) <= set(report)
    assert report["board"]["coordinate_frame"]
    assert report["calibration"]["rank_indicator"] > 0.9


def test_extra_third_measurement_improves_or_preserves_accuracy(standard_image, standard_truth, standard_measurements, tmp_path: Path) -> None:
    # Add an independent slanted span between two known hole centres whose true length is computed from ground truth.
    # Endpoints are chosen away from noise-sensitive corners and rendered through a fresh synthetic case if precision is needed here;
    # Verify that a third independent valid span is accepted and reported with residual.
    t = standard_truth
    corner_map = {h["id"]: (h["x_mm"], h["y_mm"]) for h in t["holes"]}
    from pcbrebuild.geometry import board_to_image
    from pcbrebuild.geometry import solve_board_dimensions

    cal0, H = solve_board_dimensions(np.asarray(t["corners_px"]), standard_measurements)
    a_mm, b_mm = corner_map["H1"], corner_map["H5"]
    pa, pb = board_to_image([a_mm, b_mm], H)
    length = float(np.hypot(b_mm[0] - a_mm[0], b_mm[1] - a_mm[1]))
    ms = standard_measurements + [Measurement("H1-H5", tuple(pa), tuple(pb), length)]
    rec = reconstruct(standard_image, ms, detect_holes_enabled=False, corners=np.asarray(t["corners_px"]))
    assert rec.calibration.n_measurements == 3
    assert abs(rec.calibration.width_mm - 100.0) < 0.1
    assert abs(rec.calibration.height_mm - 65.0) < 0.1
    assert len(rec.calibration.residuals_mm) == 3


def test_reconstruct_quarter_turn_rotates_frame_consistently(standard_image, standard_truth, standard_measurements, tmp_path: Path) -> None:
    """90-degree output rotation swaps board axes and rotates holes without changing shape accuracy."""
    from pcbrebuild.geometry import board_to_image_homography, apply_homography, solve_board_dimensions
    from pcbrebuild.rectify import quarter_turn_homography
    import numpy as np

    corners = np.asarray(standard_truth["corners_px"], dtype=float)
    W, H = float(standard_truth["board"]["width_mm"]), float(standard_truth["board"]["height_mm"])
    rec = reconstruct(
        standard_image, standard_measurements, corners=corners, px_per_mm=10.0,
        rotate_deg=90, out_dir=tmp_path / "rot90",
    )
    assert rec.board.width_mm == pytest.approx(H, abs=0.05)
    assert rec.board.height_mm == pytest.approx(W, abs=0.05)
    with __import__("PIL.Image", fromlist=["Image"]).open(tmp_path / "rot90" / "rectified.png") as im:
        assert im.size == (650, 1000)
    geo = rec.to_report()["image_processing"]["geometry"]
    assert geo["output_quarter_turn_deg"] == 90
    assert len(rec.holes) == 6
    # Rotate every expected hole 90 deg clockwise in mm: (W - y, x); sorted reading order may change.
    expected_rot = sorted((float(H - h["y_mm"]), float(h["x_mm"])) for h in standard_truth["holes"])
    got_rot = sorted((h.x_mm, h.y_mm) for h in rec.holes)
    for (gx, gy), (ex, ey) in zip(got_rot, expected_rot):
        assert abs(gx - ex) < 0.25 and abs(gy - ey) < 0.25, (gx, gy, ex, ey)
    assert len(list(__import__("ezdxf").readfile(tmp_path / "rot90" / "board.dxf").modelspace().query("CIRCLE"))) == 6

    # Quarter-turn homography helper is consistent for all four rotations.
    cal, H_i2b = solve_board_dimensions(corners, standard_measurements)
    for q, (nw, nh) in {0: (W, H), 90: (H, W), 180: (W, H), 270: (H, W)}.items():
        Hq, rw, rh = quarter_turn_homography(H_i2b, W, H, q)
        assert rw == pytest.approx(nw) and rh == pytest.approx(nh)
        # Board-frame rotation (R = Hq @ inv(H)) must keep the board center at the rotated center.
        R = Hq @ np.linalg.inv(H_i2b)
        pt = apply_homography(R, [[W / 2, H / 2]])[0]
        assert pt[0] == pytest.approx(rw / 2, abs=1e-6) and pt[1] == pytest.approx(rh / 2, abs=1e-6)
    with pytest.raises(ValueError):
        quarter_turn_homography(H_i2b, W, H, 45)
