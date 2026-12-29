from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pcbrebuild.geometry import order_quad, solve_board_dimensions
from pcbrebuild.imaging import (
    edge_map_rgb,
    enhance_board_image,
    geometric_correction_info,
    measure_rectangularity,
    render_analysis_sheet,
)
from pcbrebuild.models import Measurement
from pcbrebuild.pipeline import load_image_rgb, reconstruct
from pcbrebuild.rectify import rectify_image

ROOT = Path(__file__).resolve().parents[1]


def _rectified(standard_image, standard_truth, standard_measurements):
    corners = order_quad(standard_truth["corners_px"])
    cal, H = solve_board_dimensions(corners, standard_measurements)
    return rectify_image(standard_image, H, cal.width_mm, cal.height_mm, px_per_mm=10.0), cal


def test_enhance_board_image_improves_contrast_and_sharpness(standard_image, standard_truth, standard_measurements) -> None:
    rect, _ = _rectified(standard_image, standard_truth, standard_measurements)
    raw = rect.image_rgb
    enhanced, info = enhance_board_image(raw)
    assert enhanced.shape == raw.shape and enhanced.dtype == np.uint8
    assert not np.array_equal(enhanced, raw)
    assert info["sharpness_laplacian_after"] > info["sharpness_laplacian_before"] * 1.5
    assert info["luma_std_after"] > info["luma_std_before"]
    assert abs(info["luma_mean_after"] - info["luma_mean_before"]) < 40.0
    assert info["clipped_fraction_after"] < 0.10
    assert all(0.85 <= g <= 1.20 for g in info["white_balance_gains"])
    assert info["clahe_clip"] == 2.0 and info["unsharp"]["percent"] == 110


def test_edge_map_and_rectangularity_on_rectified_synthetic_board(standard_image, standard_truth, standard_measurements) -> None:
    rect, _ = _rectified(standard_image, standard_truth, standard_measurements)
    enhanced, _ = enhance_board_image(rect.image_rgb)
    edges, info = edge_map_rgb(enhanced)
    assert edges.shape == enhanced.shape and edges.dtype == np.uint8
    assert 0.005 <= info["edge_density"] <= 0.6
    assert info["edge_pixels"] > 1000
    assert info["method"] == "canny_luma_plus_saturation"
    rectangularity = measure_rectangularity(edges)
    assert rectangularity["line_count"] >= 4
    assert rectangularity["skew_deg"] is not None
    assert abs(rectangularity["skew_deg"]) < 1.0, rectangularity
    assert rectangularity["aligned_fraction_within_1deg"] >= 0.5, rectangularity
    # Blank image is handled safely.
    blank = np.zeros((120, 180, 3), dtype=np.uint8)
    _, blank_info = edge_map_rgb(blank)
    assert blank_info["edge_pixels"] == 0
    assert measure_rectangularity(np.zeros((120, 180, 3), dtype=np.uint8))["skew_deg"] is None


def test_analysis_sheet_contains_labelled_panels(tmp_path: Path) -> None:
    raw = np.full((120, 320, 3), 90, dtype=np.uint8)
    enhanced = np.full((120, 320, 3), 140, dtype=np.uint8)
    edges = np.zeros((120, 320, 3), dtype=np.uint8)
    edges[40:80, 80:240] = 255
    out = tmp_path / "analysis_sheet.jpg"
    sheet = render_analysis_sheet([("raw", raw), ("enhanced", enhanced), ("edges", edges)], out, target_width=640)
    assert out.is_file()
    assert sheet.width == 640
    # 3 labelled panels (30 px each) + 3 scaled images (240 px each) + padding.
    assert sheet.height == 8 + 3 * (30 + 240 + 8)
    with Image.open(out) as im:
        assert im.size == (640, sheet.height)


def test_geometric_correction_info_reports_rotation_and_rectification(standard_truth) -> None:
    corners = np.asarray(standard_truth["corners_px"], dtype=float)
    info = geometric_correction_info(corners, (1000, 650), (10.0, 10.0))
    assert info["exif_orientation_normalized"] is True
    assert info["geometry_correction"] == "homography_perspective_rectify"
    assert info["rotation_corrected"] is True
    assert abs(info["source_rotation_applied_deg"]) > 1.0
    assert abs(info["source_rotation_applied_deg"]) <= 45.0
    assert info["source_perspective_ratio"] > 1.0
    assert info["rectified_size_px"] == [1000, 650]
    assert info["rectified_px_per_mm"] == [10.0, 10.0]


def test_pipeline_writes_image_preparation_artifacts_and_report(standard_image, standard_measurements, tmp_path: Path) -> None:
    out = tmp_path / "out"
    rec = reconstruct(standard_image, standard_measurements, out_dir=out)
    for name in ("rectified.png", "rectified_enhanced.png", "rectified_edges.png", "analysis_sheet.jpg"):
        assert (out / name).is_file(), name
    raw = np.asarray(Image.open(out / "rectified.png").convert("RGB"), dtype=np.uint8)
    enhanced = np.asarray(Image.open(out / "rectified_enhanced.png").convert("RGB"), dtype=np.uint8)
    assert raw.shape == enhanced.shape and not np.array_equal(raw, enhanced)
    with Image.open(out / "analysis_sheet.jpg") as sheet:
        assert sheet.width == 1400 and sheet.height > 3 * sheet.width * 0.55
    report = rec.to_report()
    proc = report["image_processing"]
    assert proc["geometry"]["geometry_correction"] == "homography_perspective_rectify"
    assert proc["geometry"]["rotation_corrected"] is True
    assert proc["enhancement"]["sharpness_laplacian_after"] > proc["enhancement"]["sharpness_laplacian_before"]
    assert proc["edges"]["edge_pixels"] > 1000
    assert proc["rectangularity"]["skew_deg"] is not None
    assert abs(proc["rectangularity"]["skew_deg"]) < 1.0
    # Saved report matches the API/report payload.
    saved = json.loads((out / "report.json").read_text())
    assert saved["image_processing"] == proc


def test_real_photo_image_preparation_and_geometry_diagnostics(tmp_path: Path) -> None:
    ann = json.loads((ROOT / "fixtures/real/annotations.json").read_text())["pcb_manual"]
    image = load_image_rgb(ROOT / "fixtures/real/IMG_20261225_104626330_HDR.jpg")
    ms = [Measurement(m["label"], tuple(m["p1"]), tuple(m["p2"]), float(m["length_mm"])) for m in ann["measurements"]]
    out = tmp_path / "real"
    rec = reconstruct(image, ms, corners=np.asarray(ann["corners_px"], dtype=float), px_per_mm=10.0, out_dir=out)
    proc = rec.to_report()["image_processing"]
    # The photo's board is tilted ~ -13 deg in the source and straightened by the homography.
    assert -25.0 <= proc["geometry"]["source_rotation_applied_deg"] <= -5.0
    assert proc["geometry"]["source_perspective_ratio"] < 1.3
    # Rectified board residual skew on long edges stays sub-degree.
    assert proc["rectangularity"]["skew_deg"] is not None
    assert abs(proc["rectangularity"]["skew_deg"]) < 1.5, proc["rectangularity"]
    assert proc["enhancement"]["sharpness_laplacian_after"] > proc["enhancement"]["sharpness_laplacian_before"]
    assert proc["edges"]["edge_pixels"] > 1000
    for name in ("rectified_enhanced.png", "rectified_edges.png", "analysis_sheet.jpg", "preview_rectified.png"):
        assert (out / name).is_file(), name


def test_geometric_info_reports_side_angles_and_quarter_turn(standard_truth) -> None:
    corners = np.asarray(standard_truth["corners_px"], dtype=float)
    info = geometric_correction_info(corners, (1000, 650), (10.0, 10.0), rotate_deg=90)
    assert set(info["side_angles_deg"]) == {"top", "right", "bottom", "left"}
    assert info["source_axis_spread_deg"] >= 0.0
    assert info["output_quarter_turn_deg"] == 90
    assert info["axes_orthogonal_after_rectification"] is True
    assert "90 deg clockwise" in info["straightening_method"]


def test_measure_rectangularity_is_canonical_at_different_ppm(standard_image, standard_truth, standard_measurements) -> None:
    corners = order_quad(standard_truth["corners_px"])
    cal, H = solve_board_dimensions(corners, standard_measurements)
    values = []
    for ppm in (10.0, 20.0):
        rect = rectify_image(standard_image, H, cal.width_mm, cal.height_mm, px_per_mm=ppm)
        enhanced, _ = enhance_board_image(rect.image_rgb)
        edges, _ = edge_map_rgb(enhanced)
        values.append(measure_rectangularity(edges))
    assert values[0]["line_count"] >= 4 and values[1]["line_count"] >= 4
    assert abs(values[0]["skew_deg"]) < 1.0 and abs(values[1]["skew_deg"]) < 1.0
    assert abs(values[0]["skew_deg"] - values[1]["skew_deg"]) < 0.5


def test_straightening_proof_and_hole_candidate_sheet_artifacts(tmp_path: Path, standard_image, standard_truth, standard_measurements) -> None:
    from pcbrebuild.imaging import render_hole_candidate_sheet, render_straightening_proof

    corners = order_quad(standard_truth["corners_px"])
    cal, H = solve_board_dimensions(corners, standard_measurements)
    rect = rectify_image(standard_image, H, cal.width_mm, cal.height_mm, px_per_mm=10.0)
    geo = geometric_correction_info(corners, (rect.image_rgb.shape[1], rect.image_rgb.shape[0]), (rect.scale_x, rect.scale_y))
    proof = render_straightening_proof(
        standard_image, corners, rect.image_rgb, geo,
        {"skew_deg": 0.083, "aligned_fraction_within_1deg": 1.0},
        cal.width_mm, cal.height_mm, tmp_path / "proof.jpg",
    )
    assert (tmp_path / "proof.jpg").is_file() and proof.width == 1680
    sheet = render_hole_candidate_sheet(
        rect.image_rgb, rect.scale_x, rect.scale_y,
        [{"id": "H1", "x_mm": 5.24, "y_mm": 5.24, "diameter_mm": 3.2, "confidence": 1.0, "accepted": True,
          "corner_distance_mm": 7.4, "evidence": {"ring_contrast": 250.0, "centre_search_used": True}},
         {"id": "H2", "x_mm": 94.8, "y_mm": 5.24, "diameter_mm": 3.2, "confidence": 1.0, "accepted": False,
          "corner_distance_mm": 8.0, "evidence": {"ring_contrast": 80.0}}],
        tmp_path / "candidates.jpg", cols=2,
    )
    assert (tmp_path / "candidates.jpg").is_file() and sheet.width == 480
