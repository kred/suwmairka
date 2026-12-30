from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from suwmairka.axis_guides import (
    compute_guide_correction,
    plane_to_preview_norm,
    preview_norm_to_plane,
    transform_guides,
    validate_guides,
    view_guide_matrix,
)
from suwmairka.plane_project import PlaneProject


def _manual_top_project(tmp_path: Path) -> tuple[PlaneProject, dict]:
    proj = PlaneProject(tmp_path / "p", width_mm=55.0, depth_mm=18.0, height_mm=12.0)
    img = tmp_path / "top.png"
    Image.new("RGB", (440, 144), (40, 120, 80)).save(img)
    top = proj.add_photo(img, role="top")
    rect = [[2.0, 0.0], [52.0, 0.0], [52.0, 18.0], [2.0, 18.0]]
    top.update({
        "processed": True,
        "status": "ok",
        "method": "calibrated_plan",
        "outline_mm": rect,
        "plane_image": str(img),
        "image_px": [440, 144],
        "outline_source": "auto",
        "shared_outline": False,
        "metrics": {},
        "board": {
            "corners_px": [[0.0, 0.0], [440.0, 0.0], [440.0, 144.0], [0.0, 144.0]],
            "outline_kind": "polygon",
            "outline_mm": rect,
            "width_mm": 55.0,
            "height_mm": 18.0,
            "rectified_px_per_mm": [8.0, 8.0],
            "holes": [{"id": "H1", "x_mm": 20.0, "y_mm": 9.0, "diameter_mm": 4.0}],
            "hole_candidates": [],
            "edge_support": [],
        },
        "llm_origin_mm": [-20.0, -20.0],
        "llm_size_mm": [95.0, 58.0],
    })
    top["features"] = proj._retag_features(top, [
        {"kind": "connector", "label": "USB", "x_mm": 10.0, "y_mm": 0.0, "w_mm": 10.0, "h_mm": 4.0, "height_mm": 3.0, "source": "cv"},
    ])
    return proj, top


def test_guide_correction_maps_default_axis_to_frame_and_custom_length_around_midpoint() -> None:
    guides = validate_guides({"X": {"p1": [2.0, 9.0], "p2": [52.0, 9.0], "length_mm": None}}, "top")
    C = compute_guide_correction(guides, "top", width_mm=55, depth_mm=18, height_mm=12, thickness_mm=1.6)
    assert C[0, 0] == pytest.approx(1.1)
    assert C[0, 2] == pytest.approx(-2.2)
    assert C[1, 1] == pytest.approx(1.0) and C[1, 2] == pytest.approx(0.0)
    moved = transform_guides(guides, C)
    assert moved["X"]["p1"][0] == pytest.approx(0.0)
    assert moved["X"]["p2"][0] == pytest.approx(55.0)

    measured = validate_guides({"X": {"p1": [5.0, 9.0], "p2": [25.0, 9.0], "length_mm": 10.0}}, "top")
    C2 = compute_guide_correction(measured, "top", width_mm=55, depth_mm=18, height_mm=12, thickness_mm=1.6)
    moved2 = transform_guides(measured, C2)
    assert moved2["X"]["p1"][0] == pytest.approx(10.0)
    assert moved2["X"]["p2"][0] == pytest.approx(20.0)
    assert moved2["X"]["length_mm"] == 10.0


def test_guide_validation_rejects_short_or_non_positive_inputs() -> None:
    with pytest.raises(ValueError):
        validate_guides({"X": {"p1": [1, 1], "p2": [1, 2]}}, "top")
    with pytest.raises(ValueError):
        validate_guides({"X": {"p1": [1, 1], "p2": [5, 1], "length_mm": 0}}, "top")
    with pytest.raises(ValueError):
        validate_guides({"X": {"p1": [1, 1], "p2": [5, 1]}}, "unknown")
    # Z is disabled on a plan view and ignored.
    assert validate_guides({"Z": {"p1": [0, 0], "p2": [0, 5]}}, "top") == {}


def test_set_view_guides_aligns_plan_geometry_and_can_be_cleared(tmp_path: Path) -> None:
    proj, top = _manual_top_project(tmp_path)
    v = proj.set_view_guides("V1", {"X": {"p1": [2.0, 9.0], "p2": [52.0, 9.0], "length_mm": None}})
    assert v["outline_measurements"]["width_mm"] == pytest.approx(55.0)
    assert v["outline_measurements"]["x_min_mm"] == pytest.approx(0.0)
    assert v["outline_measurements"]["x_max_mm"] == pytest.approx(55.0)
    feat = v["features"][0]
    assert feat["x_mm"] == pytest.approx(8.8) and feat["w_mm"] == pytest.approx(11.0)
    hole = v["board"]["holes"][0]
    assert hole["x_mm"] == pytest.approx(19.8) and hole["diameter_mm"] == pytest.approx(4.0 * math.sqrt(1.1), rel=1e-3)
    assert v["guides"]["X"]["p1"][0] == pytest.approx(0.0)
    assert view_guide_matrix(v)[0, 0] == pytest.approx(1.1)
    # Reload keeps guides and calibration.
    reloaded = PlaneProject.from_dict(json.loads((tmp_path / "p" / "project.json").read_text()), tmp_path / "p")
    rv = reloaded.view("V1")
    assert view_guide_matrix(rv)[0, 0] == pytest.approx(1.1)
    assert rv["guides"]["X"]["p2"][0] == pytest.approx(55.0)
    # Clearing restores the raw outline and feature coordinates.
    cleared = proj.clear_view_guides("V1")
    assert cleared["guides"] == {}
    assert view_guide_matrix(cleared) == pytest.approx(np.eye(3))
    assert cleared["outline_measurements"]["x_min_mm"] == pytest.approx(2.0)
    assert cleared["outline_measurements"]["x_max_mm"] == pytest.approx(52.0)
    assert cleared["features"][0]["x_mm"] == pytest.approx(10.0)


def test_guide_custom_length_updates_after_application(tmp_path: Path) -> None:
    proj, _top = _manual_top_project(tmp_path)
    v = proj.set_view_guides("V1", {"X": {"p1": [5.0, 9.0], "p2": [25.0, 9.0], "length_mm": 10.0}})
    assert v["guides"]["X"]["p1"][0] == pytest.approx(10.0)
    assert v["guides"]["X"]["p2"][0] == pytest.approx(20.0)
    assert view_guide_matrix(v)[0, 0] == pytest.approx(0.5)
    # Changing the measurement scales the already-applied guide and keeps its midpoint.
    g = v["guides"]["X"]
    v2 = proj.set_view_guides("V1", {"X": {"p1": g["p1"], "p2": g["p2"], "length_mm": 20.0}})
    assert v2["guides"]["X"]["p2"][0] - v2["guides"]["X"]["p1"][0] == pytest.approx(20.0)
    assert (v2["guides"]["X"]["p1"][0] + v2["guides"]["X"]["p2"][0]) / 2.0 == pytest.approx(15.0)


def test_side_z_guide_scales_heights_and_preview_round_trip(tmp_path: Path) -> None:
    from test_side_z import _front_side_image, _manual_top_project as _side_project

    proj, _ = _side_project(tmp_path)
    side = tmp_path / "front.png"
    _front_side_image(side)
    proj.add_photo(side, role="front")
    proj.view("V2")["role_source"] = "manual"
    proj.process_all()
    v = proj.view("V2")
    base_parts = {p["label"]: p["height_mm"] for p in proj.joint_parts() if p["kind"] == "connector"}
    # Place a Z guide in the lower part of the wall and verify the vertical correction propagates to measured heights.
    proj.set_view_guides("V2", {"Z": {"p1": [50.0, 17.0], "p2": [50.0, 19.0], "length_mm": None}})
    v = proj.view("V2")
    guide_scale = v["side_analysis"]["guide_scale"][1]
    assert guide_scale > 0.5
    new_parts = {p["label"]: p["height_mm"] for p in proj.joint_parts() if p["kind"] == "connector"}
    for label, base in base_parts.items():
        assert new_parts[label] == pytest.approx(min(float(proj.height_mm), base * guide_scale), rel=0.05, abs=0.05)

    lw, lh = 100.0, 20.0
    for clean in (True, False):
        pts = [[10.0, 5.0], [80.0, 15.0]]
        norm = plane_to_preview_norm(v, pts, lw, lh, use_clean=clean)
        back = preview_norm_to_plane(v, norm, lw, lh, use_clean=clean)
        assert np.allclose(back, pts, atol=0.2)


def test_plan_preview_mapping_round_trips_cleaned_and_original(tmp_path: Path) -> None:
    _proj, top = _manual_top_project(tmp_path)
    for clean in (True, False):
        pts = [[2.0, 1.0], [51.0, 17.0]]
        norm = plane_to_preview_norm(top, pts, 55.0, 18.0, use_clean=clean)
        back = preview_norm_to_plane(top, norm, 55.0, 18.0, use_clean=clean)
        assert np.allclose(back, pts, atol=0.05)
