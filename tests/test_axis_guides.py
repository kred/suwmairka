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
    project_guide,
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


def _manual_plan_view(proj: PlaneProject, image: Path, role: str, outline: list[list[float]]) -> dict:
    v = proj.add_photo(image, role=role)
    lw, lh = (55.0, 18.0)
    v.update({
        "processed": True,
        "status": "ok",
        "method": "calibrated_plan",
        "outline_mm": [list(p) for p in outline],
        "plane_image": str(image),
        "padded_plane_image": "",
        "image_px": [440, 144],
        "outline_source": "auto",
        "shared_outline": False,
        "metrics": {},
        "board": {
            "corners_px": [[0.0, 0.0], [440.0, 0.0], [440.0, 144.0], [0.0, 144.0]],
            "outline_kind": "polygon",
            "outline_mm": [list(p) for p in outline],
            "width_mm": lw,
            "height_mm": lh,
            "rectified_px_per_mm": [8.0, 8.0],
            "holes": [],
            "hole_candidates": [],
            "edge_support": [],
        },
        "features": [],
    })
    return v


def _manual_side_view(proj: PlaneProject, image: Path, role: str, lw: float, lh: float) -> dict:
    v = proj.add_photo(image, role=role)
    v.update({
        "processed": True,
        "status": "ok",
        "method": "paper_foreground",
        "outline_mm": [[0.0, 0.0], [lw, 0.0], [lw, lh], [0.0, lh]],
        "plane_image": str(image),
        "image_px": [440, 200],
        "image_size_px": [440, 200],
        "source_bbox_px": [0, 0, 440, 200],
        "plane_content_rect_px": [0, 0, 440, 200],
        "outline_source": "auto",
        "features": [],
    })
    return v


def _shared_project(tmp_path: Path) -> PlaneProject:
    proj = PlaneProject(tmp_path / "shared", width_mm=55.0, depth_mm=18.0, height_mm=12.0)
    top_img = tmp_path / "top.png"
    bot_img = tmp_path / "bottom.png"
    front_img = tmp_path / "front.png"
    right_img = tmp_path / "right.png"
    for img in (top_img, bot_img, front_img, right_img):
        Image.new("RGB", (440, 200), (40, 120, 80)).save(img)
    _manual_plan_view(proj, top_img, "top", [[2.0, 1.0], [52.0, 1.0], [52.0, 16.0], [2.0, 16.0]])
    _manual_plan_view(proj, bot_img, "bottom", [[3.0, 18.0], [53.0, 18.0], [53.0, 2.0], [3.0, 2.0]])
    _manual_side_view(proj, front_img, "front", 55.0, 12.0)
    _manual_side_view(proj, right_img, "right", 18.0, 12.0)
    for v in proj.plan_views():
        v["plan_alignment"] = "flipx"
    return proj


def test_new_guide_is_shared_to_matching_views_from_geometry(tmp_path: Path) -> None:
    proj = _shared_project(tmp_path)
    top = proj.view("V1")
    proj.set_view_guides("V1", {"X": {"p1": [5.0, 8.0], "p2": [50.0, 8.0], "length_mm": 57.0}})
    top = proj.view("V1")
    bottom = proj.view("V2")
    front = proj.view("V3")
    right = proj.view("V4")
    # X applies to top/bottom/front/back, not to left/right.
    assert "X" in bottom["guides"] and "X" in front["guides"]
    assert "X" not in (right.get("guides") or {})
    assert bottom["guides"]["X"]["length_mm"] == front["guides"]["X"]["length_mm"] == 57.0
    # Bottom receives the mirror of the top endpoints (flipx plan alignment).
    assert bottom["guides"]["X"]["p1"][0] == pytest.approx(55.0 - top["guides"]["X"]["p1"][0])
    assert bottom["guides"]["X"]["p2"][0] == pytest.approx(55.0 - top["guides"]["X"]["p2"][0])
    # Front is horizontally mirrored relative to the top view, at outline centre height.
    assert front["guides"]["X"]["p1"][0] == pytest.approx(55.0 - top["guides"]["X"]["p1"][0])
    assert front["guides"]["X"]["p2"][0] == pytest.approx(55.0 - top["guides"]["X"]["p2"][0])
    assert front["guides"]["X"]["p1"][1] == pytest.approx(6.0)
    # Shared guides calibrate the other views into the same measured scale,
    # not identity: a 57 mm guide stays 57 mm in every view that shares it.
    for other in (bottom, front):
        m = view_guide_matrix(other)
        assert m[0, 0] == pytest.approx(view_guide_matrix(top)[0, 0])
        span = abs(other["guides"]["X"]["p2"][0] - other["guides"]["X"]["p1"][0])
        assert span == pytest.approx(57.0)

    proj.set_view_guides("V1", {
        **{k: dict(g) for k, g in proj.view("V1")["guides"].items()},
        "Y": {"p1": [4.5, 1.0], "p2": [4.5, 17.0], "length_mm": 18.0},
    })
    top = proj.view("V1")
    bottom = proj.view("V2")
    front = proj.view("V3")
    right = proj.view("V4")
    assert "Y" in bottom["guides"] and "Y" in right["guides"]
    assert "Y" not in (front.get("guides") or {})
    assert bottom["guides"]["Y"]["p1"][0] == pytest.approx(55.0 - top["guides"]["Y"]["p1"][0])
    # Right wall exterior view has screen right = -Y, so physical Y maps to D - y.
    assert right["guides"]["Y"]["p1"][0] == pytest.approx(18.0 - top["guides"]["Y"]["p1"][1])
    assert right["guides"]["Y"]["p2"][0] == pytest.approx(18.0 - top["guides"]["Y"]["p2"][1])
    # Changing the physical length keeps shared views in sync.
    guides = {k: dict(g) for k, g in top["guides"].items()}
    guides["X"]["length_mm"] = 60.0
    proj.set_view_guides("V1", guides)
    assert proj.view("V2")["guides"]["X"]["length_mm"] == pytest.approx(60.0)
    assert proj.view("V3")["guides"]["X"]["length_mm"] == pytest.approx(60.0)


def test_top_bottom_shared_outline_stays_mirrored_after_guides(tmp_path: Path) -> None:
    proj = _shared_project(tmp_path)
    proj.set_view_guides("V1", {"X": {"p1": [5.0, 8.0], "p2": [50.0, 8.0], "length_mm": None}})
    top = proj.view("V1")
    bottom = proj.view("V2")
    mirrored = [[55.0 - x, y] for x, y in top["outline_mm"]]
    assert sorted(tuple(round(v, 3) for v in p) for p in bottom["outline_mm"]) == sorted(
        tuple(round(v, 3) for v in p) for p in mirrored
    )
    top_outline_before = [list(p) for p in top["outline_mm"]]
    # Editing/calibrating the bottom photo must not move the shared outline away from top.
    bottom_guides = {k: dict(g) for k, g in bottom["guides"].items()}
    bottom_guides["X"]["p1"][0] -= 0.5
    bottom_guides["X"]["p2"][0] += 0.5
    proj.set_view_guides("V2", bottom_guides)
    top = proj.view("V1")
    bottom = proj.view("V2")
    assert np.allclose(top["outline_mm"], top_outline_before, atol=1e-3)
    assert sorted(tuple(round(v, 3) for v in p) for p in bottom["outline_mm"]) == sorted(
        tuple(round(v, 3) for v in p) for p in [[55.0 - x, y] for x, y in top["outline_mm"]]
    )
    assert abs(view_guide_matrix(bottom)[0, 0] - 1.0) > 1e-3


def test_project_guide_maps_plan_and_side_axes() -> None:
    top = {"role": "top", "outline_mm": [[0, 0], [55, 0], [55, 18], [0, 18]]}
    bottom = {"role": "bottom", "outline_mm": [[55, 0], [0, 0], [0, 18], [55, 18]]}
    front = {"role": "front", "outline_mm": [[2, 1], [50, 1], [50, 11], [2, 11]]}
    guide = {"p1": [4.5, 0.0], "p2": [4.5, 18.0], "length_mm": 18.0}
    moved = project_guide(top, "top", bottom, "bottom", "Y", guide, width_mm=55, depth_mm=18, height_mm=12)
    assert moved["p1"] == pytest.approx([50.5, 0.0]) and moved["p2"] == pytest.approx([50.5, 18.0])
    moved_front = project_guide(
        {"outline_mm": [[0, 0], [55, 0], [55, 18], [0, 18]]}, "top", front, "front", "X",
        {"p1": [0.0, 3.0], "p2": [55.0, 3.0], "length_mm": None},
        width_mm=55, depth_mm=18, height_mm=12,
    )
    assert moved_front["p1"] == pytest.approx([55.0, 6.0])
    assert moved_front["p2"] == pytest.approx([0.0, 6.0])
    # Z guide shared from front -> right keeps vertical positions and uses right outline centre x.
    moved_z = project_guide(
        front, "front", {"outline_mm": [[3, 0], [15, 0], [15, 12], [3, 12]]}, "right", "Z",
        {"p1": [20.0, 10.84], "p2": [20.0, 12.0], "length_mm": None},
        width_mm=55, depth_mm=18, height_mm=12,
    )
    assert moved_z["p1"] == pytest.approx([9.0, 10.84])
    assert moved_z["p2"] == pytest.approx([9.0, 12.0])


def test_side_preview_mapping_uses_letterboxed_content_rect(tmp_path: Path) -> None:
    img = tmp_path / "side.png"
    Image.new("RGB", (440, 200), (40, 120, 80)).save(img)
    # 55x12 mm plane drawn into a 1100x240 image as a 829x240 crop centred at x=135.
    view = {
        "role": "front",
        "image_px": [1100, 240],
        "image_size_px": [1600, 1200],
        "source_bbox_px": [200, 200, 1000, 1200],
        "plane_content_rect_px": [135, 0, 965, 240],
        "plane_image": str(img),
    }
    lw, lh = 55.0, 12.0
    for pt in ([10.0, 3.0], [27.5, 6.0], [45.0, 10.0]):
        norm = plane_to_preview_norm(view, [pt], lw, lh, use_clean=False)[0]
        assert 0.0 <= norm[0] <= 1.0 and 0.0 <= norm[1] <= 1.0
        back = preview_norm_to_plane(view, [norm], lw, lh, use_clean=False)
        assert np.allclose(back, [pt], atol=1e-6)
    # The fallback recreates the same content rectangle for older project files.
    legacy = {k: v for k, v in view.items() if k != "plane_content_rect_px"}
    p = [27.5, 6.0]
    assert np.allclose(
        plane_to_preview_norm(legacy, [p], lw, lh, use_clean=False),
        plane_to_preview_norm(view, [p], lw, lh, use_clean=False),
        atol=0.01,
    )
    # Landing near the content centre maps to the middle of the source crop.
    norm = plane_to_preview_norm(view, [[27.5, 6.0]], lw, lh, use_clean=False)[0]
    assert norm[0] == pytest.approx((200 + 0.5 * 800) / 1600, abs=0.005)
    assert norm[1] == pytest.approx((200 + 0.5 * 1000) / 1200, abs=0.005)


def test_side_processing_stores_content_rect_for_preview_mapping(tmp_path: Path) -> None:
    from test_side_z import _front_side_image, _manual_top_project as _side_project

    proj, _ = _side_project(tmp_path)
    side = tmp_path / "front.png"
    _front_side_image(side)
    proj.add_photo(side, role="front")
    proj.view("V2")["role_source"] = "manual"
    proj.process_all()
    v = proj.view("V2")
    assert isinstance(v.get("plane_content_rect_px"), list) and len(v["plane_content_rect_px"]) == 4
    rect = v["plane_content_rect_px"]
    assert rect[2] > rect[0] and rect[3] > rect[1]
    # Clean/original round trips remain consistent for a point inside the crop.
    for clean in (True, False):
        pts = [[27.5, 6.0]]
        norm = plane_to_preview_norm(v, pts, 55.0, 12.0, use_clean=clean)
        assert np.allclose(preview_norm_to_plane(v, norm, 55.0, 12.0, use_clean=clean), pts, atol=0.05)


def test_guides_keep_top_bottom_holes_mirrored_and_normalize_old_projects(tmp_path: Path) -> None:
    proj = _shared_project(tmp_path)
    proj.update_plan_holes([{"id": "H1", "x_mm": 20.0, "y_mm": 9.0, "diameter_mm": 4.0, "source": "manual"}])
    proj.set_view_guides("V1", {"X": {"p1": [5.0, 8.0], "p2": [50.0, 8.0], "length_mm": None}})
    top_h = proj.view("V1")["board"]["holes"][0]
    bot_h = proj.view("V2")["board"]["holes"][0]
    assert bot_h["x_mm"] == pytest.approx(55.0 - top_h["x_mm"])
    assert bot_h["y_mm"] == pytest.approx(top_h["y_mm"])
    # Calibrating bottom must not move top's canonical hole, but bottom stays mirrored.
    top_before = dict(top_h)
    guides = {k: dict(g) for k, g in proj.view("V2")["guides"].items()}
    guides["X"]["p1"][0] -= 0.7
    guides["X"]["p2"][0] += 0.4
    proj.set_view_guides("V2", guides)
    top_h = proj.view("V1")["board"]["holes"][0]
    bot_h = proj.view("V2")["board"]["holes"][0]
    assert top_h["x_mm"] == pytest.approx(top_before["x_mm"])
    assert bot_h["x_mm"] == pytest.approx(55.0 - top_h["x_mm"])
    # Older projects with independently drifted bottom holes are repaired from
    # top, while a bottom-only hole (missing on top) is preserved and mirrored.
    proj.view("V2")["board"]["holes"] = [
        {"id": "H1", "x_mm": 4.0, "y_mm": 1.0, "diameter_mm": 4.0, "source": "manual"},
        {"id": "H9", "x_mm": 10.0, "y_mm": 3.0, "diameter_mm": 2.5, "source": "manual"},
    ]
    assert proj.normalize_plan_holes() is True
    top_ids = {h["id"]: h for h in proj.view("V1")["board"]["holes"]}
    bot_ids = {h["id"]: h for h in proj.view("V2")["board"]["holes"]}
    assert bot_ids["H1"]["x_mm"] == pytest.approx(55.0 - top_h["x_mm"])
    assert top_ids["H9"]["x_mm"] == pytest.approx(45.0) and bot_ids["H9"]["x_mm"] == pytest.approx(10.0)
    assert proj.normalize_plan_holes() is False


def test_side_view_padded_photo_and_old_project_migration(tmp_path: Path) -> None:
    from test_side_z import _front_side_image, _manual_top_project

    proj, _ = _manual_top_project(tmp_path)
    side = tmp_path / "front.png"
    _front_side_image(side)
    proj.add_photo(side, role="front")
    proj.view("V2")["role_source"] = "manual"
    proj.process_all()
    v = proj.view("V2")
    padded = Path(v.get("padded_plane_image") or "")
    assert padded.is_file()
    origin = v.get("padded_origin_mm") or []
    size = v.get("padded_size_mm") or []
    assert origin[0] < 0 and origin[1] < 0 and size[0] > 55.0 and size[1] > 12.0
    assert v["llm_origin_mm"][0] == pytest.approx(origin[0], abs=0.01)
    assert v["llm_size_mm"][0] == pytest.approx(size[0], abs=0.01)
    assert Image.open(v["llm_input"]).size == Image.open(padded).size
    # Even a strong guide scale/shift re-renders the padded frame so the whole
    # transformed outline still lies inside the padded canvas.
    proj.set_view_guides("V2", {"X": {"p1": [40.0, 6.0], "p2": [60.0, 6.0], "length_mm": 55.0}})
    v = proj.view("V2")
    origin = v["padded_origin_mm"]
    size = v["padded_size_mm"]
    xs = [p[0] for p in v["outline_mm"]]
    ys = [p[1] for p in v["outline_mm"]]
    assert origin[0] <= min(xs) and max(xs) <= origin[0] + size[0]
    assert origin[1] <= min(ys) and max(ys) <= origin[1] + size[1]
    for x, y in v["outline_mm"]:
        u, vv = plane_to_preview_norm(v, [[x, y]], 55.0, 12.0, use_clean=True)[0]
        assert 0.0 <= u <= 1.0 and 0.0 <= vv <= 1.0
    # Simulate an older project without the padded side canvas; it is rebuilt
    # from the oriented source photo + stored guide transform on demand.
    data = json.loads((proj.dir / "project.json").read_text())
    for item in data["views"]:
        if item["id"] == "V2":
            file_to_remove = proj.dir / item["padded_plane_image"]
            for key in ("padded_plane_image", "padded_origin_mm", "padded_size_mm", "padded_px_per_mm"):
                item.pop(key, None)
    file_to_remove.unlink()
    old = PlaneProject.from_dict(data, proj.dir)
    assert old.ensure_all_padded_views() is True
    migrated = old.view("V2")
    assert Path(migrated["padded_plane_image"]).is_file()
    assert migrated["padded_origin_mm"][0] < 0
    assert (migrated.get("llm_origin_mm") or [0])[0] == pytest.approx(migrated["padded_origin_mm"][0], abs=0.01)
    # Clean/original mappings round-trip after migration.
    for clean in (True, False):
        pts = [[27.5, 6.0]]
        norm = plane_to_preview_norm(migrated, pts, 55.0, 12.0, use_clean=clean)
        assert np.allclose(preview_norm_to_plane(migrated, norm, 55.0, 12.0, use_clean=clean), pts, atol=0.05)


def test_z_guide_blank_length_anchors_pcb_slab_below_board_top() -> None:
    guides = validate_guides(
        {"Z": {"p1": [50.0, 12.0], "p2": [50.0, 13.6], "length_mm": None}}, "front",
    )
    C = compute_guide_correction(
        guides, "front", width_mm=55.0, depth_mm=18.0, height_mm=12.0,
        thickness_mm=1.6, board_top_z_mm=0.0,
    )
    # A guide drawn on the slab (y=12..13.6 below the board-top line) is already calibrated.
    assert C == pytest.approx(np.eye(3))
    moved = transform_guides(guides, C)
    assert moved["Z"]["p1"][1] == pytest.approx(12.0)
    assert moved["Z"]["p2"][1] == pytest.approx(13.6)
    # A guide drawn elsewhere is moved onto the slab interval, not squeezed into the wall frame.
    off = validate_guides({"Z": {"p1": [50.0, 10.0], "p2": [50.0, 11.6], "length_mm": None}}, "front")
    C2 = compute_guide_correction(
        off, "front", width_mm=55.0, depth_mm=18.0, height_mm=12.0,
        thickness_mm=1.6, board_top_z_mm=0.0,
    )
    moved2 = transform_guides(off, C2)
    assert moved2["Z"]["p1"][1] == pytest.approx(12.0)
    assert moved2["Z"]["p2"][1] == pytest.approx(13.6)


def test_side_guide_moves_features_and_clear_restores(tmp_path: Path) -> None:
    proj = _shared_project(tmp_path)
    front = proj.view("V3")
    front["features"] = proj._retag_features(front, [{
        "id": "F1", "kind": "connector", "label": "USB", "x_mm": 10.0, "y_mm": 5.0,
        "w_mm": 10.0, "h_mm": 3.0, "height_mm": 3.0, "source": "manual", "confirmed": True,
    }])
    proj.set_view_guides("V3", {"X": {"p1": [5.0, 6.0], "p2": [50.0, 6.0], "length_mm": 55.0}})
    v = proj.view("V3")
    feat = v["features"][0]
    scale = 55.0 / 45.0
    offset = 27.5 * (1.0 - scale)
    assert feat["x_mm"] == pytest.approx(10.0 * scale + offset, abs=1e-3)
    assert feat["w_mm"] == pytest.approx(10.0 * scale, abs=1e-3)
    assert feat["y_mm"] == pytest.approx(5.0) and feat["h_mm"] == pytest.approx(3.0)
    assert feat["height_mm"] == pytest.approx(3.0)
    proj.clear_view_guides("V3")
    cleared = proj.view("V3")
    feat = cleared["features"][0]
    assert feat["x_mm"] == pytest.approx(10.0, abs=1e-3)
    assert feat["w_mm"] == pytest.approx(10.0, abs=1e-3)


def test_cross_view_projection_uses_each_views_calibrated_frame(tmp_path: Path) -> None:
    proj = _shared_project(tmp_path)
    top = proj.view("V1")
    top["features"] = proj._retag_features(top, [{
        "id": "F1", "kind": "connector", "label": "USB-A", "x_mm": 10.0, "y_mm": 0.0,
        "w_mm": 10.0, "h_mm": 4.0, "height_mm": 3.0, "source": "cv",
    }])
    proj.set_view_guides("V1", {"X": {"p1": [0.0, 8.0], "p2": [40.0, 8.0], "length_mm": 57.0}})
    top = proj.view("V1")
    front = proj.view("V3")
    # Give the front view its own independent calibration (different scale and offset).
    front["guide_transform"] = [[0.9, 0.0, 2.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    proj.project_cutouts()
    cut = next(f for f in proj.view("V3")["features"] if f.get("source") == "projected")
    top_feat = top["features"][0]
    sx_top, tx_top, _, _ = view_guide_matrix(top)[0, 0], view_guide_matrix(top)[0, 2], 0, 0
    raw_x0 = (top_feat["x_mm"] - tx_top) / sx_top
    raw_x1 = (top_feat["x_mm"] + top_feat["w_mm"] - tx_top) / sx_top
    # Front is horizontally mirrored in the raw nominal plane, then calibrated.
    q0 = 0.9 * (55.0 - raw_x1) + 2.0
    q1 = 0.9 * (55.0 - raw_x0) + 2.0
    assert cut["x_mm"] == pytest.approx(q0, abs=1e-2)
    assert cut["w_mm"] == pytest.approx(q1 - q0, abs=1e-2)
    assert cut["y_mm"] == pytest.approx(12.0 - 3.0)


def test_offcenter_shared_guide_propagates_same_calibration_without_mirror_drift(tmp_path: Path) -> None:
    proj = _shared_project(tmp_path)
    proj.set_view_guides("V1", {"X": {"p1": [0.0, 8.0], "p2": [40.0, 8.0], "length_mm": 57.0}})
    top = proj.view("V1")
    front = proj.view("V3")
    mt = view_guide_matrix(top)
    mf = view_guide_matrix(front)
    assert mf[0, 0] == pytest.approx(mt[0, 0])
    assert mf[0, 2] != pytest.approx(mt[0, 2])  # mirrored midpoint around the 55 mm board
    assert abs(front["guides"]["X"]["p2"][0] - front["guides"]["X"]["p1"][0]) == pytest.approx(57.0)
    # Raw guide endpoints in the front view map back onto the mirrored top endpoints.
    raw_front = (front["guides"]["X"]["p1"][0] - mf[0, 2]) / mf[0, 0]
    raw_top = (top["guides"]["X"]["p1"][0] - mt[0, 2]) / mt[0, 0]
    assert raw_front == pytest.approx(55.0 - raw_top)
