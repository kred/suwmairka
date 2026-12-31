"""Regression tests for the per-view 3D wall transform map and front X mirroring."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from suwmairka.axis_guides import project_guide
from suwmairka.plane_project import (
    PlaneProject,
    export_project_obj,
    side_orientation_delta,
    wall_u_interval,
    wall_u_to_world_axis,
)


def _blank(path: Path, size: tuple[int, int] = (440, 144), color=(230, 230, 225)) -> Path:
    Image.new("RGB", size, color).save(path)
    return path


def _front_photo(path: Path, *, u0: float, u1: float, W: float = 100.0) -> Path:
    scale = 10.0
    x0 = 100
    slab_y = 260.0
    im = Image.new("RGB", (int(1200), 360), (238, 236, 232))
    dr = ImageDraw.Draw(im)
    dr.rectangle([x0, int(slab_y), int(x0 + W * scale), int(slab_y + 1.6 * scale) - 1], fill=(45, 95, 70))
    dr.rectangle([
        int(x0 + u0 * scale), int(slab_y - 4 * scale),
        int(x0 + u1 * scale), int(slab_y),
    ], fill=(70, 120, 195))
    im.save(path)
    return path


def _manual_top(
    tmp_path: Path,
    *,
    W: float = 100.0,
    D: float = 65.0,
    H: float = 20.0,
    features: list[dict] | None = None,
) -> tuple[PlaneProject, dict, Path]:
    img = _blank(tmp_path / "top.png", (1000, 650), (40, 120, 80))
    proj = PlaneProject(tmp_path / "proj", width_mm=W, depth_mm=D, height_mm=H)
    proj.add_photo(img, role="top")
    top = proj.view("V1")
    rect = [[0.0, 0.0], [W, 0.0], [W, D], [0.0, D]]
    top.update({
        "processed": True, "status": "ok", "method": "calibrated_plan",
        "outline_mm": rect, "plane_image": str(img), "image_px": [1000, 650],
        "outline_source": "auto", "shared_outline": False, "metrics": {},
        "plan_alignment": "same",
        "board": {
            "outline_kind": "polygon", "outline_mm": rect,
            "width_mm": W, "height_mm": D, "rectified_px_per_mm": [10.0, 10.0],
            "holes": [], "hole_candidates": [], "edge_support": [],
        },
    })
    top["features"] = proj._retag_features(top, features or [
        {"kind": "connector", "label": "USB-C", "x_mm": 10.0, "y_mm": 0.0,
         "w_mm": 20.0, "h_mm": 5.0, "height_mm": 6.0, "source": "cv"},
    ])
    return proj, top, img


def _add_processed_front(tmp_path: Path, proj: PlaneProject, *, u0: float, u1: float) -> dict:
    photo = _front_photo(tmp_path / f"front_{u0}_{u1}.png", u0=u0, u1=u1)
    v = proj.add_photo(photo, role="front")
    v.update({
        "processed": True,
        "outline_mm": [[0.0, 0.0], [proj.width_mm, 0.0], [proj.width_mm, proj.height_mm], [0.0, proj.height_mm]],
        "plane_image": str(photo),
        "image_px": [1200, 360],
        "image_size_px": [1200, 360],
        "source_bbox_px": [100, 150, 1100, 280],
        "plane_content_rect_px": [0, 0, 1200, 360],
        "method": "paper_foreground",
        "status": "ok",
        "features": [],
        "role_source": "manual",
        "orientation_source": "manual",
    })
    return v


def test_wall_u_interval_and_reverse_match_physical_exterior_views() -> None:
    W, D = 55.0, 18.0
    box = {"x_mm": 10.0, "y_mm": 8.0, "w_mm": 12.0, "h_mm": 5.0}
    expected = {
        ("front", False): (33.0, 45.0),
        ("front", True): (10.0, 22.0),
        ("back", False): (10.0, 22.0),
        ("back", True): (33.0, 45.0),
        ("right", False): (5.0, 10.0),
        ("right", True): (8.0, 13.0),
        ("left", False): (8.0, 13.0),
        ("left", True): (5.0, 10.0),
    }
    for (role, flipped), (exp0, exp1) in expected.items():
        u0, u1, lw = wall_u_interval(
            role, W, D, box["x_mm"], box["y_mm"], box["w_mm"], box["h_mm"], flipped=flipped,
        )
        assert (u0, u1) == pytest.approx((exp0, exp1))
        assert lw == pytest.approx(W if role in ("front", "back") else D)
        axis0, length = wall_u_to_world_axis(role, W, D, u0, u1 - u0, flipped=flipped)
        if role in ("front", "back"):
            assert axis0 == pytest.approx(box["x_mm"]) and length == pytest.approx(box["w_mm"])
        else:
            assert axis0 == pytest.approx(box["y_mm"]) and length == pytest.approx(box["h_mm"])


def test_side_projection_round_trip_all_walls_flags_and_guides(tmp_path: Path) -> None:
    proj, _top, _img = _manual_top(tmp_path)
    W, D = proj.width_mm, proj.depth_mm
    box = {"x_mm": 12.0, "y_mm": 9.0, "w_mm": 11.0, "h_mm": 6.0}
    for role in ("front", "back", "left", "right"):
        for flipped in (False, True):
            view = {
                "role": role,
                "wall_u_flipped": flipped,
                "guide_transform": [[1.15, 0.0, -2.5], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            }
            mapped = proj._side_box_for_world(
                view, box, height_mm=4.0, side="top",
            )
            x0, y0, w, d = proj._side_feature_to_world_axis(view, mapped, box)
            if role in ("front", "back"):
                assert x0 == pytest.approx(box["x_mm"], abs=1e-3)
                assert w == pytest.approx(box["w_mm"], abs=1e-3)
            else:
                assert y0 == pytest.approx(box["y_mm"], abs=1e-3)
                assert d == pytest.approx(box["h_mm"], abs=1e-3)


def test_analyze_side_views_wall_u_flipped_hysteresis_and_no_evidence_preserve(tmp_path: Path) -> None:
    proj, top, _ = _manual_top(tmp_path)
    proj.view("V1")["features"] = proj._retag_features(proj.view("V1"), [
        {"kind": "connector", "label": "USB-C", "x_mm": 10.0, "y_mm": 0.0,
         "w_mm": 20.0, "h_mm": 5.0, "height_mm": 6.0, "source": "cv"},
        {"kind": "connector", "label": "USB-A", "x_mm": 60.0, "y_mm": 0.0,
         "w_mm": 10.0, "h_mm": 4.0, "height_mm": 3.0, "source": "cv"},
    ])
    front = proj.add_photo(_front_photo(tmp_path / "front.png", u0=10.0, u1=30.0), role="front")
    front["role_source"] = "manual"
    proj.process_view(front["id"], force=True)
    front["wall_u_flipped"] = False
    orig_score = proj._score_side_role
    try:
        # Near-tie favouring the mirrored profile must not flip an existing flag.
        scores = iter([(1.089, []), (1.088, [])])
        proj._score_side_role = lambda *a, **k: next(scores)  # type: ignore[assignment]
        proj.analyze_side_views()
        assert front["wall_u_flipped"] is False
        # Clear winner in the mirrored direction does flip it.
        scores = iter([(0.5, []), (1.4, [])])
        proj.analyze_side_views()
        assert front["wall_u_flipped"] is True
        # No evidence (no connectors) preserves the existing orientation.
        proj.view("V1")["features"] = []
        scores = iter([(-1.0, []), (-1.0, [])])
        proj.analyze_side_views()
        assert front["wall_u_flipped"] is True
    finally:
        proj._score_side_role = orig_score  # type: ignore[assignment]


def test_non_connector_wall_part_detects_mirrored_side_photo(tmp_path: Path) -> None:
    proj, top, _ = _manual_top(tmp_path, features=[
        {"kind": "component", "label": "Button", "x_mm": 10.0, "y_mm": 0.0,
         "w_mm": 20.0, "h_mm": 5.0, "height_mm": 4.0, "source": "cv"},
    ])
    proj.part_walls[f"{top['id']}:{top['features'][0]['id']}"] = "front"
    front = _add_processed_front(tmp_path, proj, u0=10.0, u1=30.0)
    proj.analyze_side_views()
    proj.project_cutouts()
    assert front["wall_u_flipped"] is True
    cut = next(f for f in front["features"] if f["source"] == "projected")
    assert float(cut["x_mm"]) == pytest.approx(10.0, abs=2.0)


def test_confirmed_projected_cutout_refreshes_on_wall_map_change_only(tmp_path: Path) -> None:
    proj, _top, _ = _manual_top(tmp_path)
    front = _add_processed_front(tmp_path, proj, u0=70.0, u1=90.0)
    front["wall_u_flipped"] = False
    proj.project_cutouts()
    cut = next(f for f in front["features"] if f["source"] == "projected")
    cut["confirmed"] = True
    assert float(cut["x_mm"]) == pytest.approx(70.0)
    # Changing the wall map regenerates the confirmed cutout to the new side.
    front["wall_u_flipped"] = True
    proj.project_cutouts()
    cut2 = next(f for f in front["features"] if f["source"] == "projected")
    assert float(cut2["x_mm"]) == pytest.approx(10.0, abs=2.0)


def test_orientation_change_remaps_and_unlocks_locked_cutout(tmp_path: Path) -> None:
    proj, _top, _ = _manual_top(tmp_path)
    photo = _front_photo(tmp_path / "front_c.png", u0=70.0, u1=90.0)
    front = proj.add_photo(photo, role="front")
    front.update({
        "rotation_deg": 0, "flip_h": False, "role_source": "manual", "orientation_source": "manual",
    })
    proj.process_view(front["id"], force=True)
    proj.analyze_side_views()
    proj.project_cutouts()
    cut = next(f for f in front["features"] if f["source"] == "projected")
    assert float(cut["x_mm"]) == pytest.approx(70.0, abs=2.0)
    cut["confirmed"] = True
    cut["geometry_locked"] = True
    assert side_orientation_delta(0, False, 0, True) == (True, False)
    assert side_orientation_delta(270, True, 270, False) == (False, True)
    proj.set_transform(front["id"], flip_h=True)
    front = proj.view(front["id"])
    assert front["wall_u_flipped"] is True
    moved = next(f for f in front["features"] if f["source"] == "projected")
    assert float(moved["x_mm"]) == pytest.approx(10.0, abs=2.0)
    assert not moved.get("geometry_locked")


def test_assign_side_to_plan_uses_wall_u_flipped_guides_and_plan_guides(tmp_path: Path) -> None:
    proj, top, _ = _manual_top(tmp_path, features=[])
    top["guide_transform"] = [[2.0, 0.0, 5.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    front = _add_processed_front(tmp_path, proj, u0=10.0, u1=30.0)
    front["wall_u_flipped"] = True
    front["guide_transform"] = [[1.2, 0.0, 3.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    # Local calibrated q=15..27 -> raw u=10..20. Front flipped -> top-world x=10..20.
    # Top guide q=2r+5 -> top local x=25..45.
    front["features"] = proj._retag_features(front, [
        {"id": "F1", "kind": "connector", "label": "Button",
         "x_mm": 15.0, "y_mm": 7.0, "w_mm": 12.0, "h_mm": 4.0, "height_mm": 4.0,
         "source": "manual", "confirmed": True, "wall": "front"},
    ])
    res = proj.assign_part_to_view([f"{front['id']}:F1"], top["id"])
    feat = res["feature"]
    assert float(feat["x_mm"]) == pytest.approx(25.0, abs=1e-3)
    assert float(feat["w_mm"]) == pytest.approx(20.0, abs=1e-3)


def test_assign_plan_to_plan_respects_plan_guides(tmp_path: Path) -> None:
    proj, top, img = _manual_top(tmp_path, features=[
        {"id": "C1", "kind": "connector", "label": "USB-C",
         "x_mm": 25.0, "y_mm": 0.0, "w_mm": 20.0, "h_mm": 5.0,
         "height_mm": 3.0, "source": "cv"},
    ])
    bottom = proj.add_photo(img, role="bottom")
    rect = [[0.0, 0.0], [100.0, 0.0], [100.0, 65.0], [0.0, 65.0]]
    bottom.update({
        "processed": True, "outline_mm": rect, "plane_image": str(img),
        "image_px": [1000, 650], "features": [], "plan_alignment": "same",
    })
    # Top guide q_x = 2*r + 5: local q 25..45 corresponds raw 10..20.
    top["guide_transform"] = [[2.0, 0.0, 5.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    res = proj.assign_part_to_view([f"{top['id']}:C1"], bottom["id"])
    feat = res["feature"]
    assert float(feat["x_mm"]) == pytest.approx(10.0, abs=1e-3)
    assert float(feat["w_mm"]) == pytest.approx(10.0, abs=1e-3)


def test_project_guide_uses_wall_u_flipped_for_front(tmp_path: Path) -> None:
    proj, top, _ = _manual_top(tmp_path)
    front = _add_processed_front(tmp_path, proj, u0=70.0, u1=90.0)
    guide = {"p1": [5.0, 10.0], "p2": [50.0, 10.0], "length_mm": 45.0}
    nominal = project_guide(
        top, "top", front, "front", "X", guide,
        width_mm=proj.width_mm, depth_mm=proj.depth_mm, height_mm=proj.height_mm,
        plan_mode="same", top_exists=True,
    )
    front["wall_u_flipped"] = True
    flipped = project_guide(
        top, "top", front, "front", "X", guide,
        width_mm=proj.width_mm, depth_mm=proj.depth_mm, height_mm=proj.height_mm,
        plan_mode="same", top_exists=True,
    )
    assert nominal["p1"][0] == pytest.approx(95.0)
    assert nominal["p2"][0] == pytest.approx(50.0)
    assert flipped["p1"][0] == pytest.approx(5.0)
    assert flipped["p2"][0] == pytest.approx(50.0)


def test_migrate_side_mapping_heals_stale_mirrored_locked_front_cutout(tmp_path: Path) -> None:
    proj, top, _ = _manual_top(tmp_path)
    front = _add_processed_front(tmp_path, proj, u0=70.0, u1=90.0)
    front["wall_u_flipped"] = False
    front["side_geometry_version"] = 2
    front["side_mapping_version"] = 1
    top_key = f"{top['id']}:{top['features'][0]['id']}"
    front["features"] = proj._retag_features(front, [
        {"id": "F1", "kind": "connector", "label": "Stale mirrored",
         "x_mm": 10.0, "y_mm": 7.0, "w_mm": 20.0, "h_mm": 6.0, "height_mm": 6.0,
         "source": "projected", "confirmed": True, "geometry_locked": True,
         "wall": "front", "projected_from": top_key, "source_part_keys": [top_key]},
        {"id": "F2", "kind": "connector", "label": "Intentional manual",
         "x_mm": 12.0, "y_mm": 7.0, "w_mm": 6.0, "h_mm": 3.0, "height_mm": 3.0,
         "source": "manual", "confirmed": True, "geometry_locked": True, "wall": "front"},
    ])
    proj.save()
    data = json.loads((proj.dir / "project.json").read_text())
    reloaded = PlaneProject.from_dict(data, proj.dir)
    assert reloaded.migrate_side_geometry() is True
    rf = reloaded.view(front["id"])
    healed = next(f for f in rf["features"] if f["id"] == "F1")
    assert float(healed["x_mm"]) == pytest.approx(70.0, abs=1.0)
    manual = next(f for f in rf["features"] if f["id"] == "F2")
    assert float(manual["x_mm"]) == pytest.approx(12.0)
    assert rf.get("side_mapping_version") == 1


def test_migrate_side_mapping_toggles_legacy_right_left_flag_preserving_projection(tmp_path: Path) -> None:
    proj, top, _ = _manual_top(tmp_path, features=[
        {"id": "C1", "kind": "connector", "label": "SideConn",
         "x_mm": 90.0, "y_mm": 20.0, "w_mm": 10.0, "h_mm": 10.0,
         "height_mm": 6.0, "source": "cv"},
    ])
    img = _blank(tmp_path / "right.png")
    right = proj.add_photo(img, role="right")
    right.update({
        "processed": True, "outline_mm": [[0.0, 0.0], [65.0, 0.0], [65.0, 20.0], [0.0, 20.0]],
        "plane_image": str(img), "image_px": [440, 144],
        "role_source": "manual", "wall_u_flipped": False, "side_geometry_version": 2,
    })
    top_key = f"{top['id']}:C1"
    # Saved under the old convention: right nominal u=y=20..30.
    right["features"] = proj._retag_features(right, [
        {"id": "F1", "kind": "connector", "label": "SideConn cutout",
         "x_mm": 20.0, "y_mm": 14.0, "w_mm": 10.0, "h_mm": 6.0, "height_mm": 6.0,
         "source": "projected", "confirmed": False, "wall": "right",
         "projected_from": top_key, "source_part_keys": [top_key]},
    ])
    proj.save()
    reloaded = PlaneProject.from_dict(json.loads((proj.dir / "project.json").read_text()), proj.dir)
    assert reloaded.migrate_side_geometry() is True
    rr = reloaded.view(right["id"])
    assert rr.get("wall_u_flipped") is True
    assert rr.get("side_mapping_version") == 1
    after = next(f for f in rr["features"] if f["source"] == "projected")
    assert float(after["x_mm"]) == pytest.approx(20.0, abs=1.0)


def test_obj_front_plane_sheet_respects_wall_u_flipped(tmp_path: Path) -> None:
    proj, _top, _ = _manual_top(tmp_path)
    front = _add_processed_front(tmp_path, proj, u0=70.0, u1=90.0)
    front["wall_u_flipped"] = True
    front["outline_mm"] = [[0.0, 0.0], [10.0, 0.0], [10.0, 12.0], [0.0, 12.0]]
    obj = export_project_obj(proj, tmp_path / "out.obj")
    lines = obj.read_text().splitlines()
    gi = next(i for i, line in enumerate(lines) if line.strip() == "g PLANE_front")
    verts = [line for line in lines[gi + 1:] if line.startswith("v ")]
    xs = [float(line.split()[1]) for line in verts]
    assert min(xs) == pytest.approx(0.0)
    assert max(xs) == pytest.approx(10.0)


def test_ports_export_records_wall_u_flipped(tmp_path: Path) -> None:
    from suwmairka.plane_project import build_ports_export

    proj, _top, _ = _manual_top(tmp_path)
    front = _add_processed_front(tmp_path, proj, u0=70.0, u1=90.0)
    front["wall_u_flipped"] = True
    proj.project_cutouts()
    ports = build_ports_export(proj)["ports"]
    assert ports and ports[0]["walls"]
    assert ports[0].get("wall_u_flipped") is True
