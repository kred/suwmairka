"""Joint top+bottom outline/part fusion, cut-outs and overhang geometry tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from suwmairka.plane_project import PlaneProject
from suwmairka.planes import OVERHANG_LIMIT_MM, normalize_plane
from suwmairka.shape import detect_board_polygon, point_in_polygon


def _board_rgb(w_px: int = 1100, h_px: int = 360) -> np.ndarray:
    """Green board on light background (20 px/mm for 55 x 18 mm)."""
    img = np.empty((h_px, w_px, 3), dtype=np.uint8)
    img[:] = (236, 236, 232)
    # Green solder mask in the HSV range used by shape._solder_mask.
    img[:, :] = (24, 128, 58)
    return img


def test_fused_outline_uses_bottom_to_fill_occlusion_but_keeps_real_cutout() -> None:
    W, D, ppm = 55.0, 18.0, 20.0
    top = _board_rgb()
    bottom = _board_rgb()
    # Top-side component covers the board edge at x=8..16mm -> top alone sees a notch.
    top[0:int(4.0 * ppm), int(8.0 * ppm):int(16.0 * ppm)] = (20, 20, 20)
    # Real edge cut-out visible on BOTH sides at x=35..42mm, y=0..5mm.
    top[0:int(5.0 * ppm), int(35.0 * ppm):int(42.0 * ppm)] = (20, 20, 20)
    bottom[0:int(5.0 * ppm), int(35.0 * ppm):int(42.0 * ppm)] = (20, 20, 20)
    comp_boxes = [{"id": "C9", "label": "USB-A", "kind": "connector", "x0": 35.0, "y0": 0.0, "x1": 42.0, "y1": 5.0}]

    top_only = detect_board_polygon(top, W, D, ppm, ppm)
    assert top_only is not None
    # Top-only notch removes the occluded edge area.
    assert not point_in_polygon(12.0, 1.0, top_only["polygon_mm"])

    fused = detect_board_polygon(
        top, W, D, ppm, ppm, partner_image_rgb=bottom, component_boxes_mm=comp_boxes,
    )
    assert fused is not None and fused["fused"] is True
    assert fused["partner_alignment"] in ("same", "flipx")
    # The one-sided occlusion is filled by the bottom view (board exists there).
    assert point_in_polygon(12.0, 1.0, fused["polygon_mm"])
    # The real cut-out (absent on both sides) remains open and is linked to the connector.
    assert not point_in_polygon(38.5, 1.5, fused["polygon_mm"])
    assert any(c["id"] == "C9" for c in fused.get("cutout_components") or [])
    assert fused["area_ratio"] > top_only["area_ratio"]


def test_joint_parts_mirror_bottom_and_merge_same_physical_connector(tmp_path: Path) -> None:
    proj = PlaneProject(tmp_path / "p", width_mm=55, depth_mm=18, height_mm=12)
    img = tmp_path / "blank.png"
    Image.new("RGB", (440, 144), (230, 230, 225)).save(img)
    top = proj.add_photo(img, role="top")
    bottom = proj.add_photo(img, role="bottom")
    top.update({
        "processed": True, "outline_mm": [[0, 0], [55, 0], [55, 18], [0, 18]],
        "metrics": {"outline_fusion": {"fused": True, "alignment": "flipx", "partner": bottom["id"]}},
        "plan_alignment": "flipx",
    })
    bottom["plan_alignment"] = "flipx"
    # Top USB-C footprint.
    top["features"] = proj._retag_features(top, [
        {"id": "C1", "kind": "connector", "label": "USB-C", "x_mm": 10.0, "y_mm": 0.0, "w_mm": 12.0, "h_mm": 5.0, "height_mm": 3.2, "source": "cv", "confirmed": False},
        {"id": "C2", "kind": "connector", "label": "USB-A", "x_mm": 30.0, "y_mm": 0.0, "w_mm": 14.0, "h_mm": 8.0, "height_mm": 12.0, "source": "cv", "confirmed": False},
    ])
    # Bottom view is horizontally mirrored: local x=33 -> physical top x=55-33-12=10.
    bottom["features"] = proj._retag_features(bottom, [
        {"id": "C3", "kind": "connector", "label": "USB-C / micro-USB", "x_mm": 33.0, "y_mm": 0.0, "w_mm": 12.0, "h_mm": 5.0, "height_mm": 3.2, "source": "cv", "confirmed": False},
        {"id": "C4", "kind": "connector", "label": "JST", "x_mm": 20.0, "y_mm": 10.0, "w_mm": 4.0, "h_mm": 6.0, "height_mm": 6.0, "source": "cv", "confirmed": False},
    ])
    parts = proj.joint_parts()
    connectors = proj.all_connectors()
    # USB-C seen from both sides is merged once, with the more specific label.
    usbc = [c for c in connectors if "USB-C" in c["label"] and c["side"] == "top"]
    assert len(usbc) == 1 and usbc[0].get("seen_from_both_sides") is True
    assert usbc[0]["paired_side_ids"] == ["bottom:C3"]
    assert usbc[0]["x_mm"] == pytest.approx(10.0) and usbc[0]["w_mm"] == pytest.approx(12.0)
    # Bottom-only connector is mapped into the top frame: 55 - 20 - 4 = 31.
    jst = next(c for c in connectors if c["side"] == "bottom" and c["label"] == "JST")
    assert jst["x_mm"] == pytest.approx(31.0) and jst["y_mm"] == pytest.approx(10.0)
    # Total physical parts: 2 top + 1 bottom-only = 3 (bottom duplicate merged).
    assert len(connectors) == 3
    assert len(parts) == 3
    # Serialization includes the joint assembly for downstream CAD tools.
    data = proj.to_dict()
    assert len(data["joint_parts"]) == 3


def test_llm_connector_in_edge_cutout_keeps_evidence_and_overhang_is_allowed(tmp_path: Path) -> None:
    proj = PlaneProject(tmp_path / "p", width_mm=55, depth_mm=18, height_mm=12)
    rgb = _board_rgb()
    # Cut-out notch at the top edge where the USB-A connector body sits.
    rgb[0:100, 200:360] = (25, 25, 25)
    img = tmp_path / "top.png"
    Image.fromarray(rgb).save(img)
    view = proj.add_photo(img, role="top")
    notch = [[1.0, 0.0], [10.0, 0.0], [12.0, 4.0], [16.0, 5.0], [20.0, 4.0], [22.0, 0.0], [55.0, 0.0], [55.0, 18.0], [0.0, 18.0]]
    view.update({
        "processed": True, "outline_mm": notch, "plane_image": str(img),
        "image_px": [1100, 360], "method": "calibrated_plan", "status": "ok",
    })
    feature = {"id": "F9", "kind": "connector", "label": "USB-A", "x_mm": 10.0, "y_mm": 0.0, "w_mm": 12.0, "h_mm": 5.0}
    # The box lies in the cut-out (outside the strict board polygon) but inside
    # the hull; it must have non-green component evidence.
    assert not point_in_polygon(16.0, 1.0, notch)
    evid = proj._feature_board_evidence(view, feature, 55.0, 18.0)
    assert evid >= 0.25

    # Extensive connector overhang is allowed; only absurd coordinates are rejected.
    plane = normalize_plane(
        {"id": "P1", "kind": "connector", "label": "USB-A", "x_mm": -5.0, "y_mm": -3.0, "w_mm": 20.0, "h_mm": 12.0, "height_mm": 12.0},
        55.0, 18.0,
    )
    assert plane["x_mm"] == -5.0 and plane["y_mm"] == -3.0 and plane["x_mm"] + plane["w_mm"] == 15.0
    assert OVERHANG_LIMIT_MM > 3.0
    with pytest.raises(ValueError, match="outside"):
        normalize_plane(
            {"id": "P2", "kind": "connector", "label": "Bad", "x_mm": 100.0, "y_mm": 0.0, "w_mm": 5.0, "h_mm": 5.0},
            55.0, 18.0,
        )


def test_component_boxes_change_outline_geometry_fill_and_cutout_snap() -> None:
    W, D, ppm = 55.0, 18.0, 20.0
    # (a) Fill under a supported detected component: both views have a
    # component-occluded bay, but the detected shielded-part footprint covers it.
    fill_top = _board_rgb()
    fill_bot = _board_rgb()
    for img in (fill_top, fill_bot):
        img[0:int(4.0 * ppm), int(10.0 * ppm):int(20.0 * ppm)] = (20, 20, 20)
    no_box = detect_board_polygon(fill_top, W, D, ppm, ppm, partner_image_rgb=fill_bot)
    box = [{"id": "S1", "label": "Shielded part", "kind": "shielded", "x0": 9.0, "y0": 0.0, "x1": 21.0, "y1": 5.0}]
    with_box = detect_board_polygon(fill_top, W, D, ppm, ppm, partner_image_rgb=fill_bot, component_boxes_mm=box)
    assert no_box is not None and with_box is not None
    assert not point_in_polygon(15.0, 1.5, no_box["polygon_mm"])
    assert point_in_polygon(15.0, 1.5, with_box["polygon_mm"])
    assert with_box["area_mm2"] > no_box["area_mm2"] + 20.0
    assert any(x["id"] == "S1" for x in with_box.get("component_fill") or [])
    assert with_box["polygon_mm"] != no_box["polygon_mm"]

    # (b) Snap/define a connector cut-out with detected edge connector boxes:
    # mask cut-out is 10 mm wide; a narrower connector box tightens it.
    cut_top = _board_rgb()
    cut_bot = _board_rgb()
    for img in (cut_top, cut_bot):
        img[0:int(6.0 * ppm), int(20.0 * ppm):int(30.0 * ppm)] = (20, 20, 20)
    base = detect_board_polygon(cut_top, W, D, ppm, ppm, partner_image_rgb=cut_bot)
    narrow_box = [{"id": "C1", "label": "USB-C", "kind": "connector", "x0": 23.0, "y0": 0.0, "x1": 27.0, "y1": 5.0}]
    snapped = detect_board_polygon(cut_top, W, D, ppm, ppm, partner_image_rgb=cut_bot, component_boxes_mm=narrow_box)
    wide_box = [{"id": "C1", "label": "USB-C", "kind": "connector", "x0": 22.0, "y0": 0.0, "x1": 28.0, "y1": 5.5}]
    wider = detect_board_polygon(cut_top, W, D, ppm, ppm, partner_image_rgb=cut_bot, component_boxes_mm=wide_box)
    assert base is not None and snapped is not None and wider is not None
    # Without the box the full raw cut-out is outside the board.
    assert not point_in_polygon(20.8, 3.0, base["polygon_mm"])
    # The narrow connector box fills the raw cut-out outside its footprint...
    assert point_in_polygon(20.8, 3.0, snapped["polygon_mm"])
    # ...while the connector footprint stays cut out.
    assert not point_in_polygon(25.0, 2.0, snapped["polygon_mm"])
    assert snapped["area_mm2"] > base["area_mm2"] + 5.0
    assert any(x["id"] == "C1" for x in snapped.get("cutout_snap") or [])
    # Changing the connector detection changes the resulting PCB polygon.
    assert wider["polygon_mm"] != snapped["polygon_mm"]
    assert wider["area_mm2"] < snapped["area_mm2"]


def test_bottom_side_connector_projects_to_wall_cutout_and_ports(tmp_path: Path) -> None:
    from suwmairka.plane_project import build_ports_export

    proj = PlaneProject(tmp_path / "p", width_mm=55, depth_mm=18, height_mm=12, board_top_z_mm=0.0)
    blank = tmp_path / "blank.png"
    Image.new("RGB", (440, 144), (230, 230, 225)).save(blank)
    top = proj.add_photo(blank, role="top")
    bottom = proj.add_photo(blank, role="bottom")
    back = proj.add_photo(blank, role="back")
    for v in (top, bottom):
        v.update({
            "processed": True,
            "outline_mm": [[0.0, 0.0], [55.0, 0.0], [55.0, 18.0], [0.0, 18.0]],
            "plane_image": str(blank),
            "image_px": [440, 144],
            "method": "calibrated_plan",
            "status": "ok",
            "plan_alignment": "flipx",
        })
    top["metrics"] = {"outline_fusion": {"fused": True, "alignment": "flipx", "partner": bottom["id"]}}
    back.update({
        "processed": True,
        "outline_mm": [[0.0, 0.0], [55.0, 0.0], [55.0, 12.0], [0.0, 12.0]],
        "plane_image": str(blank),
        "image_px": [440, 144],
        "method": "paper_foreground",
        "status": "ok",
    })
    # Bottom-side connector local x=10,w=4 -> physical top-frame x = 55-10-4 = 41.
    bottom["features"] = proj._retag_features(bottom, [
        {"id": "B1", "kind": "connector", "label": "Bottom JST", "x_mm": 10.0, "y_mm": 10.0, "w_mm": 4.0, "h_mm": 6.0, "height_mm": 6.0, "source": "cv", "confirmed": False},
    ])
    # Also keep a top-side connector to prove both sides are exported.
    top["features"] = proj._retag_features(top, [
        {"id": "T1", "kind": "connector", "label": "USB-A", "x_mm": 5.0, "y_mm": 0.0, "w_mm": 14.0, "h_mm": 6.0, "height_mm": 12.0, "source": "cv", "confirmed": False},
    ])
    proj.project_cutouts()
    back_cuts = [f for f in back["features"] if f.get("source") == "projected"]
    assert len(back_cuts) == 1
    cut = back_cuts[0]
    assert cut["side"] == "bottom" and cut["label"].startswith("Bottom JST")
    assert cut["wall"] == "back"
    # Back wall is unmirrored relative to top x: physical x=41..45 -> back u=41..45.
    assert cut["x_mm"] == pytest.approx(41.0) and cut["w_mm"] == pytest.approx(4.0)
    # Bottom-mounted cutout sits below the PCB slab (board top + thickness).
    assert cut["y_mm"] == pytest.approx(12.0 + 1.6) and cut["h_mm"] == pytest.approx(6.0)
    ports = build_ports_export(proj)["ports"]
    bottom_port = next(p for p in ports if p["label"] == "Bottom JST")
    assert bottom_port["side"] == "bottom" and bottom_port["wall"] == "back"
    assert bottom_port["top_rect_mm"] == pytest.approx([41.0, 10.0, 4.0, 6.0])
    assert bottom_port["wall_rect_mm"] == pytest.approx([41.0, 13.6, 4.0, 6.0])
    top_port = next(p for p in ports if p["label"] == "USB-A")
    assert top_port["side"] == "top" and top_port["wall"] == "front"


def test_cross_side_mismatched_kind_and_duplicate_plan_views_cluster_into_one_part(tmp_path: Path) -> None:
    proj = PlaneProject(tmp_path / "p", width_mm=55, depth_mm=18, height_mm=12)
    blank = tmp_path / "blank.png"
    Image.new("RGB", (440, 144), (230, 230, 225)).save(blank)
    top1 = proj.add_photo(blank, role="top")
    top2 = proj.add_photo(blank, role="top")
    bottom = proj.add_photo(blank, role="bottom")
    for i, v in enumerate((top1, top2, bottom), start=1):
        v.update({
            "processed": True,
            "outline_mm": [[0, 0], [55, 0], [55, 18], [0, 18]],
            "plane_image": str(blank), "image_px": [440, 144],
            "method": "calibrated_plan", "status": "ok",
            "board": {"holes": []},
        })
    top1["metrics"] = {"outline_fusion": {"fused": True, "alignment": "flipx", "partner": bottom["id"]}}
    top1["plan_alignment"] = top2["plan_alignment"] = bottom["plan_alignment"] = "flipx"
    # Two top photos detect the same USB-A connector plus a component.
    for v in (top1, top2):
        v["features"] = proj._retag_features(v, [
            {"id": "F1", "kind": "connector", "label": "USB-A", "x_mm": 29.0, "y_mm": 0.0, "w_mm": 17.0, "h_mm": 8.7, "height_mm": 12.0, "source": "cv", "confidence": 0.7, "confirmed": False},
            {"id": "F2", "kind": "component", "label": "Component", "x_mm": 5.0, "y_mm": 5.0, "w_mm": 5.0, "h_mm": 5.0, "height_mm": 1.5, "source": "cv", "confidence": 0.6, "confirmed": False},
        ])
    # Bottom view sees the same USB-A shell as a large "Shielded part" blob
    # (physical top-frame x=28..45 -> bottom local x=55-45=10) and the same
    # component mirrored (top x=5..10 -> bottom local x=45).
    bottom["features"] = proj._retag_features(bottom, [
        {"id": "F1", "kind": "shielded", "label": "Shielded part", "x_mm": 10.0, "y_mm": 0.0, "w_mm": 17.0, "h_mm": 10.0, "height_mm": 4.0, "source": "cv", "confidence": 0.8, "confirmed": False},
        {"id": "F2", "kind": "component", "label": "Component", "x_mm": 45.0, "y_mm": 5.0, "w_mm": 5.0, "h_mm": 5.0, "height_mm": 1.5, "source": "cv", "confidence": 0.6, "confirmed": False},
    ])
    parts = proj.joint_parts()
    connectors = proj.all_connectors()
    assert len(parts) == 2  # USB-A + component; duplicates across 3 photos/sides merged
    assert len(connectors) == 1
    conn = connectors[0]
    assert conn["label"] == "USB-A" and conn["kind"] == "connector"
    assert conn["side"] == "top"
    assert conn["seen_from_both_sides"] is True
    assert conn["member_count"] == 3
    assert set(conn["seen_in_views"]) == {top1["id"], top2["id"], bottom["id"]}
    assert any("bottom:" in pid for pid in conn["paired_side_ids"])
    # The misclassified bottom "Shielded part" is not exported as a separate part.
    assert not any("Shielded" in str(p.get("label", "")) for p in parts)
    comp = next(p for p in parts if p["id"] != conn["id"])
    assert comp["label"] == "Component"
    assert comp["seen_from_both_sides"] is True and comp["member_count"] == 3


def test_bottom_outline_candidate_and_llm_hint_can_select_bottom(tmp_path: Path) -> None:
    from suwmairka.synth import CASES, make_case

    make_case(CASES["standard_100x65"], tmp_path / "synth", write_annotated=False)
    top_img = tmp_path / "top.jpg"
    bottom_img = tmp_path / "bottom.jpg"
    Image.open(tmp_path / "synth" / "photo.jpg").convert("RGB").save(top_img, quality=92)
    Image.open(top_img).transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(bottom_img, quality=92)
    proj = PlaneProject(tmp_path / "p", width_mm=100.0, depth_mm=65.0, height_mm=20.0)
    top = proj.add_photo(top_img, role="top")
    bottom = proj.add_photo(bottom_img, role="bottom")
    proj.process_all()
    top = proj.top_view()
    assert top is not None and bottom is not None
    # Both plan views get the same geometry optimization: quality metrics,
    # padded rectified photos and candidate scoring.
    for v in (top, bottom):
        assert (v.get("metrics") or {}).get("view_quality", {}).get("overall", 0) > 0
        assert v.get("padded_plane_image") and Path(v["padded_plane_image"]).is_file()
    fusion = top["metrics"]["outline_fusion"]
    assert fusion["selected_candidate"] in ("combined", "top", "bottom")
    assert {"top", "bottom", "combined"} <= set((fusion.get("candidates") or {}).keys())
    assert top["outline_mm"] and bottom["outline_mm"]

    # LLM hint preferring bottom is accepted when bottom candidate is competitive.
    top["llm_outline_candidate"] = "bottom"
    bottom["llm_outline_candidate"] = "bottom"
    proj._fuse_plan_outlines()
    top = proj.top_view()
    fusion = top["metrics"]["outline_fusion"]
    assert fusion["selected_candidate"] == "bottom"
    assert top["outline_source"] == "candidate_bottom"
    assert fusion["selection_reason"] == "llm_hint"
    # Bottom candidate is transformed into the canonical top frame and mirrored
    # back to the bottom local frame for every plan view.
    mirrored = sorted((round(100.0 - float(x), 2), round(float(y), 2)) for x, y in top["outline_mm"])
    assert mirrored == sorted((round(float(x), 2), round(float(y), 2)) for x, y in bottom["outline_mm"])

    # Bottom-only project gets a detailed optimized outline.
    only = PlaneProject(tmp_path / "only_bottom", width_mm=100.0, depth_mm=65.0, height_mm=20.0)
    only.add_photo(bottom_img, role="bottom")
    only.process_all()
    assert only.top_view() is None
    bv = next(v for v in only.views if v["role"] == "bottom")
    assert len(bv["outline_mm"]) >= 4
    assert bv["outline_source"] == "candidate_bottom"
    assert bv["metrics"]["outline_fusion"]["selected_candidate"] == "bottom"
    files = only.export_all(tmp_path / "only_export")
    assert "bottom" in files["planes"]


def test_multiple_photos_per_side_role_and_multiple_plan_views(tmp_path: Path) -> None:
    from suwmairka.synth import CASES, make_case

    make_case(CASES["standard_100x65"], tmp_path / "synth", write_annotated=False)
    top_img = tmp_path / "top.jpg"
    bottom_img = tmp_path / "bottom.jpg"
    Image.open(tmp_path / "synth" / "photo.jpg").convert("RGB").save(top_img, quality=92)
    Image.open(top_img).transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(bottom_img, quality=92)

    def side_img(path: Path, shift: int = 0) -> None:
        img = Image.new("RGB", (900, 500), (240, 238, 234))
        dr = ImageDraw.Draw(img)
        dr.rectangle([30, 20, 870, 480], fill=(232, 230, 226))
        dr.rectangle([150 + shift, 210, 760 + shift, 300], fill=(48, 54, 60))
        dr.rectangle([200 + shift, 160, 380 + shift, 310], fill=(175, 75, 55))
        img.save(path)

    sides = [tmp_path / f"front{i}.png" for i in range(3)]
    for i, p in enumerate(sides):
        side_img(p, i)

    proj = PlaneProject(tmp_path / "p", width_mm=100.0, depth_mm=65.0, height_mm=20.0)
    proj.add_photo(top_img, role="top")
    proj.add_photo(top_img, role="top")  # second photo of the same top plane
    proj.add_photo(bottom_img, role="bottom")
    for p in sides:
        proj.add_photo(p, role="front")  # three photos of the front plane
    proj.process_all()
    assert len([v for v in proj.views if v["role"] == "top"]) == 2
    assert len([v for v in proj.views if v["role"] == "bottom"]) == 1
    fronts = [v for v in proj.views if v["role"] == "front"]
    assert len(fronts) == 3 and all(v["processed"] for v in fronts)
    # All plan photos share the aligned outline (top copies same, bottom mirrored).
    plan = [v for v in proj.views if v["role"] in ("top", "bottom")]
    assert all(v.get("shared_outline") for v in plan)
    top_ref = proj.top_view()["outline_mm"]
    for v in plan:
        if v["role"] == "top":
            assert sorted((round(x, 2), round(y, 2)) for x, y in v["outline_mm"]) == sorted((round(x, 2), round(y, 2)) for x, y in top_ref)
        else:
            mir = sorted((round(100.0 - x, 2), round(y, 2)) for x, y in top_ref)
            assert mir == sorted((round(x, 2), round(y, 2)) for x, y in v["outline_mm"])

    # Give the top plane a front-wall connector; every front photo gets the cutout.
    top = proj.top_view()
    top["features"] = proj._retag_features(top, [
        {"id": "C1", "kind": "connector", "label": "USB-A", "x_mm": 30.0, "y_mm": 0.0, "w_mm": 14.0, "h_mm": 6.0, "height_mm": 12.0, "source": "manual", "confirmed": True},
    ])
    proj.project_cutouts()
    fronts = [v for v in proj.views if v["role"] == "front"]
    for v in fronts:
        assert any(f.get("source") == "projected" and f.get("label", "").startswith("USB-A") for f in v.get("features") or [])

    files = proj.export_all(tmp_path / "export")
    # Unique keys: role names for single photos, role_viewid for repeated roles.
    top_keys = [k for k in files["planes"] if k.startswith("top_")]
    assert len(top_keys) == 2 and "bottom" in files["planes"]
    front_keys = [k for k in files["planes"] if k.startswith("front_")]
    assert len(front_keys) == 3
    for k in front_keys:
        entry = files["planes"][k]
        assert Path(entry["svg"]).is_file() and Path(entry["dxf"]).is_file()
    ports = json.loads(Path(files["ports"]).read_text())["ports"]
    usb = next(p for p in ports if p["label"] == "USB-A")
    assert len(usb.get("wall_rects_by_view") or []) == 3


def test_select_llm_views_defaults_to_clean_plan_images_only(tmp_path: Path) -> None:
    from suwmairka.qtapp.analysis_worker import select_llm_views

    proj = PlaneProject(tmp_path / "p", width_mm=55, depth_mm=18, height_mm=12)
    img = tmp_path / "blank.png"
    Image.new("RGB", (440, 144), (230, 230, 225)).save(img)
    for role in ("top", "bottom", "front", "right", "back", "left"):
        proj.add_photo(img, role=role)
    # side roles excluded by default; plan views (top/bottom) included
    selected = select_llm_views(proj, include_side=False)
    assert sorted(v["role"] for v in selected) == ["bottom", "top"]
    # opt-in analyses every view
    assert len(select_llm_views(proj, include_side=True)) == 6
    # if no plan views exist, fall back to all views
    only_side = PlaneProject(tmp_path / "s", width_mm=55, depth_mm=18, height_mm=12)
    only_side.add_photo(img, role="front")
    only_side.add_photo(img, role="right")
    assert sorted(v["role"] for v in select_llm_views(only_side, include_side=False)) == ["front", "right"]


def test_manual_join_split_assign_to_bottom_and_side_views(tmp_path: Path) -> None:
    proj = PlaneProject(tmp_path / "p", width_mm=55, depth_mm=18, height_mm=12)
    img = tmp_path / "blank.png"
    Image.new("RGB", (440, 144), (230, 230, 225)).save(img)
    top = proj.add_photo(img, role="top")
    bottom = proj.add_photo(img, role="bottom")
    right = proj.add_photo(img, role="right")
    top.update({
        "processed": True, "outline_mm": [[0, 0], [55, 0], [55, 18], [0, 18]],
        "metrics": {"outline_fusion": {"fused": True, "alignment": "flipx", "partner": bottom["id"]}},
    })
    bottom.update({"processed": True, "outline_mm": [[0, 0], [55, 0], [55, 18], [0, 18]], "plan_alignment": "flipx"})
    right.update({"processed": True, "outline_mm": [[0, 0], [18, 0], [18, 12], [0, 12]], "features": []})
    top["features"] = proj._retag_features(top, [
        {"id": "C1", "kind": "connector", "label": "USB-C", "x_mm": 10.0, "y_mm": 0.0, "w_mm": 12.0, "h_mm": 5.0, "height_mm": 3.2, "source": "cv"},
        {"id": "C2", "kind": "component", "label": "Switch", "x_mm": 35.0, "y_mm": 10.0, "w_mm": 8.0, "h_mm": 4.0, "height_mm": 2.0, "source": "cv"},
    ])
    bottom["features"] = proj._retag_features(bottom, [
        {"id": "B1", "kind": "component", "label": "Shield", "x_mm": 5.0, "y_mm": 5.0, "w_mm": 4.0, "h_mm": 3.0, "height_mm": 1.5, "source": "cv"},
    ])
    parts = proj.joint_parts()
    assert len(parts) == 3
    switch = next(p for p in parts if p["label"] == "Switch")
    shield = next(p for p in parts if p["label"] == "Shield")
    # Manual join: two spatially separate parts become one physical component.
    merged = proj.join_part_keys(switch["member_keys"] + shield["member_keys"])
    assert len(merged) == 2
    joined = proj.joint_parts()
    assert len(joined) == 2
    combo = next(p for p in joined if "Switch" in (p.get("member_labels") or []))
    assert combo.get("manual_joined") is True
    assert combo.get("seen_from_both_sides") is True
    # Persisted and reload-safe.
    data = json.loads((proj.dir / "project.json").read_text())
    assert data["manual_joins"]
    reloaded = PlaneProject.from_dict(data, tmp_path / "reloaded")
    assert len(reloaded.joint_parts()) == 2
    # Manual split reverses the automatic/manual merge.
    proj.split_part_keys(switch["member_keys"] + shield["member_keys"])
    assert len(proj.joint_parts()) == 3

    # Assign top-discovered USB-C onto the bottom view: linked mirrored copy.
    usbc = next(p for p in proj.joint_parts() if p["label"] == "USB-C")
    result = proj.assign_part_to_view(usbc["member_keys"], bottom["id"])
    assert result["view_id"] == bottom["id"]
    linked = next(f for f in bottom["features"] if str(f.get("source")) == "assigned")
    assert linked["assigned_from"] == "V1:C1"
    assert linked["x_mm"] == pytest.approx(55.0 - 10.0 - 12.0)
    assert linked["kind"] == "connector" and linked["label"] == "USB-C"
    usbc_after = next(p for p in proj.joint_parts() if p["label"] == "USB-C")
    assert len(usbc_after["member_keys"]) == 2
    assert usbc_after.get("seen_from_both_sides") is True

    # Assign the same physical component to the right wall (side-view cutout).
    side_res = proj.assign_part_to_view(usbc_after["member_keys"], right["id"], wall="right")
    side_feat = side_res["feature"]
    assert side_feat["wall"] == "right" and side_feat["source"] == "assigned"
    # Right wall exterior view: u = D - (y + h) = 18 - (0 + 5) = 13.
    assert side_feat["x_mm"] == pytest.approx(13.0) and side_feat["w_mm"] == pytest.approx(5.0)
    assert side_feat["height_mm"] == pytest.approx(3.2)
    proj.project_cutouts()
    ports = json.loads(Path(proj.export_all(tmp_path / "export")["ports"]).read_text())["ports"]
    port = next(p for p in ports if p["label"] == "USB-C")
    assert port["wall"] == "right"
    assert port["wall_rect_mm"][0] == pytest.approx(13.0)
    # Manual wall override survives serialization.
    data2 = json.loads((proj.dir / "project.json").read_text())
    assert any(str(k).startswith("V1:") for k in (data2.get("part_walls") or {}))


def _linked_view_project(tmp_path: Path) -> tuple[PlaneProject, dict, dict, dict, dict]:
    proj = PlaneProject(tmp_path / "p", width_mm=55, depth_mm=18, height_mm=12)
    img = tmp_path / "blank.png"
    Image.new("RGB", (440, 144), (230, 230, 225)).save(img)
    top = proj.add_photo(img, role="top")
    bottom = proj.add_photo(img, role="bottom")
    front = proj.add_photo(img, role="front")
    right = proj.add_photo(img, role="right")
    top.update({
        "processed": True, "outline_mm": [[0, 0], [55, 0], [55, 18], [0, 18]],
        "metrics": {"outline_fusion": {"fused": True, "alignment": "flipx", "partner": bottom["id"]}},
    })
    bottom.update({
        "processed": True, "outline_mm": [[0, 0], [55, 0], [55, 18], [0, 18]],
        "plan_alignment": "flipx",
    })
    front.update({"processed": True, "outline_mm": [[0, 0], [55, 0], [55, 12], [0, 12]], "features": []})
    right.update({"processed": True, "outline_mm": [[0, 0], [18, 0], [18, 12], [0, 12]], "features": []})
    top["features"] = proj._retag_features(top, [
        {"id": "C1", "kind": "connector", "label": "USB-C", "x_mm": 10.0, "y_mm": 0.0, "w_mm": 12.0, "h_mm": 5.0, "height_mm": 3.2, "source": "cv"},
        {"id": "C2", "kind": "connector", "label": "SideConn", "x_mm": 40.0, "y_mm": 5.0, "w_mm": 12.0, "h_mm": 6.0, "height_mm": 2.0, "source": "cv"},
    ])
    bottom["features"] = proj._retag_features(bottom, [
        {"id": "B1", "kind": "connector", "label": "USB-C / micro-USB", "x_mm": 33.0, "y_mm": 0.0, "w_mm": 12.0, "h_mm": 5.0, "height_mm": 3.2, "source": "cv"},
    ])
    proj.project_cutouts()
    return proj, top, bottom, front, right


def test_drag_edits_sync_linked_top_bottom_and_side_views(tmp_path: Path) -> None:
    proj, top, bottom, front, right = _linked_view_project(tmp_path)
    # Top USB-C is paired with the mirrored bottom detection (flipx).
    parts = proj.joint_parts()
    usbc = next(p for p in parts if p["label"] == "USB-C / micro-USB")
    assert usbc["member_keys"] == [f"{top['id']}:C1", f"{bottom['id']}:B1"]
    assert usbc["seen_from_both_sides"] is True

    # 1. Drag the top detection +4 mm along x: bottom mirrors and front wall cutout moves.
    feats = [dict(f) for f in top["features"]]
    for f in feats:
        if f["id"] == "C1":
            f["x_mm"] = 14.0
            f["confirmed"] = True
    proj.update_features(top["id"], feats)
    bottom_feat = next(f for f in bottom["features"] if f["id"] == "B1")
    assert bottom_feat["x_mm"] == pytest.approx(55.0 - 14.0 - 12.0)
    front_cut = next(f for f in front["features"] if "USB-C" in str(f.get("label")) and not f.get("disabled"))
    assert front_cut["x_mm"] == pytest.approx(55.0 - 14.0 - 12.0)
    assert front_cut["w_mm"] == pytest.approx(12.0)
    assert front_cut["y_mm"] == pytest.approx(12.0 - 3.2)
    assert front_cut["h_mm"] == pytest.approx(3.2)

    # 2. Height edit on top propagates to bottom and repositions/resizes the side cutout.
    feats = [dict(f) for f in top["features"]]
    for f in feats:
        if f["id"] == "C1":
            f["height_mm"] = 4.5
            f["confirmed"] = True
            f["height_source"] = "manual"
    proj.update_features(top["id"], feats)
    bottom_feat = next(f for f in bottom["features"] if f["id"] == "B1")
    assert bottom_feat["height_mm"] == pytest.approx(4.5)
    front_cut = next(f for f in front["features"] if "USB-C" in str(f.get("label")) and not f.get("disabled"))
    assert front_cut["y_mm"] == pytest.approx(12.0 - 4.5)
    assert front_cut["h_mm"] == pytest.approx(4.5)

    # 3. Drag the bottom detection: top mirrors back and front cutout follows the bottom frame.
    bf = [dict(f) for f in bottom["features"]]
    for f in bf:
        if f["id"] == "B1":
            f["x_mm"] = 30.0
            f["y_mm"] = 0.5
            f["confirmed"] = True
    proj.update_features(bottom["id"], bf)
    top_feat = next(f for f in top["features"] if f["id"] == "C1")
    assert top_feat["x_mm"] == pytest.approx(55.0 - 30.0 - 12.0)
    assert top_feat["y_mm"] == pytest.approx(0.5)
    front_cut = next(f for f in front["features"] if "USB-C" in str(f.get("label")) and not f.get("disabled"))
    assert front_cut["x_mm"] == pytest.approx(55.0 - 13.0 - 12.0)

    # 4. Drag the front-wall cutout: linked plan members (top + mirrored bottom) move.
    ff = [dict(f) for f in front["features"]]
    for f in ff:
        if "USB-C" in str(f.get("label")):
            f["x_mm"] = 20.0
            f["w_mm"] = 10.0
            f["confirmed"] = True
    proj.update_features(front["id"], ff)
    top_feat = next(f for f in top["features"] if f["id"] == "C1")
    bottom_feat = next(f for f in bottom["features"] if f["id"] == "B1")
    assert top_feat["x_mm"] == pytest.approx(55.0 - 20.0 - 10.0) and top_feat["w_mm"] == pytest.approx(10.0)
    assert bottom_feat["x_mm"] == pytest.approx(20.0)
    assert bottom_feat["w_mm"] == pytest.approx(10.0)

    # 5. SideConn already auto-projects onto the nearest (right) wall; placing it
    # there is idempotent, and dragging in top view moves that wall cutout.
    side_conn = next(p for p in proj.joint_parts() if p["label"] == "SideConn")
    side_before = len(right["features"])
    proj.assign_part_to_view(side_conn["member_keys"], right["id"], wall="right")
    assert len(right["features"]) == side_before
    right_assigned = next(f for f in right["features"] if "SideConn" in str(f.get("label")))
    # Right wall exterior view: u = D - (y + h) = 18 - (5 + 6) = 7.
    assert right_assigned["x_mm"] == pytest.approx(7.0)
    feats = [dict(f) for f in top["features"]]
    for f in feats:
        if f["id"] == "C2":
            f["y_mm"] = 7.0
            f["confirmed"] = True
    proj.update_features(top["id"], feats)
    right_assigned = next(f for f in right["features"] if "SideConn" in str(f.get("label")))
    assert right_assigned["x_mm"] == pytest.approx(5.0)
    assert right_assigned["w_mm"] == pytest.approx(6.0)
    assert right_assigned["h_mm"] == pytest.approx(2.0)


def test_disable_and_remove_redundant_components_across_views_and_exports(tmp_path: Path) -> None:
    proj, top, bottom, front, right = _linked_view_project(tmp_path)
    parts = proj.joint_parts()
    assert len(parts) == 2
    usbc = next(p for p in parts if p["label"] == "USB-C / micro-USB")
    side_conn = next(p for p in parts if p["label"] == "SideConn")

    # Disable the redundant top+bottom USB-C component: hidden from cutouts/3D/exports.
    changed = proj.set_parts_disabled(usbc["member_keys"], True)
    assert changed >= 2
    active = proj.joint_parts()
    assert [p["label"] for p in active] == ["SideConn"]
    assert all(str(p["label"]) != "USB-C" for p in proj.all_connectors())
    listed = proj.joint_parts(include_disabled=True)
    disabled_row = next(p for p in listed if p["label"] == "USB-C / micro-USB")
    assert disabled_row["disabled"] is True
    assert not any(
        f.get("source") == "projected" and "USB-C" in str(f.get("label")) and not f.get("disabled")
        for f in front["features"]
    )

    files = proj.export_all(tmp_path / "export_disabled")
    ports = json.loads(Path(files["ports"]).read_text())["ports"]
    assert [p["label"] for p in ports] == ["SideConn"]
    top_svg = next(Path(files["planes"]["top"]["svg"]).parent.glob("top_*.svg")).read_text()
    assert "USB-C" not in top_svg and "SideConn" in top_svg
    obj_text = Path(files["obj"]).read_text()
    assert "# USB-C" not in obj_text and "# SideConn" in obj_text
    # Disabled state survives reload.
    data = json.loads((proj.dir / "project.json").read_text())
    reloaded = PlaneProject.from_dict(data, tmp_path / "reloaded")
    assert [p["label"] for p in reloaded.joint_parts()] == ["SideConn"]
    assert any(bool(f.get("disabled")) for f in next(v for v in reloaded.views if v["role"] == "top")["features"])

    # Re-enable restores the component and its front cutout.
    proj.set_parts_disabled(usbc["member_keys"], False)
    assert len(proj.joint_parts()) == 2
    assert any("USB-C" in str(f.get("label")) and not f.get("disabled") for f in front["features"])
    ports = json.loads(Path(proj.export_all(tmp_path / "export_enabled")["ports"]).read_text())["ports"]
    assert any("USB-C" in p["label"] for p in ports)

    # Permanently remove SideConn: top member, linked right cutout, and wall links go away.
    res = proj.remove_part_keys(side_conn["member_keys"])
    assert res["removed_members"] == [f"{top['id']}:C2"]
    assert res["removed_side_features"]
    assert not any(f["id"] == "C2" for f in top["features"])
    assert not any("SideConn" in str(f.get("label")) for f in right["features"])
    assert all(str(p["label"]) != "SideConn" for p in proj.joint_parts())
    assert not any(str(k).startswith(f"{top['id']}:C2") for k in proj.part_walls)
    ports = json.loads(Path(proj.export_all(tmp_path / "export_removed")["ports"]).read_text())["ports"]
    assert [p["label"] for p in ports] == ["USB-C / micro-USB"]

    # Removing the paired top+bottom component removes both members (no stale counterpart).
    usbc = next(p for p in proj.joint_parts() if p["label"] == "USB-C / micro-USB")
    res = proj.remove_part_keys(usbc["member_keys"])
    assert sorted(res["removed_members"]) == sorted([f"{top['id']}:C1", f"{bottom['id']}:B1"])
    assert not top["features"] and not bottom["features"]
    assert not proj.joint_parts()
    # Persistence after removal.
    reloaded = PlaneProject.from_dict(json.loads((proj.dir / "project.json").read_text()), tmp_path / "reloaded2")
    assert reloaded.joint_parts() == []


def test_side_view_vertical_edits_do_not_shift_plan_axes_or_overlap(tmp_path: Path) -> None:
    proj, top, bottom, front, right = _linked_view_project(tmp_path)
    # Add a second front-wall connector so we can verify vertical edits never
    # introduce a top-view overlap by moving x/y/w/d.
    top["features"] = proj._retag_features(top, list(top["features"]) + [
        {"id": "C3", "kind": "connector", "label": "USB-A", "x_mm": 32.0, "y_mm": 0.0, "w_mm": 12.0, "h_mm": 5.0, "height_mm": 4.0, "source": "cv"},
    ])
    proj.project_cutouts()
    top_before = {f["id"]: (f["x_mm"], f["y_mm"], f["w_mm"], f["h_mm"], f["height_mm"]) for f in top["features"]}
    bottom_before = {f["id"]: (f["x_mm"], f["y_mm"], f["w_mm"], f["h_mm"], f["height_mm"]) for f in bottom["features"]}
    assert len(front["features"]) == 2
    usbc_front_id = next(
        str(f["id"]) for f in front["features"] if "USB-C" in str(f.get("label"))
    )
    # Move the front component vertically (y axis = z/height in front view) by +3 mm.
    ff = [dict(f) for f in front["features"]]
    target = next(f for f in ff if str(f["id"]) == usbc_front_id)
    y_before = float(target["y_mm"])
    target["y_mm"] = y_before + 3.0
    proj.update_features(front["id"], ff)
    front_after = next(f for f in front["features"] if str(f["id"]) == str(target["id"]))
    assert float(front_after["y_mm"]) == pytest.approx(y_before + 3.0)
    assert top_before == {f["id"]: (f["x_mm"], f["y_mm"], f["w_mm"], f["h_mm"], f["height_mm"]) for f in top["features"]}
    assert bottom_before == {f["id"]: (f["x_mm"], f["y_mm"], f["w_mm"], f["h_mm"], f["height_mm"]) for f in bottom["features"]}
    # Top-view components still do not overlap.
    xs = sorted((float(f["x_mm"]), float(f["x_mm"]) + float(f["w_mm"])) for f in top["features"] if f["id"] in ("C1", "C3"))
    assert xs[0][1] <= xs[1][0]

    # Vertical resize (height change) updates height only; top x/y/w/d stay fixed.
    ff = [dict(f) for f in front["features"]]
    target = next(f for f in ff if str(f["id"]) == usbc_front_id)
    old_h = float(target["h_mm"])
    target["h_mm"] = old_h - 0.8
    target["y_mm"] = float(target["y_mm"]) + 0.8
    proj.update_features(front["id"], ff)
    for f in top["features"]:
        if f["id"] in ("C1", "C3"):
            assert (f["x_mm"], f["y_mm"], f["w_mm"], f["h_mm"]) == pytest.approx(top_before[f["id"]][:4])
    assert next(f for f in top["features"] if f["id"] == "C1")["height_mm"] == pytest.approx(old_h - 0.8)
    assert bottom_before["B1"][:4] == pytest.approx(
        next((f["x_mm"], f["y_mm"], f["w_mm"], f["h_mm"]) for f in bottom["features"] if f["id"] == "B1")
    )

    # Horizontal move in front still mirrors to top/bottom x (shared 3D x axis).
    ff = [dict(f) for f in front["features"]]
    target = next(f for f in ff if str(f["id"]) == usbc_front_id)
    x0 = float(target["x_mm"])
    target["x_mm"] = x0 + 2.0
    proj.update_features(front["id"], ff)
    top_c1 = next(f for f in top["features"] if f["id"] == "C1")
    bottom_b1 = next(f for f in bottom["features"] if f["id"] == "B1")
    # Front local u is mirrored: nudging the front box right moves physical top x left.
    assert float(top_c1["x_mm"]) == pytest.approx(top_before["C1"][0] - 2.0)
    assert float(bottom_b1["x_mm"]) == pytest.approx(55.0 - float(top_c1["x_mm"]) - float(top_c1["w_mm"]))
    # Other top connectors untouched (no accidental overlap with C3).
    assert next(f for f in top["features"] if f["id"] == "C3")["x_mm"] == pytest.approx(top_before["C3"][0])


def test_obj_plane_sheets_mirror_back_and_left_like_wall_projection(tmp_path: Path) -> None:
    proj = PlaneProject(tmp_path / "p", width_mm=55, depth_mm=18, height_mm=12)
    img = tmp_path / "blank.png"
    Image.new("RGB", (440, 144), (230, 230, 225)).save(img)
    top = proj.add_photo(img, role="top")
    for role in ("front", "back", "left", "right"):
        v = proj.add_photo(img, role=role)
        lw = 55.0 if role in ("front", "back") else 18.0
        # Asymmetric patch at local x 0..10 so mirroring is observable.
        v.update({
            "processed": True, "plane_image": str(img), "image_px": [440, 144],
            "outline_mm": [[0, 0], [10, 0], [10, 12], [0, 12]] if role not in ("front", "back")
            else [[0, 0], [10, 0], [10, 12], [0, 12]],
        })
    top.update({
        "processed": True, "plane_image": str(img), "image_px": [440, 144],
        "outline_mm": [[0, 0], [55, 0], [55, 18], [0, 18]],
    })
    obj = proj.export_all(tmp_path / "export")["obj"]
    lines = Path(obj).read_text().splitlines()
    groups: dict[str, list[tuple[float, float, float]]] = {}
    cur = ""
    for line in lines:
        if line.startswith("g "):
            cur = line[2:].strip()
        elif line.startswith("v ") and cur:
            x, y, z = (float(t) for t in line.split()[1:4])
            groups.setdefault(cur, []).append((x, y, z))
    back_v = groups["PLANE_back"]
    left_v = groups["PLANE_left"]
    # Back local x 0..10 is unmirrored physical x 0..10; left exterior view
    # maps local u directly to physical y 0..10.
    assert min(p[0] for p in back_v) == pytest.approx(0.0)
    assert max(p[0] for p in back_v) == pytest.approx(10.0)
    assert min(p[1] for p in left_v) == pytest.approx(0.0)
    assert max(p[1] for p in left_v) == pytest.approx(10.0)


def test_holes_follow_plan_alignment_mode_and_top_cutout_clamps_at_enclosure_top(tmp_path: Path) -> None:
    proj = PlaneProject(tmp_path / "p", width_mm=55, depth_mm=18, height_mm=12, board_top_z_mm=2.0)
    img = tmp_path / "blank.png"
    Image.new("RGB", (440, 144), (230, 230, 225)).save(img)
    top = proj.add_photo(img, role="top")
    bottom = proj.add_photo(img, role="bottom")
    front = proj.add_photo(img, role="front")
    rect = [[0, 0], [55, 0], [55, 18], [0, 18]]
    top.update({
        "processed": True, "plane_image": str(img), "image_px": [440, 144],
        "outline_mm": rect, "metrics": {"outline_fusion": {"alignment": "flipy"}},
        "board": {"outline_mm": rect, "holes": [{"id": "H1", "x_mm": 10.0, "y_mm": 5.0, "diameter_mm": 2.0}]},
    })
    bottom.update({
        "processed": True, "plane_image": str(img), "image_px": [440, 144],
        "outline_mm": rect, "plan_alignment": "flipy",
        "board": {"outline_mm": rect, "holes": []},
    })
    front.update({"processed": True, "plane_image": str(img), "image_px": [440, 144], "outline_mm": [[0, 0], [55, 0], [55, 12], [0, 12]], "features": []})
    proj.update_plan_holes([{"id": "H1", "x_mm": 10.0, "y_mm": 5.0, "diameter_mm": 2.0}])
    bh = bottom["board"]["holes"][0]
    assert bh["x_mm"] == pytest.approx(10.0)  # flipy keeps x
    assert bh["y_mm"] == pytest.approx(18.0 - 5.0)  # mirrored in y, not x
    # Merge top and bottom detections with flipy: mirrored hole maps back to top and merges once.
    top["board"]["holes"] = [{"id": "H1", "x_mm": 10.0, "y_mm": 5.0, "diameter_mm": 2.0}]
    bottom["board"]["holes"] = [{"id": "H2", "x_mm": 10.0, "y_mm": 13.0, "diameter_mm": 2.0}]
    proj._merge_plan_holes("flipy", True)
    assert len(top["board"]["holes"]) == 1 and len(bottom["board"]["holes"]) == 1
    assert top["board"]["holes"][0]["y_mm"] == pytest.approx(5.0)
    assert bottom["board"]["holes"][0]["y_mm"] == pytest.approx(13.0)

    # Tall top connector clamps at the enclosure top (z=2..12), preserving its base z.
    top["features"] = proj._retag_features(top, [
        {"id": "C1", "kind": "connector", "label": "Tall", "x_mm": 10.0, "y_mm": 0.0, "w_mm": 10.0, "h_mm": 5.0, "height_mm": 20.0, "source": "cv"},
    ])
    proj.project_cutouts()
    cut = next(f for f in front["features"] if str(f.get("label", "")).startswith("Tall"))
    assert cut["y_mm"] == pytest.approx(0.0)
    assert cut["h_mm"] == pytest.approx(10.0)  # H - board_top_z = 12 - 2


def test_side_only_duplicate_cutouts_join_to_plan_part_export_and_split(tmp_path: Path) -> None:
    proj = PlaneProject(tmp_path / "p", width_mm=55, depth_mm=18, height_mm=12)
    blank = tmp_path / "blank.png"
    Image.new("RGB", (440, 144), (200, 200, 195)).save(blank)
    top = proj.add_photo(blank, role="top")
    front = proj.add_photo(blank, role="front")
    right = proj.add_photo(blank, role="right")
    left = proj.add_photo(blank, role="left")
    for v, rect in (
        (top, [[0, 0], [55, 0], [55, 18], [0, 18]]),
        (front, [[0, 0], [55, 0], [55, 12], [0, 12]]),
        (right, [[0, 0], [18, 0], [18, 12], [0, 12]]),
        (left, [[0, 0], [18, 0], [18, 12], [0, 12]]),
    ):
        v.update({
            "processed": True,
            "outline_mm": rect,
            "plane_image": str(blank),
            "image_px": [440, 144],
            "board": {"outline_mm": rect, "holes": []},
            "features": [],
            "plan_alignment": "flipx",
        })
    top["features"] = proj._retag_features(top, [
        {"id": "F100", "kind": "connector", "label": "USB-C", "x_mm": 10.0, "y_mm": 0.0, "w_mm": 12.0, "h_mm": 5.0, "height_mm": 3.0, "source": "cv"},
    ])
    front["features"] = proj._retag_features(front, [
        {"id": "F3618", "kind": "connector", "label": "USB-C cutout", "x_mm": 10.0, "y_mm": 7.0, "w_mm": 12.0, "h_mm": 5.0, "height_mm": 3.0, "source": "assigned", "confirmed": True, "wall": "front"},
        {"id": "F3871", "kind": "connector", "label": "USB-C cutout", "x_mm": 11.0, "y_mm": 7.0, "w_mm": 12.0, "h_mm": 5.0, "height_mm": 3.0, "source": "projected", "confirmed": False, "wall": "front"},
    ])
    right["features"] = proj._retag_features(right, [
        {"id": "F3737", "kind": "connector", "label": "USB-C cutout", "x_mm": 4.0, "y_mm": 7.0, "w_mm": 5.0, "h_mm": 3.0, "height_mm": 3.0, "source": "assigned", "confirmed": True, "wall": "right"},
    ])
    left["features"] = proj._retag_features(left, [
        {"id": "F3724", "kind": "connector", "label": "USB-C cutout", "x_mm": 4.0, "y_mm": 7.0, "w_mm": 5.0, "h_mm": 3.0, "height_mm": 3.0, "source": "assigned", "confirmed": True, "wall": "left"},
    ])
    # Default export view exposes only plan-backed parts.
    assert [p["label"] for p in proj.joint_parts()] == ["USB-C"]
    full = proj.joint_parts(include_disabled=True, include_side_only=True, include_side_members=True)
    assert len(full) == 4  # plan + auto-grouped overlapping front pair + right + left
    side_rows = [p for p in full if not p.get("has_plan")]
    assert len(side_rows) == 3
    front_row = next(p for p in side_rows if p["primary_role"] == "front")
    assert set(front_row["member_keys"]) == {f"{front['id']}:F3618", f"{front['id']}:F3871"}
    all_keys = [k for row in full for k in row["member_keys"]]
    proj.join_part_keys(all_keys)
    joined = proj.joint_parts(include_side_members=True)
    assert len(joined) == 1
    assert set(joined[0]["member_keys"]) == set(all_keys)
    assert joined[0]["member_count"] == 5 and joined[0]["manual_joined"] is True
    assert {x["role"] for x in joined[0]["assigned_side_views"]} == {"front", "right", "left"}
    assert len(proj.all_connectors()) == 1 and proj.all_connectors()[0]["label"] == "USB-C"
    # Every joined side cutout links back to the canonical plan member.
    for v in (front, right, left):
        for f in v["features"]:
            assert f.get("assigned_from") == f"{top['id']}:F100"
            assert f.get("source_part_keys") == [f"{top['id']}:F100"]
            assert f.get("confirmed") is True
    # Regenerating cutouts does not create duplicates, and export has one port.
    before_counts = {v["id"]: len(v["features"]) for v in (front, right, left)}
    proj.project_cutouts()
    assert {v["id"]: len(v["features"]) for v in (front, right, left)} == before_counts
    ports = json.loads(Path(proj.export_all(tmp_path / "export")["ports"]).read_text())["ports"]
    assert len(ports) == 1 and ports[0]["label"] == "USB-C"
    # Reload preserves the manual grouping.
    reloaded = PlaneProject.from_dict(json.loads((proj.dir / "project.json").read_text()), tmp_path / "reloaded")
    assert len(reloaded.joint_parts(include_side_members=True)) == 1
    # Splitting detaches the side cutouts back into standalone parts.
    proj.split_part_keys(all_keys)
    split_default = proj.joint_parts()
    assert [p["label"] for p in split_default] == ["USB-C"]
    split_full = proj.joint_parts(include_disabled=True, include_side_only=True, include_side_members=True)
    assert len(split_full) == 5  # all four cutouts split out separately, including overlapping front pair
    for v in (front, right, left):
        for f in v["features"]:
            assert not f.get("assigned_from") and not f.get("source_part_keys") and not f.get("projected_from")
    # A standalone side part can be disabled/enabled and removed without touching the plan part.
    side = next(p for p in split_full if not p.get("has_plan") and p["primary_role"] == "right")
    assert proj.set_parts_disabled(side["member_keys"], True) >= 1
    assert all(p["label"] != "USB-C cutout" or p["primary_role"] != "right" for p in proj.joint_parts(include_side_only=True, include_side_members=True, include_disabled=False))
    assert any(p["label"] == "USB-C cutout" and p["primary_role"] == "right" and p["disabled"] for p in proj.joint_parts(include_disabled=True, include_side_only=True, include_side_members=True))
    proj.set_parts_disabled(side["member_keys"], False)
    proj.remove_part_keys(side["member_keys"])
    assert not any(f["id"] == "F3737" for f in right["features"])
    assert any(f["id"] == "F100" for f in top["features"])


def test_split_detaches_auto_projected_cutout_and_local_ids_do_not_collide(tmp_path: Path) -> None:
    proj, top, bottom, front, right = _linked_view_project(tmp_path)
    # Normal auto-projected cutout from project_cutouts has projected_from = rep id ("top:..."), not bare local id.
    usbc = next(p for p in proj.joint_parts(include_side_members=True) if p["label"] == "USB-C / micro-USB")
    front_before = [f["id"] for f in front["features"]]
    assert any(k.startswith(f"{front['id']}:") for k in usbc["member_keys"])
    proj.split_part_keys(usbc["member_keys"])
    proj.project_cutouts()
    # Top/bottom plan members split too; the auto-projected front cutout is
    # detached and no replacement projected duplicate is generated.
    plan_rows = [p for p in proj.joint_parts() if "USB-C" in p["label"]]
    assert len(plan_rows) == 2
    assert all(not any(k.startswith(f"{front['id']}:") for k in row["member_keys"]) for row in plan_rows)
    assert [f["id"] for f in front["features"]] == front_before
    full_rows = [p for p in proj.joint_parts(include_disabled=True, include_side_only=True, include_side_members=True) if "USB-C" in p["label"]]
    assert len(full_rows) == 3
    side_row = next(p for p in full_rows if not p.get("has_plan"))
    assert side_row["primary_role"] == "front"
    assert any(f["id"] in {k.split(":", 1)[1] for k in side_row["member_keys"]} for f in front["features"])

    # Same local feature ID in top and bottom (manual "N1" ids) must not cross-link.
    proj2 = PlaneProject(tmp_path / "p2", width_mm=55, depth_mm=18, height_mm=12)
    blank = tmp_path / "blank2.png"
    Image.new("RGB", (440, 144), (200, 200, 195)).save(blank)
    t2 = proj2.add_photo(blank, role="top")
    b2 = proj2.add_photo(blank, role="bottom")
    f2 = proj2.add_photo(blank, role="front")
    for v, rect in ((t2, [[0, 0], [55, 0], [55, 18], [0, 18]]), (b2, [[0, 0], [55, 0], [55, 18], [0, 18]]), (f2, [[0, 0], [55, 0], [55, 12], [0, 12]])):
        v.update({"processed": True, "outline_mm": rect, "plane_image": str(blank), "image_px": [440, 144], "board": {"outline_mm": rect, "holes": []}, "features": []})
    t2["features"] = proj2._retag_features(t2, [
        {"id": "N1", "kind": "connector", "label": "Top N1", "x_mm": 5.0, "y_mm": 5.0, "w_mm": 5.0, "h_mm": 5.0, "height_mm": 2.0, "source": "manual", "confirmed": True},
    ])
    b2["features"] = proj2._retag_features(b2, [
        {"id": "N1", "kind": "connector", "label": "Bottom N1", "x_mm": 5.0, "y_mm": 5.0, "w_mm": 5.0, "h_mm": 5.0, "height_mm": 2.0, "source": "manual", "confirmed": True},
    ])
    f2["features"] = proj2._retag_features(f2, [
        {"id": "F9", "kind": "connector", "label": "Cutout", "x_mm": 5.0, "y_mm": 8.0, "w_mm": 5.0, "h_mm": 2.0, "height_mm": 2.0, "source": "assigned", "confirmed": True, "wall": "front"},
    ])
    proj2.join_part_keys([f"{b2['id']}:N1", f"{f2['id']}:F9"])
    rows = proj2.joint_parts(include_side_members=True)
    top_row = next(p for p in rows if p["label"] == "Top N1")
    bottom_row = next(p for p in rows if p["label"] == "Bottom N1")
    assert top_row["member_keys"] == [f"{t2['id']}:N1"]
    assert set(bottom_row["member_keys"]) == {f"{b2['id']}:N1", f"{f2['id']}:F9"}


def test_dragging_auto_grouped_side_duplicate_updates_siblings(tmp_path: Path) -> None:
    proj = PlaneProject(tmp_path / "p", width_mm=55, depth_mm=18, height_mm=12)
    blank = tmp_path / "blank.png"
    Image.new("RGB", (440, 144), (200, 200, 195)).save(blank)
    front = proj.add_photo(blank, role="front")
    front.update({
        "processed": True, "outline_mm": [[0, 0], [55, 0], [55, 12], [0, 12]],
        "plane_image": str(blank), "image_px": [440, 144],
        "features": proj._retag_features(front, [
            {"id": "F3618", "kind": "connector", "label": "USB-C cutout", "x_mm": 10.0, "y_mm": 7.0, "w_mm": 12.0, "h_mm": 5.0, "height_mm": 3.0, "source": "assigned", "confirmed": True, "wall": "front"},
            {"id": "F3871", "kind": "connector", "label": "USB-C cutout", "x_mm": 11.0, "y_mm": 7.0, "w_mm": 12.0, "h_mm": 5.0, "height_mm": 3.0, "source": "assigned", "confirmed": True, "wall": "front"},
        ]),
    })
    rows = proj.joint_parts(include_side_only=True, include_side_members=True)
    assert len(rows) == 1 and set(rows[0]["member_keys"]) == {f"{front['id']}:F3618", f"{front['id']}:F3871"}
    feats = [dict(f) for f in front["features"]]
    for f in feats:
        if f["id"] == "F3618":
            f["x_mm"] = 16.0
            f["w_mm"] = 10.0
            f["height_mm"] = 4.0
            f["h_mm"] = 4.0
            f["confirmed"] = True
    proj.update_features(front["id"], feats)
    sibling = next(f for f in front["features"] if f["id"] == "F3871")
    assert sibling["x_mm"] == pytest.approx(16.0)
    assert sibling["w_mm"] == pytest.approx(10.0)
    assert sibling["h_mm"] == pytest.approx(4.0)
    rows = proj.joint_parts(include_side_only=True, include_side_members=True)
    assert len(rows) == 1 and set(rows[0]["member_keys"]) == {f"{front['id']}:F3618", f"{front['id']}:F3871"}


def test_place_part_on_views_adds_removes_and_suppresses_duplicate_cutouts(tmp_path: Path) -> None:
    from suwmairka.plane_project import build_ports_export

    proj, top, bottom, front, right = _linked_view_project(tmp_path)
    usbc = next(p for p in proj.joint_parts(include_side_members=True) if p["label"] == "USB-C / micro-USB")
    # Auto-projected front cutout is already one placement of the part.
    assert any(k.startswith(f"{front['id']}:") for k in usbc["member_keys"])

    # Place on Right: keeps the existing auto Front cutout (confirmed) and is idempotent.
    placed = proj.set_part_view_placement(usbc["member_keys"], right["id"], True)
    assert placed["feature"]["wall"] == "right"
    assert placed["feature"]["assigned_from"] in usbc["member_keys"]
    assert placed["feature"]["projected_from"] in usbc["member_keys"]
    assert len(front["features"]) == 1 and front["features"][0].get("confirmed") is True
    usbc_right = [f for f in right["features"] if "USB-C" in str(f.get("label"))]
    assert len(usbc_right) == 1
    repeat = proj.set_part_view_placement(usbc["member_keys"], right["id"], True)
    assert repeat.get("unchanged") is True
    assert len([f for f in right["features"] if "USB-C" in str(f.get("label"))]) == 1
    # Placing on Bottom is a no-op because this top+bottom part already has a bottom box.
    bottom_before = len(bottom["features"])
    noop = proj.set_part_view_placement(usbc["member_keys"], bottom["id"], True)
    assert noop.get("unchanged") is True and len(bottom["features"]) == bottom_before

    # Add/confirm Front and Right together, then remove Right: only Front stays.
    proj.set_part_view_placement(usbc["member_keys"], front["id"], True)
    assert len(front["features"]) == 1
    assert len([f for f in right["features"] if "USB-C" in str(f.get("label"))]) == 1
    ports_multi = build_ports_export(proj)["ports"]
    usbc_multi = next(p for p in ports_multi if p["label"] == "USB-C / micro-USB")
    assert set(usbc_multi.get("walls") or []) == {"front", "right"}
    assert {r["role"] for r in (usbc_multi.get("wall_rects_by_view") or [])} == {"front", "right"}
    removed = proj.set_part_view_placement(usbc["member_keys"], right["id"], False)
    assert removed["removed_keys"] and not [f for f in right["features"] if "USB-C" in str(f.get("label"))]
    assert len(front["features"]) == 1
    proj.set_part_view_placement(usbc["member_keys"], front["id"], False)
    proj.project_cutouts()
    assert not front["features"]
    assert not [f for f in right["features"] if "USB-C" in str(f.get("label"))]
    ports = build_ports_export(proj)["ports"]
    usbc_port = next(p for p in ports if p["label"] == "USB-C / micro-USB")
    assert usbc_port["wall"] is None and "wall_rect_mm" not in usbc_port

    # Checking Right again re-creates exactly one cutout.
    again = proj.set_part_view_placement(usbc["member_keys"], right["id"], True)
    assert again["feature"]["wall"] == "right"
    assert len([f for f in right["features"] if "USB-C" in str(f.get("label"))]) == 1


def test_side_only_part_can_be_placed_on_a_plan_view(tmp_path: Path) -> None:
    proj = PlaneProject(tmp_path / "p", width_mm=55, depth_mm=18, height_mm=12)
    blank = tmp_path / "blank.png"
    Image.new("RGB", (440, 144), (200, 200, 195)).save(blank)
    top = proj.add_photo(blank, role="top")
    bottom = proj.add_photo(blank, role="bottom")
    front = proj.add_photo(blank, role="front")
    for v, rect in (
        (top, [[0, 0], [55, 0], [55, 18], [0, 18]]),
        (bottom, [[0, 0], [55, 0], [55, 18], [0, 18]]),
        (front, [[0, 0], [55, 0], [55, 12], [0, 12]]),
    ):
        v.update({
            "processed": True, "outline_mm": rect, "plane_image": str(blank),
            "image_px": [440, 144], "board": {"outline_mm": rect, "holes": []}, "features": [],
        })
    top["plan_alignment"] = bottom["plan_alignment"] = "flipx"
    top["metrics"] = {"outline_fusion": {"fused": True, "alignment": "flipx", "partner": bottom["id"]}}
    front["features"] = proj._retag_features(front, [
        {"id": "F9", "kind": "connector", "label": "Wall cutout", "x_mm": 12.0, "y_mm": 7.0, "w_mm": 10.0, "h_mm": 4.0, "height_mm": 4.0, "source": "assigned", "confirmed": True, "wall": "front"},
    ])
    side_row = next(p for p in proj.joint_parts(include_side_only=True, include_side_members=True) if p["label"] == "Wall cutout")
    res = proj.set_part_view_placement(side_row["member_keys"], bottom["id"], True)
    # Front local u=12..22 is mirrored physical x=55-22..55-12 = 33..43; bottom
    # (flipx) maps that back to local x=12.
    assert res["feature"]["x_mm"] == pytest.approx(12.0)
    assert res["feature"]["w_mm"] == pytest.approx(10.0)
    rows = proj.joint_parts(include_side_members=True)
    merged = next(p for p in rows if p["label"] == "Wall cutout")
    assert set(merged["member_keys"]) == {f"{front['id']}:F9", res["member_key"]}
    assert merged.get("has_plan") is True
    # The existing side cutout's wall is preserved and no duplicate is projected.
    assert len(front["features"]) == 1
    assert proj.part_walls.get(res["member_key"]) == "front"


def test_joining_same_view_detections_merges_visible_box_and_split_restores(tmp_path: Path) -> None:
    proj = PlaneProject(tmp_path / "p", width_mm=55, depth_mm=18, height_mm=12)
    blank = tmp_path / "blank.png"
    Image.new("RGB", (440, 144), (200, 200, 195)).save(blank)
    top = proj.add_photo(blank, role="top")
    top.update({
        "processed": True, "outline_mm": [[0, 0], [55, 0], [55, 18], [0, 18]],
        "plane_image": str(blank), "image_px": [440, 144],
    })
    top["features"] = proj._retag_features(top, [
        {"id": "C2", "kind": "component", "label": "Blob A", "x_mm": 30.0, "y_mm": 5.0, "w_mm": 4.0, "h_mm": 4.0, "height_mm": 2.0, "source": "cv"},
        {"id": "C3", "kind": "component", "label": "Blob B", "x_mm": 33.0, "y_mm": 6.0, "w_mm": 5.0, "h_mm": 3.0, "height_mm": 2.0, "source": "cv"},
    ])
    rows = proj.joint_parts(include_side_only=True, include_side_members=True)
    assert len(rows) == 2
    keys = [f"{top['id']}:C2", f"{top['id']}:C3"]
    proj.join_part_keys(keys)
    feats = {f["id"]: f for f in top["features"]}
    # Both boxes share the union footprint; only one is painted (merged_into).
    assert (feats["C2"]["x_mm"], feats["C2"]["y_mm"], feats["C2"]["w_mm"], feats["C2"]["h_mm"]) == pytest.approx((30.0, 5.0, 8.0, 4.0))
    assert (feats["C3"]["x_mm"], feats["C3"]["y_mm"], feats["C3"]["w_mm"], feats["C3"]["h_mm"]) == pytest.approx((30.0, 5.0, 8.0, 4.0))
    assert feats["C2"].get("merged_into") is None
    assert feats["C3"].get("merged_into") == f"{top['id']}:C2"
    joined = proj.joint_parts(include_side_only=True, include_side_members=True)
    assert len(joined) == 1
    assert joined[0]["x_mm"] == pytest.approx(30.0) and joined[0]["w_mm"] == pytest.approx(8.0)
    # Hidden duplicates are excluded from SVG/DXF/feature-count exports.
    files = proj.export_all(tmp_path / "export")
    assert files["planes"]["top"]["features"] == 1
    svg_text = Path(files["planes"]["top"]["svg"]).read_text()
    assert "C2" in svg_text and "C3" not in svg_text
    proj.split_part_keys(keys)
    feats = {f["id"]: f for f in top["features"]}
    assert not feats["C2"].get("merged_into") and not feats["C3"].get("merged_into")
    assert (feats["C2"]["x_mm"], feats["C2"]["y_mm"], feats["C2"]["w_mm"], feats["C2"]["h_mm"]) == pytest.approx((30.0, 5.0, 4.0, 4.0))
    assert (feats["C3"]["x_mm"], feats["C3"]["y_mm"], feats["C3"]["w_mm"], feats["C3"]["h_mm"]) == pytest.approx((33.0, 6.0, 5.0, 3.0))
    assert len(proj.joint_parts(include_side_only=True, include_side_members=True)) == 2


def test_confirmed_projected_cutout_refreshes_stale_links_and_keeps_id(tmp_path: Path) -> None:
    proj, top, bottom, front, right = _linked_view_project(tmp_path)
    cut = next(f for f in front["features"] if f.get("source") == "projected")
    cut_id = cut["id"]
    cut_x = float(cut["x_mm"])
    cut["confirmed"] = True
    # Move the stored top box and refresh cutouts: a confirmed placement with
    # clean links is preserved (it may be a deliberate user adjustment).
    for f in top["features"]:
        if f["id"] == "C1":
            f["x_mm"] = 20.0
    for f in bottom["features"]:
        if f["id"] == "B1":
            f["x_mm"] = 55.0 - 20.0 - 12.0
    proj.project_cutouts()
    kept = next(f for f in front["features"] if f["id"] == cut_id)
    assert kept["x_mm"] == pytest.approx(cut_x)
    # A stale member key on the confirmed projection marks it for refresh; the
    # feature ID is reused so manual joins/assignments stay valid.
    kept["source_part_keys"] = [*kept.get("source_part_keys", []), "V9:F999"]
    proj.project_cutouts()
    refreshed = next(f for f in front["features"] if f["id"] == cut_id)
    assert refreshed["x_mm"] != pytest.approx(cut_x)
    assert "V9:F999" not in refreshed["source_part_keys"]
    assert refreshed["projected_from"] == "top:C1"
    # Repeated refreshes are stable: no new IDs and no coordinate churn.
    ids_before = sorted(f["id"] for f in front["features"])
    proj.project_cutouts()
    assert sorted(f["id"] for f in front["features"]) == ids_before


def test_overlapping_different_connector_labels_do_not_merge(tmp_path: Path) -> None:
    proj, top, bottom, front, right = _linked_view_project(tmp_path)
    # Replace the bottom USB-C with a Power connector whose mapped box overlaps
    # the top USB-C by ~31% IoU. Different labels must stay separate parts.
    bottom["features"] = proj._retag_features(bottom, [{
        "id": "B9", "kind": "connector", "label": "Power connector", "x_mm": 27.0, "y_mm": 0.0,
        "w_mm": 12.0, "h_mm": 5.0, "height_mm": 3.2, "source": "cv",
    }])
    labels = [p["label"] for p in proj.joint_parts()]
    assert "USB-C" in labels and "Power connector" in labels
    assert not any("USB-C / Power" in label or "Power connector" in label and "USB-C" in label for label in labels)


def test_corner_overhanging_connector_uses_contact_tiebreak() -> None:
    from suwmairka.plane_project import _wall_for_connector

    conn = {"x_mm": 50.775, "y_mm": -2.75, "w_mm": 6.65, "h_mm": 7.04}
    assert _wall_for_connector(conn, 55.0, 18.0) == "right"


def test_side_vertical_drag_updates_straddling_z_range_in_3d_mesh(tmp_path: Path) -> None:
    proj, top, bottom, front, right = _linked_view_project(tmp_path)
    front_before = [dict(f) for f in front["features"]]
    cut = next(f for f in front_before if "USB-C" in str(f.get("label")))
    cut["y_mm"] = float(cut["y_mm"]) + 3.0  # push bottom edge below PCB top surface
    proj.update_features(front["id"], front_before)
    top_c = next(f for f in top["features"] if f["id"] == "C1")
    bot_c = next(f for f in bottom["features"] if f["id"] == "B1")
    # y=11.8..15.0 in the 12 mm side plane => z max=+0.2, z min=-3.0 (crosses PCB slab -1.6..0).
    assert float(top_c["z_max_mm"]) == pytest.approx(0.2, abs=1e-3)
    assert float(top_c["z_min_mm"]) == pytest.approx(-3.0, abs=1e-3)
    assert float(bot_c["z_max_mm"]) == pytest.approx(0.2, abs=1e-3)
    assert float(bot_c["z_min_mm"]) == pytest.approx(-3.0, abs=1e-3)
    assert float(top_c["height_mm"]) == pytest.approx(3.2)  # total height unchanged
    part = next(p for p in proj.joint_parts() if "USB-C" in str(p["label"]))
    assert float(part["z_min_mm"]) == pytest.approx(-3.0) and float(part["z_max_mm"]) == pytest.approx(0.2)
    from suwmairka.mesh3d import build_project_meshes
    meshes = {m.name: m for m in build_project_meshes(proj)}
    body = next(m for name, m in meshes.items() if "USB-C" in name)
    z_lo, z_hi = body.bounds[0][2], body.bounds[1][2]
    assert float(z_lo) == pytest.approx(-3.0, abs=1e-6)
    assert float(z_hi) == pytest.approx(0.2, abs=1e-6)
    # OBJ export uses the same straddling z range.
    obj = Path(proj.export_all(tmp_path / "export_cross")["obj"]).read_text().splitlines()
    cur = ""
    zs: list[float] = []
    for line in obj:
        if line.startswith("g "):
            cur = line[2:].strip()
        elif line.startswith("v ") and cur.startswith("CONNECTOR_top_C1"):
            zs.append(float(line.split()[3]))
    assert min(zs) == pytest.approx(-3.0, abs=1e-3) and max(zs) == pytest.approx(0.2, abs=1e-3)
    # Editing plan height afterwards re-anchors the part to the top side again.
    feats = [dict(f) for f in top["features"]]
    for f in feats:
        if f["id"] == "C1":
            f["height_mm"] = 4.5
            f["height_source"] = "manual"
    proj.update_features(top["id"], feats)
    top_c = next(f for f in top["features"] if f["id"] == "C1")
    assert float(top_c["z_min_mm"]) == pytest.approx(0.0)
    assert float(top_c["z_max_mm"]) == pytest.approx(4.5)
    body = next(m for m in build_project_meshes(proj) if "USB-C" in m.name)
    assert float(body.bounds[0][2]) == pytest.approx(0.0) and float(body.bounds[1][2]) == pytest.approx(4.5)


def test_side_height_resize_preserves_vertical_offset_and_z_span(tmp_path: Path) -> None:
    proj, top, bottom, front, right = _linked_view_project(tmp_path)
    feats = [dict(f) for f in front["features"]]
    cut = next(f for f in feats if "USB-C" in str(f.get("label")))
    # Resize to y=10.0..15.0 (crosses the PCB top line at y=12).
    cut["y_mm"] = 10.0
    cut["h_mm"] = 5.0
    cut["height_mm"] = 5.0
    proj.update_features(front["id"], feats)
    cur = next(f for f in front["features"] if "USB-C" in str(f.get("label")))
    assert float(cur["y_mm"]) == pytest.approx(10.0)
    assert float(cur["y_mm"]) + float(cur["h_mm"]) == pytest.approx(15.0)
    top_c = next(f for f in top["features"] if f["id"] == "C1")
    assert float(top_c["z_max_mm"]) == pytest.approx(2.0)
    assert float(top_c["z_min_mm"]) == pytest.approx(-3.0)
    # Regenerating auto cutouts from the updated part z span keeps the offset.
    for f in list(front["features"]):
        f["geometry_locked"] = False
        f["confirmed"] = False
    proj.project_cutouts()
    regen = next(f for f in front["features"] if "USB-C" in str(f.get("label")))
    assert float(regen["y_mm"]) == pytest.approx(10.0)
    assert float(regen["h_mm"]) == pytest.approx(5.0)


def test_side_z_mapping_respects_vertical_guide_scale(tmp_path: Path) -> None:
    proj, top, bottom, front, right = _linked_view_project(tmp_path)
    # Vertical calibration scale 0.8, offset 6.4: q_top = 0.8*12 + 6.4 = 16.0.
    front["guide_transform"] = [[1.0, 0.0, 0.0], [0.0, 0.8, 6.4], [0.0, 0.0, 1.0]]
    feats = [dict(f) for f in front["features"]]
    cut = next(f for f in feats if "USB-C" in str(f.get("label")))
    cut["y_mm"] = 12.0
    cut["h_mm"] = 4.0
    cut["height_mm"] = 4.0
    proj.update_features(front["id"], feats)
    top_c = next(f for f in top["features"] if f["id"] == "C1")
    # y=12..16 => q distance 4..0 below q_top => z=0..5 after dividing by sy=0.8.
    assert float(top_c["z_min_mm"]) == pytest.approx(0.0, abs=1e-3)
    assert float(top_c["z_max_mm"]) == pytest.approx(5.0, abs=1e-3)
    assert float(top_c["height_mm"]) == pytest.approx(5.0, abs=1e-3)
    # Inverse mapping regenerates the same local side y/h under the Z guide.
    for f in list(front["features"]):
        f["geometry_locked"] = False
        f["confirmed"] = False
    proj.project_cutouts()
    regen = next(f for f in front["features"] if "USB-C" in str(f.get("label")))
    assert float(regen["y_mm"]) == pytest.approx(12.0, abs=1e-2)
    assert float(regen["h_mm"]) == pytest.approx(4.0, abs=1e-2)


def test_bottom_view_height_edit_shares_reanchored_z_span_with_top(tmp_path: Path) -> None:
    proj, top, bottom, front, right = _linked_view_project(tmp_path)
    feats = [dict(f) for f in bottom["features"]]
    for f in feats:
        if f["id"] == "B1":
            f["height_mm"] = 4.5
            f["height_source"] = "manual"
            f["confirmed"] = True
    proj.update_features(bottom["id"], feats)
    top_c = next(f for f in top["features"] if f["id"] == "C1")
    bot_c = next(f for f in bottom["features"] if f["id"] == "B1")
    # Bottom-view height edits anchor below the PCB bottom face (-1.6 - 4.5 .. -1.6)
    # and both linked plan members share that exact Z span.
    assert float(top_c["z_min_mm"]) == pytest.approx(-6.1)
    assert float(top_c["z_max_mm"]) == pytest.approx(-1.6)
    assert float(bot_c["z_min_mm"]) == pytest.approx(-6.1)
    assert float(bot_c["z_max_mm"]) == pytest.approx(-1.6)
    assert float(top_c["height_mm"]) == pytest.approx(4.5)
    from suwmairka.mesh3d import build_project_meshes
    body = next(m for m in build_project_meshes(proj) if "USB-C" in m.name)
    assert float(body.bounds[0][2]) == pytest.approx(-6.1) and float(body.bounds[1][2]) == pytest.approx(-1.6)


def test_locked_side_z_reconciles_missing_plan_z_bounds(tmp_path: Path) -> None:
    proj, top, bottom, front, right = _linked_view_project(tmp_path)
    cut = next(f for f in front["features"] if "USB-C" in str(f.get("label")))
    # Simulate an older saved project: a locked side box crosses the PCB top
    # line, but the plan part has no explicit world-Z bounds yet.
    cut["y_mm"] = 10.0
    cut["h_mm"] = 5.0
    cut["height_mm"] = 5.0
    cut["geometry_locked"] = True
    cut["confirmed"] = True
    for f in (*top["features"], *bottom["features"]):
        f.pop("z_min_mm", None)
        f.pop("z_max_mm", None)
    assert proj.project_cutouts() is True
    top_c = next(f for f in top["features"] if f["id"] == "C1")
    bot_c = next(f for f in bottom["features"] if f["id"] == "B1")
    assert float(top_c["z_min_mm"]) == pytest.approx(-3.0)
    assert float(top_c["z_max_mm"]) == pytest.approx(2.0)
    assert float(bot_c["z_min_mm"]) == pytest.approx(-3.0)
    assert float(bot_c["z_max_mm"]) == pytest.approx(2.0)
    from suwmairka.mesh3d import build_project_meshes
    body = next(m for m in build_project_meshes(proj) if "USB-C" in m.name)
    assert float(body.bounds[0][2]) == pytest.approx(-3.0)
    assert float(body.bounds[1][2]) == pytest.approx(2.0)


def test_wall_interval_uses_raw_coordinates_after_top_guide_calibration(tmp_path: Path) -> None:
    proj, top, bottom, front, right = _linked_view_project(tmp_path)
    # Top guide scale 1.1: feature coordinates are calibrated (q = 1.1 * raw).
    # A physical box at raw x=10, w=12 therefore stores q x=11, w=13.2.
    top["guide_transform"] = [[1.1, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    feats = [dict(f) for f in top["features"]]
    for f in feats:
        if f["id"] == "C1":
            f["x_mm"] = 11.0
            f["w_mm"] = 13.2
    top["features"] = feats
    parts = proj.joint_parts()
    usbc = next(p for p in parts if p["label"] == "USB-C / micro-USB")
    assert float(usbc["x_mm"]) == pytest.approx(11.0)
    assert float(usbc["w_mm"]) == pytest.approx(13.2)
    a, b, lw = proj._raw_wall_interval_for_part(usbc, "front")
    assert (a, b, lw) == pytest.approx((33.0, 45.0, 55.0))


def test_wall_assignment_uses_raw_coordinates_after_top_guide_calibration(tmp_path: Path) -> None:
    proj, top, bottom, front, right = _linked_view_project(tmp_path)
    # Top guide scale 0.8 + offset 5.5: a raw left-wall connector at
    # x=0,y=4,w=5,h=5 is stored calibrated as x=5.5,w=4.0.
    top["guide_transform"] = [[0.8, 0.0, 5.5], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    part = {"x_mm": 5.5, "y_mm": 4.0, "w_mm": 4.0, "h_mm": 5.0, "member_keys": []}
    # Calibrated distance to the front wall (4) is smaller than to the left
    # wall (5.5); the raw box touches the left wall (distance 0).
    assert proj._wall_for_part(part) == "left"
    # Explicit user wall overrides still take precedence over raw geometry.
    override = {**part, "member_keys": ["V1:C9"]}
    proj.part_walls["V1:C9"] = "back"
    assert proj._wall_for_part(override) == "back"
