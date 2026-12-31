"""Multi-view orthographic plane project: roles, outlines, connectors, exports."""

from __future__ import annotations

import json
import math
from pathlib import Path

import ezdxf
import numpy as np
import pytest
import xml.etree.ElementTree as ET
from PIL import Image, ImageDraw

from suwmairka.plane_project import (
    PlaneProject,
    build_ports_export,
    plane_dims,
)
from suwmairka.synth import CASES, make_case

ROOT = Path(__file__).resolve().parents[1]
FRONT = ROOT / "IMG_20261229_110851673_HDR.jpg"
BACK = ROOT / "IMG_20261229_110903672_HDR.jpg"
SIDE_FRONT = ROOT / "IMG_20261229_111056886_HDR.jpg"
SIDE_RIGHT = ROOT / "IMG_20261229_111409226_HDR.jpg"
VIEW_HINTS = ROOT / "fixtures" / "hints" / "view_hints_views.json"


def _side_image(path: Path, w: int = 800, h: int = 420) -> None:
    img = Image.new("RGB", (w, h), (242, 240, 236))
    dr = ImageDraw.Draw(img)
    # paper sheet + dark assembly strip with two connector blocks
    dr.rectangle([25, 20, w - 25, h - 20], fill=(236, 234, 230))
    dr.rectangle([120, 180, 690, 250], fill=(50, 55, 60))
    dr.rectangle([160, 150, 330, 270], fill=(175, 75, 55))
    dr.rectangle([430, 170, 610, 240], fill=(140, 140, 145))
    img.save(path)


def _top_project(tmp_path: Path) -> PlaneProject:
    proj = PlaneProject(tmp_path / "project", width_mm=55.0, depth_mm=18.0, height_mm=12.0)
    # synthetic plan photo from the main pipeline generator
    case = make_case(CASES["standard_100x65"], tmp_path / "synth", write_annotated=False)
    photo = tmp_path / "synth" / "photo.jpg"
    proj.add_photo(photo, role="top")
    proj.process_all()
    return proj


def test_plane_dims_and_role_processing(tmp_path: Path) -> None:
    assert plane_dims("top", 55, 18, 12) == (55, 18)
    assert plane_dims("bottom", 55, 18, 12) == (55, 18)
    assert plane_dims("front", 55, 18, 12) == (55, 12)
    assert plane_dims("right", 55, 18, 12) == (18, 12)

    proj = PlaneProject(tmp_path / "p", width_mm=55, depth_mm=18, height_mm=12)
    top = make_case(CASES["standard_100x65"], tmp_path / "synth", write_annotated=False)
    proj.add_photo(tmp_path / "synth" / "photo.jpg", role="top")
    side1 = tmp_path / "front.png"
    side2 = tmp_path / "right.png"
    _side_image(side1)
    _side_image(side2)
    proj.add_photo(side1, role="front")
    proj.add_photo(side2, role="right")
    proj.process_all()
    v_top = proj.view("V1")
    assert v_top["method"] == "calibrated_plan" and v_top["processed"]
    assert len(v_top["outline_mm"]) >= 4 and v_top["plane_image"] and v_top["outline_source"] in ("auto_detail", "fused_top_bottom")
    for vid, role in (("V2", "front"), ("V3", "right")):
        v = proj.view(vid)
        assert v["role"] == role and v["processed"]
        assert v["method"] in ("paper_foreground", "grabcut_foreground", "rectangle_fallback")
        assert len(v["outline_mm"]) >= 3
        lw, lh = plane_dims(role, 55, 18, 12)
        assert all(0 <= x <= lw + 0.01 and 0 <= y <= lh + 0.01 for x, y in v["outline_mm"])


def test_connector_boxes_project_to_wall_cutouts_and_exports(tmp_path: Path) -> None:
    proj = PlaneProject(tmp_path / "p", width_mm=55, depth_mm=18, height_mm=12, board_top_z_mm=0.0)
    _side_image(tmp_path / "front.png")
    proj.add_photo(tmp_path / "front.png", role="front")
    proj.add_photo(tmp_path / "front.png", role="right")
    # Synthetic top view (white board image) with two explicit connector planes.
    top_img = tmp_path / "top.png"
    Image.new("RGB", (400, 260), (230, 230, 225)).save(top_img)
    top = proj.add_photo(top_img, role="top")
    top.update({
        "processed": True,
        "outline_mm": [[0.0, 0.0], [55.0, 0.0], [55.0, 18.0], [0.0, 18.0]],
        "plane_image": str(top_img),
        "image_px": [400, 260],
        "method": "calibrated_plan",
        "status": "ok",
    })
    proj.views[0]["features"] = []
    proj.views[1]["features"] = []
    top["features"] = proj._retag_features(top, [
        {"id": "C1", "kind": "connector", "label": "USB-A", "x_mm": 29.0, "y_mm": 0.0, "w_mm": 14.0, "h_mm": 6.0, "height_mm": 12.0, "source": "cv", "confirmed": False},
        {"id": "C2", "kind": "connector", "label": "USB-C", "x_mm": 10.0, "y_mm": 0.0, "w_mm": 9.0, "h_mm": 4.0, "height_mm": 3.2, "source": "cv", "confirmed": False},
        {"id": "C3", "kind": "connector", "label": "JST", "x_mm": 50.0, "y_mm": 8.0, "w_mm": 5.0, "h_mm": 6.0, "height_mm": 6.0, "source": "cv", "confirmed": False},
    ])
    proj.project_cutouts()
    front = proj.view("V1")
    right = proj.view("V2")
    assert len(front["features"]) == 2 and len(right["features"]) == 1
    f_usb = next(f for f in front["features"] if f["label"].startswith("USB-A"))
    assert f_usb["source"] == "projected" and math.isclose(f_usb["x_mm"], 55.0 - 29.0 - 14.0) and math.isclose(f_usb["w_mm"], 14.0)
    assert math.isclose(f_usb["h_mm"], 12.0) and math.isclose(f_usb["y_mm"], 0.0)
    f_usbc = next(f for f in front["features"] if f["label"].startswith("USB-C"))
    assert math.isclose(f_usbc["y_mm"], 12.0 - 3.2, abs_tol=1e-3)
    r_jst = next(f for f in right["features"] if f["label"].startswith("JST"))
    # Right wall exterior view: u = D - (y + h) = 18 - (8 + 6) = 4.
    assert math.isclose(r_jst["x_mm"], 4.0) and math.isclose(r_jst["w_mm"], 6.0)
    assert not any(f["label"].startswith("USB-A") for f in right["features"])

    files = proj.export_all(tmp_path / "export")
    assert set(files["planes"]) == {"top", "front", "right"}
    ports = json.loads(Path(files["ports"]).read_text())
    by_label = {p["label"]: p for p in ports["ports"]}
    assert set(by_label) == {"USB-A", "USB-C", "JST"}
    assert by_label["USB-A"]["top_center_mm"] == [36.0, 3.0]
    assert by_label["USB-A"]["wall"] == "front" and by_label["JST"]["wall"] == "right"
    assert by_label["USB-A"]["wall_rect_mm"][0] == 12.0

    top_svg = ET.parse(files["planes"]["top"]["svg"]).getroot()
    ns = "{http://www.w3.org/2000/svg}"
    rects = {r.attrib["id"]: r for r in top_svg.iter(f"{ns}rect")}
    assert {"C1", "C2", "C3"} <= set(rects)
    assert any("USB-A" in (r.find(f"{ns}title").text or "") for r in rects.values())
    doc = ezdxf.readfile(files["planes"]["top"]["dxf"])
    conn_lines = [e for e in doc.modelspace().query("LWPOLYLINE") if e.dxf.layer == "CONNECTORS"]
    assert len(conn_lines) == 3
    out_dxf = [e for e in doc.modelspace().query("LWPOLYLINE") if e.dxf.layer == "OUTLINE"]
    assert len(out_dxf) == 1 and out_dxf[0].closed
    obj = Path(files["obj"]).read_text()
    assert "g PLANE_top" in obj and "g CONNECTOR_" in obj
    assert (Path(files["project_json"])).is_file()
    for key, suffix in (("stl", ".stl"), ("threemf", ".3mf"), ("glb", ".glb")):
        assert Path(files[key]).is_file() and Path(files[key]).suffix == suffix


def test_edit_outline_features_and_reload_persistence(tmp_path: Path) -> None:
    proj = PlaneProject(tmp_path / "p", width_mm=55, depth_mm=18, height_mm=12)
    _side_image(tmp_path / "front.png")
    proj.add_photo(tmp_path / "front.png", role="front")
    proj.process_all()
    v = proj.view("V1")
    proj.update_outline("V1", [[0, 0], [50, 0], [55, 6], [55, 12], [0, 12]])
    proj.update_features("V1", [
        {"id": "C1", "kind": "connector", "label": "Edited", "x_mm": 3, "y_mm": 2, "w_mm": 8, "h_mm": 4, "height_mm": 5, "source": "manual", "confirmed": True}
    ])
    # Connector/part overhang beyond the plane rectangle is preserved (e.g. USB-A shell).
    proj.update_features("V1", [{"id": "C1", "label": "Overhang", "x_mm": 53, "y_mm": 10, "w_mm": 10, "h_mm": 8}])
    f = proj.view("V1")["features"][0]
    assert f["x_mm"] == 53.0 and f["y_mm"] == 10.0 and f["x_mm"] + f["w_mm"] == 63.0
    with pytest.raises(ValueError):
        proj.update_features("V1", [{"id": "C1", "label": "TooFar", "x_mm": 300, "y_mm": 10, "w_mm": 10, "h_mm": 8}])
    reloaded = PlaneProject.from_dict(json.loads((proj.dir / "project.json").read_text()), tmp_path / "reload")
    assert len(reloaded.view("V1")["outline_mm"]) == 5
    assert reloaded.view("V1")["features"][0]["label"] == "Overhang"


def test_apply_llm_view_hints_is_hint_only_and_does_not_override_cv_role(tmp_path: Path) -> None:
    proj = PlaneProject(tmp_path / "p", width_mm=55, depth_mm=18, height_mm=12)
    _side_image(tmp_path / "front.png")
    proj.add_photo(tmp_path / "front.png", role="front")
    proj.process_all()
    assert proj.view("V1")["role"] == "front"
    data = {"views": {"front.png": {"role": "top", "rotation_deg": 0, "connectors": []}}}
    applied = proj.apply_llm_hints(data)
    v = proj.view("V1")
    assert v["role"] == "front"  # explicit/deterministic role stays; LLM role is a suggestion
    assert v["llm_role"] == "top" and applied["roles"] == 0
    assert v["llm_rotation_deg"] == 0


def test_apply_outline_hint_snaps_to_deterministic_contour_or_rejects(tmp_path: Path) -> None:
    proj = PlaneProject(tmp_path / "p", width_mm=100, depth_mm=60, height_mm=20)
    _side_image(tmp_path / "top.png")
    top = proj.add_photo(tmp_path / "top.png", role="top")
    det = [[0.0, 0.0], [100.0, 0.0], [100.0, 40.0], [90.0, 40.0], [90.0, 60.0], [0.0, 60.0]]
    top.update({"processed": True, "outline_mm": det, "outline_source": "auto_detail", "shared_outline": False, "plane_image": str(tmp_path / "top.png"), "image_px": [400, 260], "method": "calibrated_plan", "status": "ok"})
    # Points along the deterministic contour are accepted as a validation/snap refinement.
    pts_ok = [[0.2, 0.2], [99.8, 0.2], [99.8, 39.8], [90.1, 40.2], [90.0, 59.8], [0.1, 59.9]]
    used, diag = proj._apply_outline_hint(top, pts_ok)
    assert used and diag["used"] and diag["snapped"] >= 5
    assert len(top["outline_mm"]) >= 5 and top["outline_source"] == "llm_hint+contour_snap"
    # A plain rectangle (typical small-VLM hallucination) is rejected and geometry is unchanged.
    top["outline_mm"] = det
    used2, diag2 = proj._apply_outline_hint(top, [[0.0, 0.0], [100.0, 0.0], [100.0, 60.0], [0.0, 60.0]])
    assert not used2 and not diag2["used"]
    assert top["outline_mm"] == det


def test_guidance_and_thickness_defaults(tmp_path: Path) -> None:
    proj = PlaneProject(tmp_path / "p")
    assert abs(proj.board_thickness_mm - 1.6) < 1e-9
    _side_image(tmp_path / "top.png")
    top = proj.add_photo(tmp_path / "top.png", role="top")
    top.update({"processed": True, "outline_mm": [[0, 0], [55, 0], [55, 18], [0, 18]], "plane_image": str(tmp_path / "top.png"), "image_px": [400, 260], "method": "calibrated_plan", "status": "ok", "role_source": "manual"})
    g = proj.compute_guidance()
    codes = {x["code"] for x in g}
    assert "missing_bottom" in codes and "missing_front" in codes and "llm_hints_missing" in codes
    proj.rebuild_geometry(board_thickness_mm=1.2)
    assert abs(proj.board_thickness_mm - 1.2) < 1e-9
    reloaded = PlaneProject.from_dict(json.loads((proj.dir / "project.json").read_text()), tmp_path / "r")
    assert abs(reloaded.board_thickness_mm - 1.2) < 1e-9
    assert reloaded.guidance


@pytest.mark.skipif(not (FRONT.is_file() and BACK.is_file() and SIDE_FRONT.is_file() and SIDE_RIGHT.is_file()), reason="local multi-view photos are not committed")
def test_four_view_project_has_usb_connectors_and_exports(tmp_path: Path) -> None:
    proj = PlaneProject(tmp_path / "p", width_mm=55, depth_mm=18, height_mm=12)
    for path in (FRONT, BACK, SIDE_FRONT, SIDE_RIGHT):
        proj.add_photo(path)
    proj.classify_roles()
    roles = {v["name"]: v["role"] for v in proj.views}
    assert roles[FRONT.name] == "top" and roles[BACK.name] == "bottom"
    assert roles[SIDE_FRONT.name] == "front" and roles[SIDE_RIGHT.name] == "right"
    proj.process_all()
    top = proj.top_view()
    assert top is not None and top["method"] == "calibrated_plan"
    assert len(top["outline_mm"]) >= 4
    board = top["board"]
    assert board["outline_kind"] == "polygon" and board["outline_area_ratio"] >= 0.75
    conns = proj.top_connectors()
    labels = {c["label"]: c for c in conns}
    assert "USB-A" in labels and any("USB-C" in k for k in labels)
    usb_a = labels["USB-A"]
    assert usb_a["y_mm"] <= 0.2 and 12.0 <= usb_a["w_mm"] <= 20.0
    usb_c = next(c for c in conns if "USB-C" in c["label"])
    assert usb_c["y_mm"] <= 0.2 and 8.0 <= usb_c["w_mm"] <= 16.0
    assert usb_a["x_mm"] > usb_c["x_mm"]  # USB-A is right of USB-C on the top view

    # Top/bottom share one fused, mirrored outline with detailed corners.
    bottom = next(v for v in proj.views if v["role"] == "bottom")
    assert top["outline_source"] == "fused_top_bottom" and bottom["shared_outline"] is True
    assert len(top["outline_mm"]) >= 12 and len(bottom["outline_mm"]) == len(top["outline_mm"])
    assert top["metrics"]["outline_concave"] >= 1

    # Apply local-VLM view hints (roles stay deterministic; labels merge onto CV boxes).
    if VIEW_HINTS.is_file():
        applied = proj.apply_llm_hints(json.loads(VIEW_HINTS.read_text()))
        assert applied["views"] >= 4
        labels_after = {c["label"] for c in proj.top_connectors()}
        assert "USB-A" in labels_after and "USB-C" in labels_after
        assert any(c["source"] == "vlm+cv" for c in proj.top_connectors())
    # Cleaned-input view hints: misplaced duplicate USB-A and plain-rectangle
    # outline points are rejected with diagnostics, ignored elements recorded.
    clean_hints = ROOT / "fixtures" / "hints" / "view_hints_clean.json"
    if clean_hints.is_file():
        before_n = len(top["outline_mm"])
        applied2 = proj.apply_llm_hints(json.loads(clean_hints.read_text()))
        assert applied2["outline_points_views"] >= 2 and applied2["outline_points_used"] == 0
        assert applied2["ignored"] >= 3
        top_after = proj.top_view()
        assert len(top_after["outline_mm"]) == before_n >= 12
        assert top_after["metrics"]["llm_outline"]["used"] is False
        usb_a = [c for c in proj.top_connectors() if c["label"] == "USB-A"]
        assert len(usb_a) == 1  # no duplicate misplaced USB-A from VLM
        assert any("llm_filtered" == g["code"] for g in proj.guidance)

    files = proj.export_all(tmp_path / "export")
    assert set(files["planes"]) == {"top", "bottom", "front", "right"}
    ports = json.loads(Path(files["ports"]).read_text())["ports"]
    assert any(p["label"] == "USB-A" for p in ports)
    assert any("USB-C" in p["label"] for p in ports)
    # Enclosure wall cutouts preserve the exact top-view horizontal position.
    usb_a_port = next(p for p in ports if p["label"] == "USB-A")
    assert usb_a_port["wall"] in ("front", "back", "left", "right")
    assert usb_a_port["wall_rect_mm"][0] >= 0
    top_svg = Path(files["planes"]["top"]["svg"]).read_text()
    assert "USB-A" in top_svg and "-center" in top_svg
    doc = ezdxf.readfile(files["planes"]["top"]["dxf"])
    conns_dxf = [e for e in doc.modelspace().query("LWPOLYLINE") if e.dxf.layer == "CONNECTORS"]
    assert len(conns_dxf) >= 2
    # Front and right plane exports include cutout boxes.
    front_dxf = ezdxf.readfile(files["planes"]["front"]["dxf"])
    right_dxf = ezdxf.readfile(files["planes"]["right"]["dxf"])
    assert len([e for e in front_dxf.modelspace().query("LWPOLYLINE") if e.dxf.layer == "CONNECTORS"]) >= 2
    assert len([e for e in right_dxf.modelspace().query("LWPOLYLINE") if e.dxf.layer == "CONNECTORS"]) >= 1


def test_photos_orientation_is_applied_before_analysis_and_llm_input(tmp_path: Path) -> None:
    make_case(CASES["standard_100x65"], tmp_path / "synth", write_annotated=False)
    src = tmp_path / "synth" / "photo.jpg"
    original = Image.open(src).convert("RGB")
    # Save the source rotated 90° clockwise; a Photos-tab 90° CCW rotation recovers it.
    rotated = np.ascontiguousarray(np.rot90(np.asarray(original), k=-1))
    rotated_path = tmp_path / "rotated.jpg"
    Image.fromarray(rotated).save(rotated_path, quality=94)

    proj = PlaneProject(tmp_path / "p", width_mm=100.0, depth_mm=65.0, height_mm=20.0)
    view = proj.add_photo(rotated_path)
    proj.set_photo_orientation(view["id"], rotation_deg=90, flip_h=False)
    assert view["rotation_deg"] == 90 and view["orientation_source"] == "manual"
    oriented_preview = proj.oriented_photo_path(view["id"])
    assert Path(oriented_preview).is_file()
    assert Image.open(oriented_preview).size == original.size

    proj.process_all()
    view = proj.view(view["id"])
    assert view["role"] == "top" and view["processed"] and view["method"] == "calibrated_plan"
    # Manual orientation survives automatic role classification.
    assert int(view["rotation_deg"]) == 90 and view["orientation_source"] == "manual"
    # The cleaned LLM input is built from the correctly oriented padded photo.
    assert view.get("llm_input") and Path(view["llm_input"]).is_file()
    assert view.get("llm_padded") is True
    llm_img = Image.open(view["llm_input"])
    assert llm_img.width > llm_img.height  # 100x65 board + margin, not portrait
    assert view["preprocess"]["padded"] is True
    assert view["llm_origin_mm"] == [-20.0, -20.0]
    assert view["llm_size_mm"] == [140.0, 105.0]


def test_padded_llm_input_keeps_overhang_and_accepts_overhang_hint(tmp_path: Path) -> None:
    from suwmairka.geometry import apply_homography, board_to_image_homography
    from suwmairka.plane_project import plane_dims

    make_case(CASES["standard_100x65"], tmp_path / "synth", write_annotated=True)
    truth = json.loads((tmp_path / "synth" / "truth.json").read_text())
    corners = np.asarray(truth["corners_px"], dtype=np.float64)
    photo = Image.open(tmp_path / "synth" / "photo.jpg").convert("RGB")
    arr = np.asarray(photo).copy()
    h_board_to_img = board_to_image_homography(corners, 100.0, 65.0)
    # Draw a dark USB socket body just outside the PCB top edge (x=30..45, y=-8..-0.5 mm).
    socket_mm = [[30.0, -8.0], [45.0, -8.0], [45.0, -0.5], [30.0, -0.5]]
    socket_px = apply_homography(h_board_to_img, socket_mm)
    mask = np.zeros(arr.shape[:2], dtype=np.uint8)
    import cv2

    cv2.fillConvexPoly(mask, np.round(socket_px).astype(np.int32), 255)
    arr[mask > 0] = (32, 34, 38)
    photo_path = tmp_path / "top_with_overhang.jpg"
    Image.fromarray(arr).save(photo_path, quality=94)

    proj = PlaneProject(tmp_path / "p", width_mm=100.0, depth_mm=65.0, height_mm=20.0)
    top = proj.add_photo(photo_path, role="top")
    proj.process_all()
    top = proj.top_view()
    assert top is not None and top["processed"]
    # The LLM input uses the padded rectified photo (not the board-only crop).
    assert top.get("llm_padded") is True
    assert Path(top["llm_input"]).stat().st_size > 0
    llm_arr = np.asarray(Image.open(top["llm_input"]).convert("RGB"))
    padded_arr = np.asarray(Image.open(top["padded_plane_image"]).convert("RGB"))
    assert llm_arr.shape == padded_arr.shape
    assert top["llm_origin_mm"] == [-20.0, -20.0]
    assert top["llm_size_mm"] == [140.0, 105.0]
    # Pixels of the overhanging socket outside the PCB edge are retained in the LLM input.
    ox, oy, sw, sh = top["llm_origin_mm"] + top["llm_size_mm"]
    ih, iw = llm_arr.shape[:2]
    sx, sy = int((35.0 - ox) / sw * iw), int((-4.0 - oy) / sh * ih)
    assert float(np.mean(llm_arr[sy, sx].astype(float))) < 110.0

    # Hint in padded-canvas coordinates for the overhang socket is mapped to negative y_mm
    # and retained (evidence check uses real padded-photo pixels, not empty padding).
    x0 = (30.0 - ox) / sw * 1000.0
    y0 = (-8.0 - oy) / sh * 1000.0
    x1 = (45.0 - ox) / sw * 1000.0
    y1 = (-0.5 - oy) / sh * 1000.0
    hint = {
        "views": {
            photo_path.name: {
                "role": "top", "frame": "plane",
                "connectors": [
                    {"label": "USB-A overhang", "kind": "connector", "bbox_norm": [x0, y0, x1, y1], "confidence": 0.9}
                ],
            }
        }
    }
    applied = proj.apply_llm_hints(hint)
    assert applied["views"] == 1
    top = proj.top_view()
    over = [f for f in top["features"] if "overhang" in str(f.get("label", "")).lower()]
    assert over, "overhang connector hint should be kept"
    feat = over[0]
    assert feat["x_mm"] < 30.0 + 2.0 and feat["x_mm"] + feat["w_mm"] > 43.0
    assert feat["y_mm"] < -1.0  # outside the PCB top edge (y<0)
    assert feat["y_mm"] + feat["h_mm"] <= 0.5
    assert top["llm_input"] and Path(top["llm_input"]).is_file()
    # The exported top SVG keeps the overhanging connector.
    files = proj.export_all(tmp_path / "export")
    svg_text = Path(files["planes"]["top"]["svg"]).read_text()
    assert "USB-A overhang" in svg_text


def test_manual_side_orientation_survives_auto_role_classification(tmp_path: Path) -> None:
    side = tmp_path / "side.png"
    _side_image(side)
    arr = np.asarray(Image.open(side).convert("RGB"))
    rotated = np.ascontiguousarray(np.rot90(arr, k=-1))  # portrait; 90 CCW restores landscape
    rotated_path = tmp_path / "side_rotated.png"
    Image.fromarray(rotated).save(rotated_path)
    proj = PlaneProject(tmp_path / "p", width_mm=55, depth_mm=18, height_mm=12)
    v = proj.add_photo(rotated_path)
    proj.set_photo_orientation(v["id"], rotation_deg=90, flip_h=False)
    proj.process_all()
    v = proj.view(v["id"])
    assert v["role"] in ("front", "back", "left", "right")
    assert int(v["rotation_deg"]) == 90 and v["flip_h"] is False
    assert v["orientation_source"] == "manual"
    assert v["processed"] and v.get("llm_input") and Path(v["llm_input"]).is_file()


def test_outline_points_can_extend_into_padded_margin_with_edge_dimensions(tmp_path: Path) -> None:
    from suwmairka.plane_project import measure_outline_mm

    proj = PlaneProject(tmp_path / "p", width_mm=55, depth_mm=18, height_mm=12)
    blank = tmp_path / "blank.png"
    Image.new("RGB", (440, 144), (230, 230, 225)).save(blank)
    top = proj.add_photo(blank, role="top")
    bottom = proj.add_photo(blank, role="bottom")
    top.update({
        "processed": True, "outline_mm": [[0, 0], [55, 0], [55, 18], [0, 18]],
        "plane_image": str(blank), "image_px": [440, 144], "shared_outline": True,
        "metrics": {"outline_fusion": {"fused": True, "alignment": "flipx", "partner": bottom["id"]}},
    })
    bottom.update({
        "processed": True, "outline_mm": [[0, 0], [55, 0], [55, 18], [0, 18]],
        "plane_image": str(blank), "image_px": [440, 144], "plan_alignment": "flipx", "shared_outline": True,
    })
    # Move a corner outside the initially analysed PCB edge into the padded margin.
    poly = [[-5.0, -2.0], [60.0, -2.0], [60.0, 20.0], [-5.0, 20.0]]
    proj.update_outline(top["id"], poly)
    top_after = proj.view(top["id"])
    bottom_after = proj.view(bottom["id"])
    xs_top = [float(p[0]) for p in top_after["outline_mm"]]
    xs_bot = [float(p[0]) for p in bottom_after["outline_mm"]]
    assert min(xs_top) == pytest.approx(-5.0) and max(xs_top) == pytest.approx(60.0)
    # Bottom mirrors around W=55: top -5 -> bottom 60 and top 60 -> bottom -5.
    assert min(xs_bot) == pytest.approx(-5.0) and max(xs_bot) == pytest.approx(60.0)
    # Calculated dimensions of all edges / extents.
    meas = measure_outline_mm(top_after["outline_mm"])
    assert meas["width_mm"] == pytest.approx(65.0)
    assert meas["height_mm"] == pytest.approx(22.0)
    assert meas["edges_mm"] == pytest.approx([65.0, 22.0, 65.0, 22.0])
    assert meas["perimeter_mm"] == pytest.approx(174.0)
    assert top_after["outline_measurements"]["width_mm"] == pytest.approx(65.0)
    # Points beyond the padded margin are clamped to the editable limit, not the board edge.
    proj.update_outline(top["id"], [[-90.0, 0.0], [55.0, 0.0], [55.0, 18.0], [0.0, 18.0]])
    clamped_x = min(float(p[0]) for p in proj.view(top["id"])["outline_mm"])
    assert clamped_x == pytest.approx(-20.0)
    # Persists through reload.
    reloaded = PlaneProject.from_dict(json.loads((proj.dir / "project.json").read_text()), tmp_path / "reload")
    assert reloaded.view(top["id"])["outline_source"] == "manual_edit"
    assert min(float(p[0]) for p in reloaded.view(top["id"])["outline_mm"]) == pytest.approx(-20.0)


def test_rebuild_geometry_refits_manual_outline_to_requested_board_size(tmp_path: Path) -> None:
    make_case(CASES["standard_100x65"], tmp_path / "synth", write_annotated=False)
    proj = PlaneProject(tmp_path / "p", width_mm=100.0, depth_mm=65.0, height_mm=20.0)
    view = proj.add_photo(tmp_path / "synth" / "photo.jpg", role="top")
    proj.process_all()
    manual = [[-2.0, 0.0], [100.0, 0.0], [100.0, 65.0], [0.0, 65.0], [0.0, 5.0]]
    proj.update_outline(view["id"], manual)
    assert proj.view(view["id"])["outline_source"] == "manual_edit"
    assert proj.view(view["id"])["outline_measurements"]["width_mm"] == pytest.approx(102.0)
    proj.rebuild_geometry(width_mm=110.0, depth_mm=71.5, height_mm=20.0)
    after = proj.view(view["id"])
    assert after["outline_source"] == "manual_edit"
    assert len(after["outline_mm"]) == len(manual)
    # Applying board size refits the manual outline into 0..W, 0..D instead of
    # preserving an older margin overhang relative to the calibration frame.
    xs = [float(p[0]) for p in after["outline_mm"]]
    ys = [float(p[1]) for p in after["outline_mm"]]
    assert min(xs) == pytest.approx(0.0)
    assert max(xs) == pytest.approx(110.0)
    assert min(ys) == pytest.approx(0.0)
    assert max(ys) == pytest.approx(71.5)
    assert after["outline_measurements"]["width_mm"] == pytest.approx(110.0)
    assert after["outline_measurements"]["height_mm"] == pytest.approx(71.5)
    # Re-applying the same size also removes a prior overhang.
    proj.update_outline(view["id"], [[-1.5, 0.0], [111.0, 0.0], [111.0, 71.5], [0.0, 71.5]])
    assert proj.view(view["id"])["outline_measurements"]["width_mm"] == pytest.approx(112.5)
    proj.rebuild_geometry(width_mm=110.0, depth_mm=71.5, height_mm=20.0)
    reapplied = proj.view(view["id"])["outline_measurements"]
    assert reapplied["width_mm"] == pytest.approx(110.0)
    assert reapplied["height_mm"] == pytest.approx(71.5)
    assert max(reapplied["edges_mm"]) == pytest.approx(110.0)


def test_project_json_is_portable_and_saved_atomically(tmp_path: Path) -> None:
    proj = PlaneProject(tmp_path / "p", width_mm=55, depth_mm=18, height_mm=12)
    _side_image(tmp_path / "front.png")
    proj.add_photo(tmp_path / "front.png", role="front")
    proj.process_all()
    raw = (proj.dir / "project.json").read_text()
    data = json.loads(raw)
    assert str(tmp_path.resolve()) not in raw
    assert data["views"][0]["photo"].startswith("views/")
    assert not (proj.dir / "project.json.tmp").exists()
    reloaded = PlaneProject.from_dict(data, proj.dir)
    assert Path(reloaded.view("V1")["photo"]).is_file()
    assert Path(reloaded.view("V1")["plane_image"]).is_file()


def test_apply_llm_hints_preserves_connector_height_and_marks_vlm_outline_seed(tmp_path: Path) -> None:
    proj = _top_project(tmp_path)
    top = proj.top_view()
    assert top is not None
    # VLM outline seeding is only allowed when deterministic view quality is low.
    top["metrics"] = {**top.get("metrics", {}), "view_quality": {"overall": 0.2}}
    proj.save()
    f = top["features"][0]
    x0, y0 = f["x_mm"], f["y_mm"]
    x1, y1 = x0 + f["w_mm"], y0 + f["h_mm"]
    local_w, local_h = plane_dims("top", proj.width_mm, proj.depth_mm, proj.height_mm)
    ox, oy, sw, sh = proj._llm_frame_mm(top, local_w, local_h)
    hint = {
        "views": {
            Path(top["photo"]).name: {
                "role": "top", "frame": "plane",
                "outline_bbox_norm": [250, 250, 750, 750],
                "connectors": [{
                    "label": "USB-A",
                    "kind": "connector",
                    "bbox_norm": [
                        (x0 - ox) / sw * 1000, (y0 - oy) / sh * 1000,
                        (x1 - ox) / sw * 1000, (y1 - oy) / sh * 1000,
                    ],
                    "height_mm": 11.5,
                    "confidence": 0.9,
                }],
            }
        }
    }
    applied = proj.apply_llm_hints(hint)
    top = proj.top_view()
    assert top is not None
    renamed = [p for p in top["features"] if p["label"] == "USB-A"]
    assert renamed and math.isclose(float(renamed[0]["height_mm"]), 11.5)
    assert applied.get("outline_bbox_used", 0) >= 1
    assert top["outline_source"] == "vlm_assisted"


def test_apply_part_hints_merges_and_keeps_manual_parts(tmp_path: Path) -> None:
    proj = _top_project(tmp_path)
    top = proj.top_view()
    assert top is not None
    feats = top["features"]
    assert len(feats) >= 2
    manual = feats[1]
    proj.update_features(top["id"], [
        dict(feats[0]),
        {**manual, "label": "Keep me", "source": "manual", "confirmed": True},
    ])
    t = proj.top_view()["features"][0]
    hint = {
        "schema": "suwmairka.part_hints.v1",
        "views": {
            top["name"]: {
                "hints": [{
                    "label": "USB-A",
                    "kind": "connector",
                    "bbox_mm": [t["x_mm"], t["y_mm"], t["x_mm"] + t["w_mm"], t["y_mm"] + t["h_mm"]],
                    "height_mm": 12.0,
                    "confidence": 0.9,
                }]
            }
        },
    }
    applied = proj.apply_part_hints(hint)
    assert applied["views"] == 1 and applied["features"] >= 1
    top = proj.top_view()
    assert any(f["label"] == "USB-A" and f["source"] == "vlm+cv" and f["confirmed"] is False for f in top["features"])
    kept = [f for f in top["features"] if f["label"] == "Keep me"]
    assert kept and kept[0]["confirmed"] is True
    # Manual feature stays even when a contradictory hint targets its box.
    assert proj.top_view()["features"] == top["features"]


def test_silkscreen_designator_cross_reference_annotates_nearest_part_once(tmp_path: Path) -> None:
    proj = PlaneProject(tmp_path / "p", width_mm=55.0, depth_mm=18.0, height_mm=12.0)
    top_img = tmp_path / "top.png"
    Image.new("RGB", (400, 260), (230, 230, 225)).save(top_img)
    top = proj.add_photo(top_img, role="top")
    proj.views[0].update({
        "processed": True,
        "outline_mm": [[0.0, 0.0], [55.0, 0.0], [55.0, 18.0], [0.0, 18.0]],
        "plane_image": str(top_img),
        "image_px": [400, 260],
        "method": "calibrated_plan",
        "status": "ok",
    })
    proj.views[0]["features"] = proj._retag_features(proj.views[0], [
        {"id": "C1", "kind": "connector", "label": "USB-A", "x_mm": 29.0, "y_mm": 0.0, "w_mm": 14.0, "h_mm": 6.0, "height_mm": 12.0, "source": "cv", "confirmed": False},
    ])
    (proj.dir / "hints.json").write_text(json.dumps({"labels": ["J3"]}))
    (proj.dir / "guided_hints_details.json").write_text(json.dumps({
        "views": [{"name": "view_1", "targeted_refinement": {"boxes_normalized_0_1000": {"J3": [600, 100, 700, 220]}}}]
    }))
    assert proj.apply_silkscreen_cross_reference() == 1
    feat = proj.view("V1")["features"][0]
    assert feat["label"] == "USB-A (J3)" and feat["designator"] == "J3"
    # Second pass must not annotate the same part again.
    assert proj.apply_silkscreen_cross_reference() == 0


def test_apply_llm_hints_ignores_empty_views_and_preserves_manual_features(tmp_path: Path) -> None:
    proj = PlaneProject(tmp_path / "p", width_mm=55, depth_mm=18, height_mm=12)
    _side_image(tmp_path / "front.png")
    proj.add_photo(tmp_path / "front.png", role="front")
    proj.process_all()
    v = proj.view("V1")
    proj.update_features("V1", [{"id": "C1", "kind": "connector", "label": "Keep", "x_mm": 3, "y_mm": 2, "w_mm": 8, "h_mm": 4, "height_mm": 5, "source": "manual", "confirmed": True}])
    applied = proj.apply_llm_hints({"views": {"": {"role": "top"}}})
    assert applied["views"] == 0
    assert proj.view("V1")["features"][0]["label"] == "Keep"
    assert proj.view("V1")["role"] == "front"
