"""Side-view wall/role classification and z-axis connector height calibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from pcbrebuild.plane_project import PlaneProject


def _manual_top_project(out: Path, *, width: float = 100.0, depth: float = 65.0) -> tuple[PlaneProject, Path]:
    out.mkdir(parents=True, exist_ok=True)
    top_img = out / "top.png"
    Image.new("RGB", (1000, 650), (40, 120, 80)).save(top_img)
    proj = PlaneProject(out / "proj", width_mm=width, depth_mm=depth, height_mm=20.0)
    proj.add_photo(top_img, role="top")
    top = proj.view("V1")
    rect = [[0.0, 0.0], [width, 0.0], [width, depth], [0.0, depth]]
    top.update({
        "processed": True,
        "status": "ok",
        "method": "calibrated_plan",
        "outline_mm": rect,
        "plane_image": str(top_img),
        "image_px": [1000, 650],
        "outline_source": "auto",
        "shared_outline": False,
        "metrics": {},
        "board": {
            "outline_kind": "polygon",
            "outline_mm": rect,
            "width_mm": width,
            "height_mm": depth,
            "rectified_px_per_mm": [10.0, 10.0],
            "holes": [],
            "hole_candidates": [],
            "edge_support": [],
        },
    })
    top["features"] = proj._retag_features(top, [
        {"kind": "connector", "label": "USB-A", "x_mm": 10.0, "y_mm": 0.0, "w_mm": 20.0, "h_mm": 5.0, "height_mm": 6.0, "source": "cv"},
        {"kind": "connector", "label": "USB-C", "x_mm": 60.0, "y_mm": 0.0, "w_mm": 10.0, "h_mm": 4.0, "height_mm": 3.0, "source": "cv"},
    ])
    return proj, top_img


def _front_side_image(path: Path, *, width_mm: float = 100.0) -> None:
    """Clean synthetic edge-on front wall: 10 px/mm, slab 1.6 mm, connectors above."""
    scale = 10.0
    x0 = 100
    slab_y = 260.0
    slab_h = 1.6 * scale
    im = Image.new("RGB", (1200, 360), (238, 236, 232))
    dr = ImageDraw.Draw(im)
    dr.rectangle([x0, int(slab_y), int(x0 + width_mm * scale), int(slab_y + slab_h) - 1], fill=(45, 95, 70))
    # USB-A x 10..30 mm, 4 mm above board top.
    dr.rectangle([int(x0 + 10 * scale), int(slab_y - 4 * scale), int(x0 + 30 * scale), int(slab_y)], fill=(195, 85, 70))
    # USB-C x 60..70 mm, 2 mm above board top.
    dr.rectangle([int(x0 + 60 * scale), int(slab_y - 2 * scale), int(x0 + 70 * scale), int(slab_y)], fill=(70, 120, 195))
    im.save(path)


def test_side_view_calibrates_z_heights_and_ports(tmp_path: Path) -> None:
    proj, _ = _manual_top_project(tmp_path)
    side = tmp_path / "front.png"
    _front_side_image(side)
    proj.add_photo(side, role="front")
    proj.view("V2")["role_source"] = "manual"
    proj.process_all()

    side_v = proj.view("V2")
    sa = side_v.get("side_analysis") or {}
    assert sa.get("status") == "ok"
    assert abs(float(sa.get("px_per_mm", 0.0)) - 10.0) < 0.6
    assert sa.get("slab_thickness_mm") is not None and abs(float(sa["slab_thickness_mm"]) - 1.6) < 0.25
    segs = {s["label"]: s for s in sa.get("segments") or []}
    assert set(segs) == {"USB-A", "USB-C"}
    assert abs(segs["USB-A"]["height_mm"] - 4.0) < 0.5
    assert abs(segs["USB-C"]["height_mm"] - 2.0) < 0.5
    assert proj.thickness_measured_mm is not None

    parts = {p["label"]: p for p in proj.joint_parts() if p["kind"] == "connector"}
    assert parts["USB-A"]["height_source"] == "side_view"
    assert abs(parts["USB-A"]["height_mm"] - 4.0) < 0.5
    assert parts["USB-C"]["height_source"] == "side_view"
    assert abs(parts["USB-C"]["height_mm"] - 2.0) < 0.5

    files = proj.export_all(tmp_path / "export")
    ports = {p["label"]: p for p in __import__("json").loads(Path(files["ports"]).read_text())["ports"]}
    assert abs(ports["USB-A"]["height_mm"] - parts["USB-A"]["height_mm"]) < 1e-6
    obj = Path(files["obj"]).read_text()
    assert "CONNECTOR_top" in obj


def test_rotated_side_photo_is_auto_oriented_and_manual_height_wins(tmp_path: Path) -> None:
    proj, _ = _manual_top_project(tmp_path)
    side = tmp_path / "front.png"
    _front_side_image(side)
    rotated = tmp_path / "front_rotated.png"
    Image.open(side).rotate(90, expand=True).save(rotated)
    proj.add_photo(rotated, role="back")
    v = proj.view("V2")
    v["role_source"] = "auto"
    proj.process_all()

    # Content matching assigns the rotated portrait photo to the front wall and
    # rotates it landscape instead of leaving the ordered 'back' guess.
    assert v["role"] == "front"
    assert int(v.get("rotation_deg") or 0) in (90, 270)
    sa = v.get("side_analysis") or {}
    assert sa.get("status") == "ok"
    segs = {s["label"]: s for s in sa.get("segments") or []}
    assert abs(segs["USB-A"]["height_mm"] - 4.0) < 0.6
    assert abs(segs["USB-C"]["height_mm"] - 2.0) < 0.6

    # Manual/confirmed connector height is never overwritten by side analysis.
    top = proj.top_view()
    for f in top["features"]:
        if f["label"] == "USB-A":
            f["height_mm"] = 7.5
            f["height_source"] = "manual"
            f["confirmed"] = True
    proj.analyze_side_views()
    parts = {p["label"]: p for p in proj.joint_parts() if p["kind"] == "connector"}
    assert parts["USB-A"]["height_mm"] == 7.5
    assert parts["USB-A"].get("height_source") == "manual"
    assert abs(parts["USB-C"]["height_mm"] - 2.0) < 0.6


def test_bottom_side_connector_is_measured_below_the_slab(tmp_path: Path) -> None:
    proj, _ = _manual_top_project(tmp_path)
    top = proj.top_view()
    top["features"] = []
    # Bottom-only connector; seen from the bottom view (flipx): top-frame
    # x=40..50 maps to bottom-local x=50..60.
    img = tmp_path / "bottom.png"
    Image.new("RGB", (1000, 650), (40, 120, 80)).save(img)
    proj.add_photo(img, role="bottom")
    bottom = proj.view("V2")
    rect = [[0.0, 0.0], [100.0, 0.0], [100.0, 65.0], [0.0, 65.0]]
    bottom.update({
        "processed": True, "status": "ok", "method": "calibrated_plan", "outline_mm": rect,
        "plane_image": str(img), "image_px": [1000, 650], "outline_source": "auto", "shared_outline": True,
        "metrics": {"outline_fusion": {"fused": True, "alignment": "flipx"}}, "board": {"outline_kind": "polygon", "outline_mm": rect, "width_mm": 100.0, "height_mm": 65.0, "holes": [], "hole_candidates": [], "edge_support": [], "rectified_px_per_mm": [10.0, 10.0]},
    })
    bottom["features"] = proj._retag_features(bottom, [
        {"kind": "connector", "label": "Bottom JST", "x_mm": 50.0, "y_mm": 61.0, "w_mm": 10.0, "h_mm": 4.0, "height_mm": 3.0, "source": "cv"},
    ])
    # Back wall side view: slab at y=260..276, connector below slab by 30px = 3mm.
    side = tmp_path / "back.png"
    scale = 10.0
    im = Image.new("RGB", (1200, 420), (238, 236, 232))
    dr = ImageDraw.Draw(im)
    dr.rectangle([100, 260, 1100, int(260 + 1.6 * scale) - 1], fill=(45, 95, 70))
    # Back wall mirrored: top-frame x=40..50 -> back u = 100 - 50 .. 100 - 40 = 50..60.
    dr.rectangle([int(100 + 50 * scale), 276, int(100 + 60 * scale), 276 + int(3.0 * scale)], fill=(70, 120, 195))
    im.save(side)
    proj.add_photo(side, role="back")
    proj.view("V3")["role_source"] = "manual"
    proj.process_all()

    sa = proj.view("V3").get("side_analysis") or {}
    assert sa.get("status") == "ok"
    segs = sa.get("segments") or []
    assert segs and segs[0]["label"] == "Bottom JST"
    assert abs(float(segs[0]["height_mm"]) - 3.0) < 0.6
    part = next(p for p in proj.joint_parts() if p["label"] == "Bottom JST")
    assert part["side"] == "bottom"
    assert part.get("height_source") == "side_view"


def test_side_plane_image_preserves_photo_aspect_ratio(tmp_path: Path) -> None:
    from PIL import Image as PILImage
    import numpy as np

    # Side photo with a dark 200x80 rectangular foreground block on paper;
    # a wrong stretch to 55x12 plane aspect would turn its 2.5 ratio into 4.58.
    img = PILImage.new("RGB", (900, 500), (240, 238, 234))
    dr = ImageDraw.Draw(img)
    dr.rectangle([200, 210, 400, 290], fill=(38, 42, 48))
    path = tmp_path / "block.png"
    img.save(path)
    proj = PlaneProject(tmp_path / "p", width_mm=55, depth_mm=18, height_mm=12)
    proj.add_photo(path, role="back")
    proj.process_all()
    v = proj.view("V1")
    arr = np.asarray(PILImage.open(v["plane_image"]).convert("RGB"))
    dark = (arr[..., 0] < 90) & (arr[..., 1] < 90) & (arr[..., 2] < 90)
    ys, xs = np.where(dark)
    assert xs.size > 100
    ratio = (xs.max() - xs.min() + 1) / float(ys.max() - ys.min() + 1)
    assert 2.0 < ratio < 3.0  # ~2.5, not stretched to the 4.58 plane aspect


def test_back_role_with_manual_90_rotation_stays_upright_and_unstretched(tmp_path: Path) -> None:
    # Landscape side photo: red block on the left, blue block on the right.
    im = Image.new("RGB", (800, 420), (240, 238, 234))
    dr = ImageDraw.Draw(im)
    dr.rectangle([100, 170, 740, 250], fill=(45, 50, 55))
    dr.rectangle([140, 150, 260, 250], fill=(200, 50, 50))
    dr.rectangle([520, 150, 640, 250], fill=(50, 80, 200))
    landscape = np.asarray(im)
    rotated = tmp_path / "side_portrait.png"
    Image.fromarray(np.ascontiguousarray(np.rot90(landscape, k=-1))).save(rotated)
    proj = PlaneProject(tmp_path / "p", width_mm=55, depth_mm=18, height_mm=12)
    view = proj.add_photo(rotated, role="front")
    # Analyze Apply: role Back + 90° rotation in one operation.
    proj.apply_view_role_transform(view["id"], "back", 90, False)
    view = proj.view(view["id"])
    assert view["role"] == "back" and int(view["rotation_deg"]) == 90 and view["orientation_source"] == "manual"
    arr = np.asarray(Image.open(view["plane_image"]).convert("RGB"))
    red = (arr[..., 0] > 140) & (arr[..., 1] < 120) & (arr[..., 2] < 120)
    blue = (arr[..., 2] > 120) & (arr[..., 0] < 120) & (arr[..., 1] < 140)
    assert red.sum() > 1000 and blue.sum() > 1000
    red_x = float(np.where(red)[1].mean())
    blue_x = float(np.where(blue)[1].mean())
    assert red_x < blue_x  # red left / blue right, not scrambled or flipped by accident
    red_w = int(np.where(red)[1].max() - np.where(red)[1].min() + 1)
    red_h = int(np.where(red)[0].max() - np.where(red)[0].min() + 1)
    assert 0.8 < red_w / float(red_h) < 1.25  # original red block is square
