"""Deterministic enclosure plane detection, hint boundary, validation and OBJ export."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from suwmairka.export import export_obj
from suwmairka.planes import (
    detect_planes,
    foreground_hint_mask,
    merge_plane_hints,
    parse_part_hints,
    validate_plane_layout,
)

ROOT = Path(__file__).resolve().parents[1]


def _board_image() -> np.ndarray:
    """50 x 20 mm green board at 4 px/mm with a top connector and an internal IC."""
    img = np.zeros((80, 200, 3), dtype=np.uint8)
    img[:] = (30, 120, 65)  # green solder mask
    # silver connector touching the top edge
    cv2.rectangle(img, (88, 0), (152, 20), (185, 188, 190), -1)
    # dark IC package inside the board
    cv2.rectangle(img, (28, 32), (52, 56), (38, 38, 44), -1)
    # small bright component
    cv2.rectangle(img, (160, 34), (174, 46), (200, 170, 80), -1)
    return img


def test_detect_planes_finds_connector_ic_and_components() -> None:
    img = _board_image()
    planes = detect_planes(img, 50.0, 20.0, 4.0, 4.0)
    assert planes, "expected deterministic planes"
    by_kind = {}
    for p in planes:
        by_kind.setdefault(p["kind"], []).append(p)
    assert "connector" in by_kind and "ic" in by_kind
    conn = by_kind["connector"][0]
    assert conn["id"].startswith("P")
    assert conn["y_mm"] == 0.0
    assert conn["height_mm"] >= 3.0
    assert conn["source"] == "cv" and conn["confirmed"] is False
    ic = by_kind["ic"][0]
    assert 5.0 <= ic["x_mm"] <= 15.0 and 5.0 <= ic["y_mm"] <= 16.0
    assert ic["height_mm"] <= 4.0
    for p in planes:
        assert p["x_mm"] >= 0 and p["y_mm"] >= 0
        assert p["x_mm"] + p["w_mm"] <= 50.01 and p["y_mm"] + p["h_mm"] <= 20.01


def test_parse_part_hints_salvages_truncated_looping_output_and_clips_boxes() -> None:
    raw = (
        '[{"label":"USB-A","kind":"connector","bbox":[500,0,900,300],"confidence":0.9},'
        '{"label":"USB-A","kind":"connector","bbox":[500,0,900,300],"confidence":0.9},'
        '{"label":"inductor","kind":"shielded","bbox":[-50,280,450,1100],"confidence":0.8},'
        '{"label":"bad","kind":"ic","bbox":[10,10,5,5]},'
        '{"label":"cut","bbox":[0,0]'
    )
    hints = parse_part_hints(raw, 55.0, 18.0)
    assert [h["label"] for h in hints] == ["USB-A", "inductor"]
    assert hints[0]["bbox_mm"] == [27.5, 0.0, 49.5, 5.4]
    assert hints[1]["bbox_mm"] == [0.0, 5.04, 24.75, 18.0]
    assert all(h["source"] == "vlm_hint" for h in hints)
    assert parse_part_hints("not json", 55, 18) == []


def test_parse_part_hints_keeps_bounded_height_mm() -> None:
    raw = (
        '[{"label":"USB-A","kind":"connector","bbox":[500,0,900,300],"height_mm":12.5},'
        '{"label":"IC","kind":"ic","bbox":[100,200,300,400],"height_mm":999}]'
    )
    hints = parse_part_hints(raw, 55.0, 18.0)
    assert hints[0]["height_mm"] == 12.5
    assert "height_mm" not in hints[1]


def test_committed_local_vlm_part_hint_artifacts_are_valid() -> None:
    back = json.loads((ROOT / "fixtures" / "hints" / "plane_hints_back.json").read_text())
    front = json.loads((ROOT / "fixtures" / "hints" / "plane_hints_front.json").read_text())
    assert back["schema"] == "suwmairka.part_hints.v1"
    assert back["used_for_geometry"] is False and back["human_confirmation_required"] is True
    back_hints = parse_part_hints(back["raw_response"], 55.0, 18.0)
    labels = {h["label"].lower() for h in back_hints}
    assert {"usb-a", "usb-c", "inductor", "ic"} <= labels
    front_hints = parse_part_hints(front["raw_response"], 55.0, 18.0)
    assert any(h["label"].lower() == "usb-a" for h in front_hints)


def test_merge_plane_hints_renames_overlap_and_rejects_contained_duplicates() -> None:
    detected = [
        {"id": "P1", "kind": "connector", "label": "Connector", "x_mm": 29.0, "y_mm": 0.0, "w_mm": 17.0, "h_mm": 8.0,
         "z_mm": 0.0, "height_mm": 6.0, "confidence": 0.7, "source": "cv", "confirmed": False},
        {"id": "P2", "kind": "component", "label": "Component", "x_mm": 5.0, "y_mm": 5.0, "w_mm": 10.0, "h_mm": 6.0,
         "z_mm": 0.0, "height_mm": 2.0, "confidence": 0.5, "source": "cv", "confirmed": False},
    ]
    hints = [
        {"label": "USB-A", "kind": "connector", "bbox_mm": [31.0, 0.0, 45.0, 6.0], "confidence": 0.95},
        {"label": "micro-USB", "kind": "connector", "bbox_mm": [31.0, 0.0, 45.0, 6.0], "confidence": 0.8},
        {"label": "JST", "kind": "connector", "bbox_mm": [37.0, 4.0, 45.0, 6.0], "confidence": 0.6},
    ]
    merged = merge_plane_hints(detected, hints, 55.0, 18.0)
    assert len(merged) == 2
    p1 = next(p for p in merged if p["id"] == "P1")
    assert p1["label"] == "USB-A" and p1["kind"] == "connector"
    assert p1["source"] == "vlm+cv" and p1["confirmed"] is False
    assert p1["x_mm"] == 29.0  # CV geometry kept, only semantic label adopted


def test_merge_plane_hints_splits_merged_cv_plane_when_hints_cover_parts() -> None:
    detected = [
        {"id": "P1", "kind": "shielded", "label": "Shielded part", "x_mm": 10.0, "y_mm": 0.0, "w_mm": 16.0, "h_mm": 17.0,
         "z_mm": 0.0, "height_mm": 4.0, "confidence": 0.6, "source": "cv", "confirmed": False},
    ]
    hints = [
        {"label": "USB-A", "kind": "connector", "bbox_mm": [12.0, 0.0, 24.0, 5.0], "confidence": 0.95},
        {"label": "inductor", "kind": "shielded", "bbox_mm": [13.0, 5.0, 24.0, 17.5], "confidence": 0.9},
    ]
    img = _board_image()
    mask = foreground_hint_mask(img, 4.0, 4.0)
    merged = merge_plane_hints(detected, hints, 55.0, 18.0, snap_mask=mask, scale_x=4.0, scale_y=4.0)
    assert len(merged) == 2
    labels = {p["label"] for p in merged}
    assert labels == {"USB-A", "inductor"}
    assert all(p["source"] == "vlm+cv" for p in merged)
    ids = [p["id"] for p in merged]
    assert len(ids) == len(set(ids))


def test_validate_plane_layout_rejects_bad_bounds_duplicates_and_short_dimensions() -> None:
    good = {"id": "P1", "kind": "connector", "label": "USB-A", "x_mm": 1, "y_mm": 1, "w_mm": 5, "h_mm": 3, "height_mm": 12}
    out = validate_plane_layout([good], 50.0, 20.0)
    assert out[0]["height_mm"] == 12.0
    # Connectors/parts may overhang the PCB edge (e.g. USB-A shell), but not
    # by an absurd amount.
    overhang = validate_plane_layout([{**good, "x_mm": -2.0, "w_mm": 7.0, "y_mm": 18.0, "h_mm": 4.0}], 50.0, 20.0)
    assert overhang[0]["x_mm"] == -2.0 and overhang[0]["y_mm"] + overhang[0]["h_mm"] == 22.0
    with pytest.raises(ValueError, match="outside"):
        validate_plane_layout([{**good, "x_mm": 120.0}], 50.0, 20.0)
    with pytest.raises(ValueError, match="at least 0.2"):
        validate_plane_layout([{**good, "w_mm": 0.1}], 50.0, 20.0)
    with pytest.raises(ValueError, match="duplicate"):
        validate_plane_layout([good, dict(good)], 50.0, 20.0)
    with pytest.raises(ValueError, match="height_mm"):
        validate_plane_layout([{**good, "height_mm": -1}], 50.0, 20.0)


def test_export_obj_contains_pcb_holes_and_part_boxes_in_y_up_frame(tmp_path: Path) -> None:
    report = {
        "board": {"width_mm": 20.0, "height_mm": 10.0, "outline_kind": "rectangle"},
        "holes": [{"id": "H1", "x_mm": 3.0, "y_mm": 2.0, "diameter_mm": 2.0}],
        "planes": [
            {"id": "P1", "kind": "connector", "label": "USB-A", "x_mm": 4.0, "y_mm": 1.0,
             "w_mm": 6.0, "h_mm": 4.0, "z_mm": 0.0, "height_mm": 5.0},
            {"id": "P2", "kind": "component", "label": "Zero", "x_mm": 1.0, "y_mm": 1.0,
             "w_mm": 1.0, "h_mm": 1.0, "z_mm": 0.0, "height_mm": 0.0},
        ],
        "board_thickness_mm": 1.6,
    }
    path = export_obj(report, tmp_path / "enclosure.obj")
    text = path.read_text()
    assert text.startswith("# Suwmairka enclosure model")
    assert "g PCB" in text and "g HOLES" in text and "g PART_P1" in text
    assert "PART_P2" not in text  # zero-height keepout/plane is not meshed
    verts = []
    for line in text.splitlines():
        if line.startswith("v "):
            verts.append(tuple(float(v) for v in line.split()[1:4]))
    assert verts
    zs = [v[2] for v in verts]
    assert min(zs) == pytest.approx(-1.6)
    assert max(zs) == pytest.approx(5.0)
    ys = [v[1] for v in verts]
    assert max(ys) == pytest.approx(10.0) and min(ys) >= 0.0
    faces = [line for line in text.splitlines() if line.startswith("f ")]
    assert faces and all(len(f.split()) >= 4 for f in faces)
