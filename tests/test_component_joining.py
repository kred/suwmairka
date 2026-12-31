"""Tests for multi-view component joining enhancements (docs/COMPONENT_JOINING_PLAN.md).

Covers:
  - merge_plane_hints deduplicates overlapping LLM-only planes in the same call
  - _compat area-ratio gate blocks body-vs-solder-pad false merges
  - _compat merges through-hole components with similar area across sides
  - _compat uses LLM mount_side hints (block same-side, relax edge/through)
  - joint_parts annotates groups with mount_side
  - PART_HINT_PROMPT and parse_part_hints handle mount_side
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from suwmairka.plane_project import PlaneProject
from suwmairka.planes import (
    CROSS_SIDE_CONFIRM_PROMPT,
    PART_HINT_PROMPT,
    merge_plane_hints,
    parse_part_hints,
)


def _make_plan_project(tmp_path: Path, width_mm: float = 55.0, depth_mm: float = 18.0):
    proj = PlaneProject(tmp_path / "p", width_mm=width_mm, depth_mm=depth_mm, height_mm=12.0)
    img = tmp_path / "blank.png"
    # Green solder-mask board so solder-mask based outline helpers have evidence.
    Image.new("RGB", (440, 144), (24, 128, 58)).save(img)
    return proj, img


def _plan_view(proj: PlaneProject, img: Path, role: str, features: list[dict], alignment: str = "same"):
    view = proj.add_photo(img, role=role)
    view.update({
        "processed": True,
        "plane_image": str(img),
        "outline_mm": [[0, 0], [proj.width_mm, 0], [proj.width_mm, proj.depth_mm], [0, proj.depth_mm]],
        "metrics": {"outline_fusion": {"fused": True, "alignment": alignment, "partner": None}},
        "plan_alignment": alignment,
        "board": {
            "outline_kind": "polygon",
            "outline_mm": [[0, 0], [proj.width_mm, 0], [proj.width_mm, proj.depth_mm], [0, proj.depth_mm]],
            "width_mm": proj.width_mm,
            "height_mm": proj.depth_mm,
            "rectified_px_per_mm": [8.0, 8.0],
            "holes": [],
            "hole_candidates": [],
            "edge_support": [],
        },
    })
    view["features"] = proj._retag_features(view, features)
    return view


# ---------------------------------------------------------------------------
# Step 1: merge_plane_hints dedup
# ---------------------------------------------------------------------------

def test_merge_plane_hints_deduplicates_llm_duplicates() -> None:
    """Five overlapping LLM detections of the same connector must produce <= 2 features."""
    cv = [{
        "id": "P1", "x_mm": 50.0, "y_mm": 8.0, "w_mm": 5.0, "h_mm": 8.0,
        "kind": "connector", "label": "JST", "height_mm": 6.0,
        "source": "cv", "confirmed": False, "confidence": 0.8,
    }]
    hints = [
        {
            "kind": "connector", "label": "JST/header",
            "bbox_mm": [49.5 + i * 0.3, 7.8, 55.0 + i * 0.3, 16.0],
            "confidence": 0.7,
        }
        for i in range(5)
    ]
    result = merge_plane_hints(cv, hints, 55.0, 18.0)
    jst_features = [
        f for f in result
        if "jst" in str(f.get("label", "")).lower() or "connector" in str(f.get("kind", "")).lower()
    ]
    assert len(jst_features) <= 2, (
        f"Expected <= 2 JST features after dedup; got {len(jst_features)}: "
        f"{[(f.get('label'), f.get('source')) for f in jst_features]}"
    )


def test_merge_plane_hints_dedups_vlm_only_planes() -> None:
    """Two overlapping VLM-only boxes (no CV plane) collapse into one VLM plane."""
    hints = [
        {"kind": "connector", "label": "USB-C", "bbox_mm": [10.0, 0.0, 21.0, 5.0], "confidence": 0.8},
        {"kind": "connector", "label": "USB-C", "bbox_mm": [10.5, 0.2, 21.5, 5.2], "confidence": 0.7},
    ]
    result = merge_plane_hints([], hints, 55.0, 18.0)
    assert len(result) == 1, f"Duplicate VLM-only boxes should collapse; got {len(result)}"


# ---------------------------------------------------------------------------
# Step 2: _compat area-ratio gate / through-hole merge
# ---------------------------------------------------------------------------

def test_compat_area_ratio_gate_blocks_body_pad_merge(tmp_path: Path) -> None:
    """Large IC top (8x8=64mm2) must NOT merge with its tiny bottom solder pads (2x2=4mm2)."""
    proj, img = _make_plan_project(tmp_path)
    _plan_view(proj, img, "top", [
        {"id": "F1", "n": 1, "label": "large IC", "kind": "ic",
         "x_mm": 20.0, "y_mm": 5.0, "w_mm": 8.0, "h_mm": 8.0,
         "confirmed": False, "source": "cv"},
    ])
    _plan_view(proj, img, "bottom", [
        {"id": "F1", "n": 1, "label": "large IC", "kind": "ic",
         "x_mm": 22.0, "y_mm": 7.0, "w_mm": 2.0, "h_mm": 2.0,
         "confirmed": False, "source": "cv"},
    ])
    parts = proj.joint_parts()
    assert len(parts) == 2, (
        f"IC body and pad must NOT be merged; got {len(parts)} groups: "
        f"{[(p.get('label'), p.get('seen_from_both_sides')) for p in parts]}"
    )


def test_compat_through_hole_merges_at_similar_area(tmp_path: Path) -> None:
    """Through-hole cap (12x12 top, 10x10 bottom) at same position must merge."""
    proj, img = _make_plan_project(tmp_path)
    _plan_view(proj, img, "top", [
        {"id": "F1", "n": 1, "label": "capacitor", "kind": "component",
         "x_mm": 10.0, "y_mm": 5.0, "w_mm": 12.0, "h_mm": 12.0,
         "confirmed": False, "source": "cv"},
    ])
    _plan_view(proj, img, "bottom", [
        {"id": "F1", "n": 1, "label": "capacitor", "kind": "component",
         "x_mm": 11.0, "y_mm": 6.0, "w_mm": 10.0, "h_mm": 10.0,
         "confirmed": False, "source": "cv"},
    ])
    parts = proj.joint_parts()
    assert len(parts) == 1, f"Through-hole cap must merge across top/bottom; got {len(parts)} groups"
    assert parts[0].get("seen_from_both_sides") is True
    assert parts[0].get("mount_side") == "through_hole"


def test_compat_edge_connector_still_merges(tmp_path: Path) -> None:
    """Edge-overhanging JST connectors at the edge still merge across sides."""
    proj, img = _make_plan_project(tmp_path)
    _plan_view(proj, img, "top", [
        {"id": "F1", "n": 1, "label": "JST / header", "kind": "connector",
         "x_mm": 53.0, "y_mm": 8.0, "w_mm": 5.0, "h_mm": 8.0,
         "confirmed": False, "source": "cv"},
    ])
    _plan_view(proj, img, "bottom", [
        {"id": "F1", "n": 1, "label": "JST / header", "kind": "connector",
         "x_mm": 53.0, "y_mm": 8.0, "w_mm": 5.0, "h_mm": 8.0,
         "confirmed": False, "source": "cv"},
    ])
    parts = proj.joint_parts()
    assert len(parts) == 1
    assert parts[0].get("mount_side") == "edge"


# ---------------------------------------------------------------------------
# Step 3: mount_side classification on joint_parts()
# ---------------------------------------------------------------------------

def test_mount_side_classification(tmp_path: Path) -> None:
    """mount_side field is set correctly on joint_parts() output."""
    proj, img = _make_plan_project(tmp_path)
    _plan_view(proj, img, "top", [
        # Edge-overhanging USB-C
        {"id": "F1", "n": 1, "label": "USB-C", "kind": "connector",
         "x_mm": 5.0, "y_mm": -4.0, "w_mm": 11.0, "h_mm": 5.0,
         "confirmed": False, "source": "cv"},
        # Interior SMD component
        {"id": "F2", "n": 2, "label": "IC", "kind": "ic",
         "x_mm": 25.0, "y_mm": 8.0, "w_mm": 7.0, "h_mm": 7.0,
         "confirmed": False, "source": "cv"},
    ])
    parts = proj.joint_parts()
    by_label = {str(p.get("label")): p for p in parts}
    assert by_label["USB-C"]["mount_side"] == "edge"
    assert by_label["IC"]["mount_side"] == "top_smt"


def test_mount_side_large_body_for_area_mismatch(tmp_path: Path) -> None:
    """A cross-side group with moderately different areas classifies as large_body."""
    proj, img = _make_plan_project(tmp_path)
    _plan_view(proj, img, "top", [
        {"id": "F1", "n": 1, "label": "IC", "kind": "ic",
         "x_mm": 20.0, "y_mm": 5.0, "w_mm": 10.0, "h_mm": 10.0,
         "confirmed": False, "source": "cv"},
    ])
    _plan_view(proj, img, "bottom", [
        # 6x6=36 mm² centred in 10x10=100 mm² -> area ratio 2.78 (>2.5, <=3.5),
        # IoU 0.36 >= 0.25 so the exact-label rescue merges them.
        {"id": "F1", "n": 1, "label": "IC", "kind": "ic",
         "x_mm": 22.0, "y_mm": 7.0, "w_mm": 6.0, "h_mm": 6.0,
         "confirmed": False, "source": "cv"},
    ])
    parts = proj.joint_parts()
    assert len(parts) == 1
    assert parts[0].get("mount_side") == "large_body"


# ---------------------------------------------------------------------------
# Step 4: PART_HINT_PROMPT / parse_part_hints mount_side
# ---------------------------------------------------------------------------

def test_part_hint_prompt_contains_mount_side() -> None:
    """PART_HINT_PROMPT includes the mount_side field instruction."""
    assert "mount_side" in PART_HINT_PROMPT
    assert "edge" in PART_HINT_PROMPT
    assert "through" in PART_HINT_PROMPT


def test_parse_part_hints_extracts_mount_side() -> None:
    """parse_part_hints stores mount_side from LLM response."""
    raw = (
        '[{"label": "USB-C", "kind": "connector", "bbox": [100, 50, 300, 150], '
        '"height_mm": 3.2, "confidence": 0.9, "mount_side": "edge"}]'
    )
    hints = parse_part_hints(raw, 55.0, 18.0)
    assert hints and hints[0].get("mount_side") == "edge"


def test_parse_part_hints_ignores_invalid_mount_side() -> None:
    """Unknown mount_side values are silently dropped."""
    raw = (
        '[{"label": "Cap", "kind": "component", "bbox": [100, 200, 200, 300], '
        '"height_mm": 2.0, "confidence": 0.8, "mount_side": "sideways"}]'
    )
    hints = parse_part_hints(raw, 55.0, 18.0)
    assert hints and "mount_side" not in hints[0]


# ---------------------------------------------------------------------------
# Step 5: _compat uses LLM mount_side hints
# ---------------------------------------------------------------------------

def test_compat_blocks_merge_when_both_llm_hints_say_same_side(tmp_path: Path) -> None:
    """Two cross-side features both hinted 'top' must not merge."""
    proj, img = _make_plan_project(tmp_path)
    _plan_view(proj, img, "top", [
        {"id": "F1", "n": 1, "label": "Component", "kind": "component",
         "x_mm": 20.0, "y_mm": 5.0, "w_mm": 5.0, "h_mm": 5.0,
         "confirmed": False, "source": "vlm+cv", "mount_side": "top"},
    ])
    _plan_view(proj, img, "bottom", [
        {"id": "F1", "n": 1, "label": "Component", "kind": "component",
         "x_mm": 20.0, "y_mm": 5.0, "w_mm": 5.0, "h_mm": 5.0,
         "confirmed": False, "source": "vlm+cv", "mount_side": "top"},
    ])
    parts = proj.joint_parts()
    assert len(parts) == 2, "Both-hinted-same-side cross-side features must not merge"


def test_compat_relaxes_merge_when_llm_hint_says_edge(tmp_path: Path) -> None:
    """One feature hinted 'edge' relaxes the cross-side merge threshold."""
    proj, img = _make_plan_project(tmp_path)
    _plan_view(proj, img, "top", [
        {"id": "F1", "n": 1, "label": "Button", "kind": "component",
         "x_mm": 20.0, "y_mm": 5.0, "w_mm": 5.0, "h_mm": 5.0,
         "confirmed": False, "source": "vlm+cv", "mount_side": "edge"},
    ])
    _plan_view(proj, img, "bottom", [
        {"id": "F1", "n": 1, "label": "Button", "kind": "component",
         # Slight offset -> IoU ~0.36 (would merge anyway); shrink bottom to
         # an offset case that only the relaxed threshold accepts.
         "x_mm": 21.0, "y_mm": 6.0, "w_mm": 5.0, "h_mm": 5.0,
         "confirmed": False, "source": "vlm+cv", "mount_side": "through"},
    ])
    parts = proj.joint_parts()
    assert len(parts) == 1


def test_apply_part_hints_propagates_mount_side(tmp_path: Path) -> None:
    """apply_part_hints copies parse_part_hints mount_side onto the merged feature."""
    proj, img = _make_plan_project(tmp_path)
    view = _plan_view(proj, img, "top", [
        {"id": "F1", "n": 1, "label": "USB-C", "kind": "connector",
         "x_mm": 5.0, "y_mm": 0.0, "w_mm": 11.0, "h_mm": 5.0,
         "confirmed": False, "source": "cv"},
    ])
    hints = {
        "schema": "suwmairka.part_hints.v1",
        "views": {
            view["name"]: {
                "hints": [{
                    "label": "USB-C", "kind": "connector",
                    "bbox_mm": [5.0, 0.0, 16.0, 5.0], "confidence": 0.8,
                    "mount_side": "edge",
                }]
            }
        },
    }
    proj.apply_part_hints(hints, save=False)
    feat = next(f for f in view["features"] if "usb" in str(f.get("label", "")).lower())
    assert feat.get("mount_side") == "edge"


# ---------------------------------------------------------------------------
# Step 6 (optional): LLM cross-side validation helpers
# ---------------------------------------------------------------------------

def test_cross_side_confirm_prompt_exists() -> None:
    assert "same_component" in CROSS_SIDE_CONFIRM_PROMPT
    assert "TOP" in CROSS_SIDE_CONFIRM_PROMPT and "BOTTOM" in CROSS_SIDE_CONFIRM_PROMPT


def test_suggest_cross_side_merges_returns_gray_zone_pairs(tmp_path: Path) -> None:
    """Weakly-overlapping cross-side pair appears as a gray-zone candidate."""
    proj, img = _make_plan_project(tmp_path)
    _plan_view(proj, img, "top", [
        {"id": "F1", "n": 1, "label": "IC", "kind": "ic",
         "x_mm": 10.0, "y_mm": 5.0, "w_mm": 10.0, "h_mm": 10.0,
         "confirmed": False, "source": "cv"},
    ])
    _plan_view(proj, img, "bottom", [
        {"id": "F1", "n": 1, "label": "Resistor", "kind": "component",
         "x_mm": 15.0, "y_mm": 7.0, "w_mm": 10.0, "h_mm": 10.0,
         "confirmed": False, "source": "cv"},
    ])
    cands = proj._suggest_cross_side_merges_for_llm()
    assert len(cands) == 1, f"Expected one gray-zone candidate, got {cands}"
    c = cands[0]
    assert c["top_view_id"] == "V1" and c["bot_view_id"] == "V2"
    assert c["top_label"] == "IC" and c["bot_label"] == "Resistor"
    assert 0.10 <= c["score"] < 0.35
    assert c["top_patch_mm"] == [10.0, 5.0, 10.0, 10.0]
