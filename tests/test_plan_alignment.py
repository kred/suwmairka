"""Tests for plan_alignment auto-detection and cross-view geometry projection.

Covers:
  - _alignment_bonus uses 1D x-IoU for same/flipx so edge-mounted connectors count
  - _choose_plan_alignment returns 'same' when solder mask is thin but connectors match
  - project_cutouts places front-wall cutout on the correct (right) side for a left-side connector
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _make_project(**kw):
    """Create a bare PlaneProject instance without touching disk."""
    from suwmairka.plane_project import PlaneProject

    p = PlaneProject.__new__(PlaneProject)
    p.width_mm = float(kw.get("width_mm", 55.0))
    p.depth_mm = float(kw.get("depth_mm", 18.0))
    p.height_mm = float(kw.get("height_mm", 12.0))
    p.board_top_z_mm = float(kw.get("board_top_z_mm", 0.0))
    p.board_thickness_mm = float(kw.get("board_thickness_mm", 1.6))
    p.views = []
    p.manual_joins = []
    p.manual_splits = []
    p.part_walls = {}
    p.side_measurements = []
    p.thickness_measured_mm = None
    p.next_feature_id = 10
    p.next_view_id = 5
    p.guidance = []
    p.hints = {}
    p.llm_log = []
    return p


# ---------------------------------------------------------------------------
# Test A: _alignment_bonus uses 1D x-IoU for edge-mounted connectors
# ---------------------------------------------------------------------------

def test_alignment_bonus_x_iou_for_edge_connectors() -> None:
    """USB-C with tiny y-overlap but matching x must count toward 'same' bonus.

    Root cause: the old 2D IoU was 0.057 for the user's USB-C (y barely overlaps
    since the connector protrudes beyond the board edge differently on top vs bottom).
    With 1D x-IoU the match is 0.798, clearly > the 0.15 threshold.
    """
    p = _make_project()
    # Reproduce the user's real connector positions (from project.json).
    top_v = {
        "id": "V1",
        "role": "top",
        "features": [
            # USB-C on the left: x=9.59, protrudes below y=0
            {
                "id": "F1",
                "label": "USB-C",
                "kind": "connector",
                "x_mm": 9.59,
                "y_mm": -4.42,
                "w_mm": 11.40,
                "h_mm": 4.85,
            },
            # USB-A in the middle: x=29.61, also protrudes
            {
                "id": "F2",
                "label": "USB-A",
                "kind": "connector",
                "x_mm": 29.61,
                "y_mm": -4.94,
                "w_mm": 16.24,
                "h_mm": 8.60,
            },
        ],
    }
    bot_v = {
        "id": "V2",
        "role": "bottom",
        "features": [
            # Bottom USB-C: nearly same x as top, different y
            {
                "id": "F3",
                "label": "USB-C",
                "kind": "connector",
                "x_mm": 8.39,
                "y_mm": -0.12,
                "w_mm": 11.25,
                "h_mm": 4.20,
            },
            # Bottom USB-A: nearly same x as top
            {
                "id": "F4",
                "label": "USB-A",
                "kind": "connector",
                "x_mm": 28.82,
                "y_mm": -5.43,
                "w_mm": 16.24,
                "h_mm": 8.60,
            },
        ],
    }
    p.views = [top_v, bot_v]

    bonus = p._alignment_bonus(top_v, bot_v, 55.0, 18.0)

    assert bonus["same"] > bonus["flipx"], (
        f"'same' must beat 'flipx' when x positions match; "
        f"same={bonus['same']:.3f} flipx={bonus['flipx']:.3f}"
    )
    # Both USB-C (x-IoU≈0.80) and USB-A (x-IoU≈0.91) should contribute.
    assert bonus["same"] >= 0.12, (
        f"Combined connector bonus for 'same' should be ≥0.12; got {bonus['same']:.3f}"
    )
    assert bonus["flipx"] < 0.01, (
        f"'flipx' should have near-zero bonus for this board; got {bonus['flipx']:.3f}"
    )


# ---------------------------------------------------------------------------
# Test B: _choose_plan_alignment uses connector evidence when solder mask is thin
# ---------------------------------------------------------------------------

def test_choose_plan_alignment_uses_connectors_when_solder_mask_thin() -> None:
    """When solder mask < 5%, alignment is chosen from connector bonus, not forced to flipx."""
    import numpy as np
    p = _make_project()
    top_v = {
        "id": "V1",
        "role": "top",
        "features": [
            {
                "id": "F1",
                "label": "USB-C",
                "kind": "connector",
                "x_mm": 9.59,
                "y_mm": -4.42,
                "w_mm": 11.40,
                "h_mm": 4.85,
            },
        ],
        "board": {"rectified_px_per_mm": [20.0, 20.0]},
        "image_px": [1100, 360],
    }
    bot_v = {
        "id": "V2",
        "role": "bottom",
        "features": [
            {
                "id": "F3",
                "label": "USB-C",
                "kind": "connector",
                "x_mm": 8.39,
                "y_mm": -0.12,
                "w_mm": 11.25,
                "h_mm": 4.20,
            },
        ],
    }
    p.views = [top_v, bot_v]
    # Near-black images → solder mask mean < 0.05 → old code would short-circuit to "flipx"
    black = np.zeros((360, 1100, 3), dtype=np.uint8)
    mode = p._choose_plan_alignment(top_v, bot_v, 55.0, 18.0, black, black)
    assert mode == "same", (
        f"Should choose 'same' from connector evidence when solder mask is absent; got '{mode}'"
    )


# ---------------------------------------------------------------------------
# Test C: project_cutouts places USB-C on the RIGHT side of the front wall
# ---------------------------------------------------------------------------

def test_usbc_left_top_view_projects_to_right_front_wall() -> None:
    """USB-C at x≈10 mm (left of board, 18 % of W=55) must project to u≈34 mm (right, 62 %).

    With wall_u_flipped=False: u = W − x = 55 − 9.59 − 11.40 = 34.01 mm  ← correct
    With wall_u_flipped=True (bug): u = x = 9.59 mm  ← wrong (LEFT side)
    """
    p = _make_project()
    top_v: dict = {
        "id": "V1",
        "n": 1,
        "role": "top",
        "processed": True,
        "features": [
            {
                "id": "F1",
                "n": 1,
                "label": "USB-C",
                "kind": "connector",
                "x_mm": 9.59,
                "y_mm": -4.42,
                "w_mm": 11.40,
                "h_mm": 4.85,
                "confirmed": False,
            }
        ],
        "guides": {},
        "outline_mm": [],
        "flip_h": False,
        "rotation_deg": 0,
        "plan_alignment": "same",
    }
    # Front view without wall_u_flipped → defaults False → correct formula
    front_v: dict = {
        "id": "V3",
        "n": 3,
        "role": "front",
        "processed": True,
        "features": [],
        "guides": {},
        "outline_mm": [],
        "flip_h": False,
        "rotation_deg": 0,
        # wall_u_flipped intentionally absent (should default to False)
    }
    p.views = [top_v, front_v]
    p.project_cutouts()

    cuts = [f for f in front_v.get("features", []) if f.get("source") == "projected"]
    assert cuts, "Expected projected USB-C cutout on front wall after project_cutouts()"

    cut = cuts[0]
    x = float(cut["x_mm"])
    W = p.width_mm
    # Must be in the right half of the front wall
    assert x > W / 2, (
        f"USB-C cutout must be on RIGHT of front wall (u > {W/2:.1f} mm for W={W}), "
        f"got x_mm={x:.2f}. wall_u_flipped=True would give u=x=9.59 (LEFT)."
    )


# ---------------------------------------------------------------------------
# Test D: wall_u_flipped=True (explicit) puts cutout on LEFT (documents the bug)
# ---------------------------------------------------------------------------

def test_usbc_left_top_view_wrong_when_wall_u_flipped_true() -> None:
    """Documents the bug: wall_u_flipped=True causes USB-C to project to LEFT instead of RIGHT."""
    p = _make_project()
    top_v: dict = {
        "id": "V1",
        "n": 1,
        "role": "top",
        "processed": True,
        "features": [
            {
                "id": "F1",
                "n": 1,
                "label": "USB-C",
                "kind": "connector",
                "x_mm": 9.59,
                "y_mm": -4.42,
                "w_mm": 11.40,
                "h_mm": 4.85,
                "confirmed": False,
            }
        ],
        "guides": {},
        "outline_mm": [],
        "flip_h": False,
        "rotation_deg": 0,
        "plan_alignment": "same",
    }
    front_v: dict = {
        "id": "V3",
        "n": 3,
        "role": "front",
        "processed": True,
        "features": [],
        "guides": {},
        "outline_mm": [],
        "flip_h": False,
        "rotation_deg": 0,
        "wall_u_flipped": True,  # bug: forces u = x (direct) instead of u = W-x (mirror)
    }
    p.views = [top_v, front_v]
    p.project_cutouts()

    cuts = [f for f in front_v.get("features", []) if f.get("source") == "projected"]
    assert cuts, "Expected projected cutout"

    cut = cuts[0]
    x = float(cut["x_mm"])
    W = p.width_mm
    # Bug: ends up on LEFT side (< W/2)
    assert x < W / 2, (
        f"With wall_u_flipped=True, USB-C must land on LEFT (x < {W/2:.1f}); "
        f"got x_mm={x:.2f}. This test documents the incorrect behavior."
    )


# ---------------------------------------------------------------------------
# Test E: _alignment_bonus correctly prefers flipx for a truly-flipped board
# ---------------------------------------------------------------------------

def test_alignment_bonus_prefers_flipx_for_physically_flipped_board() -> None:
    """When the bottom view is physically flipped left-right, flipx must win."""
    p = _make_project()
    W = 55.0
    top_v = {
        "id": "V1",
        "role": "top",
        "features": [
            # USB-C on the left of the top view
            {
                "id": "F1",
                "label": "USB-C",
                "kind": "connector",
                "x_mm": 9.59,
                "y_mm": -4.42,
                "w_mm": 11.40,
                "h_mm": 4.85,
            },
        ],
    }
    bot_v = {
        "id": "V2",
        "role": "bottom",
        "features": [
            # Bottom is physically flipped: USB-C appears on the right (x ≈ W - 9.59 - 11.4)
            {
                "id": "F3",
                "label": "USB-C",
                "kind": "connector",
                "x_mm": W - 9.59 - 11.40,  # ≈ 34.01 (right side)
                "y_mm": -4.42,
                "w_mm": 11.40,
                "h_mm": 4.85,
            },
        ],
    }
    p.views = [top_v, bot_v]
    bonus = p._alignment_bonus(top_v, bot_v, W, 18.0)
    assert bonus["flipx"] > bonus["same"], (
        f"'flipx' must beat 'same' when bottom is physically mirrored; "
        f"flipx={bonus['flipx']:.3f} same={bonus['same']:.3f}"
    )
