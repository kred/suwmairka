# Cross-View Component Geometry Audit

**Date:** 2026-12-31  
**Trigger:** After plan-view misclassification fixes, component positions still don't match between top  
view and front view: USB-C detected on the **left** in the top view plan image is projected to the  
**left** of the front wall plane image, but physically (and in the front view photo) it appears on  
the **right**.  
**Status:** Root causes confirmed by evidence; fixes designed and ready to implement.

---

## 1. The Problem

The user observes:
- In the **top view plan image** (app): USB-C connector is on the **left** (x ≈ 9.6 mm out of 55 mm).
- In the **front view photo**: USB-C is on the **right** side of the photograph.
- In the **front wall plane image** (app): the projected cutout is on the **left** (u ≈ 9.6 mm).
- **Expected**: cutout should be on the **right** of the front wall (u ≈ 34–45 mm), matching the photo.

Additionally: the user had to manually disable the flip checkbox for the front view after initial  
processing. Even with `flip_h=False` correctly set, the cutout positions remain on the wrong side.

---

## 2. Coordinate System Reference

Before diagnosing bugs, the coordinate conventions used throughout the codebase:

| View | local_w | local_h | u-axis (horizontal) | v-axis (vertical) |
|------|---------|---------|---------------------|-------------------|
| top | width_mm (W) | depth_mm (D) | +X (→ right) | +Y (→ front-to-back) |
| bottom | W | D | +X (→ right) | +Y |
| front | W | height_mm (H) | mirrored X: u=0=device right, u=W=device left | +Z (up) |
| back | W | H | direct X: u=0=device left | +Z |
| left | D | H | mirrored Y: u=0=device back | +Z |
| right | D | H | direct Y: u=0=device front | +Z |

The front wall formula (`_wall_interval_for_box`, line 1114):
```python
# Looking from the front edge (top-view y=0, -y looking +y), screen right is physical -x,
# so front local u is horizontally mirrored.
return W - (x + w), W - x, W   # u = W - x
```

A connector at x=9.6 mm (LEFT of top view) maps to:
- `u = W - 9.6 - 11.4 = 34.0` to `u = W - 9.6 = 45.4` → **RIGHT of front wall** ✓

This is the expected result. The front wall is shown as if viewed from outside the enclosure  
(looking in the +y direction), which mirrors left/right relative to the top view.

---

## 3. Root Cause Chain

### RC-1 (Primary Bug) — `_alignment_bonus` uses 2D IoU that fails for edge-mounted connectors

**File:** `src/suwmairka/shape.py`, function `_align_partner_mask` called from  
`plane_project.py:_alignment_bonus` (line 4534)

The `_alignment_bonus()` function scores how well bottom-view connector boxes overlap with  
top-view connector boxes under each of the four candidate transforms (`same`, `flipx`, `flipy`,  
`rot180`). It uses **2D bounding-box IoU** (line 4583):

```python
iou = inter / max(1e-9, a_area + b_area - inter)
best_iou = max(best_iou, iou)
if best_iou >= 0.15:        # ← threshold on 2D IoU
    overlaps.append(best_iou)
```

For USB-C connectors that overhang the board edge, the y coordinates are very different between  
the top and bottom views:

| View | x_mm | y_mm | w_mm | h_mm |
|------|------|------|------|------|
| Top USB-C | 9.59 | −4.42 | 11.40 | 4.85 |
| Bottom USB-C | 8.39 | −0.12 | 11.25 | 4.20 |

Under `same` alignment (bottom x and y unchanged):
- x-axis overlap: 9.59–19.64 ∩ 8.39–19.99 = 10.05 mm — **excellent**
- y-axis overlap: −0.12–4.08 ∩ −4.42–0.43 = only 0.55 mm — **tiny** (different y ranges because  
  the connector body protrudes above vs sits at the board edge differently in top/bottom)
- 2D IoU = (10.05 × 0.55) / (55.3 + 47.3 − 5.5) = **0.057** — below the 0.15 threshold
- **Result: USB-C is excluded from the bonus computation** ← BUG

Under `flipx` alignment (bottom x reflected to W − x):
- Bottom USB-C mapped to x = 35.4–46.6 — no x-overlap with top USB-C (9.6–21.0)
- 2D IoU = 0
- **Result: also excluded, correctly**

Using **1D x-axis IoU** instead:
- x-only IoU for `same`: 10.05 / (11.4 + 11.25 − 10.05) = **0.798** ← strong match ✓
- x-only IoU for `flipx`: 0 / 22.65 = **0.0** ← no match ✓

By using the wrong (2D) IoU metric, the `_alignment_bonus` fails to register the strong x-axis  
match between top and bottom USB-C connectors. It sees only USB-A (which has better y-overlap  
because it protrudes more symmetrically) and gives a small bonus of only `0.18 × 0.81 = 0.146`  
to the `same` transform. This bonus is insufficient to overcome a solder-mask template match  
that happens to score `flipx` higher.

---

### RC-2 (Consequence) — `plan_alignment` auto-detected as `"flipx"` instead of `"same"`

**File:** `src/suwmairka/plane_project.py`, `_choose_plan_alignment` (line 4588), `_fuse_plan_outlines` (line 4796)

Because the `_alignment_bonus` for `same` is too weak (RC-1), `_align_partner_mask` chooses  
`"flipx"` based on the solder mask template matching score alone.

**Evidence from project.json:**

```
Top USB-C:    x=9.59   (LEFT, x ≈ 17 % of W=55)
Bottom USB-C: x=8.39   (also LEFT, x ≈ 15 % of W=55)
```

Both connectors are on the same side of the board. Under `same` alignment they overlap correctly.  
Under `flipx`, the bottom USB-C is mapped to:
```
x_top = W − (8.39 + 11.25) = 35.36   (RIGHT, x ≈ 64 % of W)
```
This is on the **opposite side** from the actual physical connector. ← clearly wrong

The same inversion happens to USB-A:
```
Top USB-A:    x=29.61  (middle, 54 %)
Bottom USB-A: x=28.82  → after flipx: x_top = 55 − (28.82+16.24) = 9.94  (LEFT, 18 %)
```

Under the correct `same` alignment the top and bottom connectors nearly coincide and would be  
merged into a single physical group. Under `flipx` they are on opposite sides and generate  
**duplicate phantom cutouts** on the wrong walls.

---

### RC-3 (Consequence) — Phantom connectors create ambiguous expected intervals in `analyze_side_views`

**File:** `src/suwmairka/plane_project.py`, `analyze_side_views` (line 1788)

The front-wall expected connector intervals (using the nominal `u = W − x` formula) with  
the wrong `plan_alignment=flipx` become:

| Connector | side | top-frame x (mm) | front wall u (mm) | position |
|-----------|------|-------------------|-------------------|----------|
| USB-C     | top  | 9.6–21.0          | 34.0–45.4         | 62–83 % RIGHT |
| USB-C     | **bottom (phantom)** | 35.4–46.6 | **8.4–19.6** | **15–36 % LEFT** |
| USB-A     | top  | 29.6–45.9         | 9.1–25.4          | 17–46 % LEFT |
| USB-A     | **bottom (phantom)** | 9.9–26.2 | **28.8–45.1** | **52–82 % RIGHT** |

The expected profile has strong signal on **both LEFT and RIGHT**, creating a symmetric pattern:
- RIGHT: top USB-C (62–83 %) overlaps bottom USB-A phantom (52–82 %)
- LEFT: top USB-A (17–46 %) overlaps bottom USB-C phantom (15–36 %)

The scoring in `analyze_side_views` (line 1846):
```python
direct_score, _  = self._score_side_role(prof["upper_profile"], role, connectors, view=view_nominal)
flipped_profile  = prof["upper_profile"][::-1]
mirrored_score, _ = self._score_side_role(flipped_profile, role, connectors, view=view_nominal)
mirrored = bool(mirrored_score > direct_score + 1e-6)
v["wall_u_flipped"] = mirrored
```

Because the expected profile is symmetric (high signal on both sides), the direct and mirrored  
scores are nearly equal. Random noise or asymmetry in the actual silhouette profile tips the  
score, causing `mirrored=True` → `wall_u_flipped=True` to be selected incorrectly.

---

### RC-4 (Direct symptom) — `wall_u_flipped=True` causes wrong projection

**File:** `src/suwmairka/plane_project.py`, `_side_box_for_world` (line 1283)

With `wall_u_flipped=True` stored in the project, the formula used for the front wall is:
```python
flipped = True
ru0, ru1 = (x, x + w)      # direct: u = x  ← WRONG for front wall
```

Result for USB-C (top-frame x=9.59, w=11.4):
- `ru0 = 9.59`, `ru1 = 20.99` — cutout at **9–21 mm = LEFT side** of front wall ✗

Expected with `wall_u_flipped=False`:
```python
ru0, ru1 = (W − (x + w), W − x) = (34.01, 45.41)  # mirrored: u = W − x  ✓
```
- Cutout at **34–45 mm = RIGHT side** ✓ (matches the front view photo)

**Data summary from actual project:**
```
wall_u_flipped: True   (WRONG — should be False)
plan_alignment: flipx  (WRONG — should be same)

Front view cutouts stored (with wall_u_flipped=True, plan_alignment=flipx):
  USB-C cutout (top view)   x_mm=9.59   w_mm=11.40   → LEFT side ✗
  USB-C cutout (bottom, phantom) x_mm=35.36  w_mm=11.25 → middle ✗
  USB-A cutout (top view)   x_mm=29.61  w_mm=16.24   → middle ✗

Expected (with wall_u_flipped=False, plan_alignment=same):
  USB-C cutout   x_mm=34.01  w_mm=11.40   → RIGHT side ✓
  USB-A cutout   x_mm=9.15   w_mm=16.24   → LEFT side ✓
```

---

## 4. Additional Issue — `plan_alignment` early-return fallback

**File:** `src/suwmairka/plane_project.py`, `_choose_plan_alignment` (line 4592):

```python
mt = _solder_mask(top_rgb)
mb = _solder_mask(bot_rgb)
if np.mean(mb > 0) < 0.05 or np.mean(mt > 0) < 0.05:
    return "flipx"      # ← skips connector evidence entirely
```

If solder mask detection produces < 5% coverage (e.g., non-green PCB, poor lighting, or the  
board bottom has battery/component coverage dominating), this returns `"flipx"` before  
running `_alignment_bonus`. Connector positions are ignored even when they provide  
unambiguous alignment evidence.

---

## 5. Fix Design

### Fix 1 (Critical) — Change `_alignment_bonus` to use x-axis IoU for horizontal transforms

**File:** `src/suwmairka/plane_project.py`, `_alignment_bonus` (line 4534)

**Where:** In the per-mode loop that checks connector overlap, replace the 2D IoU with  
1D x-axis IoU for the `same` and `flipx` transforms (which only affect the x-axis).  
For `flipy` and `rot180`, the x coordinates change too, so continuing with 2D or using  
both x and y axis is appropriate.

**Before (conceptual current code, line ≈ 4566–4584):**
```python
for mode in PLAN_TRANSFORMS:
    if top_feats and bot_feats:
        mapped_b = transform_plan_boxes(bot_feats, mode, local_w, local_h)
        overlaps: list[float] = []
        for b in mapped_b:
            bx0, by0, bx1, by1 = _box(b)
            b_area = max(1e-6, (bx1 - bx0) * (by1 - by0))
            best_iou = 0.0
            for a in top_feats:
                ax0, ay0, ax1, ay1 = _box(a)
                ix0, iy0 = max(ax0, bx0), max(ay0, by0)
                ix1, iy1 = min(ax1, bx1), min(ay1, by1)
                inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
                if inter <= 0:
                    continue
                a_area = max(1e-6, (ax1 - ax0) * (ay1 - ay0))
                iou = inter / max(1e-9, a_area + b_area - inter)
                best_iou = max(best_iou, iou)
            if best_iou >= 0.15:
                overlaps.append(best_iou)
        if overlaps:
            bonus[mode] += 0.18 * (sum(overlaps) / len(overlaps))
```

**After:**
```python
for mode in PLAN_TRANSFORMS:
    if top_feats and bot_feats:
        mapped_b = transform_plan_boxes(bot_feats, mode, local_w, local_h)
        overlaps: list[float] = []
        for b in mapped_b:
            bx0, by0, bx1, by1 = _box(b)
            best_iou = 0.0
            for a in top_feats:
                ax0, ay0, ax1, ay1 = _box(a)
                # Use x-axis IoU for transforms that only affect x (same, flipx).
                # This avoids failing on edge-mounted connectors where y coords
                # differ between top/bottom even though x positions are identical.
                if mode in ("same", "flipx"):
                    ax_w = max(1e-6, ax1 - ax0)
                    bx_w = max(1e-6, bx1 - bx0)
                    ix_lo, ix_hi = max(ax0, bx0), min(ax1, bx1)
                    ix = max(0.0, ix_hi - ix_lo)
                    iou = ix / max(1e-9, ax_w + bx_w - ix)
                else:
                    # 2D IoU for flipy / rot180 (both axes change).
                    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
                    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
                    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
                    a_area = max(1e-6, (ax1 - ax0) * (ay1 - ay0))
                    b_area = max(1e-6, (bx1 - bx0) * (by1 - by0))
                    iou = inter / max(1e-9, a_area + b_area - inter) if inter > 0 else 0.0
                best_iou = max(best_iou, iou)
            if best_iou >= 0.15:
                overlaps.append(best_iou)
        if overlaps:
            bonus[mode] += 0.18 * (sum(overlaps) / len(overlaps))
```

**Expected effect:**
- USB-C bonus for `same`: 1D x-IoU = 0.798 → counted → bonus ≈ 0.18 × 0.80 = 0.144 (from USB-C alone)
- USB-A bonus for `same`: 2D IoU = 0.813 → unchanged → 0.18 × 0.81 = 0.146
- Combined `same` bonus ≈ 0.18 × average(0.798, 0.813) ≈ 0.18 × 0.806 = **0.145**  
  (both counted, average IoU ≈ 0.80)
- `flipx` bonus: 1D x-IoU = 0 for USB-C, 0 for USB-A → bonus = **0**
- Net advantage for `same` over `flipx` ≈ **0.145** — a meaningful margin that should correctly  
  override any solder mask template ambiguity

---

### Fix 2 (Medium) — Fall through to connector evidence when solder mask is thin

**File:** `src/suwmairka/plane_project.py`, `_choose_plan_alignment` (line 4588)

**Before:**
```python
def _choose_plan_alignment(self, top, bottom, local_w, local_h, top_rgb, bot_rgb):
    mt = _solder_mask(top_rgb)
    mb = _solder_mask(bot_rgb)
    if np.mean(mb > 0) < 0.05 or np.mean(mt > 0) < 0.05:
        return "flipx"
    ...
    bonus = self._alignment_bonus(top, bottom, local_w, local_h)
    _pm, mode, _score = _align_partner_mask(mt, mb, ppm, alignment_bonus=bonus)
    return mode
```

**After:**
```python
def _choose_plan_alignment(self, top, bottom, local_w, local_h, top_rgb, bot_rgb):
    mt = _solder_mask(top_rgb)
    mb = _solder_mask(bot_rgb)
    bonus = self._alignment_bonus(top, bottom, local_w, local_h)
    # When solder mask is insufficient for template matching, rely solely on
    # connector/hole evidence.  "flipx" is the physical default for a board
    # physically flipped left-right, but connector overlap evidence should
    # override when unambiguous.
    if np.mean(mb > 0) < 0.05 or np.mean(mt > 0) < 0.05:
        # Pick the transform with the highest connector overlap bonus.
        best_mode = max(bonus, key=bonus.__getitem__)
        if bonus[best_mode] > 0.0:
            return best_mode
        return "flipx"   # still fall back if no connector evidence either
    info = top.get("image_px") or [top_rgb.shape[1], top_rgb.shape[0]]
    ppm = float(info[0]) / max(1e-6, local_w) if info else 20.0
    _pm, mode, _score = _align_partner_mask(mt, mb, ppm, alignment_bonus=bonus)
    return mode
```

---

### Fix 3 (Low) — Expose `plan_alignment` and `wall_u_flipped` in diagnostics / metrics

**File:** `src/suwmairka/plane_project.py`, `compute_guidance` or `analyze_side_views`

After `_fuse_plan_outlines`, log the chosen `plan_alignment` and the per-view `wall_u_flipped`  
into view metrics so they're visible in the UI:

```python
# In _fuse_plan_outlines, after setting mode:
for v in self.plan_views():
    v.setdefault("metrics", {})["plan_alignment"] = mode

# In analyze_side_views, after setting wall_u_flipped:
v.setdefault("metrics", {})["wall_u_flipped_reason"] = (
    f"mirrored_score={mirrored_score:.3f} direct_score={direct_score:.3f}"
)
```

This makes it easier to diagnose alignment failures without reading project.json directly.

---

### Fix 4 (Low) — Manual override for `plan_alignment` via UI

Add a dropdown or toggle in the Analyze tab (or a right-click menu on the plan view) that  
allows the user to override `plan_alignment` with one of `same`, `flipx`, `flipy`, `rot180`.  
After selection, call `_fuse_plan_outlines()`, `analyze_side_views()`, and `project_cutouts()`  
to refresh all dependent geometry.

**In `project_window.py`**, add a handler near the existing role/transform controls:
```python
def _on_plan_alignment_changed(self, mode: str) -> None:
    for v in self.project.plan_views():
        v["plan_alignment"] = mode
        (v.setdefault("metrics", {}))["outline_fusion"] = {"alignment": mode}
    self.project._fuse_plan_outlines()
    self.project.analyze_side_views()
    self.project.project_cutouts()
    self.project.save()
    self._refresh_view()
```

---

## 6. Tests to Add

### Test A — `_alignment_bonus` prefers `same` for edge-mounted connectors with matching x

```python
# tests/test_plan_alignment.py (new file or extend existing test_llm_helpers.py)
def test_alignment_bonus_uses_x_iou_for_edge_connectors():
    """USB-C connector with tiny y-overlap but matching x must count toward 'same' bonus."""
    import sys; sys.path.insert(0, "src")
    from suwmairka.plane_project import PlaneProject
    p = PlaneProject.__new__(PlaneProject)
    p.width_mm = 55.0; p.depth_mm = 18.0; p.height_mm = 12.0
    p.views = []; p.manual_joins = []; p.manual_splits = []
    p.part_walls = {}; p.side_measurements = []
    
    top = {"id": "V1", "role": "top", "features": [
        {"id": "F1", "label": "USB-C", "kind": "connector", "x_mm": 9.59, "y_mm": -4.42, "w_mm": 11.40, "h_mm": 4.85},
        {"id": "F2", "label": "USB-A", "kind": "connector", "x_mm": 29.61, "y_mm": -4.94, "w_mm": 16.24, "h_mm": 8.60},
    ]}
    bot = {"id": "V2", "role": "bottom", "features": [
        {"id": "F3", "label": "USB-C", "kind": "connector", "x_mm": 8.39, "y_mm": -0.12, "w_mm": 11.25, "h_mm": 4.20},
        {"id": "F4", "label": "USB-A", "kind": "connector", "x_mm": 28.82, "y_mm": -5.43, "w_mm": 16.24, "h_mm": 8.60},
    ]}
    p.views = [top, bot]
    bonus = p._alignment_bonus(top, bot, 55.0, 18.0)
    assert bonus["same"] > bonus["flipx"], (
        f"'same' should have higher bonus than 'flipx' when x positions match; "
        f"got same={bonus['same']:.3f} flipx={bonus['flipx']:.3f}"
    )
    assert bonus["same"] >= 0.10, f"USB-C x-overlap (IoU≈0.80) must contribute to bonus; got {bonus['same']:.3f}"
    assert bonus["flipx"] < 0.01, f"'flipx' should have near-zero bonus; got {bonus['flipx']:.3f}"
```

### Test B — `_choose_plan_alignment` returns `same` for thin solder mask but good connector evidence

```python
def test_choose_plan_alignment_uses_connector_evidence_when_solder_mask_thin():
    """When solder mask < 5%, alignment is chosen from connector bonus, not defaulting flipx."""
    import numpy as np, sys; sys.path.insert(0, "src")
    from suwmairka.plane_project import PlaneProject
    # Build a minimal project with top/bottom views whose connectors obviously match under 'same'
    p = PlaneProject.__new__(PlaneProject)
    p.width_mm = 55.0; p.depth_mm = 18.0; p.height_mm = 12.0
    p.views = []; p.manual_joins = []; p.manual_splits = []
    p.part_walls = {}; p.side_measurements = []
    top = {"id": "V1", "role": "top", "features": [
        {"id": "F1", "label": "USB-C", "kind": "connector", "x_mm": 9.59, "y_mm": -4.42, "w_mm": 11.40, "h_mm": 4.85},
    ], "board": {"rectified_px_per_mm": [20.0, 20.0]}, "image_px": [1100, 360]}
    bot = {"id": "V2", "role": "bottom", "features": [
        {"id": "F3", "label": "USB-C", "kind": "connector", "x_mm": 8.39, "y_mm": -0.12, "w_mm": 11.25, "h_mm": 4.20},
    ]}
    p.views = [top, bot]
    # Create near-black images (solder mask will be < 5%)
    black = np.zeros((360, 1100, 3), dtype=np.uint8)
    mode = p._choose_plan_alignment(top, bot, 55.0, 18.0, black, black)
    assert mode == "same", f"Should choose 'same' from connector evidence; got '{mode}'"
```

### Test C — `project_cutouts` places USB-C on the right side of front wall

```python
def test_usbc_on_left_top_view_projects_to_right_front_wall():
    """USB-C at x≈10mm (left of top view, 18% of W=55) must project to u≈34mm (right, 62%) on front wall."""
    import sys; sys.path.insert(0, "src")
    from suwmairka.plane_project import PlaneProject
    p = PlaneProject.__new__(PlaneProject)
    p.width_mm = 55.0; p.depth_mm = 18.0; p.height_mm = 12.0
    p.board_top_z_mm = 0.0; p.board_thickness_mm = 1.6
    p.views = []; p.manual_joins = []; p.manual_splits = []
    p.part_walls = {}; p.side_measurements = []; p.thickness_measured_mm = None
    p.next_feature_id = 10; p.next_view_id = 5
    p.guidance = []; p.hints = {}; p.llm_log = []
    # Minimal top view with USB-C on the left
    top_v = {
        "id": "V1", "n": 1, "role": "top", "processed": True,
        "features": [{"id": "F1", "n": 1, "label": "USB-C", "kind": "connector",
                      "x_mm": 9.59, "y_mm": -4.42, "w_mm": 11.40, "h_mm": 4.85, "confirmed": False}],
        "guides": {}, "outline_mm": [], "flip_h": False, "rotation_deg": 0,
    }
    # Front view without wall_u_flipped (should be False by default)
    front_v = {
        "id": "V3", "n": 3, "role": "front", "processed": True,
        "features": [], "guides": {}, "outline_mm": [],
        "flip_h": False, "rotation_deg": 0,
        # wall_u_flipped absent → defaults to False
    }
    p.views = [top_v, front_v]
    p.project_cutouts()
    front_feats = front_v.get("features", [])
    usbc_cuts = [f for f in front_feats if "usb" in str(f.get("label", "")).lower() or "cutout" in str(f.get("label", "")).lower()]
    assert usbc_cuts, "Expected at least one USB-C cutout on front wall"
    cut = usbc_cuts[0]
    x = float(cut["x_mm"])
    # Must be in the right half of the front wall (u > W/2 = 27.5)
    assert x > 27.5, (
        f"USB-C cutout must be on RIGHT of front wall (u>27.5mm for W=55mm), got x_mm={x:.2f}. "
        f"wall_u_flipped=True would cause u=x=9.59 (LEFT) instead of u=W-x=34+ (RIGHT)."
    )
```

---

## 7. Verification Command

After implementing fixes 1 and 2, re-run the user's real project to verify positions:

```bash
cd /Volumes/gorol/dev/suwmairka
QT_QPA_PLATFORM=offscreen .venv/bin/python -c "
import json, sys; sys.path.insert(0, 'src')
from suwmairka.plane_project import PlaneProject
data = json.load(open('.tmp/projects/project/project.json'))
p = PlaneProject.from_dict(data, '.tmp/projects/project')
print('plan_alignment:', p.plan_alignment())
parts = p.joint_parts()
front_views = p.views_for_role('front')
conns = [c for c in parts if p._is_connector_feature(c) and p._wall_for_part(c) == 'front']
W = p.width_mm
print(f'Width: {W}mm')
for c in conns:
    x = c.get('x_mm', 0); w = c.get('w_mm', 0)
    u_correct = W - (x + w)
    print(f'  {c.get(\"label\")} side={c.get(\"side\")} x={x:.1f}mm -> expected u={u_correct:.1f}mm ({100*u_correct/W:.0f}% from left)')
for fv in front_views:
    print(f'Front wall_u_flipped: {fv.get(\"wall_u_flipped\")} (should be False)')
"
```

**Expected output after fixes:**
```
plan_alignment: same
Width: 55.0mm
  USB-C side=top x=9.6mm -> expected u=34.0mm (62% from left)   ← RIGHT ✓
  USB-A side=top x=29.6mm -> expected u=9.2mm (17% from left)   ← LEFT ✓
Front wall_u_flipped: False   ← correct ✓
```

---

## 8. File / Line Reference

| Root cause | File | Key lines |
|------------|------|-----------|
| `_alignment_bonus` 2D IoU threshold | `src/suwmairka/plane_project.py` | 4553–4585 |
| `_choose_plan_alignment` early flipx return | `src/suwmairka/plane_project.py` | 4592–4600 |
| `_fuse_plan_outlines` calls `_choose_plan_alignment` | `src/suwmairka/plane_project.py` | 4814 |
| `plan_alignment()` reader (default "flipx") | `src/suwmairka/plane_project.py` | 4521–4532 |
| `analyze_side_views` sets `wall_u_flipped` | `src/suwmairka/plane_project.py` | 1836–1851 |
| `_side_box_for_world` front formula with flip | `src/suwmairka/plane_project.py` | 1307–1314 |
| `_wall_interval_for_box` nominal formula | `src/suwmairka/plane_project.py` | 1111–1122 |
| `transform_plan_boxes` (shape.py) | `src/suwmairka/shape.py` | 85–101 |
| `_align_partner_mask` | `src/suwmairka/shape.py` | 196–225 |
| `_solder_mask` detector | `src/suwmairka/shape.py` | 189–193 |
| `_plan_box_to_top_world` (applies plan_alignment) | `src/suwmairka/plane_project.py` | 1182–1189 |
| `joint_parts` applies plan_alignment | `src/suwmairka/plane_project.py` | 5208–5232 |

---

## 9. Status

- Root cause analysis: **complete**
- Fix 1 (`_alignment_bonus` x-IoU): **designed, ready to implement**
- Fix 2 (`_choose_plan_alignment` fallback): **designed, ready to implement**
- Fix 3 (diagnostics): **designed, ready to implement**
- Fix 4 (UI override): **designed, optional**
- Tests A/B/C: **designed, ready to implement**
- Code implementation: **pending**
