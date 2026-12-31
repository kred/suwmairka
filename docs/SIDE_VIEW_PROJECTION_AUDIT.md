# Side-View Part Placement Audit

**Date:** 2026-12-31  
**Branch/Commit:** main  
**Symptom reported:** When a side-view photo requires rotation and/or horizontal flip to orient it correctly (e.g. right view: 270° + Flip H), dragging a part in the top-view tabs causes it to appear at the **x-axis–mirrored** position in that side view.

> **Correction (2026-12-31):** The right/left rows in §2's nominal table below were
> geometrically swapped relative to the physical exterior view. Standing outside
> the right wall (`x=W`, looking `-x`), screen right is `-Y`, so nominal
> `u = D - y`; for the left wall (`x=0`, looking `+x`), screen right is `+Y`, so
> nominal `u = y`. Front/back nominal formulas were correct. The current map,
> root cause of the remaining front-view mirroring, and migration are documented
> in `docs/VIEW_TRANSFORM_MAP.md`.

---

## 1. Root Cause

### Finding 1 — `wall_u_flipped` detected but never applied (Critical)

**File:** `src/suwmairka/plane_project.py`

After processing a side view the method `analyze_side_views` (≈ line 1829) performs a **template match** to detect whether the side-view plane image has its horizontal (u) axis reversed relative to the nominal formula.  It stores the result as `v["side_analysis"]["u_mirrored"]` — **metadata only**.  No coordinate-mapping function ever reads this value.

As a consequence:

| Call site | Bug |
|-----------|-----|
| `_side_box_for_world` | Projects top-world box → side-view using nominal formula regardless of actual image orientation |
| `_side_feature_to_world_axis` | Reverse mapping uses nominal formula — round-trip fails for flipped views |
| `_apply_linked_geometry` (translate path) | Drag-along shift uses wrong sign for the wall u-delta |

The result for a right-view with `u_mirrored=True` (measured: direct score = −0.022, flipped score = 0.516):

| Expected behaviour | Actual behaviour |
|--------------------|------------------|
| Connector at top-view **y = 20 mm** projects to right-view **u = D − 20 − w = 35 mm** | Projects to **u = 20 mm** (wrong side) |
| Dragging part toward front (−y) shifts cutout **right** in the image | Shifts cutout **left** (inverted) |

---

## 2. Nominal Wall Coordinate Convention

For reference — the convention the code **assumes** when `wall_u_flipped = False`:

| Wall | u = 0 (left of plane image) | u = max (right) |
|------|------------------------------|-----------------|
| front | top-view x = W (right edge) | top-view x = 0 |
| back  | top-view x = 0 (left edge)  | top-view x = W |
| right | top-view y = 0 (front edge) | top-view y = D |
| left  | top-view y = D (back edge)  | top-view y = 0 |

The plane image pixel x=0 is mapped to u=0.  When a photo is set to rotation=270°+flip H, the processed image may have this axis **reversed** — the template match detects it correctly, but no formula correction follows.

---

## 3. The Fix (already applied — commit on `main`)

### 3.1 Stable view property `wall_u_flipped`

`analyze_side_views` now writes `v["wall_u_flipped"] = mirrored` as a **persisted view property** (survives save/reload).  To prevent oscillation the template-matching step uses a copy of the view **without** `wall_u_flipped`:

```python
view_nominal = {**v}
view_nominal.pop("wall_u_flipped", None)
direct_score, _ = self._score_side_role(prof["upper_profile"], role, connectors, view=view_nominal)
...
mirrored = bool(mirrored_score > direct_score + 1e-6)
v["wall_u_flipped"] = mirrored          # stable; projection code reads this
```

Using the nominal view for scoring ensures the template match always measures the
image against the unflipped formula → returns the same `mirrored` value every run →
no flag oscillation.

### 3.2 Corrected `_side_box_for_world`

```python
flipped = bool(view.get("wall_u_flipped", False))
if role == "front":
    ru0, ru1 = (x, x + w)          if flipped else (W - (x + w), W - x)
elif role == "back":
    ru0, ru1 = (W - (x + w), W - x) if flipped else (x, x + w)
elif role == "right":
    ru0, ru1 = (D - (y + h), D - y) if flipped else (y, y + h)
else:  # left
    ru0, ru1 = (y, y + h)           if flipped else (D - (y + h), D - y)
```

Each mirrored formula is exactly the other wall's formula (front↔back, right↔left), which is geometrically correct.

### 3.3 Corrected `_side_feature_to_world_axis`

The reverse mapping (side-view feature → top-world position for multi-view sync) now
uses the complementary formula when `wall_u_flipped`:

```python
flipped = bool(view.get("wall_u_flipped", False))
# right wall (example):
raw_y0 = D - (u0 + uw) if flipped else u0
```

### 3.4 Corrected translate (drag) path

In `_apply_linked_geometry`, the sign of the horizontal shift that propagates a top-view
drag to side-view cutouts is flipped for `wall_u_flipped` views:

```python
wall_u_flipped = bool(tv.get("wall_u_flipped", False))
if role == "right":
    side_raw_delta = -raw_dy if wall_u_flipped else raw_dy
```

### 3.5 Reset on orientation change

`set_transform` now pops `wall_u_flipped` whenever rotation or flip changes so that
`analyze_side_views` will re-detect the flag for the new orientation:

```python
if rotation_deg is not None or flip_h is not None:
    ...
    v.pop("wall_u_flipped", None)
```

---

## 4. Verification

New regression tests in `tests/test_side_z.py`:

- **`test_wall_u_flipped_places_cutout_at_mirrored_position`** — Builds a right-wall project, asserts nominal placement at u=20, then sets `wall_u_flipped=True` and asserts placement at u=35 = D−y−h.  Also round-trips `_side_feature_to_world_axis` to verify the reverse mapping.
- **`test_wall_u_flipped_persists_in_json_and_resets_on_orientation_change`** — Confirms the flag is serialised, survives `from_dict`, and is cleared by `set_transform`.

Full suite result: **230 passed** (up from 228 before the fix).

---

## 5. Remaining Gaps (future work)

| ID | Location | Description |
|----|----------|-------------|
| G1 | `axis_scale_translation` | Only reads the diagonal of the guide matrix; off-diagonal (rotation) guide transforms would be ignored.  In practice `compute_guide_correction` only produces diagonal transforms, so this is safe today but should be documented. |
| G2 | OBJ/ports export | `build_ports_export` exports `wall_rects` in side-view local coordinates.  Consumers need to be aware that u=0 is the physically correct left of the plane image, which is the right position if `wall_u_flipped=True`.  Add a `"wall_u_flipped"` key to each `wall_rect` entry for downstream tools. |
| G3 | Auto-classification | `classify_side_roles` runs before `analyze_side_views` so `wall_u_flipped` is not yet set during role scoring.  For projects without connector data the template score is −1 and `mirrored` defaults to False.  Users who have no plan connectors and use a rotated/flipped side photo may need to set the flag manually via the guide system. |

---

## 6. How to Implement the Fix in a New Codebase

If you need to apply this fix from scratch (without the existing commit), make exactly
**five targeted edits** to `src/suwmairka/plane_project.py`:

### Edit 1 — `analyze_side_views`, inside the per-view loop (≈ line 1823)

**Before:**
```python
wall_conns = [c for c in connectors if self._wall_for_part(c) == role]

def _interval_for(c: dict[str, Any]) -> tuple[float, float]:
    mapped = self._side_box_for_part(v, c)
    return float(mapped["x_mm"]), float(mapped["x_mm"] + mapped["w_mm"])
# Choose direct vs mirrored wall coordinate direction by template match.
direct_score, _ = self._score_side_role(prof["upper_profile"], role, connectors, view=v)
flipped_profile = prof["upper_profile"][::-1]
mirrored_score, _ = self._score_side_role(flipped_profile, role, connectors, view=v)
mirrored = bool(mirrored_score > direct_score + 1e-6)
```

**After:**
```python
wall_conns = [c for c in connectors if self._wall_for_part(c) == role]
# Always score with the NOMINAL formula (no wall_u_flipped correction) so the
# template match consistently detects the actual image orientation regardless of
# which value wall_u_flipped currently has.  This prevents score/flag oscillation.
view_nominal: dict[str, Any] = {**v}
view_nominal.pop("wall_u_flipped", None)

def _interval_for(c: dict[str, Any]) -> tuple[float, float]:
    mapped = self._side_box_for_part(view_nominal, c)
    return float(mapped["x_mm"]), float(mapped["x_mm"] + mapped["w_mm"])
# Choose direct vs mirrored wall coordinate direction by template match.
direct_score, _ = self._score_side_role(prof["upper_profile"], role, connectors, view=view_nominal)
flipped_profile = prof["upper_profile"][::-1]
mirrored_score, _ = self._score_side_role(flipped_profile, role, connectors, view=view_nominal)
mirrored = bool(mirrored_score > direct_score + 1e-6)
# Persist as a stable view property consumed by all projection functions.
v["wall_u_flipped"] = mirrored
```

### Edit 2 — `_side_box_for_world` (the ru0/ru1 block)

**Before:**
```python
if role == "front":
    ru0, ru1 = W - (x + w), W - x
elif role == "back":
    ru0, ru1 = x, x + w
elif role == "right":
    ru0, ru1 = y, y + h
else:  # left
    ru0, ru1 = D - (y + h), D - y
```

**After:**
```python
# wall_u_flipped=True means the processed plane image has its horizontal
# axis reversed relative to the nominal formula (detected via template
# matching in analyze_side_views).  Apply the complementary formula so
# top-view physical coordinates map to the correct pixel column.
flipped = bool(view.get("wall_u_flipped", False))
if role == "front":
    ru0, ru1 = (x, x + w)          if flipped else (W - (x + w), W - x)
elif role == "back":
    ru0, ru1 = (W - (x + w), W - x) if flipped else (x, x + w)
elif role == "right":
    ru0, ru1 = (D - (y + h), D - y) if flipped else (y, y + h)
else:  # left
    ru0, ru1 = (y, y + h)           if flipped else (D - (y + h), D - y)
```

### Edit 3 — `_side_feature_to_world_axis` (the entire body)

**Before:**
```python
if role == "front":
    raw_x0, raw_w = W - (u0 + uw), uw
    raw_top = {"x_mm": raw_x0, "y_mm": y0, "w_mm": raw_w, "h_mm": d}
    q = self._view_box_from_raw(self.top_view(), raw_top) if self.top_view() is not None else raw_top
    return q["x_mm"], y0, q["w_mm"], d
if role == "back":
    raw_top = {"x_mm": u0, "y_mm": y0, "w_mm": uw, "h_mm": d}
    q = self._view_box_from_raw(self.top_view(), raw_top) if self.top_view() is not None else raw_top
    return q["x_mm"], y0, q["w_mm"], d
if role == "right":
    raw_top = {"x_mm": x0, "y_mm": u0, "w_mm": w, "h_mm": uw}
    q = self._view_box_from_raw(self.top_view(), raw_top) if self.top_view() is not None else raw_top
    return x0, q["y_mm"], w, q["h_mm"]
raw_y0 = D - (u0 + uw)
raw_top = {"x_mm": x0, "y_mm": raw_y0, "w_mm": w, "h_mm": uw}
q = self._view_box_from_raw(self.top_view(), raw_top) if self.top_view() is not None else raw_top
return x0, q["y_mm"], w, q["h_mm"]
```

**After:**
```python
flipped = bool(view.get("wall_u_flipped", False))
if role == "front":
    # Normal: u0 on wall → W-(u0+uw) on top. Flipped: u0 on wall → u0 on top.
    raw_x0, raw_w = (u0, uw) if flipped else (W - (u0 + uw), uw)
    raw_top = {"x_mm": raw_x0, "y_mm": y0, "w_mm": raw_w, "h_mm": d}
    q = self._view_box_from_raw(self.top_view(), raw_top) if self.top_view() is not None else raw_top
    return q["x_mm"], y0, q["w_mm"], d
if role == "back":
    # Normal: u0 on wall → u0 on top. Flipped: u0 on wall → W-(u0+uw) on top.
    raw_x0, raw_w = (W - (u0 + uw), uw) if flipped else (u0, uw)
    raw_top = {"x_mm": raw_x0, "y_mm": y0, "w_mm": raw_w, "h_mm": d}
    q = self._view_box_from_raw(self.top_view(), raw_top) if self.top_view() is not None else raw_top
    return q["x_mm"], y0, q["w_mm"], d
if role == "right":
    # Normal: u0 on wall → y=u0 on top. Flipped: u0 on wall → y=D-(u0+uw) on top.
    raw_y0 = D - (u0 + uw) if flipped else u0
    raw_top = {"x_mm": x0, "y_mm": raw_y0, "w_mm": w, "h_mm": uw}
    q = self._view_box_from_raw(self.top_view(), raw_top) if self.top_view() is not None else raw_top
    return x0, q["y_mm"], w, q["h_mm"]
# left: Normal: u0 on wall → y=D-(u0+uw) on top. Flipped: u0 on wall → y=u0 on top.
raw_y0 = u0 if flipped else D - (u0 + uw)
raw_top = {"x_mm": x0, "y_mm": raw_y0, "w_mm": w, "h_mm": uw}
q = self._view_box_from_raw(self.top_view(), raw_top) if self.top_view() is not None else raw_top
return x0, q["y_mm"], w, q["h_mm"]
```

### Edit 4 — `_apply_linked_geometry`, translate/drag path

**Before:**
```python
role = str(tv.get("role", ""))
if role == "front":
    side_raw_delta = -raw_dx
elif role == "back":
    side_raw_delta = raw_dx
elif role == "right":
    side_raw_delta = raw_dy
else:  # left
    side_raw_delta = -raw_dy
```

**After:**
```python
role = str(tv.get("role", ""))
# When the side view's plane image has its u-axis reversed
# (wall_u_flipped=True), the direction of horizontal drag
# propagation must also be reversed so the cutout follows
# the part correctly in the actual displayed image.
wall_u_flipped = bool(tv.get("wall_u_flipped", False))
if role == "front":
    side_raw_delta = raw_dx  if wall_u_flipped else -raw_dx
elif role == "back":
    side_raw_delta = -raw_dx if wall_u_flipped else raw_dx
elif role == "right":
    side_raw_delta = -raw_dy if wall_u_flipped else raw_dy
else:  # left
    side_raw_delta = raw_dy  if wall_u_flipped else -raw_dy
```

### Edit 5 — `set_transform`, inside the `if rotation_deg is not None or flip_h is not None:` block

Add one line:
```python
v.pop("wall_u_flipped", None)   # will be re-detected by analyze_side_views
```

---

## 7. Test Cases to Add

Add to `tests/test_side_z.py` (see commit for full source):

1. **`test_wall_u_flipped_places_cutout_at_mirrored_position`** — numerical correctness of placement and reverse mapping.
2. **`test_wall_u_flipped_persists_in_json_and_resets_on_orientation_change`** — serialisation and reset lifecycle.
