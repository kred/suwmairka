# Multi-View Component Joining Enhancement Plan

**Date:** 2026-12-31  
**Goal:** Use component position, area, and mounting-side evidence across plan views to  
improve automatic grouping of the same physical component seen from top and bottom,  
while preventing false merges of different components at similar positions.  
LLM can optionally validate ambiguous cross-view merge decisions.  
**Status:** Implemented (steps 1–5 + optional step 6 helpers); tests in `tests/test_component_joining.py`; 253 tests pass.

---

## 1. Background

The app detects components (connectors, ICs, passives) independently in each plan-view  
photo (top view and bottom view). `joint_parts()` then clusters these detections into  
"physical components" using 2D bounding-box overlap in the top-world frame. This works  
well for large connectors at the board edge, but has two systematic failure modes:

**Problem A — false merges**: An SMD component with a large footprint on the top  
(component body) overlaps with the solder pads on the bottom, which are much smaller  
but completely contained in the top box. `min_ov = inter / min_area ≈ 1.0` triggers  
a cross-side merge even though the two detections represent different views of the same  
part at different scales, not two separate parts.

**Problem B — false splits**: A through-hole capacitor or large IC is physically  
the same size from both sides, but the CV/LLM detections are slightly offset in y_mm  
(because the board is flipped top-to-bottom to photograph the bottom, changing the  
y coordinates) or have slightly different areas. The 2D IoU may fall below threshold  
and the component appears as two separate parts in the list.

**Problem C — phantom duplicates**: When the LLM detects the same connector  
multiple times (e.g. 5 overlapping JST detections in the bottom view), only the first  
one claims the CV plane; the rest become new VLM-only planes. All 5 then appear as  
`member_keys` on the grouped part, with 7 total members for one physical connector.

**Problem D — missing semantic context**: `joint_parts()` output has  
`seen_from_both_sides=True/False` but no field explaining *why* the component is seen  
from both sides (edge-mounted connector vs through-hole vs coincidental overlap).  
This makes it harder for the UI and downstream export to handle the component correctly.

---

## 2. Current State (Evidence)

From the real project (project.json, W=55mm, D=18mm, `plan_alignment=flipx` ← bug  
fixed separately, but examples show the shape of the data):

```
USB-A:    x=29.6 y=-3.4 w=14.6 h=8.6 area=125 mm²  seen_both=True  members=2  ← OK
USB-C:    x=8.5  y=-3.2 w=11.8 h=6.9 area=81  mm²  seen_both=True  members=3  ← OK (slight dup)
JST:      x=55.1 y=8.8  w=3.4  h=8.1 area=27  mm²  seen_both=True  members=7  ← Problem C
Component: x=22.2 y=0.8  w=2.6 h=2.1 area=5.5 mm²  seen_both=False members=1  ← correct
```

The JST at x=55.1 (right edge overhang) has 7 members: 2 from top view,  
5 from bottom view — 5 overlapping LLM detections of the same connector.

---

## 3. Physical Mounting Side Concepts

A component on a PCB falls into one of these physical categories, each with distinct  
detection characteristics in top vs bottom photos:

| Category | Description | Top area | Bottom area | y-position |
|----------|-------------|----------|-------------|------------|
| **edge** | Connector/button at board edge — USB, JST, side button | Large body | Similar (shell seen from below) | Overhangs edge (y<0 or y>D or x<0 or x>W) |
| **top_smt** | SMD component on top PCB surface | Full body | Tiny solder pads only (usually undetected) | Inside board (0 < y < D) |
| **bottom_smt** | SMD component on bottom PCB surface | Tiny solder pads (usually undetected) | Full body | Inside board |
| **through_hole** | Through-hole component: cap, resistor, header pin | Round/square body | Same body seen from below — same area | Inside board, areas similar |
| **top_large** | Large top-mounted SMD (IC, shielded can) | Large (≥50 mm²) body | Optional pad (≤30% top area) | Inside board |

### How to detect edge-mounting

A component is edge-mounted if any corner of its bounding box (in top-world mm) is  
more than `EDGE_OVERHANG_MIN_MM = 2.0` mm outside the board dimensions:

```python
def _is_edge_item(item: dict, W: float, D: float, threshold: float = 2.0) -> bool:
    x0 = float(item.get("x_mm", 0.0))
    y0 = float(item.get("y_mm", 0.0))
    x1 = x0 + float(item.get("w_mm", 0.0))
    y1 = y0 + float(item.get("h_mm", 0.0))
    return (x0 < -threshold or y0 < -threshold
            or x1 > W + threshold or y1 > D + threshold)
```

### How to detect through-hole vs body/pad cross-side pair

After grouping, a component seen from both sides is **through-hole** (or edge-connector)  
if the top and bottom detection areas are similar (`area_ratio < 2.5`).  
If the ratio is high (`area_ratio > 3.5`), one detection is the component body and the  
other is solder pads — a size mismatch merge that is **not** through-hole.

---

## 4. Enhancement Design

### 4.1 New Helper: `_is_edge_item(item, W, D)` in `plane_project.py`

**Location:** Add just above `_compat` (line ~5300) inside `joint_parts()`.

```python
def _is_edge_item(item: dict[str, Any]) -> bool:
    """True when the item's bounding box overhangs the board edge by ≥ 2 mm."""
    x0 = float(item.get("x_mm", 0.0))
    y0 = float(item.get("y_mm", 0.0))
    x1 = x0 + float(item.get("w_mm", 0.0))
    y1 = y0 + float(item.get("h_mm", 0.0))
    return x0 < -2.0 or y0 < -2.0 or x1 > W + 2.0 or y1 > D + 2.0
```

---

### 4.2 Enhanced `_compat` Function

**File:** `src/suwmairka/plane_project.py`, lines **5300–5333**

Replace the cross-side, non-connector branches with area-ratio and edge-mount awareness.

**Current code (lines 5330–5333):**
```python
# Cross-side: both non-connectors
if _kinds_compatible(a, b):
    if iou >= 0.35 or min_ov >= 0.60:
        return True, max(iou, min_ov * 0.85) + 0.10
return False, 0.0
```

**New code:**
```python
# Cross-side: at least one is an edge-mounted component
# (connectors, edge-buttons — liberal threshold like connector)
a_edge = _is_edge_item(a)
b_edge = _is_edge_item(b)

if ca or cb:
    # one-connector cross-side case (existing, unchanged)
    if iou >= 0.28 or (min_ov >= 0.50 and ratio <= 2.6):
        return True, max(iou, min_ov * 0.80) + 0.15
    return False, 0.0

# Both non-connectors, cross-side
if not _kinds_compatible(a, b):
    return False, 0.0

# Area-ratio gate: if one detection is much larger than the other AND
# neither overhangs the edge, the larger is the component body and the
# smaller is the solder-pad shadow — NOT a good merge candidate.
a_area = max(1e-6, (ax1 - ax0) * (ay1 - ay0))
b_area = max(1e-6, (bx1 - bx0) * (by1 - by0))
area_ratio_ab = max(a_area, b_area) / min(a_area, b_area)

if area_ratio_ab > 3.5 and not (a_edge or b_edge):
    # Body (large) vs solder pads (small): do not merge unless a label
    # explicitly confirms they are the same component.
    la_exact, lb_exact = _label_key(a), _label_key(b)
    if la_exact and lb_exact and la_exact == lb_exact:
        # Same exact label: merge only if position is very close
        if iou >= 0.25 or min_ov >= 0.60:
            return True, max(iou, min_ov * 0.85) + 0.08
    return False, 0.0

# Edge-mounted or similar-area cross-side: use existing thresholds
if a_edge or b_edge:
    # Edge components (button, side connector) allow looser merge
    if iou >= 0.20 or min_ov >= 0.45:
        return True, max(iou, min_ov * 0.85) + 0.12
    return False, 0.0

# Interior, similar-area: through-hole component seen from both sides
# Same exact label is a strong signal → lower threshold
la_exact, lb_exact = _label_key(a), _label_key(b)
if la_exact and lb_exact and la_exact == lb_exact:
    if iou >= 0.20 or min_ov >= 0.45:
        return True, max(iou, min_ov * 0.85) + 0.15
    return False, 0.0

# No label match: standard thresholds
if iou >= 0.35 or min_ov >= 0.60:
    return True, max(iou, min_ov * 0.85) + 0.10
return False, 0.0
```

**Note on the extraction of `ax0, ay0, ax1, ay1, bx0, by0, bx1, by1`**: These are  
already available from the `_overlap` call at line 5305 — extend `_overlap` to also  
return the raw coordinates, or extract them separately before calling `_compat`:

```python
def _overlap(a, b):
    ax0, ay0, ax1, ay1 = _box(a)
    bx0, by0, bx1, by1 = _box(b)
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_a = max(1e-6, (ax1 - ax0) * (ay1 - ay0))
    area_b = max(1e-6, (bx1 - bx0) * (by1 - by0))
    if inter <= 0:
        return 0.0, 0.0, 0.0, max(area_a, area_b) / min(area_a, area_b)
    iou = inter / max(1e-9, area_a + area_b - inter)
    min_ov = inter / min(area_a, area_b)
    ratio = max(area_a, area_b) / min(area_a, area_b)
    return iou, min_ov, inter, ratio
```

For the new `_compat` to access per-box areas, change `_compat(a, b)` to also call  
`_box(a)` and `_box(b)` internally (they are very cheap — just unpacking dict fields).

---

### 4.3 New Function: `_classify_mount_side` (post-merge, in `joint_parts`)

After the union-find clustering produces plan groups, classify each group's mounting  
side. This is a **read-only** annotation — it does not change the groups.

**Add to `joint_parts()` after line 5591** (sort step), before returning:

```python
def _classify_mount_side(plan_members: list[dict[str, Any]]) -> str:
    """Classify the board-side mounting of a component group.

    Returns one of:
        "edge"         — overhangs the board edge (connector, button, antenna)
        "top_smt"      — only detected on top, interior, small
        "bottom_smt"   — only detected on bottom, interior, small
        "through_hole" — detected on both sides with similar area; interior
        "large_body"   — detected on both sides but very different area (body + pad)
        "unknown"      — insufficient evidence
    """
    top_ms = [m for m in plan_members if m.get("side") == "top"]
    bot_ms = [m for m in plan_members if m.get("side") == "bottom"]

    # Edge-mounted takes priority over all area checks
    for m in plan_members:
        x0 = float(m.get("x_mm", 0.0))
        y0 = float(m.get("y_mm", 0.0))
        x1 = x0 + float(m.get("w_mm", 0.0))
        y1 = y0 + float(m.get("h_mm", 0.0))
        if x0 < -2.0 or y0 < -2.0 or x1 > W + 2.0 or y1 > D + 2.0:
            return "edge"

    if top_ms and not bot_ms:
        return "top_smt"
    if bot_ms and not top_ms:
        return "bottom_smt"
    if not top_ms and not bot_ms:
        return "unknown"

    # Both sides detected
    top_area = max((m.get("w_mm", 0) * m.get("h_mm", 0) for m in top_ms), default=0.0)
    bot_area = max((m.get("w_mm", 0) * m.get("h_mm", 0) for m in bot_ms), default=0.0)
    if top_area <= 0 or bot_area <= 0:
        return "unknown"
    area_ratio = max(top_area, bot_area) / min(top_area, bot_area)
    if area_ratio < 2.5:
        return "through_hole"
    return "large_body"
```

**Wire it into the group-assembly loop:**

In the plan-backed group assembly (around line 5577), after setting `seen_from_both_sides`:
```python
rep["mount_side"] = _classify_mount_side(plan_members)
```

For side-only groups, set `rep["mount_side"] = "edge"` if the feature is at the board  
edge, otherwise `"unknown"`.

---

### 4.4 Improved Deduplication in `merge_plane_hints` for Same-View Duplicates

**File:** `src/suwmairka/planes.py`, function `merge_plane_hints`, lines **312–504**

**Problem:** When the LLM emits N overlapping boxes for the same component in one view,  
the first box claims the CV plane (line 450: `claimed.add(bid)`), and subsequent boxes  
fall through to the "new VLM-only plane" branch (line 474). The containment check  
(lines 460–473: `inter ≥ 0.70 * area`) only skips hints that are INSIDE an existing  
plane — not hints that OVERLAP an already-added VLM-only plane at high IoU.

**Fix:** Before adding a new VLM-only plane, check if the hint overlaps substantially  
with any already-added VLM-only plane in this invocation.

**Add a `vlm_planes` set tracking VLM-only planes added during this call:**

```python
# After line 332 (before the hints loop):
vlm_added: list[dict[str, Any]] = []   # VLM-only planes added in this call

# In the per-hint loop, replace the "new VLM-only plane" block (lines 474–501):
# ... (after containment check passes, i.e. contained = False) ...
# Check for overlap with previously added VLM-only planes in this call
already_duplicate = False
for prev in vlm_added:
    pax0, pay0 = float(prev["x_mm"]), float(prev["y_mm"])
    pax1 = pax0 + float(prev["w_mm"])
    pay1 = pay0 + float(prev["h_mm"])
    ix0v = max(x0, pax0); iy0v = max(y0, pay0)
    ix1v = min(x1, pax1); iy1v = min(y1, pay1)
    inter_v = max(0.0, ix1v - ix0v) * max(0.0, iy1v - iy0v)
    prev_area = max(1e-6, float(prev["w_mm"]) * float(prev["h_mm"]))
    if inter_v >= 0.60 * min(area, prev_area):
        already_duplicate = True
        break
if already_duplicate:
    continue   # skip: same feature detected twice by LLM

n_planes += 1
new_plane = normalize_plane({"id": f"P{n_planes}", ...})
merged.append(new_plane)
vlm_added.append(new_plane)   # track for dedup
```

This reduces the JST/header case from 7 member_keys to 2–3.

---

### 4.5 `PART_HINT_PROMPT` — Add `mount_side` Field

**File:** `src/suwmairka/planes.py`, lines **522–530**

The LLM currently doesn't emit mounting-side information. Adding `mount_side` lets  
the app avoid running expensive cross-view geometry checks for components clearly  
identified as top-only or bottom-only SMD parts.

**Before:**
```python
PART_HINT_PROMPT = (
    "... Return ONLY a JSON array of objects with keys: label (short name), "
    "kind (connector|ic|shielded|module|component), bbox [x0,y0,x1,y1] as integers "
    "from 0 to 1000 on the image (x right, y down), "
    "height_mm (estimated height above the PCB surface in mm), confidence (0..1). "
    "Do not include coordinates outside 0..1000, no prose, no markdown."
)
```

**After:**
```python
PART_HINT_PROMPT = (
    "This is a rectified top-down photo of a small printed circuit board. Identify "
    "the main physical parts that rise above the board surface: connectors "
    "(USB-A, USB-C, micro-USB, JST/header), large ICs, inductors/shielded parts, "
    "buttons and modules. Ignore silkscreen text, traces, solder blobs, small "
    "passives and mounting holes. "
    "Return ONLY a JSON array of objects with keys: "
    "label (short name), "
    "kind (connector|ic|shielded|module|component), "
    "bbox [x0,y0,x1,y1] as integers 0–1000 on this image (x right, y down), "
    "mount_side: 'edge' if the part is at the board edge and its opening/body "
    "is visible from the other side too (USB ports, JST headers, side buttons); "
    "'top' if it is surface-mounted only visible from above (most ICs, shielded "
    "cans, top-mounted caps); 'bottom' if it appears to be a solder joint or "
    "bottom-mounted component; 'through' if it is a through-hole part visible "
    "from both sides (tall electrolytic caps, through-hole headers). "
    "height_mm (estimated height above PCB surface in mm), confidence (0..1). "
    "Do not include coordinates outside 0..1000, no prose, no markdown."
)
```

**Update `parse_part_hints`** to pass through the `mount_side` field:

In `parse_part_hints` (line ~591), add after the `confidence` extraction:
```python
mount_side_raw = str(item.get("mount_side") or "").strip().lower()
mount_side = mount_side_raw if mount_side_raw in ("top", "bottom", "edge", "through") else ""
if mount_side:
    entry["mount_side"] = mount_side
```

**Store on feature in `apply_part_hints`** (line ~4254):  
When a hint provides `mount_side`, copy it to the feature dict:
```python
if raw.get("mount_side"):
    best["mount_side"] = str(raw["mount_side"])
```

---

### 4.6 Use LLM `mount_side` Hints in `_compat`

Once features carry a `mount_side` field (from VLM or geometry inference), `_compat`  
can use it as a signal:

**Add to the cross-side non-connector branch** (after the area-ratio check):
```python
# If the LLM told us the mounting side, use it
a_ms = str(a.get("mount_side") or "")
b_ms = str(b.get("mount_side") or "")

if a_ms and b_ms:
    # LLM says both are top-only or both bottom-only → cannot be same cross-side component
    if a_ms == b_ms and a_ms in ("top", "bottom"):
        return False, 0.0
    # LLM confirms one is edge/through → allow more liberal threshold
    if a_ms in ("edge", "through") or b_ms in ("edge", "through"):
        if iou >= 0.20 or min_ov >= 0.45:
            return True, max(iou, min_ov * 0.85) + 0.15
        return False, 0.0
```

---

### 4.7 Optional: LLM Cross-Side Validation Pass

For high-value ambiguous merge decisions, a small VLM can confirm whether two image  
patches show the same physical component.

**New function** in `src/suwmairka/plane_project.py`:

```python
def _suggest_cross_side_merges_for_llm(self) -> list[dict[str, Any]]:
    """Return candidate cross-side merge pairs that scored in the gray zone.

    Each entry has:
      "top_patch_mm": [x0, y0, x1, y1] in top view mm
      "bot_patch_mm": [x0, y0, x1, y1] in bottom view mm (view-local)
      "top_view_id": str
      "bot_view_id": str
      "top_label": str
      "bot_label": str
      "score": float  — the geometric merge score (0.08–0.28)
      "area_ratio": float
    """
```

**New prompt** in `src/suwmairka/planes.py`:

```python
CROSS_SIDE_CONFIRM_PROMPT = (
    "You are shown two cropped images of the same PCB region. "
    "Image 1 is from the TOP side of the board. "
    "Image 2 is from the BOTTOM side of the board (flipped for alignment). "
    "Decide: are these two images showing the SAME physical component seen from "
    "opposite sides of the board? "
    "Reply with ONLY a JSON object: "
    '{"same_component": true|false, "confidence": 0.0–1.0, "reason": "one sentence"}. '
    "No prose, no markdown."
)
```

**Integration**: After `_choose_plan_alignment` has been called (so coordinates are  
correct), and before `project_cutouts`, run the validation on gray-zone candidates  
and merge/reject them based on LLM response with `confidence > 0.70`.

This step is **optional** — the system functions correctly without it; LLM validation  
only improves ambiguous cases.

---

## 5. Data Model Changes

### New fields on `joint_parts()` output (plan-backed group dict)

| Field | Type | Values | Meaning |
|-------|------|--------|---------|
| `mount_side` | str | `"edge"`, `"top_smt"`, `"bottom_smt"`, `"through_hole"`, `"large_body"`, `"unknown"` | Physical mounting classification |

### New field on individual feature dicts (view-local `features` list)

| Field | Type | Values | Meaning |
|-------|------|--------|---------|
| `mount_side` | str (optional) | `"top"`, `"bottom"`, `"edge"`, `"through"` | LLM-provided mounting hint |

### No breaking changes

All existing fields (`seen_from_both_sides`, `member_keys`, `side`, etc.) are preserved.  
`mount_side` is a new read-only annotation. Old saved project files load correctly  
(missing `mount_side` → ignored or treated as `"unknown"`).

---

## 6. Implementation Order

Implement in this order. Each step is independently testable.

**Step 1 — Dedup in `merge_plane_hints`** *(planes.py, 15 lines)*  
Add `vlm_added` tracking list; skip new VLM planes that overlap ≥60% with a previously  
added VLM plane in the same call. Reduces phantom member_keys.  
**Test**: Two identical/overlapping LLM boxes for the same connector → produces 1 feature, not 2.

**Step 2 — `_is_edge_item` helper and area-ratio gate in `_compat`** *(plane_project.py, 20 lines)*  
Add `_is_edge_item` closure inside `joint_parts()`.  
Add area-ratio gate (`> 3.5` → reject cross-side merge for interior components).  
Add exact-label lowered threshold.  
**Test**: Top IC at (20,5,8,8) + bottom "solder pad" at (20,5,2,2) → NOT merged (area_ratio=16).  
**Test**: Top JST at (53,8,4,8) overhanging edge + bottom JST at same position → merged.

**Step 3 — `mount_side` on `joint_parts()` output** *(plane_project.py, 20 lines)*  
Add `_classify_mount_side` function (uses W, D from closure).  
Annotate each merged group dict with `mount_side`.  
**Test**: Edge-overhanging USB-C → `mount_side="edge"`.  
**Test**: Interior component seen only on top → `mount_side="top_smt"`.  
**Test**: Interior component on both sides, area_ratio=1.2 → `mount_side="through_hole"`.

**Step 4 — `PART_HINT_PROMPT` update and `mount_side` in `parse_part_hints`** *(planes.py, 15 lines)*  
Update prompt string; add `mount_side` extraction in parser; copy to feature in `apply_part_hints`.  
**Test**: LLM response with `"mount_side": "edge"` → feature dict has `mount_side="edge"`.  
**Test**: LLM response without `mount_side` → feature dict has no `mount_side` key (graceful).

**Step 5 — Use `mount_side` hint in `_compat`** *(plane_project.py, 15 lines)*  
Add check: if both items have `mount_side` hints and they're incompatible (both "top" or  
both "bottom" cross-side), block merge. If one is "edge"/"through", relax threshold.  
**Test**: Two "top" features cross-side with LLM mount_side hints → blocked.

**Step 6 (Optional) — LLM validation of gray-zone merges** *(new function + prompt, 80 lines)*  
Implement `_suggest_cross_side_merges_for_llm()` and `CROSS_SIDE_CONFIRM_PROMPT`.  
Wire into `apply_part_hints()` as an optional second pass when LLM is available.

---

## 7. Test Cases

### test_merge_plane_hints_deduplicates_llm_duplicates

```python
def test_merge_plane_hints_deduplicates_llm_duplicates():
    """Five LLM detections of the same connector must produce at most 2 features."""
    from suwmairka.planes import merge_plane_hints
    # One CV-detected connector at (50, 8, 5, 8) in mm
    cv = [{"id": "P1", "x_mm": 50.0, "y_mm": 8.0, "w_mm": 5.0, "h_mm": 8.0,
            "kind": "connector", "label": "JST", "height_mm": 6.0,
            "source": "cv", "confirmed": False, "confidence": 0.8}]
    # Five overlapping LLM detections at nearly the same position
    hints = [
        {"kind": "connector", "label": "JST/header",
         "bbox_mm": [49.5 + i*0.3, 7.8, 55.0 + i*0.3, 16.0], "confidence": 0.7}
        for i in range(5)
    ]
    result = merge_plane_hints(cv, hints, 55.0, 18.0)
    jst_features = [f for f in result if "jst" in str(f.get("label","")).lower()
                    or "connector" in str(f.get("kind","")).lower()]
    assert len(jst_features) <= 2, (
        f"Expected ≤2 JST features after dedup; got {len(jst_features)}: "
        f"{[(f.get('label'), f.get('source')) for f in jst_features]}"
    )
```

### test_compat_area_ratio_gate_blocks_body_pad_merge

```python
def test_compat_area_ratio_gate_blocks_body_pad_merge():
    """Large IC top (8×8=64mm²) must NOT merge with its tiny bottom solder pads (2×2=4mm²)."""
    import sys; sys.path.insert(0, "src")
    from suwmairka.plane_project import PlaneProject
    p = _make_project(width_mm=55, depth_mm=18)
    top_v = {"id": "V1", "role": "top", "features": [
        {"id": "F1", "n": 1, "label": "large IC", "kind": "ic",
         "x_mm": 20.0, "y_mm": 5.0, "w_mm": 8.0, "h_mm": 8.0,
         "confirmed": False, "source": "cv"},
    ]}
    bot_v = {"id": "V2", "role": "bottom", "features": [
        # solder pads for the same IC — small area, same position
        {"id": "F1", "n": 1, "label": "large IC", "kind": "ic",
         "x_mm": 22.0, "y_mm": 7.0, "w_mm": 2.0, "h_mm": 2.0,
         "confirmed": False, "source": "cv"},
    ]}
    p.views = [top_v, bot_v]
    top_v["plan_alignment"] = "same"
    parts = p.joint_parts()
    assert len(parts) == 2, (
        f"IC body and pad must NOT be merged; got {len(parts)} groups: "
        f"{[(p.get('label'), p.get('seen_from_both_sides')) for p in parts]}"
    )
```

### test_compat_through_hole_merges_at_similar_area

```python
def test_compat_through_hole_merges_at_similar_area():
    """Through-hole cap (12×12 top, 10×10 bottom) at same position must merge."""
    import sys; sys.path.insert(0, "src")
    from suwmairka.plane_project import PlaneProject
    p = _make_project(width_mm=55, depth_mm=18)
    top_v = {"id": "V1", "role": "top", "features": [
        {"id": "F1", "n": 1, "label": "capacitor", "kind": "component",
         "x_mm": 10.0, "y_mm": 5.0, "w_mm": 12.0, "h_mm": 12.0,
         "confirmed": False, "source": "cv"},
    ]}
    bot_v = {"id": "V2", "role": "bottom", "features": [
        {"id": "F1", "n": 1, "label": "capacitor", "kind": "component",
         "x_mm": 11.0, "y_mm": 6.0, "w_mm": 10.0, "h_mm": 10.0,
         "confirmed": False, "source": "cv"},
    ]}
    p.views = [top_v, bot_v]
    top_v["plan_alignment"] = "same"
    parts = p.joint_parts()
    assert len(parts) == 1, (
        f"Through-hole cap must merge across top/bottom; got {len(parts)} groups"
    )
    assert parts[0].get("seen_from_both_sides") is True
    assert parts[0].get("mount_side") == "through_hole"
```

### test_mount_side_classification

```python
def test_mount_side_classification():
    """mount_side field is set correctly on joint_parts() output."""
    import sys; sys.path.insert(0, "src")
    from suwmairka.plane_project import PlaneProject
    p = _make_project(width_mm=55, depth_mm=18)
    p.views = [
        {
            "id": "V1", "role": "top",
            "plan_alignment": "same",
            "features": [
                # Edge-overhanging USB-C
                {"id": "F1", "n": 1, "label": "USB-C", "kind": "connector",
                 "x_mm": 5.0, "y_mm": -4.0, "w_mm": 11.0, "h_mm": 5.0,
                 "confirmed": False, "source": "cv"},
                # Interior SMD component
                {"id": "F2", "n": 2, "label": "IC", "kind": "ic",
                 "x_mm": 25.0, "y_mm": 8.0, "w_mm": 7.0, "h_mm": 7.0,
                 "confirmed": False, "source": "cv"},
            ],
        }
    ]
    parts = p.joint_parts()
    by_label = {str(p.get("label")): p for p in parts}
    assert by_label["USB-C"]["mount_side"] == "edge"
    assert by_label["IC"]["mount_side"] == "top_smt"
```

### test_part_hint_prompt_contains_mount_side

```python
def test_part_hint_prompt_contains_mount_side():
    """PART_HINT_PROMPT includes the mount_side field instruction."""
    import sys; sys.path.insert(0, "src")
    from suwmairka.planes import PART_HINT_PROMPT
    assert "mount_side" in PART_HINT_PROMPT
    assert "edge" in PART_HINT_PROMPT
    assert "through" in PART_HINT_PROMPT

def test_parse_part_hints_extracts_mount_side():
    """parse_part_hints stores mount_side from LLM response."""
    import sys; sys.path.insert(0, "src")
    from suwmairka.planes import parse_part_hints
    raw = '[{"label": "USB-C", "kind": "connector", "bbox": [100, 50, 300, 150], ' \
          '"height_mm": 3.2, "confidence": 0.9, "mount_side": "edge"}]'
    hints = parse_part_hints(raw, 55.0, 18.0)
    assert hints and hints[0].get("mount_side") == "edge"

def test_parse_part_hints_ignores_invalid_mount_side():
    """Unknown mount_side values are silently dropped."""
    import sys; sys.path.insert(0, "src")
    from suwmairka.planes import parse_part_hints
    raw = '[{"label": "Cap", "kind": "component", "bbox": [100, 200, 200, 300], ' \
          '"height_mm": 2.0, "confidence": 0.8, "mount_side": "sideways"}]'
    hints = parse_part_hints(raw, 55.0, 18.0)
    assert hints and "mount_side" not in hints[0]
```

---

## 8. File / Line Reference

| Change | File | Lines |
|--------|------|-------|
| `_is_edge_item` helper | `src/suwmairka/plane_project.py` | Add inside `joint_parts()` near line 5300 |
| `_compat` area-ratio gate | `src/suwmairka/plane_project.py` | Lines 5326–5333 (replace cross-side non-connector branch) |
| `_classify_mount_side` | `src/suwmairka/plane_project.py` | Add after line 5591 (after sort, before return) |
| Wire `mount_side` onto rep dict | `src/suwmairka/plane_project.py` | Line ~5577 (after `seen_from_both_sides`) |
| `vlm_added` dedup in `merge_plane_hints` | `src/suwmairka/planes.py` | Lines 474–501 (new VLM plane branch) |
| `PART_HINT_PROMPT` update | `src/suwmairka/planes.py` | Lines 522–530 |
| `parse_part_hints` `mount_side` extraction | `src/suwmairka/planes.py` | Lines 591–607 (after `height_mm` extraction) |
| `apply_part_hints` copy `mount_side` to feature | `src/suwmairka/plane_project.py` | Line ~4254 (after label/kind update) |
| `_compat` use LLM `mount_side` hint | `src/suwmairka/plane_project.py` | Inside new `_compat` cross-side block |
| `CROSS_SIDE_CONFIRM_PROMPT` (optional) | `src/suwmairka/planes.py` | After `PART_HINT_PROMPT` |
| LLM validation function (optional) | `src/suwmairka/plane_project.py` | New method near `apply_part_hints` |

---

## 9. What Changes for the User

**Before:** `joint_parts()` returns groups with `seen_from_both_sides=True/False` and  
no explanation of why a component is on both sides. JST connectors may show 7+  
member_keys from duplicate LLM detections.

**After:**
- Each group has `mount_side` = `"edge"` / `"top_smt"` / `"bottom_smt"` /  
  `"through_hole"` / `"large_body"` / `"unknown"`.
- JST with 5 overlapping LLM detections → 2 member_keys (1 CV + 1 VLM).
- Large IC body (top, 8×8) does NOT falsely merge with its solder pads (bottom, 2×2).
- Same through-hole capacitor seen from both sides at similar area → correctly  
  merged into one group with `mount_side="through_hole"`.
- LLM-provided `mount_side="edge"` hints help `_compat` make better decisions  
  without requiring a second LLM call.

The `mount_side` field can be shown in the Part inspector meta text  
(`project_window.py` lines 3451–3471) alongside `seen_from_both_sides`.

---

## 10. Safety Contract (Unchanged)

All new logic is **heuristic only**. It changes which features are grouped together,  
but every resulting feature still has `confirmed=False` until a human reviews it.  
No geometry or export is produced without human confirmation.

The LLM validation step (§4.7) only proposes additional merges. All VLM suggestions  
remain `confirmed=False` and are never automatically exported.

---

## 11. Implementation Notes

Implemented in `src/suwmairka/plane_project.py`, `src/suwmairka/planes.py`,
`src/suwmairka/qtapp/project_window.py`; tests in `tests/test_component_joining.py`.

- **Area-ratio gate (§4.2):** the exact-label rescue condition is `iou >= 0.25`
  only (not `or min_ov >= 0.60` as drafted). A solder pad fully inside the IC body
  has `min_ov = 1.0` but `iou ≈ 0.06`; the draft condition would have merged the
  body/pad pair that the gate exists to block (and its own test asserts they stay
  separate). Requiring IoU keeps "position very close" meaningful for differing sizes.
- **Step 6 (optional):** `CROSS_SIDE_CONFIRM_PROMPT` (planes.py) and
  `PlaneProject._suggest_cross_side_merges_for_llm()` (plane_project.py) are
  implemented as helpers returning gray-zone candidate pairs; they are not
  auto-wired into a new LLM subprocess call.
- **UI:** the Part inspector meta text shows the `mount_side` classification
  (Edge-mounted / Top-side SMD / Bottom-side SMD / Through-hole / Body + pads).
