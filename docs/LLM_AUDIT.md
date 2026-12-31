# Local LLM Usage Audit

**Date:** 2026-12-31  
**Scope:** `src/suwmairka/`, `scripts/`, integration wiring in `qtapp/`  
**Purpose:** Identify inefficiencies, missed opportunities, and actionable improvements for local VLM usage.

---

## 1. Current pipeline overview

The app runs two distinct local-VLM passes, both optional and both using
`mlx-community/Qwen3-VL-4B-Instruct-4bit` via `mlx_vlm`:

| Pass | Script | Trigger | What it does |
|------|--------|---------|--------------|
| **View hints** | `scripts/analyze_views_llm.py` | Analyze button (checked by default) | Classifies view role (top/bottom/front/…), coarse connector bboxes, outline polygon candidate, `ignored_elements` |
| **Silkscreen OCR** | `scripts/guided_hints.py` | Separate "Run AI hints" action | Tiles the rectified board image, reads silkscreen designators (R11, C3, …), multi-layout consensus + targeted grounding |

A third standalone script (`scripts/detect_planes_llm.py`) exists for
standalone part-hint generation but is **not wired into the GUI or analysis
worker**; it must be run manually from the command line.

### Data flow

```
Photo files
  │
  ▼
AnalysisWorker._run_steps()
  ├─ classify_roles()          ← CV only: board quad detection to separate plan vs side
  ├─ process_view()            ← CV only: rectify + detect_board_polygon + detect_planes
  ├─ _fuse_plan_outlines()     ← CV only: score + merge top/bottom outlines
  ├─ classify_side_roles()     ← CV only: wall matching via connector projection
  ├─ analyze_side_views()      ← CV only: connector height from silhouette
  ├─ _build_llm_inputs()       ← Prepare padded JPEG for VLM
  └─ [optional] _run_llm()     ← subprocess: analyze_views_llm.py
       └─ apply_llm_hints()
            ├─ role override (only if CV produced "unknown")
            ├─ rotation hint
            ├─ outline polygon candidate  (snapped to CV contour ≤ 1.4 mm)
            ├─ connector bboxes           (snapped to foreground mask, IoU merge)
            └─ llm_outline_candidate      (top/bottom/both vote for fuse step)
```

---

## 2. Findings

### F-01 · `detect_planes_llm.py` is not integrated — dead script

**Problem:**  
`scripts/detect_planes_llm.py` sends a `PART_HINT_PROMPT` to the VLM
requesting labelled part bboxes (label, kind, bbox 0–1000, confidence).
`suwmairka.planes` has the full `parse_part_hints` and `merge_plane_hints`
machinery ready to consume this output.  But the analysis worker never calls
this script: `PART_HINT_PROMPT` is defined in `planes.py`, the script exists,
but there is no wiring in `AnalysisWorker._run_steps()` or anywhere in the GUI.

**Root cause:**  
The part-hint pipeline was built but left as a standalone dev tool, never
connected to the main analysis loop.

**Impact:**  
Part detection is 100% CV-only colour/morphology (`detect_planes`).
The VLM's ability to identify connector type (USB-A vs JST vs micro-USB),
IC packages, shielded parts, etc. by visual appearance is completely unused
during normal workflow.  Human users must edit all part labels and kinds manually.

**Fix (low complexity):**  
In `AnalysisWorker._run_steps()`, after the existing `_run_llm()` block that
handles view hints, add a second subprocess call to `detect_planes_llm.py` on
the processed rectified board image.  Merge results with `merge_plane_hints()`
inside `apply_llm_hints()`.  Add a `run_plane_hints` flag parallel to
`run_llm` with a UI checkbox (or fold it into the same "Run AI hints" action).

---

### F-02 · View-role classification ignores the VLM during the CV classify step

**Problem:**  
`classify_roles()` uses only `detect_board_quad()` (edge/contour detection)
to decide top vs bottom vs side.  The VLM view-hint script does classify roles,
but it only runs **after** CV processing — meaning the initial CV processing
is done with potentially wrong role assignments.  For side views, role is
assigned by order of import, not by content.

**Root cause:**  
The design keeps CV and VLM passes strictly sequential to avoid blocking.
Roles are fixed before VLM runs; `apply_llm_hints` can override only
`"unknown"` roles, not already-auto-assigned ones.

**Impact:**  
If two top-down photos are both auto-assigned "top" and "bottom" in wrong
order, the bottom outline is used for the top calibration.  Front/back/left/right
confusion is common when photos arrive in an unexpected order.

**Fix (medium complexity):**  
Run a lightweight single-pass VLM classification *before* `process_view()`.
Create a cheap pre-classification script (or reuse `analyze_views_llm.py`
with `--max-tokens 60` asking only for `role` and `rotation_deg`) and call it
synchronously before the first `process_view()`.  Alternatively, make
`apply_llm_hints` override auto-assigned (not just "unknown") roles when
VLM confidence is high.

---

### F-03 · Component detection is purely colour-geometric; no cross-view identity

**Problem:**  
`detect_planes()` in `planes.py` finds part blobs by:
1. Green-mask subtraction — `g - max(r,b) > 6` (simpler than HSV; keeps dark-green shadows)
2. Morphological open/close to remove traces/silkscreen
3. Connected-component stats → reject too-small (`< 4 mm²`), non-solid (`fill < 0.28`, solidity `< 0.42`) blobs
4. Rule-based `_kind_and_height()` classifying by HSV median, aspect ratio, area, edge proximity — e.g. `edge_dist ≤ 1.2 mm` + `area ≥ 12 mm²` + `aspect ≥ 1.65` → connector; `area ≥ 70 mm²` + `val < 120` → IC
5. Up to 24 candidates returned, sorted by `contour_area × solidity`

The VLM is **not asked to identify individual components** in the main
analysis pass (see F-01).  Cross-view identity of the same component
(top view vs bottom view vs side view) is handled by geometric IoU overlap
only: `joint_parts()` clusters plan detections from top+bottom views using
IoU thresholds: same-role pairs need IoU ≥ 0.28 or min-overlap ≥ 0.55 with
size ratio ≤ 2.2; cross-role connectors need IoU ≥ 0.25.

**Root causes:**
- Green-mask heuristic (`g - max(r,b) > 6`): boards without green solder mask (blue, black, red)
  produce noisy detections — `detect_board_polygon()` returns `None` for non-green boards too.
- `_kind_and_height()` uses no texture, no VLM, no trained model.  A USB-A
  connector and a large electrolytic capacitor can share the same HSV+aspect
  signature.
- IoU-only cross-view grouping breaks when: (a) top and bottom views are
  misaligned by more than half a component width, (b) a large component on
  the top completely covers a smaller bottom component, (c) the alignment
  mode (flipX / flipY / flipXY) is wrong — chosen by solder-mask overlap
  scoring, which can fail silently on nearly-symmetric boards.
- Side-view scale is a single affine value derived from silhouette bounding-box
  width; no perspective correction is applied to side photos (they are assumed
  roughly orthographic).  No lens distortion correction exists anywhere.

**Impact:**  
Part labels default to "Component", "IC / module", "Connector" etc.  Users
must manually rename every part.  When alignment mode is wrong, top+bottom
components fail to group, appearing as duplicates.

**Fix (medium complexity — VLM labels):**  
Integrate `detect_planes_llm.py` (see F-01).  The existing `merge_plane_hints`
already handles IoU-based renaming.  Additionally, tell the VLM which
components were already detected by CV (pass their bboxes in the prompt)
so it can provide per-component labels without redundant detection.

**Fix (medium complexity — cross-view identity):**  
In `joint_parts()`, add a label-match bonus alongside IoU: two components
with an identical VLM-assigned label that has above-threshold overlap should
merge even when IoU < 0.28.  This is already partially coded
(`label_bonus = 0.08`) but only applies when labels are set.

---

### F-04 · Outline detection uses VLM only as a tiebreaker vote, not as a first-pass candidate

**Problem:**  
`_fuse_plan_outlines()` runs `detect_board_polygon()` independently on the
top image, the bottom image, and their combination.  The VLM's
`outline_candidate` field (`top` / `bottom` / `both`) is used only as a
tiebreaker when CV scores for the three candidates are within a narrow range.
The VLM-provided `outline_points` polygon is snapped to the CV contour with
a ≤ 1.4 mm tolerance and **discarded if it doesn't match within that tolerance**.
The polygon request also runs into the 420-token budget (see F-13): outline
polygons are frequently truncated after 15–20 of the requested 40 points,
making them further unusable for snapping.

The VLM-provided `outline_points` are **never** directly used to determine
the board shape; they can only confirm or slightly adjust an existing CV
contour.

**Root causes:**
- Deliberate design choice: "LLM outline points are snapped to the deterministic
  detailed contour (≤ 1.4 mm), validated for simplicity/area, else discarded."
  (`plane_project.py` line ~3807).  This avoids hallucinated outlines becoming exported
  geometry, but it also means the VLM cannot help with cases where CV fails
  (dark boards, cluttered backgrounds, partial views).
- `detect_board_polygon()` returns `None` when green fraction is outside
  `[0.08, 0.97]` (non-green boards) or the largest component is < 20% of
  the board envelope — falling back to a simple rectangle outline.

**Impact:**  
On boards with non-green solder mask, low contrast, or cluttered scene,
`detect_board_quad()` and `detect_board_polygon()` can fail or produce
jagged/incorrect outlines.  The VLM which can clearly "see" the board edge
is not permitted to help.

**Fix (low complexity):**  
Increase the VLM outline snap tolerance from 1.4 mm to a configurable value
(e.g. 3–5 mm) for the initial pass, used only when CV polygon quality is below
a threshold (e.g. `view_quality < 0.5`).  The snapped polygon would still be
marked `outline_source = "vlm_assisted"` and shown with a visual indicator
in the editor, requiring human confirmation before export.

**Fix (medium complexity):**  
Add a dedicated VLM-first outline mode: when board quad detection fails,
use the VLM outline polygon directly as a starting seed for the contour
tracer (`detect_board_polygon` can accept an initial bbox hint via
`_llm_outline_bbox_norm`).  This is already half-implemented in
`_process_side_view()` for side views (line ~497: `llm_bbox_fallback`).
Extend this same fallback pattern to plan views.

---

### F-05 · Side-view LLM bbox used only as crop hint, not for board edge

**Problem:**  
For side views, `apply_llm_hints()` stores the VLM-provided outline bbox as
`v["_llm_outline_bbox_norm"]`, which `_process_side_view()` uses as a
fallback crop region when paper-background segmentation fails.  This is the
only place VLM geometry is used as actual input to CV processing.

However, the LLM prompt asks for a **detailed outline polygon** (`outline_points`)
for side views too; this polygon is parsed but never applied to side views
(only plan views get the ≤1.4mm snap attempt).

**Root cause:**  
Side-view outlines are built from silhouette segmentation (`segment_profile`)
which is usually reliable.  VLM polygon for side views was not prioritised.

**Impact:**  
For side photos with ambiguous backgrounds (light-coloured PCB on white paper),
silhouette segmentation misses the board edge.  The VLM could correctly
identify the board boundary but its polygon is ignored.

**Fix (low complexity):**  
In `apply_llm_hints()`, after setting `v["_llm_outline_bbox_norm"]`, also
set `v["_llm_outline_points_norm"]` from the VLM's polygon.  Pass this into
`_process_side_view()` and use it to seed the contour extraction when
`segment_profile` returns low-confidence results.

---

### F-06 · Single VLM call per photo; no structured chain-of-thought for hard cases

**Problem:**  
Both `analyze_views_llm.py` and `detect_planes_llm.py` make exactly one
VLM call per image with a large monolithic prompt.  The prompt for view hints
asks for role, rotation, frame, outline_bbox, outline_points (up to 40 pts),
connector list, outline_candidate, ignored_elements, and notes — all in one
JSON object at `max_tokens=420`.

A 4B parameter model at 420 tokens cannot reliably produce all of these
fields correctly.  Empirically: role and rotation are almost always correct;
outline polygon and connector bboxes are inconsistent.  Connector `confidence`
values are **hardcoded to 0.6** in the parser (`parse_view_hint()` line ~129`)
rather than read from the VLM response — making confidence meaningless.

**Root cause:**  
Monolithic prompt design; no structured decomposition.

**Impact:**  
Outline polygon and connector boxes are often wrong or incomplete.
The confidence values attached to connectors (hardcoded `0.6` in parser)
are meaningless.

**Fix (medium complexity):**  
Split into two calls:
1. **Role + rotation** (simple, 30 tokens): `{"role": "top", "rotation_deg": 0}`
2. **Connector boxes** (only for plan views with known role): send the
   rectified image with a focused prompt asking only for connector bboxes.

For the silkscreen OCR pass in `guided_hints.py`, the existing two-layout
tile consensus is well-designed; no structural changes needed there.

---

### F-07 · Geometric relationships between photos are used but not validated

**Problem:**  
The geometric relationship between top/bottom/side views is used in:
- `plan_alignment()` to decide flipX/flipY/flipXY for top↔bottom matching,
  scored by solder-mask overlap + hole-position matching across 4 dihedral
  transforms
- `_wall_interval_for_box()` to project top-view component positions onto
  each side-view wall (with correct mirroring per role)
- `analyze_side_views()` to measure component heights from side silhouettes
  using `silhouette_top_px - slab_top_row` / `px_per_mm`

However:

**No cross-view consistency check exists.**  There is no code that validates
the detected outline from one view against another, no triangulation, and no
bundle-adjustment.  Multi-view data is used only for outline fusion (solder-mask
OR) and weighted-median height averaging.

**Side-view scale is a single affine value:** `local_width_mm / silhouette_bbox_width_px`.
Side photos are assumed to be nearly orthographic (camera roughly perpendicular
to the wall).  No perspective correction is applied.  Off-angle photos
silently produce wrong height estimates.

**Alignment mode fails on symmetric boards:** When solder-mask fraction is < 5%
on either side, the code defaults to `"flipx"` without verification
(`_choose_plan_alignment()` line ~4233`).  Symmetric boards (identical
components on both faces, symmetrically placed holes) can have all four
dihedral transforms score similarly — the wrong one is chosen silently.

**Root causes:**  
- Each photo is processed independently with its own perspective model; no
  cross-photo geometric constraint is imposed.
- No lens distortion model: pipeline assumes negligible radial distortion.
  `benchmark.py` explicitly notes "lens distortion/annotation error" as an
  unresolved error source.

**Impact:**  
Connector heights measured from side views can be off by 1–3 mm when the
camera is not perfectly perpendicular.  Component grouping across top/bottom
fails silently when alignment mode is wrong.

**Fix for the VLM (low complexity):**  
Ask the VLM for coarse connector positions **in both top and front/side images**
in the same session.  Cross-compare the VLM's x-positions from the top view
to those from the front view (they should match in the shared wall coordinate).
Discrepancies > some threshold flag potential alignment-mode errors to the user.

**Fix for alignment (medium complexity):**  
Add a verification step after `_fuse_plan_outlines()`: for each detected
connector, project its top-view box to the bottom frame using the current
alignment mode and check if a corresponding blob exists in the bottom
foreground mask.  When fewer than 50% of connectors find a match, try the
alternative alignment mode and pick the better one.

---

### F-08 · Silkscreen OCR and part detection run as separate processes without data sharing

**Problem:**  
View hints (`analyze_views_llm.py`) and silkscreen OCR (`guided_hints.py`)
are independent subprocess calls.  View hints already know the connector
locations (bboxes).  The OCR pass re-rectifies the same images and knows
nothing about where connector bodies are.

**Root cause:**  
Sequential, decoupled pipeline design.

**Impact:**  
Silkscreen OCR tiles the entire board uniformly, including regions occupied
by connector bodies or large ICs where silkscreen is hidden.  The VLM wastes
inference time on non-silkscreen areas, and may confuse connector labels for
silkscreen text.

**Fix (low complexity):**  
Pass the connector mask (from view hints) to `guided_hints.py` as an exclusion
zone.  When cropping OCR tiles, blank out the rectangular regions of known
connectors.  This requires adding `--exclude-boxes` or reading the view hints
artifact before tiling.

---

### F-09 · Component labels from VLM are confirmed independently of silkscreen text

**Problem:**  
The view-hint VLM assigns connector labels like "USB-A", "USB-C", "JST".
The silkscreen OCR VLM reads designators like "J1", "J2", "USB1".
These two datasets are **never cross-referenced**.  A USB-A connector with VLM
label "USB-A" and silkscreen text "J1" at the same location could be
automatically named "USB-A (J1)" but isn't.

**Root cause:**  
Different artifacts; no post-processing join step.

**Impact:**  
Part labels in the exported 3D model and editor are either generic VLM labels
or nothing.  The designator text that is most useful for enclosure designers
(which port is J1?) is stored separately in `hints.json` with no geometry.

**Fix (medium complexity):**  
After both VLM passes complete, add a joining step in `apply_llm_hints()`:
for each OCR-confirmed silkscreen label, find the nearest plan part whose
bounding box centre is within N mm and whose kind matches; annotate the part
with `designator = "J1"`.  Since silkscreen text is printed adjacent to the
component (not inside its body), use a proximity search with a 5–8 mm radius
rather than containment.

---

### F-10 · VLM cannot see across photos simultaneously; geometric cross-photo reasoning is absent

**Problem:**  
Both VLM passes process one image at a time.  The VLM never sees: "this is
the top view, this is the front view — where does that USB connector appear
in both?"  All cross-view geometry is handled by CV heuristics after the
fact.

A model like Qwen3-VL-4B-Instruct supports multi-image input (the existing
`analyze_views_llm.py` passes one image per call, `guided_hints.py` passes
one tile per call).  Multi-image prompting is not used.

**Root cause:**  
Processing is designed photo-by-photo for simplicity and to minimise token
count.

**Impact:**  
Missed opportunity: showing the model the top view + front view simultaneously
and asking "which side of the board does the USB-A face?" would give a more
reliable orientation answer than the CV silhouette-projection scoring in
`classify_side_roles()`.

**Fix (low complexity — targeted use only):**  
For the `outline_candidate` vote (`top` / `bottom` / `combined`), instead of
asking each view independently, send both top and bottom images to the VLM in
one call with the prompt "Which of these two views shows the board outline more
clearly?"  This costs two images per call but produces a more reliable
`_fuse_plan_outlines()` vote.

**Fix (medium complexity — side-role verification):**  
For each side view, send the side image + the top-view plane image together
with the prompt "The top view is on the left. Mark on the top-view which edge
of the board this side photo shows."  Use the VLM's response as a soft prior
in `classify_side_roles()` scoring.

---

### F-11 · Height estimation from side views is fragile; VLM height hint is unused

**Problem:**  
`analyze_side_views()` measures connector heights by:
1. Projecting the connector's top-view bounding box onto the side wall
2. Reading the silhouette vertical extent at those x columns
3. Subtracting the detected PCB slab row to get height above board

This works when: (a) the projection is correct, (b) the slab band is detected,
(c) the connector silhouette columns are clean.  If any step fails, `height_mm`
stays at the default value from `_kind_and_height()` (e.g. 6.0 mm for connectors).

The VLM prompt includes `notes` and `ignored_elements` but **no height field**.
The VLM can clearly see the relative height of a USB-A socket in a side photo.

**Root cause:**  
The VLM hint schema (`analyze_views_llm.py`) does not include a `height_mm`
field.  The `planes.py` hint schema (for `detect_planes_llm.py`) includes
`height_mm` in `PART_HINT_PROMPT`, but that script is not integrated (see F-01).

**Impact:**  
Connector heights in the exported 3D model default to 6–12 mm estimates.
For enclosure design, accurate connector height is critical (the cutout must
clear the connector body with ≤ 0.5 mm tolerance).

**Fix (low complexity):**  
Add `height_mm` to the VLM connector schema in `analyze_views_llm.py`'s PROMPT:
"For each connector also estimate height_mm above the board surface."
Parse the value in `parse_view_hint()` and pass it through `apply_llm_hints()`
to `merge_plane_hints()` where it already accepts `height_mm`.

---

### F-12 · Silkscreen OCR tiles cover the whole board uniformly; overlap is suboptimal

**Problem:**  
`plan_ocr_tiles()` creates 3–4 overlapping horizontal strips across the full
rectified board.  The overlap is designed to avoid splitting a label that
falls on a tile boundary.  However:
- The tiles are purely horizontal (no vertical tiling)
- The overlap strategy is fixed (wide/narrow layouts; not adaptive to board aspect)
- Dense ICs near the board centre may need smaller tiles at higher resolution
- Edge-mounted connectors at the board perimeter are always clipped at the tile left/right edge

**Root cause:**  
Fixed tiling parameters tuned for a 55×35 mm landscape board (the fixture
real photo).

**Impact:**  
On square or portrait boards, wide horizontal tiles perform poorly.
On boards with many closely-spaced designators (dense BGA area), tiles at
24 px/mm produce ~1.3 px per character for a 0.5 mm silkscreen font —
at the VLM's reliable reading limit.

**Fix (low complexity):**  
Add a portrait/square layout that tiles vertically.  Extend `plan_ocr_tiles()`
with a `"tall"` layout that produces horizontal tiles on a rotated image.
Select layout based on board aspect ratio in `guided_hints.py`.

**Fix (medium complexity):**  
Make the tiling adaptive: after the first tile pass, identify regions with
many unconfirmed candidates and re-tile those regions at higher resolution
(e.g. 48 px/mm tiles 200×200 px).  This is already partially implemented
via the `--detail-px-per-mm` targeted refinement pass, which runs grounding
then close-up crops.

---

### F-13 · `max_tokens=420` for view hints is insufficient for long outline polygons

**Problem:**  
The VLM is asked to output a JSON object with up to 40 outline polygon points
(80 numbers), plus connector bboxes, plus role/rotation/notes.  At 420 tokens,
the response is frequently truncated (the existing code detects this and logs
a warning, but does not retry).

**Root cause:**  
Conservative `max_tokens` chosen to keep inference fast on small GPUs.

**Impact:**  
Outline polygons are often cut after 15–20 points, producing an incomplete
shape that is then useless for the snap step.

**Fix (low complexity):**  
Split the prompt into two calls (see F-06).  The first call (role + rotation)
needs ~30 tokens.  The second call (connector bboxes only, no polygon) needs
~150 tokens.  The polygon request can be dropped from the main analysis pass
entirely; the CV polygon is already higher quality when it succeeds.
Alternatively, increase `max_tokens` to 600–800 specifically for the outline
polygon call.

---

### F-14 · No prompt versioning or model capability check

**Problem:**  
Both scripts hardcode `mlx-community/Qwen3-VL-4B-Instruct-4bit` and a
specific `revision`.  The prompts are plain string constants; there is no
mechanism to select simpler prompts for smaller models or take advantage of
newer model capabilities.

**Root cause:**  
Single-model design; no abstraction layer.

**Impact:**  
When users run a different model (e.g. `Llama-3.2-11B-Vision` or
`SmolVLM-500M`), the same prompts are used even though a 500M model cannot
reliably output structured JSON with 40-point polygons.

**Fix (low complexity):**  
Add a `--prompt-profile` flag: `minimal` (role + rotation only, 60 tokens),
`standard` (current behaviour, 420 tokens), `full` (role + polygon + parts,
800 tokens).  Default to `minimal` for models with ≤ 2B parameters.

---

## 3. Missed opportunities summary

| Opportunity | Effort | Expected benefit |
|---|---|---|
| Integrate `detect_planes_llm.py` into the analysis worker | Low | Auto-label connector types, IC, shielded parts |
| Cross-reference VLM labels with OCR designators | Medium | "USB-A (J1)" auto-naming |
| Use multi-image prompting for top+front side-role verification | Low | Fewer wrong side-role assignments |
| Ask VLM for `height_mm` per connector in view hints | Low | More accurate cutout depth |
| Use VLM outline bbox as a seeding hint for CV polygon tracer | Low | Recover outline on dark/non-green boards |
| Mask known connector blobs before silkscreen OCR tiling | Low | Fewer OCR hallucinations |
| Split monolithic view-hint prompt into role-only + parts calls | Medium | Less truncation, better accuracy |
| Adaptive re-tiling of dense designator regions | Medium | Better OCR recall on dense boards |

---

## 4. Root cause themes

**Theme A — Strict firewall "VLM never contributes geometry"**  
The 1.4 mm snap tolerance and the prohibition on VLM outline usage have good
safety justification but are over-applied.  The VLM can contribute a *seed*
or *tiebreaker* without directly becoming exported geometry, especially when
wrapped in a "requires human confirmation" flag.

**Theme B — Monolithic prompts**  
Asking a 4B model to simultaneously output role, rotation, a 40-point polygon,
connector bboxes, and notes in one JSON object exceeds the reliable structured
output window.  Breaking into focused, smaller calls would improve all outputs.

**Theme C — Single-image processing**  
Every VLM call is photo-by-photo.  Cross-photo geometric relationships that
the model could reason about (which edge of the top view matches the front
photo?) are left entirely to classical CV.  Targeted multi-image prompts
for a small number of ambiguous cases would improve accuracy with minimal
overhead.

**Theme D — Siloed artifacts**  
View hints and silkscreen OCR hints are written to separate JSON files and
never joined.  A post-processing step to spatially join these two datasets
would enable automatic part designator labelling at no additional VLM cost.

---

## 5. Prioritised fix list (for a less capable executor)

Each fix below is self-contained and does not require architecture changes.

### Priority 1 — High value, low risk

**Fix A: Integrate part hints into the analysis worker**  
File: `src/suwmairka/qtapp/analysis_worker.py`  
After the existing `_run_llm()` block (line ~157), add:
```python
if self.run_llm and self.llm_script and self.llm_py and self.work_dir:
    # run detect_planes_llm.py on each processed plan view
    for v in project.views:
        if v.get("role") in PLAN_ROLES and v.get("plane_image"):
            # call detect_planes_llm.py --image <plane_image> --report <report.json> --out <tmp>
            # then project.apply_part_hints(parsed_hints, view_id=v["id"])
            pass
```
Add a new method `apply_part_hints(hints, view_id)` to `PlaneProject` that calls
`merge_plane_hints(view["features"], hints, ...)` and saves.  Add a checkbox
"Label parts with AI" in the Analyze panel (default: on when VLM available).

**Fix B: Add `height_mm` to view-hint connector schema**  
File: `scripts/analyze_views_llm.py`, `PROMPT` constant  
Add to the connectors array description:  
`"height_mm (estimated height above PCB surface in mm, e.g. 12.0 for USB-A)"`  
File: `scripts/analyze_views_llm.py`, `parse_view_hint()`  
Parse `height_mm` from each connector object and include it in the output.  
No downstream changes needed; `apply_llm_hints()` → `merge_plane_hints()` already
passes `height_mm` through.

**Fix C: Pass VLM outline bbox as seed for plan polygon tracer**  
File: `src/suwmairka/plane_project.py`, `process_view()` (line ~1614)  
When `detect_board_quad()` succeeds but `view_quality < 0.4`, and
`v.get("_llm_outline_bbox_norm")` is set, call `detect_board_polygon()` with
the VLM bbox as an initial seed before falling back to the standard polygon.  
Mark result `outline_source = "vlm_assisted"`.

### Priority 2 — Medium value, low risk

**Fix D: Mask connector blobs before silkscreen OCR**  
File: `scripts/guided_hints.py`, `_tile_image()` function  
After computing tiles, blank out connector regions: load the view hints artifact
(if present in the same project), convert connector bboxes to tile pixels, fill
with background colour before passing to the VLM.

**Fix E: Split the monolithic view-hint prompt into two sequential calls**  
File: `scripts/analyze_views_llm.py`  
Call 1: `{"role": ..., "rotation_deg": ...}` — max_tokens=60  
Call 2 (plan views only, after Call 1 confirms role): connector bboxes only — max_tokens=200  
Removes the token pressure that causes polygon truncation.

**Fix F: Cross-reference VLM connector labels with OCR designators**  
File: `src/suwmairka/plane_project.py`, `apply_llm_hints()` (after label merge)  
After view hints are applied, if `llm_view_hints.json` and `hints.json` both exist,
iterate over confirmed silkscreen labels; for each one, find the plan part whose
centre is closest (within 8 mm); if the part has no user label, set
`part["label"] = f"{connector_type} ({designator})"`.

### Priority 3 — Medium value, medium complexity

**Fix G: Multi-image top+front prompt for side-role verification**  
File: `src/suwmairka/qtapp/analysis_worker.py`, `_run_steps()`  
After `classify_side_roles()`, for any auto-assigned side view with confidence
< 0.4, run the VLM with both the top-view LLM input and the side-view LLM input
in the same call: "The first image is the top view. Which edge of the board
(left/right/top-edge/bottom-edge) does the second image show?"  Use the response
to verify or correct the CV-assigned side role.

**Fix H: Adaptive tile resolution for dense boards**  
File: `scripts/guided_hints.py`  
After the first tile pass, count unconfirmed candidates per board area.
If unconfirmed density > 0.5 per cm², create a 48 px/mm sub-tile over that
region and run a third VLM call.  Cap at 2 extra calls per view.

---

## 6. What the current pipeline does well (do not regress)

- **Safety boundary:** VLM output never bypasses human confirmation for
  geometry or export.  `hints_only=True`, `used_for_geometry=False` are
  enforced by `build_hint_artifact()`.
- **Multi-layout OCR consensus:** Two independent tile layouts with intersection
  filtering is a reliable way to reduce VLM hallucination in silkscreen OCR.
- **Snap to foreground mask:** `merge_plane_hints()` snaps coarse VLM bboxes
  to the actual detected foreground pixels, preventing misplaced boxes from
  polluting exports.
- **Cancellable subprocess:** The VLM runs in a subprocess with SIGTERM/SIGKILL
  on user cancel.  This is correct.
- **No network dependency:** Everything runs locally.  Do not add cloud API calls.
