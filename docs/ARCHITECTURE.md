# Architecture

Suwmairka is organized around a deterministic geometry pipeline with two front ends: a command-line interface for single-photo reconstructions and a native PySide6 desktop application for multi-view projects.

## Pipeline overview

```text
photo + caliper spans
        │
        ▼
outline.py ──► geometry.py ──► rectify.py ──► shape.py / features.py / planes.py
board corners   calibration     rectified      outline, holes, part boxes
                                image
                                                     │
                                                     ▼
                                        export.py / plane_project.py
                                        SVG, DXF, OBJ, JSON, previews
```

### Calibration

Board corners in photo pixels define a projective transform from a unit square. Each caliper span with photo endpoints `p1, p2`, normalized deltas `(du, dv)`, and length `L` gives a linear equation in `A = W²` and `B = H²`:

```text
(du²)·A + (dv²)·B = L²
```

Two spans with independent directions determine `W` and `H`. The solver (`geometry.solve_board_dimensions`) checks rank and conditioning, then refines the solution with robust nonlinear least squares over distance residuals. One span, parallel spans, or degenerate measurements are rejected with an explanatory error.

The resulting image-to-board homography maps photo pixels to millimetres and drives rectification, feature extraction, previews, and vector exports.

### Board detection and rectification

`outline.py` detects a four-sided board from luminance, saturation, and colour-gradient evidence, supporting uniform studio backgrounds and cluttered scenes (green solder-mask fallback). Each solved side is checked for a real colour step; weak edges produce a review warning. Manual corner placement is always available.

`rectify.py` warps the board into a metric orthographic frame. The pipeline writes raw and enhanced images, an edge map, an analysis sheet, a straightening proof, and a hole-candidate contact sheet.

### Geometry extraction

- `shape.py` traces the solder-mask contour inside the calibrated envelope, with optional fusion of aligned top and bottom masks.
- `features.py` detects circular holes using Hough proposals, radial gradient refinement, and interior/backdrop evidence.
- `planes.py` proposes axis-aligned connector/component boxes from foreground segmentation and optionally merges local-VLM semantic hints onto them.
- `plane_project.py` extends the model to multiple orthographic views: roles, per-view outlines, shared top/bottom outlines and mirrored holes, side-view wall cut-outs, padded plan/side preview canvases, and cross-view linked parts. View geometry is stored in calibrated local coordinates `q = T r`, where `r` is the nominal rectified plane frame and `T` is the view's guide transform; cross-view joins map `q_source -> r_source -> r_target -> q_target` instead of applying nominal mirror/edge formulas to calibrated coordinates directly. Side views use `y = H - z` (board-top line at `y = H - board_top_z`): the photo is uniformly scaled to the wall width, anchored at the detected PCB slab top, and the full oriented source is shown in the padded canvas. Exterior wall views: front `u` mirrors physical top-view `x` (`u = W - x`), back is unmirrored (`u = x`), right mirrors depth (`u = D - y`), left is unmirrored depth (`u = y`); `wall_u_flipped` complements the raw `u` axis when the oriented side photo is mirrored relative to its nominal exterior view. The full map is in `docs/VIEW_TRANSFORM_MAP.md`. Side vertical edits convert the box `y/h` into world Z bounds (`z_min_mm`/`z_max_mm`) stored on linked plan parts; projected cutouts, 3D preview and OBJ/STL/3MF/GLB exports use that span, so parts may straddle the PCB slab and are rendered as one continuous box through the PCB level. Legacy side views without `side_geometry_version == 2` are reprocessed on project load, dropping stale squeezed Z/cutouts and re-seeding horizontal guides from plan views. `project_cutouts()` refreshes linked projected cutouts from the current plan assembly (reusing IDs and preserving explicitly `geometry_locked`/detached manual cutouts; stale confirmed projections whose stored member links no longer match are healed on project load). `set_part_view_placement()` is the idempotent operation behind the UI's view chips: it adds/removes one linked placement, reuses existing cutouts, and suppresses automatic re-projection when the last side placement is removed. Same-view joins share a union footprint and hide duplicate members until Split. Plan holes are normalized by geometry (not ID alone) so distinct holes are preserved. Project exports include plane SVG/DXF, ports, meshes, and 3D formats.
- `mesh3d.py` builds watertight 3D meshes from the project (PCB slab with mounting holes cut through, extruded component boxes) and writes binary/ASCII STL, 3MF (named coloured objects), and binary glTF (GLB, metres).
- `axis_guides.py` stores per-view X/Y/Z axis guides, projects newly added guides to matching views through raw nominal coordinates and each view's existing guide transform, applies scale/offset calibration, and maps guide points between local plane coordinates and the Analyze preview (including zoom/pan and cleaned/original preview frames). Side views render a padded full-photo canvas that is regenerated to cover guide-transformed outlines; older projects migrate on load.

### Desktop application

`src/suwmairka/qtapp/` contains the native Qt Widgets application:

- `project_window.py` implements the five-step workspace: Photos, Analyze, Outline, Parts & holes, Export, plus snapshot-based undo/redo for part, hole, outline, and guide edits.
- `analysis_worker.py` runs processing and optional local hint generation on a background thread.
- `canvases.py` provides the millimetre board canvas, zoomable preview widget, and edit-transaction signals used for undo grouping.
- `view3d.py` renders the 3D slab/parts preview and 2D validation overlay. Its optional enclosure wireframe uses the configured enclosure height anchored at floor Z=0, shifted down when the PCB slab or bottom parts extend below that floor so the box encloses the assembly.
- `view_state.py`, `state.py`, `theme.py`, `widgets.py`, `paths.py`, and `smoke.py` provide UI state, styling, storage paths, and smoke-test support.

The desktop path uses no HTTP server, browser engine, or network connection.

## Coordinate conventions

- **Board frame:** millimetres, origin at top-left, X right, Y down, Z up from the board reference plane.
- **Photo pixels:** continuous coordinates with pixel centres at `(col, row)`; EXIF orientation is normalized on load.
- **SVG:** board frame directly (Y down), page size in millimetres.
- **DXF:** CAD Y-up, mapped as `y_dxf = H - y_board`.
- **3D meshes:** millimetres in a right-handed Z-up frame (`X` right, `Y` up, `Z` up) for STL/3MF; GLB applies the standard glTF conversion to metres and Y-up.
- **OBJ:** millimetres, reference assembly with PCB slab, part boxes, holes, and orthographic plane sheets.

## Output contract

Single-photo reconstruction writes `report.json` with calibration diagnostics, outline, holes, candidate evidence, part boxes, and warnings, alongside SVG, DXF, OBJ, rectified images, and review previews.

Multi-view project export writes per-plane SVG/DXF files, `ports.json`, `enclosure_project.obj`, `enclosure_project.stl`, `enclosure_project.3mf`, `enclosure_project.glb`, `project.json`, and `index.json`. All coordinates in exported CAD files are in millimetres (GLB stores metres per the glTF specification).

## Optional local hints

`hints.py` defines the non-geometric hint contract and OCR reconciliation helpers. Optional scripts under `scripts/` invoke local vision-language models and write JSON hint artifacts. Geometry is always produced by the deterministic pipeline; hints can label or propose candidates, are validated/snapped before merging, and require human confirmation.

## Storage and privacy

- Core CLI and library code perform no network access and send no telemetry.
- Desktop projects are stored under the platform application-data directory or a project-local `.tmp/` workspace for source checkouts.
- Temporary files, model caches, and build environments stay under `.tmp/` (gitignored).
- Photo paths are not uploaded anywhere; all processing is local.

## Error handling

Invalid input (missing corners, degenerate spans, unreadable images, unsupported files) raises explicit errors. The CLI exits with status 2 for validation failures. Weak board edges, inconsistent extra spans, missing holes, or low-confidence features are reported as warnings in the report and UI so they can be reviewed rather than silently accepted.
