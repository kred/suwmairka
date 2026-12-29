# Architecture

PCB Rebuild is organized around a deterministic geometry pipeline with two front ends: a command-line interface for single-photo reconstructions and a native PySide6 desktop application for multi-view projects.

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
- `plane_project.py` extends the model to multiple orthographic views: roles, per-view outlines, shared top/bottom outlines, side-view wall cut-outs, cross-view linked parts, and project exports.

### Desktop application

`src/pcbrebuild/qtapp/` contains the native Qt Widgets application:

- `project_window.py` implements the five-step workspace: Photos, Analyze, Outline, Parts & holes, Export.
- `analysis_worker.py` runs processing and optional local hint generation on a background thread.
- `canvases.py` provides the millimetre board canvas and preview widgets.
- `view3d.py` renders the 3D slab/parts preview and 2D validation overlay.
- `view_state.py`, `state.py`, `theme.py`, `widgets.py`, `paths.py`, and `smoke.py` provide UI state, styling, storage paths, and smoke-test support.

The desktop path uses no HTTP server, browser engine, or network connection.

## Coordinate conventions

- **Board frame:** millimetres, origin at top-left, X right, Y down, Z up from the board reference plane.
- **Photo pixels:** continuous coordinates with pixel centres at `(col, row)`; EXIF orientation is normalized on load.
- **SVG:** board frame directly (Y down), page size in millimetres.
- **DXF:** CAD Y-up, mapped as `y_dxf = H - y_board`.
- **OBJ:** millimetres, CAD Y-up/Z-up; part boxes extend upward from the board slab.

## Output contract

Single-photo reconstruction writes `report.json` with calibration diagnostics, outline, holes, candidate evidence, part boxes, and warnings, alongside SVG, DXF, OBJ, rectified images, and review previews.

Multi-view project export writes per-plane SVG/DXF files, `ports.json`, `enclosure_project.obj`, `project.json`, and `index.json`. All coordinates in exported CAD files are in millimetres.

## Optional local hints

`hints.py` defines the non-geometric hint contract and OCR reconciliation helpers. Optional scripts under `scripts/` invoke local vision-language models and write JSON hint artifacts. Geometry is always produced by the deterministic pipeline; hints can label or propose candidates, are validated/snapped before merging, and require human confirmation.

## Storage and privacy

- Core CLI and library code perform no network access and send no telemetry.
- Desktop projects are stored under the platform application-data directory or a project-local `.tmp/` workspace for source checkouts.
- Temporary files, model caches, and build environments stay under `.tmp/` (gitignored).
- Photo paths are not uploaded anywhere; all processing is local.

## Error handling

Invalid input (missing corners, degenerate spans, unreadable images, unsupported files) raises explicit errors. The CLI exits with status 2 for validation failures. Weak board edges, inconsistent extra spans, missing holes, or low-confidence features are reported as warnings in the report and UI so they can be reviewed rather than silently accepted.
