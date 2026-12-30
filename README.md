# Suwmairka

Suwmairka turns photos of a populated or bare PCB into dimensionally calibrated geometry for CAD and enclosure work. It runs entirely on your machine as a Python library, CLI, and native PySide6 desktop app.

The pipeline uses deterministic computer vision (OpenCV, NumPy, SciPy, Pillow) for calibration, outline tracing, hole detection, part boxes, and exports. Optional local vision-language model hints can suggest labels and coarse boxes, but they never supply final coordinates or dimensions.

![Suwmairka desktop app — Outline step](docs/assets/qt-app-flow-outline.jpg)

## Features

- **Calibrated board geometry** from a top-down photo and two independent caliper spans, with automatic perspective correction and board detection.
- **Detailed outline tracing** from the solder-mask contour, including concave cut-outs. Top and bottom photos of the same board can be fused into one shared, mirrored outline.
- **Hole detection and refinement** with candidate evidence, review controls, and manual add/edit/delete on both top and bottom plan views. The Holes list shows accepted holes, dashed rings show detected candidates you can click to add, and hole positions stay mirrored across top/bottom through outline and guide edits.
- **Part and connector boxes** with editable labels, kinds, sizes, heights, and linked placements across top, bottom, and side views. One row in the Parts list is one physical component; **Join** merges duplicate rows (or same-view boxes) into one part, **Split** separates them, and **Disable**/**Remove** hide or delete unwanted detections. The **Shown on views** chips add or remove placements — checking a side view creates the cutout on that enclosure wall, so one part can be placed on Bottom and Right without a separate wall setting.
- **Multi-view projects** for top, bottom, front, back, left, and right photos, including side-view connector cutouts and vertical height calibration. Side views are anchored at the measured PCB slab with uniform photo scale, so front/right images keep their real aspect and mirrored front-wall cutouts line up with the photographed connectors; older projects are repaired on load. Dragging or resizing a side-view box updates its world-Z span (`z_min_mm`/`z_max_mm`), so a connector pushed across the PCB top line is shown and exported as one continuous block through the PCB level in the 3D preview and STL/3MF/GLB/OBJ files.
- **Alignment guides** on the Analyze preview: draw X/Y/Z axis guides between landmarks to correct scale/offset across views, with optional exact millimetre lengths (blank uses the project board size/thickness; a blank Z guide aligns to the PCB slab below the board-top line). New guides are shared into every view where that physical axis is visible, seeded through the raw nominal plane frame so each view keeps its own calibration; cross-view part/projection mapping converts calibrated -> raw -> target-calibrated coordinates, so a guide edit moves side features and projected cutouts stay aligned with their wall photos. Zoom/pan the preview to place endpoints precisely.
- **Editable shared geometry**: drag points and boxes on full padded rectified photos (plan and side views), enter exact millimetre values, join/split/disable/remove linked parts, and adjust board size, thickness, and enclosure height. Older projects get the padded side canvas automatically when opened.
- **Undo/redo** for component, hole, outline, and guide edits (Ctrl/⌘+Z, Ctrl/⌘+Shift+Z, or the header buttons). Removing a component with Delete/Backspace can be undone and keeps the current canvas zoom.
- **3D and 2D validation previews** before export.
- **CAD exports**: per-view SVG/DXF, `ports.json`, project JSON, plus 3D models matching the 3D preview: **STL** (single printable mesh), **3MF** (separate named/coloured PCB and component objects), **GLB** (named component nodes, PBR colours) and **OBJ**.
- **Native desktop workflow**: Photos → Analyze → Outline → Parts & holes → Export. No browser engine, local HTTP server, or network calls are used by the app.

| Photos | Analyze + alignment guides |
| --- | --- |
| ![Photos step](docs/assets/qt-app-flow-photos.jpg) | ![Analyze step with alignment guides](docs/assets/qt-app-flow-analyze.jpg) |

| Outline | Parts & holes |
| --- | --- |
| ![Outline step](docs/assets/qt-app-flow-outline.jpg) | ![Parts step](docs/assets/qt-app-flow-parts.jpg) |

| 3D export preview | 2D validation preview |
| --- | --- |
| ![Export step](docs/assets/qt-app-flow-export.jpg) | ![2D export preview](docs/assets/qt-app-flow-export-2d.jpg) |

## Requirements

- Python 3.12 or 3.13
- [uv](https://github.com/astral-sh/uv) (recommended) or pip
- For the desktop app: the `desktop` extra (`PySide6-Essentials`)
- For packaging: `uv` and PyInstaller in a project-local build environment

## Install

```bash
# Core library, CLI, native desktop app, and test tools
uv sync --extra desktop --extra dev
```

Or with pip:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[desktop,dev]"
```

## Quick start

### Desktop app

```bash
.venv/bin/suwmairka app          # or: .venv/bin/suwmairka-desktop
```

1. **Photos** — add photos of the same board, check quality/duplicate warnings, assign a plane label, and rotate/flip photos upright if needed.
2. **Analyze** — run the non-blocking analysis. Review cleaned and original images, override roles, and optionally run or import local AI hints.
3. **Outline** — verify or edit the shared board outline, adjust board width/depth/thickness, and check calculated edge lengths.
4. **Parts & holes** — review detected components, select duplicate rows and click **Join** to make them one part, or use **Split**, **Disable**, and **Remove** to clean up detections. Use **+ Add part** to add a component, then tick its views in **Shown on views** (for example Bottom and Right; a side view adds the cutout on that enclosure wall) and drag it into alignment. Switch to **Holes** to review the hole list, add detected candidate rings, and edit mirrored positions on Top or Bottom.
5. **Export** — inspect the 3D/2D preview (the **Enclosure box** wireframe uses the configured enclosure height and shifts down to enclose the PCB slab and underside parts when they extend below the nominal floor) and write SVG, DXF, OBJ, and JSON files.

### Command line

```bash
# Generate a synthetic demo board with ground truth
.venv/bin/suwmairka synth --out outputs/synth --cases standard_100x65

# Reconstruct from a photo: each measurement is x1,y1,x2,y2,length_mm
.venv/bin/suwmairka reconstruct outputs/synth/standard_100x65/photo.jpg \
  --measure "width=229.43,308.33,1193.63,154.00,100" \
  --measure "height=229.43,308.33,328.85,946.00,65" \
  --out outputs/standard

# Capture-quality guide with suggested caliper spans
.venv/bin/suwmairka guide fixtures/real/IMG_20261225_104626330_HDR.jpg \
  --out outputs/guide/demo

# Run the synthetic acceptance benchmark
.venv/bin/suwmairka benchmark --out outputs/benchmark
```

Useful reconstruction options: `--corners "x,y; x,y; x,y; x,y"` (manual TL, TR, BR, BL), `--spec manifest.json`, `--rotate 90`, `--shape auto|rectangle|polygon`, `--ppm 20`, `--no-holes`. Run `suwmairka reconstruct --help` for all options.

### Python

```python
from PIL import Image
import numpy as np

from suwmairka.models import Measurement
from suwmairka.pipeline import reconstruct

image = np.asarray(Image.open("board.jpg").convert("RGB"))
measurements = [
    Measurement("width", (120, 140), (980, 130), 100.0),
    Measurement("height", (120, 140), (150, 720), 65.0),
]
rec = reconstruct(image, measurements, out_dir="outputs/my_board")
print(rec.board.width_mm, rec.board.height_mm)
```

## Output files

### Single-photo reconstruction

| File | Contents |
| --- | --- |
| `report.json` | Board dimensions, corners, calibration diagnostics, edge support, holes, candidate evidence, part boxes, and processing diagnostics. |
| `outline.svg` | Millimetre SVG with `BOARD_OUTLINE` and `HOLES` layers. |
| `board.dxf` | R2010 DXF in millimetres, CAD Y-up, closed outline polyline and circles. |
| `proposal_preview.svg` | Annotated outline and hole proposal for review. |
| `rectified.png` | Raw rectified board image at the requested px/mm. |
| `rectified_enhanced.png`, `rectified_edges.png`, `analysis_sheet.jpg` | Cleaned image, edge map, and review sheet. |
| `straightening_proof.jpg`, `hole_candidates_sheet.jpg` | Perspective/rotation proof and hole-candidate review sheet. |
| `preview_rectified.png`, `preview_photo.png` | Overlays on the rectified board and source photo. |
| `enclosure.obj` (when planes exist) | PCB slab, holes, and extruded part boxes in millimetres. |

### Multi-view project export

`Export CAD files…` writes:

- `planes/<role>_<id>.svg` and `.dxf` — outline, connectors/cut-outs, features, holes, and labels per view.
- `ports.json` — connector positions, heights, enclosure walls, and wall cut-outs.
- `enclosure_project.stl` — binary STL mesh (combined PCB slab with mounting holes cut out, plus extruded top/bottom parts).
- `enclosure_project.3mf` — 3D Manufacturing Format package with separate named, coloured objects for the PCB and every component.
- `enclosure_project.glb` — binary glTF 2.0 scene with separate named nodes/materials; stored in metres per glTF convention.
- `enclosure_project.obj` — reference assembly: PCB slab, extruded parts, holes, and plane sheets.
- `project.json` — editable project model used by the desktop app.
- `index.json` — summary of exported files.

## Alignment guides

The Analyze step can refine each view against visible landmarks when automatic cross-view alignment is slightly off:

- Select a view and choose **Draw** for an available axis (`X`/`Y` in plan views, `X`/`Z` in front/back, `Y`/`Z` in left/right), then click two landmarks on the preview.
- A new guide is copied to every other processed view where that physical axis is visible, seeded from the calculated outline/alignment geometry. Its endpoints stay per-view: drag them to the matching landmarks on each photo to align top, bottom, and side views to the same features. Changing the optional millimetre length updates all views sharing that guide.
- Scroll the preview to zoom around the pointer, drag empty space (or right-drag / Space-drag) to pan, and use **Fit** or `+`/`-`/`0` to change zoom. **Cleaned** shows the rectified photo on a padded canvas (including side views); **Original** shows the full oriented source photo. Both use the same guide coordinate mapping, and the active view mode is highlighted.
- Guides scale and offset the view and its features along that axis while preserving edits; the × button removes that guide and resets that view's calibration. Shared top/bottom outlines stay mirrored when either view is calibrated. Confirmed side cutouts keep manual geometry edits, while stale linked projections are regenerated from the current plan assembly with their feature IDs preserved. Guide state is saved in `project.json`.

## Optional local AI hints

The deterministic pipeline does not require any model download. On macOS with Apple Silicon, optional helper scripts can run a local MLX vision-language model to propose semantics only:

- `scripts/analyze_views_llm.py` — role, ignored-element, connector label, and outline-candidate hints for the multi-view workflow.
- `scripts/detect_planes_llm.py` — part label and coarse-box hints for the single-photo part model.
- `scripts/guided_hints.py` — tiled OCR/reference-designator hints from a rectified board.

Hints are validated, snapped, or merged against deterministic geometry and remain unconfirmed until reviewed. The app's **Run AI hints** action expects a local environment at `.tmp/tools/mlx-vlm-env`; **Import hints…** works with exported JSON without that environment. See each script's `--help` for its interface.

## Accuracy and limitations

- **Calibration** requires two spans with independent directions (typically board width and height). One or parallel spans leave an aspect-ratio ambiguity and are rejected.
- **Photos matter**: photograph the board roughly overhead, sharply focused, well lit, and mostly filling the frame. Review corner placement on populated or cluttered boards.
- **Holes and parts** are best-effort detections with review controls; populated boards can produce false candidates.
- **3D geometry** for parts uses editable box approximations and heuristic/side-view heights, not full ECAD models or metrology.
- **Not a fabrication sign-off**: verify critical dimensions independently before manufacturing.
- **Portability**: the desktop app is developed and tested on macOS; the source and PyInstaller build script support Linux and Windows, but those bundles are not tested in this repository.

Detailed design notes are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Development

```bash
# Run tests (Qt tests use the offscreen platform)
QT_QPA_PLATFORM=offscreen .venv/bin/pytest -q

# Run benchmark
.venv/bin/suwmairka benchmark --out outputs/benchmark

# Native app smoke test (writes smoke.json + screenshots)
QT_QPA_PLATFORM=offscreen SUWMAIRKA_SMOKE_SAVE_DIR=.tmp/qt_smoke/saved \
  .venv/bin/python -m suwmairka.qtapp.app --smoke .tmp/qt_smoke

# Build a standalone bundle for the current OS
.venv/bin/python scripts/build_desktop_app.py
```

A few tests use optional local camera photos in the repository root (`IMG_20261229_*.jpg`) when present and are skipped on a clean checkout. The committed test fixtures are under `fixtures/`.

See [CONTRIBUTING.md](CONTRIBUTING.md) for development and contribution guidelines.

## Project layout

```text
src/suwmairka/
  geometry.py       homography and metric calibration solver
  outline.py        board corner/edge detection
  shape.py          outline tracing and polygon helpers
  rectify.py        perspective rectification
  imaging.py        enhancement, edge maps, proof artifacts
  features.py       hole detection and candidate evidence
  planes.py         part-box detection and hint merging
  mesh3d.py         3D scene meshes + STL, 3MF and GLB writers
  axis_guides.py    alignment-guide calibration and preview mapping
  plane_project.py  multi-view project model, editing, and exports
  pipeline.py       single-photo reconstruction pipeline
  export.py         SVG, DXF, OBJ, and preview rendering
  guide.py          capture helper and measurement guide
  hints.py          optional OCR hint contract and reconciliation
  synth.py          synthetic photo/ground-truth generator
  benchmark.py      acceptance benchmark harness
  cli.py            command-line interface
  qtapp/            native PySide6 desktop application
scripts/            packaging and optional local-model helpers
tests/              pytest suite
fixtures/           real-photo fixtures and licensed validation images
docs/               architecture notes, screenshots, roadmap
```

## License and attribution

Suwmairka is released under the [MIT License](LICENSE).

The third-party PCB photos under `fixtures/validation/real_pcbs/` keep their original licenses (Public Domain, CC0, or CC BY 2.0); see [fixtures/validation/real_pcbs/ATTRIBUTION.md](fixtures/validation/real_pcbs/ATTRIBUTION.md). Optional model weights are not redistributed in this repository.
