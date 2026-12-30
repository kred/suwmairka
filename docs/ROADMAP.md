# Roadmap

## Shipped

- Synthetic benchmark harness with ground-truth cases and fixed acceptance gates.
- Calibrated single-photo reconstruction: perspective correction, outline tracing, hole detection, part boxes, SVG/DXF/OBJ/JSON export.
- Capture-quality guide with suggested caliper spans and endpoint crops.
- Native PySide6 desktop application with a five-step project workflow, multi-view plane model, linked part editing, 3D/2D previews, and bundle packaging.
- 3D CAD/printing exports: watertight STL, multi-object 3MF, binary glTF/GLB, and reference OBJ.
- Snapshot-based undo/redo for component, hole, outline, and guide edits, with canvas zoom preserved across edits.
- Axis alignment guides with optional caliper lengths for cross-view scale/offset calibration.
- Optional local vision-language model helpers for semantic hints, kept separate from geometry generation.
- Validation fixtures and regression tests covering synthetic, real-photo, and multi-view cases.
- One-row-per-part workflow with Join/Split/Disable/Remove, explicit view-placement chips (including side wall cutouts), and a Holes list with clickable detected candidates.

## Next

- Broader real-board validation across phones, lighting, backgrounds, and bare vs populated boards.
- Line-based perspective/parallel-perpendicular correction ([research note](LINE_CORRECTION_RESEARCH.md)) and optional lens-distortion correction.
- More robust populated-board hole ranking and outline segmentation on cluttered backgrounds.
- Improved side-photo height calibration and full polygon boolean cut-outs.
- Platform-native installers and notarization for macOS/Windows/Linux.
- Richer CAD layers for pads, fiducials, silkscreen, and connector courtyards.
