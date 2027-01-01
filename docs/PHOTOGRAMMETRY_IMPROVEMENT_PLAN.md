# Photogrammetry Improvement Implementation Plan

**Date:** 2027-01-01
**Based on:** `docs/VIDEO_PHOTOGRAMMETRY_RESEARCH.md` (commit `b71a4d2`)
**Status:** Revised after three independent reviews (geometry, architecture/UX, validation/performance); see §11
**Scope:** lens distortion correction (Phase 1), video multi-frame mosaic (Phase 2), evidence-based two-sided alignment (Phase 3). No new dependencies, no network, no change to the app goal or VLM hint-only safety contract.

---

## 1. Goals, Constraints, and Non-Goals

### Goals
1. Remove radial lens distortion before corner detection, rectification and side-view processing so geometry is metrically consistent across the frame (target: ≥5× reduction in synthetic wide-angle board error; residual board error ≤0.5 px / ≤0.3 mm on a 55 mm board at its working resolution).
2. Let a user supply one short video per view instead of a single photo, producing a denoised, sharp, occlusion-resistant still image that feeds the existing `process_view()` / `reconstruct()` pipeline (`mosaic.png` replaces the source still).
3. Make top/bottom plan alignment evidence-based, confidence-scored and user-overridable, without silently changing existing projects' alignment.

### Hard constraints
- Use only existing dependencies (`numpy`, `scipy`, Pillow, OpenCV 5.1.0). Zero new packages.
- Deterministic CV first. Optional local VLM hints remain hint-only, `confirmed=False`, never bypass human confirmation, untouched by this work.
- Existing single-photo workflows, project files (`schema: suwmairka.plane_project.v1`), report fields, exports and 266 existing tests keep working. New fields are optional/additive and features default off.
- Processing stays local, cancellable and background-threaded; no blocking UI work.
- No behavior change when no camera profile is selected and no video is imported (regression-tested).

### Non-goals
- True 3D shape-from-silhouette/mesh, NeRF/3DGS, SLAM, DUSt3R/MASt3R.
- Continuous sub-degree top/bottom transform: the model stays the four discrete transforms `same`, `flipx`, `flipy`, `rot180` (`PLAN_TRANSFORMS`).
- Rolling-shutter/EIS correction, focus stacking, HDR, multi-photo merging (video/burst mosaic covers the need).
- Calibration-mat metric validation is deferred to a separate diagnostic PR (§7.5 explains why the originally proposed version was not metrically sound).

---

## 2. Verified Findings That Shape This Plan

These came from code inspection and independent probes (OpenCV 5.1.0 / Pillow / NumPy in `.venv`); each is reflected in the design below.

1. **Forward lens point-map direction matters.** Raw→undistorted point mapping is `cv2.undistortPoints(pts, K, dist, P=new_K)` (matches remap maps), **not** "normalize with K, apply distortion, project". Corrected→raw is `cv2.undistortPoints(pts, new_K, None, P=None)` (normalized ray) then `cv2.projectPoints(ray3d, 0, 0, K, dist)`; round-trip probe error was `2.4e-4 px`. `cv2.distortPoints` does not exist in OpenCV 5.1.0.
2. **`getOptimalNewCameraMatrix(alpha=0)` is anisotropic on real distortion.** Probe: `K fx=fy=1000, k1=-0.12` at 1600×1100 returned `fx=920.9, fy=963.0` (ratio 0.956), while `alpha=1` returned ratio 1.0007; `roi=(0,0,W-1,H-1)`, not `(0,0,W,H)`. A projective board homography hides this anisotropy in board-plane tests but biases side-view heights/3D scale. Plan uses an **isotropic** camera matrix (scaled original K) plus a valid-mask crop, not `alpha=0`.
3. **Photo-frame changes must be canonical for all consumers.** `process_view()`, `classify_roles()`, `classify_side_roles()`, `analyze_side_views()`, `_write_side_padded_image()`, `_write_padded_plane_photo()` and `oriented_photo_path()` currently reopen raw `v["photo"]` and/or apply flip/rotation themselves. Undistorting only inside `process_view()` would desynchronise previews, guides, side measurements and overlays. Plan introduces one canonical prepared source frame (§3.1) used by every consumer.
4. **Video would be double-undistorted** if frames are corrected during mosaic and `process_view()` corrects again. Plan applies lens correction per frame only in the mosaic stage and marks the mosaic as already corrected with profile hash; `prepare_source_image()` skips correction for such mosaics and recipe mismatch rebuilds.
5. **Calibration target print scale and mode.** `docs/assets/calibration_mat_A4.png` is 2100×1500, mode L, no DPI metadata; its ChArUco squares are 280 px (7×5 board = 1960×1400 px + 70/50 px margins = 225×160.7 mm at 30 mm squares; requires 237.1 dpi). Wrong scale leaves K/dist unchanged (probe) but breaks any physical mat-grid check. Phone video is usually 16:9 while photos are 4:3; a profile is only valid for the same capture mode/aspect/orientation. Plan generates/prints a target with explicit DPI + instructions and rejects mismatched capture modes instead of scaling K across crops/orientations.
6. **Mosaic performance/memory.** Probe timings: SIFT on 1280×960 with default features ~72 ms/frame (~4.5 s for 60 frames); with `nfeatures=2000` ~24.6 ms/frame; SIFT on 60 frames + 60 warps at 2400×1800 ~0.06 s; tiled `nanmedian` over 9×2400×1800×3 took **3.69 s** and 117 MB stack (peak RSS 555 MB). Plan uses two-pass streaming, starts from a narrower SIFT configuration, keeps ≤5 median frames, and revises budgets accordingly. A list of 60 12 MP frames would itself be ~2.16 GB, so the API is streaming/two-pass.
7. **Calibration-mat validation as originally drafted is not metrically sound.** `solvePnP` on undistorted points must use `new_K` with zero distortion, not raw K/dist; board-plane homography composition puts the mat at the wrong plane (parallax from 1.6 mm thickness can reach ~0.4 mm at 15° tilt); printer scaling of 2–5% can exceed a 0.5 mm warning gate; `solvePnP(IPPE)` can return two ambiguous poses; and video mosaics (warped to a reference frame) do not preserve the mat plane under a single homography. Mat validation is therefore deferred to a separate diagnostic PR/CLI with corrected math (§7.5).
8. **Alignment legacy safety.** Existing projects store `plan_alignment` without a source flag; re-evaluating with new weights could change stored alignment, holes and cutouts. Legacy stored alignment is pinned (`plan_alignment_source="legacy"`) unless the user explicitly selects Auto. Existing numerical helpers/tests (`_alignment_bonus`, `_choose_plan_alignment`) are preserved.
9. **`_build_llm_inputs()` replaces `v["preprocess"]` wholesale** (`plane_project.py:5555`), so new `preprocess.camera` / `preprocess.mosaic` entries must be merged, not assigned. `from_dict()` path keys and `_relative_paths()` must cover new root path keys; metadata should not carry nested absolute paths.
10. **Existing suite:** `pytest --collect-only -q` collects **266 tests**.

---

## 3. Architecture and Data Flow

### 3.1 Canonical prepared source frame (`PlaneProject.prepare_source_image`)

One function owns "what pixels the app works on" for a view:

```python
def prepare_source_image(self, view: dict, *, profile_override=None) -> tuple[np.ndarray, dict]:
    # returns RGB uint8 in the view's working pixel frame (pre-flip/pre-rotation) + camera info
```

- **Photo view:** load raw `v["photo"]` via `load_image_rgb` (EXIF-normalized) → if an effective camera profile is resolved and applicable, undistort once with isotropic K + valid-mask crop (§5.1) → return image + `info` (`profile_id`, `profile_hash`, `applied`, `reason`, `source_size`, `working_size`, `crop_offset`, `new_K`). If no profile: returns the raw image unchanged and `applied=False`.
- **Video view:** `v["photo"]` is the current still (`mosaic.png`, or `poster.jpg` before the first Analyze). `prepare_source_image` never decodes video synchronously; it returns the current still as-is and records whether the mosaic is fresh. When the mosaic is fresh and already lens-corrected by `mosaic_from_video`, `info = {applied: True, source: "mosaic", profile_hash: ...}` and no profile is re-applied. When the recipe is stale or no mosaic exists, `info` records `mosaic_stale=True` / `mosaic_missing=True`, `applied=False`; `compute_guidance()` surfaces that Analyze will rebuild, and the worker rebuilds before processing (§6.2).
- Caching: in-memory per-`PlaneProject` LRU (max 2 images, ~72 MB worst case) keyed by `(photo path, mtime_ns, size, profile_hash, PREPARE_VERSION)`; no derived PNG written. `info` is persisted on the view (`preprocess.camera`) so other processes can convert coordinates; project embeds the profile snapshot (§4.1).
- **All raw-photo consumers switch to `prepare_source_image`**: `classify_roles`, `process_view` (plan + side), `_write_padded_plane_photo` caller, `_write_side_padded_image`, `classify_side_roles`, `analyze_side_views`, `oriented_photo_path`. Existing flip/rotation order is unchanged but now operates on the prepared image; the prepared frame is the canonical processed frame.
- `v["image_size_px"]` becomes the prepared working size (same as raw when no profile); `v["raw_image_size_px"]` records raw dimensions. `board.corners_px`, `source_bbox_px`, `plane_content_rect_px`, guide transforms and preview normalization (`axis_guides.plane_to_preview_norm` / `preview_norm_to_plane`) all operate in the prepared/oriented frame because previews (`oriented_photo_path`) also render from the prepared image. Raw provenance is kept in `board.source_corners_px` and `report["image_processing"]["lens_correction"]`; axis guides remain in board mm and are unaffected.
- `oriented_photo_path` cache key adds the prepared-source key (photo path, mtime, size, profile hash) plus rotation/flip/max_side, so poster→mosaic replacement or profile changes invalidate previews.
- Preview/guide coordinate round-trip tests must cover nonzero crop offset + rotation/flip combinations; `oriented_photo_path` and guide click mapping use the same prepared frame.

### 3.2 Data flow

```
Single-photo CLI/library:
raw photo (EXIF-normalized)
  → [profile?] camera_profile.prepare_rgb(): isotropic undistort + valid crop
       → remap corners + Measurement endpoints (raw→working; guide does inverse)
  → detect_board_quad → solve_board_dimensions → rectify_image
  → holes/shape/planes → artifacts (report records working + source corners)

Project view:
source: photo | video (poster.jpg until analysis)
  video → [Phase 2 worker] mosaic_from_video (profile applied per frame, already undistorted)
             → mosaic.png + mosaic.json (profile_hash, recipe)
  → prepare_source_image(view) (no double correction for video)
  → classify_roles (prepared) → process_view plan/side (prepared, existing flip/rot)
  → [Phase 3] stereo_align.evaluate_plan_alignment() (+ legacy/auto/user policy)
  → fuse/merge/cutouts/LLM inputs/guidance → save
```

### 3.3 New / modified modules
| Path | Type | Responsibility |
|---|---|---|
| `src/suwmairka/camera_profile.py` | new | `CameraProfile`, store/resolution/embedding, EXIF fingerprint, isotropic undistort + valid crop, forward/inverse point maps, config dirs |
| `src/suwmairka/calibrate_camera.py` | new | target spec + printable generator (DPI), frame selection, `calibrateCamera`, quality/conditioning gates, `calibrate_from_frames/video` |
| `src/suwmairka/video_mosaic.py` | new | streaming two-pass video mosaic: sampling, reference choice, SIFT+MAGSAC registration, exposure normalization, median/mean accumulation, metadata |
| `src/suwmairka/stereo_align.py` | new | alignment evidence scores with discriminative gaps, confidence/margin/decision, diagnostics |
| `src/suwmairka/pipeline.py` | modify | optional `camera_profile` / already-corrected metadata, point remap, `source_corners_px`, report field |
| `src/suwmairka/plane_project.py` | modify | prepared source, `add_video`/`build_view_mosaic`, profile resolution/embedding, alignment policy/override, path keys, preprocess merge |
| `src/suwmairka/cli.py` | modify | `calibrate`, `mosaic`; `--camera-profile` on `reconstruct`/`guide`/spec options; double-correction guard |
| `src/suwmairka/qtapp/analysis_worker.py` | modify | build video mosaics before classification; cancel/save semantics; progress |
| `src/suwmairka/qtapp/project_window.py` | modify | Photos-step video import + lens controls; Outline alignment override; undo/refresh |
| `src/suwmairka/qtapp/calibration_dialog.py` | new | calibration dialog + `CalibrateWorker` (QThread), target export/link, RMS result |
| `src/suwmairka/synth.py` | modify | independent distortion renderer helpers + synthetic video frame helpers (test/benchmark) |

---

## 4. Data Contracts (additive, versioned)

### 4.1 Camera profile (`suwmairka.camera_profile.v1`)
Store directory: `SUWMAIRKA_CAMERA_PROFILES` env override; else pure-stdlib platform config:
- macOS `~/Library/Application Support/suwmairka/camera_profiles`
- Linux `$XDG_CONFIG_HOME/suwmairka/camera_profiles` or `~/.config/suwmairka/camera_profiles`
- Windows `%APPDATA%/suwmairka/camera_profiles`

No PySide6 import in core; CLI works headless. One JSON per profile `<id>.json`:

```json
{
  "schema": "suwmairka.camera_profile.v1",
  "id": "cal_20270102_ab12cd",
  "name": "iPhone 14 — main lens",
  "device": {"make": "Apple", "model": "iPhone 14", "lens_model": "iPhone 14 back camera 5.7mm f/1.5", "focal_35mm": 24},
  "capture_mode": "photo | video",
  "calibrated_size_px": [3024, 4032],
  "camera_matrix": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
  "dist_coeffs": [k1, k2, p1, p2, k3],
  "calibration": {"rms_px": 0.38, "max_view_rms_px": 0.61, "frames_used": 18, "flags": ["CALIB_FIX_K3"], "target": "a4_charuco_7x5_30mm", "square_mm": 30.0, "created": "..."},
  "source": {"kind": "video | frames", "size_px": [1920, 1080]}
}
```
- `dist_coeffs` always normalized to 5 values (k3=0 when `CALIB_FIX_K3`); validation: finite, positive focal lengths, aspect/principal point sanity, bounded distortion displacement.
- **Embedding & resolution:** whenever a profile is used, `PlaneProject.ensure_profile_embedded(profile)` stores a snapshot (minus source path) in `project["camera_profiles"][id]`. Resolution priority for a view: (1) explicit per-view `camera_profile_id` or project default (`camera_profile_id`, default `"auto"`), (2) embedded snapshot for that id, (3) store file by id, (4) for `"auto"` only: unique EXIF make+model+lens match from store; ambiguous/missing → no profile + reason. Video views never auto-match from poster EXIF (poster has none); the UI/CLI requires explicit selection or calibration from video. Changing a profile updates its snapshot hash; projects remain reproducible if store files are deleted.
- Profile hash = sha256 of `(calibrated_size_px, camera_matrix, dist_coeffs)`; stored with view/mosaic.

### 4.2 View fields
- `source_kind: "photo" | "video"` (absent = photo), `video`, `poster_image`, `mosaic_image`, `mosaic_ready`, `mosaic_recipe`, `mosaic_status: {state, message}`, `mosaic_meta` (path-free).
- `camera_profile_id: str | None` (None = inherit project default; `"none"`/None semantics defined), `preprocess.camera = {...}` merged, never replaced.
- `plan_alignment_source: "auto" | "user" | "legacy"`; `metrics.alignment = {...}`; `raw_image_size_px`.
- `from_dict` path keys add `video`, `poster_image`, `mosaic_image`; metadata objects contain no paths. `from_dict` migration: if a view has `plan_alignment` but no `plan_alignment_source`, set `"legacy"`.
- `to_dict` relative path handling covers new root keys; tests for nested metadata round-trip.

### 4.3 Report additions
- `report["image_processing"]["lens_correction"] = {profile_id, name, profile_hash, applied, source, calibrated_size_px, source_size_px, working_size_px, crop_offset_px, new_K, rms_px}` (when a profile was used; also recorded for pre-corrected project path via `lens_correction_info`).
- `board.source_corners_px` raw-photo corners (when lens correction applied; equals `corners_px` otherwise). `board.corners_px` remains in the working image frame, documented in `coordinate_frame`.
- `measurements[].p1/p2` remain the supplied raw-photo coordinates; add `corrected_p1/p2` inside each measurement dict when transformed for solving (length unchanged). `PIPELINE_VERSION` bump to `0.3.0` in PR1 with a note that only additive fields appear when features are off; test no-profile reports retain existing keys.

---

## 5. Phase 1 — Lens Distortion Correction

### 5.1 `camera_profile.py`
- `CameraProfile` dataclass, `to_dict/from_dict`, `save/load`, validation (including distortion polynomial monotonic radial mapping over the covered radius; max correction displacement ≤20% half-diagonal; warn if fx/fy outside [0.75,1.35] or principal point >15% off centre).
- `read_camera_exif(path)` (Pillow `getexif()` before transpose) → device/lens fingerprint; `load_image_rgb` still handles EXIF normalization.
- **Target-frame compatibility (strict):** scale K only when target aspect ratio matches calibrated aspect within 1% **and** orientation is the same (no 90° K transposition); uniform scale `s = w/cal_w` must match `h/cal_h` within 1%. Otherwise return `applied=False` with reason (`resolution_or_aspect_mismatch`, `orientation_mismatch`); UI shows "profile not applied to this photo/video mode". Photo vs video/EIS modes are separate profiles.
- **Undistortion (isotropic + valid-mask crop):**
  - `K_t = scale(K, s)`, `new_K = K_t` (no `getOptimalNewCameraMatrix(alpha=0)`). Build maps `cv2.initUndistortRectifyMap(K_t, dist, None, K_t, target_size, cv2.CV_32FC1)` (cache LRU max 2 map pairs; generate once per video run and release after).
  - Valid mask via `cv2.remap(ones, mapx, mapy, INTER_NEAREST, borderValue=0)`; erode 2 px; find the largest axis-aligned inscribed rectangle; crop; if resulting area <60% of input or valid fraction <0.5, refuse with reason. Record `crop_offset_px` + `working_size_px`. (This avoids anisotropic matrices and guarantees no invalid border enters `detect_board_quad`.)
  - `undistort_rgb(img, profile) → (rgb, info)`; `prepare_rgb` accepts raw RGB already EXIF-normalized.
  - **Forward point map (raw→working):** `pts_w = cv2.undistortPoints(pts_raw.reshape(-1,1,2), K_t, dist, P=K_t).reshape(-1,2) - crop_offset`. **Inverse (working→raw):** `norm = cv2.undistortPoints(pts_w + crop_offset, K_t, None, P=None)`; rays `(norm, 1)`; `raw = cv2.projectPoints(rays, 0, 0, K_t, dist)[0]`. Tests validate forward map against remap ring/blob positions and inverse round-trip, not just self-consistency.
- EXIF/fingerprint ambiguity: `find_explicit_or_unique_match`; if multiple profiles share make+model and lens/focal is absent → no auto-match, UI asks user to pick.
- `transform_measurements(ms, fn)` helper used by `pipeline.reconstruct`.

### 5.2 `calibrate_camera.py`
- Target spec matching research/generated asset: 7×5 squares, 30 mm square, 22 mm marker, `DICT_5X5_250`, 24 inner ChArUco corners; generated with OpenCV 5 kwargs `CharucoBoard(size=(7,5), squareLength=0.030, markerLength=0.022, dictionary=...)` and `generateImage(size, marginSize=50, borderBits=1)`. **Printable output:** `write_printable_target(path, *, square_mm=30.0, format="png")` creates the 2100×1500 image and saves with DPI metadata `237.1` (280 px = 30 mm; full image 225×160.7 mm fits A4 landscape at 100%); include printed instructions "Print at 100% / Actual Size; verify 7-square span is 210 mm". Runtime dialog/CLI generates this file into a user-chosen path (no dependency on repo docs path in packaged builds); keep `docs/assets/calibration_mat_A4.png` regenerated with the same DPI/spec for reference, with a pixel/DPI/size test.
- **Capture modes:** photo folders are loaded with `load_image_rgb` (EXIF-normalized); video frames use `VideoCapture` decoded orientation; `CalibrationResult` records `capture_mode` (`photo`/`video`) and `calibrated_size_px`. Calibration from video sets `capture_mode="video"`; from frames `"photo"` or `"video"` per flag. Profiles are matched only to same orientation/aspect (per §5.1) with actionable UI/CLI messages; no automatic 90° remapping.
- **Frame selection:** detect via `cv2.aruco.CharucoDetector(board).detectBoard(img)`; require ≥12 valid corners/frame; estimate planar homography from object corners to image with `cv2.findHomography` (guard <4/invalid; no K needed) for coverage and tilt proxy; sharpness = relative Laplacian variance (reject bottom quartile **and** absolute floor) plus blur/darkness tests; coverage: target corners spread across ≥6 of 3×3 frame cells including ≥2 opposite outer/corner cells; pose diversity: target corner displacement/tilt bins ≥3; deduplicate near-identical views; min 8 accepted, max 30 used. Actionable `CalibrationError` if insufficient.
- **Calibration:** `cv2.calibrateCamera(object_points, image_points, size, None, None)` (5 coeffs; retry `CALIB_FIX_K3` if RMS >1.0 px or per-view max >1.5 px; normalize stored dist to 5 values). Iterative outlier rejection: drop views with RMS > max(1.5 px, 3×median RMS), refit if ≥8 remain. Sanity gates: RMS ≤1.0 px (error), RMS ≤0.6 px (warn), focal ratio in [0.75, 1.35], principal point within 15% of centre (warn) / 25% (error), distortion polynomial monotonic over image radius and max correction displacement ≤20% half-diagonal, finite values, covariance/conditioning warning. Store `per_view_rms_px`, `coverage`, `flags`.
- APIs:
  - `calibrate_from_frames(frames, *, capture_mode="photo", min_frames=8, max_frames=30, progress=None, cancel=None) -> CalibrationResult`
  - `calibrate_from_video(path, *, max_frames=30, progress=None, cancel=None)` samples ~45 frames via grab/retrieve and delegates.
  - `CalibrationResult(profile, rms_px, frames_used, frames_total, per_view_rms_px, coverage, warnings)`.
  - `CancelledError`/`CalibrationCancelled` propagated, never swallowed.

### 5.3 Pipeline / project / CLI insertion
- `pipeline.reconstruct(..., camera_profile=None, lens_correction_info=None)`:
  - `camera_profile` and `lens_correction_info` are mutually exclusive (`ValueError`).
  - With `camera_profile`: validate input, `image_rgb, info = undistort_rgb(image_rgb, profile)`; transform supplied `corners` (if any) and each measurement `p1/p2` with `info` before detection/solve; store `lens_correction` info. With `lens_correction_info` (prepared project path): do not transform/undistort; record info only.
  - All later steps operate on the same working image; corners recorded as `board.corners_px` (working frame) + `board.source_corners_px` (raw, before transform). Measurements keep raw `p1/p2` + `corrected_p1/p2`.
- `PlaneProject.process_view()`:
  - `img, cam_info = self.prepare_source_image(v)` before flip/rotation; store `preprocess.camera` merged; for plan views call `reconstruct(..., camera_profile=None)` and pass `lens_correction_info=cam_info` whenever `cam_info.applied` is true (so report artifacts record lens correction for both corrected photos and pre-corrected mosaics).
  - Use same prepared `img` for `detect_board_quad`, `reconstruct`, `_write_padded_plane_photo`, and side `_process_side_view`; all side helpers and `oriented_photo_path` use prepared source.
  - `preprocess` assignments in `_build_llm_inputs()` merge into existing dict; test preservation of `camera`/`mosaic`.

- CLI:
  - `reconstruct --camera-profile PATH_OR_ID`; spec `options.camera_profile` supported; raw coordinates accepted for spec/corners/measurements; report contains raw+corrected fields.
  - `guide --camera-profile ...`: undistort internally for detection, map output endpoints back to raw photo coordinates with inverse map; tests ensure copying endpoints into `reconstruct --camera-profile` gives same geometry.
  - `calibrate --video FILE --name NAME [--capture-mode video] [--store-dir DIR] [--out profile.json] [--json]`; `--frames DIR` (photo mode) for sequences/tests; prints RMS/frames/warnings; errors exit 2. `--print-target PATH` optionally writes printable PNG.
  - Double-correction guard: if input has sibling `mosaic.json` with `lens_correction.applied=true` and user passes `--camera-profile`, refuse with exit 2 explaining the mosaic is already corrected; without the flag, proceed and record the sidecar's lens info if present.

### 5.4 UI
- **Photos step** (`_build_photos_page`): add `Add video…` button beside `Browse photos…`; add project-level `Lens correction` combo (`Auto (match camera)` / `None` / saved profile names) and `Calibrate camera…` button in the drop/hero or card; status label showing effective profile/match reason (e.g., `Matched iPhone 14 · RMS 0.38 px`, `Profile not applied: 4:3 photo vs 16:9 video profile`, `No profile`). Per-view override combo in the selected-photo panel (`Inherit project` / `None` / profiles) stored in `view.camera_profile_id`; resolution priority documented in tooltip. Video views show poster + "Select lens profile" prompt when none.
- **`CalibrationDialog`** (`qtapp/calibration_dialog.py`): choose calibration video file (or photo folder), name/device fields (editable; EXIF prefill for photos; required name for video), print-target button/save dialog using `write_printable_target` (no repo-path dependency), capture instructions, `CalibrateWorker(QThread)` with progress/cancel, result panel (RMS, frames used, coverage, warnings), save to store and set as selected profile/effective default. Cancel/reject handled cleanly; offscreen Qt test uses mocked worker or tiny synthetic video.
- Changing profile marks stale views (`mosaic_recipe`/prepared cache); Analyze reprocesses (`force=True`). Guidance entry when a view's capture mode mismatches the chosen profile or a video has no profile.

### 5.5 Validation and acceptance
- Independent synthetic renderer in tests/benchmark: implement the explicit Brown–Conrady forward formula locally in test code (or use `cv2.projectPoints`) to project truth corners into the distorted frame; render the distorted image by **inverse sampling** each distorted pixel into an ideal synthetic image using a local iterative inverse solver (or `cv2.undistortPoints`, itself validated against the local forward formula on ground-truth points). Test renderer∘undistortion identity in the valid interior and never reuse `camera_profile` point maps. Cases include nonzero principal point, tangential terms p1/p2, k3, `k1=-0.12`, 1600×1100 and 4000×3000 (rescaled profile), board near frame edge and centered; circle-roundness/isotropy fixture.
- Gates: with exact profile, synthetic board corner/outline error ≤0.5 px at working resolution and ≤0.3 mm equivalent, ≥5× reduction vs uncorrected; interior hole center/diameter improve; circle diameter ratio after correction 0.99–1.01 (guards anisotropic new_K); side-view slab height scale consistency; no-profile output bit-identical to current pipeline (regression test); wrong resolution/aspect/orientation profile not applied with reason; wrong-center/edge-extrapolated calibration rejected or warned.
- Calibration tests: synthesize frames by detecting exact ChArUco corners in a generated base target image, computing exact board pixel positions with independent `projectPoints(K,dist)` for diverse 3D poses, and warping the base image with the homography from those exact positions (not outer image bounds). Recover fx/fy within 3%, principal point within 2%, distortion signs/magnitudes and RMS <0.5 px; test 4:3 profile vs 16:9 video rejection, EXIF portrait/landscape handling, insufficient/central-only/blurred/dark/duplicate frames, outlier view, `CALIB_FIX_K3` normalization, monocotic/tangential cases, cancellation, profile JSON roundtrip, forward/inverse map vs remap.
- CLI tests: `calibrate`, printable target DPI/size, `reconstruct --camera-profile` measurement transformation, `guide` raw endpoint round-trip, double-correction guard, spec option, missing/mismatch exit codes. Project tests: prepared source consumers consistency (plan/side/previews/guides), nonzero crop offset + flip/rot overlays, `preprocess` merge, embedded profile after store deletion, cache invalidation.
- Performance: remap 12 MP ~5 ms + map init ~10 ms (measured baseline); calibration 20 frames <2 s; map cache bounded 2 entries; no-profile overhead = one key lookup/cached image.

---

## 6. Phase 2 — Multi-Frame Video Mosaic

### 6.1 `video_mosaic.py`
APIs (streaming, bounded memory):
```python
@dataclass
class MosaicResult:
    image_rgb: np.ndarray   # HxWx3 uint8 in reference frame coordinates
    conf: Any               # internal/for metadata
    meta: dict[str, Any]    # schema suwmairka.mosaic.v1 (no absolute paths)
def mosaic_from_video(path, *, camera_profile=None, max_frames=40, max_side=2000,
                      median_window=5, progress=None, cancel=None) -> MosaicResult
def mosaic_from_frames(frame_factory_or_list, *, frame_count=None, ...)-> MosaicResult
```
- **Two-pass decode/sampling (video):** pass 1 samples up to 8 evenly spread frames to pick the reference; pass 2 resumes from the start and processes sampled frames in order. Deterministic sample indices across 5–95% of `FRAME_COUNT`/duration; when count is unknown, read sequentially and retain indices at fixed stride (documented; deterministic given same file). `grab()` skipped frames, `retrieve()` sampled; BGR→RGB; note backend orientation handling (`CAP_PROP_ORIENTATION_AUTO/META` exists); calibration profile modes must match orientation/aspect. `mosaic_from_frames` accepts a re-iterable sequence/factory; for non-reiterable iterables it falls back to single-pass with reference from first acceptable frame among buffered candidates; document memory. Tests primarily pass generators/sequences of small arrays.
- **Per-frame lens correction:** apply applicable profile once per decoded frame (prepare_rgb); record `lens_correction` info in metadata; frames become the working reference frame (mosaic is already undistorted; `prepare_source_image` skips re-application; recipe hash ensures rebuild on profile change).
- **Reference selection:** candidates from pass 1; score = sharpness (Laplacian variance) + geometry score from detected quad (prefer near-frontal: opposite-edge ratios near 1, corner angle deviation, board area fraction 0.15–0.85; reject severe tilt); require `detect_board_quad` success on chosen frame; if none, choose sharpest frame, produce mosaic with warning `no_board_quad` (still valid image; `process_view` handles failure normally). Store reference sharpness/quad/board polygon mask (expanded 2%).
- **Feature extraction/registration:** grayscale long side ≤960, `cv2.SIFT_create(nfeatures=2000)`; board-polygon mask when ≥60 keypoints; fallback unmasked retry if masked fails; BFMatcher kNN + Lowe 0.75; `cv2.findHomography(src, ref, cv2.USAC_MAGSAC, 2.0, maxIters=5000, confidence=0.999)` with guards: `<4` matches skip; `H is None`/empty mask skip; finite check. Accept frame if: ≥25 inliers, inlier ratio ≥0.25, median reprojection error ≤1.5 px, spatial inliers cover ≥25% of board diagonal over ≥3 grid cells, warped reference board quad in source frame is convex with positive orientation and edge lengths within [0.4, 2.5]× reference edges. Retry once with unmasked features; skip with reason counts. If >30% direct failures: chain pass registers failed frames to nearest accepted frame, composes H, validates same gates + consistency against reference features where overlap; keep max skipped cap. Record warning `no_camera_profile` when profile absent/not applied (radial distortion makes planar homography approximate; tolerances still apply).
- **Photometric normalization & accumulation:** per-channel gain estimated in approximate linear light (sRGB decode γ≈2.2) from median luma/RGB in warped board overlap vs reference, clamp [0.8, 1.25], encode back; verify `_solder_mask`/hole stability in tests. Sharpness/inlier weights used for mean fallback and reference ordering; median accumulation is unweighted after exposure normalization (no "weighted median" claim).
  - **Always include reference frame (identity, weight 1)** in accumulation/median so uncovered reference pixels are never zero.
  - Select up to `median_window=5` accepted frames including reference, spread by index/tim; store only these warped working frames in a uint8 stack (at 2000×1500×5×3 ≈ 45 MB) and compute per-pixel median via `np.partition` on uint8 (masked valid pixels; fallback mean where <3 valid); tile/row chunks with `cancel()` check per tile. If <3 accepted frames: weighted mean of available.
- **Output/meta (`mosaic.json`, `suwmairka.mosaic.v1`):** `version`, `frames_total`, `frames_sampled`, `frames_registered`, `frames_used`, `reference_index`, `working_size`, `method` (`sift_magsac_median` / `sift_magsac_mean` / `single_frame_fallback`), `inlier_median`, `reproj_error_median_px`, `warnings`, `lens_correction` (`profile_id/hash/applied/new_K/crop`), `recipe` (`video_size`, `mtime_ns`/hash, params, profile_hash, MOSAIC_VERSION), `elapsed_s` (excluded from determinism comparisons). No absolute paths.
- Determinism: fixed sampling, fixed feature config; verify byte-identical output across repeated runs (excluding `elapsed_s`); if MAGSAC uses global RNG in practice, set seed locally under worker-only assumption and keep regression test; no untouched global state after call. Cancellation: dedicated `MosaicCancelled`/`CalibrationCancelled` exception; checks each frame, registration and median tile; propagate (never caught by broad `except`).

### 6.2 Project integration
- `PlaneProject.add_video(path, *, role=None) -> view`:
  - Shared view-creation helper refactored with `add_photo`; copy to temp/verify readability and extract first decodable frame (`VideoCapture`) before appending view/consuming id; on any failure remove copied files/partial dir and raise actionable error (no partial view).
  - On success: `views/Vx/source.<ext>`, `poster.jpg` (check RGB channel order), `photo=poster`, `source_kind="video"`, `video`, `poster_image`, `mosaic_image=""`, `mosaic_ready=False`, `mosaic_recipe={}`, `mosaic_status={"state":"pending"}`, `photo_quality` on poster, role/fields as `add_photo`; `image_size_px`/`raw_image_size_px` from poster.
- `PlaneProject.ensure_mosaic(view, *, profile_info, progress, cancel) -> bool` / `build_view_mosaic(...)`:
  - Freshness: recipe matches current video (size+mtime/hash), params, effective profile hash, `MOSAIC_VERSION`, `mosaic.png` exists → skip; else rebuild.
  - Uses resolved effective profile (explicit/embedded/store/auto; video never EXIF-auto), calls `mosaic_from_video`, writes `mosaic.png` + `mosaic.json` atomically (tmp + replace), sets `photo=mosaic`, `mosaic_image`, `mosaic_ready=True`, updates `image_size_px`, `raw_image_size_px`, `photo_quality`, `refresh_photo_checks()` (duplicate state), clears `oriented_photo` cache key via source key change, stores `preprocess.mosaic` (merged). On failure: keep old mosaic/poster for preview, set `mosaic_status={"state":"error","message":...}`, `mosaic_ready=False`; propagate cancellation. If all registration fails, still save `single_frame_fallback` mosaic with warning.
- `AnalysisWorker._run_steps()`: after loading project, **before `classify_roles()`**, iterate views with `source_kind=="video"` (deterministic order): emit progress (`Building mosaic from video · <name> · frame k/N`), call ensure_mosaic with cancel callback; `_check_cancel()`; save project after **each** completed mosaic (atomic) so cancel preserves progress. Then existing classify/plan/side flow reads prepared/current photos unchanged.
- `process_view()` for video uses prepared current still; no profile is applied to a fresh mosaic. Synchronous callers (e.g., `set_role`) must not decode/rebuild video on the UI thread: they process the existing mosaic/poster and mark `mosaic_stale`/`mosaic_status` when the recipe differs; Analyze (worker) rebuilds before classification and reprocesses. Only the worker or CLI `mosaic` command runs `mosaic_from_video`.
- Path keys: add `video`, `poster_image`, `mosaic_image`; keep metadata path-free; `from_dict` resolves them; tests for moved project round-trip.

### 6.3 UI
- Photos step: `Add video…` next to `Browse photos…` (filter `Videos (*.mp4 *.mov *.m4v *.avi *.mkv);;All files (*)`); `ProjectWindow.import_videos()` calls `project.add_video` per path, catches errors, refreshes list/status; video tile shows poster + `video · still built on Analyze`; Photos preview works from poster; role/rotation/flip controls work as photos.
- Tooltip/status capture guidance: "Record 5–10 s steady, slow pass over the board (top-down, good light). Analyze builds a denoised still." Show mosaic status/errors on the Analyze checklist and via `compute_guidance` (`video_needs_profile`, `mosaic_failed`, `mosaic_low_registration`).
- Rebuild on Analyze when recipe stale; no new dialog; existing progress panel/cancel used; UI stays responsive.

### 6.4 CLI
```
suwmairka mosaic --video clip.mp4 [--out outputs/mosaic/<stem>] [--camera-profile P]
                 [--max-frames 40] [--max-side 2000] [--json]
```
Writes `OUTDIR/mosaic.png` + `mosaic.json`; records `lens_correction`; prints summary/warnings; errors exit 2. Mosaic output is already lens-corrected; `reconstruct` guard per §5.3 prevents double correction.

### 6.5 Validation, acceptance, and budgets
- Tests use synthetic frames (small resolution, 12–20 frames) with deterministic perspective jitter, noise, blur, brightness drift and a moving occluder; compare against a **registered/resampled single-frame baseline** to isolate interpolation smoothing; assert noise variance reduction on flat regions, occluder absent from median output (and document static occluder as known failure), downstream hole-center/diameter/outline stability vs single frame, homography accuracy <0.5 px on synthetic planar truth, byte-identical output across runs, deterministic sampling/meta, reference-included coverage (no black reference-only pixels), fallback to single best frame, profile applied once (mosaic metadata/profile hash), chain-pass drift test, cancellation latency/exception, unknown `FRAME_COUNT`/short 1/2/3-frame boundaries, BGR/RGB color check, truncated/unreadable video rollback, CLI artifacts + double-correction guard.
- Project tests: `add_video` success/rollback, worker builds mosaics before classification with progress/save-on-cancel, recipe staleness when profile changes, `oriented_photo_path` invalidation after poster→mosaic, duplicate refresh, `_build_llm_inputs` preserves `preprocess.mosaic`, moved-project path roundtrip, video view end-to-end with existing outline/parts/export checks.
- Performance budgets (verified by benchmark, not assumed): 40×1080p frames ≤10 s, 40×12 MP downscaled to max_side 2000 ≤12 s, peak RSS increase <600 MB measured in subprocess; feature extraction config (`nfeatures=2000`, grayscale ≤960) chosen from probes; median ≤5 frames; test suite mosaic tests kept under ~15 s added using small frames. Record `elapsed_s`/RSS in test report.

---

## 7. Phase 3 — Evidence-Based Two-Sided Alignment

### 7.1 `stereo_align.py`
- Preserve existing `PlaneProject._alignment_bonus()` and `_choose_plan_alignment()` numeric behavior for current tests and fallback (keep implementations/weights; add new evaluator alongside; `_fuse_plan_outlines` uses new evaluator with explicit legacy/user/auto policy). Existing `test_plan_alignment.py` expectations remain green.
- New API:
```python
@dataclass
class AlignmentResult:
    mode: str
    confidence: float              # 0..1, derived from best score and margin
    margin: float                  # best_score - runner_up_score
    auto_ok: bool
    scores: dict[str, dict[str, float]]  # per mode per family + total
    evidence: dict[str, Any]       # gaps, matched pairs, warnings
    warnings: list[str]
def evaluate_plan_alignment(top_view, bottom_view, top_rgb, bottom_rgb,
                            local_w, local_h, *, all_top_views=None, all_bottom_views=None) -> AlignmentResult
```
- Evidence families (computed for all 4 modes, using all views of each role as `_alignment_bonus` does):
  1. **Solder-mask overlap** (existing `_solder_mask` + `_align_partner_mask`-style IoU) — weak prior only; correlated/symmetry-invariant. Never sufficient for `auto_ok` alone.
  2. **Outline/concavity**: use existing per-view `outline_mm` if present else `detect_board_polygon` on rectified view image (independent of fusion order); raster IoU + asymmetric vertex matching. Contribution only from **discriminative gap** between best and second mode; a symmetric rectangle yields ~0 gap and is ignored for qualification.
  3. **Mounting holes**: `scipy.optimize.linear_sum_assignment` matching top/bottom transformed hole centers with tolerance `max(1.5 mm, 1.25 × median diameter)` plus diameter consistency; score requires ≥2 matched pairs and **uniqueness** (best mode matching more/better than runner-up); symmetric hole patterns yield no gap.
  4. **Parts/connectors**: label-aware 1D-x / 2D IoU from existing logic; strong evidence only for distinct matching labels (label compatibility required); unlabeled boxes weak.
- Aggregation: per-family score in [0,1] and family gap; total weighted score (weights calibrated, starting point mask 0.30, outline 0.15, holes 0.30, features 0.25). `auto_ok` requires: (a) best-vs-runner-up total margin ≥ `AUTO_MARGIN` (initial 0.10, calibrated), (b) at least one **asymmetric/discriminative** family (outline gap, ≥2 unique hole pairs, or labelled feature match) preferences the same mode with gap ≥ `FAMILY_GAP_MIN`, (c) no tie; mask alone never qualifies. `confidence` = function of best score and normalized margin (calibrated in tests, not a standalone arbitrary formula). Tie handling deterministic in fixed `PLAN_TRANSFORMS` order with `auto_ok=False`.
- No-evidence fallback: when all families are weak/tied, return conservative mode (preserve current default behavior: old `_choose_plan_alignment` result / physical default `flipx`), `auto_ok=False`, warning `alignment_ambiguous`. Symmetric/adversarial noisy synthetic boards must yield `auto_ok=False`; thresholds live as named constants documented with calibration test cases.
- 90° relative-rotation sanity: if outline/quad extents or labels indicate swapped W/D axes or detected board orientation rotated 90° between views, emit `rotation_mismatch` warning ("rotate one view") rather than silently choosing `flipx`; test.

### 7.2 Project policy, migration, and override
- `from_dict` migration: views with existing `plan_alignment` but no `plan_alignment_source` get `plan_alignment_source="legacy"`. `_fuse_plan_outlines` never overwrites `"user"` or `"legacy"` modes; for `"auto"`/missing source on newly processed projects, evaluate and write mode + `metrics.alignment`; if `not auto_ok`, keep best/current default deterministically and emit guidance `alignment_check` ("Top/bottom alignment uncertain — verify in Outline") instead of asserting confidence. Legacy projects remain byte-stable in alignment/holes/cutouts until user explicitly selects Auto (or reassigns/changes alignment). Test old project JSON fixture.
- `PlaneProject.set_plan_alignment(mode: str, *, source="user")`:
  - validate mode; atomic across top+bottom views. **Before changing mode**, derive the canonical top polygon from the existing top view (or transform current bottom outline using the old mode) so manual outline edits are preserved; do not call `_sync_shared_outline` after mutation. Then update `plan_alignment`/`plan_alignment_source` on valid plan views, re-run `_sync_plan_outline_to_all` with the new mode (it must preserve `plan_alignment_source`), `_merge_plan_holes(mode, top_exists)`, `_sync_plan_outline_to_all`/hole mapping, `project_cutouts()`, `compute_guidance()`, save. `outline_source` (including `manual_edit`) preserved. Handle top-only/bottom-only/no plan views gracefully; tests cover manual outline + override, connector/hole/cutout positions after mode change, and one-plan-view disabled case.
  - `clear_plan_alignment_override()` sets source auto and re-evaluates (available from Auto choice).
- `_fuse_plan_outlines` manual-edit early return: alignment metrics/guidance still recorded/locked properly (for legacy/user keep stored alignment; don't invent metrics; `compute_guidance()` called after flow as today).
- Existing `plan_alignment()` reader stays; ignore `legacy`/`user` distinction at read sites; top/bottom mode atomicity tested.

### 7.3 UI
- **Outline step** right panel, below the "Board size" card: add a "Top/bottom alignment" card with `alignment_combo` (`Auto` + `Same` / `Flip X` / `Flip Y` / `Rotate 180°`) and `alignment_status` label. Visible/enabled only when both top and bottom plan views have processed images; otherwise disabled with hint "Add and analyze both top and bottom views to align." Status shows confidence/reason (`Auto · flipx · high confidence`, `Auto · best guess flipy — verify alignment`, `Manual · flipx`, legacy note) and warnings. Changing the combo runs inside an existing undo transaction (`_begin_external_edit`/snapshot) so Undo restores geometry; calls `set_plan_alignment`/`clear_plan_alignment_override`, refreshes previews, holes/parts/cutouts, guidance and saves. Accessible names/tooltips include coordinate meaning. Offscreen Qt tests cover enable/disable, override persists across re-analysis, undo, refresh.

### 7.4 Validation
- Synthetic pairs: labelled connectors asymmetric → correct mode + high confidence; rectangular board + 4 asymmetric holes → holes evidence selects mode, mask alone symmetric; symmetric board with noise/translation/lighting variation → `auto_ok=False` and deterministic safe fallback (no false high confidence); symmetric hole grid → no uniqueness gap; unlabeled connector boxes do not trigger high confidence; 90° mismatch warning; legacy project fixture unchanged; user override persists across `_fuse_plan_outlines`/worker re-analysis, updates transformed holes/outline/cutouts; existing `_alignment_bonus`/`_choose_plan_alignment` tests unchanged; only-one-plan-view behavior.

### 7.5 Deferred: calibration-mat metric validation (separate diagnostic PR)
- Not required for Phase 3 alignment and removed from PR5. If implemented later, it must: detect ChArUco on the undistorted single-photo image before flip/rotation (mapping all 8 orientation combos), call `solvePnP` with `new_K` and zero distortion (or raw image with raw K/dist), use `cv2.solvePnPGeneric(IPPE)` and reject ambiguous/degenerate poses (finite, non-collinear, marker spread/conditioning), model the mat plane (z=0) and board top plane (z=thickness) explicitly via ray-plane intersection instead of board homography composition, verify physical print scale (target DPI/spec + measured scale bar/printed-size confirmation) separately from parallax and lens residual, and return `available=False` for video mosaics or missing profile. Tests: tilted view, wrong thickness, printer scale, wrong profile, nonzero ROI, occlusion/partial markers. This can be exposed as an opt-in CLI diagnostic/UI note later; no geometry is modified automatically from it.

---

## 8. Compatibility, Migration, and Failure Behavior

- **Existing projects:** load unchanged. Missing `source_kind` = photo; missing `camera_profile_id` inherits project default (default `"auto"` resolves to none unless a unique EXIF match exists); no profile keeps current behavior bit-identical. Missing `plan_alignment_source` with stored `plan_alignment` = `"legacy"` (pinned, not auto-changed). Existing `plan_alignment`, outlines (`manual_edit`), holes and cutouts preserved.
- **Profile missing/corrupt/mismatch:** warn + proceed uncorrected; corrupt JSON rejected with clear error; mismatch reason surfaced; never fail processing.
- **Video:** unreadable/truncated video fails at import with rollback; registration failure falls back to sharpest frame with warning; rebuild failure keeps old preview but marks not ready and surfaces error; original video retained for rebuild; cancel broadly not caught.
- **Non-destructive persistence:** `project.json` remains `suwmairka.plane_project.v1`; new optional fields/paths resolved; artifacts names unchanged; new files `poster.jpg`, `mosaic.png`, `mosaic.json`; embedded profile snapshots only additive.
- **Safety contract:** no changes to LLM hint validation/confirmation; alignment override is explicit; mat diagnostics deferred; no geometry auto-confirmed.
- **Performance:** prepared source remap ~15 ms + cached load; calibration <2 s; mosaic budgets §6.5; alignment <200 ms; memory bounded (prepared cache 2 images, map cache 2, median 5 frames).

---

## 9. Risks and Mitigations (updated)

| Risk | Mitigation |
|---|---|
| Wrong/old profile, wrong lens/mode degrades accuracy | Strict capture-mode/aspect/orientation compatibility; unique fingerprint else user selection; resolution/crop stored; UI shows applied/reason/RMS; `None` available; no-profile bit-identical regression |
| Anisotropic undistortion biases side heights/3D | Isotropic K new camera matrix + valid-mask crop; circle roundness + side-scale tests |
| Coordinate desync across previews/guides/side/LLM | Single `prepare_source_image` canonical frame for all consumers; preview from prepared source; raw `source_corners_px` + transform metadata; tests with nonzero crop + flip/rot |
| Bad calibration accepted | Sharpness/coverage corner cells/tilt diversity/outlier rejection/RMS/focal/principal/distortion monotonicity + displacement gates; degenerate tests |
| Print scale confusion | Generated target with DPI/spec + 100%/ruler instructions; K/dist scale-invariant noted; mat validation deferred |
| Double lens correction on video/CLI | Mosaic marks corrected + recipe hash; `prepare_source_image` skips; CLI sidecar guard; tests byte/geometry identity through process_view |
| Video ghosting/double-pass memory/time | Two-pass streaming, limited SIFT config, ≤5-frame median via uint8 partition tiled + cancel, reference included, gain normalized in linear light, budgets measured |
| Motion blur/rolling shutter/compression | Sharpness weighting/rejection, fallback, no metric guarantee for moving/rolling shutter; documented limitation |
| Feature-poor/parallax/registration drift | Board mask features, unmmasked retry, strict quad/spatial validation, chain pass + consistency, no-profile warning, downstream hole tests |
| False high alignment confidence on symmetric boards | Discriminative-gap evidence only, mask can't qualify alone, hole uniqueness/labeled features/concave outline, symmetric/adversarial tests, legacy pinned, warnings, user override/undo |
| Manual outline corruption on alignment override | Canonical polygon captured before mode mutation; tests for manual outline + override |
| Mat validation unsound | Deferred with explicit corrected-math requirements; not in geometry path |
| UI/worker regressions | Offscreen Qt tests (dialog, video import, alignment override, undo), save-after-each-mosaic, cancellation tests, full 266-test regression suite |

---

## 10. Delivery Plan (PR-sized, independently shippable)

1. **PR1 — Camera profile core + calibration + pipeline/CLI (Phase 1 backend).** `camera_profile.py`, `calibrate_camera.py`, `pipeline.py`, `cli.py`, `synth.py` helpers, tests. Acceptance: isotropic map/crop + independent forward/inverse maps; printable target DPI test; synthetic calibration/distortion benchmarks meet gates; CLI + no-profile bit-identical regression; existing tests pass.
2. **PR2 — Prepared source + project/UI lens correction (Phase 1 frontend).** `plane_project.py`, `analysis_worker.py`, `project_window.py`, `calibration_dialog.py`, tests. Acceptance: single prepared source across all consumers; project embedding/resolution incl video explicit selection; Photos lens controls/dialog; preview/guide coordinate round-trips; `preprocess` merge; cache invalidation.
3. **PR3 — Video mosaic core + CLI (Phase 2 backend).** `video_mosaic.py`, `cli.py`, `synth.py` helpers, tests. Acceptance: two-pass streaming/median/occluder/noise/determinism/cancel/fallback; profile applied once; guards; `mosaic` CLI; measured budgets.
4. **PR4 — Project/worker/UI video import (Phase 2 frontend).** `plane_project.py`, `analysis_worker.py`, `project_window.py`, tests. Acceptance: atomic `add_video` + poster/rollback; worker mosaic-before-classify + save/progress/cancel; recipe staleness/rebuild/error status; duplicate/oriented cache updates; end-to-end video view; CLI double-correction guard.
5. **PR5 — Alignment evidence + override (Phase 3).** `stereo_align.py`, `plane_project.py`, `project_window.py`, tests. Acceptance: discriminative-gap evaluator with calibrated thresholds; legacy pinned; manual outline override safe; UI card + undo; existing alignment tests untouched; synthetic adversarial suite.
6. **Deferred PR6 (optional) — Calibration-mat diagnostic** per §7.5, only after real-print validation; no effect on default geometry/alignment.

### Overall verification
- `QT_QPA_PLATFORM=offscreen .venv/bin/pytest -q` — existing 266 tests + new tests green; no skips introduced except explicitly environment-gated video codec tests (core `mosaic_from_frames` covers logic).
- `suwmairka benchmark` existing gates unchanged and passing.
- Synthetic photogrammetry tests/benchmarks record measured improvements (distortion correction ratios, calibration recovery, mosaic quality/timing/RSS, alignment accuracy); numbers included in PR notes.
- Manual smoke on hardware when available (phone calibration video + PCB video); synthetic tests remain the CI acceptance gate.

---

## 11. Independent Review Findings and Disposition

Three reviewers were run against the first draft from distinct angles. Verified findings and the changes made:

| # | Reviewer angle | Key finding (evidence) | Disposition in this plan |
|---|---|---|---|
| 1 | Geometry | Forward map formula reversed; `cv2.undistortPoints(..., P=new_K)` is correct; `distortPoints` absent; inverse = `undistortPoints(corrected,new_K,None)` + `projectPoints` (probe round-trip 2.4e-4 px) | §2.1, §5.1 exact formulas + map-vs-remap tests |
| 2 | Geometry | `getOptimalNewCameraMatrix(alpha=0)` anisotropic (`fx/fy=0.956`) and `roi=(0,0,W-1,H-1)`; hidden in board-plane metrics but biases side heights | §2.2, §5.1 isotropic K + valid-mask inscribed crop; circle/side tests |
| 3 | Geometry/Arch | Video would be double-undistorted; photo-frame changes break previews, guides, side analysis, LLM crops; raw `v["photo"]` reloaded in 6+ consumers | §2.3–2.4, §3.1 canonical `prepare_source_image` used by all consumers; video skip + recipe rebuild; coordinate tests |
| 4 | Arch | `_build_llm_inputs()` replaces `preprocess` wholesale; `plan_alignment` legacy could silently change; `set_plan_alignment` corrupts manual outline if using new mode; path keys/nested metadata; cache/duplicate staleness; add_video partial-view leak | §2.8–2.9, §4.2, §6.2, §7.2 rules + tests |
| 5 | Validation | Mat validation wrong intrinsics/parallax/print scale/IPPE ambiguity/unsuitable for video; asset no DPI (280 px square = 30 mm only at 237.1 dpi) | §2.5, §2.7, §5.2 generated DPI target + print instructions, §7.5 deferred |
| 6 | Validation | OpenCV 5 quirks: `CharucoBoard` kwargs, `findHomography` <4/None guards, `solvePnP(IPPE)` NaN on collinear points, codecs verified (MJPG/avc1 etc.) | §5.2, §6.1 guards/APIs |
| 7 | Validation | Calibration→video 4:3 vs 16:9 breaks profile; ambiguous EXIF lens; EIS/orientation | §5.1–5.2 strict capture mode/aspect/orientation, no 90° scaling, explicit video selection |
| 8 | Validation/Geometry | Mosaic perf/RSS: SIFT default ~72 ms/frame; median 9×2400² 3.69 s/555 MB; 60×12 MP frames 2.16 GB; reference may be excluded; tilt selection; exposure/mask; no-profile distortion warning; strict warp validation | §2.6, §6.1 two-pass streaming, SIFT `nfeatures=2000`/≤960 gray, max_side 2000, 40 frames, median ≤5 uint8 partition, reference always included, tilt-aware reference, guards, linear-light gain, warning, downstream tests/budgets |
| 9 | Geometry | Synthetic tests may measure harness (board generation margins gave fx 3.2% error; renderer direction); need nonzero pp/tangential/k3, isotropy, side scale, wrong profile, no-profile identity | §5.5 independent renderer/calibration projection method and expanded gates |
| 10 | Geometry/Validation | Alignment false confidence: mask/outline correlated, mask-only qualification, tolerance/unique hole matching, arbitrary thresholds; 90° mismatch; legacy; existing test expectations | §7.1 discriminative-gap evidence + no mask-alone + calibrated constants; §7.2 legacy/override/canonical; §7.4 tests |
| 11 | Validation | Calibration gates loose/coverage central-only; blur threshold scale dependent; profile cache/RAM; `PIPELINE_VERSION` snapshot consumers | §5.2 coverage/outer cells/relative sharpness/outlier/monotonicity; §5.1 bounded caches; §4.3 version note |
| 12 | Arch/UX | No lens/video/alignment widgets today; combo semantics; alignment control location unspecified; package asset path; config dir; worker cancel/save semantics; CLI out/default/measurement semantics/double profile | §5.3–5.4, §6.2–6.4, §7.3 exact UI locations, package/CLI/default rules, cancellation/save contract |
| 13 | Validation/Geometry | Mosaic scan: quad/registration validation, chain drift, weighted median wording, rolling shutter, single-frame fallback semantics, temporary/atomic cleanup | §6.1–6.2, §9 |
| 14 | Arch/Validation | Tests missing for legacy migration, profile embed/delete store, nested paths, oriented cache, preprocess preservation, side coordinates, rebuild/cancel, manual outline+override, duplicate refresh, EXIF rotation, double profile | Included in §5.5, §6.5, §7.4 and PR acceptance |

Verified reviewer probe facts were independently re-checked where quoted (OpenCV API presence/anisotropy/round-trip, asset dimensions/DPI, aligned 266-test collection).
