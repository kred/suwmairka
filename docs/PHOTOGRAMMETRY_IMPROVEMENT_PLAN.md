# Photogrammetry Improvement Implementation Plan

**Date:** 2027-01-01
**Based on:** `docs/VIDEO_PHOTOGRAMMETRY_RESEARCH.md` (commit `b71a4d2`)
**Status:** Revised after six independent reviews (geometry, architecture/UX, validation/performance; then KISS/DRY/actionability, cross-platform portability, UI/UX anti-patterns); see §11, §12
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

### 3.1 Coordinate frames (reference table)

| Frame name | Description | Where used |
|---|---|---|
| **raw** | Pixels as stored on disk before any correction; EXIF-rotated to upright | `v["raw_image_size_px"]`, `board.source_corners_px`, `measurements[].p1/p2` |
| **working** (prepared) | Raw → undistorted + valid-mask crop when a profile is active; equals raw when no profile | `v["image_size_px"]`, `board.corners_px`, guide click mapping, side analysis |
| **oriented** | Working → flip/rotation as set by the user | Previews, `oriented_photo_path`, LLM crops |
| **board mm** | Real-world mm in the rectified board plane | All `_mm` fields, axis guides, exports |

All coordinate arithmetic cross-references this table. When "working frame" is mentioned elsewhere in this document, it means the "working (prepared)" row above.

### 3.2 Canonical prepared source frame (`PlaneProject.prepare_source_image`)

One function owns "what pixels the app works on" for a view. It returns a **typed** result:

```python
@dataclass
class SourceImageInfo:
    applied: bool               # True if lens correction was applied
    source: str                 # "profile", "mosaic", or "none"
    profile_id: str | None
    profile_hash: str | None
    source_size_px: tuple[int, int]   # (w, h) before correction
    working_size_px: tuple[int, int]  # (w, h) after correction / crop
    crop_offset_px: tuple[int, int]   # (x, y) offset; (0, 0) when not applied
    new_K: list[list[float]] | None   # 3×3 camera matrix in working frame
    reason: str | None                # human-readable reason when applied=False
    mosaic_stale: bool = False        # video view only
    mosaic_missing: bool = False      # video view only

def prepare_source_image(self, view: dict, *, profile_override=None) -> tuple[np.ndarray, SourceImageInfo]:
    # returns RGB uint8 in working frame (pre-flip/pre-rotation) + typed info
```

- **Photo view:** load raw `v["photo"]` via `load_image_rgb` (EXIF-normalized) → if an effective camera profile is resolved and applicable, undistort once with isotropic K + valid-mask crop (§5.1) → return image + `SourceImageInfo(applied=True, ...)`. If no profile: return raw image + `SourceImageInfo(applied=False, source="none", crop_offset_px=(0,0), ...)`.
- **Video view:** `v["photo"]` is the current still (`mosaic.png`, or `poster.jpg` before the first Analyze). `prepare_source_image` never decodes video synchronously; it returns the current still as-is. When the mosaic is fresh and already lens-corrected by `mosaic_from_video`, returns `SourceImageInfo(applied=True, source="mosaic", ...)` and no profile is re-applied. When the recipe is stale or no mosaic exists, returns `SourceImageInfo(applied=False, mosaic_stale=True/mosaic_missing=True, ...)`; `compute_guidance()` surfaces that Analyze will rebuild (§6.2).
- Caching: in-memory per-`PlaneProject` LRU (max 2 images, ~72 MB worst case) keyed by `(photo path, mtime_ns, size, profile_hash)`; no derived PNG written. The `SourceImageInfo` is persisted on the view (`preprocess.camera`) for coordinate conversion by other processes; project embeds the profile snapshot (§4.1).
- **Consumers that switch to `prepare_source_image`**: `process_view` (plan + side), `_write_padded_plane_photo` caller, `_write_side_padded_image`, `classify_side_roles`, `analyze_side_views`. **`classify_roles` and `oriented_photo_path` use the raw image directly** — `classify_roles` only needs a coarse quad detection for role assignment (no geometry measurements; undistorting for a go/no-go check wastes time), and `oriented_photo_path` writes a display thumbnail (no geometry measurement; applying full undistortion to a 1600 px thumbnail provides no geometric benefit). Existing flip/rotation order is unchanged but now operates on the prepared image for geometry consumers.
- `v["image_size_px"]` becomes the working size (same as raw when no profile); `v["raw_image_size_px"]` records raw dimensions. The 12 existing callers of `v["image_size_px"]` in `plane_project.py` for geometry calculations continue using it correctly (working frame); display-only callers (thumbnail generation) use `raw_image_size_px`. Enumerated at PR2 implementation time.
- `oriented_photo_path` cache key adds `(photo path, mtime, size, profile_hash)` plus rotation/flip/max_side so poster→mosaic replacement or profile changes invalidate previews.
- Preview/guide coordinate round-trip tests must cover nonzero crop offset + rotation/flip combinations; guide click mapping uses the prepared frame.

### 3.3 Data flow

```
Single-photo CLI/library:
raw photo (EXIF-normalized)
  → [profile?] camera_profile.undistort_rgb(): isotropic undistort + valid crop
       → remap corners + Measurement endpoints (raw→working; guide does inverse)
  → detect_board_quad → solve_board_dimensions → rectify_image
  → holes/shape/planes → artifacts (report records working + source corners)

Project view:
source: photo | video (poster.jpg until analysis)
  video → [Phase 2 worker] mosaic_from_video (profile applied per frame, already undistorted)
             → mosaic.png + mosaic.json (profile_hash, recipe)
  → prepare_source_image(view) → SourceImageInfo (no double correction for video)
  → classify_roles (raw image, coarse only) → process_view plan/side (prepared, existing flip/rot)
  → [Phase 3] evaluate_plan_alignment() (+ legacy/auto/user policy)
  → fuse/merge/cutouts/LLM inputs/guidance → save
```

### 3.4 New / modified modules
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
Store directory: `SUWMAIRKA_CAMERA_PROFILES` env override; else use the **same** resolution as the existing `paths.py` (`QStandardPaths.writableLocation(AppDataLocation)`) so both paths agree on the same machine. For headless/CLI use without Qt, fall back to:
- macOS: `Path.home() / "Library" / "Application Support" / "suwmairka" / "camera_profiles"`
- Linux: `Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "suwmairka" / "camera_profiles"` (note: `XDG_DATA_HOME`, not `XDG_CONFIG_HOME` — profiles are persistent user data, not config)
- Windows: `Path(os.environ["APPDATA"]) / "suwmairka" / "camera_profiles"` — `%APPDATA%` must be expanded via `os.environ`, never via `pathlib.Path("$APPDATA/...")` or `Path("%APPDATA%/...")` which create literal directory names on Windows.

The store directory is created on first use with `Path.mkdir(parents=True, exist_ok=True)`. No PySide6 import in core; CLI works headless. One JSON per profile `<id>.json` (lowercase IDs only to avoid case-sensitivity divergence between Linux and macOS/Windows):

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
- **JSON serialization:** all profile JSON files are written with `Path.write_text(json.dumps(..., indent=2), encoding="utf-8", newline="\n")` (explicit `newline="\n"` required — Python text mode writes CRLF on Windows by default, which would differ across platforms in content hashes). Paths stored in project/mosaic JSON use POSIX separators (`path.as_posix()`).
- **Embedding & resolution:** whenever a profile is used, `PlaneProject.ensure_profile_embedded(profile)` stores a snapshot (minus source path) in `project["camera_profiles"][id]`. Resolution priority for a view: (1) explicit per-view `camera_profile_id`, (2) project default (`camera_profile_id`, default `"auto"`), (3) embedded snapshot for that id, (4) store file by id, (5) for `"auto"` only: unique EXIF make+model+lens match from store; ambiguous/missing → no profile + reason. Video views never auto-match from poster EXIF (poster has none); the UI/CLI requires explicit selection or calibration from video. Changing a profile updates its snapshot hash; projects remain reproducible if store files are deleted.
- Profile hash = sha256 of `(calibrated_size_px, camera_matrix, dist_coeffs)`; stored with view/mosaic.

**Example view in project.json (before → after video import with profile):**

```jsonc
// Before (photo view, no profile):
{
  "photo": "views/V1/photo.jpg",
  "source_kind": "photo",
  "image_size_px": [3024, 4032]
}

// After (video view with mosaic built, profile applied):
{
  "photo": "views/V2/mosaic.png",
  "source_kind": "video",
  "video": "views/V2/source.mp4",
  "poster_image": "views/V2/poster.jpg",
  "mosaic_image": "views/V2/mosaic.png",
  "mosaic_ready": true,
  "mosaic_recipe": {"video_mtime_ns": 1735123456789012345, "max_frames": 40, "max_side": 2000, "median_window": 5, "profile_hash": "a1b2c3d4", "mosaic_version": "1.0"},
  "mosaic_status": {"state": "ok", "message": "18 frames used"},
  "image_size_px": [1920, 1080],
  "raw_image_size_px": [1920, 1080],
  "camera_profile_id": "cal_20270102_ab12cd",
  "preprocess": {"camera": {"applied": true, "source": "mosaic", "profile_hash": "a1b2c3d4", "crop_offset_px": [0, 0], "working_size_px": [1920, 1080]}}
}
```

### 4.2 View fields
- `source_kind: "photo" | "video"` (absent = photo), `video`, `poster_image`, `mosaic_image`, `mosaic_ready`, `mosaic_recipe`, `mosaic_status: {state, message}`, `mosaic_meta` (path-free).
- `camera_profile_id: str | None` (None = inherit project default; `"none"`/None semantics defined), `preprocess.camera = {...}` merged (never replaced — fix for `_build_llm_inputs` wholesale overwrite of `v["preprocess"]`: change that line to `v.setdefault("preprocess", {}).update({"camera": cam_info})`).
- `plan_alignment_source: "auto" | "user" | "legacy"`; `metrics.alignment = {...}`; `raw_image_size_px`.
- `from_dict` **path keys** add `video`, `poster_image`, `mosaic_image` — these must be added to the `path_keys` tuple in `from_dict()` so relative POSIX paths are resolved to absolute on load. Without this, projects containing video views cannot be reopened on any platform. Metadata objects contain no absolute paths.
- `from_dict` migration: if a view has `plan_alignment` but no `plan_alignment_source`, set `"legacy"`.
- `to_dict` stores all new path fields as POSIX-relative strings (`path.relative_to(project_dir).as_posix()`); round-trip tests for moved project.

### 4.3 Report additions
- `report["image_processing"]["lens_correction"] = {profile_id, name, profile_hash, applied, source, calibrated_size_px, source_size_px, working_size_px, crop_offset_px, new_K, rms_px}` (when a profile was used; also recorded for pre-corrected project path via `lens_correction_info`).
- `board.source_corners_px` raw-photo corners (when lens correction applied; equals `corners_px` otherwise). `board.corners_px` remains in the working image frame, documented in `coordinate_frame`.
- `measurements[].p1/p2` remain the supplied raw-photo coordinates; add `corrected_p1/p2` inside each measurement dict when transformed for solving (length unchanged). `PIPELINE_VERSION` bump to `0.3.0` in PR1 with a note that only additive fields appear when features are off; test no-profile reports retain existing keys.

---

## 5. Phase 1 — Lens Distortion Correction

### 5.1 `camera_profile.py`
- `CameraProfile` dataclass, `to_dict/from_dict`, `save/load`, validation (including distortion polynomial monotonic radial mapping over the covered radius; max correction displacement ≤20% half-diagonal; warn if fx/fy outside [0.75,1.35] or principal point >15% off centre).
- `read_camera_exif(path)` (Pillow `getexif()` before transpose) → device/lens fingerprint; `load_image_rgb` still handles EXIF normalization.
- **Target-frame compatibility (strict):** scale K only when target aspect ratio matches calibrated aspect within 1% **and** orientation is the same (no 90° K transposition); isotropic scale `s = (w/cal_w + h/cal_h) / 2` (average of width and height ratios; only valid when both ratios agree within 1%, otherwise `applied=False`). If they don't agree: `applied=False` with reason `resolution_or_aspect_mismatch`; UI shows "Lens profile skipped — made from a different camera mode or resolution". Photo vs video/EIS modes are separate profiles.
- **Shared utilities (DRY):** `frame_sharpness(gray_uint8) -> float` (Laplacian variance, used by both `calibrate_camera.py` and `video_mosaic.py`); `OperationCancelledError(Exception)` (single cancellation exception for both calibration and mosaic; replaces separate `CalibrationCancelled`/`MosaicCancelled`); `ProgressCallback = Callable[[int, int, str], None]` (step, total, message).
- **Undistortion (isotropic + valid-mask crop):**
  - `K_t = K * s` (uniform scale; `new_K = K_t`). Build maps `cv2.initUndistortRectifyMap(K_t, dist, None, K_t, target_size, cv2.CV_32FC1)` (cache LRU max 2 map pairs, keyed by `(profile_hash, target_w, target_h)`; release after video mosaic run).
  - Valid mask via `cv2.remap(ones, mapx, mapy, INTER_NEAREST, borderValue=0)`; erode 2 px; find the largest axis-aligned inscribed rectangle; crop; if resulting area <60% of input or valid fraction <0.5, refuse with reason. Record `crop_offset_px` + `working_size_px`.
  - `undistort_rgb(img, profile) → (rgb, SourceImageInfo)`; `prepare_rgb` accepts raw RGB already EXIF-normalized.
  - **Forward point map (raw→working):** `pts_w = cv2.undistortPoints(pts_raw.reshape(-1,1,2), K_t, dist, P=K_t).reshape(-1,2) - crop_offset_px`. **Inverse (working→raw):** `norm = cv2.undistortPoints((pts_w + crop_offset_px).reshape(-1,1,2), K_t, None, P=None)`; rays `(norm, 1)`; `raw = cv2.projectPoints(rays, 0, 0, K_t, dist)[0]`. Tests validate forward map against remap ring/blob positions and inverse round-trip.
- EXIF/fingerprint ambiguity: `find_explicit_or_unique_match`; if multiple profiles share make+model and lens/focal is absent → no auto-match, UI asks user to pick.
- `transform_measurements(ms, fn)` helper used by `pipeline.reconstruct`.
- **`USAC_MAGSAC` guard** (used by `video_mosaic.py`): `_HOMOGRAPHY_METHOD = cv2.USAC_MAGSAC if hasattr(cv2, "USAC_MAGSAC") else cv2.RANSAC` — defined once in `camera_profile.py` and imported by `video_mosaic.py`; emits `logging.warning` if falling back.

### 5.2 `calibrate_camera.py`
- Target spec matching research/generated asset: 7×5 squares, 30 mm square, 22 mm marker, `DICT_5X5_250`, 24 inner ChArUco corners; generated with OpenCV 5.x API `cv2.aruco.CharucoBoard((7, 5), 0.030, 0.022, dictionary)` (positional, not kwargs — `size=` keyword does not exist in OpenCV 5.1.0; do not use keyword arguments for this call). `board.generateImage((2100, 1500), marginSize=50, borderBits=1)`. **Printable output:** `write_printable_target(path, *, square_mm=30.0)` creates the 2100×1500 PNG and saves with `img.save(path, dpi=(237.1, 237.1))` (Pillow encodes the `pHYs` chunk correctly for all platform print dialogs at 237.1 DPI; include printed instructions "Print at 100% / Actual Size on A4 landscape; verify 7-square span is 210 mm with a ruler"). The target is always generated dynamically from code; no static asset path from `__file__` is accessed at runtime (safe for packaged/frozen builds).
- **Capture modes:** photo folders loaded with `load_image_rgb` (EXIF-normalized); video frames via `cv2.VideoCapture(path, cv2.CAP_FFMPEG)` (explicit backend to avoid GStreamer/DirectShow on Linux/Windows). `CalibrationResult` records `capture_mode` and `calibrated_size_px`. Profiles matched only to same orientation/aspect.
- **Frame selection:** detect via `cv2.aruco.CharucoDetector(board).detectBoard(img)`; sharpness via shared `frame_sharpness()` from `camera_profile.py`; require ≥12 valid corners/frame; coverage: target corners spread across ≥6 of 3×3 frame cells including ≥2 opposite outer/corner cells; pose diversity: ≥3 tilt bins; dedup near-identical views; min 8 accepted, max 30 used. Actionable `CalibrationError` if insufficient.
- **Calibration:** `cv2.calibrateCamera(object_points, image_points, size, None, None)` (5 coeffs; retry `CALIB_FIX_K3` if RMS >1.0 px or per-view max >1.5 px). Iterative outlier rejection: drop views with RMS > max(1.5 px, 3×median RMS), refit if ≥8 remain. Sanity gates: RMS ≤1.0 px (error), RMS ≤0.6 px (warn), focal ratio in [0.75, 1.35], principal point within 15% of centre (warn) / 25% (error), distortion polynomial monotonic, finite values.
- APIs — **`calibrate_from_video` is a thin wrapper** that opens the video with `VideoCapture(path, cv2.CAP_FFMPEG)`, samples ~45 frames via `grab()`/`retrieve()` (no `set(CAP_PROP_POS_FRAMES, ...)` — seek accuracy is backend-dependent), and calls `calibrate_from_frames(...)`. This ensures the algorithm is implemented once:
  - `calibrate_from_frames(frames, *, capture_mode="photo", min_frames=8, max_frames=30, progress: ProgressCallback | None = None, cancel: Callable[[], bool] | None = None) -> CalibrationResult`
  - `calibrate_from_video(path, *, max_frames=30, progress=None, cancel=None) -> CalibrationResult` (wrapper only)
  - `CalibrationResult(profile, rms_px, frames_used, frames_total, per_view_rms_px, coverage, warnings)`.
  - Cancellation: raise `OperationCancelledError` (shared from `camera_profile.py`); never swallowed.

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
**Design principle:** Lens correction is a precision detail. The primary photo import flow must not require users to understand lens profiles. Put advanced controls in context, not front-and-centre.

- **Photos step** (`_build_photos_page`): add `Add video…` button beside `Browse photos…`. Show a compact status line below the import area only when a profile is active or mismatched: `Lens correction: [iPhone 14 ▼]` (profile name in a small combo) or `Lens correction: off`. A `Manage profiles…` link beside it opens the calibration settings. **No per-view override combo in the primary photo panel** — per-view overrides go behind a disclosure `▸ Override for this photo` in the detail panel (accessible name: "Override lens profile for this photo"), visible only to users who explicitly need it. Combo options use plain language: `Auto-detect` / `No correction` / `<profile name>`. Video views show the poster with a `🎬` badge; no prompt shown for missing profile in the tile (instead, the guidance checklist surfaces it: "This video has no lens correction applied — choose one above").
- **`CalibrationDialog`** step-by-step flow (not a form):
  1. *Print the target* — `Print target…` button (saves PNG; instructions: "Print at 100% on A4 landscape, check 7 squares span 210 mm"); no repo asset path used.
  2. *Record a video* — plain-language instructions: "Hold the board flat. Move the printed target to 8–10 different positions and tilt angles while recording. Aim for good even lighting."
  3. *Import footage* — video file picker (`cv2.CAP_FFMPEG` used; same filter as video import).
  4. *Name this profile* — editable name field; autogenerated default from EXIF or `"Camera — <date>"` for video (user may edit; field not required to block calibration).
  5. *Calibrate* — `CalibrateWorker(QThread)` with step-by-step progress labels: "Finding calibration board…" → "Selecting best frames…" → "Computing lens model…" → "Checking result quality…"; cancel button always enabled.
  6. *Result* — plain-language quality: `✅ Excellent accuracy (18 frames)` / `⚠ Acceptable — some distortion may remain` / `❌ Poor result — try again with better coverage`. RMS px shown only in an expandable "Details" section for experts.
  7. *Save* — "Save and use" / "Save anyway" (if warn) / "Try again" (if error). No save on error unless user overrides.
- Changing profile marks views stale; Analyze reprocesses. Status messages (guidance checklist):
  - `video_needs_profile` → **"This video has no lens correction applied — choose one above"**
  - `mosaic_failed` → **"Couldn't build a composite image from this video — try re-importing"**
  - `mosaic_low_registration` → **"Video frames couldn't be combined reliably — try a steadier pass over the board"**
  - Capture-mode mismatch → **"This lens profile was made from video, not photos — accuracy may be reduced"**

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
    meta: dict[str, Any]    # schema suwmairka.mosaic.v1 (no absolute paths)

def mosaic_from_frames(frame_factory_or_list, *, frame_count=None,
                       camera_profile=None, max_frames=40, max_side=2000,
                       median_window=5, progress: ProgressCallback | None = None,
                       cancel: Callable[[], bool] | None = None) -> MosaicResult

def mosaic_from_video(path, *, camera_profile=None, max_frames=40, max_side=2000,
                      median_window=5, progress=None, cancel=None) -> MosaicResult
# mosaic_from_video is a thin wrapper: opens VideoCapture(path, cv2.CAP_FFMPEG),
# yields frames as a generator, calls mosaic_from_frames. Algorithm lives once.
```
- **Frame decode:** `cv2.VideoCapture(path, cv2.CAP_FFMPEG)` (explicit backend). On each decoded frame, attempt to read orientation via `cap.get(cv2.CAP_PROP_ORIENTATION_META)` — if the returned value is ≥ 0, apply the rotation; if it returns `-1.0` (unsupported — common on GStreamer/DirectShow), skip silently without error. Do **not** call `cap.set(CAP_PROP_POS_FRAMES, ...)` for seeking; use only sequential `grab()`/`retrieve()` for sampled frame access (frame seek accuracy is backend-dependent and unreliable on non-FFMPEG backends). Sample indices are computed upfront from `FRAME_COUNT` or duration; deterministic given same file + backend.
- **Per-frame lens correction:** apply `camera_profile.undistort_rgb(frame, profile)` once per decoded frame; record profile hash in meta; frames are already in working frame (mosaic is pre-corrected; `prepare_source_image` skips re-application).
- **Reference selection:** evaluate up to 8 evenly-spread candidate frames from the first pass. Score = `frame_sharpness(gray)` × `quad_fill_ratio` where `quad_fill_ratio = board_quad_area / (frame_w * frame_h)` clamped to [0, 1] (0 if no quad detected). Pick the highest-scoring candidate as reference. If no candidate has a detected quad, pick the sharpest frame and emit warning `no_board_quad`. This is a simple, explicit formula; no "tilt bins" or multi-criterion selection.
- **Registration:** grayscale, long side ≤960, `cv2.SIFT_create(nfeatures=2000)`; BFMatcher kNN + Lowe 0.75; `cv2.findHomography(src, ref, _HOMOGRAPHY_METHOD, 2.0, maxIters=5000, confidence=0.999)` (`_HOMOGRAPHY_METHOD` from §5.1 guard). Accept frame if: `H is not None`, finite, ≥25 inliers, inlier ratio ≥0.25, median reprojection error ≤1.5 px. If a frame fails, skip with count; if >50% fail, emit warning `low_registration` and fall back to sharpest registered frame. **No chain-pass registration** — chain drift compounds errors; if video quality is insufficient for direct registration the user should re-shoot.
- **Exposure normalization:** decode sRGB uint8 to approximate linear light (`lin = (px/255)**2.2`); compute per-channel median of warped overlap vs reference; gain = `ref_median / frame_median`, clamp to [0.8, 1.25]; re-encode to sRGB; apply before accumulation.
- **Accumulation:** include reference frame (identity H) + up to `median_window-1` accepted frames, spread by index. Store uint8 stack (at 2000×1500×5×3 ≈ 45 MB); per-pixel median via `np.partition` on uint8, tiled with `cancel()` check per tile; mean fallback <3 valid frames.
- **Determinism:** fixed sampling, fixed SIFT config. RNG: use `rng = np.random.default_rng(42)` (NumPy 2.x stable API, thread-local) if MAGSAC needs a seed; do not use legacy `np.random.seed()` (deprecated in NumPy 2.x and mutates global state across threads).
- **Output/meta (`mosaic.json`, `suwmairka.mosaic.v1`):** keep minimal — `version`, `frames_used`, `method` (`sift_magsac_median` / `sift_magsac_mean` / `single_frame_fallback`), `warnings`, `lens_correction` (profile_id/hash/applied), `recipe` (video mtime_ns, profile_hash, params, `MOSAIC_VERSION`). Diagnostic fields (`inlier_median`, `reproj_error_median_px`, `elapsed_s`, `frames_total`, `frames_sampled`, `reference_index`) stored under `meta.diagnostics` (optional, excluded from determinism comparisons and recipe freshness checks). No absolute paths.
- **Atomic write:** temp files created via `path.with_name(path.name + ".tmp")` (same directory as target, never `tempfile.gettempdir()`, avoids cross-device rename error on Windows and Linux). `os.replace(tmp, dest)` (not `Path.rename` — the latter fails on Windows if destination exists). On `PermissionError` during replace (Windows file lock from antivirus), retry once after 200 ms, then raise with actionable message.
- Cancellation: raise `OperationCancelledError` (shared from `camera_profile.py`); checked each frame, each registration, each median tile; never caught by broad `except`.

### 6.2 Project integration
- `PlaneProject.add_video(path, *, role=None) -> view`:
  - Shared view-creation helper refactored with `add_photo`; **copy video to project directory first** (not to `tempfile.gettempdir()` — cross-device rename would fail on Windows); verify readability by opening `VideoCapture(copied_path, cv2.CAP_FFMPEG)` and reading at least one frame before appending view/consuming id; on any failure remove copied files/partial dir and raise actionable error (no partial view). Do not use `tempfile.NamedTemporaryFile(delete=True)` and pass its `.name` to `VideoCapture` — on Windows, the file is held open exclusively and the second open raises `PermissionError`.
  - On success: `views/Vx/source.<ext>`, `poster.jpg` (first decoded frame, check BGR→RGB), `photo=poster`, `source_kind="video"`, `video`, `poster_image`, `mosaic_image=""`, `mosaic_ready=False`, `mosaic_recipe={}`, `mosaic_status={"state":"pending"}`, `photo_quality` on poster, role/fields as `add_photo`; `image_size_px`/`raw_image_size_px` from poster.
  - **Undo:** video import is added to the undo stack (consistent with photo import). The video tile shows a ✕ remove button on hover.
- `PlaneProject.ensure_mosaic(view, *, profile_info, progress, cancel) -> bool` / `build_view_mosaic(...)`:
  - Freshness: recipe matches current video (size+mtime/hash), params, effective profile hash, `MOSAIC_VERSION`, `mosaic.png` exists → skip; else rebuild.
  - Uses resolved effective profile (explicit/embedded/store/auto; video never EXIF-auto), calls `mosaic_from_video`, writes `mosaic.png` + `mosaic.json` atomically (tmp + replace), sets `photo=mosaic`, `mosaic_image`, `mosaic_ready=True`, updates `image_size_px`, `raw_image_size_px`, `photo_quality`, `refresh_photo_checks()` (duplicate state), clears `oriented_photo` cache key via source key change, stores `preprocess.mosaic` (merged). On failure: keep old mosaic/poster for preview, set `mosaic_status={"state":"error","message":...}`, `mosaic_ready=False`; propagate cancellation. If all registration fails, still save `single_frame_fallback` mosaic with warning.
- `AnalysisWorker._run_steps()`: after loading project, **before `classify_roles()`**, iterate views with `source_kind=="video"` (deterministic order): emit progress (`Building mosaic from video · <name> · frame k/N`), call ensure_mosaic with cancel callback; `_check_cancel()`; save project after **each** completed mosaic (atomic) so cancel preserves progress. Then existing classify/plan/side flow reads prepared/current photos unchanged.
- `process_view()` for video uses prepared current still; no profile is applied to a fresh mosaic. Synchronous callers (e.g., `set_role`) must not decode/rebuild video on the UI thread: they process the existing mosaic/poster and mark `mosaic_stale`/`mosaic_status` when the recipe differs; Analyze (worker) rebuilds before classification and reprocesses. Only the worker or CLI `mosaic` command runs `mosaic_from_video`.
- Path keys: add `video`, `poster_image`, `mosaic_image`; keep metadata path-free; `from_dict` resolves them; tests for moved project round-trip.

### 6.3 UI
- Photos step: `Add video…` next to `Browse photos…` (filter `Videos (*.mp4 *.mov *.m4v *.avi *.mkv);;All files (*)`; on Linux, check case-folded extension at import since the filesystem is case-sensitive); `ProjectWindow.import_videos()` calls `project.add_video` per path, catches errors with specific messages (see below), refreshes list/status.
- **Video tile:** shows poster prominently with a `🎬` badge; state label: `Video — processed when you Analyze` (pending) / `Video — ready` (mosaic built) / `Video — processing failed` (error). Shows a ✕ remove button on hover.
- **Error messages for video import failures** (specific, not generic "Import failed"):
  - Unsupported format / no decodable frames: "This video format couldn't be read. Try converting to MP4 (H.264)."
  - File unreadable / permissions: "Can't read this file — check that you have permission to access it."
  - No video track: "This file doesn't appear to contain video."
- Tooltip/guidance capture guidance: "Record a slow, steady 5–10 second video directly above the board in good light. The app will combine frames for a sharper image."
- Rebuild on Analyze when recipe stale; worker emits per-frame progress ("Building composite image from video — frame 12 of 40"); existing cancel button used.
- After worker completes mosaic step (before `classify_roles`), update the video tile's thumbnail to show the mosaic image immediately — don't wait for full analysis to complete.

### 6.4 CLI
```
suwmairka mosaic --video clip.mp4 [--out outputs/mosaic/<stem>] [--camera-profile P]
                 [--max-frames 40] [--max-side 2000] [--json]
```
Writes `OUTDIR/mosaic.png` + `mosaic.json`; records `lens_correction`; prints summary/warnings; errors exit 2. Mosaic output is already lens-corrected; `reconstruct` guard per §5.3 prevents double correction.

### 6.5 Validation, acceptance, and budgets
- Tests use synthetic frames (small resolution, 12–20 frames) with deterministic perspective jitter, noise, blur, brightness drift and a moving occluder; compare against a **registered/resampled single-frame baseline** to isolate interpolation smoothing; assert noise variance reduction on flat regions, occluder absent from median output (and document static occluder as known failure), downstream hole-center/diameter/outline stability vs single frame, homography accuracy <0.5 px on synthetic planar truth, byte-identical output across runs, deterministic sampling/meta, reference-included coverage (no black reference-only pixels), fallback to single best frame when >50% registration fails, profile applied once (mosaic metadata/profile hash), cancellation latency/exception, unknown `FRAME_COUNT`/short 1/2/3-frame boundaries, BGR/RGB color check, truncated/unreadable video rollback, CLI artifacts + double-correction guard.
- Project tests: `add_video` success/rollback, worker builds mosaics before classification with progress/save-on-cancel, recipe staleness when profile changes, `oriented_photo_path` invalidation after poster→mosaic, duplicate refresh, `_build_llm_inputs` preserves `preprocess.mosaic`, moved-project path roundtrip, video view end-to-end with existing outline/parts/export checks.
- Performance budgets (verified by benchmark, not assumed): 40×1080p frames ≤10 s, 40×12 MP downscaled to max_side 2000 ≤12 s, peak RSS increase <600 MB measured in subprocess; feature extraction config (`nfeatures=2000`, grayscale ≤960) chosen from probes; median ≤5 frames; test suite mosaic tests kept under ~15 s added using small frames. Record `elapsed_s`/RSS in test report.

---

## 7. Phase 3 — Evidence-Based Two-Sided Alignment

### 7.1 `stereo_align.py`
- Preserve existing `PlaneProject._alignment_bonus()` and `_choose_plan_alignment()` numeric behavior for current tests and fallback.
- New API — lean typed result:
```python
@dataclass
class AlignmentResult:
    mode: str               # best mode ("same", "flipx", "flipy", "rot180")
    auto_ok: bool           # True only when discriminative evidence is clear
    reason: str             # plain-English reason for display (not a code key)
    warnings: list[str]     # plain-English warnings for display
    # Internal detail; not exposed to UI layer:
    _margin: float          # best_score - runner_up_score (for tests)
    _scores: dict[str, float]  # per-mode total score (for tests)

def evaluate_plan_alignment(top_view, bottom_view, top_rgb, bottom_rgb,
                            local_w, local_h, *, all_top_views=None, all_bottom_views=None) -> AlignmentResult
```
- Evidence families (all four modes evaluated; scores 0..1 per mode):
  1. **Solder-mask overlap** (existing IoU logic) — weak prior; symmetric-invariant; weight `0.30`
  2. **Outline/concavity** IoU + asymmetric vertex matching — weight `0.15`; contribution only from discriminative gap ≥ `FAMILY_GAP_MIN = 0.05`
  3. **Mounting holes** matching via `scipy.optimize.linear_sum_assignment`; tolerance `max(1.5 mm, 1.25 × median diameter)`; weight `0.30`; requires ≥2 matched pairs with uniqueness gap ≥ `FAMILY_GAP_MIN`
  4. **Parts/connectors** label-aware IoU; weight `0.25`; strong only for distinct matching labels
- **Aggregation:** total score = weighted sum; gap = `best_score − runner_up_score`. Named constants (initial calibrated values, to be tuned by alignment test suite): `AUTO_MARGIN = 0.10` (min total gap for auto_ok), `FAMILY_GAP_MIN = 0.05` (min per-family gap to count as discriminative), `MASK_WEIGHT = 0.30`, `OUTLINE_WEIGHT = 0.15`, `HOLES_WEIGHT = 0.30`, `FEATURES_WEIGHT = 0.25`.
- **`auto_ok = True`** requires: gap ≥ `AUTO_MARGIN` **AND** at least one asymmetric family (outline gap ≥ `FAMILY_GAP_MIN`, ≥2 unique hole pairs, or labelled feature match) supports the same mode. Mask alone never qualifies.
- **`reason` field** (plain English, used directly in UI — no code strings): `"Detected: mirror left-right"` / `"Detected: mirror top-bottom (uncertain — check the outline overlay)"` / `"Manual: no flip"` / `"Alignment uncertain — check the preview"` / `"Not enough information to detect alignment automatically"`.
- Fallback: when `not auto_ok`, use result of existing `_choose_plan_alignment` as mode; `reason = "Alignment uncertain — check the preview"`.
- Symmetric board warning: `warnings = ["Top and bottom views look similar — check that they're correctly aligned"]`; 90° mismatch: `warnings = ["The top and bottom views may be rotated 90° — try rotating one view"]`.

### 7.2 Project policy, migration, and override
- `from_dict` migration: views with existing `plan_alignment` but no `plan_alignment_source` get `plan_alignment_source="legacy"`. `_fuse_plan_outlines` never overwrites `"user"` or `"legacy"` modes; for `"auto"`/missing source on newly processed projects, evaluate and write mode + `metrics.alignment`; if `not auto_ok`, keep best/current default deterministically and emit guidance `alignment_check` ("Top/bottom alignment uncertain — verify in Outline") instead of asserting confidence. Legacy projects remain byte-stable in alignment/holes/cutouts until user explicitly selects Auto (or reassigns/changes alignment). Test old project JSON fixture.
- `PlaneProject.set_plan_alignment(mode: str, *, source="user")`:
  - validate mode; atomic across top+bottom views. **Before changing mode**, derive the canonical top polygon from the existing top view (or transform current bottom outline using the old mode) so manual outline edits are preserved; do not call `_sync_shared_outline` after mutation. Then update `plan_alignment`/`plan_alignment_source` on valid plan views, re-run `_sync_plan_outline_to_all` with the new mode (it must preserve `plan_alignment_source`), `_merge_plan_holes(mode, top_exists)`, `_sync_plan_outline_to_all`/hole mapping, `project_cutouts()`, `compute_guidance()`, save. `outline_source` (including `manual_edit`) preserved. Handle top-only/bottom-only/no plan views gracefully; tests cover manual outline + override, connector/hole/cutout positions after mode change, and one-plan-view disabled case.
  - `clear_plan_alignment_override()` sets source auto and re-evaluates (available from Auto choice).
- `_fuse_plan_outlines` manual-edit early return: alignment metrics/guidance still recorded/locked properly (for legacy/user keep stored alignment; don't invent metrics; `compute_guidance()` called after flow as today).
- Existing `plan_alignment()` reader stays; ignore `legacy`/`user` distinction at read sites; top/bottom mode atomicity tested.

### 7.3 UI
- **Outline step** right panel, below the "Board size" card: add a "Top/bottom alignment" card. Visible/enabled only when both top and bottom plan views have processed images; disabled with hint "Analyze top and bottom photos first to enable alignment."
- **Combo options** (plain language, no axis jargon):
  - `Auto-detect` (replaces `Auto`)
  - `No flip` (replaces `Same`)
  - `Mirror left-right` (replaces `Flip X`)
  - `Mirror top-bottom` (replaces `Flip Y`)
  - `Rotate 180°` (unchanged)
- **Status label** uses the `AlignmentResult.reason` field directly — plain English, not code strings. Examples: `"Detected: mirror left-right"`, `"Alignment uncertain — check the preview"`.
- **When `not auto_ok`:** show an overlay thumbnail of the top outline projected onto the bottom outline (small, in the card) so the user can visually verify. Label: "Does this look right?" with a link "No — try a different option".
- **After change:** brief inline status `"Alignment updated"` (no modal); change is undo-able via Ctrl+Z (uses existing `_begin_external_edit`/snapshot). Show warnings from `AlignmentResult.warnings` below the status.
- Accessible names: combo = "Top/bottom alignment method"; status label = "Alignment status".
- Offscreen Qt tests cover enable/disable, override persists across re-analysis, undo, refresh.

### 7.4 Validation
- Synthetic pairs: labelled connectors asymmetric → correct mode + high confidence; rectangular board + 4 asymmetric holes → holes evidence selects mode, mask alone symmetric; symmetric board with noise/translation/lighting variation → `auto_ok=False` and deterministic safe fallback (no false high confidence); symmetric hole grid → no uniqueness gap; unlabeled connector boxes do not trigger high confidence; 90° mismatch warning; legacy project fixture unchanged; user override persists across `_fuse_plan_outlines`/worker re-analysis, updates transformed holes/outline/cutouts; existing `_alignment_bonus`/`_choose_plan_alignment` tests unchanged; only-one-plan-view behavior.

### 7.5 Deferred: calibration-mat metric validation (separate diagnostic PR)
Not required for Phase 3 and removed from PR5. See §9 risk table row "Mat validation unsound" for the corrected-math requirements that any future implementation must meet. This can be exposed as an opt-in CLI diagnostic later; no geometry is modified automatically from it.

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
| Video registration failures / poor quality | Sharpness × quad_fill reference scoring, limited SIFT config, ≤5-frame median via uint8 partition tiled + cancel, reference always included, gain normalized in linear light, explicit fallback to sharpest registered frame, budgets measured |
| Motion blur/rolling shutter/compression | Sharpness weighting/rejection, fallback, no metric guarantee for moving/rolling shutter; documented limitation |
| Feature-poor/parallax/registration drift | Board quad fill used for reference scoring; direct SIFT+MAGSAC registration with strict validation; if >50% fail emit warning and fall back to best registered frame; no chain-pass (would compound drift); user instructed to re-shoot |
| False high alignment confidence on symmetric boards | Discriminative-gap evidence only, mask can't qualify alone, hole uniqueness/labeled features/concave outline, symmetric/adversarial tests, legacy pinned, warnings, user override/undo |
| Manual outline corruption on alignment override | Canonical polygon captured before mode mutation; tests for manual outline + override |
| Mat validation unsound | Deferred with explicit corrected-math requirements; not in geometry path |
| UI/worker regressions | Offscreen Qt tests (dialog, video import, alignment override, undo), save-after-each-mosaic, cancellation tests, full 266-test regression suite |

---

## 10. Delivery Plan (PR-sized, independently shippable)

Each PR touches at most one new module plus its tests, and at most two existing files. This keeps each PR implementable in a single context window by a less capable model.

1. **PR1a — Camera profile core** (`camera_profile.py` only). `CameraProfile` dataclass, `to_dict/from_dict`, `save/load`, profile store directory (platform-correct, aligned with existing `paths.py`), validation, `read_camera_exif`, `SourceImageInfo` dataclass, shared utilities (`frame_sharpness`, `OperationCancelledError`, `ProgressCallback`, `_HOMOGRAPHY_METHOD` guard), isotropic undistort + valid-mask crop, forward/inverse point maps, LRU map cache. Tests: profile JSON roundtrip, forward/inverse map round-trip (error ≤2.4e-4 px), crop area gate, wrong aspect/orientation rejection, EXIF fingerprint matching, circle roundness, platform-store-path correctness. No pipeline integration yet. Acceptance: all new tests pass; no existing tests broken.

2. **PR1b — Calibration** (`calibrate_camera.py` + `cli.py` `calibrate` command + `synth.py` helpers). ChArUco spec, `write_printable_target` (DPI test), frame selection, `calibrateCamera`, quality gates, `calibrate_from_frames`, `calibrate_from_video` (wrapper), `CalibrationResult`. CLI `calibrate --video FILE --name NAME [--frames DIR] [--json]`. Tests: synthetic frames recover intrinsics ±3%, profile roundtrip, rejection gates (blur/dark/few/central-only), cancellation, DPI test on saved PNG. Acceptance: synthetic calibration within tolerance gates; DPI test passes on all platforms.

3. **PR2a — Pipeline and CLI integration** (`pipeline.py` + `cli.py` additions only). `reconstruct(..., camera_profile=None, lens_correction_info=None)`; `PIPELINE_VERSION 0.3.0`; `guide --camera-profile`; double-correction guard. `SourceImageInfo` threading through reconstruct. Tests: no-profile bit-identical regression (all 266 existing pass); with profile: raw+corrected corners in report; measurement coordinate transform; guide endpoint round-trip; double-correction guard exit 2.

4. **PR2b — Prepared source + project lens integration** (`plane_project.py` + `analysis_worker.py` + `project_window.py` + `calibration_dialog.py`). `prepare_source_image` returning `SourceImageInfo`; all geometry consumers switched (process_view plan/side, side helpers); `classify_roles` and `oriented_photo_path` stay on raw image; profile resolution/embedding; Photos step lens controls (compact status, `Manage profiles…` link, per-view disclosure); `CalibrationDialog` step-by-step flow; `CalibrateWorker`; `preprocess` merge fix in `_build_llm_inputs`. Tests: prepared source consumers consistency (plan/side/previews/guides), nonzero crop offset + flip/rot overlays, cache invalidation, `preprocess` merge, embedded profile after store deletion, offscreen dialog (mocked worker). Acceptance: existing 266 tests + new tests green.

5. **PR3a — Video mosaic core** (`video_mosaic.py` + `synth.py` helpers + `cli.py` `mosaic` command). `mosaic_from_frames`, `mosaic_from_video` (wrapper), `MosaicResult`, full pipeline: decode/sample, lens correction, reference selection, SIFT registration, exposure normalization, median accumulation, atomic write. CLI `mosaic`. Tests: synthetic 12-frame sequence — noise reduction, determinism (byte-identical twice), occluder absent from median, reference coverage, fallback to single frame, cancellation, `OperationCancelledError` propagation, `CAP_FFMPEG` backend path (mocked), unknown frame count, 1/2/3 frame edge cases, double-correction guard. Budget: mosaic tests ≤15 s added.

6. **PR3b — Project/worker/UI video import** (`plane_project.py` + `analysis_worker.py` + `project_window.py`). `add_video` (atomic copy to project dir, rollback, undo), `ensure_mosaic`, worker mosaic-before-classify + save/progress/cancel, recipe staleness/rebuild, video tile UI (badge, error messages), mosaic thumbnail update after worker mosaic step. Tests: `add_video` success/rollback/undo, worker order (mosaic before classify), save-on-cancel, recipe staleness triggers rebuild, moved-project path round-trip, video tile state transitions, specific import error messages.

7. **PR4 — Alignment evidence + override** (`stereo_align.py` + `plane_project.py` + `project_window.py`). `evaluate_plan_alignment` with discriminative-gap evidence, `AlignmentResult` (plain-English `reason`, `warnings`), named constants, policy/migration, `set_plan_alignment`, alignment UI card (plain-language combo labels, overlay thumbnail, undo). Tests: asymmetric connectors → correct mode; symmetric board → `auto_ok=False`; legacy fixture unchanged; manual outline + override; undo; 90° mismatch warning; existing `test_plan_alignment.py` untouched.

8. **Deferred PR5 (optional) — Calibration-mat diagnostic** per §7.5, after real-print validation.

### Overall verification
- `QT_QPA_PLATFORM=offscreen .venv/bin/pytest -q` (Linux/macOS: env var prefix; Windows PowerShell: `$env:QT_QPA_PLATFORM='offscreen'; python -m pytest -q`) — existing 266 tests + new tests green.
- Synthetic photogrammetry tests record measured improvements (distortion correction ratios, calibration recovery, mosaic quality/timing/RSS); numbers included in PR notes.
- Manual smoke on hardware when available (phone calibration video + PCB video); synthetic tests are the CI acceptance gate.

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

---

## 12. Second-Round Review Findings and Disposition (KISS/DRY, Portability, UI/UX)

Three further reviewers challenged this plan from new angles. Findings and how each was addressed:

### 12.1 KISS and DRY (simplicity, code reuse, actionability)

| # | Finding | Severity | Disposition |
|---|---|---|---|
| K1 | `prepare_source_image` returned an untyped `dict` with ≥10 keys; every consumer would access it inconsistently | High | **Fixed §3.2:** replaced with typed `SourceImageInfo` dataclass with defined defaults; field types documented |
| K2 | `classify_roles` and `oriented_photo_path` listed as consumers of `prepare_source_image` — paying full undistortion cost for tasks that don't need geometry accuracy | High | **Fixed §3.2:** both stay on raw image; only geometry consumers (`process_view`, side helpers) use prepared source; explicitly noted |
| K3 | `K_t = scale(K, s)` — `s` never defined; ambiguous when width and height ratios differ | High | **Fixed §5.1:** `s = (w/cal_w + h/cal_h) / 2`; only valid when both ratios agree within 1%, else `applied=False` |
| K4 | `CharucoBoard(size=(7,5), ...)` keyword argument — does not exist in OpenCV 5.1.0 | High | **Fixed §5.2:** changed to positional `cv2.aruco.CharucoBoard((7, 5), 0.030, 0.022, dictionary)` |
| K5 | Two separate cancellation exceptions (`CalibrationCancelled`, `MosaicCancelled`) | Medium | **Fixed §5.1:** single `OperationCancelledError` shared from `camera_profile.py`; both calibration and mosaic raise/propagate it |
| K6 | `frame_sharpness` (Laplacian variance) duplicated in `calibrate_camera.py` and `video_mosaic.py` | Medium | **Fixed §5.1:** `frame_sharpness()` defined once in `camera_profile.py`, imported by both |
| K7 | `ProgressCallback` type inconsistency across modules | Medium | **Fixed §5.1:** `ProgressCallback = Callable[[int, int, str], None]` defined once in `camera_profile.py` |
| K8 | `PREPARE_VERSION` in LRU cache key — in-memory cache never survives a restart; constant adds nothing | Low | **Fixed §3.2:** removed `PREPARE_VERSION` from cache key |
| K9 | Chain-pass registration fallback (register failed frames to nearest accepted, compose H) — not needed for short steady video, compounds drift risk | High | **Fixed §6.1:** chain-pass removed; if >50% fail, emit warning and fall back to sharpest registered frame; user is told to re-shoot |
| K10 | `conf: Any` field on `MosaicResult` — internal detail with no typed contract | Low | **Fixed §6.1:** removed `conf`; diagnostic data under `meta.diagnostics` |
| K11 | Excessive mosaic metadata — all fields in top-level `meta`; most are diagnostic noise | Medium | **Fixed §6.1:** minimal top-level meta (version, frames_used, method, warnings, lens_correction, recipe); diagnostic fields under `meta.diagnostics` |
| K12 | Reference selection had 7 multi-criterion scoring formula; unclear precedence | Medium | **Fixed §6.1:** explicit formula `score = frame_sharpness(gray) × quad_fill_ratio`; simple and reproducible |
| K13 | `AlignmentResult` exposed untyped `scores: dict[str, dict[str, float]]` and `evidence: dict[str, Any]` to UI consumers | Medium | **Fixed §7.1:** public fields are `mode`, `auto_ok`, `reason` (plain English), `warnings` (plain English); internal `_margin`/`_scores` for tests only |
| K14 | `AUTO_MARGIN` and `FAMILY_GAP_MIN` had no initial values — unimplementable | High | **Fixed §7.1:** `AUTO_MARGIN = 0.10`, `FAMILY_GAP_MIN = 0.05`, all weights given |
| K15 | §7.5 deferred section was 300+ words for a feature not being built | Low | **Fixed §7.5:** compressed to 3 sentences |
| K16 | PR slices too large (PR1 touched 5 files; PR3 touched 4 files) | High | **Fixed §10:** split into 8 smaller PRs, each touching ≤1 new module + ≤2 existing files |
| K17 | `mosaic_from_video` and `calibrate_from_video` risked duplicating algorithm in two implementations | High | **Fixed §5.2, §6.1:** both are explicitly specified as thin wrappers calling the `_from_frames` variant |
| K18 | No before/after project JSON example; implementers would guess field names | Medium | **Fixed §4.1:** concrete before/after JSON example added |
| K19 | Coordinate frame terminology scattered across 4 sections | Medium | **Fixed §3.1:** added coordinate frame reference table at the top of §3 |
| K20 | `_build_llm_inputs` wholesale `preprocess` overwrite noted as a hazard but no fix given | High | **Fixed §4.2:** explicit fix: `v.setdefault("preprocess", {}).update({"camera": cam_info})` |

### 12.2 Cross-Platform Portability (macOS / Linux / Windows)

| # | Finding | Severity | Disposition |
|---|---|---|---|
| P1 | New path fields (`video`, `poster_image`, `mosaic_image`) not in `from_dict()` `path_keys` — projects can't be reopened on any platform | Critical | **Fixed §4.2:** explicitly required to be added to `path_keys` |
| P2 | Atomic write: temp file location unspecified; `tempfile.gettempdir()` fails with cross-device rename on Windows | Critical | **Fixed §6.1, §6.2:** mandated `path.with_name(path.name + ".tmp")` (same directory); `os.replace` with `PermissionError` retry |
| P3 | `%APPDATA%` used as a pathlib string — creates a literal `%APPDATA%` directory on Windows | High | **Fixed §4.1:** mandated `Path(os.environ["APPDATA"])` expansion; profile store aligned with existing `paths.py` `QStandardPaths` |
| P4 | `CAP_PROP_ORIENTATION_AUTO/META` returns `-1.0` (unsupported) on GStreamer/DirectShow — silent wrong orientation | High | **Fixed §6.1:** explicit check: if returned value < 0, skip silently; no mandatory fallback assumed |
| P5 | No explicit `cv2.CAP_FFMPEG` backend — GStreamer/DirectShow on Linux/Windows may silently drop `.mov`/`.mkv` | High | **Fixed §5.2, §6.1:** all `VideoCapture` calls use `VideoCapture(path, cv2.CAP_FFMPEG)` |
| P6 | `NamedTemporaryFile(delete=True)` + `VideoCapture(tmp.name)` raises `PermissionError` on Windows | High | **Fixed §6.2:** explicit instruction: never use `NamedTemporaryFile`; copy to project directory first |
| P7 | JSON files use text-mode write — CRLF on Windows breaks cross-platform content hashing | Medium | **Fixed §4.1:** mandated `newline="\n"` in all `write_text` calls for JSON files; applies to camera profiles and mosaic.json |
| P8 | `np.random.seed()` deprecated in NumPy 2.x; mutates global state across threads | Medium | **Fixed §6.1:** use `np.random.default_rng(42)` thread-local |
| P9 | `USAC_MAGSAC` may be absent in non-standard OpenCV builds | Low | **Fixed §5.1:** `_HOMOGRAPHY_METHOD = cv2.USAC_MAGSAC if hasattr(cv2, "USAC_MAGSAC") else cv2.RANSAC` guard |
| P10 | Linux case-sensitive filesystem: `.m4v` filter won't match `.M4V` files | Low | **Fixed §6.3:** note to check case-folded extension at import on Linux |
| P11 | No `set(CAP_PROP_POS_FRAMES, ...)` seek — accuracy varies by backend | Medium | **Fixed §6.1:** mandated sequential `grab()/retrieve()` only, no frame-index seek |
| P12 | XDG config vs data dir: plan used `$XDG_CONFIG_HOME` for persistent user data (should be `XDG_DATA_HOME`) | Low | **Fixed §4.1:** changed to `XDG_DATA_HOME` (`~/.local/share`) for Linux |
| P13 | Windows CI test execution for `QT_QPA_PLATFORM=offscreen` not specified | Low | **Fixed §10:** PowerShell equivalent added to overall verification |
| P14 | `write_printable_target` must not use `__file__`-relative paths in packaged builds | Medium | **Fixed §5.2:** explicitly noted: target always generated dynamically; no static asset path accessed |

### 12.3 UI/UX — Anti-patterns, Labels, Controls

| # | Finding | Severity | Disposition |
|---|---|---|---|
| U1 | `video_needs_profile`, `mosaic_failed`, `mosaic_low_registration` — raw code strings in guidance; would ship verbatim to users | Critical | **Fixed §5.4:** all guidance strings specified as plain English |
| U2 | Alignment combo: `Same`/`Flip X`/`Flip Y` are axis-math labels; ambiguous even to engineers | High | **Fixed §7.3:** changed to `No flip` / `Mirror left-right` / `Mirror top-bottom` / `Rotate 180°` |
| U3 | Status `Auto · flipx · high confidence` — code identifier + ML jargon | High | **Fixed §7.1, §7.3:** `AlignmentResult.reason` is plain English; status label uses it directly |
| U4 | `Matched iPhone 14 · RMS 0.38 px` — "RMS px" is meaningless to the user | Medium | **Fixed §5.4:** status shows `Lens correction: [iPhone 14 ▼]`; RMS only in expert Details section |
| U5 | `Profile not applied: 4:3 photo vs 16:9 video profile` — internal mechanism exposed | Medium | **Fixed §5.4:** changed to `"Lens profile skipped — made from a different camera mode or resolution"` |
| U6 | `No profile` status — curt null state | Low | **Fixed §5.4:** changed to `"No correction"` |
| U7 | `Auto (match camera)` combo option — "match camera" is vague | Low | **Fixed §5.4:** changed to `Auto-detect` |
| U8 | `Inherit project` per-view combo — programmer inheritance model in UI | Medium | **Fixed §5.4:** per-view override hidden behind disclosure triangle; label changed to `Use project setting` |
| U9 | `Calibrate camera…` button in primary Photos step — wrong location for one-time expert task | High | **Fixed §5.4:** moved to `Manage profiles…` link; contextual prompt in guidance checklist instead |
| U10 | `video · still built on Analyze` — "still" reads as adverb; "Analyze" as noun is opaque | High | **Fixed §6.3:** changed to `Video — processed when you Analyze`; state badges `🎬 Video — ready` / `Video — processing failed` |
| U11 | CalibrationDialog described as a form, not a flow | High | **Fixed §5.4:** respecified as 7-step wizard with explicit step labels, pass/fail result, and named actions (Save / Save anyway / Try again) |
| U12 | Guidance entries said "Show mosaic status via compute_guidance (code_key)" — no user text specified | Critical | **Fixed §5.4:** all four guidance states have explicit user-facing text |
| U13 | No undo for video import; no visible remove button | Medium | **Fixed §6.2, §6.3:** video import added to undo stack; ✕ remove button on hover |
| U14 | Alignment card shows confidence score but no visual overlay — user can't verify without diagram | High | **Fixed §7.3:** overlay thumbnail added; when `not auto_ok`, "Does this look right?" prompt shown |
| U15 | Video import error messages unspecified ("catches errors") | High | **Fixed §6.3:** three specific error messages defined for unsupported format, permissions, no video track |
| U16 | `Add and analyze both top and bottom views to align` — "views" is app-internal | Low | **Fixed §7.3:** changed to `"Analyze top and bottom photos first to enable alignment."` |
| U17 | Calibration progress bar unspecified | Medium | **Fixed §5.4:** four step labels specified: "Finding calibration board…" → "Selecting best frames…" → "Computing lens model…" → "Checking result quality…" |
| U18 | No mosaic thumbnail update until full analysis complete | Medium | **Fixed §6.3:** worker updates video tile thumbnail after mosaic step, before classify_roles |
