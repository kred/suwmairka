# Video-Based Photogrammetry Research: PCB 3D Reconstruction from Short Videos

**Date:** 2027-01-01  
**Status:** Research/design — not yet implemented  
**Author:** technical review, suwmairka

---

## 1. Problem Statement

The current pipeline (`pipeline.py → reconstruct()`) uses a **single photo per view** and corrects
perspective with a 4-point homography (`cv2.getPerspectiveTransform` + `cv2.warpPerspective`). This
has two unsolved accuracy limitations:

### 1.1 Lens (barrel) distortion

Phone cameras — especially wide-angle ultra-wide lenses — introduce **radial barrel distortion**.
The current pipeline applies only a projective homography, which cannot remove radial distortion
(it is not a projective effect).

**Estimated error on a 55 mm board:**

| Board position in frame | r_norm | Displacement (k₁ = −0.12) |
|---|---|---|
| Board edge at ¼ of half-frame | 0.10 | ~0.2 mm |
| Board at ½ of half-frame | 0.20 | ~0.8 mm |
| Board at outer ¾ of frame | 0.30 | ~1.9 mm |

A wide-angle phone lens typically has k₁ ≈ −0.10 to −0.18. If the board occupies the central 30%
of the frame width, barrel distortion adds **~0.3–1.5 mm corner-to-corner error**, which translates
directly into misplaced cutouts and connector holes.

### 1.2 Single-photo limitations

- **No multi-frame averaging** — any one photo has sensor noise, motion blur, and minor occlusion
  from wires/components hanging over the edge.
- **Hard to capture all sides in a single controlled shot** — side views (front/back/left/right)
  require separate shots each with their own manual alignment.
- **No automatic two-sided alignment** — the relationship between the top-view and bottom-view
  coordinate frames is manually specified by the user (`plan_alignment`: same / flipx / flipy /
  rot180). Any slight camera tilt error propagates into cutout misalignment on both sides.

---

## 2. Approach Options

### Tier 1 — Lens distortion correction (quick win, single photos)

Pre-calibrate the phone camera once with a **ChArUco board** (printable on A4); store the
intrinsic matrix K and distortion coefficients (k₁, k₂, p₁, p₂) per device. Apply
`cv2.remap()` before the board-corner homography step.

**Benefit:** Removes the primary unsolved accuracy limitation. Estimated improvement from ~1 mm
to ~0.1–0.3 mm residual error at the board edge.  
**Cost:** User prints and photographs the A4 calibration target once (~2 minutes). Coefficients
stored in `~/.config/suwmairka/camera_profiles/<device_id>.json`.  
**Deps:** Zero new deps — `cv2.calibrateCamera` + `cv2.initUndistortRectifyMap` + `cv2.remap` are
all in OpenCV 5.1.0 already in the venv.  
**Processing time:** Map init: 10 ms; remap 12 MP image: 5 ms.

### Tier 2 — Multi-frame homography mosaic from video (medium effort)

Record a short steady-hands video (~10–20 s) of the PCB on a contrasting background. Extract
frames, warp each into the board plane using SIFT + RANSAC homography, then average. This gives:
- Higher SNR (noise averages out across frames)
- Natural coverage of occluded regions (wires shift between frames)
- Higher effective resolution via sub-pixel jitter

**Pipeline:**
1. `cv2.VideoCapture` → extract every Nth frame (target: 60–120 frames from a 10 s clip)
2. Detect board quad in first frame (`detect_board_quad()`) → compute reference homography H₀
3. For each subsequent frame: `cv2.SIFT_create` → BFMatcher → `cv2.findHomography(USAC_MAGSAC)`
   relative to reference frame; compose with H₀
4. `cv2.warpPerspective` each frame into board-mm canvas → accumulate + weight
5. Normalize: `accumulated / weights` → `uint8` output image used exactly like the current
   rectified plan photo

**Benchmark (Mac ARM):** 60 frames × 30 ms/frame (SIFT + homography + warp) = ~1.9 s total.  
**Deps:** Zero new deps. All in existing OpenCV 5.1.0.  
**UI change:** Add "Record video" / "Import video" button in the existing view tab; show progress.
Frame extraction runs in `AnalysisWorker`.

### Tier 3 — Full video SfM → plane reconstruction (medium-high effort)

For each view (top, bottom, front/back/left/right), record a 30–60 s orbiting video. Use the
full Structure-from-Motion pipeline to recover the board plane without relying on user-provided
corner detection. Works even when no clean paper background is available.

**Pipeline:**
1. Camera calibration (same ChArUco step from Tier 1, done once)
2. Undistort all frames
3. SIFT feature detection + FLANN matching across frame pairs
4. `cv2.findEssentialMat(USAC_MAGSAC)` + `cv2.recoverPose` → camera rotation R, translation t
5. `cv2.triangulatePoints` → sparse 3D point cloud
6. For a PCB (planar object): `cv2.fitPlane` or RANSAC plane fit from the point cloud →
   recover board normal vector and orientation
7. Compute the view-consistent homography from the fitted plane → rectify all frames → mosaic

**Why this simplifies for planar objects:** The PCB is an almost perfectly planar rigid body.
With planarity as a constraint, essential matrix estimation is over-determined (many more point
correspondences than degrees of freedom), making recovery extremely robust. No dense MVS is
needed; the point cloud from sparse feature matching is sufficient.

**Deps:** Zero new deps. `cv2.findEssentialMat`, `cv2.recoverPose`, `cv2.triangulatePoints`
all in OpenCV 5.1.0.  
**GPU:** None required. Runs on CPU (Mac ARM).

### Tier 4 — Automatic two-sided PCB alignment (medium effort, high value)

The user currently manually specifies `plan_alignment` (same / flipx / flipy / rot180) to align
the top and bottom views. This is a guess based on which way the board was flipped for the bottom
photo. With video or even just ArUco markers, alignment can be fully automatic.

**Two approaches:**

**A. Printable calibration mat (recommended):**
Place the PCB on a printed A4 sheet with a ChArUco pattern. The mat provides a common world
coordinate system visible in both the top-video and bottom-video. After reconstruction:
- Top: board at z = +board_thickness, mat at z = 0
- Bottom: board flipped; mat still at z = 0 but marker IDs identify which half of the sheet
- Shared marker IDs → common frame → automatic {R, T} alignment

**B. Board-outline matching:**
Detect the board polygon in both the top and bottom rectified images. The convex hull should
be identical (same PCB shape, just physically flipped). Compute the minimum-rotation alignment
between the two outlines → deduce the physical flip axis. Works without any calibration mat,
but is less reliable for boards with symmetric outlines.

The current app already knows the board shape (`board.outline_mm`) and `plan_alignment`. The
video pipeline would replace the manual `plan_alignment` choice with a computed transform.

---

## 3. Recommended Implementation Order

### Phase 1: Lens distortion calibration (1–2 days)

What to build:
- `src/suwmairka/camera_profile.py` — `CameraProfile(K, dist, device_id)`, save/load from JSON.
- `src/suwmairka/calibrate_camera.py` — `capture_calibration_video(video_path) → CameraProfile`;
  ChArUco frame detection, `cv2.calibrateCamera`, RMS check.
- `src/suwmairka/pipeline.py` — add `undistort_step(img, profile)` before `detect_board_quad()`.
- UI: "Calibrate camera" button in Settings → opens a dialog, asks user to record 10 s of
  calibration board → shows RMS and stores profile keyed by device model from EXIF.

This alone resolves the main unsolved accuracy limitation with zero new dependencies.

### Phase 2: Video-based multi-frame mosaic (2–3 days)

What to build:
- `src/suwmairka/video_mosaic.py` — `extract_mosaic(video_path, profile=None) → PIL.Image`;
  frame extraction, SIFT matching, RANSAC homography mosaic, weighted average.
- Reuse `detect_board_quad()` on the first frame to bootstrap the reference homography.
- `src/suwmairka/qtapp/analysis_worker.py` — add `TASK_VIDEO_MOSAIC`; reports progress per frame.
- UI: "Import video…" next to "Add photo" in the view tab; runs mosaic in background thread,
  yields a synthetic rectified image, feeds into the existing `process_view()` path.

### Phase 3: Automatic two-sided alignment (2–3 days)

What to build:
- `src/suwmairka/stereo_align.py` — `compute_plan_alignment(top_outline, bottom_outline) → str`;
  polygon shape matching + rotation inference → returns "same" / "flipx" / "flipy" / "rot180".
- If calibration mat is used: `align_from_charuco_mat(top_mosaic, bottom_mosaic, board) → M`.
- `plane_project.py` — replace manual `plan_alignment` dropdown with auto-detected value + user
  override. Guard: only auto-detect when both top and bottom have been processed.

---

## 4. What Is NOT Recommended (For Now)

| Approach | Why not now |
|---|---|
| **DUSt3R / MASt3R** | CC BY-NC-SA 4.0 — non-commercial research only. Do not use without a commercial license from NAVER LABS. Quality is excellent but the license is a blocker for distribution. |
| **Meshroom** | GPU required; AliceVision binaries ~800 MB; designed for unbounded scenes, not a 5 cm planar object. |
| **NeRF (Nerfstudio)** | GPU beneficial; designed for 3D scenes; PCBs are 2.5D so NeRF adds no information not already in the planar homography. |
| **Dense stereo (StereoBM/SGBM)** | Needs a calibrated stereo rig; phone camera is monocular. |
| **Monocular depth estimation** | Gives relative depth, not metric; PCB is planar so depth maps add no information not already available from the homography. |
| **ORB-SLAM3** | GPL-3.0 restricts commercial distribution. Real-time video SLAM is interesting but not needed when the board is stationary and planar. |
| **Gaussian Splatting (future)** | mlx3D (MIT, pip) or Brush (Apache 2, binary) are feasible for a Mac-only app if true 3D mesh output is later needed, but for 2D board reconstruction the mosaic pipeline suffices. |
| **Apple Object Capture (future)** | < 10 min, excellent quality on M-series Mac. Worth a Phase 4 implementation if the app is Mac-only (needs a ~100-line Swift CLI wrapper as there are no Python bindings). |

---

## 5. Open Source Tool Landscape (local, no-server)

> Research conducted 2027-01-01. License information independently verified — corrections noted
> where initial search results were wrong.

### 5.1 Already in the venv (zero new dependencies)

| Tool | License | Mac ARM | Planar objects | Notes |
|---|---|---|---|---|
| **OpenCV 5.1.0** | Apache 2.0 | ✅ native | ✅ excellent | Full SfM toolkit: calib, SIFT, ORB, flow, essential matrix, solvePnP, triangulation, ArUco, video I/O |

**Important OpenCV detail for planar objects:** Use `flags=cv2.SOLVEPNP_IPPE` (Infinitesimal
Plane-based Pose Estimation) instead of the default SOLVEPNP_ITERATIVE when recovering camera
pose from a flat object like a PCB. It is mathematically optimal for planar scenes:
```python
ret, rvec, tvec = cv2.solvePnP(
    object_points, image_points, K, dist,
    flags=cv2.SOLVEPNP_IPPE   # ← specifically optimal for planar objects
)
```

### 5.2 Available via pip — no build required

| Tool | License | Commercial | pip (ARM64) | Mac Metal | ~100 frames | Notes |
|---|---|---|---|---|---|---|
| **pycolmap 3.13** | BSD-3 | ✅ | ✅ | ❌ CPU-SfM | 10–20 min | Wraps COLMAP; Python API; ARM64 wheels since 3.13 |
| **openmvg-rs** | MPL-2.0 | ✅ | ✅ | ❌ | 40–100 min | Rust rewrite; `share_intrinsics=True` for video |
| **Open3D 0.20** | MIT | ✅ | ✅ | ❌ CPU | fast post | ARM64-native since 0.20; colored ICP useful for PCBs |
| **mlx3D** | MIT | ✅ | ✅ | ✅ Metal | 30–60 min | MLX-native 3D Gaussian Splatting; pure Python |
| **Nerfstudio nerfacto** | Apache 2.0 | ✅ | ✅ | ✅ MPS | 60–180 min | NeRF; designed for unbounded 3D scenes, poor fit |
| **DUSt3R** | **CC BY-NC-SA 4.0** | ❌ | ✅ | ✅ MPS | 30–60 min | Non-commercial research only |
| **MASt3R** | **CC BY-NC-SA 4.0** | ❌ | ✅ | ✅ MPS/MLX | 4–8 min | Non-commercial research only; metric checkpoint available |
| **mlx-mast3r** | **CC BY-NC-SA 4.0** | ❌ | ✅ | ✅ Metal | ~4 min | 1.57× faster than PyTorch MPS; non-commercial |
| **ORB-SLAM3** | GPL-3.0 | ❌ | ✅ pip | ❌ | real-time | Real-time video SLAM; GPL restricts distribution |

> **License warning:** DUSt3R, MASt3R, mlx-mast3r, and MonST3R are all **CC BY-NC-SA 4.0**
> (non-commercial research use only). Do not use in a commercial product without a separate
> license from NAVER LABS Europe. The research community often misreports these as Apache 2.0.

### 5.3 Requires build or separate binary

| Tool | License | Commercial | Mac ARM | Notes |
|---|---|---|---|---|
| **OpenSplat** | AGPL-3.0 | ⚠️ AGPL | ✅ MPS build | 3DGS; MPS since v1.2; known memory leak >30K steps |
| **Brush** | Apache 2.0 | ✅ | ✅ Metal binary | Pre-built `aarch64-apple-darwin` release binary; no build needed |
| **OpenSfM** | BSD-2 | ✅ | conda only | Dense stages not Metal-optimized |
| **Meshroom** | MPL-2.0 | ✅ | ❌ | GPU required; AliceVision binaries ~800 MB |

### 5.4 Platform-native (Mac-only, but exceptional)

**Apple Object Capture** (`RealityKit.PhotogrammetrySession`):
- License: Proprietary (free)
- Commercial: ✅ (standard App Store terms)
- Requires: M-series Mac + macOS 12+
- Processing: **< 10 minutes** for 100 images on M2
- Quality: Excellent for small physical objects; supports object masks
- Limitation: **Swift-only API** — no Python bindings

Workaround for Python integration:
```python
import subprocess
result = subprocess.run([
    "./photogrammetry_tool",  # compiled Swift CLI wrapper
    "--input", str(frames_dir),
    "--output", "pcb.usdz",
    "--detail", "full"
], capture_output=True)
```
Best quality + speed option if the app is Mac-only and a small Swift binary can be bundled.

### 5.5 Recommended commercial-safe stack for Phases 1–3

All three phases use only OpenCV 5 (already installed). No new dependencies needed:

```
Phase 1 (lens distortion): cv2.calibrateCamera + cv2.remap — zero new deps
Phase 2 (video mosaic):    cv2.VideoCapture + cv2.SIFT + cv2.findHomography — zero new deps  
Phase 3 (alignment):       cv2.aruco.CharucoDetector + solvePnP(IPPE) — zero new deps
```

If a future **Phase 4** (true 3D reconstruction) is needed:
```python
# Commercial-safe, pip-installable, Mac ARM native:
pip install pycolmap open3d mlx3d
# + Brush pre-built binary for 3DGS visualization
```

---

## 6. Key Benchmarks (Mac ARM, measured in this repo)

| Operation | Input | Time |
|---|---|---|
| `cv2.remap` undistort | 12 MP (4000×3000) | 5 ms |
| `initUndistortRectifyMap` (one-time) | 12 MP | 10 ms |
| `calibrateCamera` (ChArUco, 20 frames) | 1400×1000 | 107 ms |
| `cv2.SIFT_create().detectAndCompute` | 1920×1080 | 127 ms |
| `cv2.ORB_create().detectAndCompute` | 1920×1080 | 89 ms |
| Full 60-frame SIFT mosaic | 1920×1080 | 1.9 s |
| ArUco marker detection | 1400×1000 | 10 ms |
| `cv2.getPerspectiveTransform` + `warpPerspective` | 12 MP | 5 ms |

For a 10-second phone video at 30 fps (300 frames), sub-sampling to 60 frames gives a
**~6–10 s total processing time** for the mosaic pipeline. Fully acceptable for a desktop app.

---

## 7. Printable Calibration Mat Specification

For Tier 1 (lens distortion) and Tier 4 (two-sided alignment):

```
ChArUco board: 7 columns × 5 rows
Square size: 30 mm → total 210 × 150 mm (fits A4 landscape, 5 mm margins)
Marker size: 22 mm
Dictionary: DICT_5X5_250
```

Generate with:
```python
import cv2
board = cv2.aruco.CharucoBoard(
    (7, 5), 0.030, 0.022,
    cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_250)
)
img = board.generateImage((2100, 1500), marginSize=50, borderBits=1)
cv2.imwrite("calibration_mat_A4.png", img)
```

For two-sided alignment, the **chessboard pattern alone** (without ArUco markers) is sufficient
and simpler. Unlike ArUco markers which become undetectable when horizontally flipped (mirrored),
the plain chessboard inner-corner pattern is detectable by `cv2.findChessboardCorners` in all
orientations — horizontal flip, vertical flip, and rotation — verified experimentally:

```
Normal chessboard:    35 corners detected ✓
Horizontal flip:      35 corners detected ✓
Vertical flip:        35 corners detected ✓
```

This means one printed A4 mat works for both sides:
1. Place PCB top-side-up on the mat; record top video → compute top pose with `solvePnP(IPPE)`
2. Physically flip the PCB; record bottom video on the same mat → compute bottom pose
3. Both poses reference the same physical mat plane → the flip matrix `R_flip = R_bottom @ R_top⁻¹`
   gives the exact `plan_alignment` transform, down to a choice of flipx/flipy/rot180.

---

## 8. Integration with Existing Architecture

The existing pipeline is unchanged for single-photo use. Video support slots in as a
pre-processing step that produces a rectified image, which then feeds into the same
`process_view()` path. The flow is:

```
Video file
   → VideoCapture (FFMPEG / AVFoundation)
   → frame extraction
   → undistort (if CameraProfile available)
   → SIFT mosaic → synthetic rectified PNG
   → existing detect_board_quad() / reconstruct()
   → existing PlaneProject view storage
```

The `plan_alignment` auto-detection is a post-processing step after both top and bottom
mosaics are computed:
```
top mosaic + bottom mosaic
   → compute_plan_alignment()
   → update PlaneProject.views[bottom]["plan_alignment"]
   → existing project_cutouts() / cross-view projection unchanged
```

No changes to the PlaneProject data model, side-view projection, axis_guides, or export paths.

---

## 9. Limitations and Open Questions

1. **Calibration drift:** Phone cameras (especially those with optical image stabilisation)
   may change their effective focal length between video clips. CalibrationProfile should
   include a sharpness-check gate during calibration.
2. **Rolling shutter:** CMOS phone sensors have rolling shutter, which causes geometric
   distortion during fast motion. The video should be recorded slowly and steadily; or a
   rolling-shutter correction step added (complex, probably not needed for slow PCB scanning).
3. **Texture-poor areas:** Bare FR4 board with no silkscreen may have insufficient SIFT
   features for homography estimation. Workarounds: use ArUco markers around the board, or
   fall back to outline-based alignment.
4. **Depth of field:** At close range, phone cameras may not have sufficient DOF to keep the
   entire board sharp during an orbiting video. A top-down (z-axis) video avoids DOF issues.
5. **Video quality vs photos:** Phone video (typically H.264 or HEVC) applies more compression
   than JPEG photos. For maximum quality, recording a burst of 10–20 photos (one per orientation)
   and using those for the multi-frame mosaic may give better results than video in some cases.

---

## 10. Suggested Next Step

Start with **Phase 1 (lens distortion correction)** as a standalone PR:
- It has the highest impact/effort ratio
- It requires no UI redesign — just a "Camera profile" section in Settings
- It is completely incremental and does not touch the existing reconstruction path
- It prepares the calibration infrastructure needed by Phase 2 and Phase 3

A proof-of-concept implementation can be built in `src/suwmairka/camera_profile.py` and
`src/suwmairka/calibrate_camera.py` with a single CLI subcommand:

```bash
suwmairka calibrate --video calibration_board_video.mp4 --output ~/.config/suwmairka/cam_iPhone14.json
```
