# Line-based perspective correction research

Independent research note on using detected parallel/perpendicular lines (as in darktable or Lightroom Upright) for PCB photo rectification. It is a design study, not an implemented pipeline feature.

## Findings

- **darktable** (`ashift` / *rotate and perspective*) runs embedded LSD on grayscale, classifies near-horizontal/near-vertical segments, rejects outliers with a pseudo-RANSAC over line intersections, and fits a constrained four-parameter camera model (rotation, horizontal/vertical lens shift, shear) with Nelder–Mead. Lens distortion is corrected separately first. See [`ashift.c`](https://github.com/darktable-org/darktable/blob/master/src/iop/ashift.c), [`ashift_lsd.c`](https://github.com/darktable-org/darktable/blob/master/src/iop/ashift_lsd.c), and the [module documentation](https://docs.darktable.org/usermanual/development/en/module-reference/processing-modules/rotate-perspective/).
- **Lightroom / Camera Raw Upright** uses automatic line/vanishing-point analysis for its automatic modes and user-drawn guides for Guided Upright; see Adobe's [Automatic Upright](https://helpx.adobe.com/lightroom-classic/desktop/help/upright-automatic-perspective-correction.html) and [Guided Upright](https://helpx.adobe.com/lightroom-classic/desktop/process-and-develop/guided-upright-perspective-correction.html) documentation and [Lee et al., CVPR 2012](https://research.adobe.com/publication/automatic-upright-adjustment-of-photographs/).
- **Line directions alone do not determine scale or translation.** Aligning two line families to the image axes leaves a four-degree-of-freedom affine gauge ambiguity (anisotropic X/Y scale and translation). Any solver must anchor scale/position with the board boundary, caliper width/height, or a constrained camera model.
- **OpenCV already provides the needed tools:** `cv2.createLineSegmentDetector` (LSD) and `cv2.HoughLinesP` are available; SciPy supplies robust least-squares (`least_squares` with `soft_l1`/`cauchy`). No new dependency is required. LSD is the better fit because it returns sub-pixel segments with quality metadata and needs no Canny threshold tuning.

## Experiments on this repository's images

LSD was run on grayscale images at a 1600 px maximum side, then segments were warped into board coordinates with the current homography.

| Image | LSD segments | Near-X board lines | Near-Y board lines | Notes |
| --- | ---: | --- | --- | --- |
| Real fixture, manual truth | 2,329 | 139 lines / 356 mm total, 0.57° weighted mean | 47 lines / 65 mm total, 1.02° weighted mean | Short axis is weak (longest Y line ~7 mm). |
| Real fixture, current auto quad | 2,329 | 142 lines / 387 mm total, 0.57° | 82 lines / 133 mm total, 0.87° | Auto quad vs manual envelope differs ~65 px mean because of cut corners/occlusions, not keystone. |
| CM4 fixture, manifest corners | 701 | 155 lines / 659 mm total, 0.31° | 171 lines / 605 mm total, 0.45° | Auto corner error is already ~1.38 px. |
| Root top photo, auto quad | 1,988 | 243 lines / 482 mm total, 0.50° | 116 lines / 140 mm total, 0.94° | Elongated board; short-axis lines are much weaker. |
| Synthetic `standard_100x65` | 561 | 270 lines / 2,374 mm total, 0.08° | 54 lines / 355 mm total, 0.14° | Corner error is 0.14 px; all five synthetic cases are 0.11–0.27 px. |

Other observations:

- On the fixture, cutting-mat grid lines form a competing orthogonal frame rotated ~13° from the PCB; full-image RANSAC selected the mat grid first (319 and 302 lines) instead of board axes. On the root photos, roughly 75–82% of all segments were unrelated to the board vanishing points (components, wires, shadows).
- With the annotated cutting-mat intersections as reference, vanishing points estimated from LSD lines reproduced the projective grid layout to **0.158 mm RMS** versus **0.153 mm RMS** from reference vanishing points. The photo's perspective is weak, so vanishing-point error barely affects millimetre geometry.
- Minimizing line-angle residuals alone from the exact ground-truth quad moved corners by **~225 px mean** while the weighted residual changed only **0.48° → 0.40°**: the solver drifted along the anisotropic-scale gauge valley. Line-only homography refinement is therefore unsafe without a gauge anchor.

## Recommendation

1. **Do not ship automatic unguided line-based perspective correction now.** The existing corner homography is exact for a planar board and already sub-pixel on synthetic cases and ~1.4 px on the CM4 fixture. Line fitting would mostly introduce frame-selection and gauge ambiguity.
2. **Good low-risk follow-up:** use the same LSD warp as a **diagnostic/QA overlay** in Analyze/Outline, showing near-axis inliers and weighted residuals, with a warning when the rectified geometry is not orthogonal. This adds no geometry change.
3. **Later, if needed:** guided line refinement on top of the existing axis guides or corner editor, using RANSAC/SVD vanishing points or robust least squares with a **fixed gauge** from board boundaries and caliper dimensions, explicit accept/reject of suggested lines, and deterministic fallback to the current quad. Full automatic Manhattan correction remains a larger, higher-risk project.
