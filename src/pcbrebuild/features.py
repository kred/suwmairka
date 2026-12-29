"""Detect drilled / mounting holes on the rectified board image.

Design
------
1. Circular Hough transform proposes *centres*.  Its radius is deliberately
   ignored because it often locks onto the outer annular pad instead of the
   drilled hole.
2. For every candidate centre, the radial colour-gradient profile is searched
   from the centre outwards.  The first strong, angularly consistent edge is
   the hole wall; the outer pad boundary is farther out.
3. Per-angle gradient peaks around that radius are fitted with a robust circle
   (sub-pixel), then validated by angular support and inner/outer contrast.

All geometry is computed in rectified pixels and converted to millimetres with
the rectification scale, so no feature coordinate ever comes from a language
model.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageStat
from scipy.ndimage import gaussian_filter1d, map_coordinates

from .models import Hole
from .rectify import RectifiedImage


@dataclass
class HoleParams:
    min_radius_mm: float = 1.0
    max_radius_mm: float = 4.0
    hough_threshold: float = 30.0
    hough_param1: float = 80.0
    hough_blur_sigma: float = 1.0
    min_support: float = 0.62
    min_contrast: float = 22.0
    peak_ratio: float = 0.32
    angles: int = 144
    radial_step_px: float = 0.5


@dataclass
class _CircleResult:
    cx: float
    cy: float
    radius: float
    support: float
    contrast: float
    confidence: float


def _sample_polar(image: np.ndarray, cx: float, cy: float, radii: np.ndarray, n_angles: int) -> np.ndarray:
    """Sample RGB at (angle, radius) around (cx, cy). Returns (n_angles, n_radii, 3)."""
    theta = np.linspace(0.0, 2.0 * np.pi, n_angles, endpoint=False)
    xs = cx + np.cos(theta)[:, None] * radii[None, :]
    ys = cy + np.sin(theta)[:, None] * radii[None, :]
    coords = np.stack([ys, xs], axis=0)
    return np.stack(
        [map_coordinates(image[..., c].astype(np.float32), coords, order=1, mode="nearest") for c in range(3)],
        axis=-1,
    )


def _radial_gradient(image: np.ndarray, cx: float, cy: float, r_max: float, params: HoleParams) -> tuple[np.ndarray, np.ndarray]:
    """Return (radii_px, grad[angle, radius]) where gradient is RGB change per px."""
    dr = params.radial_step_px
    radii = np.arange(0.0, r_max + dr * 0.5, dr)
    cols = _sample_polar(image, cx, cy, radii, params.angles)
    grad = np.sqrt((((cols[:, 2:, :] - cols[:, :-2, :]) / (2.0 * dr)) ** 2).sum(axis=-1))
    return radii[1:-1], grad


def _fit_circle(points: np.ndarray) -> tuple[float, float, float] | None:
    """Algebraic least-squares circle fit; returns (cx, cy, r)."""
    if len(points) < 8:
        return None
    x, y = points[:, 0], points[:, 1]
    A = np.column_stack([2.0 * x, 2.0 * y, np.ones(len(x))])
    b = x * x + y * y
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx, cy, c = (float(v) for v in sol)
    r2 = c + cx * cx + cy * cy
    if r2 <= 0:
        return None
    return cx, cy, float(np.sqrt(r2))


def _robust_circle(points: np.ndarray, min_keep: int = 24) -> tuple[float, float, float, np.ndarray] | None:
    """Iteratively reject radial outliers and fit a circle."""
    active = np.ones(len(points), dtype=bool)
    fit = _fit_circle(points)
    if fit is None:
        return None
    for _ in range(4):
        cx, cy, r = fit
        res = np.hypot(points[:, 0] - cx, points[:, 1] - cy) - r
        abs_res = np.abs(res)
        mad = float(np.median(abs_res[active]))
        threshold = max(0.65, 2.8 * 1.4826 * mad)
        new_active = abs_res <= threshold
        if new_active.sum() < min_keep:
            break
        if np.array_equal(new_active, active):
            break
        active = new_active
        new_fit = _fit_circle(points[active])
        if new_fit is None:
            break
        fit = new_fit
    return fit[0], fit[1], fit[2], active


def _refine_candidate(
    image: np.ndarray,
    hough_cx: float,
    hough_cy: float,
    hough_r: float,
    min_r: float,
    max_r: float,
    params: HoleParams,
) -> _CircleResult | None:
    H, W = image.shape[:2]
    dr = params.radial_step_px
    # The Hough radius may be the hole radius or the larger annular-ring radius.
    r_search = min(max(hough_r * 1.35 + 2.0, min_r * 1.6), max_r * 1.35)
    if hough_cx < -r_search or hough_cy < -r_search or hough_cx > W + r_search or hough_cy > H + r_search:
        return None

    radii, grad = _radial_gradient(image, hough_cx, hough_cy, r_search, params)
    # Angular 25th percentile: a true circular boundary is present at almost
    # all angles; shadows or a component touching one side are ignored.
    profile = np.percentile(grad, 25, axis=0)
    smooth = gaussian_filter1d(profile, sigma=0.8)
    r_floor = max(0.50 * min_r, 2.5)
    valid_r = radii >= r_floor
    if not np.any(valid_r):
        return None
    pv = smooth[valid_r]
    rv = radii[valid_r]
    if len(pv) < 5:
        return None
    pmax = float(pv.max())
    if pmax < 12.0:
        return None

    # First prominent local maximum from the centre outward.
    peaks = []
    for k in range(1, len(pv) - 1):
        if pv[k] >= pv[k - 1] and pv[k] > pv[k + 1] and pv[k] >= params.peak_ratio * pmax and pv[k] >= 12.0:
            peaks.append(k)
    if not peaks:
        return None
    k = peaks[0]
    r0 = float(rv[k])
    if r0 > max_r * 1.25:
        return None

    cx, cy, r = float(hough_cx), float(hough_cy), r0
    support = 0.0
    fit_points = np.empty((0, 2))
    for iteration in range(3):
        # Re-sample with a tight radial window around the current estimate.
        window = max(1.6, 0.16 * r) if iteration == 0 else max(1.2, 0.07 * r)
        r_lo, r_hi = max(r_floor * 0.8, r - window), r + window
        n_rad = max(9, int(round((r_hi - r_lo) / dr)) + 1)
        local_r = np.linspace(r_lo, r_hi, n_rad)
        cols = _sample_polar(image, cx, cy, local_r, params.angles)
        g = np.sqrt((((cols[:, 2:, :] - cols[:, :-2, :]) / (2.0 * dr)) ** 2).sum(axis=-1))
        rc = local_r[1:-1]
        if len(rc) < 3:
            return None
        idx = np.argmax(g, axis=1)
        strength = g[np.arange(len(idx)), idx]
        inner_mask = (idx > 0) & (idx < g.shape[1] - 1)
        strength_ref = float(np.percentile(strength, 75))
        threshold = max(10.0, 0.30 * strength_ref)
        pts = []
        theta = np.linspace(0.0, 2.0 * np.pi, params.angles, endpoint=False)
        for j in range(params.angles):
            kk = int(idx[j])
            if not inner_mask[j] or strength[j] < threshold:
                continue
            y0, y1, y2 = g[j, kk - 1], g[j, kk], g[j, kk + 1]
            denom = y0 - 2.0 * y1 + y2
            delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-9 else 0.0
            delta = float(np.clip(delta, -0.8, 0.8))
            r_peak = rc[kk] + delta * (rc[1] - rc[0])
            pts.append((cx + np.cos(theta[j]) * r_peak, cy + np.sin(theta[j]) * r_peak))
        pts_arr = np.asarray(pts, dtype=np.float64)
        fitted = _robust_circle(pts_arr, min_keep=24)
        if fitted is None:
            return None
        ncx, ncy, nr, active = fitted
        # Reject unstable jumps away from the Hough centre.
        if np.hypot(ncx - hough_cx, ncy - hough_cy) > max(3.0, 0.75 * r0):
            return None
        # Support: fraction of angles whose peak radius is close to the fit.
        res = np.abs(np.hypot(pts_arr[:, 0] - ncx, pts_arr[:, 1] - ncy) - nr)
        support = float(np.mean(res <= 1.5))
        if support < params.min_support:
            return None
        shift = np.hypot(ncx - cx, ncy - cy)
        cx, cy, r = float(ncx), float(ncy), float(nr)
        fit_points = pts_arr[active]
        if shift < 0.02 and iteration >= 1:
            break

    if not (min_r * 0.92 <= r <= max_r * 1.06):
        return None

    # Validate interior vs surrounding material contrast.  The hole wall sits
    # at r; compare the hole interior with a thin annulus just outside it.
    inside_r = np.linspace(0.0, max(0.5, 0.65 * r), 9)
    outside_r = np.linspace(1.12 * r, 1.34 * r, 6)
    inside = _sample_polar(image, cx, cy, inside_r, 72).reshape(-1, 3)
    outside = _sample_polar(image, cx, cy, outside_r, 72).reshape(-1, 3)
    contrast = float(np.linalg.norm(np.median(inside, axis=0) - np.median(outside, axis=0)))
    if contrast < params.min_contrast:
        return None
    confidence = float(np.clip(support * (0.55 + 0.45 * min(1.0, contrast / 90.0)), 0.0, 1.0))
    return _CircleResult(cx=cx, cy=cy, radius=r, support=support, contrast=contrast, confidence=confidence)


def _masked_patch(image: np.ndarray, cx: float, cy: float, radius: float) -> tuple[np.ndarray, np.ndarray, Image.Image, Image.Image]:
    """Pillow crop + circular mask centred at (cx, cy); returns (mask, rgb pixels, crop_img, mask_img)."""
    H, W = image.shape[:2]
    r = max(1.0, float(radius))
    x0, x1 = max(0, int(np.floor(cx - r))), min(W, int(np.ceil(cx + r)) + 1)
    y0, y1 = max(0, int(np.floor(cy - r))), min(H, int(np.ceil(cy + r)) + 1)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((0,), dtype=bool), np.zeros((0, 3), dtype=np.float32), Image.new("RGB", (1, 1)), Image.new("L", (1, 1), 0)
    crop = Image.fromarray(image[y0:y1, x0:x1]).convert("RGB")
    mask_img = Image.new("L", crop.size, 0)
    lx, ly = cx - x0, cy - y0
    ImageDraw.Draw(mask_img).ellipse([lx - r, ly - r, lx + r, ly + r], fill=255)
    mask = np.asarray(mask_img) > 0
    if not mask.any():
        return mask, np.zeros((0, 3), dtype=np.float32), crop, mask_img
    return mask, np.asarray(crop, dtype=np.float32)[mask], crop, mask_img


def _background_match_fraction(image: np.ndarray, cx: float, cy: float, radius: float, background_rgb: tuple[float, float, float]) -> float:
    mask, pixels, _, _ = _masked_patch(image, cx, cy, radius)
    if not mask.any() or pixels.size == 0:
        return 0.0
    bg = np.asarray(background_rgb, dtype=np.float32)[None, :]
    dist = np.linalg.norm(pixels - bg, axis=1)
    return float(np.mean(dist <= 45.0))


def _interior_evidence(
    image: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    *,
    ring_contrast: float,
    background_rgb: tuple[float, float, float] | None = None,
) -> dict:
    """Pillow/OpenCV interior and ring features for human hole-candidate review.

    These measurements describe the candidate; they are not a calibrated
    classifier and never alter geometry on their own.
    """
    mask, pixels, crop, mask_img = _masked_patch(image, cx, cy, max(2.0, 0.62 * radius))
    if not mask.any() or pixels.size == 0:
        return {"label": "no_pixels", "ring_contrast": round(float(ring_contrast), 1)}
    lum_img = crop.convert("L")
    hsv_img = crop.convert("HSV")
    lum_stat = ImageStat.Stat(lum_img, mask=mask_img)
    sat_stat = ImageStat.Stat(hsv_img, mask=mask_img)
    luma = np.asarray(lum_img, dtype=np.float32)[mask]
    luma_mean = float(lum_stat.mean[0])
    luma_std = float(lum_stat.stddev[0])
    bright_fraction = float(np.mean(luma >= 235.0))
    dark_fraction = float(np.mean(luma <= 60.0))
    saturation_mean = float(sat_stat.mean[1])
    out = {
        "interior_luma_mean": round(luma_mean, 1),
        "interior_luma_std": round(luma_std, 1),
        "interior_bright_fraction": round(bright_fraction, 3),
        "interior_dark_fraction": round(dark_fraction, 3),
        "interior_saturation_mean": round(saturation_mean, 1),
        "ring_contrast": round(float(ring_contrast), 1),
    }
    if background_rgb is not None:
        bg_match = _background_match_fraction(image, cx, cy, max(2.0, 0.62 * radius), background_rgb)
        out["background_match_fraction"] = round(bg_match, 3)
        if bg_match >= 0.80:
            out["label"] = "table_show_through"
            return out
    if luma_std <= 18.0 and luma_mean >= 150.0:
        out["label"] = "smooth_bright"
    elif luma_std <= 18.0 and luma_mean <= 80.0:
        out["label"] = "smooth_dark"
    else:
        out["label"] = "mixed_interior"
    return out


def _circle_rank(res: _CircleResult) -> tuple[float, float, float, float]:
    """Rank circle hypotheses: confidence, angular support, contrast, compactness."""
    return (round(res.confidence, 3), round(res.support, 3), round(res.contrast, 1), -res.radius)


def _better_circle(a: _CircleResult, b: _CircleResult) -> _CircleResult:
    return a if _circle_rank(a) > _circle_rank(b) else b


def _refine_with_center_search(
    image: np.ndarray,
    cx: float,
    cy: float,
    hough_r: float,
    min_r: float,
    max_r: float,
    params: HoleParams,
    background_rgb: tuple[float, float, float] | None = None,
    *,
    max_offset_px: float | None = None,
    step_px: float | None = None,
) -> _CircleResult | None:
    """Try small local centre offsets when the Hough centre is on a ring/bevel.

    Used for flat-background "clear through-hole" mode and, on cluttered scenes,
    for Hough candidates near the board border (mounting holes are commonly
    edge-adjacent and Hough centres can drift onto the surrounding ring).
    When ``background_rgb`` is given, only results whose interior matches that
    backdrop are accepted.
    """
    if max_offset_px is None:
        max_off = max(2.0, min(6.0, 0.25 * float(hough_r)))
    else:
        max_off = max(2.0, float(max_offset_px))
    if step_px is None:
        step = max(1.0, min(2.0, max_off / 3.0))
    else:
        step = max(0.75, float(step_px))
    offsets = np.arange(-max_off, max_off + 1e-9, step)
    best: _CircleResult | None = None
    best_key: tuple[float, float, float] | None = None
    for dy in offsets:
        for dx in offsets:
            if abs(float(dx)) < 1e-9 and abs(float(dy)) < 1e-9:
                continue
            res = _refine_candidate(image, float(cx + dx), float(cy + dy), float(hough_r), min_r, max_r, params)
            if res is None:
                continue
            if background_rgb is not None and _background_match_fraction(
                image, res.cx, res.cy, max(2.0, 0.62 * res.radius), background_rgb
            ) < 0.80:
                continue
            key = _circle_rank(res)
            if best_key is None or key > best_key:
                best, best_key = res, key
    return best


def detect_holes(
    rect: RectifiedImage,
    params: HoleParams | None = None,
    *,
    bright_background_rgb: tuple[float, float, float] | None = None,
    cluttered_scene: bool = False,
    debug: list[dict] | None = None,
) -> list[Hole]:
    """Detect holes in a rectified board image and return board-mm geometry.

    When ``bright_background_rgb`` is supplied (a flat bright studio backdrop was
    detected in the source photo), candidates must show that backdrop through
    their interior.  This removes components, pads, LEDs and silkscreen on
    white-background boards; it is inert for cluttered or dark backgrounds.
    The Hough blur sigma scales with rectification resolution (1 px at
    10 px/mm) so detection stays stable from 10 to 28 px/mm instead of
    degrading on high-resolution rectified boards.
    When ``cluttered_scene`` is true, every Hough candidate near the board
    border gets a local centre-offset search and the best centre/support/
    contrast hypothesis is kept; this recovers edge-adjacent mounting holes
    and corrects centres that drifted onto an inner shadow or outer ring.
    ``debug`` (optional list) receives per-candidate diagnostics for review.
    """
    params = params or HoleParams()
    if params.min_radius_mm <= 0 or params.max_radius_mm <= params.min_radius_mm:
        raise ValueError("require 0 < min_radius_mm < max_radius_mm")
    image = rect.image_rgb
    H, W = image.shape[:2]
    scale = 0.5 * (rect.scale_x + rect.scale_y)
    min_r = max(2.0, params.min_radius_mm * scale)
    max_r = params.max_radius_mm * scale

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    # Scale smoothing with resolution: fixed 1 px sigma under-smooths 24 px/mm
    # boards and makes Hough miss the same physical hole at different ppm.
    blur_sigma = max(0.8, float(params.hough_blur_sigma) * (scale / 10.0))
    blurred = cv2.GaussianBlur(gray, (0, 0), blur_sigma)
    min_dist = max(4, int(round(2.0 * min_r)))
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.0,
        minDist=min_dist,
        param1=params.hough_param1,
        param2=params.hough_threshold,
        # Tolerance keeps the integer radius bounds stable against
        # floating-point scale noise (e.g. 9.999999999999998 must not floor to 9).
        minRadius=max(1, int(np.floor(min_r + 1e-9))),
        maxRadius=int(np.ceil(max_r - 1e-9)),
    )
    if circles is None:
        return []
    # HoughCircles returns (x, y, r) sorted by accumulator support.
    candidates = np.asarray(circles[0], dtype=np.float64)
    refined: list[tuple[_CircleResult, bool]] = []
    bg = tuple(float(v) for v in bright_background_rgb) if bright_background_rgb is not None else None
    for cx, cy, r in candidates:
        cx, cy, r = float(cx), float(cy), float(r)
        if bg is not None:
            # Cheap pre-screen: the Hough centre must at least sit in a patch
            # matching the bright backdrop; most components/pads drop out here.
            if _background_match_fraction(image, cx, cy, max(2.0, 0.35 * min_r), bg) < 0.85:
                continue
        res = _refine_candidate(image, cx, cy, r, min_r, max_r, params)
        if bg is not None and res is not None:
            if _background_match_fraction(image, res.cx, res.cy, max(2.0, 0.62 * res.radius), bg) < 0.80:
                res = None
        near_border = min(cx, cy, W - 1 - cx, H - 1 - cy) <= max(2.4 * min_r, 1.5 * r)
        centre_refined = False
        if bg is not None and res is None:
            res = _refine_with_center_search(image, cx, cy, r, min_r, max_r, params, bg)
            centre_refined = res is not None
        elif bg is None and cluttered_scene and near_border:
            # Always search locally on cluttered border candidates, even when
            # the direct refinement succeeded: a small offset can correct a
            # hole centre that latched onto an inner shadow or outer ring.
            alt = _refine_with_center_search(image, cx, cy, r, min_r, max_r, params)
            if alt is not None:
                res = alt if res is None else _better_circle(alt, res)
                centre_refined = True
        if res is not None:
            refined.append((res, centre_refined))

    # Merge duplicates (same physical hole proposed more than once).  Prefer
    # confident, angularly supported, higher-contrast rings over inner shadows.
    refined.sort(key=lambda item: _circle_rank(item[0]), reverse=True)
    kept: list[tuple[_CircleResult, bool]] = []
    merge_dist = 1.25 * min_r
    for cand, centre_refined in refined:
        duplicate = False
        for k, _ in kept:
            if np.hypot(cand.cx - k.cx, cand.cy - k.cy) < merge_dist and abs(cand.radius - k.radius) < 0.5 * min_r:
                duplicate = True
                break
        if not duplicate:
            kept.append((cand, centre_refined))

    holes: list[Hole] = []
    for k, centre_refined in kept:
        x_mm = k.cx / rect.scale_x
        y_mm = k.cy / rect.scale_y
        # Circular hole: use the mean axis scale for its radius.  The two
        # scales differ by at most rounding (<0.1% for typical boards).
        radius_mm = k.radius / (0.5 * (rect.scale_x + rect.scale_y))
        evidence = _interior_evidence(image, k.cx, k.cy, k.radius, ring_contrast=k.contrast, background_rgb=bg)
        evidence["angular_support"] = round(float(k.support), 3)
        evidence["boundary_contrast"] = round(float(k.contrast), 1)
        evidence["centre_search_used"] = bool(centre_refined)
        if debug is not None:
            debug.append({
                "x_mm": round(x_mm, 3), "y_mm": round(y_mm, 3), "diameter_mm": round(2.0 * radius_mm, 3),
                "confidence": round(k.confidence, 3), "support": round(k.support, 3), "boundary_contrast": round(k.contrast, 1),
                "centre_search_used": bool(centre_refined),
            })
        holes.append(
            Hole(
                id="",
                x_mm=float(x_mm),
                y_mm=float(y_mm),
                diameter_mm=float(2.0 * radius_mm),
                confidence=round(k.confidence, 3),
                source="hough+radial-refine",
                kind="hole",
                evidence=evidence,
            )
        )
    # Stable reading order: top-to-bottom, then left-to-right (0.5 mm rows).
    holes.sort(key=lambda h: (round(h.y_mm * 2.0) / 2.0, h.x_mm))
    for i, hole in enumerate(holes):
        hole.id = f"H{i + 1}"
    return holes
