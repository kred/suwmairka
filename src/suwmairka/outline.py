"""Locate and sub-pixel refine the four corners of a rectangular PCB in a photo."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

from .geometry import is_convex_quad, order_quad, signed_area


class BoardDetectionError(RuntimeError):
    """Raised when the board outline cannot be located automatically."""


@dataclass
class _Line:
    normal: np.ndarray  # unit normal (nx, ny)
    offset: float  # n . p = offset
    inliers: int
    rms: float


def _quad_candidates(image_rgb: np.ndarray) -> list[tuple[float, np.ndarray]]:
    """Return (score, quad) candidates from several edge/contour settings.

    Canny is run on luminance, HSV saturation, and Lab a* so that the board
    outline remains detectable even when its *brightness* is close to the table
    (for example a green PCB on a dark grey mat).
    """
    h, w = image_rgb.shape[:2]
    scale = min(1.0, 1400.0 / max(h, w))
    if scale < 1:
        small_rgb = cv2.resize(image_rgb, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        small_rgb = image_rgb
    small_gray = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2GRAY)
    small_hsv = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2HSV)
    small_lab = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2LAB)
    channels = [small_gray, small_hsv[..., 1], small_lab[..., 1]]
    kernel_shapes = [(3, 3), (5, 7), (7, 7)]
    img_area = float(small_gray.shape[0] * small_gray.shape[1])
    candidates: list[tuple[float, np.ndarray]] = []
    seen: set[tuple[int, ...]] = set()

    for channel in channels:
        blur = cv2.GaussianBlur(channel, (5, 5), 0)
        med = float(np.median(blur))
        auto_lo = int(max(12, min(110, 0.55 * med)))
        auto_hi = int(max(auto_lo + 20, min(230, 1.35 * med)))
        edge_settings = [(auto_lo, auto_hi), (30, 85), (55, 150)]
        for lo, hi in edge_settings:
            edges = cv2.Canny(blur, lo, hi)
            for kshape in kernel_shapes:
                kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kshape)
                for iters in (1, 2):
                    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=iters)
                    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:20]
                    for contour in contours:
                        area = float(cv2.contourArea(contour))
                        ratio = area / img_area
                        if ratio < 0.04 or ratio > 0.92:
                            continue
                        peri = float(cv2.arcLength(contour, True))
                        if peri <= 0:
                            continue
                        # Try the contour itself and its convex hull.
                        for base in (contour, cv2.convexHull(contour)):
                            bperi = float(cv2.arcLength(base, True))
                            for eps_f in (0.008, 0.012, 0.018, 0.025, 0.035, 0.05, 0.07):
                                approx = cv2.approxPolyDP(base, eps_f * bperi, True).reshape(-1, 2)
                                if len(approx) != 4:
                                    continue
                                q = approx.astype(np.float64) / scale
                                if not is_convex_quad(q):
                                    continue
                                qa = abs(signed_area(q)) * scale * scale
                                # the quad should explain most of the contour it came from
                                if area > 0 and (qa / (scale * scale)) < 0.55 * area:
                                    continue
                                q = order_quad(q)
                                key = tuple(np.round(q / 8.0).astype(int).ravel())
                                if key in seen:
                                    continue
                                seen.add(key)
                                candidates.append((qa * (1.0 - 0.3 * eps_f), q))
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates


def _sample_rgb(image: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Bilinear sample RGB image; returns (..., 3)."""
    coords = np.stack([ys, xs], axis=0)
    return np.stack([map_coordinates(image[..., c].astype(np.float32), coords, order=1, mode="nearest") for c in range(3)], axis=-1)


def _fit_line_tls(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Total-least-squares line as unit normal + offset."""
    centroid = points.mean(axis=0)
    if float(np.ptp(points, axis=0).max()) <= 1e-12:
        # Degenerate: all sample points are identical.  Return a horizontal line.
        return np.array([0.0, 1.0], dtype=np.float64), float(centroid[1])
    _, _, vt = np.linalg.svd(points - centroid, full_matrices=False)
    direction = vt[0]
    normal = np.array([-direction[1], direction[0]], dtype=np.float64)
    normal /= np.linalg.norm(normal)
    return normal, float(np.dot(normal, centroid))


def _robust_line(points: np.ndarray) -> _Line | None:
    if len(points) < 12:
        return None
    active = np.ones(len(points), dtype=bool)
    normal, offset = _fit_line_tls(points)
    for _ in range(5):
        res = np.abs(points @ normal - offset)
        mad = float(np.median(np.abs(res[active] - np.median(res[active]))))
        threshold = max(0.6, 2.5 * 1.4826 * mad)
        new_active = res <= threshold
        if new_active.sum() < 10:
            break
        active = new_active
        normal, offset = _fit_line_tls(points[active])
        # orient the normal consistently with the previous iteration
    res = np.abs(points[active] @ normal - offset)
    return _Line(normal=normal, offset=offset, inliers=int(active.sum()), rms=float(np.sqrt(np.mean(res**2))))


def _edge_points(
    image: np.ndarray, a: np.ndarray, b: np.ndarray, search_radius: float, samples: int = 96
) -> np.ndarray:
    """Find sub-pixel colour-gradient maxima along the normal of segment a->b."""
    seg = b - a
    length = float(np.linalg.norm(seg))
    if length < 8:
        return np.empty((0, 2))
    tangent = seg / length
    normal = np.array([-tangent[1], tangent[0]])
    step = 0.5
    offsets = np.arange(-search_radius, search_radius + 1e-9, step)
    ts = np.linspace(0.05, 0.95, samples)
    base = a[None, :] + ts[:, None] * seg[None, :]
    xs = base[:, 0:1] + offsets[None, :] * normal[0]
    ys = base[:, 1:2] + offsets[None, :] * normal[1]
    cols = _sample_rgb(image, xs, ys)  # (samples, n_offsets, 3)
    # derivative across the edge using a central difference over +/- step
    grad = cols[:, 2:, :] - cols[:, :-2, :]
    mag = np.sqrt((grad**2).sum(axis=-1))  # (samples, n_offsets-2), centred on offsets[1:-1]
    peak_idx = np.argmax(mag, axis=1)
    strengths = mag[np.arange(len(ts)), peak_idx]
    peak_idx_full = peak_idx + 1
    valid = (peak_idx > 0) & (peak_idx < mag.shape[1] - 1) & (peak_idx_full > 1) & (peak_idx_full < len(offsets) - 2)
    strong = strengths >= max(2.0, 0.25 * float(np.percentile(strengths, 90)))
    valid &= strong
    pts = []
    for i in np.where(valid)[0]:
        k = int(peak_idx[i])
        # parabola through (k-1, k, k+1) on the magnitude profile
        y0, y1, y2 = mag[i, k - 1], mag[i, k], mag[i, k + 1]
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-9 else 0.0
        delta = float(np.clip(delta, -0.75, 0.75))
        d = offsets[k + 1] + delta * step
        pts.append(base[i] + d * normal)
    return np.asarray(pts, dtype=np.float64)


def _intersect(l1: _Line, l2: _Line) -> np.ndarray | None:
    A = np.vstack([l1.normal, l2.normal])
    if abs(float(np.linalg.det(A))) < 1e-8:
        return None
    return np.linalg.solve(A, np.array([l1.offset, l2.offset]))


_SIDE_NAMES = ("top (TL-TR)", "right (TR-BR)", "bottom (BR-BL)", "left (BL-TL)")


def side_edge_contrast(
    image_rgb: np.ndarray, a: np.ndarray, b: np.ndarray, trim: float = 0.12, samples: int = 72, step: float = 1.5
) -> np.ndarray:
    """Colour step magnitude across segment a->b, sampled along the middle of the side.

    Samples are taken at the expected boundary location (central difference over
    +/- step pixels along the side normal).  Corners and the outer ``trim``
    fraction of each side are skipped so rounded/chamfered corners and
    occluding connectors do not dominate the diagnostic.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    seg = b - a
    length = float(np.linalg.norm(seg))
    if length < 4:
        return np.zeros(samples, dtype=np.float32)
    tangent = seg / length
    normal = np.array([-tangent[1], tangent[0]])
    ts = np.linspace(trim, 1.0 - trim, samples)
    base = a[None, :] + ts[:, None] * seg[None, :]

    def sample(offset: float) -> np.ndarray:
        xs = base[:, 0] + offset * normal[0]
        ys = base[:, 1] + offset * normal[1]
        return _sample_rgb(image_rgb, xs, ys)

    diff = sample(step) - sample(-step)
    return np.sqrt((diff**2).sum(axis=-1)).astype(np.float32)


def assess_edge_support(
    image_rgb: np.ndarray,
    corners: np.ndarray | Sequence[Sequence[float]],
    *,
    trim: float = 0.12,
    samples: int = 72,
    step: float = 1.5,
    min_contrast: float = 20.0,
) -> list[dict[str, float | str]]:
    """Measure how well each proposed board side lies on a real image edge.

    Corners alone cannot validate a quad: they may sit on cut/rounded corners,
    connectors or dark housing while the straight edge is elsewhere.  For each
    side we measure the fraction of trimmed samples with a colour step across
    the proposed line (``support``) and the median/mean step magnitude.
    Low support means the line does not follow a visible board/background edge
    (occluded, cut away, or wrong), so the corners on that side deserve review.
    """
    quad = order_quad(np.asarray(corners, dtype=np.float64).reshape(4, 2))
    out: list[dict[str, float | str]] = []
    for i in range(4):
        mags = side_edge_contrast(image_rgb, quad[i], quad[(i + 1) % 4], trim=trim, samples=samples, step=step)
        out.append(
            {
                "side": _SIDE_NAMES[i],
                "support": round(float(np.mean(mags >= min_contrast)), 3),
                "median_contrast": round(float(np.median(mags)), 2),
                "mean_contrast": round(float(np.mean(mags)), 2),
            }
        )
    return out


def refine_quad(image_rgb: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Snap the four sides of an initial quad to image gradient maxima."""
    quad = order_quad(quad)
    lines: list[_Line | None] = []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        length = float(np.linalg.norm(b - a))
        radius = float(np.clip(0.025 * length, 7.0, 42.0))
        pts = _edge_points(image_rgb, a, b, radius)
        lines.append(_robust_line(pts))
    if any(line is None for line in lines):
        return quad
    refined = []
    for i in range(4):
        p = _intersect(lines[i - 1], lines[i])  # type: ignore[arg-type]
        if p is None:
            return quad
        refined.append(p)
    refined_arr = order_quad(np.asarray(refined, dtype=np.float64))
    diag = float(np.linalg.norm(np.max(np.asarray(quad) - np.mean(quad, axis=0), axis=1)) * 2.0)
    max_move = float(np.linalg.norm(refined_arr - quad, axis=1).max())
    area0 = abs(signed_area(quad))
    area1 = abs(signed_area(refined_arr))
    if (
        not is_convex_quad(refined_arr)
        or max_move > 0.06 * diag
        or not (0.88 <= area1 / max(area0, 1e-9) <= 1.12)
    ):
        return quad
    return refined_arr


def border_uniformity(image_rgb: np.ndarray, band: int | None = None) -> tuple[float, float]:
    """Return (fraction of border pixels near the median colour, 90th-percentile distance)."""
    image_rgb = np.asarray(image_rgb)
    if image_rgb.ndim != 3 or image_rgb.shape[2] < 3:
        return 0.0, 1e9
    h, w = image_rgb.shape[:2]
    b = band if band is not None else max(3, min(6, min(h, w) // 100))
    border = np.concatenate(
        [
            image_rgb[:b, :, :3].reshape(-1, 3),
            image_rgb[-b:, :, :3].reshape(-1, 3),
            image_rgb[:, :b, :3].reshape(-1, 3),
            image_rgb[:, -b:, :3].reshape(-1, 3),
        ]
    ).astype(np.float32)
    med = np.median(border, axis=0)
    dist = np.linalg.norm(border - med, axis=1)
    return float(np.mean(dist <= 22.0)), float(np.percentile(dist, 90))


def uniform_border_color(image_rgb: np.ndarray, *, min_close_fraction: float = 0.95, max_p90: float = 32.0) -> np.ndarray | None:
    """Median colour when the photo border is a near-uniform backdrop, else None."""
    image_rgb = np.asarray(image_rgb)
    if image_rgb.ndim != 3 or image_rgb.shape[2] < 3:
        return None
    h, w = image_rgb.shape[:2]
    b = max(3, min(6, min(h, w) // 100))
    border = np.concatenate(
        [
            image_rgb[:b, :, :3].reshape(-1, 3),
            image_rgb[-b:, :, :3].reshape(-1, 3),
            image_rgb[:, :b, :3].reshape(-1, 3),
            image_rgb[:, -b:, :3].reshape(-1, 3),
        ]
    ).astype(np.float32)
    med = np.median(border, axis=0)
    close_fraction, p90 = border_uniformity(image_rgb, band=b)
    if close_fraction < min_close_fraction or p90 > max_p90:
        return None
    return med


def _fit_quad_sides_from_mask(mask: np.ndarray, mask_scale: float, base_quad: np.ndarray) -> np.ndarray | None:
    """Refine a parallelogram quad into a true perspective quadrilateral.

    The mask must outline the PCB/foreground at ``mask`` resolution; points are
    converted back to full-image pixels by dividing by ``mask_scale``.  For each
    side of ``base_quad`` the outer silhouette boundary points (top/bottom per
    image column, left/right per row) are fit with a deterministic RANSAC line.
    Chamfered corners, connector cut-outs and interior holes are outliers and
    are rejected by the consensus fit.  Adjacent fitted lines are intersected to
    recover independent side angles, which is what removes keystone perspective
    distortion that a minAreaRect parallelogram cannot represent.
    """
    q = order_quad(np.asarray(base_quad, dtype=np.float64).reshape(4, 2))
    h, w = mask.shape[:2]
    if h < 4 or w < 4 or not np.any(mask):
        return None
    m = (mask > 0)
    top: list[list[float]] = []
    bottom: list[list[float]] = []
    left: list[list[float]] = []
    right: list[list[float]] = []
    has_col = np.any(m, axis=0)
    has_row = np.any(m, axis=1)
    for x in np.where(has_col)[0]:
        ys = np.where(m[:, x])[0]
        if len(ys) >= 1:
            top.append([(float(x) + 0.5) / mask_scale, (float(ys.min()) + 0.5) / mask_scale])
            bottom.append([(float(x) + 0.5) / mask_scale, (float(ys.max()) + 0.5) / mask_scale])
    for y in np.where(has_row)[0]:
        xs = np.where(m[y, :])[0]
        if len(xs) >= 1:
            left.append([(float(xs.min()) + 0.5) / mask_scale, (float(y) + 0.5) / mask_scale])
            right.append([(float(xs.max()) + 0.5) / mask_scale, (float(y) + 0.5) / mask_scale])
    sets = {
        "top": np.asarray(top, dtype=np.float64),
        "right": np.asarray(right, dtype=np.float64),
        "bottom": np.asarray(bottom, dtype=np.float64),
        "left": np.asarray(left, dtype=np.float64),
    }
    full_h = float(h) / max(mask_scale, 1e-9)
    full_w = float(w) / max(mask_scale, 1e-9)
    diag = float(np.hypot(full_w, full_h))
    if diag < 8:
        return None
    tol = max(1.5, 0.0008 * diag)
    cos_limit = float(np.cos(np.radians(10.0)))

    def fit_side(pts: np.ndarray, a: np.ndarray, b: np.ndarray, seed: int) -> tuple[np.ndarray, float, int] | None:
        if len(pts) < 12:
            return None
        seg = b - a
        base_len = float(np.linalg.norm(seg))
        if base_len < 8:
            return None
        t0 = seg / base_len
        normal0 = np.array([-t0[1], t0[0]], dtype=np.float64)
        dist0 = np.abs((pts - a) @ normal0)
        proj0 = ((pts - a) @ t0) / base_len
        cand = pts[(dist0 <= 0.10 * diag) & (proj0 >= -0.25) & (proj0 <= 1.25)]
        if len(cand) < 12:
            return None
        if len(cand) > 1400:
            cand = cand[np.linspace(0, len(cand) - 1, 1400).astype(int)]
        n = len(cand)
        rng = np.random.default_rng(seed)
        best: tuple[float, np.ndarray] | None = None
        for _ in range(2200):
            i, j = rng.integers(0, n, 2)
            if i == j:
                continue
            p1, p2 = cand[i], cand[j]
            d = p2 - p1
            length = float(np.hypot(d[0], d[1]))
            if length < max(12.0, 0.18 * base_len):
                continue
            d = d / length
            if abs(float(np.dot(d, t0))) < cos_limit:
                continue
            nrm = np.array([-d[1], d[0]], dtype=np.float64)
            inl = np.abs((cand - p1) @ nrm) <= tol
            cnt = int(inl.sum())
            if cnt < 8:
                continue
            proj = (cand[inl] - p1) @ d
            score = float(cnt) + 0.02 * float(proj.max() - proj.min())
            if best is None or score > best[0]:
                best = (score, inl)
        if best is None:
            return None
        inl = best[1]
        for _ in range(5):
            pp = cand[inl]
            if len(pp) < 8:
                return None
            centre = pp.mean(axis=0)
            _, _, vt = np.linalg.svd(pp - centre, full_matrices=False)
            d = vt[0]
            if float(np.dot(d, t0)) < 0:
                d = -d
            if abs(float(np.dot(d, t0))) < cos_limit:
                return None
            nrm = np.array([-d[1], d[0]], dtype=np.float64)
            new_inl = np.abs((cand - centre) @ nrm) <= tol
            if int(new_inl.sum()) < 8:
                return None
            if np.array_equal(new_inl, inl):
                break
            inl = new_inl
        pp = cand[inl]
        centre = pp.mean(axis=0)
        _, _, vt = np.linalg.svd(pp - centre, full_matrices=False)
        d = vt[0]
        if float(np.dot(d, t0)) < 0:
            d = -d
        if abs(float(np.dot(d, t0))) < cos_limit:
            return None
        nrm = np.array([-d[1], d[0]], dtype=np.float64)
        offset = float(np.dot(nrm, centre))
        return nrm, offset, int(inl.sum())

    lines: list[tuple[np.ndarray, float, int] | None] = []
    for i, side_name in enumerate(("top", "right", "bottom", "left")):
        a, b = q[i], q[(i + 1) % 4]
        lines.append(fit_side(sets[side_name], a, b, seed=17 + i * 31))
    if any(line is None for line in lines):
        return None
    corners: list[np.ndarray] = []
    for i in range(4):
        l1 = lines[i - 1]
        l2 = lines[i]
        assert l1 is not None and l2 is not None
        A = np.vstack([l1[0], l2[0]])
        if abs(float(np.linalg.det(A))) < 1e-8:
            return None
        corners.append(np.linalg.solve(A, np.array([l1[1], l2[1]], dtype=np.float64)))
    refined = order_quad(np.asarray(corners, dtype=np.float64))
    if not np.all(np.isfinite(refined)) or not is_convex_quad(refined):
        return None
    area_base = abs(signed_area(q))
    area_new = abs(signed_area(refined))
    if area_base <= 1e-6 or not (0.78 <= area_new / area_base <= 1.28):
        return None
    max_move = float(np.max(np.linalg.norm(refined - q, axis=1)))
    if max_move > 0.16 * diag:
        return None
    # Side normals must stay in the expected family (no cross-line fit).
    for i in range(4):
        a0, b0 = q[i], q[(i + 1) % 4]
        a1, b1 = refined[i], refined[(i + 1) % 4]
        t0 = (b0 - a0) / max(1e-9, float(np.linalg.norm(b0 - a0)))
        t1 = (b1 - a1) / max(1e-9, float(np.linalg.norm(b1 - a1)))
        if abs(float(np.dot(t0, t1))) < float(np.cos(np.radians(14.0))):
            return None
    return refined


def _uniform_background_quad(image_rgb: np.ndarray) -> np.ndarray | None:
    """Detect a flat isolated board on a uniform (e.g. white/dark studio) background.

    Gradient refinements can lock onto bevel highlights or rounded-corner arcs a
    few pixels inside the real edge.  When the image border is a near-uniform
    background colour, the foreground mask's rotated bounding rectangle gives a
    complementary, edge-accurate outer-envelope hypothesis.  Returns an ordered
    quad or None when the image does not look like an isolated object on a flat
    background.
    """
    h, w = image_rgb.shape[:2]
    b = max(3, min(6, min(h, w) // 100))
    border = np.concatenate(
        [
            image_rgb[:b].reshape(-1, 3),
            image_rgb[-b:].reshape(-1, 3),
            image_rgb[:, :b].reshape(-1, 3),
            image_rgb[:, -b:].reshape(-1, 3),
        ]
    ).astype(np.float32)
    med = np.median(border, axis=0)
    border_dist = np.linalg.norm(border - med, axis=1)
    close_frac = float(np.mean(border_dist <= 22.0))
    p90 = float(np.percentile(border_dist, 90))
    if close_frac < 0.95 or p90 > 32.0:
        return None
    dist = np.linalg.norm(image_rgb.astype(np.float32) - med, axis=2)
    threshold = max(24.0, p90 * 1.25 + 10.0)
    fg = (dist > threshold).astype(np.uint8) * 255
    k = max(3, int(round(min(h, w) * 0.012)) | 1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
    if n <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    idx = int(np.argmax(areas)) + 1
    x, y, bw, bh, area = (int(v) for v in stats[idx])
    img_area = float(h * w)
    if area < 0.05 * img_area or area > 0.97 * img_area:
        return None
    # A fully isolated object must not be cropped by the frame.
    if x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1:
        return None
    ys, xs = np.where(labels == idx)
    pts = np.column_stack([xs, ys]).astype(np.float32)
    (cx, cy), (rw, rh), angle = cv2.minAreaRect(pts)
    if min(rw, rh) < 12:
        return None
    quad = order_quad(cv2.boxPoints(((cx, cy), (rw, rh), angle)).astype(np.float64))
    if bw < 3 or bh < 3:
        return None
    # Flat-backdrop studio photos are already handled by the edge-support
    # scoring/refine_quad path; keep the complementary envelope hypothesis
    # (perspective-refit is applied to cluttered green-mask scenes only, where
    # the minAreaRect fallback would otherwise leave keystone distortion).
    return quad


def _green_board_quad(image_rgb: np.ndarray) -> np.ndarray | None:
    """Segment a green solder-mask PCB on a cluttered non-uniform background.

    Fallback for scenes (housings, tools, batteries, printed mats) where edge
    contours merge the board with unrelated structures.  A conservative HSV
    green-solder-mask mask (high saturation excludes teal cutting mats), close
    to bridge components, keeps sizeable board fragments and takes the
    minimum-area rotated rectangle of their union.  Returns an ordered quad or
    None when the image does not contain a board-like green area.
    """
    h, w = image_rgb.shape[:2]
    scale = min(1.0, 1000.0 / max(h, w))
    if scale < 1.0:
        small = cv2.resize(image_rgb, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        small = image_rgb
    sh, sw = small.shape[:2]
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    hue, sat = hsv[..., 0], hsv[..., 1]
    mask = ((hue >= 38) & (hue <= 92) & (sat >= 80)).astype(np.uint8) * 255
    if float(np.mean(mask > 0)) < 0.005:
        return None
    ksz = max(5, int(round(min(sh, sw) * 0.018)) | 1)
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz)))
    closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    if n <= 1:
        return None
    img_area = float(sh * sw)
    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = float(np.max(areas))
    if max_area < 0.012 * img_area:
        return None
    # Keep the largest board-coloured component plus substantial fragments of
    # the same board (components/cutouts split it); ignore tiny mat/glint blobs.
    keep = np.where(areas >= 0.18 * max_area)[0] + 1
    selected = np.isin(labels, keep)
    covered = float(np.mean(selected))
    if covered < 0.02 or covered > 0.60:
        return None
    ys, xs = np.where(selected)
    pts = np.column_stack([xs, ys]).astype(np.float32)
    (cx, cy), (rw, rh), angle = cv2.minAreaRect(pts)
    if min(rw, rh) < 12.0:
        return None
    quad0 = order_quad(cv2.boxPoints(((cx, cy), (rw, rh), angle)).astype(np.float64) / scale)
    if not is_convex_quad(quad0):
        return None
    # Fit independent side lines to remove projective keystone (minAreaRect
    # alone is affine/parallelogram-only and leaves trapezoids in the rectified
    # board frame).
    refined = _fit_quad_sides_from_mask(selected.astype(np.uint8), scale, quad0)
    return refined if refined is not None else quad0


def _quad_support(image_rgb: np.ndarray, quad: np.ndarray) -> float:
    """Mean fraction of sampled side points that hug a continuous colour edge."""
    support = 0.0
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        length = float(np.linalg.norm(b - a))
        pts = _edge_points(image_rgb, a, b, float(np.clip(0.012 * length, 4.0, 18.0)), samples=48)
        # Edge support is measured by how tightly points hug the line.
        if len(pts) >= 12:
            line = _robust_line(pts)
            if line is not None:
                support += line.inliers / 48.0
    return support / 4.0


def _green_quad_metrics(image_rgb: np.ndarray, quad: np.ndarray) -> tuple[float, float]:
    """Return (inside solder-mask purity, solder-mask recall) for a candidate quad."""
    h, w = image_rgb.shape[:2]
    scale = min(1.0, 700.0 / float(max(h, w)))
    small = cv2.resize(image_rgb, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA) if scale < 1.0 else image_rgb
    rgb = np.asarray(small, dtype=np.int16)[..., :3]
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mask = ((g - np.maximum(r, b)) > 6).astype(np.uint8)
    total = int(mask.sum())
    if total == 0:
        return 0.0, 0.0
    region = np.zeros(mask.shape, dtype=np.uint8)
    q = np.asarray(quad, dtype=np.float64) * scale
    cv2.fillPoly(region, [np.round(q).astype(np.int32)], 1)
    area = int(region.sum())
    if area == 0:
        return 0.0, 0.0
    inside = int((mask & region).sum())
    return inside / float(area), inside / float(total)


def detect_board_quad(image_rgb: np.ndarray) -> np.ndarray:
    """Detect board corners as an ordered (4, 2) float array (TL, TR, BR, BL)."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] < 3:
        raise BoardDetectionError("expected an RGB image")
    image_rgb = image_rgb[..., :3]
    candidates = _quad_candidates(image_rgb)
    bg_quad = _uniform_background_quad(image_rgb)
    if bg_quad is not None:
        # Put the flat-background hypothesis first; scoring below still compares
        # it against contour candidates on area × edge support.
        candidates.insert(0, (abs(signed_area(bg_quad)) * 1.2, bg_quad))
    green_quad = _green_board_quad(image_rgb)
    # Refine the largest candidates and keep the one whose four sides are best
    # supported by continuous sub-pixel colour gradients.  A large spurious quad
    # (for example a shadow or an inner silkscreen frame) may enclose more area
    # but has at least one side with weak support, so support is weighted much
    # more heavily than raw area.
    best_quad = None
    best_score = -1.0
    for _area, quad in candidates[:14]:
        # A real board must be fully inside the frame; touching the image border
        # almost always means background texture was closed along the frame.
        margin = 2.0
        if (
            np.any(quad[:, 0] <= margin)
            or np.any(quad[:, 1] <= margin)
            or np.any(quad[:, 0] >= image_rgb.shape[1] - 1 - margin)
            or np.any(quad[:, 1] >= image_rgb.shape[0] - 1 - margin)
        ):
            continue
        # The uniform-background hypothesis already comes from the outer mask
        # boundary; gradient refinement would pull it inward onto bevel highlights.
        is_background_candidate = bg_quad is not None and bool(np.allclose(quad, bg_quad))
        refined = quad if is_background_candidate else refine_quad(image_rgb, quad)
        # Score = enclosed area * fraction of samples that found continuous
        # parallel edge support, raised to a high power to reject quads with
        # even one weak side.
        support = _quad_support(image_rgb, refined)
        score = abs(signed_area(refined)) * (support**8)
        if score > best_score:
            best_score = score
            best_quad = refined
    def _inside_frame(quad: np.ndarray) -> bool:
        margin = 2.0
        return not (
            np.any(quad[:, 0] <= margin)
            or np.any(quad[:, 1] <= margin)
            or np.any(quad[:, 0] >= image_rgb.shape[1] - 1 - margin)
            or np.any(quad[:, 1] >= image_rgb.shape[0] - 1 - margin)
        )

    # Solder-mask validation: a green PCB must be mostly green inside its own
    # quad.  Contour candidates from a table/paper/wire scene can cover a large
    # area with strong edges but only ~5-10% green inside (the rest is
    # backdrop/cable); the colour-segmentation envelope then wins even though
    # occluded connector edges reduce its pure gradient support score.
    if green_quad is not None and _inside_frame(green_quad):
        green_purity, green_recall = _green_quad_metrics(image_rgb, green_quad)
        if best_quad is None:
            # green_quad already comes from independent side-line refit; do not
            # run gradient refine_quad again (it can lock onto connector edges).
            if _quad_support(image_rgb, green_quad) >= 0.25:
                best_quad = green_quad
        else:
            best_purity, best_recall = _green_quad_metrics(image_rgb, best_quad)
            # At least ~8% of a board photo is green solder mask (real boards
            # with many components are often only 10-20% green after opening).
            if best_purity < 0.16 and green_purity >= max(0.22, 1.5 * best_purity):
                best_quad = green_quad
    if best_quad is None:
        # Cluttered scenes (e.g. a green board inside a black housing on a
        # printed mat) can leave only border-touching contour quads; a border-
        # touching green mask is usually the cutting mat/enclosure, not a board.
        if green_quad is not None and _inside_frame(green_quad):
            if _quad_support(image_rgb, green_quad) >= 0.25:
                best_quad = green_quad
    if best_quad is not None and green_quad is not None and _inside_frame(green_quad) and not np.allclose(best_quad, green_quad):
        # Compare the solder-mask-defined quad (already perspective-refitted)
        # with the contour candidate: a large contour on a similar-colour
        # background can enclose the board yet include backdrop.
        gp, gr = _green_quad_metrics(image_rgb, green_quad)
        bp, br = _green_quad_metrics(image_rgb, best_quad)
        gs = _quad_support(image_rgb, green_quad)
        bs = _quad_support(image_rgb, best_quad)
        green_score = gp * (0.55 + 0.45 * gr) * (0.55 + 0.45 * gs)
        best_score = bp * (0.55 + 0.45 * br) * (0.55 + 0.45 * bs)
        if green_score > best_score * 1.08:
            best_quad = green_quad
    if best_quad is not None:
        # Final plausibility gate: reject side/edge-on or unrelated-object
        # quads (two or more zero-support sides, or a quad containing almost no
        # green solder mask).  Board photos in this app are top-down views.
        purity, _recall = _green_quad_metrics(image_rgb, best_quad)
        supports = [float(e["support"]) for e in assess_edge_support(image_rgb, best_quad)]
        if purity < 0.10 or sum(1 for s in supports if s < 0.05) >= 2:
            best_quad = None
    if best_quad is None:
        if not candidates:
            raise BoardDetectionError(
                "could not find a four-sided board outline automatically; supply manual corners "
                "(TL, TR, BR, BL photo pixels) or retake the photo with the whole board on a plain contrasting surface"
            )
        raise BoardDetectionError(
            "no top-down board plane detected (photo may be a side/edge view or too cluttered); "
            "open a top-down photo for corner alignment, or supply manual corners (TL, TR, BR, BL photo pixels) "
            "using the corner-placement tool"
        )
    return order_quad(best_quad)


def parse_points(text: str) -> np.ndarray:
    """Parse ``'x1,y1; x2,y2; ...'`` or ``'x1,y1 x2,y2 ...'`` into an (N,2) array."""
    cleaned = text.replace(";", " ").replace("|", " ").strip()
    values = cleaned.replace(",", " ").split()
    if len(values) % 2 != 0 or len(values) < 4:
        raise ValueError("corners must be pairs of coordinates, e.g. '120,80; 1300,110; 1250,820; 90,760'")
    arr = np.asarray([float(v) for v in values], dtype=np.float64).reshape(-1, 2)
    return arr
