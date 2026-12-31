"""Deterministic non-rectangular board outline extraction.

The calibrated homography gives a millimetre frame and the outer rectangular
envelope (width x height).  Inside that frame, a green-solder-mask PCB can be
traced from the rectified colour image:

1. HSV green-solder-mask segmentation (components and silkscreen are excluded),
2. moderate morphological closing/opening to bridge small holes and surface
   components without moving real cut corners more than needed,
3. largest connected component -> external contour (keeps real notches and
   cut-outs while ignoring internal component holes),
4. polygonal simplification in millimetres.

When a partner image of the opposite board side is given, its solder mask is
mirrored/aligned into the first view and the two masks are fused with a union:
a component covering the solder mask on one side is filled by the opposite
side, while a real cut-out/edge connector that is non-green on both sides
stays cut out.  Detected component boxes are passed in as optional metadata so
the result records which connectors sit in traced cut-outs.  No language model
is involved in this geometry.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import cv2
import numpy as np


def rectangle_outline(width_mm: float, height_mm: float) -> list[list[float]]:
    """Clockwise (in the y-down board frame) rectangle as polygon vertices."""
    return [[0.0, 0.0], [float(width_mm), 0.0], [float(width_mm), float(height_mm)], [0.0, float(height_mm)]]


def polygon_signed_area(points: Sequence[Sequence[float]]) -> float:
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(p) < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def normalize_outline_mm(points: Sequence[Sequence[float]]) -> list[list[float]]:
    """Return finite clockwise vertices in the board frame (y down)."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    p = p[np.all(np.isfinite(p), axis=1)]
    if len(p) < 3:
        return []
    if polygon_signed_area(p) < 0:
        p = p[::-1].copy()
    return [[float(round(x, 4)), float(round(y, 4))] for x, y in p]


PLAN_TRANSFORMS = ("same", "flipx", "flipy", "rot180")


def transform_plan_mask(mask: np.ndarray, mode: str) -> np.ndarray:
    """Return a partner (bottom) mask mapped into the primary view frame."""
    if mode == "flipx":
        return np.ascontiguousarray(mask[:, ::-1])
    if mode == "flipy":
        return np.ascontiguousarray(mask[::-1, :])
    if mode == "rot180":
        return np.ascontiguousarray(mask[::-1, ::-1])
    return mask


def transform_plan_points(points: Sequence[Sequence[float]], mode: str, width_mm: float, height_mm: float) -> list[list[float]]:
    """Map a polygon/point list through the same dihedral transform as the mask."""
    out: list[list[float]] = []
    for pt in points:
        x, y = float(pt[0]), float(pt[1])
        if mode == "flipx":
            x = width_mm - x
        elif mode == "flipy":
            y = height_mm - y
        elif mode == "rot180":
            x, y = width_mm - x, height_mm - y
        out.append([x, y])
    return out


def transform_plan_boxes(boxes: Sequence[dict[str, Any]], mode: str, width_mm: float, height_mm: float) -> list[dict[str, Any]]:
    """Map axis-aligned feature boxes through the mask transform (keeps box axis alignment)."""
    out: list[dict[str, Any]] = []
    for f in boxes:
        g = dict(f)
        x, y = float(g.get("x_mm", 0.0)), float(g.get("y_mm", 0.0))
        w, h = float(g.get("w_mm", 0.0)), float(g.get("h_mm", 0.0))
        if mode == "flipx":
            x = width_mm - (x + w)
        elif mode == "flipy":
            y = height_mm - (y + h)
        elif mode == "rot180":
            x = width_mm - (x + w)
            y = height_mm - (y + h)
        g["x_mm"], g["y_mm"] = round(x, 4), round(y, 4)
        out.append(g)
    return out


def point_in_polygon(x_mm: float, y_mm: float, polygon_mm: Sequence[Sequence[float]], *, margin_mm: float = 0.0) -> bool:
    """Even-odd point-in-polygon test in board millimetres."""
    p = np.asarray(polygon_mm, dtype=np.float64).reshape(-1, 2)
    if len(p) < 3:
        return False
    x, y = float(x_mm), float(y_mm)
    inside = False
    j = len(p) - 1
    for i in range(len(p)):
        xi, yi = float(p[i, 0]), float(p[i, 1])
        xj, yj = float(p[j, 0]), float(p[j, 1])
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-15) + xi):
            inside = not inside
        j = i
    if inside or margin_mm <= 0:
        return inside
    # Allow points within margin of any polygon edge.
    for i in range(len(p)):
        a, b = p[i], p[(i + 1) % len(p)]
        ab = b - a
        denom = float(np.dot(ab, ab))
        t = 0.0 if denom < 1e-12 else float(np.clip(np.dot(np.array([x, y]) - a, ab) / denom, 0.0, 1.0))
        closest = a + t * ab
        if float(np.hypot(x - closest[0], y - closest[1])) <= margin_mm:
            return True
    return False


def triangulate_polygon_2d(points: Sequence[Sequence[float]]) -> list[tuple[int, int, int]]:
    """Ear-clip a simple polygon into triangles (handles concave outlines)."""
    n = len(points)
    if n < 3:
        return []
    idx = list(range(n))
    area = 0.0
    for i in range(n):
        x1, y1 = float(points[i][0]), float(points[i][1])
        x2, y2 = float(points[(i + 1) % n][0]), float(points[(i + 1) % n][1])
        area += x1 * y2 - x2 * y1
    if area < 0:
        idx.reverse()

    def cross(a: int, b: int, c: int) -> float:
        ax, ay = float(points[a][0]), float(points[a][1])
        bx, by = float(points[b][0]), float(points[b][1])
        cx, cy = float(points[c][0]), float(points[c][1])
        return (bx - ax) * (cy - by) - (by - ay) * (cx - bx)

    def point_in_tri(p: int, a: int, b: int, c: int) -> bool:
        px, py = float(points[p][0]), float(points[p][1])
        for q in (a, b, c):
            if abs(px - float(points[q][0])) < 1e-9 and abs(py - float(points[q][1])) < 1e-9:
                return False
        d1 = cross(a, b, p)
        d2 = cross(b, c, p)
        d3 = cross(c, a, p)
        eps = 1e-9
        return (d1 > eps and d2 > eps and d3 > eps) or (d1 < -eps and d2 < -eps and d3 < -eps)

    tris: list[tuple[int, int, int]] = []
    guard = 0
    while len(idx) > 3 and guard < 4 * n * n:
        guard += 1
        ear = False
        m = len(idx)
        for k in range(m):
            i0, i1, i2 = idx[(k - 1) % m], idx[k], idx[(k + 1) % m]
            if cross(i0, i1, i2) <= 1e-10:
                continue
            if any(point_in_tri(j, i0, i1, i2) for j in idx if j not in (i0, i1, i2)):
                continue
            tris.append((i0, i1, i2))
            idx.pop(k)
            ear = True
            break
        if not ear:
            break
    if len(idx) == 3:
        tris.append((idx[0], idx[1], idx[2]))
    elif len(idx) > 3:
        for k in range(1, len(idx) - 1):
            tris.append((idx[0], idx[k], idx[k + 1]))
    return tris


def _solder_mask(image_rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(image_rgb, dtype=np.uint8)[..., :3]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return ((hue >= 32) & (hue <= 95) & (sat >= 75) & (val >= 25)).astype(np.uint8) * 255


def _align_partner_mask(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    ppm: float,
    *,
    alignment_bonus: dict[str, float] | None = None,
) -> tuple[np.ndarray, str, float]:
    """Pick the mirror/flip of a partner (bottom) view that best matches the top mask.

    Silhouette IoU alone is ambiguous for nearly symmetric boards, so callers
    may add a small ``alignment_bonus`` per transform from matched mounting
    holes / connector boxes (computed in millimetres).
    """
    if mask_b.shape != mask_a.shape:
        mask_b = cv2.resize(mask_b, (mask_a.shape[1], mask_a.shape[0]), interpolation=cv2.INTER_NEAREST)
    k = max(3, int(round(1.2 * ppm)) | 1)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    a = cv2.morphologyEx(mask_a, cv2.MORPH_CLOSE, kern) > 0
    best_name, best_mask, best_score = "same", mask_b, -1e9
    bonus = alignment_bonus or {}
    for name in PLAN_TRANSFORMS:
        cand = transform_plan_mask(mask_b, name)
        c = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, kern) > 0
        inter = float((a & c).sum())
        union = float((a | c).sum())
        iou = inter / max(1.0, union)
        score = iou + float(bonus.get(name, 0.0))
        if score > best_score:
            best_name, best_mask, best_score = name, cand, score
    return best_mask, best_name, best_score


def _remove_short_and_collinear(points: list[list[float]], min_edge_mm: float, collinear_deg: float = 7.0) -> list[list[float]]:
    pts = [[float(x), float(y)] for x, y in points]
    changed = True
    while changed and len(pts) > 3:
        changed = False
        n = len(pts)
        # Drop very short edges.
        for i in range(n):
            j = (i + 1) % n
            if float(np.hypot(pts[j][0] - pts[i][0], pts[j][1] - pts[i][1])) < min_edge_mm:
                pts.pop(i)
                changed = True
                break
        if changed:
            continue
        # Drop near-collinear middle vertices.
        n = len(pts)
        for i in range(n):
            a, b, c = pts[(i - 1) % n], pts[i], pts[(i + 1) % n]
            v1 = np.array([b[0] - a[0], b[1] - a[1]])
            v2 = np.array([c[0] - b[0], c[1] - b[1]])
            n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            if n1 < 1e-9 or n2 < 1e-9:
                pts.pop(i)
                changed = True
                break
            cosang = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
            turn = float(np.degrees(np.arccos(cosang)))
            cross = v1[0] * v2[1] - v1[1] * v2[0]
            interior_turn = 180.0 - turn if cross >= 0 else 180.0 - turn
            # Straight continuation has v1 and v2 parallel in the same direction:
            # the turn from v1 to v2 is ~0 degrees.
            if turn <= collinear_deg:
                pts.pop(i)
                changed = True
                break
    return pts


def _concave_count(polygon: Sequence[Sequence[float]]) -> int:
    p = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    n = len(p)
    if n < 4:
        return 0
    signs: list[float] = []
    for i in range(n):
        a, b, c = p[(i - 1) % n], p[i], p[(i + 1) % n]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        signs.append(cross)
    # Clockwise in y-down frame gives positive turns for convex corners; count
    # strong turns of the opposite sign that exceed 25 degrees.
    concave = 0
    for i, cross in enumerate(signs):
        a, b, c = p[(i - 1) % n], p[i], p[(i + 1) % n]
        v1, v2 = b - a, c - b
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if n1 < 1e-9 or n2 < 1e-9:
            continue
        ang = float(np.degrees(np.arcsin(np.clip(cross / (n1 * n2), -1.0, 1.0))))
        if ang < -25.0:
            concave += 1
    return concave


def detect_board_polygon(
    image_rgb: np.ndarray,
    width_mm: float,
    height_mm: float,
    scale_x: float,
    scale_y: float,
    *,
    close_mm: float = 2.2,
    simplify_fraction: float = 0.0045,
    simplify_min_mm: float = 0.26,
    min_edge_mm: float = 0.45,
    partner_image_rgb: np.ndarray | None = None,
    partner_align: str = "auto",
    alignment_bonus: dict[str, float] | None = None,
    component_boxes_mm: Sequence[dict[str, Any]] | None = None,
    seed_bbox_mm: Sequence[float] | None = None,
) -> dict[str, Any] | None:
    """Trace a detailed (concave-capable) PCB outer polygon in the envelope.

    Real cut corners and notches are preserved: the green-solder-mask outer
    contour is traced with a small morphological close/open, simplified to a
    sub-millimetre tolerance and cleaned of tiny collinear edges.  When a partner image of the opposite side is supplied
    (top + bottom), the partner mask is mirrored to best overlap the first
    view and the masks are fused before tracing, filling occlusions that only
    appear on one side while preserving cut-outs that are absent on both sides.
    Detected component boxes (already mapped into the primary view) are used to
    report which connectors sit in traced edge cut-outs.  A coarse
    ``seed_bbox_mm`` hint (from a validated VLM outline bbox) only restricts
    which green solder-mask pixels are eligible; the polygon itself is still
    traced deterministically from the photo mask.

    The result is clipped to ``[0, width_mm] x [0, height_mm]`` and keeps the
    deterministic mm frame used by calibration, holes and exports.
    """
    rgb = np.asarray(image_rgb, dtype=np.uint8)[..., :3]
    H, W = rgb.shape[:2]
    if H < 16 or W < 16 or width_mm <= 0 or height_mm <= 0:
        return None
    mask = _solder_mask(rgb)
    green_fraction = float(np.mean(mask > 0))
    if green_fraction < 0.08 or green_fraction > 0.97:
        return None
    ppm = 0.5 * (float(scale_x) + float(scale_y))
    fused = False
    alignment = "none"
    if partner_image_rgb is not None:
        prgb = np.asarray(partner_image_rgb, dtype=np.uint8)[..., :3]
        if prgb.ndim == 3 and prgb.shape[0] >= 16 and prgb.shape[1] >= 16:
            pm = _solder_mask(prgb)
            if np.mean(pm > 0) >= 0.05:
                if partner_align != "auto":
                    pm = transform_plan_mask(pm, partner_align)
                    if pm.shape != mask.shape:
                        pm = cv2.resize(pm, (W, H), interpolation=cv2.INTER_NEAREST)
                    alignment = partner_align
                else:
                    pm, alignment, _score = _align_partner_mask(mask, pm, ppm, alignment_bonus=alignment_bonus)
                if pm.shape == mask.shape:
                    # Joint top+bottom board material: solder mask visible on
                    # either side owns the pixel; only regions hidden on BOTH
                    # sides remain cut-outs (e.g. an edge-connector cut-out).
                    mask = mask | pm
                    fused = True
    # A fused mask already rejects one-sided occlusions, so it can use a
    # tighter close kernel that preserves connector cut-outs.
    raw_union = mask.copy()
    component_diag: dict[str, Any] = {"filled": [], "snapped": []}
    if component_boxes_mm:
        ys_raw, xs_raw = np.where(raw_union > 0)
        if xs_raw.size >= 3:
            hull = cv2.convexHull(np.column_stack([xs_raw, ys_raw]).astype(np.int32))
            hull_mask = np.zeros((H, W), dtype=np.uint8)
            cv2.fillPoly(hull_mask, [hull], 255)
            hull_area = float((hull_mask > 0).sum())

            def _box_mask(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
                m = np.zeros((H, W), dtype=np.uint8)
                px0 = max(0, min(W - 1, int(round(max(0.0, x0) * scale_x))))
                py0 = max(0, min(H - 1, int(round(max(0.0, y0) * scale_y))))
                px1 = max(px0 + 1, min(W, int(round(min(width_mm, x1) * scale_x))))
                py1 = max(py0 + 1, min(H, int(round(min(height_mm, y1) * scale_y))))
                m[py0:py1, px0:px1] = 255
                return cv2.bitwise_and(m, hull_mask)

            parsed: list[dict[str, Any]] = []
            for box in component_boxes_mm:
                if not isinstance(box, dict):
                    continue
                try:
                    x0, y0, x1, y1 = (float(box.get(k, 0.0)) for k in ("x0", "y0", "x1", "y1"))
                except (TypeError, ValueError):
                    continue
                if not all(math.isfinite(v) for v in (x0, y0, x1, y1)) or x1 <= x0 or y1 <= y0:
                    continue
                cx0, cy0 = max(0.0, x0), max(0.0, y0)
                cx1, cy1 = min(width_mm, x1), min(height_mm, y1)
                if cx1 <= cx0 or cy1 <= cy0:
                    continue
                bmask = _box_mask(cx0, cy0, cx1, cy1)
                area = float((bmask > 0).sum())
                if area <= 0 or area > 0.45 * hull_area:
                    continue
                green_frac = float((cv2.bitwise_and(bmask, raw_union) > 0).sum()) / area
                kind = str(box.get("kind", "component") or "component").lower()
                label = str(box.get("label", "") or "")
                low = label.lower()
                is_connector = kind == "connector" or "usb" in low or "jst" in low
                edge_touch = x0 <= 0.4 or y0 <= 0.4 or x1 >= width_mm - 0.4 or y1 >= height_mm - 0.4
                cutout = bool(is_connector and edge_touch and green_frac < 0.42 and area <= 0.32 * hull_area)
                parsed.append({
                    "id": str(box.get("id", "")), "label": label, "kind": kind,
                    "x0": cx0, "y0": cy0, "x1": cx1, "y1": cy1,
                    "mask": bmask, "area": area, "green_frac": green_frac,
                    "is_connector": is_connector, "cutout": cutout,
                })

            # Overlapping top/bottom detections of the same physical connector
            # are one cut-out candidate: prefer the first (top) representative.
            cutout_items: list[dict[str, Any]] = []
            for item in parsed:
                if not item["cutout"]:
                    continue
                dup = False
                for kept in cutout_items:
                    inter = int((cv2.bitwise_and(item["mask"], kept["mask"]) > 0).sum())
                    union = int((cv2.bitwise_or(item["mask"], kept["mask"]) > 0).sum())
                    if inter / max(1, union) >= 0.30:
                        dup = True
                        break
                if not dup:
                    cutout_items.append(item)
            cutout_union = np.zeros((H, W), dtype=np.uint8)
            for item in cutout_items:
                cutout_union = cv2.bitwise_or(cutout_union, item["mask"])

            work = raw_union.copy()
            # 1) Fill board material under detected components/connectors that
            #    sit ON the board (supported by visible solder mask around their
            #    footprint).  Genuine edge cut-out connectors are handled next.
            for item in parsed:
                if item["cutout"] or item["green_frac"] < 0.08 or item["area"] > 0.35 * hull_area:
                    continue
                fill = cv2.bitwise_and(item["mask"], cv2.bitwise_not(cutout_union))
                newly = int((cv2.bitwise_and(fill, cv2.bitwise_not(work)) > 0).sum())
                if newly > 0:
                    work[fill > 0] = 255
                    component_diag["filled"].append({
                        "id": item["id"], "label": item["label"], "kind": item["kind"],
                        "added_mm2": round(newly / max(1e-9, scale_x * scale_y), 3),
                    })
            # 2) Snap/define connector cut-outs with detected edge connector
            #    boxes: the footprint bounds the cut-out.  Non-board pixels
            #    inside the footprint corridor (footprint expanded by 3 mm)
            #    but outside all connector boxes are treated as board (removes
            #    connector shadows and lets a tighter LLM box narrow a loose
            #    mask cut-out).
            snap_margin_mm = 3.0
            for item in cutout_items:
                ex0, ey0 = item["x0"] - snap_margin_mm, item["y0"] - snap_margin_mm
                ex1, ey1 = item["x1"] + snap_margin_mm, item["y1"] + snap_margin_mm
                corridor = _box_mask(ex0, ey0, ex1, ey1)
                corridor = cv2.bitwise_and(corridor, cv2.bitwise_not(cutout_union))
                snap_fill = cv2.bitwise_and(corridor, cv2.bitwise_not(work))
                newly = int((snap_fill > 0).sum())
                if newly > 0:
                    work[snap_fill > 0] = 255
                    component_diag["snapped"].append({
                        "id": item["id"], "label": item["label"],
                        "removed_cutout_mm2": round(newly / max(1e-9, scale_x * scale_y), 3),
                    })
            mask = work
    seed_used = False
    if seed_bbox_mm is not None and len(seed_bbox_mm) == 4:
        try:
            sx0, sx1 = sorted((float(seed_bbox_mm[0]), float(seed_bbox_mm[2])))
            sy0, sy1 = sorted((float(seed_bbox_mm[1]), float(seed_bbox_mm[3])))
        except (TypeError, ValueError):
            sx0 = sy0 = sx1 = sy1 = 0.0
        if all(math.isfinite(v) for v in (sx0, sy0, sx1, sy1)) and sx1 > sx0 and sy1 > sy0:
            expand = max(2.0, 0.05 * max(width_mm, height_mm))
            px0 = max(0, min(W - 1, int(round((sx0 - expand) * scale_x))))
            py0 = max(0, min(H - 1, int(round((sy0 - expand) * scale_y))))
            px1 = max(px0 + 1, min(W, int(round((sx1 + expand) * scale_x))))
            py1 = max(py0 + 1, min(H, int(round((sy1 + expand) * scale_y))))
            seed_mask = np.zeros((H, W), dtype=np.uint8)
            seed_mask[py0:py1, px0:px1] = 255
            before_area = float((mask > 0).sum())
            seeded = cv2.bitwise_and(mask, seed_mask)
            seeded_area = float((seeded > 0).sum())
            if seeded_area >= max(0.12 * W * H, 0.25 * before_area):
                mask = seeded
                seed_used = True
    eff_close_mm = min(float(close_mm), 1.05) if fused else float(close_mm)
    k_close = max(3, int(round(eff_close_mm * 2.0 * ppm)) | 1)
    k_open = max(3, int(round(0.3 * 2.0 * ppm)) | 1)
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)))
    closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open)))
    # Fill enclosed holes/noise inside the biggest component; only open notches
    # connected to the outside survive as board cut-outs.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    if n <= 1:
        return None
    idx = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    comp_area = float(stats[idx, cv2.CC_STAT_AREA])
    envelope_area = float(W * H)
    if comp_area < 0.20 * envelope_area:
        return None
    comp = (labels == idx).astype(np.uint8) * 255
    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    peri = float(cv2.arcLength(largest, True))
    if peri < 20.0:
        return None
    base_eps = max(simplify_min_mm * ppm, simplify_fraction * peri)
    # Adapt simplification slightly toward 18–40 reviewable vertices while
    # keeping the geometry tight; cap iterations for safety.
    approx = cv2.approxPolyDP(largest, base_eps, True).reshape(-1, 2).astype(np.float64)
    for _ in range(6):
        if len(approx) > 44:
            base_eps *= 1.18
            approx = cv2.approxPolyDP(largest, base_eps, True).reshape(-1, 2).astype(np.float64)
        elif len(approx) < 12 and base_eps > simplify_min_mm * ppm * 0.7:
            base_eps *= 0.88
            approx = cv2.approxPolyDP(largest, base_eps, True).reshape(-1, 2).astype(np.float64)
        else:
            break
    if len(approx) < 3 or len(approx) > 80:
        approx = cv2.convexHull(largest).reshape(-1, 2).astype(np.float64)
    mm = np.column_stack([approx[:, 0] / max(1e-9, scale_x), approx[:, 1] / max(1e-9, scale_y)])
    mm[:, 0] = np.clip(mm[:, 0], 0.0, float(width_mm))
    mm[:, 1] = np.clip(mm[:, 1], 0.0, float(height_mm))
    pts = [[float(x), float(y)] for x, y in mm]
    pts = _remove_short_and_collinear(pts, min_edge_mm=min_edge_mm)
    polygon = normalize_outline_mm(pts)
    if len(polygon) < 3:
        return None
    if not polygon_is_simple(polygon):
        hull_pts = cv2.convexHull(largest).reshape(-1, 2).astype(np.float64)
        hull_mm = np.column_stack([hull_pts[:, 0] / max(1e-9, scale_x), hull_pts[:, 1] / max(1e-9, scale_y)])
        polygon = normalize_outline_mm([[float(np.clip(x, 0, width_mm)), float(np.clip(y, 0, height_mm))] for x, y in hull_mm])
        if len(polygon) < 3:
            return None
    area = abs(polygon_signed_area(polygon))
    rect_area = float(width_mm) * float(height_mm)
    area_ratio = area / max(1e-9, rect_area)
    if area_ratio < 0.35:
        return None
    is_rectangular = bool(len(polygon) == 4 and area_ratio >= 0.985)
    # Component-aware diagnostics: which detected connectors/parts overlap an
    # edge notch/cut-out of the traced board?  This makes the component input
    # to the PCB geometry explicit and inspectable (UI/evidence/project JSON).
    cutout_boxes: list[dict[str, Any]] = []
    for box in component_boxes_mm or []:
        try:
            x0, y0, x1, y1 = (float(box.get(k, 0.0)) for k in ("x0", "y0", "x1", "y1"))
        except (TypeError, ValueError):
            continue
        if x1 <= x0 or y1 <= y0:
            continue
        # Sample a small grid inside the box: look for pixels outside the board
        # polygon but inside the calibrated envelope and away from the simple
        # corner background.
        xs = np.linspace(x0, x1, 7)[1:-1]
        ys = np.linspace(y0, y1, 7)[1:-1]
        outside = 0
        total = 0
        for yy in ys:
            for xx in xs:
                if not (0.0 <= xx <= width_mm and 0.0 <= yy <= height_mm):
                    continue
                total += 1
                if not point_in_polygon(float(xx), float(yy), polygon):
                    outside += 1
        frac = outside / total if total else 0.0
        kind = str(box.get("kind", "component"))
        if total and ((kind == "connector" and frac >= 0.12) or frac >= 0.6):
            item = {
                "id": str(box.get("id", "")),
                "label": str(box.get("label", "")),
                "kind": str(box.get("kind", "component")),
                "outside_fraction": round(frac, 3),
            }
            cutout_boxes.append(item)
    return {
        "method": ("fused_green_solder_mask_detailed_contour" if fused else "green_solder_mask_detailed_contour"),
        "polygon_mm": polygon,
        "area_mm2": round(float(area), 3),
        "area_ratio": round(float(area_ratio), 4),
        "vertex_count": int(len(polygon)),
        "concave_count": int(_concave_count(polygon)),
        "green_fraction": round(green_fraction, 4),
        "is_rectangular": is_rectangular,
        "fused": fused,
        "partner_alignment": alignment,
        "seed_bbox_used": seed_used,
        "cutout_components": cutout_boxes,
        "component_fill": component_diag["filled"],
        "cutout_snap": component_diag["snapped"],
    }

def _segments_intersect(a1, a2, b1, b2) -> bool:
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    o1, o2 = orient(a1, a2, b1), orient(a1, a2, b2)
    o3, o4 = orient(b1, b2, a1), orient(b1, b2, a2)
    return (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0)


def polygon_is_simple(points_mm: Sequence[Sequence[float]]) -> bool:
    """Return False when two non-adjacent outline edges cross."""
    p = np.asarray(points_mm, dtype=np.float64).reshape(-1, 2)
    n = len(p)
    if n < 3:
        return False
    for i in range(n):
        a1, a2 = p[i], p[(i + 1) % n]
        for j in range(i + 1, n):
            if j == i or (j + 1) % n == i or (i + 1) % n == j:
                continue
            if _segments_intersect(a1, a2, p[j], p[(j + 1) % n]):
                return False
    return True
