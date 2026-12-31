"""Deterministic 3D part-plane detection plus validated local-LLM part hints.

The app builds an enclosure-oriented "plane model" from a calibrated top-down
photo: the PCB outline (z=0 top surface), mounting holes, and axis-aligned
footprints/heights for connectors and other tall parts.  Local CV proposes
planes from the rectified board; an optional local VLM may only *name* or
roughly locate parts.  VLM boxes are never exported as geometry: they are
snapped/validated against the deterministic image mask, marked unconfirmed and
must be checked by a human in the Planes editor.

Coordinate frame (millimetres): x right, y down from the board top-left,
z up from the board top surface.  ``z_mm`` is the bottom of a part above the
board (usually 0) and ``height_mm`` is its vertical extent; the PCB slab
occupies z in [-board_thickness_mm, 0].
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import cv2
import numpy as np

DEFAULT_BOARD_THICKNESS_MM = 1.6
# Parts/connectors are allowed to overhang the board edge/envelope (USB-A,
# headers, JST shells).  The limit is only a sanity bound for editable geometry.
OVERHANG_LIMIT_MM = 40.0
ALLOWED_KINDS = {"connector", "component", "ic", "shielded", "module", "keepout"}

KIND_COLORS = {
    "connector": "#f97316",
    "component": "#a78bfa",
    "ic": "#38bdf8",
    "shielded": "#facc15",
    "module": "#34d399",
    "keepout": "#fb7185",
}

# Practical starting heights (mm above the PCB top) for common parts.  They are
# editable in the Parts inspector and marked as estimates.
DEFAULT_HEIGHTS_MM = {
    "connector": 6.0,
    "component": 2.0,
    "ic": 1.6,
    "shielded": 4.0,
    "module": 3.0,
    "keepout": 0.0,
}


def _num(value: Any, default: float = 0.0) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _green_mask(image_rgb: np.ndarray) -> np.ndarray:
    """Solder-mask mask: green-dominant pixels (keeps dark green shadows)."""
    rgb = np.asarray(image_rgb, dtype=np.int16)[..., :3]
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return ((g - np.maximum(r, b)) > 6).astype(np.uint8) * 255


def _outline_mask(shape_hw: tuple[int, int], width_mm: float, height_mm: float, scale_x: float, scale_y: float, outline_mm: Sequence[Sequence[float]] | None) -> np.ndarray:
    h, w = shape_hw
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = outline_mm
    if not pts or len(pts) < 3:
        pts = [[0.0, 0.0], [width_mm, 0.0], [width_mm, height_mm], [0.0, height_mm]]
    arr = np.asarray([[float(p[0]) * scale_x, float(p[1]) * scale_y] for p in pts], dtype=np.float32)
    # Use the convex hull of the detailed outline for part detection so
    # connectors/parts sitting in real edge cut-outs/notches are still inside
    # the board analysis region, while background outside clipped corners stays out.
    hull = cv2.convexHull(np.round(arr).astype(np.int32))
    cv2.fillPoly(mask, [hull], 255)
    return mask


def _kind_and_height(
    blob_mask: np.ndarray,
    image_rgb: np.ndarray,
    box_mm: tuple[float, float, float, float],
    board_mm: tuple[float, float],
) -> tuple[str, str, float, float]:
    """Classify a foreground blob using deterministic colour/geometry cues."""
    x, y, w, h = box_mm
    bw, bh = board_mm
    area = w * h
    edge_dist = min(x, y, max(0.0, bw - (x + w)), max(0.0, bh - (y + h)))
    img = np.asarray(image_rgb, dtype=np.uint8)
    pix = img[blob_mask > 0]
    if pix.size == 0:
        return "component", "Component", 2.0, 0.5
    hsv = cv2.cvtColor(pix.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3)
    sat = float(hsv[:, 1].mean())
    val = float(hsv[:, 2].mean())
    aspect = max(w, h) / max(1e-6, min(w, h))
    long_side = max(w, h)
    # Tall connectors sit at the board perimeter (usually top/bottom edge);
    # internal clusters are components/modules even when they are elongated.
    if edge_dist <= 1.2 and area >= 12.0 and long_side >= 4.0 and aspect >= 1.65:
        if area >= 85.0 and aspect >= 1.5:
            return "connector", "USB-A", 12.0, 0.82
        if aspect >= 1.9 and min(w, h) <= 3.2 and long_side >= 5.5:
            return "connector", "JST / header", 6.0, 0.72
        if aspect >= 1.9 and min(w, h) <= 5.5:
            return "connector", "USB-C / micro-USB", 3.2, 0.76
        return "connector", "Connector", 6.0, 0.7
    if area >= 70.0 and aspect < 1.8:
        if val < 120.0:
            return "ic", "IC / module", 1.6, 0.66
        if sat < 95.0:
            return "shielded", "Shielded part", 4.0, 0.68
        return "module", "Module", 3.0, 0.58
    if area >= 18.0 and aspect < 1.55 and val < 115.0:
        return "ic", "IC / module", 1.6, 0.62
    if area >= 12.0 and aspect >= 1.8:
        return "module", "Part cluster", 2.0, 0.5
    return "component", "Component", 1.5, 0.5


def detect_planes(
    image_rgb: np.ndarray,
    width_mm: float,
    height_mm: float,
    scale_x: float,
    scale_y: float,
    *,
    outline_mm: Sequence[Sequence[float]] | None = None,
    holes: Sequence[dict[str, Any]] | None = None,
    min_area_mm2: float = 4.0,
) -> list[dict[str, Any]]:
    """Detect prominent non-board-coloured part blobs as editable 3D planes.

    Works on a rectified top-down board image.  Green solder mask, silkscreen
    and thin traces are rejected by colour + morphological opening; holes are
    masked out because they are exported separately as drilled circles.
    """
    rgb = np.asarray(image_rgb, dtype=np.uint8)[..., :3]
    h, w = rgb.shape[:2]
    if h < 16 or w < 16 or width_mm <= 0 or height_mm <= 0:
        return []
    sx, sy = max(1e-6, float(scale_x)), max(1e-6, float(scale_y))
    green = _green_mask(rgb)
    board_region = _outline_mask((h, w), width_mm, height_mm, sx, sy, outline_mm)
    # Erode the outline a little so background beyond cut corners is excluded.
    k_edge = max(3, int(round(0.45 * (sx + sy) / 2.0)) | 1)
    board_inner = cv2.erode(board_region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_edge, k_edge)))
    nongreen = ((green == 0) & (board_inner > 0)).astype(np.uint8) * 255
    # Exclude detected mounting holes from the part mask.
    for hole in holes or []:
        cx, cy = float(hole.get("x_mm", 0.0)) * sx, float(hole.get("y_mm", 0.0)) * sy
        r = max(2.0, (float(hole.get("diameter_mm", 0.0)) / 2.0) * max(sx, sy) * 1.25)
        cv2.circle(nongreen, (int(round(cx)), int(round(cy))), int(round(r)), 0, -1)
    # Opening removes thin silkscreen/traces and breaks accidental bridges;
    # a small closing re-joins split highlights inside a component shell.
    open_k = max(3, int(round(1.7 * (sx + sy) / 2.0)) | 1)
    close_k = max(3, int(round(0.25 * (sx + sy) / 2.0)) | 1)
    cleaned = cv2.morphologyEx(nongreen, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k)))
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned)
    candidates: list[tuple[float, dict[str, Any]]] = []
    for idx in range(1, n):
        x_px, y_px, bw_px, bh_px, area_px = (int(v) for v in stats[idx])
        if bw_px < 3 or bh_px < 3:
            continue
        x_mm, y_mm = x_px / sx, y_px / sy
        w_mm, h_mm = bw_px / sx, bh_px / sy
        area_mm2 = w_mm * h_mm
        if area_mm2 < min_area_mm2 or w_mm < 0.8 or h_mm < 0.8:
            continue
        if area_mm2 > 0.45 * width_mm * height_mm:
            continue
        touches_edge = x_px <= 1 or y_px <= 1 or x_px + bw_px >= w - 1 or y_px + bh_px >= h - 1
        if touches_edge and min(w_mm, h_mm) < 2.1:
            # Edge connectors can be partly outside the board envelope; allow a
            # narrow tall edge-touching shell (e.g. side switch/header).
            if not (
                min(w_mm, h_mm) >= 1.1
                and max(w_mm, h_mm) >= 4.0
                and max(w_mm, h_mm) / max(1e-6, min(w_mm, h_mm)) >= 1.8
            ):
                continue
        blob = (labels == idx).astype(np.uint8) * 255
        # Ignore thin fragmented strings (bare silkscreen) by fill ratio & solidity.
        contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        contour_area = float(cv2.contourArea(contour)) / (sx * sy)
        fill = contour_area / max(1e-6, area_mm2)
        hull = cv2.convexHull(contour)
        hull_area = float(cv2.contourArea(hull)) / (sx * sy)
        solidity = contour_area / max(1e-6, hull_area)
        if fill < 0.28 or solidity < 0.42:
            continue
        kind, label, height, conf = _kind_and_height(blob, rgb, (x_mm, y_mm, w_mm, h_mm), (width_mm, height_mm))
        # Clamp to board envelope.
        x0 = max(0.0, min(width_mm - 0.1, x_mm))
        y0 = max(0.0, min(height_mm - 0.1, y_mm))
        x1 = max(x0 + 0.1, min(width_mm, x_mm + w_mm))
        y1 = max(y0 + 0.1, min(height_mm, y_mm + h_mm))
        plane = {
            "id": "",
            "kind": kind,
            "label": label,
            "x_mm": round(x0, 3),
            "y_mm": round(y0, 3),
            "w_mm": round(x1 - x0, 3),
            "h_mm": round(y1 - y0, 3),
            "z_mm": 0.0,
            "height_mm": float(height),
            "confidence": round(float(conf * min(1.0, fill / 0.6)), 3),
            "source": "cv",
            "confirmed": False,
            "color": KIND_COLORS.get(kind, "#a78bfa"),
            "area_mm2": round(contour_area, 2),
        }
        # Prefer bigger, more solid blobs first; keep the list manageable.
        candidates.append((contour_area * solidity, plane))
    candidates.sort(key=lambda item: item[0], reverse=True)
    result: list[dict[str, Any]] = []
    for _score, plane in candidates[:24]:
        result.append(plane)
    for i, plane in enumerate(result, start=1):
        plane["id"] = f"P{i}"
    return result


def normalize_plane(item: dict[str, Any], width_mm: float, height_mm: float) -> dict[str, Any]:
    """Validate/normalize one plane payload; raises ValueError on bad values."""
    if not isinstance(item, dict):
        raise ValueError("each plane must be an object")
    pid = str(item.get("id") or "").strip()
    if not pid or len(pid) > 24:
        raise ValueError("plane id must be a non-empty string of at most 24 characters")
    kind = str(item.get("kind") or "component").strip().lower()
    if kind not in ALLOWED_KINDS:
        kind = "component"
    label = str(item.get("label") or "").strip()[:40] or kind.title()
    vals = {}
    for key, default in (("x_mm", 0.0), ("y_mm", 0.0), ("w_mm", 1.0), ("h_mm", 1.0), ("z_mm", 0.0), ("height_mm", DEFAULT_HEIGHTS_MM.get(kind, 2.0)), ("confidence", 0.5)):
        raw = item.get(key, default)
        try:
            v = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{pid}: {key} must be a finite number") from exc
        if not math.isfinite(v):
            raise ValueError(f"{pid}: {key} must be a finite number")
        vals[key] = v
    x, y, w, h = vals["x_mm"], vals["y_mm"], vals["w_mm"], vals["h_mm"]
    if w < 0.2 or h < 0.2:
        raise ValueError(f"{pid}: width and height must be at least 0.2 mm")
    lim = OVERHANG_LIMIT_MM
    if x < -lim or y < -lim or x + w > width_mm + lim or y + h > height_mm + lim:
        raise ValueError(f"{pid}: footprint is more than {lim:g} mm outside the {width_mm:.2f} x {height_mm:.2f} mm board envelope")
    if not (-50.0 <= vals["z_mm"] <= 100.0):
        raise ValueError(f"{pid}: z_mm must be between -50 and 100 mm")
    if not (0.0 <= vals["height_mm"] <= 100.0):
        raise ValueError(f"{pid}: height_mm must be between 0 and 100 mm")
    color = str(item.get("color") or KIND_COLORS.get(kind, "#a78bfa"))
    if not (color.startswith("#") and len(color) in (4, 7)):
        color = KIND_COLORS.get(kind, "#a78bfa")
    return {
        "id": pid,
        "kind": kind,
        "label": label,
        "x_mm": round(x, 4),
        "y_mm": round(y, 4),
        "w_mm": round(w, 4),
        "h_mm": round(h, 4),
        "z_mm": round(vals["z_mm"], 4),
        "height_mm": round(vals["height_mm"], 4),
        "confidence": round(max(0.0, min(1.0, vals["confidence"])), 3),
        "source": str(item.get("source") or "manual")[:24],
        "confirmed": bool(item.get("confirmed", False)),
        "color": color,
        "area_mm2": round(w * h, 2),
    }


def validate_plane_layout(planes: Sequence[dict[str, Any]], width_mm: float, height_mm: float) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for i, item in enumerate(planes, start=1):
        plane = normalize_plane(item, width_mm, height_mm)
        if plane["id"] in seen:
            raise ValueError(f"duplicate plane id: {plane['id']}")
        seen.add(plane["id"])
        out.append(plane)
    return out


def _hint_default_height(label: str, kind: str, box: tuple[float, float, float, float] | None = None) -> float:
    low = label.lower()
    if "usb-a" in low:
        return 12.0
    if "usb-c" in low or "micro" in low:
        return 3.2
    if "jst" in low or "header" in low:
        return 6.0
    if "inductor" in low or "shield" in low:
        return 4.0
    if "ic" in low or "chip" in low:
        return 1.6
    return float(DEFAULT_HEIGHTS_MM.get(kind, 2.0))


def merge_plane_hints(
    detected: Sequence[dict[str, Any]],
    hints: Sequence[dict[str, Any]],
    width_mm: float,
    height_mm: float,
    *,
    snap_mask: np.ndarray | None = None,
    scale_x: float = 0.0,
    scale_y: float = 0.0,
) -> list[dict[str, Any]]:
    """Merge local-VLM part hints into deterministic planes.

    A hint is only a naming/coarse-location suggestion.  If it overlaps a CV
    plane it renames/classifies that plane; otherwise its box is snapped to the
    deterministic foreground mask (if given) and kept as an unconfirmed
    ``vlm+cv`` plane.  Invalid/duplicate hints are dropped with no geometry
    side effects.
    """
    merged = [dict(p) for p in detected]
    by_id = {str(p["id"]): p for p in merged}
    next_idx = len(merged) + 1
    claimed: set[str] = set()
    vlm_added: list[dict[str, Any]] = []  # VLM-only planes added in this call (dedup)
    ordered_hints = sorted(
        [h for h in (hints or []) if isinstance(h, dict)],
        key=lambda h: -_num(h.get("confidence"), 0.55),
    )

    def _hint_box(raw: dict[str, Any]) -> tuple[float, float, float, float] | None:
        box = raw.get("bbox_mm") or raw.get("bbox")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            return None
        try:
            x0, y0, x1, y1 = (float(v) for v in box)
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in (x0, y0, x1, y1)) or x1 <= x0 or y1 <= y0:
            return None
        lim = OVERHANG_LIMIT_MM
        return max(-lim, x0), max(-lim, y0), min(width_mm + lim, x1), min(height_mm + lim, y1)

    # If a CV component merged two adjacent parts (e.g. a connector shell and a
    # neighbouring inductor), two distinct VLM boxes inside it indicate a split.
    split_ids: set[str] = set()
    parsed_hints = [(raw, _hint_box(raw)) for raw in ordered_hints]
    for plane in list(merged):
        px0, py0 = float(plane["x_mm"]), float(plane["y_mm"])
        px1, py1 = px0 + float(plane["w_mm"]), py0 + float(plane["h_mm"])
        p_area = max(1e-6, (px1 - px0) * (py1 - py0))
        group: list[tuple[float, float, float, float]] = []
        for raw, hb in parsed_hints:
            if hb is None:
                continue
            x0, y0, x1, y1 = hb
            ix0, iy0 = max(x0, px0), max(y0, py0)
            ix1, iy1 = min(x1, px1), min(y1, py1)
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            h_area = max(1e-6, (x1 - x0) * (y1 - y0))
            if inter >= 0.60 * h_area:
                group.append(hb)
        # Collapse duplicate/nested hint boxes (keep the highest-confidence,
        # largest representative); only non-overlapping hints imply a split.
        distinct: list[tuple[float, float, float, float]] = []
        for a in group:
            aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
            duplicate = False
            for b in distinct:
                bb = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
                ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
                ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
                inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
                if inter >= 0.75 * min(aa, bb):
                    duplicate = True
                    break
            if not duplicate:
                distinct.append(a)
        if len(distinct) >= 2:
            union = sum(max(0.0, (x1 - x0) * (y1 - y0)) for x0, y0, x1, y1 in distinct)
            if union >= 0.45 * p_area:
                split_ids.add(str(plane["id"]))
    if split_ids:
        merged = [p for p in merged if str(p["id"]) not in split_ids]
        by_id = {str(p["id"]): p for p in merged}

    for raw, _hb in parsed_hints:
        if not isinstance(raw, dict):
            continue
        kind = str(raw.get("kind") or "component").strip().lower()
        if kind not in ALLOWED_KINDS:
            kind = "component"
        label = str(raw.get("label") or "").strip()[:40] or kind.title()
        box = raw.get("bbox_mm") or raw.get("bbox")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        try:
            x0, y0, x1, y1 = (float(v) for v in box)
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
            continue
        if x1 <= x0 or y1 <= y0:
            continue
        lim = OVERHANG_LIMIT_MM
        x0, x1 = max(-lim, min(width_mm + lim, x0)), max(-lim, min(width_mm + lim, x1))
        y0, y1 = max(-lim, min(height_mm + lim, y0)), max(-lim, min(height_mm + lim, y1))
        if x1 - x0 < 0.3 or y1 - y0 < 0.3:
            continue
        # Snap edges to the local foreground mask gradient/coverage when available.
        if snap_mask is not None and scale_x > 0 and scale_y > 0:
            mh, mw = snap_mask.shape[:2]
            pad_x = max(1.0, 1.5 * scale_x)
            pad_y = max(1.0, 1.5 * scale_y)
            px0, py0 = max(0, int((x0) * scale_x - pad_x)), max(0, int((y0) * scale_y - pad_y))
            px1, py1 = min(mw - 1, int((x1) * scale_x + pad_x)), min(mh - 1, int((y1) * scale_y + pad_y))
            roi = snap_mask[py0:py1 + 1, px0:px1 + 1]
            ys, xs = np.where(roi > 0)
            if xs.size >= 8:
                sx0 = (px0 + float(xs.min())) / scale_x
                sx1 = (px0 + float(xs.max()) + 1.0) / scale_x
                sy0 = (py0 + float(ys.min())) / scale_y
                sy1 = (py0 + float(ys.max()) + 1.0) / scale_y
                # Only trust a snap when it stays reasonably close to the hint.
                if abs(sx0 - x0) <= 2.2 and abs(sx1 - x1) <= 2.2 and abs(sy0 - y0) <= 2.2 and abs(sy1 - y1) <= 2.2:
                    x0, y0, x1, y1 = sx0, sy0, sx1, sy1
        area = (x1 - x0) * (y1 - y0)
        best = None
        best_iou = 0.0
        for plane in merged:
            ax0, ay0 = float(plane["x_mm"]), float(plane["y_mm"])
            ax1, ay1 = ax0 + float(plane["w_mm"]), ay0 + float(plane["h_mm"])
            ix0, iy0 = max(x0, ax0), max(y0, ay0)
            ix1, iy1 = min(x1, ax1), min(y1, ay1)
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            iou = inter / max(1e-9, area + float(plane["w_mm"]) * float(plane["h_mm"]) - inter)
            if iou > best_iou:
                best_iou, best = iou, plane
        if best is not None and best_iou >= 0.25:
            bid = str(best["id"])
            if bid in claimed:
                continue
            claimed.add(bid)
            best["label"] = label
            best["kind"] = kind
            best["color"] = KIND_COLORS.get(kind, best.get("color", "#a78bfa"))
            best["height_mm"] = float(raw.get("height_mm") or _hint_default_height(label, kind, (x0, y0, x1, y1)))
            if raw.get("mount_side"):
                best["mount_side"] = str(raw["mount_side"])
            best["source"] = "vlm+cv"
            best["confirmed"] = False
            continue
        # A hint wholly inside an existing CV plane is a duplicate/sub-box of a
        # part (e.g. connector pins detected as a separate connector); skip it
        # rather than stacking two overlapping solids.
        contained = False
        for plane in merged:
            ax0, ay0 = float(plane["x_mm"]), float(plane["y_mm"])
            ax1, ay1 = ax0 + float(plane["w_mm"]), ay0 + float(plane["h_mm"])
            ix0, iy0 = max(x0, ax0), max(y0, ay0)
            ix1, iy1 = min(x1, ax1), min(y1, ay1)
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            if inter >= 0.70 * area:
                contained = True
                break
        if contained:
            continue
        # Skip hints that substantially overlap a VLM-only plane already added
        # in this call (symmetric duplicate check, e.g. an LLM emitting the same
        # connector box several times with slight variations).
        already_duplicate = False
        for prev in vlm_added:
            pax0, pay0 = float(prev["x_mm"]), float(prev["y_mm"])
            pax1 = pax0 + float(prev["w_mm"])
            pay1 = pay0 + float(prev["h_mm"])
            ix0v, iy0v = max(x0, pax0), max(y0, pay0)
            ix1v, iy1v = min(x1, pax1), min(y1, pay1)
            inter_v = max(0.0, ix1v - ix0v) * max(0.0, iy1v - iy0v)
            prev_area = max(1e-6, float(prev["w_mm"]) * float(prev["h_mm"]))
            if inter_v >= 0.60 * min(area, prev_area):
                already_duplicate = True
                break
        if already_duplicate:
            continue
        pid = f"P{next_idx}"
        while pid in by_id:
            next_idx += 1
            pid = f"P{next_idx}"
        next_idx += 1
        try:
            plane = normalize_plane(
                {
                    "id": pid,
                    "kind": kind,
                    "label": label,
                    "x_mm": x0,
                    "y_mm": y0,
                    "w_mm": x1 - x0,
                    "h_mm": y1 - y0,
                    "z_mm": float(raw.get("z_mm") or 0.0),
                    "height_mm": float(raw.get("height_mm") or _hint_default_height(label, kind, (x0, y0, x1, y1))),
                    "confidence": min(0.75, float(raw.get("confidence") or 0.55)),
                    "source": "vlm+cv",
                    "confirmed": False,
                    "color": KIND_COLORS.get(kind, "#a78bfa"),
                },
                width_mm,
                height_mm,
            )
        except (ValueError, TypeError):
            continue
        if raw.get("mount_side"):
            plane["mount_side"] = str(raw["mount_side"])
        merged.append(plane)
        by_id[pid] = plane
        vlm_added.append(plane)
    # Keep deterministic order, then any extra hints.
    return merged


def plane_corners_2d(plane: dict[str, Any]) -> list[list[float]]:
    x, y, w, h = float(plane["x_mm"]), float(plane["y_mm"]), float(plane["w_mm"]), float(plane["h_mm"])
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def foreground_hint_mask(image_rgb: np.ndarray, scale_x: float, scale_y: float) -> np.ndarray:
    """Non-substrate component mask used to snap coarse VLM boxes to pixels."""
    rgb = np.asarray(image_rgb, dtype=np.uint8)[..., :3]
    green = _green_mask(rgb)
    mask = (green == 0).astype(np.uint8) * 255
    k = max(3, int(round(1.2 * 0.5 * (float(scale_x) + float(scale_y)))) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return mask


PART_HINT_PROMPT = (
    "This is a rectified top-down photo of a small printed circuit board. Identify the main physical parts that "
    "rise above the board surface: connectors (USB-A, USB-C, micro-USB, JST/header), large ICs, inductors/shielded "
    "parts, buttons and modules. Ignore silkscreen text, traces, solder blobs, small passives and mounting holes. "
    "Return ONLY a JSON array of objects with keys: label (short name), kind (connector|ic|shielded|module|component), "
    "bbox [x0,y0,x1,y1] as integers from 0 to 1000 on the image (x right, y down), "
    "mount_side: 'edge' if the part is at the board edge and its opening/body is visible from the other side too "
    "(USB ports, JST headers, side buttons); 'top' if it is surface-mounted only visible from above (most ICs, "
    "shielded cans, top-mounted caps); 'bottom' if it appears to be a solder joint or bottom-mounted component; "
    "'through' if it is a through-hole part visible from both sides (tall electrolytic caps, through-hole headers), "
    "height_mm (estimated height above the PCB surface in mm), confidence (0..1). "
    "Do not include coordinates outside 0..1000, no prose, no markdown."
)

# Optional VLM confirmation prompt for ambiguous cross-side merge candidates
# (see PlaneProject._suggest_cross_side_merges_for_llm).
CROSS_SIDE_CONFIRM_PROMPT = (
    "You are shown two cropped images of the same PCB region. "
    "Image 1 is from the TOP side of the board. "
    "Image 2 is from the BOTTOM side of the board (flipped for alignment). "
    "Decide: are these two images showing the SAME physical component seen from "
    "opposite sides of the board? "
    "Reply with ONLY a JSON object: "
    '{"same_component": true|false, "confidence": 0.0-1.0, "reason": "one sentence"}. '
    "No prose, no markdown."
)


def parse_part_hints(text: str, width_mm: float, height_mm: float) -> list[dict[str, Any]]:
    """Parse strict-ish VLM part JSON into validated normalized hints (bbox_mm + bbox_norm).

    Only labels/kinds/coarse boxes are accepted.  Boxes are clipped to image
    bounds, sorted, and kept with ``source='vlm_hint'``; they are not final
    geometry until ``merge_plane_hints`` snaps them to pixels.
    """
    import json
    import re

    clean = re.sub(r"```(?:json)?", "", str(text or "")).strip().strip("` \n")
    items: list[Any] = []
    start, end = clean.find("["), clean.rfind("]")
    if start != -1 and end > start:
        try:
            arr = json.loads(clean[start : end + 1])
            if isinstance(arr, list):
                items = arr
        except (json.JSONDecodeError, ValueError):
            items = []
    if not items:
        # Tolerate truncated/looping responses: salvage complete JSON objects.
        for m in re.finditer(r"\{[^{}]*\}", clean):
            try:
                obj = json.loads(m.group(0))
            except (json.JSONDecodeError, ValueError):
                continue
            if isinstance(obj, dict):
                items.append(obj)
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, tuple[int, ...]]] = set()
    for item in items[:80]:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label") or "").strip()[:40]
        if not label:
            continue
        kind = str(item.get("kind") or "component").strip().lower()
        if kind not in ALLOWED_KINDS:
            kind = "component"
        box = item.get("bbox")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        try:
            x0, y0, x1, y1 = (float(v) for v in box)
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
            continue
        x0, x1 = sorted((max(0.0, min(1000.0, x0)), max(0.0, min(1000.0, x1))))
        y0, y1 = sorted((max(0.0, min(1000.0, y0)), max(0.0, min(1000.0, y1))))
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        conf = _num(item.get("confidence"), 0.55)
        key = (label.lower(), tuple(int(round(v)) for v in (x0, y0, x1, y1)))
        if key in seen:
            continue
        seen.add(key)
        entry: dict[str, Any] = {
            "label": label,
            "kind": kind,
            "bbox_norm": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
            "bbox_mm": [
                round(x0 / 1000.0 * width_mm, 3),
                round(y0 / 1000.0 * height_mm, 3),
                round(x1 / 1000.0 * width_mm, 3),
                round(y1 / 1000.0 * height_mm, 3),
            ],
            "confidence": round(max(0.0, min(1.0, conf)), 2),
            "source": "vlm_hint",
        }
        height = _num(item.get("height_mm"), 0.0)
        if 0.0 < height <= 100.0:
            entry["height_mm"] = round(height, 2)
        mount_side_raw = str(item.get("mount_side") or "").strip().lower()
        if mount_side_raw in ("top", "bottom", "edge", "through"):
            entry["mount_side"] = mount_side_raw
        out.append(entry)
    return out[:40]
