"""Multi-view orthographic plane project (top/bottom/front/back/left/right).

Planes are the orthographic faces of the board assembly gathered from
separate photos (top PCB view, bottom PCB view, front/edge view, right/edge
view, ...). This module handles:

- importing photos and auto/manual role assignment,
- deterministic per-view processing:
  * top/bottom plan views: calibrated board rectification + outline + part /
    connector boxes + mounting holes (reusing the main pipeline),
  * side views: paper-background silhouette segmentation + normalized polygon
    outline (editable in the UI),
- projecting top-view connector footprints onto front/back/left/right side
  planes as enclosure wall cutouts (exact horizontal position from the top
  plane; height / vertical alignment editable),
- optional local-VLM hints (view role + coarse connector boxes / bboxes) that
  are validated/snapped and never become raw final geometry,
- per-view SVG/DXF export (outline + connector/feature layers) and project
  JSON/OBJ/ports export for CAD.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import shutil
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from PIL import Image, ImageOps

from .axis_guides import (
    ROLE_LOCAL_AXES,
    apply_affine,
    axis_scale_translation,
    compute_guide_correction,
    is_identity,
    project_guide,
    side_content_rect,
    transform_guides,
    validate_guides,
    view_guide_matrix,
)
from .geometry import apply_homography, image_to_board, image_to_board_homography, solve_board_dimensions
from .imaging import enhance_board_image
from .models import Measurement
from .mesh3d import build_project_meshes, export_3mf, export_glb, export_stl
from .outline import BoardDetectionError, detect_board_quad
from .pipeline import load_image_rgb, reconstruct
from .planes import ALLOWED_KINDS, KIND_COLORS, OVERHANG_LIMIT_MM, detect_planes, merge_plane_hints, validate_plane_layout
from .shape import (
    PLAN_TRANSFORMS,
    _align_partner_mask,
    _solder_mask,
    detect_board_polygon,
    normalize_outline_mm,
    triangulate_polygon_2d,
    polygon_is_simple,
    polygon_signed_area,
    transform_plan_boxes,
    transform_plan_mask,
    transform_plan_points,
)

SCHEMA = "suwmairka.plane_project.v1"
SIDE_GEOMETRY_VERSION = 2
SIDE_MAPPING_VERSION = 1
PLANE_PAD_MM = 20.0
OUTLINE_EDIT_MARGIN_MM = PLANE_PAD_MM
ROLES = ("top", "bottom", "front", "back", "left", "right")
PLAN_ROLES = ("top", "bottom")
SIDE_ROLES = ("front", "back", "left", "right")
ROLE_COLORS = {
    "top": "#22c55e",
    "bottom": "#16a34a",
    "front": "#38bdf8",
    "back": "#0ea5e9",
    "left": "#a78bfa",
    "right": "#f472b6",
}


def _dhash64(gray: np.ndarray) -> int:
    """64-bit difference hash for near-duplicate photo warnings."""
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (small[:, 1:] > small[:, :-1]).reshape(-1)
    value = 0
    for i, bit in enumerate(bits[:64]):
        if bit:
            value |= 1 << i
    return value


def photo_quality(path: str | Path) -> dict[str, Any]:
    """Quick deterministic quality fingerprint (no LLM) used in the Photos step."""
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            rgb = np.asarray(im, dtype=np.uint8)
    except Exception:  # noqa: BLE001
        return {"width": 0, "height": 0, "sharpness": 0.0, "dhash": "", "ok": False}
    h, w = rgb.shape[:2]
    scale = min(1.0, 900.0 / float(max(h, w)))
    sm = cv2.resize(rgb, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA) if scale < 1.0 else rgb
    gray = cv2.cvtColor(sm, cv2.COLOR_RGB2GRAY)
    sharp = float(cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F).var()) if gray.size else 0.0
    size = float(getattr(path, "stat")().st_size) if isinstance(path, Path) else 0.0
    return {
        "width": int(w),
        "height": int(h),
        "sharpness": round(sharp, 1),
        "dhash": f"{_dhash64(gray):016x}",
        "bytes": size,
        "ok": True,
    }


def _hamming_hex(a: str, b: str) -> int:
    try:
        return bin(int(a, 16) ^ int(b, 16)).count("1")
    except (TypeError, ValueError):
        return 999


def plane_dims(role: str, width_mm: float, depth_mm: float, height_mm: float) -> tuple[float, float]:
    role = role if role in ROLES else "top"
    if role in PLAN_ROLES:
        return float(width_mm), float(depth_mm)
    if role in ("front", "back"):
        return float(width_mm), float(height_mm)
    return float(depth_mm), float(height_mm)


def rectangle_outline(w: float, h: float) -> list[list[float]]:
    return [[0.0, 0.0], [round(w, 4), 0.0], [round(w, 4), round(h, 4)], [0.0, round(h, 4)]]


def normalize_polygon_mm(
    points: Sequence[Sequence[float]], w: float, h: float, *, margin_mm: float = 0.0,
) -> list[list[float]]:
    arr = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    margin = max(0.0, float(margin_mm))
    arr[:, 0] = np.clip(arr[:, 0], -margin, w + margin)
    arr[:, 1] = np.clip(arr[:, 1], -margin, h + margin)
    if len(arr) >= 3:
        x, y = arr[:, 0], arr[:, 1]
        area = 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
        if abs(area) < 0.02 * w * h:
            return rectangle_outline(w, h)
        if area < 0:
            arr = arr[::-1]
    else:
        return rectangle_outline(w, h)
    return [[round(float(x), 3), round(float(y), 3)] for x, y in arr]


def fit_outline_to_board(
    points: Sequence[Sequence[float]], width_mm: float, height_mm: float,
) -> list[list[float]]:
    """Scale/translate a polygon so its extents match the board size exactly."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(p) < 3:
        return rectangle_outline(width_mm, height_mm)
    xmin, ymin = p[:, 0].min(), p[:, 1].min()
    xmax, ymax = p[:, 0].max(), p[:, 1].max()
    span_x, span_y = float(xmax - xmin), float(ymax - ymin)
    w, h = float(width_mm), float(height_mm)
    sx = w / span_x if span_x > 1e-6 else 1.0
    sy = h / span_y if span_y > 1e-6 else 1.0
    fitted = np.column_stack([(p[:, 0] - xmin) * sx, (p[:, 1] - ymin) * sy])
    fitted[:, 0] = np.clip(fitted[:, 0], 0.0, w)
    fitted[:, 1] = np.clip(fitted[:, 1], 0.0, h)
    return [[round(float(x), 4), round(float(y), 4)] for x, y in fitted]


def measure_outline_mm(points: Sequence[Sequence[float]]) -> dict[str, Any]:
    """Calculated edge lengths / bounds of an outline in plane millimetres."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(p) < 2:
        return {
            "edges_mm": [], "perimeter_mm": 0.0, "width_mm": 0.0,
            "height_mm": 0.0, "area_mm2": 0.0, "x_min_mm": 0.0,
            "y_min_mm": 0.0, "x_max_mm": 0.0, "y_max_mm": 0.0,
        }
    edges = []
    for i in range(len(p)):
        a, b = p[i], p[(i + 1) % len(p)]
        edges.append(round(float(np.hypot(b[0] - a[0], b[1] - a[1])), 3))
    area = abs(0.5 * float(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))))
    xmin, ymin = float(p[:, 0].min()), float(p[:, 1].min())
    xmax, ymax = float(p[:, 0].max()), float(p[:, 1].max())
    return {
        "edges_mm": edges,
        "perimeter_mm": round(float(sum(edges)), 3),
        "width_mm": round(xmax - xmin, 3),
        "height_mm": round(ymax - ymin, 3),
        "area_mm2": round(area, 3),
        "x_min_mm": round(xmin, 3), "y_min_mm": round(ymin, 3),
        "x_max_mm": round(xmax, 3), "y_max_mm": round(ymax, 3),
    }


# ---------------------------------------------------------------------------
# Deterministic side-view segmentation
# ---------------------------------------------------------------------------


def _paper_segmentation(image_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (foreground mask, object bbox x0,y0,x1,y1) on paper-backed views."""
    rgb = np.asarray(image_rgb, dtype=np.uint8)[..., :3]
    h, w = rgb.shape[:2]
    scale = min(1.0, 900.0 / float(max(h, w)))
    sm = cv2.resize(rgb, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else rgb
    sh, sw = sm.shape[:2]
    hsv = cv2.cvtColor(sm, cv2.COLOR_RGB2HSV)
    v, s = hsv[..., 2], hsv[..., 1]
    bright = ((v > 160) & (s < 105)).astype(np.uint8) * 255
    k_open = max(5, int(min(sh, sw) * 0.012) | 1)
    paper = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((k_open, k_open), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(paper)
    if n <= 1:
        return None
    img_area = float(sh * sw)
    comps = [i for i in range(1, n) if stats[i, 4] >= 0.015 * img_area]
    if not comps:
        return None
    # Largest bright component(s) should be a real paper sheet, not thin grid lines.
    largest = max(float(stats[i, 4]) for i in comps) / img_area
    if largest < 0.035:
        return None
    paper_mask = np.isin(lab, comps).astype(np.uint8) * 255
    ys, xs = np.where(paper_mask > 0)
    hull = cv2.convexHull(np.column_stack([xs, ys]).astype(np.int32))
    hull_mask = np.zeros((sh, sw), dtype=np.uint8)
    cv2.fillPoly(hull_mask, [hull], 255)
    k_edge = max(5, int(min(sh, sw) * 0.018) | 1)
    hull_mask = cv2.erode(hull_mask, np.ones((k_edge, k_edge), np.uint8))
    cols = sm[paper_mask > 0]
    med = np.median(cols, axis=0)
    dist = np.linalg.norm(sm.astype(np.int16) - med.astype(np.int16), axis=2)
    paper_like = (dist < 42.0) | ((v > 165) & (s < 105))
    fg = ((~paper_like) & (hull_mask > 0)).astype(np.uint8) * 255
    k = max(3, int(min(sh, sw) * 0.004) | 1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((k * 3, k * 3), np.uint8))
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(fg)
    if n2 <= 1:
        return None
    paper_area = float(max(1, len(xs)))
    keep = [i for i in range(1, n2) if st2[i, 4] >= 0.006 * paper_area]
    if not keep:
        return None
    mask = np.isin(lab2, keep).astype(np.uint8) * 255
    ys2, xs2 = np.where(mask > 0)
    if len(xs2) < 20:
        return None
    bbox = (int(xs2.min()), int(ys2.min()), int(xs2.max()), int(ys2.max()))
    if bbox[2] - bbox[0] < 10 or bbox[3] - bbox[1] < 10:
        return None
    # Reject foreground that is nearly the whole paper sheet (threshold failure).
    if (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) > 0.92 * sw * sh:
        return None
    if scale < 1.0:
        mask_full = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        sx = w / float(sw)
        sy = h / float(sh)
        bbox = (int(bbox[0] * sx), int(bbox[1] * sy), int(bbox[2] * sx), int(bbox[3] * sy))
        return mask_full, np.asarray(bbox)
    return mask, np.asarray(bbox)


def _grabcut_fallback(image_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Fallback for unpapered cutting-mat scenes (e.g. desktop side views)."""
    rgb = np.asarray(image_rgb, dtype=np.uint8)[..., :3]
    h, w = rgb.shape[:2]
    scale = min(1.0, 700.0 / float(max(h, w)))
    sm = cv2.resize(rgb, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else rgb
    sh, sw = sm.shape[:2]
    mask = np.zeros((sh, sw), np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    # Center band rectangle containing typical side-view assembly.
    rect = (int(sw * 0.12), int(sh * 0.22), int(sw * 0.76), int(sh * 0.55))
    try:
        cv2.grabCut(cv2.cvtColor(sm, cv2.COLOR_RGB2BGR), mask, rect, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg)
    if n <= 1:
        return None
    idx = 1 + int(np.argmax(stats[1:, 4]))
    if stats[idx, 4] < 0.02 * sh * sw:
        return None
    comp = (lab == idx).astype(np.uint8) * 255
    ys, xs = np.where(comp > 0)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    if scale < 1.0:
        comp = cv2.resize(comp, (w, h), interpolation=cv2.INTER_NEAREST)
        sx, sy = w / float(sw), h / float(sh)
        bbox = (int(bbox[0] * sx), int(bbox[1] * sy), int(bbox[2] * sx), int(bbox[3] * sy))
    return comp, np.asarray(bbox)


def _side_object_mask(image_rgb: np.ndarray) -> dict[str, Any] | None:
    """Foreground mask for edge-on side photos (PCB edge + connectors).

    Side photos are usually shot on white paper over a green cutting mat.  The
    generic paper segmentation can include the white sheet or mat shadows as
    part of the silhouette, which ruins both the side outline and z-axis
    calibration.  Here the bright low-saturation paper and the green mat/grid
    are treated as background; dark/metal/coloured board and connectors stay.
    """
    rgb = np.asarray(image_rgb, dtype=np.uint8)[..., :3]
    h, w = rgb.shape[:2]
    if h < 20 or w < 20:
        return None
    scale = min(1.0, 1400.0 / float(max(h, w)))
    sm = cv2.resize(rgb, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA) if scale < 1.0 else rgb
    sh, sw = sm.shape[:2]
    hsv = cv2.cvtColor(sm, cv2.COLOR_RGB2HSV)
    H = hsv[..., 0].astype(np.int16)
    S = hsv[..., 1].astype(np.int16)
    V = hsv[..., 2].astype(np.int16)
    # White paper/grid and the teal cutting mat are background.  Keep the
    # mat saturation bounded so the higher-saturation green PCB edge is kept.
    white = ((V > 135) & (S < 62)) | ((V > 95) & (S < 38))
    mat = (H >= 66) & (H <= 98) & (S >= 25) & (S <= 108) & (V >= 60) & (V <= 200)
    bg_candidate = (white | mat).astype(np.uint8)
    nb, lb, sb, _ = cv2.connectedComponentsWithStats(bg_candidate)
    if nb > 1:
        big_bg = [i for i in range(1, nb) if int(sb[i, cv2.CC_STAT_AREA]) >= 0.012 * sh * sw]
        if big_bg:
            bg_candidate = np.isin(lb, big_bg).astype(np.uint8)
    fg = (1 - bg_candidate).astype(np.uint8)
    k = max(3, int(round(min(sh, sw) * 0.004)) | 1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k * 3, k * 3)))
    n, lab, stats, _cent = cv2.connectedComponentsWithStats(fg)
    if n <= 1:
        return None
    min_area = max(40, int(0.0012 * sh * sw))
    comps: list[tuple[int, int]] = []
    for i in range(1, n):
        x0, y0 = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP])
        x1 = x0 + int(stats[i, cv2.CC_STAT_WIDTH])
        y1 = y0 + int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        # Matte/table edges and dark monitor bars touching several image
        # borders are not part of the PCB assembly.
        border_touches = int(x0 <= 2) + int(y0 <= 2) + int(x1 >= sw - 2) + int(y1 >= sh - 2)
        if border_touches >= 2:
            continue
        comps.append((i, area))
    if not comps:
        return None
    # Keep the main connected assembly (largest component) plus sizeable
    # fragments close to it (a connector shell can be separated by 1-2 px).
    main_idx, main_area = max(comps, key=lambda item: item[1])
    if main_area < 0.002 * sh * sw:
        return None
    mx0, my0 = int(stats[main_idx, cv2.CC_STAT_LEFT]), int(stats[main_idx, cv2.CC_STAT_TOP])
    mx1 = mx0 + int(stats[main_idx, cv2.CC_STAT_WIDTH])
    my1 = my0 + int(stats[main_idx, cv2.CC_STAT_HEIGHT])
    margin_x = max(12, int(0.06 * (mx1 - mx0)))
    margin_y = max(12, int(0.30 * (my1 - my0)))
    keep = [main_idx]
    for i, area in comps:
        if i == main_idx or area > main_area * 1.5:
            continue
        x0, y0 = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP])
        x1 = x0 + int(stats[i, cv2.CC_STAT_WIDTH])
        y1 = y0 + int(stats[i, cv2.CC_STAT_HEIGHT])
        if x1 >= mx0 - margin_x and x0 <= mx1 + margin_x and y1 >= my0 - margin_y and y0 <= my1 + margin_y:
            keep.append(i)
    mask_sm = np.isin(lab, keep).astype(np.uint8) * 255
    ys, xs = np.where(mask_sm > 0)
    if len(xs) < 20:
        return None
    bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    if scale < 1.0:
        mask_full = cv2.resize(mask_sm, (w, h), interpolation=cv2.INTER_NEAREST)
        sx, sy = w / float(sw), h / float(sh)
        bbox = [int(bbox[0] * sx), int(bbox[1] * sy), int(bbox[2] * sx), int(bbox[3] * sy)]
        return {"mask": mask_full, "bbox": bbox, "scale": 1.0}
    return {"mask": mask_sm, "bbox": bbox, "scale": 1.0}


def segment_profile(image_rgb: np.ndarray) -> dict[str, Any]:
    """Extract an envelope polygon from a side/edge photo with optional fallback."""
    rgb = np.asarray(image_rgb, dtype=np.uint8)[..., :3]
    h, w = rgb.shape[:2]
    result = _paper_segmentation(rgb)
    method = "paper_foreground"
    if result is None:
        result = _grabcut_fallback(rgb)
        method = "grabcut_foreground"
    if result is None:
        return {
            "method": "rectangle_fallback",
            "mask": np.zeros((h, w), dtype=np.uint8),
            "bbox": [0, 0, w - 1, h - 1],
            "confidence": 0.2,
        }
    mask, bbox = result
    return {"method": method, "mask": mask, "bbox": [int(v) for v in bbox], "confidence": 0.7 if method == "paper_foreground" else 0.45}


def _rotate_norm_bbox(box: Sequence[float], k: int, flip_h: bool = False) -> list[float]:
    x0, y0, x1, y1 = (float(v) for v in box)
    k %= 4
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    if flip_h:
        pts = [(1.0 - u, v) for u, v in pts]
    if k == 1:  # np.rot90 CCW: (u,v) -> (v, 1-u)
        pts = [(v, 1.0 - u) for u, v in pts]
    elif k == 2:
        pts = [(1.0 - u, 1.0 - v) for u, v in pts]
    elif k == 3:
        pts = [(1.0 - v, u) for u, v in pts]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return [max(0.0, min(xs)), max(0.0, min(ys)), min(1.0, max(xs)), min(1.0, max(ys))]


def _detect_side_slab_band(
    mask: np.ndarray, bbox: Sequence[int], *, expected_thickness_px: float,
) -> tuple[int, int, int] | None:
    """Locate the PCB edge slab band in a side-view foreground mask.

    Returns (top_row, bottom_row, thickness_px) for the contiguous full-width
    band around the widest silhouette row, choosing the band closest to the
    expected board thickness when several thresholds fit.
    """
    x0, y0, x1, y1 = (int(v) for v in bbox)
    m = mask > 0
    if x1 < x0 or y1 < y0:
        return None
    row_ext = np.zeros(max(1, y1 - y0 + 1), dtype=np.float32)
    for idx, y in enumerate(range(y0, y1 + 1)):
        xs = np.where(m[y])[0]
        if len(xs):
            row_ext[idx] = float(xs.max() - xs.min() + 1)
    max_ext = float(row_ext.max()) if row_ext.size else 0.0
    if max_ext <= 0:
        return None
    peak = int(row_ext.argmax())
    best: tuple[float, int, int, int] | None = None
    for th in (0.84, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98):
        idx_band = np.where(row_ext >= th * max_ext)[0]
        if not len(idx_band):
            continue
        for run in np.split(idx_band, np.where(np.diff(idx_band) > 1)[0] + 1):
            if not (run[0] <= peak <= run[-1]):
                continue
            length = int(run[-1] - run[0] + 1)
            if length < 2:
                continue
            score = abs(float(length) - float(expected_thickness_px))
            if best is None or score < best[0]:
                best = (score, int(run[0] + y0), int(run[-1] + y0), length)
    if best is None:
        return None
    return best[1], best[2], best[3]


def _process_side_view(
    image_rgb: np.ndarray,
    role: str,
    W: float,
    D: float,
    H: float,
    out_dir: Path,
    rotation_deg: int = 0,
    outline_bbox_norm: Sequence[float] | None = None,
    flip_h: bool = False,
    board_thickness_mm: float = 1.6,
    board_top_z_mm: float = 0.0,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    img = np.asarray(image_rgb, dtype=np.uint8)[..., :3]
    if rotation_deg % 360:
        img = np.ascontiguousarray(np.rot90(img, k=(rotation_deg // 90)))
    seg = segment_profile(img)
    side_seg = _side_object_mask(img)
    if side_seg is not None:
        seg = {**seg, "mask": side_seg["mask"], "bbox": side_seg["bbox"]}
    Himg, Wimg = img.shape[:2]
    bbox = seg["bbox"]
    used_llm_bbox = False
    if seg["method"] == "rectangle_fallback" and outline_bbox_norm and len(outline_bbox_norm) == 4:
        # Deterministic silhouette failed (unusual background).  Use the
        # validated LLM bbox hint only as a starting crop; the polygon stays a
        # deterministic axis-aligned starting outline the user can edit.
        try:
            box_rot = _rotate_norm_bbox(outline_bbox_norm, int(rotation_deg // 90), flip_h)
            hx0, hy0, hx1, hy1 = (int(round(v * s)) for v, s in zip(box_rot, (Wimg, Himg, Wimg, Himg)))
            if hx1 - hx0 >= 20 and hy1 - hy0 >= 20:
                bbox = [max(0, hx0), max(0, hy0), min(Wimg - 1, hx1), min(Himg - 1, hy1)]
                seg = {**seg, "method": "llm_bbox_fallback", "confidence": 0.35}
                used_llm_bbox = True
        except (TypeError, ValueError):
            pass
    x0, y0, x1, y1 = bbox
    bw, bh = max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)
    local_w, local_h = plane_dims(role, W, D, H)
    mask = seg["mask"]
    # Build a polygon from the significant foreground pixels (convex envelope +
    # simplified contour so manual vertex edits make sense).
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    poly_px: list[tuple[float, float]] = []
    if contours:
        pts = np.vstack([c.reshape(-1, 2) for c in contours if cv2.contourArea(c) >= 0.004 * bw * bh])
        if len(pts) >= 3:
            hull = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2)
            peri = float(cv2.arcLength(hull.reshape(-1, 1, 2), True))
            eps = max(1.5, 0.012 * peri)
            approx = cv2.approxPolyDP(hull.reshape(-1, 1, 2), eps, True).reshape(-1, 2)
            if 3 <= len(approx) <= 40:
                poly_px = [(float(px), float(py)) for px, py in approx]
    if not poly_px:
        poly_px = [(0.0, 0.0), (float(Wimg), 0.0), (float(Wimg), float(Himg)), (0.0, float(Himg))]
    # Crop a padded bbox so the outline has some margin; plane_content_rect_px
    # maps this crop into the plane image (possibly extending outside it).
    pad_x = max(2.0, 0.04 * bw)
    pad_y = max(2.0, 0.04 * bh)
    cx0, cy0 = max(0.0, x0 - pad_x), max(0.0, y0 - pad_y)
    cx1, cy1 = min(float(Wimg), x1 + pad_x), min(float(Himg), y1 + pad_y)
    source_bbox_px = [int(round(cx0)), int(round(cy0)), int(round(cx1)), int(round(cy1))]
    target_w = 1100
    target_h = max(120, int(round(target_w * local_h / max(1e-6, local_w))))
    expected_slab_px = max(2.0, float(board_thickness_mm) * (bw / max(1e-6, local_w)))
    band = _detect_side_slab_band(mask, bbox, expected_thickness_px=expected_slab_px)
    slab_calibrated = False
    if band is not None:
        slab_top, slab_bottom, slab_len = band
        ratio = slab_len / max(1e-6, expected_slab_px)
        # A uniform rectangle block has no measurable PCB slab band: keep the
        # aspect-preserving fallback for those images.
        slab_calibrated = slab_len < 0.55 * bh and 0.45 <= ratio <= 1.9
    if slab_calibrated:
        # Physically calibrated wall frame: preserve camera pixel aspect, map
        # the assembly width to the wall length, and anchor the PCB slab top to
        # the board-top line (y = H - board_top_z).  Board slab/battery/wires
        # then extend below the wall frame and stay visible in the padded canvas.
        src_w = max(1.0, float(x1 - x0 + 1))
        sx = target_w / src_w
        z_ref = max(0.0, min(float(local_h), float(board_top_z_mm)))
        base_y_mm = float(local_h) - z_ref
        base_y_px = base_y_mm * target_h / max(1e-6, local_h)
        M = np.array([
            [sx, 0.0, -float(x0) * sx],
            [0.0, sx, base_y_px - float(slab_top) * sx],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        plane_img = cv2.warpAffine(
            img, M[:2], (target_w, target_h), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(238, 238, 234),
        )
        bx0, by0, bx1, by1 = source_bbox_px
        plane_content_rect = [
            round((float(bx0) - x0) * sx, 3),
            round(base_y_px + (float(by0) - slab_top) * sx, 3),
            round((float(bx1) - x0) * sx, 3),
            round(base_y_px + (float(by1) - slab_top) * sx, 3),
        ]
        mm_per_src_px = local_w / src_w
        poly_mm = [
            [(px - x0) * mm_per_src_px,
             base_y_mm + (py - slab_top) * mm_per_src_px]
            for px, py in poly_px
        ]
        outline = normalize_polygon_mm(poly_mm, local_w, local_h)
        scale_note = (
            "side photo uniformly scaled to the wall width and anchored at the measured PCB slab top; "
            "board slab/battery extend below the wall frame in the padded canvas"
        )
    else:
        # Fallback for uncalibrated silhouettes (e.g. a plain rectangular block):
        # preserve the camera image aspect ratio and bottom-align the crop.
        cw, ch = max(1.0, cx1 - cx0), max(1.0, cy1 - cy0)
        fit_scale = min(target_w / cw, target_h / ch)
        draw_w = max(1, min(target_w, int(round(cw * fit_scale))))
        draw_h = max(1, min(target_h, int(round(ch * fit_scale))))
        offset_x = (target_w - draw_w) // 2
        offset_y = target_h - draw_h
        mm_per_src_x = (draw_w / cw) * local_w / target_w
        mm_per_src_y = (draw_h / ch) * local_h / target_h
        poly_mm = [
            [offset_x * local_w / target_w + (px - cx0) * mm_per_src_x,
             offset_y * local_h / target_h + (py - cy0) * mm_per_src_y]
            for px, py in poly_px
        ]
        outline = normalize_polygon_mm(poly_mm, local_w, local_h)
        crop = img[int(round(cy0)):int(round(cy1)), int(round(cx0)):int(round(cx1))]
        crop_resized = cv2.resize(crop, (draw_w, draw_h), interpolation=cv2.INTER_AREA)
        plane_img = np.full((target_h, target_w, 3), (238, 238, 234), dtype=np.uint8)
        plane_img[offset_y:offset_y + draw_h, offset_x:offset_x + draw_w] = crop_resized
        plane_content_rect = [int(offset_x), int(offset_y), int(offset_x + draw_w), int(offset_y + draw_h)]
        scale_note = "side silhouette uniformly fitted (aspect preserved, bottom aligned) to the wall envelope; horizontal scale follows role envelope dimension, vertical height is the editable project height"
    plane_path = out_dir / "plane.png"
    Image.fromarray(plane_img).save(plane_path)
    return {
        "method": seg["method"],
        "confidence": seg["confidence"],
        "rotation_deg": int(rotation_deg % 360),
        "outline_mm": outline,
        "plane_image": str(plane_path),
        "image_px": [target_w, target_h],
        "source_bbox_px": source_bbox_px,
        "plane_content_rect_px": plane_content_rect,
        "llm_bbox_used": used_llm_bbox,
        "scale_note": scale_note,
    }


# ---------------------------------------------------------------------------
# Project store / processing
# ---------------------------------------------------------------------------


def _write_padded_plane_photo(
    plan_img: np.ndarray,
    quad: np.ndarray,
    width_mm: float,
    depth_mm: float,
    ppm: tuple[float, float],
    out_dir: Path,
    *,
    pad_mm: float = PLANE_PAD_MM,
) -> dict[str, Any]:
    """Warp the original plan photo into a padded board-mm frame.

    The regular rectified plane image stops at the board envelope, so pixels
    outside the PCB edge (connector overhangs, shadows, surrounding table) are
    cropped away.  Parts editing needs those pixels to align connectors that
    stick out of the board.  Uses the same calibration homography, extended by
    ``pad_mm`` on every side.
    """
    try:
        px_x, px_y = float(ppm[0]), float(ppm[1])
        if px_x <= 0 or px_y <= 0:
            px_x, px_y = 20.0, 20.0
        pad_px_x = max(1, int(round(pad_mm * px_x)))
        pad_px_y = max(1, int(round(pad_mm * px_y)))
        H_img_to_board = image_to_board_homography(np.asarray(quad, dtype=np.float64), width_mm, depth_mm)
        S = np.array([
            [px_x, 0.0, pad_px_x],
            [0.0, px_y, pad_px_y],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        M = S @ H_img_to_board
        out_w = int(round(width_mm * px_x)) + 2 * pad_px_x
        out_h = int(round(depth_mm * px_y)) + 2 * pad_px_y
        padded = cv2.warpPerspective(
            np.asarray(plan_img, dtype=np.uint8),
            M,
            (out_w, out_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(238, 238, 234),
        )
        try:
            enhanced, _ = enhance_board_image(padded)
            if enhanced is not None and enhanced.shape[:2] == padded.shape[:2]:
                padded = enhanced
        except Exception:
            pass
        path = out_dir / "plane_padded.png"
        Image.fromarray(padded).save(path)
        return {
            "padded_plane_image": str(path),
            "padded_origin_mm": [round(-pad_mm, 3), round(-pad_mm, 3)],
            "padded_size_mm": [round(width_mm + 2 * pad_mm, 3), round(depth_mm + 2 * pad_mm, 3)],
            "padded_px_per_mm": [px_x, px_y],
        }
    except Exception:
        return {}


def _view_outline_quality(plane_img: str | Path, outline: Sequence[Sequence[float]], features: Sequence[dict[str, Any]], width_mm: float, depth_mm: float) -> dict[str, Any]:
    """Deterministic quality score for a plan-view outline candidate."""
    try:
        img = np.asarray(Image.open(plane_img).convert("RGB"), dtype=np.uint8)
    except OSError:
        return {"overall": 0.0, "board_fill": 0.0, "green_fraction": 0.0, "sharpness": 0.0}
    h, w = img.shape[:2]
    if h < 4 or w < 4:
        return {"overall": 0.0, "board_fill": 0.0, "green_fraction": 0.0, "sharpness": 0.0}
    green = _solder_mask(img) > 0
    poly = [[float(x) / max(1e-6, width_mm) * w, float(y) / max(1e-6, depth_mm) * h] for x, y in (outline or [])]
    poly_mask = np.zeros((h, w), dtype=np.uint8)
    if len(poly) >= 3:
        cv2.fillPoly(poly_mask, [np.round(np.asarray(poly)).astype(np.int32)], 255)
    pm = poly_mask > 0
    board_fill = float((green & pm).sum()) / max(1.0, float(pm.sum())) if pm.any() else 0.0
    green_fraction = float(green.mean())
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    sharp_raw = float(cv2.Laplacian(gray, cv2.CV_32F).var()) if gray.size else 0.0
    sharp_norm = float(min(1.0, math.log1p(max(0.0, sharp_raw)) / math.log1p(2000.0)))
    # Non-green pixels inside the board are component occlusions/solder/metal;
    # fill ratio rewards a clean, well-visible board side.
    overall = 0.55 * board_fill + 0.25 * sharp_norm + 0.20 * green_fraction
    return {
        "overall": round(float(overall), 4),
        "board_fill": round(float(board_fill), 4),
        "green_fraction": round(float(green_fraction), 4),
        "sharpness": round(sharp_raw, 1),
        "features": len(features or []),
    }


def side_orientation_delta(
    old_rot: int, old_flip: bool, new_rot: int, new_flip: bool,
) -> tuple[bool, bool] | None:
    """Return (mirror_x, mirror_y) between two displayed side orientations.

    The side transform is flip_h first, then np.rot90(rotation_deg // 90) CCW.
    None means the images differ by an axis swap rather than mirrors.
    """
    def _matrix(rot: int, flip: bool) -> np.ndarray:
        k = (int(rot) % 360) // 90
        f = np.diag([-1.0 if flip else 1.0, 1.0])
        r = np.eye(2)
        for _ in range(k):
            r = np.array([[0.0, 1.0], [-1.0, 0.0]]) @ r
        return r @ f

    delta = _matrix(new_rot, new_flip) @ np.linalg.inv(_matrix(old_rot, old_flip))
    if abs(float(delta[0, 1])) > 1e-6 or abs(float(delta[1, 0])) > 1e-6:
        return None
    return bool(delta[0, 0] < 0), bool(delta[1, 1] < 0)


def wall_u_interval(
    role: str,
    W: float,
    D: float,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    flipped: bool = False,
) -> tuple[float, float, float]:
    """Raw wall-u interval for a top-view world box.

    The nominal convention is the physical exterior view of each wall:
      front (observer y<0 looking +y): screen right = -X -> u = W - x
      back  (observer y>D looking -y): screen right = +X -> u = x
      right (observer x>W looking -x): screen right = -Y -> u = D - y
      left  (observer x<0 looking +x): screen right = +Y -> u = y
    ``flipped=True`` complements the interval (the displayed side image has
    its horizontal axis reversed relative to the nominal wall view).
    Returns (u0, u1, wall_length) with u0 <= u1.
    """
    if role == "front":
        u0, u1, lw = W - (x + w), W - x, W
    elif role == "back":
        u0, u1, lw = x, x + w, W
    elif role == "right":
        u0, u1, lw = D - (y + h), D - y, D
    else:  # left
        u0, u1, lw = y, y + h, D
    if flipped:
        u0, u1 = lw - u1, lw - u0
    return min(u0, u1), max(u0, u1), lw


def wall_u_to_world_axis(
    role: str,
    W: float,
    D: float,
    u0: float,
    uw: float,
    *,
    flipped: bool = False,
) -> tuple[float, float]:
    """Inverse of :func:`wall_u_interval` along the wall's horizontal axis.

    Returns ``(coordinate, length)`` where coordinate is top-world X for
    front/back and top-world Y for left/right.
    """
    lw = W if role in ("front", "back") else D
    u1 = u0 + uw
    if flipped:
        u0, u1 = lw - u1, lw - u0
    if role == "front":
        return W - u1, uw
    if role == "back":
        return u0, uw
    if role == "right":
        return D - u1, uw
    return u0, uw  # left


class PlaneProject:
    """Editable multi-view plane project stored in memory + project.json."""

    def __init__(
        self,
        work_dir: str | Path,
        *,
        width_mm: float = 55.0,
        depth_mm: float = 18.0,
        height_mm: float = 12.0,
        board_top_z_mm: float = 0.0,
        board_thickness_mm: float = 1.6,
    ) -> None:
        self.dir = Path(work_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.id = uuid.uuid4().hex[:12]
        self.width_mm = float(width_mm)
        self.depth_mm = float(depth_mm)
        self.height_mm = float(height_mm)
        self.board_top_z_mm = float(board_top_z_mm)
        self.board_thickness_mm = float(board_thickness_mm)
        self.guidance: list[dict[str, Any]] = []
        self.views: list[dict[str, Any]] = []
        self.next_view_id = 1
        self.next_feature_id = 1
        self.hints: dict[str, Any] = {}
        self.llm_log: list[dict[str, Any]] = []
        # Manual cross-view component identity overrides.  Keys are
        # "<view_id>:<feature_id>" so they survive reloads and manual adds.
        self.manual_joins: list[list[str]] = []
        self.manual_splits: list[list[str]] = []
        self.part_walls: dict[str, str] = {}
        self.side_measurements: list[dict[str, Any]] = []
        self.thickness_measured_mm: float | None = None

    # -- serialization -------------------------------------------------------

    def _relative_paths(self, value: Any) -> Any:
        base = str(self.dir.resolve())
        if isinstance(value, dict):
            return {k: self._relative_paths(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self._relative_paths(v) for v in value]
        if isinstance(value, str) and value.startswith(base + os.sep):
            return Path(os.path.relpath(value, base)).as_posix()
        return value

    def to_dict(self) -> dict[str, Any]:
        data = {
            "schema": SCHEMA,
            "id": self.id,
            "width_mm": self.width_mm,
            "depth_mm": self.depth_mm,
            "height_mm": self.height_mm,
            "board_top_z_mm": self.board_top_z_mm,
            "board_thickness_mm": self.board_thickness_mm,
            "thickness_source": "FR4 default 1.6 mm (editable)" if abs(self.board_thickness_mm - 1.6) < 1e-6 else "user/caliper",
            "views": self.views,
            "joint_parts": self.joint_parts(),
            "manual_joins": self.manual_joins,
            "manual_splits": self.manual_splits,
            "part_walls": self.part_walls,
            "side_measurements": self.side_measurements,
            "thickness_measured_mm": self.thickness_measured_mm,
            "guidance": self.guidance,
            "hints": self.hints,
            "llm_log": self.llm_log,
        }
        return self._relative_paths(data)

    def save(self) -> Path:
        path = self.dir / "project.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
        return path

    @classmethod
    def from_dict(cls, data: dict[str, Any], work_dir: str | Path) -> "PlaneProject":
        obj = cls(
            work_dir,
            width_mm=float(data.get("width_mm", 55.0)),
            depth_mm=float(data.get("depth_mm", 18.0)),
            height_mm=float(data.get("height_mm", 12.0)),
            board_top_z_mm=float(data.get("board_top_z_mm", 0.0)),
            board_thickness_mm=float(data.get("board_thickness_mm", 1.6)),
        )
        obj.id = str(data.get("id") or obj.id)
        obj.views = [dict(v) for v in data.get("views", [])]
        base = Path(work_dir)
        path_keys = ("photo", "plane_image", "padded_plane_image", "llm_input", "clean_image", "oriented_photo", "source_image")
        for v in obj.views:
            for key in path_keys:
                val = v.get(key)
                if isinstance(val, str) and val and not os.path.isabs(val) and "://" not in val:
                    candidate = (base / val).resolve()
                    if candidate.is_file() or candidate.parent.exists():
                        v[key] = str(candidate)
        obj.hints = dict(data.get("hints") or {})
        obj.llm_log = list(data.get("llm_log") or [])
        obj.guidance = list(data.get("guidance") or [])
        obj.manual_joins = [[str(k) for k in group] for group in (data.get("manual_joins") or []) if isinstance(group, list)]
        obj.manual_splits = [[str(k) for k in pair] for pair in (data.get("manual_splits") or []) if isinstance(pair, list) and len(pair) >= 2]
        obj.part_walls = {
            str(k): str(v) for k, v in (data.get("part_walls") or {}).items()
            if str(v) in SIDE_ROLES or str(v) == "none"
        }
        obj.side_measurements = [dict(m) for m in (data.get("side_measurements") or []) if isinstance(m, dict)]
        tm = data.get("thickness_measured_mm")
        obj.thickness_measured_mm = float(tm) if isinstance(tm, (int, float)) else None
        ids = [int(v.get("n", 0)) for v in obj.views if str(v.get("id", "")).startswith("V")]
        obj.next_view_id = max(ids + [0]) + 1
        fid = 1
        for v in obj.views:
            for f in v.get("features") or []:
                fid = max(fid, int(f.get("n", 0)) + 1)
        obj.next_feature_id = fid
        for v in obj.views:
            if v.get("role") in PLAN_ROLES:
                v["processed"] = bool(v.get("processed"))
        return obj

    # -- view management -----------------------------------------------------

    def add_photo(self, path: str | Path, *, role: str | None = None) -> dict[str, Any]:
        src = Path(path).expanduser()
        if not src.is_file():
            raise FileNotFoundError(src)
        vid = f"V{self.next_view_id}"
        self.next_view_id += 1
        vdir = self.dir / "views" / vid
        vdir.mkdir(parents=True, exist_ok=True)
        imported = vdir / ("source" + (src.suffix.lower() or ".img"))
        if imported.resolve() != src.resolve():
            shutil.copy2(src, imported)
        image = load_image_rgb(imported)
        h, w = image.shape[:2]
        view = {
            "id": vid,
            "n": int(vid[1:]),
            "photo": str(imported),
            "name": src.name,
            "image_size_px": [int(w), int(h)],
            "role": role if role in ROLES else "unknown",
            "role_source": "manual" if role in ROLES else "auto",
            "rotation_deg": 0,
            "flip_h": False,
            "orientation_source": "auto",
            "offset_mm": [0.0, 0.0],
            "scale_fix": 1.0,
            "processed": False,
            "status": "pending",
            "method": "",
            "outline_mm": [],
            "outline_source": "auto",
            "shared_outline": False,
            "llm_input": "",
            "clean_image": "",
            "plane_image": "",
            "image_px": [int(w), int(h)],
            "features": [],
            "board": None,
            "preprocess": {},
            "metrics": {},
        }
        view["photo_quality"] = photo_quality(imported)
        view["duplicate_of"] = None
        self.views.append(view)
        self.refresh_photo_checks()
        return view

    def view(self, view_id: str) -> dict[str, Any]:
        for v in self.views:
            if v["id"] == view_id:
                return v
        raise KeyError(view_id)

    def refresh_photo_checks(self) -> None:
        """Recompute duplicate/quality links between imported photos."""
        for v in self.views:
            if not isinstance(v.get("photo_quality"), dict) or not v["photo_quality"].get("dhash"):
                v["photo_quality"] = photo_quality(v.get("photo", ""))
            v["duplicate_of"] = None
        for i, a in enumerate(self.views):
            qa = a.get("photo_quality") or {}
            if not qa.get("dhash"):
                continue
            for b in self.views[:i]:
                qb = b.get("photo_quality") or {}
                if not qb.get("dhash"):
                    continue
                # Close perceptual hash and compatible aspect ratio -> likely duplicate.
                ar_a = qa["width"] / max(1.0, qa["height"])
                ar_b = qb["width"] / max(1.0, qb["height"])
                if _hamming_hex(qa["dhash"], qb["dhash"]) <= 4 and abs(ar_a - ar_b) < 0.08:
                    a["duplicate_of"] = b["id"]
                    break

    def set_photo_role(self, view_id: str, role: str) -> None:
        """Assign/clear the plane label of an imported photo before analysis."""
        v = self.view(view_id)
        role = str(role or "unknown").lower()
        if role in ("auto", "unknown", ""):
            new_role, source = "unknown", "auto"
        elif role in ROLES:
            new_role, source = role, "manual"
        else:
            raise ValueError(f"role must be one of {ROLES}")
        changed = new_role != v.get("role")
        v["role"] = new_role
        v["role_source"] = source
        if changed:
            v.pop("wall_u_flipped", None)
        if changed and v.get("processed"):
            v.update({
                "processed": False,
                "status": "pending",
                "outline_mm": [],
                "features": [],
                "board": None,
                "plane_image": "",
                "padded_plane_image": "",
                "llm_input": "",
                "clean_image": "",
                "shared_outline": False,
                "outline_source": "auto",
            })
        self.save()

    def oriented_photo_path(self, view_id: str, *, max_side: int = 1600) -> str:
        """Return a photo preview file with this view's rotation/flip applied.

        Photos-tab orientation edits are persisted on the view and reused by
        Analyze (deterministic preprocessing + cleaned LLM input).  This helper
        gives the Photos preview the same upright orientation before analysis.
        """
        v = self.view(view_id)
        key = f"{int(v.get('rotation_deg') or 0) % 360}:{bool(v.get('flip_h'))}:{int(max_side)}"
        path = self.dir / "views" / v["id"] / "photo_oriented.jpg"
        if v.get("oriented_photo_key") != key or not path.is_file():
            img = load_image_rgb(v["photo"])
            img = self._side_transform_image(img, int(v.get("rotation_deg") or 0), bool(v.get("flip_h")))
            h, w = img.shape[:2]
            scale = min(1.0, float(max_side) / max(1.0, float(max(h, w))))
            if scale < 1.0:
                img = np.asarray(
                    Image.fromarray(img).resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS),
                    dtype=np.uint8,
                )
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(img).save(path, quality=92)
            v["oriented_photo"] = str(path)
            v["oriented_photo_key"] = key
        return str(path)

    def set_photo_orientation(
        self, view_id: str, *, rotation_deg: int | None = None, flip_h: bool | None = None,
    ) -> dict[str, Any]:
        """Set manual photo rotation/flip from the Photos step.

        Before analysis this only stores the orientation (Analyze later rotates
        the source before calibration and before building cleaned LLM inputs).
        If the view was already analyzed, reprocess it immediately with the new
        orientation so rectified images, LLM input and linked geometry stay
        consistent.  Manual orientation is never overwritten by auto role
        classification.
        """
        v = self.view(view_id)
        new_rot = int(v.get("rotation_deg") or 0) % 360 if rotation_deg is None else int(rotation_deg) % 360
        new_flip = bool(v.get("flip_h")) if flip_h is None else bool(flip_h)
        changed = new_rot != int(v.get("rotation_deg") or 0) % 360 or new_flip != bool(v.get("flip_h"))
        v["rotation_deg"] = new_rot
        v["flip_h"] = new_flip
        v["orientation_source"] = "manual"
        if changed and v.get("processed"):
            self.set_transform(view_id, rotation_deg=new_rot, flip_h=new_flip)
        else:
            self.oriented_photo_path(view_id)
            self.save()
        return v

    def remove_view(self, view_id: str) -> None:
        removed = next((v for v in self.views if v["id"] == view_id), None)
        self.views = [v for v in self.views if v["id"] != view_id]
        shutil.rmtree(self.dir / "views" / view_id, ignore_errors=True)
        self.refresh_photo_checks()
        if removed is not None and removed.get("role") in PLAN_ROLES:
            valid_plan = [v for v in self.plan_views() if v.get("plane_image") and Path(v["plane_image"]).is_file()]
            if valid_plan:
                self._fuse_plan_outlines()
            else:
                for v in self.plan_views():
                    v["shared_outline"] = False
                    v["metrics"] = {**(v.get("metrics") or {}), "outline_fusion": {}}
        self.project_cutouts()
        self.compute_guidance()

    def _next_feature_num(self) -> int:
        n = self.next_feature_id
        self.next_feature_id += 1
        return n

    def _retag_features(self, view: dict[str, Any], features: list[dict[str, Any]]) -> list[dict[str, Any]]:
        local_w, local_h = plane_dims(view["role"], self.width_mm, self.depth_mm, self.height_mm)
        out = []
        for item in features:
            f = dict(item)
            n = int(f.get("n") or self._next_feature_num())
            f["n"] = n
            f.setdefault("id", f"F{n}")
            if str(f.get("id", "")).startswith("P") or not f.get("id"):
                f["id"] = f"F{n}"
            for key, val in (("x_mm", 0.0), ("y_mm", 0.0), ("w_mm", 1.0), ("h_mm", 1.0)):
                f[key] = round(float(f.get(key, val)), 4)
            f["w_mm"] = max(0.2, f["w_mm"])
            f["h_mm"] = max(0.2, f["h_mm"])
            # Parts/connectors may overhang the PCB edge or the calibration
            # envelope (USB-A/header shells); keep a generous sanity bound
            # instead of clamping them into the board rectangle.
            lim = OVERHANG_LIMIT_MM
            f["x_mm"] = max(-lim, min(local_w + lim - 0.2, f["x_mm"]))
            f["y_mm"] = max(-lim, min(local_h + lim - 0.2, f["y_mm"]))
            f["w_mm"] = max(0.2, min(f["w_mm"], local_w + 2 * lim))
            f["h_mm"] = max(0.2, min(f["h_mm"], local_h + 2 * lim))
            kind = str(f.get("kind") or "component")
            f["kind"] = kind
            f["label"] = str(f.get("label") or kind.title())[:40]
            f["height_mm"] = float(f.get("height_mm", 2.0) or 0.0)
            f["z_mm"] = float(f.get("z_mm", 0.0) or 0.0)
            f["confidence"] = float(f.get("confidence", 0.5) or 0.5)
            f["source"] = str(f.get("source") or "cv")
            f["confirmed"] = bool(f.get("confirmed", False))
            f["color"] = str(f.get("color") or KIND_COLORS.get(kind, "#a78bfa"))
            out.append(f)
        return out

    # -- role inference / processing ----------------------------------------

    def classify_roles(self) -> None:
        """Assign missing roles from plan-vs-side content and geometry."""
        plan_views: list[dict[str, Any]] = []
        side_views: list[dict[str, Any]] = []
        for v in self.views:
            if v["role"] in ROLES:
                continue
            img = self._side_transform_image(
                load_image_rgb(v["photo"]), int(v.get("rotation_deg") or 0), bool(v.get("flip_h")),
            )
            try:
                detect_board_quad(img)
                v["_plan_candidate"] = True
                plan_views.append(v)
            except BoardDetectionError:
                v["_plan_candidate"] = False
                side_views.append(v)
        # Existing explicit top/bottom reduce remaining plan slots.
        used = {v["role"] for v in self.views if v["role"] in ROLES}
        for v in plan_views:
            role = "top" if "top" not in used else ("bottom" if "bottom" not in used else "top")
            used.add(role)
            v["role"] = role
            v["role_source"] = "auto"
        # Side views: choose landscape orientation, then fill unused roles in
        # typical order front, right, back, left.
        order = [r for r in ("front", "right", "back", "left") if r not in used]
        for idx, v in enumerate(side_views):
            role = order[idx % len(order)] if order else "front"
            used.add(role)
            v["role"] = role
            v["role_source"] = "auto"
            img = self._side_transform_image(
                load_image_rgb(v["photo"]), int(v.get("rotation_deg") or 0), bool(v.get("flip_h")),
            )
            side_seg = _side_object_mask(img)
            if side_seg is not None:
                x0, y0, x1, y1 = side_seg["bbox"]
            else:
                seg = segment_profile(img)
                x0, y0, x1, y1 = seg["bbox"]
            if (y1 - y0) > (x1 - x0) * 1.15 and str(v.get("orientation_source") or "") != "manual":
                v["rotation_deg"] = (int(v.get("rotation_deg") or 0) + 90) % 360

    # -- side-view content role/orientation + z-axis calibration -------------

    @staticmethod
    def _side_transform_image(img: np.ndarray, rotation_deg: int, flip_h: bool) -> np.ndarray:
        out = np.ascontiguousarray(img[:, ::-1]) if flip_h else img
        if int(rotation_deg) % 360:
            out = np.ascontiguousarray(np.rot90(out, k=(int(rotation_deg) % 360) // 90))
        return np.ascontiguousarray(out)

    @staticmethod
    def _wall_interval_for_box(
        f: dict[str, Any], wall: str, W: float, D: float, *, flipped: bool = False,
    ) -> tuple[float, float, float]:
        return wall_u_interval(
            wall, W, D,
            float(f.get("x_mm", 0.0)), float(f.get("y_mm", 0.0)),
            float(f.get("w_mm", 0.0)), float(f.get("h_mm", 0.0)),
            flipped=flipped,
        )

    def _side_vertical_rect(self, height_mm: float, side: str, local_h: float) -> tuple[float, float]:
        """Return (y_mm, h_mm) on a side plane for a component height/side."""
        ch = max(0.2, min(float(local_h), float(height_mm or 2.0)))
        z_ref = max(0.0, min(float(local_h), float(self.board_top_z_mm)))
        if str(side) == "bottom":
            # Side planes use y=H-z; bottom-mounted parts sit below the PCB
            # slab (board top + board thickness) and extend downward.
            base = float(local_h) - z_ref + max(0.2, float(self.board_thickness_mm))
            return base, ch
        ch = max(0.2, min(ch, max(0.2, float(local_h) - z_ref)))
        cy = max(0.0, float(local_h) - (z_ref + ch))
        return cy, ch

    def _raw_top_box(self, part: Mapping[str, Any]) -> dict[str, float]:
        """Convert a calibrated top-world part box to raw nominal board mm."""
        top = self.top_view()
        if top is None:
            return {k: float(part.get(k, 0.0)) for k in ("x_mm", "y_mm", "w_mm", "h_mm")}
        return self._view_box_to_raw(top, part)

    def _raw_wall_interval_for_part(self, part: Mapping[str, Any], role: str) -> tuple[float, float, float]:
        """Wall-local interval [a, b] in raw nominal mm for a top-world part box."""
        return self._wall_interval_for_box(self._raw_top_box(part), role, self.width_mm, self.depth_mm)

    # -- guide-aware local <-> raw <-> canonical world coordinate maps ------
    #
    # Each view stores geometry in calibrated local coordinates q = T * r,
    # where r is the nominal rectified plane frame (0..W/D/H) and T is the
    # view's cumulative guide transform.  Raw frames of all views share the
    # same nominal physical frame, so cross-view joins must go
    # q_source -> r_source -> r_target -> q_target.  Mapping calibrated
    # coordinates directly with the nominal mirror/border formulas only works
    # when both views happen to have identity T (or matching guide frames).

    @staticmethod
    def _view_box_to_raw(view: dict[str, Any], box: Mapping[str, Any]) -> dict[str, float]:
        sx, tx, sy, ty = axis_scale_translation(view)
        x, y = float(box.get("x_mm", 0.0)), float(box.get("y_mm", 0.0))
        w, h = float(box.get("w_mm", 0.0)), float(box.get("h_mm", 0.0))
        rx0, rx1 = (x - tx) / sx, (x + w - tx) / sx
        ry0, ry1 = (y - ty) / sy, (y + h - ty) / sy
        return {
            "x_mm": min(rx0, rx1), "y_mm": min(ry0, ry1),
            "w_mm": abs(rx1 - rx0), "h_mm": abs(ry1 - ry0),
        }

    @staticmethod
    def _view_box_from_raw(view: dict[str, Any], raw: Mapping[str, Any]) -> dict[str, float]:
        sx, tx, sy, ty = axis_scale_translation(view)
        x, y = float(raw.get("x_mm", 0.0)), float(raw.get("y_mm", 0.0))
        w, h = float(raw.get("w_mm", 0.0)), float(raw.get("h_mm", 0.0))
        qx0, qx1 = sx * x + tx, sx * (x + w) + tx
        qy0, qy1 = sy * y + ty, sy * (y + h) + ty
        return {
            "x_mm": min(qx0, qx1), "y_mm": min(qy0, qy1),
            "w_mm": abs(qx1 - qx0), "h_mm": abs(qy1 - qy0),
        }

    def _plan_box_to_top_world(self, view: dict[str, Any], box: Mapping[str, Any]) -> dict[str, float]:
        raw = self._view_box_to_raw(view, box)
        if str(view.get("role", "")) == "bottom":
            raw = transform_plan_boxes([raw], self.plan_alignment(), self.width_mm, self.depth_mm)[0]
        top = self.top_view()
        if top is None:
            return {k: float(raw[k]) for k in ("x_mm", "y_mm", "w_mm", "h_mm")}
        return self._view_box_from_raw(top, raw)

    def _top_world_box_to_plan(self, view: dict[str, Any], box: Mapping[str, Any]) -> dict[str, float]:
        top = self.top_view()
        raw = self._view_box_to_raw(top, box) if top is not None else {
            k: float(box.get(k, 0.0)) for k in ("x_mm", "y_mm", "w_mm", "h_mm")
        }
        if str(view.get("role", "")) == "bottom":
            raw = transform_plan_boxes([raw], self.plan_alignment(), self.width_mm, self.depth_mm)[0]
        return self._view_box_from_raw(view, raw)

    def _side_vertical_rect_for_view(
        self, view: dict[str, Any], height_mm: float, side: str,
    ) -> tuple[float, float]:
        """Legacy (no explicit Z bounds) vertical box in calibrated side mm.

        Delegates to :meth:`_z_range_to_side_y`, the exact inverse of
        :meth:`_side_z_range_for_view`, so the result respects the view's
        Z guide scale instead of mixing raw physical mm with calibrated mm.
        """
        role = str(view.get("role", ""))
        _lw, local_h = plane_dims(role, self.width_mm, self.depth_mm, self.height_mm)
        z_ref = max(0.0, min(float(self.height_mm), float(self.board_top_z_mm)))
        thick = max(0.2, float(self.board_thickness_mm))
        ch_phys = max(0.2, min(float(local_h), float(height_mm or 2.0)))
        if str(side) == "bottom":
            return self._z_range_to_side_y(view, z_ref - thick - ch_phys, z_ref - thick)
        # Top-side parts cannot extend above the enclosure top (local_h).
        ch_phys = min(ch_phys, max(0.2, float(local_h) - z_ref))
        cy, ch = self._z_range_to_side_y(view, z_ref, z_ref + ch_phys)
        return max(0.0, cy), ch

    def _side_board_top_y_for_view(self, view: dict[str, Any]) -> float:
        _sx, _tx, sy, ty = axis_scale_translation(view)
        z_ref = max(0.0, min(float(self.height_mm), float(self.board_top_z_mm)))
        return sy * (float(self.height_mm) - z_ref) + ty

    def _side_z_range_for_view(self, view: dict[str, Any], y_mm: float, h_mm: float) -> tuple[float, float]:
        """Convert a side local box y/h into absolute world Z bounds (Z up)."""
        _sx, _tx, sy, _ty = axis_scale_translation(view)
        sy = sy if abs(sy) > 1e-9 else 1.0
        z_ref = max(0.0, min(float(self.height_mm), float(self.board_top_z_mm)))
        q_top = self._side_board_top_y_for_view(view)
        y = float(y_mm)
        h = max(0.0, float(h_mm))
        q0, q1 = min(y, y + h), max(y, y + h)
        z_a = z_ref + (q_top - q0) / sy
        z_b = z_ref + (q_top - q1) / sy
        return min(z_a, z_b), max(z_a, z_b)

    def _z_range_to_side_y(self, view: dict[str, Any], z_min_mm: float, z_max_mm: float) -> tuple[float, float]:
        """Inverse of :meth:`_side_z_range_for_view`: world Z bounds -> local y/h."""
        _sx, _tx, sy, _ty = axis_scale_translation(view)
        sy = sy if abs(sy) > 1e-9 else 1.0
        z_ref = max(0.0, min(float(self.height_mm), float(self.board_top_z_mm)))
        q_top = self._side_board_top_y_for_view(view)
        z0, z1 = min(float(z_min_mm), float(z_max_mm)), max(float(z_min_mm), float(z_max_mm))
        q_a = q_top - sy * (z1 - z_ref)
        q_b = q_top - sy * (z0 - z_ref)
        y = min(q_a, q_b)
        return y, max(0.2, abs(q_b - q_a))

    @staticmethod
    def _explicit_part_z(part: Mapping[str, Any]) -> tuple[float | None, float | None]:
        try:
            z0 = float(part.get("z_min_mm"))
            z1 = float(part.get("z_max_mm"))
            if math.isfinite(z0) and math.isfinite(z1) and z1 - z0 > 1e-6:
                return z0, z1
        except (TypeError, ValueError):
            pass
        return None, None

    def _part_z_range(self, part: Mapping[str, Any]) -> tuple[float, float]:
        """Canonical world Z bounds for a part (explicit or legacy side+height)."""
        z0, z1 = self._explicit_part_z(part)
        if z0 is not None and z1 is not None:
            return z0, z1
        top_z = float(self.board_top_z_mm)
        bot_z = top_z - max(0.2, float(self.board_thickness_mm))
        height = max(0.0, float(part.get("height_mm", 0.0) or 0.0))
        if str(part.get("side", "top")) == "bottom":
            return bot_z - height, bot_z
        return top_z, top_z + height

    def _side_wall_map_signature(self, view: dict[str, Any]) -> str:
        """Compact signature of the transforms used to project onto a side view."""
        role = str(view.get("role", ""))
        side_sx, side_tx, _ssy, _sty = axis_scale_translation(view)
        top = self.top_view()
        if top is not None:
            top_sx, top_tx, _tsy, _tty = axis_scale_translation(top)
        else:
            top_sx, top_tx = 1.0, 0.0
        return (
            f"{role}|{int(bool(view.get('wall_u_flipped', False)))}"
            f"|{side_sx:.6f}|{side_tx:.4f}|{top_sx:.6f}|{top_tx:.4f}"
            f"|{self.plan_alignment()}"
        )

    def _side_box_for_part(self, view: dict[str, Any], part: Mapping[str, Any]) -> dict[str, float]:
        z0, z1 = self._explicit_part_z(part)
        return self._side_box_for_world(
            view, part,
            height_mm=float(part.get("height_mm", 6.0) or 6.0),
            side=str(part.get("side", "top")),
            z_min_mm=z0, z_max_mm=z1,
        )

    def _side_box_for_world(
        self,
        view: dict[str, Any],
        box: Mapping[str, Any],
        *,
        height_mm: float,
        side: str,
        z_min_mm: float | None = None,
        z_max_mm: float | None = None,
    ) -> dict[str, float]:
        """Map a canonical top-world box to a side view's calibrated local box."""
        role = str(view.get("role", ""))
        W, D = self.width_mm, self.depth_mm
        top = self.top_view()
        raw_top = self._view_box_to_raw(top, box) if top is not None else {
            k: float(box.get(k, 0.0)) for k in ("x_mm", "y_mm", "w_mm", "h_mm")
        }
        x, y = raw_top["x_mm"], raw_top["y_mm"]
        w, h = raw_top["w_mm"], raw_top["h_mm"]
        # wall_u_flipped=True means the processed plane image has its horizontal
        # axis reversed relative to the nominal exterior wall view (detected
        # via template matching in analyze_side_views).  Apply the same
        # physical mapping helper used by reverse projection and guides.
        flipped = bool(view.get("wall_u_flipped", False))
        ru0, ru1, _lw = wall_u_interval(role, W, D, x, y, w, h, flipped=flipped)
        raw_side = {"x_mm": ru0, "y_mm": 0.0, "w_mm": max(1e-6, ru1 - ru0), "h_mm": 1.0}
        q = self._view_box_from_raw(view, raw_side)
        explicit_z = (
            z_min_mm is not None and z_max_mm is not None
            and math.isfinite(float(z_min_mm)) and math.isfinite(float(z_max_mm))
            and float(z_max_mm) - float(z_min_mm) > 1e-6
        )
        if explicit_z:
            cy, ch = self._z_range_to_side_y(view, float(z_min_mm), float(z_max_mm))
            _lw, local_h = plane_dims(role, self.width_mm, self.depth_mm, self.height_mm)
            lim = OVERHANG_LIMIT_MM
            max_ch = local_h + 2.0 * lim
            ch = max(0.2, min(ch, max_ch))
            cy = max(-lim, min(local_h + lim - ch, cy))
        else:
            cy, ch = self._side_vertical_rect_for_view(view, height_mm, side)
        return {"x_mm": q["x_mm"], "y_mm": cy, "w_mm": q["w_mm"], "h_mm": ch}

    def _side_feature_to_world_axis(
        self, view: dict[str, Any], feature: Mapping[str, Any], group: Mapping[str, Any],
    ) -> tuple[float, float, float, float]:
        role = str(view.get("role", ""))
        W, D = self.width_mm, self.depth_mm
        raw_side = self._view_box_to_raw(view, feature)
        u0, uw = raw_side["x_mm"], raw_side["w_mm"]
        x0, y0 = float(group.get("x_mm", 0.0)), float(group.get("y_mm", 0.0))
        w, d = float(group.get("w_mm", 0.0)), float(group.get("h_mm", 0.0))
        flipped = bool(view.get("wall_u_flipped", False))
        axis0, axis_len = wall_u_to_world_axis(role, W, D, u0, uw, flipped=flipped)
        if role in ("front", "back"):
            raw_top = {"x_mm": axis0, "y_mm": y0, "w_mm": axis_len, "h_mm": d}
            q = self._view_box_from_raw(self.top_view(), raw_top) if self.top_view() is not None else raw_top
            return q["x_mm"], y0, q["w_mm"], d
        raw_top = {"x_mm": x0, "y_mm": axis0, "w_mm": w, "h_mm": axis_len}
        q = self._view_box_from_raw(self.top_view(), raw_top) if self.top_view() is not None else raw_top
        return x0, q["y_mm"], w, q["h_mm"]

    def _side_profile_metrics(self, img: np.ndarray) -> dict[str, Any] | None:
        seg = _side_object_mask(img)
        if seg is None:
            return None
        h, w = img.shape[:2]
        m = seg["mask"] > 0
        ys, xs = np.where(m)
        if len(xs) < 20:
            return None
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        bw, bh = max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)
        # Vertical silhouette extent per column (normalized profile used for
        # matching side photos to a wall's projected connector positions).
        ext = np.zeros(bw, dtype=np.float32)
        ext_above = np.zeros(bw, dtype=np.float32)
        row_ext = np.zeros(bh, dtype=np.float32)
        min_x = np.zeros(bh, dtype=np.float32)
        max_x = np.zeros(bh, dtype=np.float32)
        for yy_i, y in enumerate(range(y0, y1 + 1)):
            xx = np.where(m[y])[0]
            if len(xx):
                row_ext[yy_i] = float(xx.max() - xx.min() + 1)
                min_x[yy_i], max_x[yy_i] = float(xx.min()), float(xx.max())
        max_row_ext = float(row_ext.max()) if row_ext.size else 0.0
        peak_i = int(np.argmax(row_ext)) if row_ext.size else 0
        slab_probe_top, slab_probe_bottom = y0, y1
        if max_row_ext > 0:
            idx_band = np.where(row_ext >= 0.93 * max_row_ext)[0]
            for run in np.split(idx_band, np.where(np.diff(idx_band) > 1)[0] + 1) if len(idx_band) else []:
                if run[0] <= peak_i <= run[-1]:
                    slab_probe_top = int(run[0] + y0)
                    slab_probe_bottom = int(run[-1] + y0)
                    break
        for j, x in enumerate(range(x0, x1 + 1)):
            yy = np.where(m[:, x])[0]
            if len(yy):
                ext[j] = float(yy.max() - yy.min() + 1)
                # Connector protrusion above the PCB slab line only; backside
                # batteries/wires/shadows below the board do not influence the
                # wall-position template.
                ext_above[j] = float(max(0, slab_probe_top - int(yy.min())))
        k = max(3, int(round(bw * 0.012)) | 1)
        if bw > k:
            ext = np.convolve(ext, np.ones(k) / k, mode="same").astype(np.float32)
            ext_above = np.convolve(ext_above, np.ones(k) / k, mode="same").astype(np.float32)
        p95 = float(np.percentile(ext, 95)) if ext.size else 0.0
        p95_above = float(np.percentile(ext_above, 95)) if ext_above.size else 0.0
        prof = ext / max(1.0, p95)
        prof_above = ext_above / max(1.0, p95_above)
        return {
            "mask": seg["mask"], "bbox": (x0, y0, x1, y1), "bw": bw, "bh": bh,
            "aspect": bw / float(bh), "profile": prof, "upper_profile": prof_above,
            "slab_probe_rows": (slab_probe_top, slab_probe_bottom),
            "row_extent": row_ext, "max_extent": float(ext.max()) if ext.size else 0.0,
        }

    def _score_side_role(
        self, profile: np.ndarray, role: str, connectors: list[dict[str, Any]], *,
        all_projected: bool = False, view: dict[str, Any] | None = None,
    ) -> tuple[float, list[tuple[float, float]]]:
        W, D = self.width_mm, self.depth_mm
        ivs: list[tuple[float, float]] = []
        lw = W if role in ("front", "back") else D
        for c in connectors:
            if not all_projected:
                try:
                    wall = self._wall_for_part(c)
                except Exception:
                    wall = _wall_for_connector(c, W, D)
                if wall != role:
                    continue
            if view is not None:
                mapped = self._side_box_for_part(view, c)
                raw = self._view_box_to_raw(view, mapped)
                a, b = float(raw["x_mm"]), float(raw["x_mm"] + raw["w_mm"])
            else:
                a, b, _lw = self._raw_wall_interval_for_part(c, role)
            ivs.append((max(0.0, a), min(lw, b)))
        if not ivs or len(profile) < 10:
            return -1.0, ivs
        n = len(profile)
        expected = np.zeros(n, dtype=np.float32)
        for a, b in ivs:
            ia = max(0, int(round(a / max(1e-6, lw) * n)))
            ib = min(n, int(round(b / max(1e-6, lw) * n)))
            if ib > ia:
                expected[ia:ib] = 1.0
        if not np.any(expected > 0):
            return -1.0, ivs
        inside = float(profile[expected > 0].mean())
        outside_mask = expected <= 0
        outside = float(profile[outside_mask].mean()) if np.any(outside_mask) else 0.0
        aa = profile - float(profile.mean())
        bb = expected - float(expected.mean())
        denom = float(np.linalg.norm(aa) * np.linalg.norm(bb))
        corr = float(np.dot(aa, bb) / denom) if denom > 1e-9 else 0.0
        hi = profile > 0.35
        coverage = float(((hi) & (expected > 0)).sum() / max(1, hi.sum()))
        # Width-height consistency: wider plan connectors should map onto the
        # taller silhouette lobes in the correct orientation.
        weighted_height = 0.0
        total_width = 0.0
        for a, b in ivs:
            ia = max(0, int(round(a / max(1e-6, lw) * n)))
            ib = min(n, int(round(b / max(1e-6, lw) * n)))
            if ib <= ia:
                continue
            width_mm = max(0.1, b - a)
            weighted_height += float(profile[ia:ib].mean()) * width_mm
            total_width += width_mm
        size_term = weighted_height / total_width if total_width > 0 else 0.0
        score = 0.40 * corr + 0.45 * (inside - 0.7 * outside) + 0.30 * coverage + 0.35 * size_term
        return float(score), ivs

    def classify_side_roles(self) -> dict[str, dict[str, Any]]:
        """Reassign auto side views to front/back/left/right from content.

        Side roles are matched from image content rather than photo order: a
        front-face photo can repeat (e.g. three photos of the same front wall)
        and a rotated close-up is oriented to landscape before matching. The wall
        whose projected connector intervals best explain the silhouette column
        profile wins; manual role overrides are never changed.
        """
        plan = self.joint_parts()
        connectors = [c for c in plan if self._is_connector_feature(c)]
        report: dict[str, dict[str, Any]] = {}
        for v in self.views:
            if v.get("role") not in SIDE_ROLES:
                continue
            if str(v.get("role_source") or "") == "manual":
                continue
            old_role = str(v.get("role") or "")
            old_rot = int(v.get("rotation_deg") or 0) % 360
            old_flip = bool(v.get("flip_h"))
            img = load_image_rgb(v["photo"])
            manual_orient = str(v.get("orientation_source") or "") == "manual"
            if manual_orient:
                cur_rot = int(v.get("rotation_deg") or 0) % 360
                cur_flip = bool(v.get("flip_h"))
                oriented = self._side_transform_image(img, cur_rot, cur_flip)
                seg0 = _side_object_mask(oriented)
                if seg0 is None:
                    continue
                prof = self._side_profile_metrics(oriented)
                candidates = (
                    [{"rot": cur_rot, "flip": cur_flip, "profile": prof}] if prof is not None else []
                )
            else:
                seg0 = _side_object_mask(img)
                if seg0 is None:
                    continue
                x0, y0, x1, y1 = seg0["bbox"]
                tall = (y1 - y0) > (x1 - x0) * 1.15
                rotations = (90, 270) if tall else (0,)
                candidates = []
                for rot in rotations:
                    for flip in (False, True):
                        oriented = self._side_transform_image(img, rot, flip)
                        prof = self._side_profile_metrics(oriented)
                        if prof is None:
                            continue
                        candidates.append({"rot": rot, "flip": flip, "profile": prof})
            if not candidates:
                continue
            # Landscape assembly aspect separates long face walls (front/back:
            # 55 mm wide edge with 2 ports, aspect ~3+) from short depth walls
            # (left/right: 18 mm edge, aspect ~2 or less).
            best_cand = max(candidates, key=lambda c: c["profile"]["aspect"])
            face_like = best_cand["profile"]["aspect"] >= 2.85
            role_pool = ("front", "back") if face_like else ("right", "left")
            best: dict[str, Any] | None = None
            role_scores: dict[str, float] = {}
            for role in role_pool:
                lw_role = self.width_mm if role in ("front", "back") else self.depth_mm
                primary_width = 0.0
                for c in connectors:
                    try:
                        wall_c = self._wall_for_part(c)
                    except Exception:
                        wall_c = _wall_for_connector(c, self.width_mm, self.depth_mm)
                    if wall_c == role:
                        a_c, b_c, _lw = self._raw_wall_interval_for_part(c, role)
                        primary_width += max(0.0, b_c - a_c)
                role_prior = 0.35 * min(1.0, primary_width / max(1e-6, lw_role))
                role_view = {**v, "role": role}
                role_view.pop("wall_u_flipped", None)
                for cand in candidates:
                    score, ivs = self._score_side_role(
                        cand["profile"]["upper_profile"], role, connectors,
                        all_projected=not face_like, view=role_view,
                    )
                    score = float(score) + role_prior if score > -0.5 else float(score)
                    role_scores[role] = max(role_scores.get(role, -1.0), score)
                    # Tie-break: prefer direct (unflipped) orientation and,
                    # for ambiguous left/right depth edges, default to right.
                    role_bonus = 0.04 if (not face_like and role == "right") else 0.0
                    key = (score + role_bonus, 1 if not cand["flip"] else 0, cand["profile"]["aspect"])
                    if best is None or key > (best["key"]):
                        best = {**cand, "role": role, "score": score + role_bonus, "raw_score": score,
                                "aspect": cand["profile"]["aspect"], "ivs": ivs, "key": key}
            if best is None or float(best.get("score", -1.0)) < 0.0:
                # No projected connectors on either candidate wall: keep the
                # current role but at least orient the silhouette landscape.
                chosen = best_cand
                role = v["role"]
                score = 0.0
                ivs = []
            else:
                chosen = best
                role = best["role"]
                score = float(best["score"])
                ivs = best["ivs"]
            v["role"] = role
            v["role_source"] = "auto_content"
            if not manual_orient:
                v["rotation_deg"] = int(chosen["rot"])
                v["flip_h"] = bool(chosen["flip"])
            if (
                role != old_role
                or int(v.get("rotation_deg") or 0) % 360 != old_rot
                or bool(v.get("flip_h")) != old_flip
            ):
                v.pop("wall_u_flipped", None)
            report[v["id"]] = {
                "role": role, "score": round(float(score), 3), "raw_score": round(float(chosen.get("raw_score", score)), 3),
                "rotation_deg": int(v.get("rotation_deg") or 0) % 360, "flip_h": bool(v.get("flip_h")),
                "aspect": round(float(chosen["profile"]["aspect"]), 2),
                "mode": "content_wall_match" if score > 0 else "aspect_fallback",
            }
            v["metrics"] = {
                **(v.get("metrics") or {}),
                "side_role_score": round(float(score), 3),
                "side_role_mode": report[v["id"]]["mode"],
            }
        return report

    def process_all(self, *, force: bool = False) -> None:
        if any(v["role"] not in ROLES for v in self.views):
            self.classify_roles()
        # Plan views first so side photos can be oriented/matched against the
        # real connector layout and then used for z-axis heights.
        for v in self.views:
            if v["role"] in PLAN_ROLES and (force or not v.get("processed")):
                self.process_view(v["id"], force=True)
        self._fuse_plan_outlines()
        self.classify_side_roles()
        for v in self.views:
            if v["role"] in SIDE_ROLES and (force or not v.get("processed")):
                self.process_view(v["id"], force=True)
        self.analyze_side_views()
        self._fuse_plan_outlines()
        self.project_cutouts()
        self._build_llm_inputs()
        self.refresh_photo_checks()
        self.compute_guidance()
        self.save()

    def process_view(self, view_id: str, *, force: bool = True) -> None:
        v = self.view(view_id)
        if v["role"] not in ROLES:
            self.classify_roles()
        role = v["role"]
        out_dir = self.dir / "views" / v["id"]
        out_dir.mkdir(parents=True, exist_ok=True)
        img = load_image_rgb(v["photo"])
        if v.get("flip_h"):
            img = np.ascontiguousarray(img[:, ::-1])
        local_w, local_h = plane_dims(role, self.width_mm, self.depth_mm, self.height_mm)
        if role in PLAN_ROLES:
            try:
                plan_img = img
                rot_plan = int(v.get("rotation_deg") or 0) % 360
                if rot_plan:
                    plan_img = np.ascontiguousarray(np.rot90(img, k=(rot_plan // 90)))
                quad = detect_board_quad(plan_img)
                # Use width for TL->TR (local x) and depth for TL->BL (local y).
                w_dim, h_dim = self.width_mm, self.depth_mm
                ms = [
                    Measurement("width", tuple(quad[0]), tuple(quad[1]), w_dim),
                    Measurement("depth", tuple(quad[0]), tuple(quad[3]), h_dim),
                ]
                work = out_dir / "plan"
                rec = reconstruct(plan_img, ms, corners=quad, out_dir=work, write_debug=True)
                report = rec.to_report()
                board = report["board"]
                outline = board.get("outline_mm") if board.get("outline_kind") == "polygon" else rectangle_outline(local_w, local_h)
                outline = normalize_polygon_mm(outline or rectangle_outline(local_w, local_h), local_w, local_h)
                features = self._retag_features(v, report.get("planes") or [])
                plane_img = work / "rectified_enhanced.png"
                ppm = tuple(float(x) for x in (board.get("rectified_px_per_mm") or [20.0, 20.0]))
                quality = _view_outline_quality(plane_img, outline, features, local_w, local_h)
                padded = _write_padded_plane_photo(plan_img, np.asarray(quad, dtype=np.float64), w_dim, h_dim, ppm, out_dir)
                outline_source = "auto"
                outline_concave = (report.get("image_processing") or {}).get("shape", {}).get("concave_count")
                outline_area_ratio = board.get("outline_area_ratio")
                outline_kind = board.get("outline_kind")
                if float(quality.get("overall", 0.0)) < 0.4:
                    seed_bbox = self._outline_bbox_seed_mm(v, local_w, local_h, padded)
                    if seed_bbox is not None:
                        try:
                            seed_rgb = np.asarray(Image.open(plane_img).convert("RGB"), dtype=np.uint8)
                            comp_boxes = [
                                {
                                    "id": f.get("id"), "label": f.get("label"), "kind": f.get("kind"),
                                    "x0": f["x_mm"], "y0": f["y_mm"],
                                    "x1": f["x_mm"] + f["w_mm"], "y1": f["y_mm"] + f["h_mm"],
                                }
                                for f in features
                            ]
                            seeded = detect_board_polygon(
                                seed_rgb, local_w, local_h, ppm[0], ppm[1],
                                component_boxes_mm=comp_boxes, seed_bbox_mm=seed_bbox,
                            )
                        except Exception:
                            seeded = None
                        if seeded and seeded.get("seed_bbox_used"):
                            poly = normalize_polygon_mm(seeded["polygon_mm"], local_w, local_h, margin_mm=OUTLINE_EDIT_MARGIN_MM)
                            if len(poly) >= 3 and polygon_is_simple(poly):
                                outline = poly
                                outline_source = "vlm_assisted"
                                v["_vlm_seed_used"] = True
                                outline_concave = seeded.get("concave_count", outline_concave)
                                outline_area_ratio = seeded.get("area_ratio", outline_area_ratio)
                                outline_kind = "polygon"
                                quality = {
                                    **_view_outline_quality(plane_img, outline, features, local_w, local_h),
                                    "vlm_seed": True,
                                }
                v.update(
                    {
                        "processed": True,
                        "status": "ok",
                        "method": "calibrated_plan",
                        "outline_mm": outline,
                        "plane_image": str(plane_img),
                        "image_px": [int(Image.open(plane_img).width), int(Image.open(plane_img).height)],
                        "features": features,
                        **padded,
                        "board": {
                            "corners_px": [[float(x), float(y)] for x, y in board.get("corners_px") or []],
                            "width_mm": float(board.get("width_mm", self.width_mm)),
                            "height_mm": float(board.get("height_mm", self.depth_mm)),
                            "outline_kind": outline_kind,
                            "outline_area_ratio": outline_area_ratio,
                            "holes": report.get("holes") or [],
                            "hole_candidates": report.get("hole_candidates") or [],
                            "edge_support": board.get("edge_support") or [],
                            "rectified_px_per_mm": board.get("rectified_px_per_mm") or [20.0, 20.0],
                        },
                        "outline_source": outline_source,
                        "shared_outline": False,
                        "metrics": {
                            "holes": len(report.get("holes") or []),
                            "candidate_count": len(report.get("hole_candidates") or []),
                            "planes": len(features),
                            "connectors": sum(1 for f in features if f["kind"] == "connector"),
                            "outline_method": (report.get("image_processing") or {}).get("shape", {}).get("method"),
                            "outline_vertices": len(outline),
                            "outline_concave": outline_concave,
                            "outline_area_ratio": outline_area_ratio,
                            "view_quality": quality,
                        },
                    }
                )
                guide_T = view_guide_matrix(v)
                if not is_identity(guide_T):
                    self._transform_view_by_matrix(v, guide_T)
                self._store_outline_measurements(v, v["outline_mm"])
                return
            except (BoardDetectionError, ValueError) as exc:
                # Keep a failed top/bottom view explicit instead of silently
                # writing a side-silhouette outline under a plan role.
                v.update({
                    "processed": False,
                    "status": f"plan_not_detected: {exc}",
                    "method": "plan_not_detected",
                    "outline_mm": [],
                    "plane_image": "",
                    "padded_plane_image": "",
                    "features": [],
                    "board": None,
                })
                self._store_outline_measurements(v, [])
                return
        # Side/profile processing.
        rot = int(v.get("rotation_deg") or 0) % 360
        result = _process_side_view(
            img, role, self.width_mm, self.depth_mm, self.height_mm, out_dir,
            rotation_deg=rot, outline_bbox_norm=v.get("_llm_outline_bbox_norm"),
            flip_h=bool(v.get("flip_h")),
            board_thickness_mm=self.board_thickness_mm,
            board_top_z_mm=self.board_top_z_mm,
        )
        preserved_side = [
            f for f in (v.get("features") or [])
            if str(f.get("source") or "") in ("manual", "assigned") or bool(f.get("confirmed"))
        ]
        feats = self._retag_features(v, preserved_side)
        v.update(
            {
                "processed": True,
                "status": "ok" if result["method"] != "rectangle_fallback" else "review_outline",
                "method": result["method"],
                "outline_mm": result["outline_mm"],
                "outline_source": "auto",
                "shared_outline": False,
                "plane_image": result["plane_image"],
                "padded_plane_image": "",
                "image_px": result["image_px"],
                "features": feats,
                "source_bbox_px": result["source_bbox_px"],
                "plane_content_rect_px": result.get("plane_content_rect_px"),
                "side_geometry_version": SIDE_GEOMETRY_VERSION,
                "side_mapping_version": SIDE_MAPPING_VERSION,
                "metrics": {
                    **(v.get("metrics") or {}),
                    "confidence": result["confidence"], "method": result["method"],
                    "llm_bbox_used": result.get("llm_bbox_used", False),
                },
            }
        )
        guide_T = view_guide_matrix(v)
        if not is_identity(guide_T):
            self._transform_view_by_matrix(v, guide_T)
        padded_fields = self._write_side_padded_image(v, apply_guide=True)
        if padded_fields:
            v.update(padded_fields)
        else:
            for key in ("padded_origin_mm", "padded_size_mm", "padded_px_per_mm"):
                v.pop(key, None)
        self._store_outline_measurements(v, v["outline_mm"])

    def analyze_side_views(self) -> list[dict[str, Any]]:
        """Measure connector z heights from calibrated edge-on side photos.

        Each side view is matched to the wall frame: the foreground silhouette
        bbox spans the wall length (width for front/back, depth for left/right),
        giving px/mm scale.  At each plan connector's projected wall interval we
        measure its vertical silhouette extent, and compare it with the exposed
        PCB slab row (gap columns between connectors) to estimate the height
        above the board top surface.  Multiple photos of the same wall are
        combined by weighted median.  Manual/confirmed heights always win.
        """
        # Restore any previous automatic side measurement before recomputing.
        for v in self.views:
            if v.get("role") not in PLAN_ROLES:
                continue
            for f in v.get("features") or []:
                if str(f.get("height_source") or "") == "side_view":
                    preset = f.get("height_preset_mm")
                    if preset is not None:
                        f["height_mm"] = float(preset)
                    f.pop("height_source", None)
                    f.pop("height_confidence", None)
                    f.pop("height_measured_mm", None)
                    f.pop("height_above_top_mm", None)
                    f.pop("height_measured_in_views", None)
        parts = self.joint_parts()
        connectors = [c for c in parts if self._is_connector_feature(c)]
        # Non-connector parts explicitly placed on a wall also carry usable
        # silhouette-position evidence for detecting mirrored side photos.
        wall_evidence = list(connectors)
        conn_ids = {id(c) for c in connectors}
        for c in parts:
            if id(c) in conn_ids:
                continue
            keys = [str(k) for k in (c.get("member_keys") or [])]
            if any(self.part_walls.get(k) in SIDE_ROLES for k in keys):
                wall_evidence.append(c)
        per_feature: dict[str, list[dict[str, Any]]] = {}
        fused: list[dict[str, Any]] = []
        thickness_values: list[dict[str, Any]] = []
        for v in self.views:
            role = v.get("role")
            if role not in SIDE_ROLES or not v.get("processed"):
                continue
            img = load_image_rgb(v["photo"])
            img = self._side_transform_image(img, int(v.get("rotation_deg") or 0), bool(v.get("flip_h")))
            prof = self._side_profile_metrics(img)
            if prof is None:
                if not isinstance(v.get("wall_u_flipped"), bool):
                    v["wall_u_flipped"] = False
                v["side_analysis"] = {"role": role, "status": "no_foreground"}
                continue
            x0, y0, x1, y1 = prof["bbox"]
            bw, bh = prof["bw"], prof["bh"]
            lw, lh = plane_dims(role, self.width_mm, self.depth_mm, self.height_mm)
            scale = float(bw) / max(1e-6, lw)
            g_sx, g_tx, g_sy, g_ty = axis_scale_translation(v)
            g_sx = abs(g_sx) if abs(g_sx) > 1e-6 else 1.0
            g_sy = abs(g_sy) if abs(g_sy) > 1e-6 else 1.0
            wall_conns = [c for c in connectors if self._wall_for_part(c) == role]
            # Always score with the NOMINAL formula (no wall_u_flipped correction) so the
            # template match consistently detects the actual image orientation regardless of
            # which value wall_u_flipped currently has.  This prevents score/flag oscillation.
            view_nominal: dict[str, Any] = {**v}
            view_nominal.pop("wall_u_flipped", None)

            def _interval_for(c: dict[str, Any]) -> tuple[float, float]:
                mapped = self._side_box_for_part(view_nominal, c)
                return float(mapped["x_mm"]), float(mapped["x_mm"] + mapped["w_mm"])
            # Choose direct vs mirrored wall coordinate direction by template match.
            direct_score, _ = self._score_side_role(prof["upper_profile"], role, wall_evidence, view=view_nominal)
            flipped_profile = prof["upper_profile"][::-1]
            mirrored_score, _ = self._score_side_role(flipped_profile, role, wall_evidence, view=view_nominal)
            has_evidence = direct_score > -0.5 or mirrored_score > -0.5
            prev_flag = v.get("wall_u_flipped")
            prev_bool = bool(prev_flag) if isinstance(prev_flag, bool) else None
            margin = abs(float(mirrored_score) - float(direct_score))
            if not has_evidence:
                # No positional evidence: never silently clear an existing
                # orientation; default to the nominal exterior view.
                mirrored = prev_bool if prev_bool is not None else False
                decision = "preserved" if prev_bool is not None else "nominal-fallback"
            elif margin < 0.05:
                # Near-tie (e.g. symmetric connector clusters): changing the
                # flag on tiny plan edits mirrors every cutout, so keep the
                # last accepted orientation (or nominal on first analysis).
                mirrored = prev_bool if prev_bool is not None else False
                decision = "hysteresis-kept" if prev_bool is not None else "nominal-tie"
            else:
                mirrored = bool(mirrored_score > direct_score)
                decision = "mirrored" if mirrored else "direct"
            # Persist as a stable view property consumed by all projection functions.
            v["wall_u_flipped"] = mirrored
            v.setdefault("metrics", {})["wall_u_flipped_reason"] = (
                f"mirrored_score={mirrored_score:.3f} direct_score={direct_score:.3f} "
                f"margin={margin:.3f} -> {decision}"
            )

            def u_to_px(u_mm: float) -> float:
                raw_u = (float(u_mm) - g_tx) / max(1e-9, g_sx)
                t = (lw - raw_u) / max(1e-6, lw) if mirrored else raw_u / max(1e-6, lw)
                return x0 + t * bw

            mask = prof["mask"] > 0
            col_rows: dict[int, tuple[int, int]] = {}
            for x in range(x0, x1 + 1):
                yy = np.where(mask[:, x])[0]
                if len(yy):
                    col_rows[x] = (int(yy.min()), int(yy.max()))
            # Detect the exposed PCB edge slab row band from the horizontal
            # silhouette width profile.  Use the same band helper and uniform
            # scale as side-view processing so measured heights and projected
            # cutouts agree with the plane image.
            slab_top = slab_bottom = None
            slab_t_px = 0.0
            expected_t_px = max(2.0, float(self.board_thickness_mm) * max(scale, 1e-6))
            band = _detect_side_slab_band(mask, (x0, y0, x1, y1), expected_thickness_px=expected_t_px)
            if band is not None:
                top_row, bottom_row, length = band
                ratio = length / max(1e-6, expected_t_px)
                if length < 0.55 * bh and 0.45 <= ratio <= 1.9:
                    slab_top, slab_bottom = top_row, bottom_row
                    slab_t_px = float(length)

            scale_bbox = scale
            scale_consistency = 1.0

            segments: list[dict[str, Any]] = []
            for c in wall_conns:
                a, b = _interval_for(c)
                pa, pb = sorted((u_to_px(a), u_to_px(b)))
                ia = max(x0, int(round(pa)))
                ib = min(x1, int(round(pb)))
                if ib <= ia:
                    continue
                tops: list[float] = []
                bots: list[float] = []
                for x in range(ia, ib + 1):
                    if x in col_rows:
                        t_y, b_y = col_rows[x]
                        tops.append(float(t_y))
                        bots.append(float(b_y))
                if len(tops) < 4:
                    continue
                top_px = float(np.percentile(tops, 10))
                bot_px = float(np.percentile(bots, 90))
                height_px = max(0.0, bot_px - top_px)
                if height_px < 3.0:
                    continue
                total_h = height_px / max(1e-6, scale) * g_sy
                conn_side = str(c.get("side", "top"))
                height_use = None
                above_top = None
                if slab_top is not None and slab_bottom is not None:
                    if conn_side == "bottom":
                        below_px = max(0.0, bot_px - float(slab_bottom))
                        if below_px >= 2.0:
                            height_use = below_px / max(1e-6, scale) * g_sy
                            above_top = -float(height_use)
                    else:
                        above_px = max(0.0, float(slab_top) - top_px)
                        if above_px >= 2.0:
                            height_use = above_px / max(1e-6, scale) * g_sy
                            above_top = float(height_use)
                if height_use is None:
                    # Without a visible slab baseline the raw column span includes
                    # board/backside components; do not apply an uncalibrated height.
                    continue
                col_coverage = len(tops) / max(1, ib - ia + 1)
                clutter = float(mask.sum()) / max(1.0, float(mask.shape[0] * mask.shape[1]))
                conf = float(max(0.25, min(1.0, 0.35 + 0.55 * col_coverage)))
                if slab_t_px <= 0:
                    conf *= 0.5
                # Cluttered views (large blue battery/paper blobs) or views whose
                # silhouette/slab scales disagree get lower weight when fusing
                # measurements across repeated photos of the same wall.
                conf *= float(max(0.25, min(1.0, 1.0 - 4.0 * clutter)))
                if not (0.85 <= scale_consistency <= 1.15):
                    conf *= 0.45
                height_use = float(max(0.2, min(max(0.2, self.height_mm), height_use)))
                seg = {
                    "label": str(c.get("label", "Connector")),
                    "kind": str(c.get("kind", "connector")),
                    "wall": role,
                    "side": conn_side,
                    "u0_mm": round(a, 3), "u1_mm": round(b, 3),
                    "px0": int(ia), "px1": int(ib),
                    "top_px": round(top_px, 1), "bottom_px": round(bot_px, 1),
                    "height_px": round(height_px, 1),
                    "height_mm": round(height_use, 3),
                    "total_height_mm": round(total_h, 3),
                    "above_board_top_mm": round(float(above_top if above_top is not None else height_use), 3),
                    "confidence": round(conf, 3),
                    "member_keys": [str(k) for k in (c.get("member_keys") or [])],
                    "source_part_id": str(c.get("id", "")),
                }
                segments.append(seg)
                for key in seg["member_keys"]:
                    per_feature.setdefault(key, []).append({**seg, "view_id": v["id"]})
            slab_thickness_mm = (slab_t_px / scale_bbox * g_sy) if slab_t_px > 0 and scale_bbox > 0 else None
            if slab_thickness_mm is not None and 0.2 <= slab_thickness_mm <= 5.0:
                thickness_values.append({"view_id": v["id"], "wall": role, "thickness_mm": round(slab_thickness_mm, 3), "confidence": 0.5})
            analysis = {
                "role": role,
                "status": "ok" if segments else "no_matching_connectors",
                "bbox_px": [int(x0), int(y0), int(x1), int(y1)],
                "wall_mm": round(lw, 3),
                "px_per_mm": round(scale, 3),
                "guide_scale": [round(g_sx, 4), round(g_sy, 4)],
                "scale_source": "silhouette_bbox",
                "u_mirrored": mirrored,
                "slab_rows_px": [round(float(slab_top), 1), round(float(slab_bottom), 1)] if slab_top is not None else None,
                "slab_thickness_mm": round(slab_thickness_mm, 3) if slab_thickness_mm is not None else None,
                "segments": segments,
                "score_direct": round(float(direct_score), 3),
                "score_mirrored": round(float(mirrored_score), 3),
            }
            v["side_analysis"] = analysis
            v["metrics"] = {**(v.get("metrics") or {}), "side_calibration": analysis}
            fused.append({"view_id": v["id"], **analysis})
        # Fuse per-feature measurements across all side photos by weighted median.
        plan_views = {v["id"]: v for v in self.views if v.get("role") in PLAN_ROLES}
        for key, measures in per_feature.items():
            if ":" not in key:
                continue
            vid, fid = key.split(":", 1)
            view = plan_views.get(vid)
            if view is None:
                continue
            feat = next((f for f in (view.get("features") or []) if str(f.get("id")) == fid), None)
            if feat is None:
                continue
            if feat.get("confirmed") or str(feat.get("height_source") or "") == "manual":
                continue
            max_conf = max(max(0.05, float(m.get("confidence", 0.5))) for m in measures)
            kept_measures = [m for m in measures if float(m.get("confidence", 0.0)) >= 0.82 * max_conf]
            if not kept_measures:
                kept_measures = measures
            weighted = sorted(
                ((float(m.get("height_mm", 0.0)), max(0.05, float(m.get("confidence", 0.5)))) for m in kept_measures),
                key=lambda item: item[0],
            )
            if not weighted:
                continue
            total_w = sum(w for _v, w in weighted)
            acc = 0.0
            median_h = weighted[-1][0]
            for val, w in weighted:
                acc += w
                if acc >= total_w * 0.5:
                    median_h = val
                    break
            preset = feat.get("height_preset_mm", feat.get("height_mm", 2.0))
            feat["height_preset_mm"] = float(preset)
            feat["height_mm"] = round(max(0.2, min(max(0.2, float(self.height_mm)), float(median_h))), 3)
            feat["height_source"] = "side_view"
            feat["height_confidence"] = round(max(float(m.get("confidence", 0.5)) for m in measures), 3)
            feat["height_measured_mm"] = round(
                sum(
                    float(m.get("total_height_mm", median_h)) * max(0.05, float(m.get("confidence", 0.5)))
                    for m in kept_measures
                ) / max(1e-9, total_w),
                3,
            )
            feat["height_above_top_mm"] = round(float(median_h), 3)
            feat["height_measured_in_views"] = sorted({str(m.get("view_id")) for m in kept_measures})
        self.side_measurements = fused
        if thickness_values:
            vals = sorted(float(t["thickness_mm"]) for t in thickness_values)
            self.thickness_measured_mm = round(vals[len(vals) // 2], 3)
        else:
            self.thickness_measured_mm = None
        return fused

    def set_role(self, view_id: str, role: str) -> None:
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}")
        v = self.view(view_id)
        v["role"] = role
        v["role_source"] = "manual"
        if role not in PLAN_ROLES:
            v["features"] = [f for f in (v.get("features") or []) if f.get("source") != "projected"]
        self.process_view(view_id, force=True)
        self._fuse_plan_outlines()
        if role in PLAN_ROLES:
            self.classify_side_roles()
            for sv in self.views:
                if sv.get("role") in SIDE_ROLES and sv.get("role_source") == "auto_content":
                    self.process_view(sv["id"], force=True)
        self.analyze_side_views()
        self.project_cutouts()
        self._build_llm_inputs()
        self.compute_guidance()
        self.save()

    def _write_side_padded_image(self, view: dict[str, Any], *, apply_guide: bool = False) -> dict[str, Any]:
        """Render the full oriented side photo into a padded plane-mm frame.

        The regular side ``plane_image`` is cropped to the detected silhouette
        bbox and fixed to the 0..wall x 0..height envelope.  Guide scaling or a
        missed object part can therefore clip the board.  This padded canvas
        keeps the same source-to-plane mapping but adds a contextual margin on
        every side, using the whole oriented source photo so landmarks remain
        visible for guides and part/hole placement.
        """
        if str(view.get("role", "")) not in SIDE_ROLES or not view.get("id"):
            return {}
        photo = view.get("photo") or ""
        if not photo or not Path(photo).is_file():
            return {}
        try:
            source = self._side_transform_image(
                load_image_rgb(photo),
                int(view.get("rotation_deg") or 0) % 360,
                bool(view.get("flip_h")),
            )
        except Exception:  # noqa: BLE001
            return {}
        h_src, w_src = source.shape[:2]
        local_w, local_h = plane_dims(view["role"], self.width_mm, self.depth_mm, self.height_mm)
        target = view.get("image_px") or []
        try:
            target_w, target_h = float(target[0]), float(target[1])
        except (IndexError, TypeError, ValueError):
            return {}
        if target_w < 2 or target_h < 2 or local_w <= 1e-9 or local_h <= 1e-9:
            return {}
        bbox = view.get("source_bbox_px") or [0, 0, w_src, h_src]
        try:
            cx0, cy0, cx1, cy1 = (float(v) for v in bbox)
        except (TypeError, ValueError):
            return {}
        if cx1 - cx0 < 1.0 or cy1 - cy0 < 1.0:
            return {}
        ox, oy, ox2, oy2 = side_content_rect(view)
        if ox2 - ox < 1.0 or oy2 - oy < 1.0:
            return {}
        ppm_x = target_w / local_w
        ppm_y = target_h / local_h
        sx = (ox2 - ox) / (cx1 - cx0)
        sy = (oy2 - oy) / (cy1 - cy0)
        A = np.array([
            [sx, 0.0, ox - cx0 * sx],
            [0.0, sy, oy - cy0 * sy],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        raw_px_to_mm = np.diag([1.0 / ppm_x, 1.0 / ppm_y, 1.0])
        T = view_guide_matrix(view) if apply_guide else np.eye(3, dtype=np.float64)
        pad_mm = max(8.0, min(PLANE_PAD_MM, 0.5 * max(local_w, local_h)))
        frame_x0, frame_y0 = -pad_mm, -pad_mm
        frame_x1, frame_y1 = local_w + pad_mm, local_h + pad_mm
        outline = view.get("outline_mm") or []
        calibrated = int(view.get("side_geometry_version") or 1) >= SIDE_GEOMETRY_VERSION
        if calibrated:
            # Show the full oriented source photo in the wall frame so the
            # Analyze clean preview matches the original composition (no blank
            # letterbox and no squeeze); include the nominal wall in case the
            # photo does not cover the whole frame.
            corners = np.array([[0.0, 0.0, 1.0], [float(w_src), 0.0, 1.0],
                                [float(w_src), float(h_src), 1.0], [0.0, float(h_src), 1.0]])
            mapped = (A @ corners.T).T
            src_x = mapped[:, 0] / max(1e-9, ppm_x)
            src_y = mapped[:, 1] / max(1e-9, ppm_y)
            if not is_identity(T):
                pts = np.column_stack([src_x, src_y])
                mapped_mm = (T[:2, :2] @ pts.T) + T[:2, 2:3]
                src_x, src_y = mapped_mm[0], mapped_mm[1]
            frame_x0 = min(0.0, float(src_x.min()))
            frame_y0 = min(0.0, float(src_y.min()))
            frame_x1 = max(local_w, float(src_x.max()))
            frame_y1 = max(local_h, float(src_y.max()))
        if len(outline) >= 2:
            try:
                pts = np.asarray(outline, dtype=np.float64).reshape(-1, 2)
                if np.all(np.isfinite(pts)):
                    margin = 0.5 if calibrated else pad_mm
                    frame_x0 = min(frame_x0, float(pts[:, 0].min()) - margin)
                    frame_y0 = min(frame_y0, float(pts[:, 1].min()) - margin)
                    frame_x1 = max(frame_x1, float(pts[:, 0].max()) + margin)
                    frame_y1 = max(frame_y1, float(pts[:, 1].max()) + margin)
            except (TypeError, ValueError):
                pass
        size_w = max(1.0, frame_x1 - frame_x0)
        size_h = max(1.0, frame_y1 - frame_y0)
        raw_w = size_w * ppm_x
        raw_h = size_h * ppm_y
        # Keep the padded canvas at a practical preview resolution while
        # always covering the nominal frame and the current transformed outline.
        max_side = 1600.0
        out_scale = min(1.0, max_side / max(float(raw_w), float(raw_h)))
        out_w_px = max(2, int(round(raw_w * out_scale)))
        out_h_px = max(2, int(round(raw_h * out_scale)))
        origin_x, origin_y = frame_x0, frame_y0
        out_ppm_x = out_w_px / size_w
        out_ppm_y = out_h_px / size_h
        mm_to_pad_px = np.array([
            [out_ppm_x, 0.0, -origin_x * out_ppm_x],
            [0.0, out_ppm_y, -origin_y * out_ppm_y],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        M = mm_to_pad_px @ T @ raw_px_to_mm @ A
        try:
            padded = cv2.warpAffine(
                source, M[:2], (out_w_px, out_h_px), flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT, borderValue=(238, 238, 234),
            )
        except Exception:  # noqa: BLE001
            return {}
        path = self.dir / "views" / str(view["id"]) / "plane_padded.png"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(padded).save(path)
        except OSError:
            return {}
        return {
            "padded_plane_image": str(path),
            "padded_origin_mm": [round(origin_x, 4), round(origin_y, 4)],
            "padded_size_mm": [round(size_w, 4), round(size_h, 4)],
            "padded_px_per_mm": [round(out_ppm_x, 4), round(out_ppm_y, 4)],
        }

    def ensure_padded_view_image(self, view_id: str) -> dict[str, Any]:
        """Create the padded side canvas lazily for older project files."""
        v = self.view(view_id)
        if str(v.get("role", "")) not in SIDE_ROLES or not v.get("processed"):
            return v
        padded = v.get("padded_plane_image") or ""
        if padded and Path(padded).is_file():
            porigin = v.get("padded_origin_mm") or []
            psize = v.get("padded_size_mm") or []
            lorigin = v.get("llm_origin_mm") or []
            lsize = v.get("llm_size_mm") or []
            llm = v.get("llm_input") or ""
            current = (
                bool(v.get("llm_padded"))
                and bool(llm) and Path(llm).is_file()
                and len(porigin) == 2 and len(psize) == 2
                and len(lorigin) == 2 and len(lsize) == 2
                and abs(float(porigin[0]) - float(lorigin[0])) < 0.01
                and abs(float(porigin[1]) - float(lorigin[1])) < 0.01
                and abs(float(psize[0]) - float(lsize[0])) < 0.01
                and abs(float(psize[1]) - float(lsize[1])) < 0.01
            )
            if not current:
                self._build_llm_inputs()
                self.save()
            return v
        plane = v.get("plane_image") or ""
        if not plane or not Path(plane).is_file():
            return v
        fields = self._write_side_padded_image(v, apply_guide=True)
        if not fields:
            return v
        v.update(fields)
        self._build_llm_inputs()
        self.save()
        return v

    def ensure_all_padded_views(self) -> bool:
        """Migrate every processed side view to a padded canvas once on project load."""
        changed = False
        for v in list(self.views):
            if str(v.get("role", "")) not in SIDE_ROLES or not v.get("processed"):
                continue
            before = self._capture_view_padded_signature(v)
            self.ensure_padded_view_image(str(v["id"]))
            if self._capture_view_padded_signature(v) != before:
                changed = True
        return changed

    def _migrate_side_mapping(self) -> tuple[bool, bool]:
        """One-time repair of the legacy right/left nominal wall convention."""
        changed = False
        need_analysis = False
        for v in self.views:
            if str(v.get("role", "")) not in SIDE_ROLES or not v.get("processed"):
                continue
            mapping_ver = int(v.get("side_mapping_version") or 0)
            if mapping_ver < SIDE_MAPPING_VERSION:
                # Older code had right/left nominal u swapped.  Their stored
                # wall_u_flipped flag is toggled so the effective raw mapping
                # and all existing cutouts/guides stay on the same pixel side.
                if str(v.get("role")) in ("right", "left"):
                    v["wall_u_flipped"] = not bool(v.get("wall_u_flipped", False))
                if not isinstance(v.get("wall_u_flipped"), bool):
                    need_analysis = True
                v["side_mapping_version"] = SIDE_MAPPING_VERSION
                changed = True
            elif not isinstance(v.get("wall_u_flipped"), bool):
                need_analysis = True
        return changed, need_analysis

    def _heal_mirrored_side_cutouts(self) -> bool:
        """Repair locked linked side cutouts left mirrored by an old wall map."""
        W, D, H = self.width_mm, self.depth_mm, self.height_mm
        parts = self.joint_parts(include_disabled=True, include_side_only=True, include_side_members=True)
        candidates = [
            c for c in parts
            if self._is_connector_feature(c)
            or any(str(k) in self.part_walls for k in (c.get("member_keys") or []))
        ]
        changed = False
        for v in self.views:
            role = str(v.get("role", ""))
            if role not in SIDE_ROLES or not v.get("processed"):
                continue
            lw, _lh = plane_dims(role, W, D, H)
            for f in v.get("features") or []:
                if not isinstance(f, dict) or f.get("disabled"):
                    continue
                if not (f.get("geometry_locked") or f.get("confirmed")):
                    continue
                if str(f.get("source")) not in ("projected", "assigned"):
                    continue
                links = {
                    str(f.get("projected_from") or ""),
                    str(f.get("assigned_from") or ""),
                    *(str(k) for k in (f.get("source_part_keys") or [])),
                }
                links.discard("")
                if not links:
                    continue
                scored: list[tuple[int, dict[str, Any]]] = []
                for c in candidates:
                    keys = {str(k) for k in (c.get("member_keys") or [])}
                    score = 0
                    pf = str(f.get("projected_from") or "")
                    if pf and (pf == str(c.get("id") or "") or pf in keys):
                        score = max(score, 3)
                    if str(f.get("assigned_from") or "") in keys:
                        score = max(score, 2)
                    if keys & links:
                        score = max(score, 2)
                    if score > 0 and self._wall_for_part(c) == role:
                        scored.append((score, c))
                if not scored:
                    continue
                _score, part = max(scored, key=lambda item: item[0])
                try:
                    mapped = self._side_box_for_part(v, part)
                    raw = self._view_box_to_raw(v, mapped)
                    mirror_raw = {
                        "x_mm": lw - (raw["x_mm"] + raw["w_mm"]),
                        "y_mm": raw["y_mm"],
                        "w_mm": raw["w_mm"],
                        "h_mm": raw["h_mm"],
                    }
                    mirror_q = self._view_box_from_raw(v, mirror_raw)
                except (TypeError, ValueError, KeyError):
                    continue
                fx, fw = float(f.get("x_mm", 0.0)), float(f.get("w_mm", 0.0))
                mx, mw = float(mapped.get("x_mm", 0.0)), float(mapped.get("w_mm", 0.0))
                if (
                    abs(fx - mx) > 1.0
                    and abs(fx - float(mirror_q.get("x_mm", 0.0))) <= 2.5
                    and abs(fw - float(mirror_q.get("w_mm", 0.0))) <= 2.5
                    and abs(fw - mw) <= 2.5
                ):
                    f["x_mm"] = round(mx, 4)
                    f["w_mm"] = round(mw, 4)
                    f["wall"] = role
                    changed = True
        return changed

    def migrate_side_geometry(self) -> bool:
        """Reprocess legacy side views with slab-anchored, non-squeezed geometry.

        Older projects mapped the whole side silhouette into the wall height and
        may carry stale vertical Z-guide transforms that crushed the image.  The
        new processing keys off the measured PCB slab; stale side guides are
        re-seeded from plan-view guides only (never the old Z squeeze).  Manual
        and still-linked confirmed cutouts are kept; orphaned auto cutouts are
        regenerated from the plan parts.  Also migrates the legacy right/left
        nominal wall convention and heals locked linked cutouts left mirrored.
        """
        mapping_changed, need_analysis = self._migrate_side_mapping()
        stale: list[dict[str, Any]] = []
        for v in self.views:
            if str(v.get("role", "")) not in SIDE_ROLES or not v.get("processed"):
                continue
            if int(v.get("side_geometry_version") or 1) >= SIDE_GEOMETRY_VERSION:
                continue
            has_pipeline_geometry = bool(v.get("side_analysis") or (v.get("metrics") or {}).get("side_calibration"))
            if has_pipeline_geometry and v.get("photo") and Path(str(v["photo"])).is_file():
                stale.append(v)
        if not stale:
            if need_analysis:
                self.analyze_side_views()
            if mapping_changed or need_analysis:
                self.project_cutouts(refresh_only=True)
                healed = self._heal_mirrored_side_cutouts()
                if healed or mapping_changed or need_analysis:
                    self.compute_guidance()
                    try:
                        self._build_llm_inputs()
                    except Exception:  # noqa: BLE001
                        pass
                    self.save()
                    return True
            healed = self._heal_mirrored_side_cutouts()
            if healed:
                self.project_cutouts(refresh_only=True)
                self.compute_guidance()
                self.save()
                return True
            return False
        plan_guides = [
            v for v in self.views
            if str(v.get("role", "")) in PLAN_ROLES and v.get("guides")
        ]
        plan_keys: set[str] = set()
        role_view: dict[str, str] = {}
        for pv in self.plan_views():
            role = str(pv.get("role", ""))
            role_view.setdefault(role, str(pv.get("id", "")))
            if role == "top":
                role_view["top"] = str(pv.get("id", ""))
            for f in pv.get("features") or []:
                if isinstance(f, dict):
                    plan_keys.add(f"{pv.get('id')}:{f.get('id')}")

        def _links_plan(f: dict[str, Any]) -> bool:
            links = {str(f.get("assigned_from") or ""), str(f.get("projected_from") or "")}
            links.update(str(k) for k in (f.get("source_part_keys") or []))
            for link in links:
                if not link:
                    continue
                if link in plan_keys:
                    return True
                if ":" in link:
                    prefix, fid = link.split(":", 1)
                    vid = role_view.get(prefix)
                    if vid and f"{vid}:{fid}" in plan_keys:
                        return True
            return False

        snapshots: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for v in stale:
            snap = copy.deepcopy(v)
            preserved = []
            for f in v.get("features") or []:
                if not isinstance(f, dict):
                    continue
                src = str(f.get("source") or "")
                if src == "manual":
                    preserved.append(f)
                elif (src == "assigned" or bool(f.get("confirmed"))) and _links_plan(f):
                    f["geometry_locked"] = True
                    preserved.append(f)
            v.pop("guides", None)
            v.pop("guide_transform", None)
            v["features"] = preserved
            snapshots.append((v, snap))
        reprocessed: list[dict[str, Any]] = []
        for v, snap in snapshots:
            try:
                self.process_view(str(v["id"]), force=True)
                reprocessed.append(self.view(str(v["id"])))
            except Exception:  # noqa: BLE001
                v.clear()
                v.update(snap)
                continue
        if not reprocessed:
            if mapping_changed or need_analysis:
                if need_analysis:
                    self.analyze_side_views()
                self.project_cutouts(refresh_only=True)
                healed = self._heal_mirrored_side_cutouts()
                if healed or mapping_changed or need_analysis:
                    self.compute_guidance()
                    try:
                        self._build_llm_inputs()
                    except Exception:  # noqa: BLE001
                        pass
                    self.save()
                    return True
            healed = self._heal_mirrored_side_cutouts()
            if healed:
                self.project_cutouts(refresh_only=True)
                self.compute_guidance()
                self.save()
                return True
            return False
        top_exists = any(
            x.get("role") == "top" and x.get("plane_image") and Path(x["plane_image"]).is_file()
            for x in self.plan_views()
        )
        plan_mode = self.plan_alignment()
        for v in reprocessed:
            role = str(v.get("role", ""))
            allowed = ROLE_LOCAL_AXES.get(role, {})
            seeds: dict[str, dict[str, Any]] = {}
            for pv in plan_guides:
                prole = str(pv.get("role", ""))
                for axis, g in (pv.get("guides") or {}).items():
                    if axis in seeds or axis not in allowed or axis not in ROLE_LOCAL_AXES.get(prole, {}):
                        continue
                    try:
                        seeds[axis] = project_guide(
                            pv, prole, v, role, axis, g,
                            width_mm=self.width_mm, depth_mm=self.depth_mm, height_mm=self.height_mm,
                            plan_mode=plan_mode, top_exists=top_exists,
                        )
                    except ValueError:
                        pass
            if seeds:
                self._apply_view_guides(str(v["id"]), seeds)
        self.analyze_side_views()
        self.project_cutouts()
        self._heal_mirrored_side_cutouts()
        self.compute_guidance()
        try:
            self._build_llm_inputs()
        except Exception:  # noqa: BLE001
            pass
        self.save()
        return True

    @staticmethod
    def _capture_view_padded_signature(view: dict[str, Any]) -> tuple[Any, ...]:
        return (
            str(view.get("padded_plane_image") or ""),
            tuple(view.get("padded_origin_mm") or []),
            tuple(view.get("padded_size_mm") or []),
            str(view.get("llm_input") or ""),
            tuple(view.get("llm_origin_mm") or []),
            tuple(view.get("llm_size_mm") or []),
        )

    def _warp_view_image(self, view: dict[str, Any], key: str, origin: Sequence[float], size: Sequence[float], C: np.ndarray) -> None:
        path = view.get(key)
        if not path or not Path(path).is_file():
            return
        try:
            img = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
        except OSError:
            return
        h, w = img.shape[:2]
        ox, oy = float(origin[0]), float(origin[1])
        sw, sh = max(1e-9, float(size[0])), max(1e-9, float(size[1]))
        S = np.array([[w / sw, 0.0, -ox * w / sw], [0.0, h / sh, -oy * h / sh], [0.0, 0.0, 1.0]], dtype=np.float64)
        M = S @ C @ np.linalg.inv(S)
        warped = cv2.warpPerspective(
            img, M, (w, h), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(238, 238, 234),
        )
        Image.fromarray(warped).save(path)

    def _transform_view_by_matrix(
        self, view: dict[str, Any], C: np.ndarray, *, transform_side_features: bool = False,
    ) -> None:
        """Apply a local-plane correction to the processed view outputs."""
        if is_identity(C):
            return
        role = str(view.get("role", ""))
        local_w, local_h = plane_dims(role, self.width_mm, self.depth_mm, self.height_mm)
        self._warp_view_image(view, "plane_image", (0.0, 0.0), (local_w, local_h), C)
        if view.get("padded_plane_image"):
            origin = view.get("padded_origin_mm") or [0.0, 0.0]
            size = view.get("padded_size_mm") or [local_w, local_h]
            self._warp_view_image(view, "padded_plane_image", origin, size, C)
        if view.get("outline_mm"):
            mapped = apply_affine(C, view["outline_mm"])
            margin = float(OUTLINE_EDIT_MARGIN_MM)
            if mapped:
                m = np.asarray(mapped, dtype=np.float64)
                needed = max(
                    0.0,
                    float(-m[:, 0].min()),
                    float(m[:, 0].max() - local_w),
                    float(-m[:, 1].min()),
                    float(m[:, 1].max() - local_h),
                )
                margin = max(margin, needed + 1.0)
            view["outline_mm"] = normalize_polygon_mm(mapped, local_w, local_h, margin_mm=margin)
        sx, tx = float(C[0, 0]), float(C[0, 2])
        sy, ty = float(C[1, 1]), float(C[1, 2])
        if role in PLAN_ROLES or (role in SIDE_ROLES and transform_side_features):
            for f in view.get("features") or []:
                if not isinstance(f, dict):
                    continue
                try:
                    f["x_mm"] = round(float(f.get("x_mm", 0.0)) * sx + tx, 4)
                    f["y_mm"] = round(float(f.get("y_mm", 0.0)) * sy + ty, 4)
                    f["w_mm"] = round(abs(float(f.get("w_mm", 0.0))) * abs(sx), 4)
                    f["h_mm"] = round(abs(float(f.get("h_mm", 0.0))) * abs(sy), 4)
                    if role in SIDE_ROLES and "height_mm" in f:
                        f["height_mm"] = f["h_mm"]
                except (TypeError, ValueError):
                    continue
            board = view.get("board")
            if isinstance(board, dict):
                board["outline_mm"] = view.get("outline_mm") or []
                dia_scale = math.sqrt(max(1e-9, abs(sx * sy)))
                for key in ("holes", "hole_candidates"):
                    for item in board.get(key) or []:
                        if not isinstance(item, dict) or "x_mm" not in item or "y_mm" not in item:
                            continue
                        try:
                            item["x_mm"] = round(float(item["x_mm"]) * sx + tx, 4)
                            item["y_mm"] = round(float(item["y_mm"]) * sy + ty, 4)
                            if "diameter_mm" in item:
                                item["diameter_mm"] = round(float(item["diameter_mm"]) * dia_scale, 4)
                        except (TypeError, ValueError):
                            continue
                corners = board.get("corners_px") or []
                if len(corners) == 4:
                    H_old = image_to_board_homography(np.asarray(corners, dtype=np.float64), self.width_mm, self.depth_mm)
                    H_new = C @ H_old
                    frame = np.array([[0.0, 0.0], [self.width_mm, 0.0], [self.width_mm, self.depth_mm], [0.0, self.depth_mm]], dtype=np.float64)
                    new_corners = apply_homography(np.linalg.inv(H_new), frame)
                    board["corners_px"] = [[float(x), float(y)] for x, y in new_corners]
        self._store_outline_measurements(view, view.get("outline_mm") or [])

    def _plan_views_with_images(self) -> list[dict[str, Any]]:
        return [v for v in self.plan_views() if v.get("plane_image") and Path(v["plane_image"]).is_file()]

    def _sync_outline_after_guide(self, view: dict[str, Any]) -> None:
        """Keep the shared top/bottom outline aligned after a guide transforms a view."""
        if view.get("role") not in PLAN_ROLES:
            return
        valid = self._plan_views_with_images()
        if len(valid) <= 1:
            return
        top = next((v for v in valid if v.get("role") == "top"), None)
        if view.get("role") == "bottom" and top is not None:
            # The bottom view calibrates its photo against the canonical top
            # outline; it must never move the shared outline away from top.
            self._sync_shared_outline(top)
        else:
            self._sync_shared_outline(view)

    def _apply_view_guides(self, view_id: str, guides: Mapping[str, Mapping[str, Any]] | None) -> dict[str, Any]:
        v = self.view(view_id)
        role = str(v.get("role", ""))
        if role not in ROLES:
            raise ValueError("Assign a view role before placing guides")
        if role in SIDE_ROLES and v.get("processed"):
            self.ensure_padded_view_image(view_id)
            v = self.view(view_id)
        cleaned = validate_guides(guides, role)
        T_old = view_guide_matrix(v)
        C = compute_guide_correction(
            cleaned, role,
            width_mm=self.width_mm, depth_mm=self.depth_mm,
            height_mm=self.height_mm, thickness_mm=self.board_thickness_mm,
            current=T_old, board_top_z_mm=self.board_top_z_mm,
        )
        new_guides = transform_guides(cleaned, C) if cleaned else {}
        if not is_identity(C):
            self._transform_view_by_matrix(v, C, transform_side_features=True)
        v["guides"] = new_guides
        T_new = C @ T_old
        if is_identity(T_new):
            v.pop("guide_transform", None)
        else:
            v["guide_transform"] = [[round(float(x), 8) for x in row] for row in T_new]
        if role in SIDE_ROLES and v.get("processed") and not is_identity(C):
            padded_fields = self._write_side_padded_image(v, apply_guide=True)
            if padded_fields:
                v.update(padded_fields)
        self._sync_outline_after_guide(v)
        self._sync_plan_holes_after_guide(v)
        return v

    def _copy_guide(self, guide: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "p1": [float(guide["p1"][0]), float(guide["p1"][1])],
            "p2": [float(guide["p2"][0]), float(guide["p2"][1])],
            "length_mm": guide.get("length_mm"),
        }

    def set_view_guides(self, view_id: str, guides: Mapping[str, Mapping[str, Any]] | None) -> dict[str, Any]:
        """Set axis guides on a view and apply the resulting scale/offset calibration.

        New guides are seeded into every other processed view where the same
        physical axis is visible, using the already calculated view geometry
        for an approximate initial placement.  Endpoints stay per-view so each
        photo can be aligned to its own landmarks; a changed physical length is
        kept in sync across those views.
        """
        v = self.view(view_id)
        old_guides = {str(k): self._copy_guide(g) for k, g in (v.get("guides") or {}).items() if isinstance(g, Mapping)}
        old_axes = set(old_guides)
        v = self._apply_view_guides(view_id, guides)
        new_guides = {str(k): self._copy_guide(g) for k, g in (v.get("guides") or {}).items() if isinstance(g, Mapping)}
        plan_mode = self.plan_alignment()
        top_exists = any(x.get("role") == "top" and x.get("plane_image") and Path(x["plane_image"]).is_file() for x in self.plan_views())
        for axis, guide in new_guides.items():
            added = axis not in old_axes
            old_len = old_guides.get(axis, {}).get("length_mm") if axis in old_axes else None
            new_len = guide.get("length_mm")
            length_changed = axis in old_axes and old_len != new_len
            if not added and not length_changed:
                continue
            for other in list(self.views):
                if other.get("id") == v.get("id"):
                    continue
                role = str(other.get("role", ""))
                if axis not in ROLE_LOCAL_AXES.get(role, {}) or not other.get("processed"):
                    continue
                oguides = {
                    str(k): self._copy_guide(g)
                    for k, g in (other.get("guides") or {}).items()
                    if isinstance(g, Mapping)
                }
                existing = oguides.get(axis)
                if existing is None:
                    oguides[axis] = project_guide(
                        v, str(v.get("role", "")), other, role, axis, guide,
                        width_mm=self.width_mm, depth_mm=self.depth_mm, height_mm=self.height_mm,
                        plan_mode=plan_mode, top_exists=top_exists,
                    )
                    self._apply_view_guides(other["id"], oguides)
                elif length_changed or (added and existing.get("length_mm") != new_len and new_len is not None):
                    updated = self._copy_guide(existing)
                    updated["length_mm"] = new_len
                    oguides[axis] = updated
                    self._apply_view_guides(other["id"], oguides)
        self._build_llm_inputs()
        self.analyze_side_views()
        self.project_cutouts()
        self.compute_guidance()
        self.save()
        return v

    def clear_view_guides(self, view_id: str) -> dict[str, Any]:
        return self.set_view_guides(view_id, {})

    def _remap_side_features_for_orientation(
        self, v: dict[str, Any], *, old_role: str, old_rot: int, old_flip: bool,
    ) -> None:
        """Keep preserved side features aligned when role/orientation changes."""
        role = str(v.get("role", ""))
        if role not in SIDE_ROLES:
            return
        old_rot = int(old_rot) % 360
        old_flip = bool(old_flip)
        new_rot = int(v.get("rotation_deg") or 0) % 360
        new_flip = bool(v.get("flip_h"))
        delta = side_orientation_delta(old_rot, old_flip, new_rot, new_flip) if old_role == role else None
        lw, lh = plane_dims(role, self.width_mm, self.depth_mm, self.height_mm)
        for f in v.get("features") or []:
            if not isinstance(f, dict):
                continue
            x, y = float(f.get("x_mm", 0.0)), float(f.get("y_mm", 0.0))
            w, h = float(f.get("w_mm", 1.0)), float(f.get("h_mm", 1.0))
            if delta is not None:
                if delta[0]:
                    f["x_mm"] = round(lw - (x + w), 4)
                    x = float(f["x_mm"])
                if delta[1]:
                    f["y_mm"] = round(lh - (y + h), 4)
                    y = float(f["y_mm"])
            linked = bool(
                str(f.get("source")) in ("projected", "assigned")
                or f.get("projected_from") or f.get("assigned_from")
                or f.get("source_part_keys")
            )
            if linked or old_role != role:
                # A real image orientation/role change invalidates old auto
                # projection locks; project_cutouts() will regenerate linked
                # cutouts from the plan with the new wall map.
                f.pop("geometry_locked", None)

    def apply_view_role_transform(self, view_id: str, role: str, rotation_deg: int, flip_h: bool) -> None:
        """Atomically set manual role + orientation and reprocess once."""
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}")
        v = self.view(view_id)
        old_role = str(v.get("role") or "")
        old_rot = int(v.get("rotation_deg") or 0) % 360
        old_flip = bool(v.get("flip_h"))
        v["role"] = role
        v["role_source"] = "manual"
        v["rotation_deg"] = int(rotation_deg) % 360
        v["flip_h"] = bool(flip_h)
        v["orientation_source"] = "manual"
        v["guides"] = {}
        v.pop("guide_transform", None)
        v.pop("wall_u_flipped", None)
        if role not in PLAN_ROLES:
            v["features"] = [f for f in (v.get("features") or []) if f.get("source") != "projected"]
        self.process_view(view_id, force=True)
        self._remap_side_features_for_orientation(
            v, old_role=old_role, old_rot=old_rot, old_flip=old_flip,
        )
        self._fuse_plan_outlines()
        if role in PLAN_ROLES:
            self.classify_side_roles()
            for sv in self.views:
                if sv.get("role") in SIDE_ROLES and sv.get("role_source") == "auto_content":
                    self.process_view(sv["id"], force=True)
        self.analyze_side_views()
        self.project_cutouts()
        self._build_llm_inputs()
        self.compute_guidance()
        self.save()

    def set_transform(self, view_id: str, *, rotation_deg: int | None = None, flip_h: bool | None = None, offset_mm: list[float] | None = None, scale_fix: float | None = None) -> None:
        v = self.view(view_id)
        old_role = str(v.get("role") or "")
        old_rot = int(v.get("rotation_deg") or 0) % 360
        old_flip = bool(v.get("flip_h"))
        orientation_changed = rotation_deg is not None or flip_h is not None
        if rotation_deg is not None:
            v["rotation_deg"] = int(rotation_deg) % 360
        if flip_h is not None:
            v["flip_h"] = bool(flip_h)
        if orientation_changed:
            v["orientation_source"] = "manual"
            v["guides"] = {}
            v.pop("guide_transform", None)
            # Orientation changed: wall_u_flipped will be re-detected by analyze_side_views.
            v.pop("wall_u_flipped", None)
        if offset_mm is not None:
            v["offset_mm"] = [round(float(offset_mm[0]), 3), round(float(offset_mm[1]), 3)]
        if scale_fix is not None:
            v["scale_fix"] = max(0.2, min(5.0, float(scale_fix)))
        self.process_view(view_id, force=True)
        if orientation_changed:
            self._remap_side_features_for_orientation(
                v, old_role=old_role, old_rot=old_rot, old_flip=old_flip,
            )
        self._fuse_plan_outlines()
        self.analyze_side_views()
        self.project_cutouts()
        self._build_llm_inputs()
        self.compute_guidance()
        self.save()

    def top_view(self) -> dict[str, Any] | None:
        return self._best_plan_view("top")

    # -- editing (called from UI / tests) -----------------------------------

    @staticmethod
    def _store_outline_measurements(view: dict[str, Any], poly: Sequence[Sequence[float]]) -> dict[str, Any]:
        meas = measure_outline_mm(poly)
        view["outline_measurements"] = meas
        return meas

    def update_outline(self, view_id: str, outline_mm: Sequence[Sequence[float]]) -> None:
        v = self.view(view_id)
        local_w, local_h = plane_dims(v["role"], self.width_mm, self.depth_mm, self.height_mm)
        poly = normalize_polygon_mm(outline_mm, local_w, local_h, margin_mm=OUTLINE_EDIT_MARGIN_MM)
        if not polygon_is_simple(poly):
            raise ValueError("outline edges cross; adjust the shape points")
        v["outline_mm"] = poly
        self._store_outline_measurements(v, poly)
        v["outline_source"] = "manual_edit"
        v["status"] = "manual_outline"
        # Top and bottom plan views share one physical PCB outline (mirrored);
        # synchronize every plan view unless the user detached shared editing.
        if v["role"] in PLAN_ROLES and v.get("shared_outline", True):
            mode = self.plan_alignment()
            top_exists = bool([x for x in self.views_for_role("top") if x.get("plane_image") and Path(x["plane_image"]).is_file()])
            canonical = transform_plan_points(poly, mode, local_w, local_h) if (v["role"] == "bottom" and top_exists) else poly
            self._sync_plan_outline_to_all(
                canonical, source="manual_edit", mode=mode, top_exists=top_exists,
                primary_view_id=v["id"],
                res={"concave_count": (v.get("metrics") or {}).get("outline_concave"),
                     "area_ratio": (v.get("metrics") or {}).get("outline_area_ratio"),
                     "method": (v.get("metrics") or {}).get("outline_method")},
            )
            v["outline_source"] = "manual_edit"
            v["status"] = "manual_outline"
        if v["role"] in PLAN_ROLES:
            self._build_llm_inputs()
        self.compute_guidance()
        self.save()

    def update_features(self, view_id: str, features: Sequence[dict[str, Any]], *, sync: bool = True) -> None:
        """Replace one view's features and propagate geometry edits to linked views.

        A physical component can be detected in top and bottom plan photos and
        projected/assigned onto side-wall views.  Dragging/resizing it in one
        view must move every linked member: plan members are mapped through the
        measured top/bottom alignment, while side-wall members use the wall
        projection (front/back follow top x/width, right/left follow y/depth,
        and the vertical axis uses the component height).
        """
        v = self.view(view_id)
        local_w, local_h = plane_dims(v["role"], self.width_mm, self.depth_mm, self.height_mm)
        lim = OVERHANG_LIMIT_MM
        out = []
        for raw in features:
            f = dict(raw)
            for key, default in (("x_mm", 0.0), ("y_mm", 0.0), ("w_mm", 1.0), ("h_mm", 1.0)):
                val = float(f.get(key, default))
                if not math.isfinite(val):
                    raise ValueError(f"{key} must be a finite number")
                f[key] = val
            if f["w_mm"] < 0.2 or f["h_mm"] < 0.2:
                raise ValueError("width and height must be at least 0.2 mm")
            if (
                f["x_mm"] < -lim - 1e-6
                or f["y_mm"] < -lim - 1e-6
                or f["x_mm"] + f["w_mm"] > local_w + lim + 1e-6
                or f["y_mm"] + f["h_mm"] > local_h + lim + 1e-6
            ):
                raise ValueError(f"part is more than {lim:g} mm outside the {local_w:g} x {local_h:g} mm plane")
            out.append(f)
        old_by_id = {
            str(f.get("id")): f
            for f in (v.get("features") or [])
            if isinstance(f, dict)
        }
        changed: list[tuple[dict[str, Any], dict[str, Any], bool, bool]] = []
        side_z_updates: list[tuple[dict[str, Any], dict[str, Any], tuple[float, float]]] = []
        for new_f in out:
            old_f = old_by_id.get(str(new_f.get("id")))
            if old_f is None:
                continue
            if v["role"] in SIDE_ROLES:
                old_h = float(old_f.get("h_mm", 0.0))
                new_h = float(new_f.get("h_mm", 0.0))
                old_height = float(old_f.get("height_mm", 0.0))
                new_height = float(new_f.get("height_mm", 0.0))
                if abs(new_h - old_h) <= 1e-6 and abs(new_height - old_height) > 1e-6:
                    new_f["h_mm"] = round(new_height, 4)
                    new_h = new_height
                elif abs(new_h - old_h) > 1e-6:
                    new_f["height_mm"] = round(new_h, 4)
            moved = any(
                abs(float(new_f.get(k, 0.0)) - float(old_f.get(k, 0.0))) > 1e-6
                for k in ("x_mm", "y_mm", "w_mm", "h_mm")
            )
            height_changed = abs(float(new_f.get("height_mm", 0.0)) - float(old_f.get("height_mm", 0.0))) > 1e-6
            if v["role"] in SIDE_ROLES and abs(float(new_f.get("h_mm", 0.0)) - float(old_f.get("h_mm", 0.0))) > 1e-6:
                height_changed = True
            # A pure vertical move in a side view changes only that wall's
            # vertical (z) placement; it must never feed back into the plan
            # x/y footprint (which would make components overlap in top view).
            vertical_only = (
                v["role"] in SIDE_ROLES
                and abs(float(new_f.get("y_mm", 0.0)) - float(old_f.get("y_mm", 0.0))) > 1e-6
                and not height_changed
                and all(
                    abs(float(new_f.get(k, 0.0)) - float(old_f.get(k, 0.0))) <= 1e-6
                    for k in ("x_mm", "w_mm", "h_mm", "height_mm")
                )
            )
            if v["role"] in SIDE_ROLES:
                old_z = self._side_z_range_for_view(
                    v, float(old_f.get("y_mm", 0.0)), float(old_f.get("h_mm", 0.0)),
                )
                new_z = self._side_z_range_for_view(
                    v, float(new_f.get("y_mm", 0.0)), float(new_f.get("h_mm", 0.0)),
                )
                if abs(new_z[0] - old_z[0]) > 1e-5 or abs(new_z[1] - old_z[1]) > 1e-5:
                    side_z_updates.append((new_f, old_f, new_z))
            elif v["role"] in PLAN_ROLES and height_changed:
                # Direct plan-height edits re-anchor the part on its board side.
                height = max(0.0, float(new_f.get("height_mm", 0.0) or 0.0))
                top_z = max(0.0, min(float(self.height_mm), float(self.board_top_z_mm)))
                thick = max(0.2, float(self.board_thickness_mm))
                if v["role"] == "bottom":
                    new_f["z_min_mm"] = round(top_z - thick - height, 4)
                    new_f["z_max_mm"] = round(top_z - thick, 4)
                else:
                    new_f["z_min_mm"] = round(top_z, 4)
                    new_f["z_max_mm"] = round(top_z + height, 4)
            if vertical_only:
                new_f["confirmed"] = True
            if v["role"] in SIDE_ROLES and (vertical_only or moved or height_changed):
                # Explicit side-view placement is a manual geometry override;
                # automatic plan regeneration must not silently discard it.
                new_f["geometry_locked"] = True
            if not vertical_only and (moved or height_changed):
                changed.append((new_f, old_f, moved, height_changed))
        v["features"] = out
        synced = False
        if sync and changed:
            parts_all = self.joint_parts(include_disabled=True, include_side_only=True, include_side_members=True)
            for new_f, old_f, _moved, height_changed in changed:
                if new_f.get("disabled"):
                    continue
                own_key = f"{view_id}:{new_f.get('id')}"
                group = self._group_for_feature(v, old_f, parts_all) or self._group_for_feature(v, new_f, parts_all)
                group_keys = [str(k) for k in (group or {}).get("member_keys") or []]
                if v["role"] in PLAN_ROLES and own_key not in group_keys:
                    group_keys.append(own_key)
                if v["role"] in SIDE_ROLES and group is not None and not group.get("has_plan", True):
                    # Standalone side part (possibly auto-grouped duplicates on
                    # this view): mirror local box geometry to same-view siblings.
                    for key in group_keys:
                        if key == own_key or not key.startswith(view_id + ":"):
                            continue
                        other_id = key.split(":", 1)[1]
                        tf = next((x for x in v["features"] if str(x.get("id")) == other_id), None)
                        if tf is None or tf.get("disabled"):
                            continue
                        for k in ("x_mm", "y_mm", "w_mm", "h_mm"):
                            tf[k] = new_f.get(k, tf.get(k))
                        tf["height_mm"] = new_f.get("height_mm", new_f.get("h_mm", tf.get("height_mm")))
                        if new_f.get("confirmed"):
                            tf["confirmed"] = True
                        synced = True
                    continue
                old_phys: dict[str, Any] | None = None
                if v["role"] in PLAN_ROLES:
                    old_mapped = self._plan_physical_box(v, old_f)
                    mapped = self._plan_physical_box(v, new_f)
                    old_phys = {
                        "x0": old_mapped["x_mm"], "y0": old_mapped["y_mm"],
                        "w": old_mapped["w_mm"], "d": old_mapped["h_mm"],
                        "height": float(old_f.get("height_mm", 2.0) or 0.0),
                        "side": str((group or {}).get("side") or v["role"]),
                    }
                    phys = {
                        "x0": mapped["x_mm"], "y0": mapped["y_mm"],
                        "w": mapped["w_mm"], "d": mapped["h_mm"],
                        "height": float(new_f.get("height_mm", 2.0) or 0.0),
                        "side": str((group or {}).get("side") or v["role"]),
                    }
                    oz0, oz1 = self._explicit_part_z(old_f)
                    if oz0 is not None and oz1 is not None:
                        old_phys["z_min_mm"], old_phys["z_max_mm"] = oz0, oz1
                    pz0, pz1 = self._explicit_part_z(new_f)
                    if pz0 is not None and pz1 is not None:
                        phys["z_min_mm"], phys["z_max_mm"] = pz0, pz1
                    size_changed = (
                        abs(float(new_f.get("w_mm", 0.0)) - float(old_f.get("w_mm", 0.0))) > 1e-6
                        or abs(float(new_f.get("h_mm", 0.0)) - float(old_f.get("h_mm", 0.0))) > 1e-6
                    )
                else:
                    old_phys = self._physical_box_from_side(v, old_f, group)
                    phys = self._physical_box_from_side(v, new_f, group)
                    if phys is None:
                        continue
                    size_changed = abs(float(new_f.get("w_mm", 0.0)) - float(old_f.get("w_mm", 0.0))) > 1e-6
                if self._apply_linked_geometry(
                    own_key, group, group_keys, phys, old_phys, size_changed,
                    height_changed=height_changed, source_confirmed=bool(new_f.get("confirmed")),
                ):
                    synced = True
        if sync and side_z_updates:
            parts_all = self.joint_parts(include_disabled=True, include_side_only=True, include_side_members=True)
            for new_f, old_f, (z_min, z_max) in side_z_updates:
                if new_f.get("disabled"):
                    continue
                own_key = f"{view_id}:{new_f.get('id')}"
                group = self._group_for_feature(v, new_f, parts_all) or self._group_for_feature(v, old_f, parts_all)
                if group is None:
                    continue
                group_keys = [str(k) for k in (group.get("member_keys") or [])]
                if own_key not in group_keys:
                    group_keys.append(own_key)
                z_min_r, z_max_r = round(float(z_min), 4), round(float(z_max), 4)
                total_h = round(z_max_r - z_min_r, 4)
                source_confirmed = bool(new_f.get("confirmed"))
                for key in group_keys:
                    if ":" not in key:
                        continue
                    tvid, tfid = key.split(":", 1)
                    try:
                        tv = self.view(tvid)
                    except KeyError:
                        continue
                    tf = next(
                        (x for x in (tv.get("features") or []) if isinstance(x, dict) and str(x.get("id")) == tfid),
                        None,
                    )
                    if tf is None or tf.get("disabled"):
                        continue
                    if tv.get("role") in PLAN_ROLES:
                        tf["z_min_mm"] = z_min_r
                        tf["z_max_mm"] = z_max_r
                        tf["height_mm"] = total_h
                        tf["height_source"] = "manual"
                        if source_confirmed:
                            tf["confirmed"] = True
                        synced = True
                    elif tv.get("role") in SIDE_ROLES and key != own_key:
                        cy, ch = self._z_range_to_side_y(tv, z_min_r, z_max_r)
                        tf["y_mm"] = round(cy, 4)
                        tf["h_mm"] = round(ch, 4)
                        tf["height_mm"] = round(ch, 4)
                        if source_confirmed:
                            tf["confirmed"] = True
                        synced = True
                if v["role"] in SIDE_ROLES and new_f.get("id") == old_f.get("id"):
                    new_f["height_mm"] = round(float(new_f.get("h_mm", total_h)), 4)
        if synced:
            self.project_cutouts()
        self.save()

    def _group_for_feature(
        self, view: dict[str, Any], feature: dict[str, Any], parts: Sequence[dict[str, Any]],
    ) -> dict[str, Any] | None:
        key = f"{view['id']}:{feature.get('id')}"
        for part in parts:
            if key in [str(k) for k in (part.get("member_keys") or [])]:
                return part
        if view.get("role") in SIDE_ROLES:
            links = {str(feature.get("assigned_from") or "")}
            links.update(str(k) for k in (feature.get("source_part_keys") or []))
            links.discard("")
            projected_from = str(feature.get("projected_from") or "")
            for part in parts:
                pkeys = [str(k) for k in (part.get("member_keys") or [])]
                pkey_set = set(pkeys)
                if links & pkey_set:
                    return part
                if projected_from and (projected_from == str(part.get("id") or "") or projected_from in pkey_set):
                    return part
        return None

    def _plan_physical_box(self, view: dict[str, Any], feature: dict[str, Any]) -> dict[str, Any]:
        mapped = self._plan_box_to_top_world(view, feature)
        return {
            "x_mm": float(mapped["x_mm"]),
            "y_mm": float(mapped["y_mm"]),
            "w_mm": float(mapped["w_mm"]),
            "h_mm": float(mapped["h_mm"]),
        }

    def _physical_box_from_side(
        self, view: dict[str, Any], feature: dict[str, Any], group: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        if group is None:
            return None
        role = str(view.get("role", ""))
        if role not in SIDE_ROLES:
            return None
        x0, y0, w, d = self._side_feature_to_world_axis(view, feature, group)
        z_min, z_max = self._side_z_range_for_view(
            view,
            float(feature.get("y_mm", 0.0)),
            float(feature.get("h_mm", group.get("height_mm", 2.0)) or 2.0),
        )
        height = max(0.2, z_max - z_min)
        return {
            "x0": x0, "y0": y0, "w": max(0.2, w), "d": max(0.2, d),
            "height": height,
            "z_min_mm": z_min, "z_max_mm": z_max,
            "side": str(feature.get("side") or group.get("side") or "top"),
        }

    def _apply_physical_box_to_plan(
        self, target_view: dict[str, Any], target: dict[str, Any], phys: dict[str, Any], *, update_height: bool,
    ) -> None:
        world_box = {
            "x_mm": float(phys["x0"]), "y_mm": float(phys["y0"]),
            "w_mm": float(phys["w"]), "h_mm": float(phys["d"]),
        }
        geom = self._top_world_box_to_plan(target_view, world_box)
        for key in ("x_mm", "y_mm", "w_mm", "h_mm"):
            target[key] = round(float(geom[key]), 4)
        z0, z1 = self._explicit_part_z(phys)
        if z0 is not None and z1 is not None:
            target["z_min_mm"] = round(float(z0), 4)
            target["z_max_mm"] = round(float(z1), 4)
            target["height_mm"] = round(float(z1 - z0), 4)
            target["height_source"] = "manual"
        elif update_height:
            height = max(0.0, float(phys.get("height", 2.0) or 0.0))
            top_z = float(self.board_top_z_mm)
            thick = max(0.2, float(self.board_thickness_mm))
            if str(phys.get("side") or target_view.get("role") or "top") == "bottom":
                target["z_min_mm"] = round(top_z - thick - height, 4)
                target["z_max_mm"] = round(top_z - thick, 4)
            else:
                target["z_min_mm"] = round(top_z, 4)
                target["z_max_mm"] = round(top_z + height, 4)
            target["height_mm"] = round(height, 4)
            target["height_source"] = "manual"

    def _apply_physical_box_to_side(
        self, target_view: dict[str, Any], target: dict[str, Any], phys: dict[str, Any],
    ) -> None:
        role = str(target_view.get("role", ""))
        local_w, _local_h = plane_dims(role, self.width_mm, self.depth_mm, self.height_mm)
        world_box = {
            "x_mm": float(phys["x0"]), "y_mm": float(phys["y0"]),
            "w_mm": float(phys["w"]), "h_mm": float(phys["d"]),
        }
        side = str(target.get("side") or phys.get("side") or "top")
        z0, z1 = self._explicit_part_z(phys)
        mapped = self._side_box_for_world(
            target_view, world_box,
            height_mm=float(phys.get("height", 2.0) or 2.0), side=side,
            z_min_mm=z0, z_max_mm=z1,
        )
        cx, cw = mapped["x_mm"], mapped["w_mm"]
        cy, ch = mapped["y_mm"], mapped["h_mm"]
        cx = max(0.0, min(max(0.0, local_w - 0.2), cx))
        cw = max(0.2, min(cw, max(0.2, local_w - cx)))
        target["x_mm"] = round(cx, 4)
        target["y_mm"] = round(cy, 4)
        target["w_mm"] = round(cw, 4)
        target["h_mm"] = round(ch, 4)
        target["height_mm"] = round(ch, 4)

    def _apply_linked_geometry(
        self,
        own_key: str,
        group: dict[str, Any] | None,
        group_keys: Sequence[str],
        phys: dict[str, Any],
        old_phys: dict[str, Any] | None,
        size_changed: bool,
        *,
        height_changed: bool,
        source_confirmed: bool = False,
    ) -> bool:
        group_key_set = {str(k) for k in group_keys if str(k)}
        group_ids = {str((group or {}).get("id") or "")}
        local_ids = {k.split(":", 1)[-1] for k in group_key_set}
        changed = False
        # Pure translation (drag) keeps each view's own detected box size and
        # shifts every linked member by the same 3D delta; a height edit keeps
        # target widths and only updates vertical placement; resize edits use
        # the full edited physical box.
        preserve_size = bool(old_phys is not None and not size_changed)
        dx = (float(phys["x0"]) - float(old_phys["x0"])) if old_phys is not None else 0.0
        dy = (float(phys["y0"]) - float(old_phys["y0"])) if old_phys is not None else 0.0
        # 1. Linked plan members on every top/bottom view (mirrored per alignment).
        for key in group_keys:
            if key == own_key or ":" not in key:
                continue
            tvid, tfid = key.split(":", 1)
            try:
                tv = self.view(tvid)
            except KeyError:
                continue
            if tv.get("role") not in PLAN_ROLES:
                continue
            tf = next(
                (x for x in (tv.get("features") or []) if isinstance(x, dict) and str(x.get("id")) == tfid),
                None,
            )
            if tf is None or tf.get("disabled"):
                continue
            if preserve_size:
                old_tp = self._plan_physical_box(tv, tf)
                shifted = {
                    "x0": old_tp["x_mm"] + dx, "y0": old_tp["y_mm"] + dy,
                    "w": old_tp["w_mm"], "d": old_tp["h_mm"],
                    "height": float(phys.get("height", 2.0) or 0.0),
                    "side": str(phys.get("side") or "top"),
                }
                pz0, pz1 = self._explicit_part_z(phys)
                if pz0 is not None and pz1 is not None:
                    shifted["z_min_mm"], shifted["z_max_mm"] = pz0, pz1
                self._apply_physical_box_to_plan(tv, tf, shifted, update_height=height_changed)
            else:
                self._apply_physical_box_to_plan(tv, tf, phys, update_height=height_changed)
            if source_confirmed:
                tf["confirmed"] = True
            changed = True
        # 2. Linked side-wall features (projected cutouts or assigned features).
        for tv in self.views:
            if tv.get("role") not in SIDE_ROLES:
                continue
            local_w, _local_h = plane_dims(tv["role"], self.width_mm, self.depth_mm, self.height_mm)
            for tf in tv.get("features") or []:
                if not isinstance(tf, dict) or tf.get("disabled"):
                    continue
                tf_key = f"{tv['id']}:{tf.get('id')}"
                if tf_key == own_key:
                    continue
                if tf_key not in group_key_set and not self._feature_links_to_group(tf, group_key_set, group_ids, local_ids):
                    continue
                if preserve_size:
                    old_x = float(tf.get("x_mm", 0.0))
                    old_w = float(tf.get("w_mm", 0.2))
                    if height_changed:
                        self._apply_physical_box_to_side(tv, tf, phys)
                        tf["x_mm"], tf["w_mm"] = round(old_x, 4), round(old_w, 4)
                        changed = True
                    else:
                        # Shift along the wall only; preserve each wall feature's
                        # own width and vertical placement (which may be tuned).
                        # Canonical top-world deltas pass through raw nominal
                        # coordinates and the side view's own calibration.
                        top = self.top_view()
                        if top is not None:
                            top_sx, _ttx, top_sy, _tty = axis_scale_translation(top)
                            raw_dx = dx / top_sx
                            raw_dy = dy / top_sy
                        else:
                            raw_dx, raw_dy = dx, dy
                        role = str(tv.get("role", ""))
                        # When the side view's plane image has its u-axis reversed
                        # (wall_u_flipped=True), the direction of horizontal drag
                        # propagation must also be reversed so the cutout follows
                        # the part correctly in the actual displayed image.
                        wall_u_flipped = bool(tv.get("wall_u_flipped", False))
                        # Derivatives of wall_u_interval() relative to top x/y:
                        # front mirrors x, back follows x, right mirrors y, left follows y.
                        if role == "front":
                            side_raw_delta = raw_dx if wall_u_flipped else -raw_dx
                        elif role == "back":
                            side_raw_delta = -raw_dx if wall_u_flipped else raw_dx
                        elif role == "right":
                            side_raw_delta = raw_dy if wall_u_flipped else -raw_dy
                        else:  # left
                            side_raw_delta = -raw_dy if wall_u_flipped else raw_dy
                        side_sx, _stx, _ssy, _sty = axis_scale_translation(tv)
                        shift = side_sx * side_raw_delta
                        if abs(shift) > 1e-9:
                            nx = max(0.0, min(max(0.0, local_w - old_w), old_x + shift))
                            tf["x_mm"] = round(nx, 4)
                            changed = True
                else:
                    self._apply_physical_box_to_side(tv, tf, phys)
                    changed = True
        return changed

    @staticmethod
    def _feature_links_to_group(
        feature: dict[str, Any], group_keys: set[str], group_ids: set[str], local_ids: set[str],
    ) -> bool:
        if str(feature.get("assigned_from") or "") in group_keys:
            return True
        if group_keys & {str(k) for k in (feature.get("source_part_keys") or [])}:
            return True
        pf = str(feature.get("projected_from") or "")
        if pf and (pf in group_ids or pf in group_keys):
            return True
        return False

    def _sync_plan_holes_after_guide(self, view: dict[str, Any]) -> None:
        """Keep top/bottom holes physically mirrored after a guide transforms a plan view."""
        if view.get("role") not in PLAN_ROLES:
            return
        top = view if view.get("role") == "top" else self.top_view()
        top_exists = top is not None
        if view.get("role") == "bottom" and top_exists:
            canonical = [dict(h) for h in ((top.get("board") or {}).get("holes") or []) if isinstance(h, dict)]
        else:
            canonical = [dict(h) for h in ((view.get("board") or {}).get("holes") or []) if isinstance(h, dict)]
        self._write_plan_holes(canonical, mode=self.plan_alignment() if top_exists else "same", top_exists=top_exists)

    def _write_plan_holes(
        self, holes: Sequence[dict[str, Any]], *, mode: str, top_exists: bool,
    ) -> None:
        W, D = self.width_mm, self.depth_mm
        for v in self.plan_views():
            if not isinstance(v.get("board"), dict):
                continue
            out: list[dict[str, Any]] = []
            for h in holes:
                g = dict(h)
                if v["role"] == "bottom" and top_exists:
                    mapped = transform_plan_points([[float(g["x_mm"]), float(g["y_mm"])]], mode, W, D)[0]
                    g["x_mm"], g["y_mm"] = round(float(mapped[0]), 4), round(float(mapped[1]), 4)
                out.append(g)
            v["board"]["holes"] = out
            v.setdefault("metrics", {})["holes"] = len(out)

    def update_plan_holes(self, holes: Sequence[dict[str, Any]], *, from_view_id: str | None = None) -> None:
        """Write mounting holes to all plan views (mirrored for bottom).

        ``holes`` are canonical top-frame coordinates by default.  When
        ``from_view_id`` identifies a bottom plan view, its local coordinates
        are mapped back to the top frame first so bottom editing stays aligned.
        """
        W, D = self.width_mm, self.depth_mm
        top_exists = bool(self.views_for_role("top"))
        clean: list[dict[str, Any]] = []
        for raw in holes:
            if not isinstance(raw, dict):
                continue
            h = dict(raw)
            try:
                h["x_mm"] = round(float(h.get("x_mm", 0.0)), 4)
                h["y_mm"] = round(float(h.get("y_mm", 0.0)), 4)
                h["diameter_mm"] = round(float(h.get("diameter_mm", 0.0)), 4)
            except (TypeError, ValueError):
                continue
            h.setdefault("id", f"H{len(clean) + 1}")
            h.setdefault("source", "manual")
            h.setdefault("kind", "hole")
            h.setdefault("accepted", True)
            clean.append(h)
        mode = self.plan_alignment() if top_exists else "same"
        if from_view_id:
            src = self.view(from_view_id)
            if src.get("role") not in PLAN_ROLES:
                raise ValueError("holes can only be edited on top/bottom plan views")
            if src.get("role") == "bottom" and top_exists:
                for h in clean:
                    mapped = transform_plan_points([[h["x_mm"], h["y_mm"]]], mode, W, D)[0]
                    h["x_mm"], h["y_mm"] = round(float(mapped[0]), 4), round(float(mapped[1]), 4)
        self._write_plan_holes(clean, mode=mode, top_exists=top_exists)
        self.save()

    def normalize_plan_holes(self) -> bool:
        """Merge plan-view holes into one canonical set without dropping extras.

        Holes are matched by geometry (mapped into the top frame) rather than
        by ID alone, so genuinely different holes that happen to share an ID
        (e.g. H1 on top and H1 on bottom) are preserved with a unique ID.
        """
        plan_views = [v for v in self.plan_views() if isinstance(v.get("board"), dict)]
        if len(plan_views) <= 1:
            return False
        top = self.top_view()
        top_exists = top is not None and isinstance(top.get("board"), dict)
        mode = self.plan_alignment() if top_exists else "same"
        W, D = self.width_mm, self.depth_mm
        ordered = [v for v in plan_views if v.get("role") == "top"] + [v for v in plan_views if v.get("role") != "top"]
        canonical: list[dict[str, Any]] = []
        origins: list[str] = []
        used_ids: set[str] = set()
        for v in ordered:
            role = str(v.get("role", ""))
            for raw in (v.get("board") or {}).get("holes") or []:
                if not isinstance(raw, dict):
                    continue
                h = dict(raw)
                try:
                    hx, hy, hd = float(h.get("x_mm", 0.0)), float(h.get("y_mm", 0.0)), float(h.get("diameter_mm", 0.0))
                except (TypeError, ValueError):
                    continue
                if role == "bottom" and top_exists:
                    mapped = transform_plan_points([[hx, hy]], mode, W, D)[0]
                    hx, hy = float(mapped[0]), float(mapped[1])
                h["x_mm"], h["y_mm"] = round(hx, 4), round(hy, 4)
                match = None
                for idx, c in enumerate(canonical):
                    if origins[idx] == str(v.get("id")):
                        # Distinct holes detected in the same view are never merged.
                        continue
                    cx, cy, cd = float(c.get("x_mm", 0.0)), float(c.get("y_mm", 0.0)), float(c.get("diameter_mm", 0.0))
                    if math.hypot(hx - cx, hy - cy) <= 1.6 and (abs(hd - cd) <= 1.8 or min(hd, cd) <= 1.2):
                        match = c
                        break
                if match is not None:
                    continue
                hid = str(h.get("id") or "")
                if not hid or hid in used_ids:
                    n = 1
                    while f"H{n}" in used_ids:
                        n += 1
                    hid = f"H{n}"
                    h["id"] = hid
                used_ids.add(hid)
                canonical.append(h)
                origins.append(str(v.get("id")))
        if not canonical:
            return False
        before = [
            [(h.get("id"), h.get("x_mm"), h.get("y_mm"), h.get("diameter_mm")) for h in ((v.get("board") or {}).get("holes") or [])]
            for v in plan_views
        ]
        self._write_plan_holes(canonical, mode=mode, top_exists=top_exists)
        after = [
            [(h.get("id"), h.get("x_mm"), h.get("y_mm"), h.get("diameter_mm")) for h in ((v.get("board") or {}).get("holes") or [])]
            for v in plan_views
        ]
        if after == before:
            return False
        self.save()
        return True

    def join_part_keys(self, member_keys: Sequence[str]) -> list[str]:
        """Manually merge detections (from any views) into one physical component."""
        keys = [str(k) for k in dict.fromkeys(member_keys) if str(k)]
        if len(keys) < 2:
            return keys
        key_set = set(keys)
        merged = list(keys)
        remaining: list[list[str]] = []
        for group in self.manual_joins:
            if key_set & set(group):
                merged.extend(k for k in group if k not in merged)
            else:
                remaining.append(group)
        self.manual_joins = remaining + [merged]
        merged_set = set(merged)
        self.manual_splits = [p for p in self.manual_splits if not set(p) <= merged_set]
        # Explicitly link side-view cutouts in the merged group to its plan
        # members so projection, dragging and export all treat them as one part.
        plan_keys: list[str] = []
        side_entries: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for v in self.views:
            role = str(v.get("role", ""))
            for f in v.get("features") or []:
                if not isinstance(f, dict):
                    continue
                key = f"{v['id']}:{f.get('id')}"
                if key not in merged_set:
                    continue
                if role in PLAN_ROLES:
                    plan_keys.append(key)
                elif role in SIDE_ROLES:
                    side_entries.append((v, f))
        if plan_keys and side_entries:
            canonical_key = next(
                (k for k in plan_keys if (self.view(k.split(":", 1)[0]).get("role") == "top")),
                plan_keys[0],
            )
            for sv, sf in side_entries:
                sources = {str(k) for k in (sf.get("source_part_keys") or []) if str(k)}
                sources.update(plan_keys)
                sf["source_part_keys"] = sorted(sources)
                sf["assigned_from"] = canonical_key
                sf["projected_from"] = canonical_key
                sf["confirmed"] = True
                if not sf.get("wall"):
                    sf["wall"] = str(sv.get("role", ""))
        # Joining several detections in the same view should look like one box
        # on the canvas and in exports.  Keep one visible representative with
        # the union footprint; extra members stay in the model as hidden
        # duplicates and become visible again when Split is used.
        for v in self.views:
            role = str(v.get("role", ""))
            members = [
                f for f in (v.get("features") or [])
                if isinstance(f, dict) and f"{v['id']}:{f.get('id')}" in merged_set
            ]
            if len(members) < 2:
                continue
            primary = max(
                members,
                key=lambda f: (
                    1 if f.get("confirmed") else 0,
                    0 if f.get("merged_into") else 1,
                    1 if str(f.get("source", "")) in ("manual", "assigned") else 0,
                    -int(f.get("n", 0) or 0),
                ),
            )
            x0 = min(float(f.get("x_mm", 0.0)) for f in members)
            y0 = min(float(f.get("y_mm", 0.0)) for f in members)
            x1 = max(float(f.get("x_mm", 0.0)) + float(f.get("w_mm", 0.0)) for f in members)
            y1 = max(float(f.get("y_mm", 0.0)) + float(f.get("h_mm", 0.0)) for f in members)
            w, h = round(x1 - x0, 4), round(y1 - y0, 4)
            for f in members:
                f.setdefault("merged_original", {
                    k: f.get(k) for k in ("x_mm", "y_mm", "w_mm", "h_mm", "height_mm")
                    if f.get(k) is not None
                })
                f["x_mm"], f["y_mm"] = round(x0, 4), round(y0, 4)
                f["w_mm"], f["h_mm"] = w, h
                if role in SIDE_ROLES:
                    f["height_mm"] = h
                f["confirmed"] = True
                if f is primary:
                    f.pop("merged_into", None)
                else:
                    f["merged_into"] = f"{v['id']}:{primary.get('id')}"
        self.save()
        return merged

    def split_part_keys(self, member_keys: Sequence[str]) -> list[list[str]]:
        """Break an automatic/manual merge: selected members stay separate parts."""
        keys = [str(k) for k in dict.fromkeys(member_keys) if str(k)]
        if len(keys) < 2:
            return []
        key_set = set(keys)
        self.manual_joins = [g for g in self.manual_joins if not (set(g) & key_set)]
        pairs = [list(p) for p in self.manual_splits]
        existing = {frozenset(p) for p in pairs}
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                pair = frozenset((a, b))
                if pair not in existing:
                    pairs.append([a, b])
                    existing.add(pair)
        self.manual_splits = pairs
        # Detach side cutouts that were linked to plan members in this group so
        # splitting really produces separate parts again.
        plan_keys_in_split: set[str] = set()
        plan_refs_in_split: set[str] = set()
        for key in keys:
            if ":" not in key:
                continue
            vid, fid = key.split(":", 1)
            try:
                v = self.view(vid)
            except KeyError:
                continue
            if v.get("role") in PLAN_ROLES:
                role = str(v.get("role"))
                plan_keys_in_split.add(key)
                plan_refs_in_split.update({
                    key, fid, f"{role}:{fid}", f"{role}:{vid}:{fid}",
                })
        for v in self.views:
            for f in v.get("features") or []:
                if not isinstance(f, dict):
                    continue
                key = f"{v['id']}:{f.get('id')}"
                merged_into = str(f.get("merged_into") or "")
                if key in key_set or merged_into in key_set:
                    original = f.pop("merged_original", None)
                    if isinstance(original, dict):
                        for field in ("x_mm", "y_mm", "w_mm", "h_mm", "height_mm"):
                            if field in original:
                                f[field] = original[field]
                    f.pop("merged_into", None)
                if v.get("role") not in SIDE_ROLES or key not in key_set:
                    continue
                if str(f.get("assigned_from") or "") in plan_keys_in_split:
                    f.pop("assigned_from", None)
                sources = [str(k) for k in (f.get("source_part_keys") or []) if str(k) not in plan_keys_in_split]
                if sources:
                    f["source_part_keys"] = sources
                else:
                    f.pop("source_part_keys", None)
                if str(f.get("projected_from") or "") in plan_refs_in_split or str(f.get("projected_from") or "") in plan_keys_in_split:
                    f.pop("projected_from", None)
                if (
                    not any(f.get(k) for k in ("assigned_from", "source_part_keys", "projected_from"))
                    and str(f.get("source")) == "projected"
                    and not f.get("confirmed")
                ):
                    f["confirmed"] = True
        self.save()
        return keys and pairs

    def _part_group_scope(
        self, member_keys: Sequence[str],
    ) -> tuple[list[str], set[str], list[dict[str, Any]], set[str], set[str]]:
        keys = [str(k) for k in dict.fromkeys(member_keys) if str(k)]
        key_set = set(keys)
        parts = self.joint_parts(include_disabled=True, include_side_only=True, include_side_members=True)
        groups = [
            p for p in parts
            if key_set & {str(k) for k in (p.get("member_keys") or [])}
        ]
        all_keys = set(key_set)
        for part in groups:
            all_keys.update(str(k) for k in (part.get("member_keys") or []))
        group_ids = {str(p.get("id") or "") for p in groups if p.get("id")}
        local_ids = {k.split(":", 1)[-1] for k in all_keys if ":" in k}
        return keys, all_keys, groups, group_ids, local_ids

    def set_parts_disabled(self, member_keys: Sequence[str], disabled: bool = True, *, save: bool = True) -> int:
        """Hide/exclude (or restore) physical components without deleting them.

        All linked plan/side members of each selected component are toggled so
        redundant detections can be switched off while keeping the important
        component; disabled parts are omitted from cutouts/ports/OBJ/SVG/DXF.
        """
        _keys, all_keys, _groups, group_ids, local_ids = self._part_group_scope(member_keys)
        if not all_keys:
            return 0
        changed = 0
        for v in self.views:
            role = str(v.get("role", ""))
            for f in v.get("features") or []:
                if not isinstance(f, dict):
                    continue
                key = f"{v['id']}:{f.get('id')}"
                linked = key in all_keys or (
                    role in SIDE_ROLES
                    and self._feature_links_to_group(f, all_keys, group_ids, local_ids)
                )
                if not linked:
                    continue
                if disabled:
                    if not f.get("disabled"):
                        f["disabled"] = True
                        changed += 1
                elif f.get("disabled"):
                    f.pop("disabled", None)
                    changed += 1
        self.project_cutouts()
        self.compute_guidance()
        if save:
            self.save()
        return changed

    def remove_part_keys(self, member_keys: Sequence[str], *, save: bool = True) -> dict[str, Any]:
        """Permanently remove physical component(s) and all linked copies.

        Deleting from the Parts list removes the top/bottom
        members, assigned/projected side-wall copies, manual join/split/wall
        overrides, then regenerates remaining cutouts.
        """
        keys, all_keys, _groups, group_ids, local_ids = self._part_group_scope(member_keys)
        if not all_keys:
            return {"removed_members": [], "removed_side_features": [], "removed_keys": []}
        removed_members: list[str] = []
        removed_side: list[str] = []
        for v in self.views:
            role = str(v.get("role", ""))
            kept: list[dict[str, Any]] = []
            for f in v.get("features") or []:
                if not isinstance(f, dict):
                    kept.append(f)
                    continue
                key = f"{v['id']}:{f.get('id')}"
                hit = key in all_keys or (
                    role in SIDE_ROLES
                    and self._feature_links_to_group(f, all_keys, group_ids, local_ids)
                )
                if hit:
                    (removed_members if role in PLAN_ROLES else removed_side).append(key)
                else:
                    kept.append(f)
            v["features"] = kept
        self.manual_joins = [
            [k for k in group if k not in all_keys]
            for group in self.manual_joins
        ]
        self.manual_joins = [group for group in self.manual_joins if len(group) >= 2]
        self.manual_splits = [
            [a, b] for a, b in self.manual_splits
            if a not in all_keys and b not in all_keys
        ]
        self.part_walls = {
            k: w for k, w in self.part_walls.items() if k not in all_keys
        }
        self.project_cutouts()
        self.compute_guidance()
        if save:
            self.save()
        return {
            "removed_members": removed_members,
            "removed_side_features": removed_side,
            "removed_keys": sorted(all_keys),
        }

    def _feature_for_key(self, key: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
        if ":" not in str(key):
            return None
        vid, fid = str(key).split(":", 1)
        try:
            v = self.view(vid)
        except KeyError:
            return None
        for f in v.get("features") or []:
            if isinstance(f, dict) and str(f.get("id")) == fid:
                return v, f
        return None

    def assign_part_to_view(
        self,
        member_keys: Sequence[str],
        target_view_id: str,
        *,
        wall: str | None = None,
    ) -> dict[str, Any]:
        """Place an existing physical component on another view.

        Idempotent: if the component already has a placement (or linked cutout)
        in the target view, that placement is reused instead of adding a
        duplicate.  Plan -> plan placements are mirrored through the measured
        alignment; plan -> side placements become wall cutouts.  A side-only
        component can also be placed on a plan view (using its wall coordinate
        along the known axis and a centered footprint on the unknown axis).
        """
        target = self.view(target_view_id)
        target_role = target["role"]
        if target_role not in ROLES:
            raise ValueError("target view has no valid role")
        _keys, all_keys, _groups, group_ids, local_ids = self._part_group_scope(member_keys)
        if not all_keys:
            raise ValueError("selected component was not found")
        W, D, H = self.width_mm, self.depth_mm, self.height_mm
        mode = self.plan_alignment()

        # Existing placement of this physical part in the target view?
        if target_role in PLAN_ROLES:
            target_members = sorted(k for k in all_keys if k.startswith(target["id"] + ":"))
            if target_members:
                found = self._feature_for_key(target_members[0])
                if found is not None:
                    return {
                        "view_id": target["id"], "feature_id": found[1].get("id"),
                        "member_key": target_members[0], "unchanged": True,
                        "feature": found[1],
                    }
            existing = next((
                f for f in target.get("features") or []
                if isinstance(f, dict)
                and str(f.get("source")) == "assigned"
                and str(f.get("assigned_from") or "") in all_keys
            ), None)
        else:
            existing = next((
                f for f in target.get("features") or []
                if isinstance(f, dict)
                and (
                    f"{target['id']}:{f.get('id')}" in all_keys
                    or self._feature_links_to_group(f, all_keys, group_ids, local_ids)
                )
            ), None)
            if existing is not None and f"{target['id']}:{existing.get('id')}" in all_keys:
                return {
                    "view_id": target["id"], "feature_id": existing.get("id"),
                    "member_key": f"{target['id']}:{existing.get('id')}",
                    "unchanged": True, "feature": existing,
                }

        # Find a plan source if one exists (prefer the top view).
        plan_entries: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
        side_entries: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
        for key in all_keys:
            found = self._feature_for_key(key)
            if found is None:
                continue
            sv, sf = found
            role = str(sv.get("role", ""))
            if role in PLAN_ROLES:
                plan_entries.append((key, sv, sf))
            elif role in SIDE_ROLES:
                side_entries.append((key, sv, sf))
        plan_entries.sort(key=lambda item: (0 if item[1].get("role") == "top" else 1, str(item[0])))
        side_entries.sort(key=lambda item: (0 if item[2].get("confirmed") else 1, str(item[0])))

        source_side_role: str | None = None
        if target_role in PLAN_ROLES:
            if plan_entries:
                source_key, sv, sf = plan_entries[0]
                srole = str(sv["role"])
                top_world = self._plan_box_to_top_world(sv, sf)
                mapped = self._top_world_box_to_plan(target, top_world)
                payload = {
                    k: v for k, v in sf.items()
                    if k not in (
                        "id", "n", "member_key", "merged_into", "disabled",
                        "assigned_from", "projected_from", "source_part_keys",
                        "source", "confirmed", "wall",
                    )
                }
                payload.update({
                    "x_mm": round(float(mapped.get("x_mm", 0.0)), 4),
                    "y_mm": round(float(mapped.get("y_mm", 0.0)), 4),
                    "w_mm": round(float(mapped.get("w_mm", 1.0)), 4),
                    "h_mm": round(float(mapped.get("h_mm", 1.0)), 4),
                    "assigned_from": source_key,
                    "source": "assigned",
                    "confirmed": False,
                })
            elif side_entries:
                source_key, sv, sf = side_entries[0]
                srole = str(sv.get("role", ""))
                source_side_role = srole
                raw_side = self._view_box_to_raw(sv, sf)
                u0 = float(raw_side.get("x_mm", 0.0))
                along = max(0.2, float(raw_side.get("w_mm", 1.0)))
                height = max(0.2, float(sf.get("height_mm", sf.get("h_mm", 2.0)) or 2.0))
                flipped = bool(sv.get("wall_u_flipped", False))
                axis0, axis_len = wall_u_to_world_axis(srole, W, D, u0, along, flipped=flipped)
                if srole in ("front", "back"):
                    x0, w = axis0, axis_len
                    d = max(0.2, min(D, w))
                    y0 = (D - d) / 2.0
                else:
                    y0, d = axis0, axis_len
                    w = max(0.2, min(W, d))
                    x0 = (W - w) / 2.0
                top_world_raw = {"x_mm": x0, "y_mm": y0, "w_mm": w, "h_mm": d}
                top_view = self.top_view()
                top_world = (
                    self._view_box_from_raw(top_view, top_world_raw)
                    if top_view is not None else top_world_raw
                )
                mapped = self._top_world_box_to_plan(target, top_world)
                x0, y0 = float(mapped["x_mm"]), float(mapped["y_mm"])
                w, d = float(mapped["w_mm"]), float(mapped["h_mm"])
                target_lw, target_lh = plane_dims(target_role, W, D, H)
                x0 = max(0.0, min(max(0.0, target_lw - 0.2), x0))
                y0 = max(0.0, min(max(0.0, target_lh - 0.2), y0))
                w = max(0.2, min(w, max(0.2, target_lw - x0)))
                d = max(0.2, min(d, max(0.2, target_lh - y0)))
                payload = {
                    "kind": str(sf.get("kind") or "connector"),
                    "label": str(sf.get("label") or "Connector"),
                    "x_mm": round(x0, 4), "y_mm": round(y0, 4),
                    "w_mm": round(w, 4), "h_mm": round(d, 4),
                    "height_mm": round(height, 4),
                    "z_mm": float(sf.get("z_mm", 0.0) or 0.0),
                    "confidence": float(sf.get("confidence", 0.5) or 0.5),
                    "source": "assigned", "confirmed": False,
                    "color": str(sf.get("color") or KIND_COLORS.get("connector", "#f97316")),
                    "assigned_from": source_key,
                }
            else:
                raise ValueError("selected component has no placeable geometry")
            if existing is not None:
                payload["id"] = existing.get("id")
                payload["n"] = existing.get("n")
                updated = self._retag_features(target, [payload])[0]
                existing.clear()
                existing.update(updated)
                feat = existing
                target_key = f"{target['id']}:{existing.get('id')}"
            else:
                feat = self._retag_features(target, [payload])[0]
                target.setdefault("features", []).append(feat)
                target_key = f"{target['id']}:{feat.get('id')}"
            side_keys = [k for k, _sv, _sf in side_entries]
            self.join_part_keys([source_key, target_key, *side_keys])
            wall_inherit = source_side_role
            saw_none = False
            if wall_inherit is None:
                for k in sorted(str(k) for k in all_keys):
                    val = self.part_walls.get(k)
                    if val in SIDE_ROLES:
                        wall_inherit = val
                        break
                    if val == "none":
                        saw_none = True
                if wall_inherit is None and saw_none:
                    wall_inherit = "none"
            if wall_inherit is None and side_entries:
                wall_inherit = str(side_entries[0][1].get("role", ""))
            if wall_inherit in SIDE_ROLES or wall_inherit == "none":
                # Preserve existing side-cutout wall when adding a plan placement,
                # so projection does not drift to another wall after edits/removal.
                plan_members_now = [str(k) for k in all_keys if self._feature_for_key(str(k)) and str(self._feature_for_key(str(k))[0].get("role", "")) in PLAN_ROLES]
                if target_key not in plan_members_now:
                    plan_members_now.append(target_key)
                if wall_inherit in SIDE_ROLES:
                    for k in plan_members_now:
                        self.part_walls[k] = str(wall_inherit)
                else:
                    self.part_walls[target_key] = "none"
                self.project_cutouts()
                self.save()
            return {
                "view_id": target["id"], "feature_id": feat.get("id"),
                "member_key": target_key, "source_key": source_key, "feature": feat,
            }

        # Side target: requires a plan placement to project from.
        if not plan_entries:
            raise ValueError("Place this part on Top or Bottom first, then add side views.")
        source_key, sv, sf = plan_entries[0]
        srole = str(sv.get("role", ""))
        top_box = self._plan_box_to_top_world(sv, sf)
        wall_role = str(wall or target_role)
        if wall_role not in SIDE_ROLES:
            raise ValueError("wall must be front/back/left/right")
        local_w, local_h = plane_dims(wall_role, W, D, H)
        z0, z1 = self._explicit_part_z({**sf, "side": srole})
        mapped = self._side_box_for_world(
            target, top_box,
            height_mm=float(sf.get("height_mm", top_box.get("height_mm", 6.0)) or 6.0),
            side=srole, z_min_mm=z0, z_max_mm=z1,
        )
        cx, cw = float(mapped["x_mm"]), float(mapped["w_mm"])
        cy, ch = float(mapped["y_mm"]), float(mapped["h_mm"])
        z_ref = max(0.0, min(H, self.board_top_z_mm))
        bottom_z = 0.0 if srole == "bottom" else z_ref
        cx = max(0.0, min(local_w - 0.2, cx))
        cw = max(0.2, min(cw, local_w - cx))
        # Explicitly placed manual geometry stays frozen; auto-assigned
        # placements remain linked to the plan unless the user edits them.
        geometry_locked = bool(
            target_role in SIDE_ROLES and existing is not None
            and str(existing.get("source")) == "manual"
        )
        plan_keys = sorted(k for k, _sv, _sf in plan_entries)
        payload = {
            "kind": str(sf.get("kind") or "connector"),
            "label": str(sf.get("label") or "Connector"),
            "x_mm": round(cx, 3), "y_mm": round(cy, 3),
            "w_mm": round(cw, 3), "h_mm": round(ch, 3),
            "height_mm": round(ch, 3), "z_mm": round(bottom_z, 3),
            "confidence": float(sf.get("confidence", 0.5) or 0.5),
            "source": "assigned", "confirmed": True,
            "geometry_locked": geometry_locked,
            "color": str(sf.get("color") or KIND_COLORS.get("connector", "#f97316")),
            "assigned_from": source_key, "wall": wall_role, "side": srole,
            "projected_from": source_key,
            "source_part_keys": plan_keys,
            "wall_map_sig": self._side_wall_map_signature(target),
        }
        if existing is not None:
            payload["id"] = existing.get("id")
            payload["n"] = existing.get("n")
            updated = self._retag_features(target, [payload])[0]
            existing.clear()
            existing.update(updated)
            feat = existing
        else:
            feat = self._retag_features(target, [payload])[0]
            target.setdefault("features", []).append(feat)
        # Adding another side view keeps existing auto-projected cutouts
        # (confirm them so project_cutouts does not remove them), making the
        # view chips additive instead of silently moving the wall.
        for v in self.views:
            role_v = str(v.get("role", ""))
            if v.get("id") == target.get("id") or role_v not in SIDE_ROLES:
                continue
            for f in v.get("features") or []:
                if not isinstance(f, dict) or f.get("disabled") or f.get("merged_into"):
                    continue
                if str(f.get("source")) != "projected" or f.get("confirmed"):
                    continue
                if self._feature_links_to_group(f, all_keys, group_ids, local_ids):
                    f["confirmed"] = True
                    if not f.get("wall"):
                        f["wall"] = role_v
        for key in plan_keys:
            self.part_walls[key] = wall_role
        self.project_cutouts()
        self.save()
        return {
            "view_id": target["id"], "feature_id": feat.get("id"),
            "member_key": f"{target['id']}:{feat.get('id')}", "source_key": source_key,
            "feature": feat,
        }

    def set_part_view_placement(
        self,
        member_keys: Sequence[str],
        target_view_id: str,
        enabled: bool,
        *,
        wall: str | None = None,
    ) -> dict[str, Any]:
        """Add or remove one placement of a physical part on a view.

        This is the single backend operation behind the UI's view chips:
        enabling adds a linked placement/cutout (idempotent), disabling removes
        only that view's placement while keeping the rest of the part intact.
        Removing the last side placement suppresses automatic re-projection.
        """
        target = self.view(target_view_id)
        if enabled:
            return self.assign_part_to_view(member_keys, target_view_id, wall=wall)
        _keys, all_keys, _groups, group_ids, local_ids = self._part_group_scope(member_keys)
        if not all_keys:
            return {"view_id": target["id"], "removed_keys": [], "unchanged": True}
        role = str(target.get("role", ""))
        removed: list[str] = []
        kept: list[dict[str, Any]] = []
        for f in target.get("features") or []:
            if not isinstance(f, dict):
                kept.append(f)
                continue
            key = f"{target['id']}:{f.get('id')}"
            linked = key in all_keys or (
                role in SIDE_ROLES and self._feature_links_to_group(f, all_keys, group_ids, local_ids)
            )
            if linked:
                removed.append(key)
            else:
                kept.append(f)
        if not removed:
            return {"view_id": target["id"], "removed_keys": [], "unchanged": True}
        target["features"] = kept
        removed_set = set(removed)
        self.manual_joins = [
            [k for k in group if k not in removed_set]
            for group in self.manual_joins
        ]
        self.manual_joins = [group for group in self.manual_joins if len(group) >= 2]
        self.manual_splits = [
            [a, b] for a, b in self.manual_splits
            if a not in removed_set and b not in removed_set
        ]
        for key in removed:
            self.part_walls.pop(key, None)
        # Drop stale references to the removed placement from linked features.
        for v in self.views:
            for f in v.get("features") or []:
                if not isinstance(f, dict):
                    continue
                srcs = [str(k) for k in (f.get("source_part_keys") or []) if str(k) not in removed_set]
                if srcs:
                    f["source_part_keys"] = srcs
                else:
                    f.pop("source_part_keys", None)
                if str(f.get("assigned_from") or "") in removed_set:
                    f.pop("assigned_from", None)
                if str(f.get("projected_from") or "") in removed_set:
                    f.pop("projected_from", None)
                if str(f.get("merged_into") or "") in removed_set:
                    f.pop("merged_into", None)
        remaining_keys = sorted(k for k in all_keys if k not in removed_set and self._feature_for_key(k) is not None)
        remaining_plan = [k for k in remaining_keys if str(self.view(k.split(":", 1)[0]).get("role", "")) in PLAN_ROLES]
        remaining_side = [k for k in remaining_keys if str(self.view(k.split(":", 1)[0]).get("role", "")) in SIDE_ROLES]
        if role in SIDE_ROLES and remaining_plan:
            if remaining_side:
                remaining_roles = [
                    str(self.view(k.split(":", 1)[0]).get("role", "")) for k in remaining_side
                ]
                wall_role = next((r for r in remaining_roles if r in SIDE_ROLES), "none")
                for key in remaining_plan:
                    self.part_walls[key] = wall_role
            else:
                for key in remaining_plan:
                    self.part_walls[key] = "none"
        self.project_cutouts()
        self.compute_guidance()
        self.save()
        return {
            "view_id": target["id"], "removed_keys": removed,
            "remaining_keys": remaining_keys, "unchanged": False,
        }

    def apply_llm_hints(self, hints: Sequence[dict[str, Any]] | dict[str, Any], *, save: bool = True) -> dict[str, Any]:
        """Merge local-VLM role/connector/outline/ignore hints, then reprocess.

        Accepted hint schema (per image filename or view id):
          {"views": {"<filename>": {"role": "top", "rotation_deg": 0, "frame": "plane",
              "outline_bbox_norm": [x0,y0,x1,y1],
              "outline_points": [[x,y], ...],
              "connectors": [{"label": "USB-A", "kind": "connector",
                              "bbox_norm": [x0,y0,x1,y1], "confidence": 0.8}],
              "ignored_elements": ["wires", "cutting mat"], "notes": "..."}}}
        A list of hint objects with a "photo"/"view_id" key is also accepted.

        Hints are never raw final geometry:
        - roles stay deterministic/manual; LLM role recorded as llm_role;
        - plan connector boxes are mapped to plane mm (directly when frame=plane
          from the cleaned rectified LLM input, otherwise through the calibrated
          photo homography) and merged/snapped onto deterministic CV boxes;
        - LLM outline points are snapped to the deterministic detailed contour
          (<= 1.4 mm), validated for simplicity/area, else discarded with a
          diagnostic in view.metrics;
        - ignored_elements/notes are stored as guidance only.
        """
        if isinstance(hints, dict):
            entries = hints.get("views") if isinstance(hints.get("views"), dict) else {}
            hint_items: list[tuple[str | None, dict[str, Any]]] = []
            if entries:
                for key, item in entries.items():
                    if isinstance(item, dict):
                        hint_items.append((str(key), item))
            else:
                hint_items = [(str(hints.get("view_id") or hints.get("photo") or ""), hints)]
        elif isinstance(hints, list):
            hint_items = [(str(item.get("view_id") or item.get("photo") or ""), item) for item in hints if isinstance(item, dict)]
        else:
            hint_items = []
        applied = {"roles": 0, "features": 0, "views": 0, "outline_points_views": 0, "outline_points_used": 0, "outline_bbox_used": 0, "ignored": 0}
        matched: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for key, hint in hint_items:
            view = None
            if key:
                for v in self.views:
                    if key in (v["id"], v["name"], Path(v["photo"]).name, v["photo"]):
                        view = v
                        break
            if view is None:
                continue
            applied["views"] += 1
            matched.append((view, hint))
            view["hints"] = {k: hint.get(k) for k in ("role", "rotation_deg", "frame", "outline_candidate", "ignored_elements", "notes") if k in hint}
            cand_hint = str(hint.get("outline_candidate") or "").strip().lower()
            if cand_hint in ("top", "bottom", "both", "combined"):
                view["llm_outline_candidate"] = cand_hint
            role = str(hint.get("role") or "").lower()
            role_changed = False
            if role in ROLES:
                view["llm_role"] = role
                if view["role"] == "unknown":
                    view["role"] = role
                    view["role_source"] = "llm"
                    role_changed = True
                    applied["roles"] += 1
            if hint.get("rotation_deg") is not None:
                try:
                    view["llm_rotation_deg"] = int(hint["rotation_deg"]) % 360
                except (TypeError, ValueError):
                    pass
            if isinstance(hint.get("outline_bbox_norm"), (list, tuple)) and len(hint["outline_bbox_norm"]) == 4:
                view["_llm_outline_bbox_norm"] = list(hint["outline_bbox_norm"])
            ign = hint.get("ignored_elements")
            if isinstance(ign, list):
                applied["ignored"] += len(ign)
            if role_changed or not view.get("processed") or not view.get("plane_image"):
                self.process_view(view["id"], force=True)

        # Fuse top/bottom outlines and rebuild cleaned LLM inputs BEFORE
        # applying connector/outline-point hints in plane coordinates.
        self._fuse_plan_outlines()
        self._build_llm_inputs()

        pending_outline: list[tuple[dict[str, Any], dict[str, Any]]] = []
        pending_bbox: list[tuple[dict[str, Any], list[float], float, float]] = []
        for view, hint in matched:
            if view["role"] in PLAN_ROLES:
                local_w, local_h = plane_dims(view["role"], self.width_mm, self.depth_mm, self.height_mm)
                llm_ox, llm_oy, llm_sw, llm_sh = self._llm_frame_mm(view, local_w, local_h)
                plane_frame = str(hint.get("frame") or "").lower() == "plane"
                homography = None
                board_info = view.get("board") or {}
                img_w, img_h = (float(v) for v in view.get("image_size_px", [0, 0]))
                if not plane_frame:
                    try:
                        corners = np.asarray(board_info.get("corners_px") or [], dtype=float).reshape(4, 2)
                        if corners.shape == (4, 2) and img_w > 0 and img_h > 0:
                            meas = [
                                Measurement("width", tuple(corners[0]), tuple(corners[1]), self.width_mm),
                                Measurement("depth", tuple(corners[0]), tuple(corners[3]), self.depth_mm),
                            ]
                            _cal, homography = solve_board_dimensions(corners, meas)
                    except Exception:
                        homography = None

                def to_plane_mm(bn: Sequence[float]) -> list[float] | None:
                    try:
                        a, b, c, d = (float(x) for x in bn)
                    except (TypeError, ValueError):
                        return None
                    if max(a, b, c, d) > 1.5:
                        a, b, c, d = a / 1000.0, b / 1000.0, c / 1000.0, d / 1000.0
                    a, c = sorted((max(0.0, min(1.0, a)), max(0.0, min(1.0, c))))
                    b, d = sorted((max(0.0, min(1.0, b)), max(0.0, min(1.0, d))))
                    if plane_frame or homography is None:
                        # Padded LLM canvas: normalized coords map through the
                        # full frame (including the overhang margin), preserving
                        # connectors located outside the PCB edge.
                        return [
                            llm_ox + a * llm_sw, llm_oy + b * llm_sh,
                            llm_ox + c * llm_sw, llm_oy + d * llm_sh,
                        ]
                    pts = [[a * img_w, b * img_h], [c * img_w, b * img_h], [c * img_w, d * img_h], [a * img_w, d * img_h]]
                    mapped = image_to_board(pts, homography)
                    xs = [float(p[0]) for p in mapped]
                    ys = [float(p[1]) for p in mapped]
                    return [max(0.0, min(xs)), max(0.0, min(ys)), min(local_w, max(xs)), min(local_h, max(ys))]

                raw_bbox = hint.get("outline_bbox_norm")
                if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
                    bbox_mm = to_plane_mm(raw_bbox)
                    if bbox_mm is not None:
                        pending_bbox.append((view, bbox_mm, local_w, local_h))
                        view["_llm_outline_bbox_mm"] = list(bbox_mm)

                norm = hint.get("connectors") or hint.get("features") or []
                if not isinstance(norm, list):
                    norm = []
                converted: list[dict[str, Any]] = []
                for item in norm[:200]:
                    if not isinstance(item, dict):
                        continue
                    box = item.get("bbox_mm")
                    if not (isinstance(box, (list, tuple)) and len(box) == 4):
                        bn = item.get("bbox_norm") or item.get("bbox")
                        if not (isinstance(bn, (list, tuple)) and len(bn) == 4):
                            continue
                        box = to_plane_mm(bn)
                        if box is None:
                            continue
                    try:
                        x0, y0, x1, y1 = (float(x) for x in box)
                    except (TypeError, ValueError):
                        continue
                    if x1 <= x0 or y1 <= y0:
                        continue
                    raw_conf = item.get("confidence", 0.6)
                    try:
                        conf = float(0.6 if raw_conf is None else raw_conf)
                    except (TypeError, ValueError):
                        conf = 0.6
                    if not math.isfinite(conf):
                        conf = 0.6
                    conf = max(0.0, min(1.0, conf))
                    hint_entry: dict[str, Any] = {
                        "label": str(item.get("label") or "Connector")[:40],
                        "kind": str(item.get("kind") or "connector").lower(),
                        "bbox_mm": [x0, y0, x1, y1],
                        "confidence": conf,
                    }
                    raw_height = item.get("height_mm")
                    if raw_height not in (None, ""):
                        try:
                            h_val = float(raw_height)
                        except (TypeError, ValueError):
                            h_val = 0.0
                        if math.isfinite(h_val) and 0.0 < h_val <= 100.0:
                            hint_entry["height_mm"] = round(h_val, 2)
                    converted.append(hint_entry)
                if converted:
                    before_feats = [dict(f) for f in (view.get("features") or [])]
                    before_ids = {str(f.get("id")) for f in before_feats}
                    existing_labels = [str(f.get("label", "")).lower() for f in before_feats if f.get("kind") == "connector"]
                    merged = merge_plane_hints(view.get("features") or [], converted, local_w, local_h)
                    clean = [f for f in merged if not (f["w_mm"] > 0.92 * local_w and f["h_mm"] > 0.92 * local_h)]
                    # Newly added LLM-only boxes must contain real non-green
                    # component evidence inside the board outline; a hint
                    # whose label duplicates an already-detected CV connector
                    # (e.g. a misplaced second USB-A) is rejected.
                    kept: list[dict[str, Any]] = []
                    for f in clean:
                        if str(f.get("id")) in before_ids:
                            kept.append(f)
                            continue
                        lab = str(f.get("label", "")).lower()
                        if any(lab and (lab in ex or ex in lab) for ex in existing_labels):
                            continue
                        evid = self._feature_board_evidence(view, f, local_w, local_h)
                        f["component_fraction"] = round(evid, 3)
                        if evid >= 0.25:
                            kept.append(f)
                    view["features"] = self._retag_features(view, kept)
                    applied["features"] += sum(1 for f in view["features"] if f.get("source") == "vlm+cv")

                raw_pts = hint.get("outline_points")
                if isinstance(raw_pts, list) and len(raw_pts) >= 4:
                    pending_outline.append((view, hint))
            else:
                if hint.get("outline_bbox_norm"):
                    view["metrics"] = {**(view.get("metrics") or {}), "llm_bbox_hint": hint.get("outline_bbox_norm")}
        # Re-trace/fuse with the validated LLM connector boxes included, so
        # detected components participate in cutout diagnostics before
        # outline-point hints snap to the deterministic contour.
        self._fuse_plan_outlines()
        if pending_bbox and any(str(v.get("outline_source")) == "vlm_assisted" for v in self.plan_views()):
            applied["outline_bbox_used"] = sum(1 for v in self.plan_views() if str(v.get("outline_source")) == "vlm_assisted")
        # Plan re-detection reset automatically measured z heights; re-apply
        # side-view measurements after merging validated connector hints.
        self.analyze_side_views()
        for view, hint in pending_outline:
            local_w, local_h = plane_dims(view["role"], self.width_mm, self.depth_mm, self.height_mm)
            llm_ox, llm_oy, llm_sw, llm_sh = self._llm_frame_mm(view, local_w, local_h)
            raw_pts = hint.get("outline_points")
            applied["outline_points_views"] += 1
            pts_mm: list[list[float]] = []
            for pt in raw_pts[:80]:
                if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                    continue
                try:
                    px, py = float(pt[0]), float(pt[1])
                except (TypeError, ValueError):
                    continue
                if max(abs(px), abs(py)) > 1.5:
                    px, py = px / 1000.0, py / 1000.0
                if -0.05 <= px <= 1.05 and -0.05 <= py <= 1.05:
                    mx = llm_ox + max(0.0, min(1.0, px)) * llm_sw
                    my = llm_oy + max(0.0, min(1.0, py)) * llm_sh
                    pts_mm.append([max(0.0, min(local_w, mx)), max(0.0, min(local_h, my))])
            used, diag = self._apply_outline_hint(view, pts_mm)
            view["metrics"] = {**(view.get("metrics") or {}), "llm_outline": diag}
            if used:
                applied["outline_points_used"] += 1
        applied["designators"] = self.apply_silkscreen_cross_reference()
        self.project_cutouts()
        self._build_llm_inputs()
        self.compute_guidance()
        if save:
            self.save()
        return applied

    def apply_part_hints(
        self,
        hints: Sequence[dict[str, Any]] | dict[str, Any],
        *,
        view_id: str | None = None,
        save: bool = True,
    ) -> dict[str, Any]:
        """Merge local-VLM part-hint labels/boxes into plan views, then reprocess.

        Accepts the ``suwmairka.part_hints.v1`` artifact (single-image or
        ``--manifest`` multi-view form) or a plain list of hint dicts for
        ``view_id``.  Boxes are validated against the real photo foreground
        evidence and merged by ``merge_plane_hints``; manual/confirmed parts
        are preserved and all resulting features stay ``confirmed=False`` until
        a human approves them.
        """
        applied = {"views": 0, "features": 0, "added": 0, "rejected": 0}
        items: list[tuple[str, Any]] = []
        if isinstance(hints, dict):
            entries = hints.get("views")
            if isinstance(entries, dict) and entries:
                items = [(str(k), v) for k, v in entries.items()]
            else:
                raw_list = hints.get("hints") if isinstance(hints.get("hints"), list) else []
                key = str(view_id or hints.get("view_id") or hints.get("photo") or "")
                items = [(key, raw_list)]
        elif isinstance(hints, list):
            items = [(str(view_id or ""), hints)]
        changed_any = False
        for key, payload in items:
            view = None
            if key:
                for v in self.views:
                    if key in (v["id"], v["name"], Path(v["photo"]).name, v["photo"]):
                        view = v
                        break
            if view is None and not key:
                plans = self.plan_views()
                if len(plans) == 1:
                    view = plans[0]
            if view is None:
                continue
            if view["role"] not in PLAN_ROLES or not view.get("plane_image"):
                continue
            local_w, local_h = plane_dims(view["role"], self.width_mm, self.depth_mm, self.height_mm)
            raw_hints = payload.get("hints") if isinstance(payload, dict) else payload
            if not isinstance(raw_hints, list):
                continue
            converted: list[dict[str, Any]] = []
            for item in raw_hints[:80]:
                if not isinstance(item, dict):
                    continue
                label = str(item.get("label") or "").strip()[:40]
                if not label:
                    continue
                kind = str(item.get("kind") or "component").strip().lower()
                if kind not in ALLOWED_KINDS:
                    kind = "component"
                box = item.get("bbox_mm")
                box_vals: list[float] | None = None
                if isinstance(box, (list, tuple)) and len(box) == 4:
                    try:
                        box_vals = [float(v) for v in box]
                    except (TypeError, ValueError):
                        box_vals = None
                if box_vals is None:
                    bn = item.get("bbox_norm") or item.get("bbox")
                    if isinstance(bn, (list, tuple)) and len(bn) == 4:
                        try:
                            vals = [float(v) for v in bn]
                        except (TypeError, ValueError):
                            vals = []
                        if len(vals) == 4 and all(math.isfinite(v) for v in vals):
                            if max(vals) > 1.5:
                                vals = [v / 1000.0 for v in vals]
                            x0, x1 = sorted((max(0.0, min(1.0, vals[0])), max(0.0, min(1.0, vals[2]))))
                            y0, y1 = sorted((max(0.0, min(1.0, vals[1])), max(0.0, min(1.0, vals[3]))))
                            box_vals = [x0 * local_w, y0 * local_h, x1 * local_w, y1 * local_h]
                if box_vals is None or not all(math.isfinite(v) for v in box_vals):
                    applied["rejected"] += 1
                    continue
                x0, x1 = sorted((box_vals[0], box_vals[2]))
                y0, y1 = sorted((box_vals[1], box_vals[3]))
                lim = OVERHANG_LIMIT_MM
                x0, x1 = max(-lim, min(local_w + lim, x0)), max(-lim, min(local_w + lim, x1))
                y0, y1 = max(-lim, min(local_h + lim, y0)), max(-lim, min(local_h + lim, y1))
                if x1 - x0 < 0.3 or y1 - y0 < 0.3:
                    applied["rejected"] += 1
                    continue
                if (x1 - x0) > 0.92 * local_w and (y1 - y0) > 0.92 * local_h:
                    applied["rejected"] += 1
                    continue
                try:
                    conf = float(item.get("confidence", 0.55) or 0.55)
                except (TypeError, ValueError):
                    conf = 0.55
                if not math.isfinite(conf):
                    conf = 0.55
                hint_entry: dict[str, Any] = {
                    "label": label,
                    "kind": kind,
                    "bbox_mm": [x0, y0, x1, y1],
                    "confidence": max(0.0, min(1.0, conf)),
                }
                raw_height = item.get("height_mm")
                if raw_height not in (None, ""):
                    try:
                        h_val = float(raw_height)
                    except (TypeError, ValueError):
                        h_val = 0.0
                    if math.isfinite(h_val) and 0.0 < h_val <= 100.0:
                        hint_entry["height_mm"] = round(h_val, 2)
                mount_side_raw = str(item.get("mount_side") or "").strip().lower()
                if mount_side_raw in ("top", "bottom", "edge", "through"):
                    hint_entry["mount_side"] = mount_side_raw
                converted.append(hint_entry)
            if not converted:
                continue
            applied["views"] += 1
            before = [dict(f) for f in (view.get("features") or [])]
            before_by_id = {str(f.get("id")): f for f in before}
            before_ids = set(before_by_id)
            protected = {
                str(f["id"]): dict(f) for f in before
                if str(f.get("source") or "") in ("manual", "assigned") or bool(f.get("confirmed"))
            }
            existing_labels = [str(f.get("label", "")).lower() for f in before if f.get("kind") == "connector"]
            merged = merge_plane_hints(before, converted, local_w, local_h)
            kept: list[dict[str, Any]] = []
            for f in merged:
                fid = str(f.get("id"))
                if fid in protected:
                    kept.append(dict(protected[fid]))
                    continue
                if fid not in before_ids:
                    lab = str(f.get("label", "")).lower()
                    if any(lab and (lab in ex or ex in lab) for ex in existing_labels):
                        applied["rejected"] += 1
                        continue
                    evid = self._feature_board_evidence(view, f, local_w, local_h)
                    f["component_fraction"] = round(evid, 3)
                    if evid < 0.25:
                        applied["rejected"] += 1
                        continue
                kept.append(f)
            after = self._retag_features(view, kept)
            for f in after:
                old = before_by_id.get(str(f.get("id")))
                if old is None:
                    applied["added"] += 1
                    applied["features"] += 1
                elif any(old.get(k) != f.get(k) for k in ("label", "kind", "x_mm", "y_mm", "w_mm", "h_mm", "height_mm")):
                    applied["features"] += 1
            view["features"] = after
            changed_any = changed_any or after != before
        if changed_any:
            self._fuse_plan_outlines()
            self.analyze_side_views()
            applied["designators"] = self.apply_silkscreen_cross_reference()
            self.project_cutouts()
            self._build_llm_inputs()
            self.compute_guidance()
            if save:
                self.save()
        return applied

    def _suggest_cross_side_merges_for_llm(self) -> list[dict[str, Any]]:
        """Return gray-zone cross-side merge candidates for optional LLM confirmation.

        These are top/bottom feature pairs that overlap weakly (similar position
        but not confident enough for automatic merge).  Each entry has:
          top_patch_mm: [x, y, w, h] in the top view's local mm frame
          bot_patch_mm: [x, y, w, h] in the bottom view's local mm frame
          top_view_id, bot_view_id, top_label, bot_label
          score: float in roughly 0.08..0.33
          area_ratio: float
        The caller may crop the two patches, ask the VLM with
        ``CROSS_SIDE_CONFIRM_PROMPT``, and apply manual joins on confirmation.
        Nothing is merged automatically here.
        """
        plan_views = [v for v in self.views if v.get("role") in PLAN_ROLES]
        top_views = [v for v in plan_views if v.get("role") == "top"]
        bottom_views = [v for v in plan_views if v.get("role") == "bottom"]
        if not top_views or not bottom_views:
            return []
        out: list[dict[str, Any]] = []
        for tv in top_views:
            for bv in bottom_views:
                for tf in tv.get("features") or []:
                    if not isinstance(tf, dict) or tf.get("disabled"):
                        continue
                    t_world = self._plan_box_to_top_world(tv, tf)
                    ax0, ay0 = float(t_world["x_mm"]), float(t_world["y_mm"])
                    ax1, ay1 = ax0 + float(t_world["w_mm"]), ay0 + float(t_world["h_mm"])
                    area_a = max(1e-6, (ax1 - ax0) * (ay1 - ay0))
                    for bf in bv.get("features") or []:
                        if not isinstance(bf, dict) or bf.get("disabled"):
                            continue
                        b_world = self._plan_box_to_top_world(bv, bf)
                        bx0, by0 = float(b_world["x_mm"]), float(b_world["y_mm"])
                        bx1, by1 = bx0 + float(b_world["w_mm"]), by0 + float(b_world["h_mm"])
                        area_b = max(1e-6, (bx1 - bx0) * (by1 - by0))
                        ix0, iy0 = max(ax0, bx0), max(ay0, by0)
                        ix1, iy1 = min(ax1, bx1), min(ay1, by1)
                        inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
                        if inter <= 0:
                            continue
                        iou = inter / max(1e-9, area_a + area_b - inter)
                        min_ov = inter / min(area_a, area_b)
                        # Gray zone: weak overlap (not a confident auto-merge, but
                        # spatially related enough to ask the VLM).
                        if not ((iou >= 0.10 or min_ov >= 0.30) and iou < 0.35 and min_ov < 0.60):
                            continue
                        out.append({
                            "top_patch_mm": [
                                round(float(tf.get("x_mm", 0.0)), 3),
                                round(float(tf.get("y_mm", 0.0)), 3),
                                round(float(tf.get("w_mm", 0.0)), 3),
                                round(float(tf.get("h_mm", 0.0)), 3),
                            ],
                            "bot_patch_mm": [
                                round(float(bf.get("x_mm", 0.0)), 3),
                                round(float(bf.get("y_mm", 0.0)), 3),
                                round(float(bf.get("w_mm", 0.0)), 3),
                                round(float(bf.get("h_mm", 0.0)), 3),
                            ],
                            "top_view_id": str(tv["id"]),
                            "bot_view_id": str(bv["id"]),
                            "top_label": str(tf.get("label", "")),
                            "bot_label": str(bf.get("label", "")),
                            "score": round(float(max(iou, min_ov * 0.85)), 4),
                            "area_ratio": round(float(max(area_a, area_b) / min(area_a, area_b)), 3),
                        })
        out.sort(key=lambda c: -float(c.get("score", 0.0)))
        return out[:20]

    def apply_silkscreen_cross_reference(self, *, max_distance_mm: float = 8.0) -> int:
        """Annotate unconfirmed plan parts with nearby OCR designators.

        Reads confirmed silkscreen labels from ``hints.json`` in the project
        folder and, when ``guided_hints_details.json`` provides confirmed
        label boxes, joins each designator to the nearest compatible plan part
        whose bounding-box centre is within ``max_distance_mm``.  When no box
        is available the join is only made if exactly one compatible part
        exists.  Manual/confirmed parts keep their user label.
        """
        hints_path = self.dir / "hints.json"
        details_path = self.dir / "guided_hints_details.json"
        labels: list[str] = []
        if hints_path.is_file():
            try:
                data = json.loads(hints_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("labels"), list):
                    labels = [str(x) for x in data["labels"] if str(x).strip()]
            except (OSError, json.JSONDecodeError):
                labels = []
        if not labels:
            return 0
        boxes_by_label: dict[str, list[tuple[str, list[float]]]] = {}
        if details_path.is_file():
            try:
                details = json.loads(details_path.read_text(encoding="utf-8"))
                for v in details.get("views") or []:
                    name = str(v.get("name") or "")
                    boxes = ((v.get("targeted_refinement") or {}).get("boxes_normalized_0_1000") or {})
                    if isinstance(boxes, dict):
                        for lab, box in boxes.items():
                            if isinstance(box, (list, tuple)) and len(box) == 4:
                                boxes_by_label.setdefault(str(lab).upper(), []).append((name, [float(x) for x in box]))
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                boxes_by_label = {}
        prefix_kinds = {
            "J": {"connector"}, "CN": {"connector"}, "CON": {"connector"},
            "P": {"connector"}, "USB": {"connector"},
            "U": {"ic", "module", "shielded"}, "IC": {"ic", "module", "shielded"},
            "L": {"shielded", "ic"}, "T": {"shielded", "ic"},
            "Q": {"ic", "component"}, "D": {"ic", "component"}, "M": {"module", "component"},
        }
        plan_views = self.plan_views()

        def designator_prefix(label: str) -> str:
            m = re.match(r"^([A-Za-z]{1,4})\d{1,2}[+-]?$", label.strip())
            return m.group(1).upper() if m else ""

        used_targets: set[tuple[str, str]] = set()
        changed = 0
        for label in labels:
            des = label.strip().upper()
            prefix = designator_prefix(des)
            if not prefix:
                continue
            kinds = prefix_kinds.get(prefix)
            if not kinds:
                continue
            candidates: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
            for view in plan_views:
                local_w, local_h = plane_dims(view["role"], self.width_mm, self.depth_mm, self.height_mm)
                for feat in view.get("features") or []:
                    if str(feat.get("kind") or "").lower() not in kinds:
                        continue
                    if bool(feat.get("confirmed")) or str(feat.get("source") or "") in ("manual", "assigned"):
                        continue
                    fid = str(feat.get("id"))
                    if (view["id"], fid) in used_targets:
                        continue
                    cur_label = str(feat.get("label") or "")
                    if des in cur_label.upper() or str(feat.get("designator") or "").upper() == des:
                        continue
                    candidate_boxes = boxes_by_label.get(des) or []
                    if candidate_boxes:
                        for box in candidate_boxes:
                            try:
                                x0, y0, x1, y1 = box[1]
                                cx = (x0 + x1) / 2000.0 * local_w
                                cy = (y0 + y1) / 2000.0 * local_h
                                fx0, fy0 = float(feat["x_mm"]), float(feat["y_mm"])
                                fx1, fy1 = fx0 + float(feat["w_mm"]), fy0 + float(feat["h_mm"])
                                fcx, fcy = (fx0 + fx1) / 2.0, (fy0 + fy1) / 2.0
                                dist = math.hypot(cx - fcx, cy - fcy)
                            except (TypeError, ValueError, KeyError):
                                continue
                            candidates.append((dist, view, feat))
                    else:
                        # No positional data: only annotate when the match is
                        # unambiguous (single compatible part exists).
                        candidates.append((0.0, view, feat))
            if not candidates:
                continue
            if boxes_by_label.get(des):
                best = min(candidates, key=lambda item: item[0])
                if best[0] > max_distance_mm:
                    continue
                _, view, feat = best
            else:
                if len(candidates) != 1:
                    continue
                _, view, feat = candidates[0]
            base = str(feat.get("label") or "Part").strip()
            feat["label"] = f"{base} ({des})"[:60]
            feat["designator"] = des
            used_targets.add((view["id"], str(feat.get("id"))))
            changed += 1
        return changed

    def _feature_board_evidence(self, view: dict[str, Any], feature: dict[str, Any], local_w: float, local_h: float) -> float:
        """Fraction of non-green component pixels inside a feature box.

        Uses the padded rectified photo when available so connectors
        overhanging outside the detected PCB edge are evaluated against real
        photo pixels (outside-hull pixels must differ from the sampled
        background, rejecting empty padding).
        """
        padded_path = view.get("padded_plane_image") or ""
        padded_origin = view.get("padded_origin_mm") or []
        padded_size = view.get("padded_size_mm") or []
        use_padded = (
            bool(padded_path)
            and Path(padded_path).is_file()
            and len(padded_origin) == 2
            and len(padded_size) == 2
        )
        img_path = padded_path if use_padded else (view.get("plane_image") or "")
        if not img_path or not Path(img_path).is_file():
            return 0.5
        try:
            img = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        except OSError:
            return 0.5
        h, w = img.shape[:2]
        if use_padded:
            ox, oy = float(padded_origin[0]), float(padded_origin[1])
            sw, sh = float(padded_size[0]), float(padded_size[1])
        else:
            ox, oy = 0.0, 0.0
            sw, sh = float(local_w), float(local_h)
        x0 = int(round((float(feature["x_mm"]) - ox) / sw * w))
        y0 = int(round((float(feature["y_mm"]) - oy) / sh * h))
        x1 = int(round((float(feature["x_mm"]) + float(feature["w_mm"]) - ox) / sw * w))
        y1 = int(round((float(feature["y_mm"]) + float(feature["h_mm"]) - oy) / sh * h))
        x0, x1 = max(0, min(w, x0)), max(0, min(w, x1))
        y0, y1 = max(0, min(h, y0)), max(0, min(h, y1))
        if x1 - x0 < 2 or y1 - y0 < 2:
            return 0.0
        roi = img[y0:y1, x0:x1]
        green = _solder_mask(roi) > 0
        outline = view.get("outline_mm") or []
        inside = np.ones((y1 - y0, x1 - x0), dtype=bool)
        if len(outline) >= 3:
            pts = np.round(np.asarray([
                [(float(x) - ox) / sw * w, (float(y) - oy) / sh * h] for x, y in outline
            ])).astype(np.int32)
            hull = cv2.convexHull(pts)
            mask_full = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask_full, [hull], 255)
            inside = mask_full[y0:y1, x0:x1] > 0
        if not use_padded:
            # Connectors legitimately live in edge cut-outs, i.e. outside the
            # board polygon; evaluate evidence inside the convex hull of the
            # outline (which covers cut-out bays) for the cropped plane image.
            if len(outline) >= 3:
                if inside.any():
                    return float(np.mean(inside & (~green)))
                return 0.0
            return float(np.mean(~green))
        # Padded image: foreground is non-green inside the hull OR non-green
        # pixels outside the hull that visibly differ from the photo border
        # background (empty padding stays background and scores 0).
        border = np.concatenate([img[:4, :].reshape(-1, 3), img[-4:, :].reshape(-1, 3),
                                 img[:, :4].reshape(-1, 3), img[:, -4:].reshape(-1, 3)], axis=0)
        bg = np.median(border.astype(np.float32), axis=0)
        diff = np.linalg.norm(roi.astype(np.float32) - bg.reshape(1, 1, 3), axis=2)
        nonbg = diff > 28.0
        fg = (~green) & (inside | nonbg)
        return float(np.mean(fg)) if fg.size else 0.0

    def _apply_outline_hint(self, view: dict[str, Any], points_mm: list[list[float]]) -> tuple[bool, dict[str, Any]]:
        """Snap LLM outline points to the deterministic contour; accept only if valid."""
        det = view.get("outline_mm") or []
        if len(det) < 3 or len(points_mm) < 4:
            return False, {"used": False, "reason": "not enough points"}
        det_arr = np.asarray(det, dtype=float)
        snapped: list[list[float]] = []
        tol = 1.4
        max_dist = 0.0
        rejected = 0
        for px, py in points_mm:
            best = None
            best_d = float("inf")
            for i in range(len(det_arr)):
                a = det_arr[i]
                b = det_arr[(i + 1) % len(det_arr)]
                ab = b - a
                den = float(np.dot(ab, ab))
                t = 0.0 if den < 1e-12 else float(np.clip(np.dot(np.array([px, py]) - a, ab) / den, 0.0, 1.0))
                q = a + t * ab
                d = float(np.hypot(px - q[0], py - q[1]))
                if d < best_d:
                    best_d, best = d, q
            if best is None or best_d > tol:
                rejected += 1
                continue
            max_dist = max(max_dist, best_d)
            q = [float(best[0]), float(best[1])]
            if not snapped or float(np.hypot(q[0] - snapped[-1][0], q[1] - snapped[-1][1])) > 0.35:
                snapped.append(q)
        if len(snapped) > 1 and float(np.hypot(snapped[0][0] - snapped[-1][0], snapped[0][1] - snapped[-1][1])) <= 0.35:
            snapped.pop()
        det_area = abs(polygon_signed_area(det))
        diag = {"used": False, "provided": len(points_mm), "snapped": len(snapped), "rejected": rejected, "max_snap_mm": round(max_dist, 3)}
        if len(snapped) < 5 or rejected > max(2, len(points_mm) // 4):
            diag["reason"] = "too few points within 1.4 mm of deterministic outline"
            return False, diag
        poly = normalize_outline_mm(snapped)
        if len(poly) < 4 or not polygon_is_simple(poly):
            diag["reason"] = "snapped polygon invalid"
            return False, diag
        ratio = abs(polygon_signed_area(poly)) / max(1e-9, det_area)
        diag["area_ratio"] = round(ratio, 3)
        if not (0.80 <= ratio <= 1.12):
            diag["reason"] = "snapped polygon area differs too much"
            return False, diag
        # Accept as a validated refinement of the deterministic outline.
        view["outline_mm"] = poly
        view["outline_source"] = "llm_hint+contour_snap"
        diag["used"] = True
        self._sync_shared_outline(view)
        return True, diag

    # -- top/bottom fusion, preprocessing and guidance -----------------------

    def views_for_role(self, role: str) -> list[dict[str, Any]]:
        return [v for v in self.views if v.get("role") == role]

    def plan_views(self) -> list[dict[str, Any]]:
        return [v for v in self.views if v.get("role") in PLAN_ROLES]

    def _view_quality_score(self, view: dict[str, Any] | None) -> float:
        if not view:
            return 0.0
        q = (view.get("metrics") or {}).get("view_quality") or {}
        score = float(q.get("overall", 0.0) or 0.0)
        if score <= 0.0:
            sharp = float((view.get("metrics") or {}).get("sharpness", 0.0) or 0.0)
            score = min(1.0, sharp / 1000.0) * 0.5
        return max(0.0, min(1.0, score))

    def _best_plan_view(self, role: str) -> dict[str, Any] | None:
        views = self.views_for_role(role)
        if not views:
            return None
        valid = [v for v in views if v.get("plane_image") and Path(v["plane_image"]).is_file()]
        pool = valid or views
        return max(pool, key=lambda v: (self._view_quality_score(v), 1 if v.get("processed") else 0))

    def plan_alignment(self) -> str:
        """Transform mapping bottom-view local coordinates into the top view frame."""
        for role in ("top", "bottom"):
            for v in self.views_for_role(role):
                align = v.get("plan_alignment")
                if align in PLAN_TRANSFORMS:
                    return str(align)
                fuse = (v.get("metrics") or {}).get("outline_fusion") or {}
                align = fuse.get("alignment")
                if align in PLAN_TRANSFORMS:
                    return str(align)
        return "flipx"

    def _alignment_bonus(self, top: dict[str, Any], bottom: dict[str, Any], local_w: float, local_h: float) -> dict[str, float]:
        """Disambiguate near-symmetric silhouettes using holes and detected parts (all plan views)."""
        bonus = {m: 0.0 for m in PLAN_TRANSFORMS}
        top_top = top or {}
        top_views = self.views_for_role("top") or [top_top]
        bottom_views = self.views_for_role("bottom") or [bottom]
        top_holes = [
            h for v in top_views for h in ((v.get("board") or {}).get("holes") or []) if isinstance(h, dict)
        ]
        bot_holes = [
            h for v in bottom_views for h in ((v.get("board") or {}).get("holes") or []) if isinstance(h, dict)
        ]

        def _box(f: dict[str, Any]) -> tuple[float, float, float, float]:
            x, y = float(f.get("x_mm", 0.0)), float(f.get("y_mm", 0.0))
            return x, y, x + float(f.get("w_mm", 0.0)), y + float(f.get("h_mm", 0.0))

        top_feats = [f for v in top_views for f in (v.get("features") or []) if isinstance(f, dict)]
        bot_feats = [f for v in bottom_views for f in (v.get("features") or []) if isinstance(f, dict)]
        for mode in PLAN_TRANSFORMS:
            if top_holes and bot_holes:
                mapped_h = transform_plan_points(
                    [[float(h.get("x_mm", 0.0)), float(h.get("y_mm", 0.0))] for h in bot_holes], mode, local_w, local_h
                )
                matched = 0
                for h in top_holes:
                    hx, hy = float(h.get("x_mm", 0.0)), float(h.get("y_mm", 0.0))
                    best = min((math.hypot(hx - mx, hy - my) for mx, my in mapped_h), default=1e9)
                    if best <= 2.5:
                        matched += 1
                bonus[mode] += 0.30 * (matched / max(1, len(top_holes)))
            if top_feats and bot_feats:
                mapped_b = transform_plan_boxes(bot_feats, mode, local_w, local_h)
                # Pair each original bottom feature with its transformed copy so we can
                # compare labels for the cross-view match.
                mapped_b_with_orig = list(zip(mapped_b, bot_feats))
                overlaps: list[float] = []
                for b_mapped, b_orig in mapped_b_with_orig:
                    bx0, by0, bx1, by1 = _box(b_mapped)
                    b_label = str(b_orig.get("label", "")).lower().replace("-", " ").replace("_", " ")
                    best_iou = 0.0
                    for a in top_feats:
                        ax0, ay0, ax1, ay1 = _box(a)
                        # For transforms that only affect the x-axis (same, flipx), use
                        # 1D x-axis IoU so edge-mounted connectors with tiny y-overlap
                        # (e.g. USB plugs that protrude beyond the board edge, giving
                        # very different y_mm in top vs bottom) still count toward the
                        # alignment bonus.  flipy/rot180 alter both axes → keep 2D IoU.
                        # Also require label compatibility to prevent false cross-matches
                        # (e.g. a wide USB-A after flipx overlapping a narrow USB-C).
                        if mode in ("same", "flipx"):
                            a_label = str(a.get("label", "")).lower().replace("-", " ").replace("_", " ")
                            labels_ok = (
                                not b_label or not a_label
                                or b_label == a_label
                                or b_label in a_label
                                or a_label in b_label
                            )
                            if not labels_ok:
                                continue
                            ax_w = max(1e-6, ax1 - ax0)
                            bx_w = max(1e-6, bx1 - bx0)
                            ix_lo = max(ax0, bx0)
                            ix_hi = min(ax1, bx1)
                            ix = max(0.0, ix_hi - ix_lo)
                            iou = ix / max(1e-9, ax_w + bx_w - ix)
                        else:
                            ix0, iy0 = max(ax0, bx0), max(ay0, by0)
                            ix1, iy1 = min(ax1, bx1), min(ay1, by1)
                            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
                            if inter <= 0:
                                continue
                            a_area = max(1e-6, (ax1 - ax0) * (ay1 - ay0))
                            b_area = max(1e-6, (bx1 - bx0) * (by1 - by0))
                            iou = inter / max(1e-9, a_area + b_area - inter)
                        best_iou = max(best_iou, iou)
                    if best_iou >= 0.15:
                        overlaps.append(best_iou)
                if overlaps:
                    bonus[mode] += 0.18 * (sum(overlaps) / len(overlaps))
        return bonus

    def _choose_plan_alignment(
        self, top: dict[str, Any], bottom: dict[str, Any], local_w: float, local_h: float,
        top_rgb: np.ndarray, bot_rgb: np.ndarray,
    ) -> str:
        mt = _solder_mask(top_rgb)
        mb = _solder_mask(bot_rgb)
        bonus = self._alignment_bonus(top, bottom, local_w, local_h)
        if np.mean(mb > 0) < 0.05 or np.mean(mt > 0) < 0.05:
            # Solder mask too faint for template matching; use connector/hole evidence.
            # "flipx" is the physical default for a board flipped left-right, but
            # unambiguous connector x-overlap should override.
            best_mode = max(bonus, key=bonus.__getitem__)
            return best_mode if bonus[best_mode] > 0.0 else "flipx"
        info = top.get("image_px") or [top_rgb.shape[1], top_rgb.shape[0]]
        ppm = float(info[0]) / max(1e-6, local_w) if info else 20.0
        _pm, mode, _score = _align_partner_mask(mt, mb, ppm, alignment_bonus=bonus)
        return mode

    def _component_boxes_in_frame(self, frame_role: str, mode: str) -> list[dict[str, Any]]:
        """All detected part boxes from every plan view mapped into top or bottom local frame."""
        W, D = self.width_mm, self.depth_mm
        top_views = self.views_for_role("top")
        bottom_views = self.views_for_role("bottom")
        boxes: list[dict[str, Any]] = []
        for role, views in (("top", top_views), ("bottom", bottom_views)):
            for v in views:
                transform = "same"
                if role != frame_role:
                    transform = mode
                mapped = transform_plan_boxes(v.get("features") or [], transform, W, D)
                prefix = f"{v['id']}:" if len(views) > 1 else ""
                for f in mapped:
                    boxes.append({
                        "id": f"{prefix}{f.get('id', '')}",
                        "label": f.get("label", ""),
                        "kind": f.get("kind", ""),
                        "side": role,
                        "view_id": v["id"],
                        "x0": float(f.get("x_mm", 0.0)),
                        "y0": float(f.get("y_mm", 0.0)),
                        "x1": float(f.get("x_mm", 0.0)) + float(f.get("w_mm", 0.0)),
                        "y1": float(f.get("y_mm", 0.0)) + float(f.get("h_mm", 0.0)),
                    })
        return boxes

    @staticmethod
    def _raster_polygon(poly: Sequence[Sequence[float]], W: float, D: float, width_px: int, height_px: int) -> np.ndarray:
        mask = np.zeros((height_px, width_px), dtype=np.uint8)
        if len(poly) < 3 or width_px < 2 or height_px < 2:
            return mask
        pts = [[float(x) / max(1e-6, W) * width_px, float(y) / max(1e-6, D) * height_px] for x, y in poly]
        cv2.fillPoly(mask, [np.round(np.asarray(pts)).astype(np.int32)], 255)
        return mask

    def _sync_plan_outline_to_all(
        self,
        top_poly: Sequence[Sequence[float]],
        *,
        source: str,
        mode: str,
        top_exists: bool,
        metrics_extra: dict[str, Any] | None = None,
        res: dict[str, Any] | None = None,
        primary_view_id: str | None = None,
    ) -> None:
        W, D = self.width_mm, self.depth_mm
        plan_views = [v for v in self.plan_views() if v.get("plane_image") and Path(v["plane_image"]).is_file()]
        if not plan_views:
            return
        shared = len(plan_views) > 1
        top_poly_norm = normalize_outline_mm(top_poly)
        if len(top_poly_norm) < 3:
            return
        for v in plan_views:
            role = v["role"]
            local = transform_plan_points(top_poly_norm, mode, W, D) if (role == "bottom" and top_exists) else top_poly_norm
            poly = normalize_polygon_mm(local, W, D, margin_mm=OUTLINE_EDIT_MARGIN_MM)
            v["outline_mm"] = poly
            self._store_outline_measurements(v, poly)
            v["outline_source"] = source
            v["shared_outline"] = shared
            v["plan_alignment"] = mode
            v["status"] = "shared_outline" if shared else ("manual_outline" if source == "manual_edit" else "ok")
            fusion = {
                "fused": source == "fused_top_bottom",
                "partner": (metrics_extra or {}).get("partner"),
                "alignment": mode,
                "selected_candidate": (metrics_extra or {}).get("selected"),
                "selection_reason": (metrics_extra or {}).get("selection_reason"),
                "source_view_id": primary_view_id,
                "components_considered": (metrics_extra or {}).get("components_considered", 0),
                "cutout_components": (metrics_extra or {}).get("cutout_components") or [],
                "component_fill": (metrics_extra or {}).get("component_fill") or [],
                "cutout_snap": (metrics_extra or {}).get("cutout_snap") or [],
                "candidates": (metrics_extra or {}).get("candidates") or {},
                "llm_suggestion": (metrics_extra or {}).get("llm_suggestion"),
            }
            m = dict(v.get("metrics") or {})
            m.update({
                "outline_vertices": len(poly),
                "outline_concave": (res or {}).get("concave_count", m.get("outline_concave")),
                "outline_area_ratio": (res or {}).get("area_ratio", m.get("outline_area_ratio")),
                "outline_method": (res or {}).get("method", m.get("outline_method")),
                "outline_fusion": fusion,
            })
            v["metrics"] = m
            board = v.get("board")
            if isinstance(board, dict):
                board.update({
                    "outline_kind": "polygon",
                    "outline_mm": poly,
                    "outline_area_ratio": (res or {}).get("area_ratio", board.get("outline_area_ratio")),
                    "outline_vertices": len(poly),
                    "outline_concave_count": (res or {}).get("concave_count", board.get("outline_concave_count")),
                    "outline_source": source,
                })
            v["plan_alignment"] = mode

    def _merge_plan_holes(self, mode: str, top_exists: bool) -> None:
        """Merge mounting holes detected on top and bottom into all plan views."""
        W, D = self.width_mm, self.depth_mm
        plan_views = [v for v in self.plan_views() if v.get("board")]
        if not plan_views:
            return
        collected: list[dict[str, Any]] = []
        for v in plan_views:
            role = v["role"]
            for h in (v.get("board") or {}).get("holes") or []:
                try:
                    x, y = float(h.get("x_mm", 0.0)), float(h.get("y_mm", 0.0))
                    dia = float(h.get("diameter_mm", 0.0))
                except (TypeError, ValueError):
                    continue
                if role == "bottom" and top_exists:
                    mapped = transform_plan_points([[x, y]], mode, W, D)[0]
                    x, y = float(mapped[0]), float(mapped[1])
                collected.append({**dict(h), "_top_x": x, "_top_y": y, "_from_role": role, "_from_view": v["id"], "_dia": dia})
        if not collected:
            return
        clusters: list[list[dict[str, Any]]] = []
        for item in collected:
            placed = False
            for group in clusters:
                ref = group[0]
                if math.hypot(item["_top_x"] - ref["_top_x"], item["_top_y"] - ref["_top_y"]) <= 1.6:
                    # Prefer matching diameter within 1.5 mm; otherwise a separate hole.
                    if abs(item["_dia"] - ref["_dia"]) <= 1.8 or min(item["_dia"], ref["_dia"]) <= 1.2:
                        group.append(item)
                        placed = True
                        break
            if not placed:
                clusters.append([item])
        merged: list[dict[str, Any]] = []
        for i, group in enumerate(clusters, start=1):
            group_sorted = sorted(
                group,
                key=lambda it: (
                    1 if str(it.get("source", "")) in ("manual", "edited") else 0,
                    float(it.get("confidence", 0.0) or 0.0),
                    1 if it.get("_from_role") == "top" else 0,
                ),
                reverse=True,
            )
            rep = dict(group_sorted[0])
            rep["id"] = rep.get("id") or f"H{i}"
            rep["x_mm"] = round(float(rep["_top_x"]), 4)
            rep["y_mm"] = round(float(rep["_top_y"]), 4)
            rep["diameter_mm"] = round(float(rep["_dia"]), 4)
            rep["sources"] = [
                {"view_id": it.get("_from_view"), "role": it.get("_from_role"), "id": it.get("id"), "source": it.get("source")}
                for it in group
            ]
            rep["detected_on_both_sides"] = len({it.get("_from_role") for it in group}) > 1
            for key in ("_top_x", "_top_y", "_from_role", "_from_view", "_dia"):
                rep.pop(key, None)
            merged.append(rep)
        for v in plan_views:
            role = v["role"]
            out = []
            for h in merged:
                g = dict(h)
                if role == "bottom" and top_exists:
                    mapped = transform_plan_points([[float(h["x_mm"]), float(h["y_mm"])]], mode, W, D)[0]
                    g["x_mm"], g["y_mm"] = round(mapped[0], 4), round(mapped[1], 4)
                out.append(g)
            if isinstance(v.get("board"), dict):
                v["board"]["holes"] = out
            v.setdefault("metrics", {})["holes"] = len(out)

    def _sync_shared_outline(self, view: dict[str, Any]) -> None:
        if view["role"] not in PLAN_ROLES:
            return
        W, D = self.width_mm, self.depth_mm
        mode = self.plan_alignment()
        top_exists = bool([v for v in self.views_for_role("top") if v.get("plane_image") and Path(v["plane_image"]).is_file()])
        poly = [[float(p[0]), float(p[1])] for p in (view.get("outline_mm") or [])]
        if len(poly) < 3:
            return
        canonical = transform_plan_points(poly, mode, W, D) if (view["role"] == "bottom" and top_exists) else poly
        self._sync_plan_outline_to_all(
            canonical,
            source=str(view.get("outline_source") or "manual_edit"),
            mode=mode,
            top_exists=top_exists,
            primary_view_id=view["id"],
            res={
                "concave_count": (view.get("metrics") or {}).get("outline_concave"),
                "area_ratio": (view.get("metrics") or {}).get("outline_area_ratio"),
                "method": (view.get("metrics") or {}).get("outline_method"),
            },
        )

    def _fuse_plan_outlines(self) -> None:
        W, D = self.width_mm, self.depth_mm
        valid_plan = [v for v in self.plan_views() if v.get("plane_image") and Path(v["plane_image"]).is_file()]
        if not valid_plan:
            return
        # Never throw away a human-edited outline during reprocessing; keep all
        # plan views synchronized through the active mirror transform.
        for v in valid_plan:
            if str(v.get("outline_source")) == "manual_edit":
                self._sync_shared_outline(v)
                return
        top_views = [v for v in valid_plan if v["role"] == "top"]
        bottom_views = [v for v in valid_plan if v["role"] == "bottom"]
        top = max(top_views, key=self._view_quality_score) if top_views else None
        bottom = max(bottom_views, key=self._view_quality_score) if bottom_views else None
        top_rgb = np.asarray(Image.open(top["plane_image"]).convert("RGB"), dtype=np.uint8) if top else None
        bot_rgb = np.asarray(Image.open(bottom["plane_image"]).convert("RGB"), dtype=np.uint8) if bottom else None
        top_exists = top is not None
        mode = self._choose_plan_alignment(top, bottom, W, D, top_rgb, bot_rgb) if (top and bottom) else ("same" if not top_exists else "flipx")
        if not top_exists:
            # Bottom is the only (or best valid) plan view; canonical frame = bottom local.
            mode = "same"
        # Reference raster frame for scoring/sync (top frame when a top view exists).
        if top_rgb is not None:
            ref_h, ref_w = top_rgb.shape[:2]
            sx, sy = (float(v) for v in ((top.get("board") or {}).get("rectified_px_per_mm") or [20.0, 20.0]))
        else:
            ref_h, ref_w = bot_rgb.shape[:2]
            sx, sy = (float(v) for v in ((bottom.get("board") or {}).get("rectified_px_per_mm") or [20.0, 20.0]))

        boxes_top = self._component_boxes_in_frame("top", mode)
        boxes_bottom = self._component_boxes_in_frame("bottom", mode)
        def _seed_allowed(view: dict[str, Any] | None) -> bool:
            if view is None:
                return False
            if bool(view.get("_vlm_seed_used")) or str(view.get("outline_source")) == "vlm_assisted":
                return True
            q = (view.get("metrics") or {}).get("view_quality")
            try:
                overall = float(q.get("overall", 1.0)) if isinstance(q, dict) else 1.0
            except (TypeError, ValueError):
                overall = 1.0
            return overall < 0.4

        seed_top = top.get("_llm_outline_bbox_mm") if _seed_allowed(top) else None
        seed_bottom = bottom.get("_llm_outline_bbox_mm") if _seed_allowed(bottom) else None

        def _map_seed_bbox(box: Sequence[float] | None, mode_name: str) -> list[float] | None:
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                return None
            try:
                x0, y0, x1, y1 = (float(v) for v in box)
            except (TypeError, ValueError):
                return None
            pts = transform_plan_points([[x0, y0], [x1, y1]], mode_name, W, D)
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            return [min(xs), min(ys), max(xs), max(ys)]

        if seed_top is None and seed_bottom is not None:
            seed_top = _map_seed_bbox(seed_bottom, mode)
        llm_votes: list[str] = []
        for v in valid_plan:
            s = str(v.get("llm_outline_candidate") or "").strip().lower()
            if s in ("top", "bottom", "both", "combined"):
                llm_votes.append("combined" if s in ("both", "combined") else s)
        llm_suggestion = max(set(llm_votes), key=llm_votes.count) if llm_votes else None

        candidates: dict[str, dict[str, Any]] = {}
        if top_rgb is not None:
            try:
                res_top = detect_board_polygon(
                    top_rgb, W, D, sx, sy, component_boxes_mm=boxes_top, seed_bbox_mm=seed_top,
                )
            except Exception:
                res_top = None
            if res_top:
                candidates["top"] = {
                    "res": res_top, "poly_top": res_top["polygon_mm"], "frame": "top",
                    "view_id": top["id"], "source": "auto_detail",
                }
        if bot_rgb is not None:
            b_sx, b_sy = (float(v) for v in ((bottom.get("board") or {}).get("rectified_px_per_mm") or [20.0, 20.0]))
            try:
                res_bot = detect_board_polygon(
                    bot_rgb, W, D, b_sx, b_sy, component_boxes_mm=boxes_bottom, seed_bbox_mm=seed_bottom,
                )
            except Exception:
                res_bot = None
            if res_bot:
                mapped = res_bot["polygon_mm"]
                if top_exists:
                    mapped = normalize_outline_mm(transform_plan_points(mapped, mode, W, D))
                candidates["bottom"] = {
                    "res": res_bot, "poly_top": mapped, "frame": "bottom_local" if not top_exists else "top",
                    "view_id": bottom["id"], "source": "candidate_bottom",
                }
        if top_rgb is not None and bot_rgb is not None:
            try:
                res_both = detect_board_polygon(
                    top_rgb, W, D, sx, sy,
                    partner_image_rgb=bot_rgb, partner_align=mode,
                    component_boxes_mm=boxes_top, seed_bbox_mm=seed_top,
                )
            except Exception:
                res_both = None
            if res_both:
                candidates["combined"] = {
                    "res": res_both, "poly_top": res_both["polygon_mm"], "frame": "top",
                    "view_id": top["id"], "source": "fused_top_bottom",
                }
        if not candidates:
            return

        # Score each candidate against the visible solder masks of BOTH sides,
        # weighted by each plan view's deterministic quality (cleanliness/
        # sharpness/visibility). This lets the graphics pipeline pick top-only,
        # bottom-only or the combined outline instead of always trusting top.
        mask_top = _solder_mask(top_rgb) > 0 if top_rgb is not None else None
        mask_bot = _solder_mask(bot_rgb) > 0 if bot_rgb is not None else None
        if mask_top is not None and mask_top.shape != (ref_h, ref_w):
            mask_top = cv2.resize(mask_top.astype(np.uint8), (ref_w, ref_h), interpolation=cv2.INTER_NEAREST) > 0
        if mask_bot is not None and mask_bot.shape != (ref_h, ref_w):
            raw_b = cv2.resize(mask_bot.astype(np.uint8), (ref_w, ref_h), interpolation=cv2.INTER_NEAREST)
            mask_bot = raw_b > 0
            if top_exists:
                mask_bot = transform_plan_mask(mask_bot.astype(np.uint8) * 255, mode) > 0
        elif mask_bot is not None and top_exists:
            mask_bot = transform_plan_mask(mask_bot.astype(np.uint8) * 255, mode) > 0
        w_top = max(0.05, self._view_quality_score(top)) if mask_top is not None else 0.0
        w_bot = max(0.05, self._view_quality_score(bottom)) if mask_bot is not None else 0.0
        if w_top + w_bot <= 0:
            w_top = 1.0

        def _score_poly(poly: Sequence[Sequence[float]], candidate_name: str) -> dict[str, Any]:
            pm = self._raster_polygon(poly, W, D, ref_w, ref_h) > 0
            poly_area = max(1.0, float(pm.sum()))
            total = 0.0
            wsum = 0.0
            per: dict[str, Any] = {}
            for name, m, weight in (("top", mask_top, w_top), ("bottom", mask_bot, w_bot)):
                if m is None or weight <= 0:
                    continue
                inter = float((m & pm).sum())
                recall = inter / max(1.0, float(m.sum()))
                precision = inter / poly_area
                iou = inter / max(1.0, float((m | pm).sum()))
                score = 0.60 * recall + 0.25 * precision + 0.15 * iou
                per[name] = {
                    "recall": round(recall, 4), "precision": round(precision, 4),
                    "iou": round(iou, 4), "weight": round(weight, 4),
                }
                total += weight * score
                wsum += weight
            score = total / max(1e-9, wsum)
            return {"score": round(score, 4), "by_side": per}

        for name, cand in candidates.items():
            cand.update(_score_poly(cand["poly_top"], name))
        best_name = max(candidates, key=lambda n: candidates[n]["score"])
        # When both sides contribute a valid fused candidate, prefer combining
        # unless one single side is clearly better (avoids losing cross-side
        # occlusion filling on near-ties).
        reason = "quality"
        if "combined" in candidates and best_name != "combined":
            if candidates["combined"]["score"] >= candidates[best_name]["score"] - 0.025:
                best_name = "combined"
                reason = "quality_combined"
        # LLM candidate preference / semantic hint: accepted only when the
        # suggested candidate is competitive with the deterministic best;
        # otherwise the graphics pipeline wins.
        if llm_suggestion and llm_suggestion in candidates:
            if candidates[llm_suggestion]["score"] >= candidates[best_name]["score"] - 0.10:
                if llm_suggestion != best_name:
                    reason = "llm_hint"
                best_name = llm_suggestion
            else:
                reason = "quality_over_llm"
        chosen = candidates[best_name]
        res = chosen["res"]
        top_poly = chosen["poly_top"]
        source = "fused_top_bottom" if best_name == "combined" else ("candidate_bottom" if best_name == "bottom" else "auto_detail")
        if res.get("seed_bbox_used"):
            source = "vlm_assisted"
        primary_view = bottom if best_name == "bottom" else top
        if best_name == "combined":
            partner = bottom
        elif best_name == "bottom":
            partner = top
        elif best_name == "top":
            partner = bottom
        metrics_extra = {
            "selected": best_name,
            "selection_reason": reason,
            "partner": partner["id"] if partner is not None else None,
            "components_considered": len(boxes_top if top_rgb is not None else boxes_bottom),
            "cutout_components": res.get("cutout_components") or [],
            "component_fill": res.get("component_fill") or [],
            "cutout_snap": res.get("cutout_snap") or [],
            "candidates": {
                name: {
                    "score": c["score"], "view_id": c["view_id"], "by_side": c["by_side"],
                    "vertex_count": (c["res"] or {}).get("vertex_count"),
                    "area_ratio": (c["res"] or {}).get("area_ratio"),
                }
                for name, c in candidates.items()
            },
            "llm_suggestion": llm_suggestion,
        }
        self._sync_plan_outline_to_all(
            top_poly,
            source=source,
            mode=mode,
            top_exists=top_exists,
            metrics_extra=metrics_extra,
            res=res,
            primary_view_id=primary_view["id"] if primary_view is not None else None,
        )
        self._merge_plan_holes(mode, top_exists)

    @staticmethod
    def _llm_frame_mm(view: dict[str, Any], local_w: float, local_h: float) -> tuple[float, float, float, float]:
        """Plane-mm frame covered by the LLM input image (including overhang pad)."""
        origin = view.get("llm_origin_mm") or view.get("padded_origin_mm") or []
        size = view.get("llm_size_mm") or view.get("padded_size_mm") or []
        try:
            if len(origin) == 2 and len(size) == 2:
                ox, oy = float(origin[0]), float(origin[1])
                sw, sh = float(size[0]), float(size[1])
                if sw > 0.2 and sh > 0.2:
                    return ox, oy, sw, sh
        except (TypeError, ValueError):
            pass
        return 0.0, 0.0, float(local_w), float(local_h)

    def _outline_bbox_seed_mm(
        self,
        view: dict[str, Any],
        local_w: float,
        local_h: float,
        padded: dict[str, Any] | None = None,
    ) -> list[float] | None:
        """Validated coarse board bbox in local plane-mm coordinates, if any."""
        raw_mm = view.get("_llm_outline_bbox_mm")
        try:
            if isinstance(raw_mm, (list, tuple)) and len(raw_mm) == 4:
                x0, x1 = sorted((float(raw_mm[0]), float(raw_mm[2])))
                y0, y1 = sorted((float(raw_mm[1]), float(raw_mm[3])))
                if all(math.isfinite(v) for v in (x0, y0, x1, y1)) and x1 > x0 and y1 > y0:
                    return [max(0.0, x0), max(0.0, y0), min(local_w, x1), min(local_h, y1)]
        except (TypeError, ValueError):
            pass
        raw = view.get("_llm_outline_bbox_norm")
        if not isinstance(raw, (list, tuple)) or len(raw) != 4:
            return None
        try:
            vals = [float(v) for v in raw]
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in vals):
            return None
        if max(vals) > 1.5:
            vals = [v / 1000.0 for v in vals]
        x0, x1 = sorted((max(0.0, min(1.0, vals[0])), max(0.0, min(1.0, vals[2]))))
        y0, y1 = sorted((max(0.0, min(1.0, vals[1])), max(0.0, min(1.0, vals[3]))))
        if x1 <= x0 or y1 <= y0:
            return None
        frame_view = view
        if padded:
            origin = view.get("llm_origin_mm") or view.get("padded_origin_mm") or padded.get("padded_origin_mm") or []
            size = view.get("llm_size_mm") or view.get("padded_size_mm") or padded.get("padded_size_mm") or []
            if len(origin) == 2 and len(size) == 2:
                frame_view = {**view, "llm_origin_mm": origin, "llm_size_mm": size}
        ox, oy, sw, sh = self._llm_frame_mm(frame_view, local_w, local_h)
        return [ox + x0 * sw, oy + y0 * sh, ox + x1 * sw, oy + y1 * sh]

    def _build_llm_inputs(self) -> None:
        """Create rectified images for the VLM, including padded margins.

        Plan views use the same padded rectified photo shown in Parts & holes
        (PLANE_PAD_MM around the PCB edge) so connectors that protrude outside
        the PCB outline remain visible to the model instead of being cropped at
        the detected board edge.  Side views use their padded full-photo canvas
        so landmarks and the whole board edge stay visible.
        """
        for v in self.views:
            role = str(v.get("role", ""))
            plane_img = v.get("plane_image") or ""
            padded = v.get("padded_plane_image") or ""
            origin = v.get("padded_origin_mm") or []
            size = v.get("padded_size_mm") or []
            use_padded = (
                bool(padded)
                and Path(padded).is_file()
                and len(origin) == 2
                and len(size) == 2
            )
            src_img = padded if use_padded else plane_img
            if not src_img or not Path(src_img).is_file():
                continue
            try:
                img = np.asarray(Image.open(src_img).convert("RGB"), dtype=np.uint8)
            except OSError:
                continue
            h, w = img.shape[:2]
            local_w, local_h = plane_dims(role, self.width_mm, self.depth_mm, self.height_mm)
            clean = img.copy()
            if use_padded:
                ox, oy = float(origin[0]), float(origin[1])
                sw, sh = float(size[0]), float(size[1])
                # Keep the padded photo intact (including overhanging USB
                # sockets); only very far exterior is left untouched.
                v["llm_origin_mm"] = [round(ox, 3), round(oy, 3)]
                v["llm_size_mm"] = [round(sw, 3), round(sh, 3)]
            else:
                outline = v.get("outline_mm") or []
                if len(outline) >= 3:
                    poly = np.round(np.asarray([[float(x) / local_w * w, float(y) / local_h * h] for x, y in outline])).astype(np.int32)
                    mask = np.zeros((h, w), dtype=np.uint8)
                    cv2.fillPoly(mask, [poly], 255)
                    bg = np.full_like(clean, (238, 238, 234))
                    clean = np.where(mask[..., None] > 0, clean, bg)
                v["llm_origin_mm"] = [0.0, 0.0]
                v["llm_size_mm"] = [round(float(local_w), 3), round(float(local_h), 3)]
            out_dir = self.dir / "views" / v["id"]
            out_dir.mkdir(parents=True, exist_ok=True)
            llm_path = out_dir / "llm_input.jpg"
            Image.fromarray(clean).save(llm_path, quality=94)
            clean_path = out_dir / "clean.png"
            Image.fromarray(clean).save(clean_path)
            v["llm_input"] = str(llm_path)
            v["clean_image"] = str(clean_path)
            # Whole LLM canvas maps to llm_origin_mm/llm_size_mm.  The script
            # manifest uses content_norm=[0,0,1,1] so overhang boxes are not
            # clipped to the board content rectangle.
            v["llm_content_norm"] = [0.0, 0.0, 1.0, 1.0]
            v["llm_padded"] = bool(use_padded)
            # Quality diagnostics for guidance.
            gray = cv2.cvtColor(clean, cv2.COLOR_RGB2GRAY).astype(np.float32)
            sharp = float(cv2.Laplacian(gray, cv2.CV_32F).var()) if gray.size else 0.0
            v["preprocess"] = {
                "cleaned": True,
                "clean_image": str(clean_path),
                "llm_input": str(llm_path),
                "size_px": [int(w), int(h)],
                "sharpness": round(sharp, 1),
                "ruler": True,
                "padded": bool(use_padded),
                "frame_mm": [round(float(x), 3) for x in (v["llm_origin_mm"][0], v["llm_origin_mm"][1], v["llm_size_mm"][0], v["llm_size_mm"][1])],
            }
            v["metrics"] = {**(v.get("metrics") or {}), "sharpness": round(sharp, 1)}

    def compute_guidance(self) -> list[dict[str, Any]]:
        """Deterministic + hint-driven suggestions for missing/better input."""
        notes: list[dict[str, Any]] = []
        roles = {v["role"] for v in self.views}
        if not self.views:
            self.guidance = [{"code": "no_photos", "severity": "info", "message": "Import top/bottom/front/right photos of the same board to start.", "action": "add_photos", "roles": []}]
            return self.guidance
        if "top" not in roles:
            notes.append({"code": "missing_top", "severity": "warn", "message": "Add a top-down PCB photo or set a photo to Top.", "action": "add_photos", "roles": ["top"]})
        if "top" in roles and "bottom" not in roles:
            notes.append({"code": "missing_bottom", "severity": "warn", "message": "Add a bottom photo to share and fuse the outline.", "action": "add_photos", "roles": ["bottom"]})
        for need in ("front", "right"):
            if need not in roles:
                notes.append({"code": f"missing_{need}", "severity": "info", "message": f"Add a {need} side photo to set connector cutouts.", "action": "add_photos", "roles": [need]})
        for v in self.views:
            if v.get("status", "").startswith("review_outline") or v.get("method") == "rectangle_fallback" or v.get("method") == "llm_bbox_fallback":
                notes.append({"code": "weak_outline", "severity": "warn", "view_id": v["id"], "message": f"{v['role']} outline confidence is low; open Outline and adjust points or replace the photo.", "action": "edit_outline", "roles": [v["role"]]})
            sharp = float((v.get("metrics") or {}).get("sharpness") or 0.0)
            if v["role"] in PLAN_ROLES and 0 < sharp < 40.0:
                notes.append({"code": "blurry_photo", "severity": "warn", "view_id": v["id"], "message": f"{v['role']} photo looks soft; a sharper/closer photo will improve corner tracing.", "action": "replace_photo", "roles": [v["role"]]})
            if v.get("llm_role") and v.get("llm_role") != v.get("role"):
                notes.append({"code": "role_review", "severity": "info", "view_id": v["id"], "message": f"AI suggested {v['llm_role']} for {v['name']}; kept {v['role']}.", "action": "assign_role", "roles": [v.get("role")]})
            if v.get("role") == "top":
                a = int((v.get("metrics") or {}).get("outline_vertices") or len(v.get("outline_mm") or []))
                if a and a < 8:
                    notes.append({"code": "simple_outline", "severity": "info", "view_id": v["id"], "message": f"Top outline has {a} corners; inspect cut corners in Outline or add a sharper top photo.", "action": "edit_outline", "roles": ["top"]})
                if not self.top_connectors():
                    notes.append({"code": "no_connectors", "severity": "warn", "view_id": v["id"], "message": "No connectors detected on Top; run AI hints or add one in Parts & holes.", "action": "edit_features", "roles": ["top"]})
            ign = (v.get("hints") or {}).get("ignored_elements")
            if isinstance(ign, list) and ign:
                notes.append({"code": "llm_filtered", "severity": "info", "view_id": v["id"], "message": f"AI ignored unrelated items on {v['role']}: {', '.join(str(x) for x in ign[:4])}.", "action": "none", "roles": [v["role"]]})
        if not any((v.get("hints") or {}) for v in self.views):
            notes.append({"code": "llm_hints_missing", "severity": "info", "message": "Run AI hints to label parts and hide unrelated items.", "action": "run_llm", "roles": []})
        self.guidance = notes[:8]
        return self.guidance

    # -- joint top/bottom part assembly ---------------------------------------

    @staticmethod
    def _is_connector_feature(f: dict[str, Any]) -> bool:
        lab = str(f.get("label", "")).lower()
        return str(f.get("kind")) == "connector" or "usb" in lab or "jst" in lab

    def joint_parts(
        self, *, include_disabled: bool = False, include_side_only: bool = False,
        include_side_members: bool = False,
    ) -> list[dict[str, Any]]:
        """All detected parts grouped into physical components in one frame.

        Plan detections are clustered across top/bottom (and repeated photos)
        as before.  Side-view cutouts are attached to their plan component when
        linked (projected/assigned/manual); otherwise they remain standalone
        side parts (included for the editor with ``include_side_only``).  The
        default keeps plan-backed groups and plan member lists for exports.
        """
        W, D = self.width_mm, self.depth_mm
        mode = self.plan_alignment()
        plan_views = [v for v in self.views if v.get("role") in PLAN_ROLES]
        role_counts = {r: sum(1 for v in plan_views if v.get("role") == r) for r in PLAN_ROLES}
        items: list[dict[str, Any]] = []
        for v in plan_views:
            role = v["role"]
            transform = "same" if role == "top" else mode
            for f in v.get("features") or []:
                if not isinstance(f, dict):
                    continue
                g = dict(f)
                g["side"] = role
                g["view_id"] = v["id"]
                g["view_role"] = role
                g["local_id"] = str(f.get("id", ""))
                g["local_rect_mm"] = [
                    float(f.get("x_mm", 0.0)), float(f.get("y_mm", 0.0)),
                    float(f.get("w_mm", 0.0)), float(f.get("h_mm", 0.0)),
                ]
                mapped = self._plan_box_to_top_world(v, g)
                g["x_mm"], g["y_mm"] = float(mapped["x_mm"]), float(mapped["y_mm"])
                g["w_mm"], g["h_mm"] = float(mapped["w_mm"]), float(mapped["h_mm"])
                g["physical_rect_mm"] = [g["x_mm"], g["y_mm"], g["w_mm"], g["h_mm"]]
                g["member_key"] = f"{v['id']}:{f.get('id', '')}"
                g["disabled"] = bool(f.get("disabled"))
                prefix = f"{role}:{v['id']}:" if role_counts.get(role, 0) > 1 else f"{role}:"
                g["id"] = f"{prefix}{f.get('id', '')}"
                g["_view_kind"] = "plan"
                items.append(g)
        split_pairs = {frozenset(pair) for pair in self.manual_splits if len(pair) >= 2}

        def _box(f: dict[str, Any]) -> tuple[float, float, float, float]:
            x, y = float(f.get("x_mm", 0.0)), float(f.get("y_mm", 0.0))
            return x, y, x + float(f.get("w_mm", 0.0)), y + float(f.get("h_mm", 0.0))

        def _overlap(a: dict[str, Any], b: dict[str, Any]) -> tuple[float, float, float, float]:
            ax0, ay0, ax1, ay1 = _box(a)
            bx0, by0, bx1, by1 = _box(b)
            ix0, iy0 = max(ax0, bx0), max(ay0, by0)
            ix1, iy1 = min(ax1, bx1), min(ay1, by1)
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            area_a = max(1e-6, (ax1 - ax0) * (ay1 - ay0))
            area_b = max(1e-6, (bx1 - bx0) * (by1 - by0))
            if inter <= 0:
                return 0.0, 0.0, 0.0, max(area_a, area_b) / min(area_a, area_b)
            iou = inter / max(1e-9, area_a + area_b - inter)
            min_ov = inter / min(area_a, area_b)
            ratio = max(area_a, area_b) / min(area_a, area_b)
            return iou, min_ov, inter, ratio

        def _label_key(f: dict[str, Any]) -> str:
            return " ".join(str(f.get("label", "")).lower().replace("_", " ").replace("-", " ").split())

        def _kinds_compatible(a: dict[str, Any], b: dict[str, Any]) -> bool:
            ka, kb = str(a.get("kind", "")), str(b.get("kind", ""))
            if ka == kb:
                return True
            la, lb = _label_key(a), _label_key(b)
            return bool(la and lb and (la in lb or lb in la))

        def _is_edge_item(item: dict[str, Any]) -> bool:
            """True when the item's bounding box overhangs the board edge by >= 2 mm."""
            x0, y0, x1, y1 = _box(item)
            return x0 < -2.0 or y0 < -2.0 or x1 > W + 2.0 or y1 > D + 2.0

        def _compat(a: dict[str, Any], b: dict[str, Any]) -> tuple[bool, float]:
            if a.get("view_id") == b.get("view_id"):
                return False, 0.0
            if frozenset((a.get("member_key"), b.get("member_key"))) in split_pairs:
                return False, 0.0
            iou, min_ov, _inter, ratio = _overlap(a, b)
            ca, cb = self._is_connector_feature(a), self._is_connector_feature(b)
            sa, sb = a.get("side"), b.get("side")
            if sa == sb:
                if iou >= 0.28 or (min_ov >= 0.55 and ratio <= 2.2):
                    label_bonus = 0.08 if _label_key(a) == _label_key(b) else 0.0
                    return True, max(iou, min_ov * 0.85) + label_bonus
                return False, 0.0
            if ca and cb:
                la, lb = _label_key(a), _label_key(b)
                same_label = not la or not lb or la == lb or la in lb or lb in la
                if same_label:
                    if iou >= 0.25 or min_ov >= 0.50:
                        return True, max(iou, min_ov * 0.85) + 0.20
                    return False, 0.0
                # Different connector labels (e.g. a misdetected USB-A and
                # "Power connector" at an overhanging edge) may only merge on
                # near-identical overlap, not just any >25% connector IoU.
                if iou >= 0.65:
                    return True, max(iou, min_ov * 0.85) + 0.10
                return False, 0.0
            if ca or cb:
                if iou >= 0.28 or (min_ov >= 0.50 and ratio <= 2.6):
                    return True, max(iou, min_ov * 0.80) + 0.15
                return False, 0.0
            # Cross-side, both non-connectors.
            if not _kinds_compatible(a, b):
                return False, 0.0
            ax0, ay0, ax1, ay1 = _box(a)
            bx0, by0, bx1, by1 = _box(b)
            a_edge = _is_edge_item(a)
            b_edge = _is_edge_item(b)
            a_area = max(1e-6, (ax1 - ax0) * (ay1 - ay0))
            b_area = max(1e-6, (bx1 - bx0) * (by1 - by0))
            area_ratio_ab = max(a_area, b_area) / min(a_area, b_area)
            # Area-ratio gate: one detection much larger than the other and
            # neither overhanging the edge -> body (large) vs solder-pad shadow
            # (small); do not merge.  A pad wholly inside the body has min_ov=1
            # but tiny IoU, so only IoU (position+size closeness) can rescue it.
            if area_ratio_ab > 3.5 and not (a_edge or b_edge):
                la_exact, lb_exact = _label_key(a), _label_key(b)
                if la_exact and lb_exact and la_exact == lb_exact and iou >= 0.25:
                    return True, max(iou, min_ov * 0.85) + 0.08
                return False, 0.0
            # LLM-provided mounting-side hints (from part hints): reconcile with
            # the cross-side geometry evidence.
            a_ms = str(a.get("mount_side") or "")
            b_ms = str(b.get("mount_side") or "")
            if a_ms and b_ms:
                if a_ms == b_ms and a_ms in ("top", "bottom"):
                    return False, 0.0
                if a_ms in ("edge", "through") or b_ms in ("edge", "through"):
                    if iou >= 0.20 or min_ov >= 0.45:
                        return True, max(iou, min_ov * 0.85) + 0.15
                    return False, 0.0
            # Edge-mounted cross-side (button/side connector): looser threshold.
            if a_edge or b_edge:
                if iou >= 0.20 or min_ov >= 0.45:
                    return True, max(iou, min_ov * 0.85) + 0.12
                return False, 0.0
            # Interior, similar-area: through-hole component seen from both sides.
            # A matching exact label is a strong signal -> lower threshold.
            la_exact, lb_exact = _label_key(a), _label_key(b)
            if la_exact and lb_exact and la_exact == lb_exact:
                if iou >= 0.20 or min_ov >= 0.45:
                    return True, max(iou, min_ov * 0.85) + 0.15
                return False, 0.0
            if iou >= 0.35 or min_ov >= 0.60:
                return True, max(iou, min_ov * 0.85) + 0.10
            return False, 0.0

        n = len(items)
        parent = list(range(n))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        pairs: list[tuple[float, int, int]] = []
        for i in range(n):
            for j in range(i + 1, n):
                ok, score = _compat(items[i], items[j])
                if ok:
                    pairs.append((score, i, j))
        pairs.sort(reverse=True)
        for score, i, j in pairs:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[rj] = ri
        index_by_key = {str(it.get("member_key")): i for i, it in enumerate(items)}
        manual_groups: list[set[str]] = []
        for group in self.manual_joins:
            keys = [k for k in group if k in index_by_key]
            if len(keys) < 2:
                continue
            manual_groups.append(set(keys))
            first = index_by_key[keys[0]]
            for k in keys[1:]:
                ri, rj = find(first), find(index_by_key[k])
                if ri != rj:
                    parent[rj] = ri
        plan_groups_map: dict[int, list[dict[str, Any]]] = {}
        for i, item in enumerate(items):
            plan_groups_map.setdefault(find(i), []).append(item)
        plan_groups: list[list[dict[str, Any]]] = [list(g) for g in plan_groups_map.values()]

        # Side-view features are first-class items too.  Exact duplicates in the
        # same view (overlapping, compatible labels/kinds) collapse automatically;
        # linked cutouts attach to a plan part; remaining ones are standalone
        # side parts shown in the editor list until joined.
        side_items: list[dict[str, Any]] = []
        for v in self.views:
            role = str(v.get("role", ""))
            if role not in SIDE_ROLES:
                continue
            for f in v.get("features") or []:
                if not isinstance(f, dict):
                    continue
                g = dict(f)
                g["view_id"] = v["id"]
                g["view_role"] = role
                g["local_id"] = str(f.get("id", ""))
                g["member_key"] = f"{v['id']}:{f.get('id', '')}"
                g["local_rect_mm"] = [
                    float(f.get("x_mm", 0.0)), float(f.get("y_mm", 0.0)),
                    float(f.get("w_mm", 0.0)), float(f.get("h_mm", 0.0)),
                ]
                g["disabled"] = bool(f.get("disabled"))
                g["id"] = f"{role}:{v['id']}:{f.get('id', '')}"
                g["_view_kind"] = "side"
                side_items.append(g)

        side_parent = list(range(len(side_items)))

        def side_find(i: int) -> int:
            while side_parent[i] != i:
                side_parent[i] = side_parent[side_parent[i]]
                i = side_parent[i]
            return i

        for i in range(len(side_items)):
            for j in range(i + 1, len(side_items)):
                a, b = side_items[i], side_items[j]
                if a.get("view_id") != b.get("view_id"):
                    continue
                if frozenset((a.get("member_key"), b.get("member_key"))) in split_pairs:
                    continue
                iou, min_ov, _inter, ratio = _overlap(a, b)
                if not (iou >= 0.28 or (min_ov >= 0.55 and ratio <= 2.2)):
                    continue
                if not _kinds_compatible(a, b):
                    continue
                ri, rj = side_find(i), side_find(j)
                if ri != rj:
                    side_parent[rj] = ri
        side_map: dict[int, list[dict[str, Any]]] = {}
        for i, item in enumerate(side_items):
            side_map.setdefault(side_find(i), []).append(item)
        side_groups = [list(g) for g in side_map.values()]

        def _side_links_plan_group(side: dict[str, Any], pgroup: Sequence[dict[str, Any]]) -> bool:
            side_key = str(side.get("member_key") or "")
            for m in pgroup:
                if frozenset((side_key, str(m.get("member_key") or ""))) in split_pairs:
                    return False
            keys = {str(m.get("member_key")) for m in pgroup}
            ids = {str(m.get("id") or "") for m in pgroup}
            links = {str(side.get("assigned_from") or "")}
            links.update(str(k) for k in (side.get("source_part_keys") or []))
            links.discard("")
            if links & keys:
                return True
            pf = str(side.get("projected_from") or "")
            return bool(pf and (pf in ids or pf in keys))

        standalone_side: list[list[dict[str, Any]]] = []
        for sgroup in side_groups:
            target = None
            for sg in sgroup:
                for pg in plan_groups:
                    if _side_links_plan_group(sg, pg):
                        target = pg
                        break
                if target is not None:
                    break
            if target is not None:
                target.extend(sgroup)
            else:
                standalone_side.append(sgroup)
        all_groups = plan_groups + standalone_side
        # Manual joins may connect side parts to plan parts (or side-only groups).
        key_to_gidx: dict[str, int] = {}
        for gi, group in enumerate(all_groups):
            for m in group:
                key_to_gidx[str(m.get("member_key"))] = gi
        gparent = list(range(len(all_groups)))

        def gfind(i: int) -> int:
            while gparent[i] != i:
                gparent[i] = gparent[gparent[i]]
                i = gparent[i]
            return i

        for join in self.manual_joins:
            idxs = []
            for k in join:
                gi = key_to_gidx.get(str(k))
                if gi is not None:
                    idxs.append(gfind(gi))
            idxs = list(dict.fromkeys(idxs))
            for gi in idxs[1:]:
                gparent[gi] = idxs[0]
        final_groups_map: dict[int, list[dict[str, Any]]] = {}
        for gi, group in enumerate(all_groups):
            final_groups_map.setdefault(gfind(gi), []).extend(group)
        final_groups = list(final_groups_map.values())
        manual_sets = [set(g) for g in self.manual_joins if len(g) >= 2]
        role_order = {r: i for i, r in enumerate(("top", "bottom", "front", "right", "back", "left"))}

        def _rep_key(m: dict[str, Any]) -> tuple:
            view = None
            try:
                view = self.view(str(m.get("view_id")))
            except KeyError:
                pass
            return (
                1 if not m.get("merged_into") else 0,
                1 if m.get("confirmed") else 0,
                (1 if self._is_connector_feature(m) else 0) if has_conn else 0,
                1 if m.get("side") == "top" else 0,
                round(float(m.get("confidence", 0.0) or 0.0), 3),
                round(self._view_quality_score(view), 3),
            )

        def _classify_mount_side(plan_members: list[dict[str, Any]]) -> str:
            """Classify the board-side mounting of a component group.

            Returns one of: "edge", "top_smt", "bottom_smt", "through_hole",
            "large_body", "unknown".
            """
            top_ms = [m for m in plan_members if m.get("side") == "top"]
            bot_ms = [m for m in plan_members if m.get("side") == "bottom"]
            # Edge-mounted takes priority over all area checks.
            for m in plan_members:
                if _is_edge_item(m):
                    return "edge"
            if top_ms and not bot_ms:
                return "top_smt"
            if bot_ms and not top_ms:
                return "bottom_smt"
            if not top_ms and not bot_ms:
                return "unknown"
            top_area = max(
                (float(m.get("w_mm", 0.0)) * float(m.get("h_mm", 0.0)) for m in top_ms),
                default=0.0,
            )
            bot_area = max(
                (float(m.get("w_mm", 0.0)) * float(m.get("h_mm", 0.0)) for m in bot_ms),
                default=0.0,
            )
            if top_area <= 0 or bot_area <= 0:
                return "unknown"
            area_ratio = max(top_area, bot_area) / min(top_area, bot_area)
            if area_ratio < 2.5:
                return "through_hole"
            return "large_body"

        merged_parts: list[dict[str, Any]] = []
        side_only_parts: list[dict[str, Any]] = []
        for group in final_groups:
            plan_members = [m for m in group if m.get("_view_kind") != "side"]
            side_members = [m for m in group if m.get("_view_kind") == "side"]
            if not plan_members:
                if not include_side_only or not side_members:
                    continue
                ordered_side = sorted(
                    side_members,
                    key=lambda m: (
                        0 if m.get("merged_into") else 1,
                        1 if m.get("confirmed") else 0,
                        1 if str(m.get("source", "")) in ("assigned", "manual") else 0,
                        round(float(m.get("confidence", 0.0) or 0.0), 3),
                        -role_order.get(str(m.get("view_role", "")), 9),
                        str(m.get("local_id", "")),
                    ),
                    reverse=True,
                )
                rep = dict(ordered_side[0])
                rep.pop("_view_kind", None)
                rep["id"] = f"{rep.get('view_role')}:{rep.get('view_id')}:{rep.get('local_id')}"
                rep["side"] = str(rep.get("view_role") or "")
                rep["primary_role"] = str(rep.get("view_role") or "")
                rep["has_plan"] = False
                rep["seen_from_both_sides"] = False
                rep["mount_side"] = "edge"
                rep["disabled"] = all(bool(m.get("disabled")) for m in ordered_side)
                rep["seen_in_views"] = sorted({str(m.get("view_id")) for m in ordered_side})
                rep["paired_side_ids"] = [m.get("id") for m in ordered_side[1:]]
                keys_side = [str(m.get("member_key")) for m in ordered_side if m.get("member_key")]
                rep["member_count"] = len(keys_side)
                rep["member_labels"] = sorted({str(m.get("label", "")) for m in ordered_side if m.get("label")})
                rep["member_keys"] = keys_side
                rep["member_views"] = sorted({str(m.get("view_id")) for m in ordered_side})
                rep["manual_joined"] = any(len(set(keys_side) & mg) >= 2 for mg in manual_sets)
                if include_disabled or not rep.get("disabled"):
                    side_only_parts.append(rep)
                continue
            has_conn = any(self._is_connector_feature(m) for m in plan_members)
            ordered = sorted(plan_members, key=_rep_key, reverse=True)
            rep = dict(ordered[0])
            rep.pop("_view_kind", None)
            others = ordered[1:]
            if has_conn:
                conn_labels = [str(m.get("label", "")) for m in plan_members if self._is_connector_feature(m) and str(m.get("label", ""))]
                if conn_labels:
                    rep["label"] = max(conn_labels, key=len)
                rep["kind"] = "connector"
                rep["color"] = KIND_COLORS["connector"]
            rep["seen_from_both_sides"] = len({m.get("side") for m in plan_members}) > 1
            rep["mount_side"] = _classify_mount_side(plan_members)
            rep["disabled"] = all(bool(m.get("disabled")) for m in plan_members)
            plan_views_used = sorted({str(m.get("view_id")) for m in ordered})
            rep["seen_in_views"] = plan_views_used
            rep["paired_side_ids"] = [m["id"] for m in others]
            plan_keys = [str(m.get("member_key")) for m in ordered if m.get("member_key")]
            side_ordered = sorted(
                side_members,
                key=lambda m: (
                    0 if not m.get("merged_into") else 1,
                    -role_order.get(str(m.get("view_role", "")), 9),
                    str(m.get("view_id", "")),
                    str(m.get("local_id", "")),
                ),
            )
            side_keys = [str(m.get("member_key")) for m in side_ordered if m.get("member_key")]
            all_keys = plan_keys + side_keys
            display_keys = all_keys if include_side_members else plan_keys
            rep["member_count"] = len(display_keys)
            rep["member_labels"] = sorted({str(m.get("label", "")) for m in (group if include_side_members else plan_members) if m.get("label")})
            rep["member_keys"] = display_keys
            rep["member_views"] = (
                sorted({str(m.get("view_id")) for m in group})
                if include_side_members else plan_views_used
            )
            if include_side_members:
                rep["seen_in_views"] = sorted({str(m.get("view_id")) for m in group})
            rep["manual_joined"] = any(len(set(all_keys) & mg) >= 2 for mg in manual_sets)
            rep["has_plan"] = True
            rep["primary_role"] = str(rep.get("view_role") or rep.get("side") or "")
            if side_ordered:
                rep["assigned_side_views"] = [
                    {
                        "view_id": m.get("view_id"), "role": m.get("view_role"),
                        "feature_id": m.get("local_id"), "source": m.get("source"),
                    }
                    for m in side_ordered
                ]
                rep["side_member_keys"] = side_keys
            if include_disabled or not rep.get("disabled"):
                merged_parts.append(rep)
        merged_parts.sort(key=lambda f: (0 if f.get("side") == "top" else 1, float(f.get("y_mm", 0.0)), float(f.get("x_mm", 0.0))))
        side_only_parts.sort(key=lambda f: (
            role_order.get(str(f.get("primary_role", "")), 9),
            str(f.get("view_id", "")),
            float(f.get("x_mm", 0.0)),
            str(f.get("id", "")),
        ))
        return merged_parts + side_only_parts

    def all_connectors(self) -> list[dict[str, Any]]:
        return [f for f in self.joint_parts() if self._is_connector_feature(f)]

    # -- connector projection to side planes --------------------------------

    def top_connectors(self) -> list[dict[str, Any]]:
        top = self.top_view()
        if not top:
            return []
        out = []
        for f in top.get("features") or []:
            if f.get("disabled"):
                continue
            if str(f.get("kind")) == "connector" or "usb" in str(f.get("label", "")).lower() or "jst" in str(f.get("label", "")).lower():
                out.append(f)
        return out

    def set_part_wall(self, member_keys: Sequence[str], wall: str | None) -> None:
        """Override (or clear) the side wall a physical component is assigned to.

        ``wall="none"`` suppresses automatic wall-cutout projection for the
        selected member keys (used when the user removes a part from side views).
        """
        if wall is not None and wall not in SIDE_ROLES and wall != "none":
            raise ValueError("wall must be front/back/left/right, none, or None")
        changed = False
        for key in member_keys:
            k = str(key)
            if wall is None:
                if k in self.part_walls:
                    self.part_walls.pop(k, None)
                    changed = True
            elif self.part_walls.get(k) != wall:
                self.part_walls[k] = wall
                changed = True
        if changed:
            self.project_cutouts()
            self.save()

    def _wall_for_part(self, part: dict[str, Any]) -> str | None:
        member_keys = [str(k) for k in (part.get("member_keys") or [])]
        suppressed = False
        for key in member_keys:
            wall = self.part_walls.get(key)
            if wall in SIDE_ROLES:
                return str(wall)
            if wall == "none":
                suppressed = True
        if suppressed:
            return None
        return _wall_for_connector(self._raw_top_box(part), self.width_mm, self.depth_mm)

    def _reconcile_locked_side_z(self) -> bool:
        """Heal older projects where a locked side box was moved but plan z bounds are missing."""
        changed = False
        locked: list[tuple[dict[str, Any], dict[str, Any], tuple[float, float]]] = []
        for v in self.views:
            if str(v.get("role", "")) not in SIDE_ROLES:
                continue
            for f in v.get("features") or []:
                if not isinstance(f, dict) or f.get("disabled") or not f.get("geometry_locked"):
                    continue
                z0, z1 = self._side_z_range_for_view(
                    v, float(f.get("y_mm", 0.0)), float(f.get("h_mm", 0.0)),
                )
                locked.append((v, f, (z0, z1)))
        if not locked:
            return False
        parts = self.joint_parts(include_disabled=True, include_side_only=True, include_side_members=True)
        for v, f, (z0, z1) in locked:
            group = self._group_for_feature(v, f, parts)
            if group is None:
                continue
            z0_r, z1_r = round(float(z0), 4), round(float(z1), 4)
            total_h = round(z1_r - z0_r, 4)
            for key in group.get("member_keys") or []:
                if ":" not in str(key):
                    continue
                tvid, tfid = str(key).split(":", 1)
                try:
                    tv = self.view(tvid)
                except KeyError:
                    continue
                if str(tv.get("role", "")) not in PLAN_ROLES:
                    continue
                tf = next(
                    (x for x in (tv.get("features") or []) if isinstance(x, dict) and str(x.get("id")) == tfid),
                    None,
                )
                if tf is None or tf.get("disabled"):
                    continue
                if self._explicit_part_z(tf)[0] is not None:
                    continue
                tf["z_min_mm"] = z0_r
                tf["z_max_mm"] = z1_r
                tf["height_mm"] = total_h
                tf["height_source"] = "manual"
                tf["confirmed"] = True
                changed = True
        return changed

    def project_cutouts(self, *, refresh_only: bool = False) -> bool:
        """Refresh side-wall cutouts from the current plan assembly.

        Unconfirmed linked projections are regenerated from current plan
        geometry.  Confirmed linked cutouts are preserved across plan edits,
        except when their stored wall-map signature no longer matches the current
        view map (wall_u_flipped / guide transforms / plan_alignment): then the
        stale rectangle is regenerated while keeping its feature ID and
        confirmation.  Cutouts marked ``geometry_locked`` (edited directly on the
        side view) or detached standalone cutouts keep their stored coordinates
        (legacy mirrored locks are healed by ``migrate_side_geometry``).  Reused
        feature IDs keep manual joins/splits and assignments stable across
        refreshes.  With ``refresh_only=True`` existing projections are healed in
        place but no brand-new cutouts are added (used when opening a saved
        project).
        """
        # Use all physical connectors (top side plus bottom-only connectors
        # from the joint top/bottom assembly) so both sides generate wall cutouts.
        reconciled = self._reconcile_locked_side_z()
        conns = [c for c in self.joint_parts() if self._is_connector_feature(c) or any(str(k) in self.part_walls for k in (c.get("member_keys") or []))]
        z_ref = max(0.0, min(self.height_mm, self.board_top_z_mm))
        split_pairs = {frozenset(pair) for pair in self.manual_splits if len(pair) >= 2}
        changed_any = reconciled
        for v in self.views:
            role = v["role"]
            if role in PLAN_ROLES:
                continue
            local_w, local_h = plane_dims(role, self.width_mm, self.depth_mm, self.height_mm)
            wall_sig = self._side_wall_map_signature(v)
            old_features = [f for f in (v.get("features") or []) if isinstance(f, dict)]

            def _link_score(f: dict[str, Any], c: dict[str, Any]) -> int:
                keys = {str(k) for k in (c.get("member_keys") or [])}
                score = 0
                pf = str(f.get("projected_from") or "")
                if pf and (pf == str(c.get("id") or "") or pf in keys):
                    score = max(score, 3)
                if str(f.get("assigned_from") or "") in keys:
                    score = max(score, 2)
                if keys & {str(k) for k in (f.get("source_part_keys") or [])}:
                    score = max(score, 2)
                return score

            def _linked(f: dict[str, Any], c: dict[str, Any]) -> bool:
                return _link_score(f, c) > 0

            kept: list[dict[str, Any]] = []
            stale_projected: list[dict[str, Any]] = []
            for f in old_features:
                src = str(f.get("source") or "")
                if src == "projected" and not f.get("geometry_locked"):
                    linked = bool(
                        f.get("projected_from") or f.get("assigned_from")
                        or any(str(k) for k in (f.get("source_part_keys") or []))
                    )
                    confirmed = bool(f.get("confirmed"))
                    if not linked:
                        if not confirmed:
                            stale_projected.append(f)
                            continue
                        kept.append(f)
                        continue
                    if not confirmed:
                        stale_projected.append(f)
                        continue
                    # Confirmed cutouts with clean links are kept so deliberate
                    # user adjustments survive plan edits; refresh only when
                    # their stored member links are stale while their current
                    # primary link still exists.  Locked cutouts are healed by
                    # migrate_side_geometry() and orientation changes.
                    stored_sig = str(f.get("wall_map_sig") or "")
                    if stored_sig and stored_sig != wall_sig:
                        stale_projected.append(f)
                        continue
                    matches = [c for c in conns if _link_score(f, c) > 0]
                    if not matches:
                        kept.append(f)  # orphaned confirmed placement stays standalone
                        continue

                    def _candidate_rank(c: dict[str, Any]) -> tuple[int, float]:
                        mapped = self._side_box_for_part(v, c)
                        ax0, ay0 = float(f.get("x_mm", 0.0)), float(f.get("y_mm", 0.0))
                        ax1, ay1 = ax0 + float(f.get("w_mm", 0.0)), ay0 + float(f.get("h_mm", 0.0))
                        bx0, by0 = float(mapped["x_mm"]), float(mapped["y_mm"])
                        bx1, by1 = bx0 + float(mapped["w_mm"]), by0 + float(mapped["h_mm"])
                        inter = max(0.0, min(ax1, bx1) - max(ax0, bx0)) * max(0.0, min(ay1, by1) - max(ay0, by0))
                        area_a = max(1e-6, (ax1 - ax0) * (ay1 - ay0))
                        area_b = max(1e-6, (bx1 - bx0) * (by1 - by0))
                        return _link_score(f, c), inter / max(1e-9, area_a + area_b - inter)

                    best = max(matches, key=_candidate_rank)
                    current_keys = {str(k) for k in (best.get("member_keys") or [])}
                    stored_keys = {str(k) for k in (f.get("source_part_keys") or []) if str(k)}
                    primary = str(f.get("projected_from") or f.get("assigned_from") or "")
                    primary_ok = bool(primary) and (primary == str(best.get("id") or "") or primary in current_keys)
                    if primary_ok and stored_keys - current_keys:
                        stale_projected.append(f)
                        continue
                    kept.append(f)
                    continue
                kept.append(f)

            projected: list[dict[str, Any]] = []
            used_ids: set[str] = {str(f.get("id")) for f in kept if f.get("id")}
            for c in conns:
                wall = self._wall_for_part(c)
                if not wall or wall != role:
                    continue
                c_keys = {str(k) for k in (c.get("member_keys") or [])}
                if any(
                    frozenset((f"{v['id']}:{f.get('id')}", ck)) in split_pairs
                    for f in old_features
                    for ck in c_keys
                ):
                    # A cutout explicitly split from this part stays standalone;
                    # do not silently regenerate another projected copy.
                    continue
                if any(_linked(f, c) for f in kept if not f.get("disabled")):
                    # Keep an existing manual/locked/assigned cutout instead of
                    # creating a duplicate.
                    continue
                if refresh_only and not any(
                    _link_score(f, c) > 0 and str(f.get("id")) not in used_ids
                    for f in stale_projected
                ):
                    continue
                conn_side = str(c.get("side", "top"))
                mapped = self._side_box_for_part(v, c)
                cx, cw = float(mapped["x_mm"]), float(mapped["w_mm"])
                cy, ch = float(mapped["y_mm"]), float(mapped["h_mm"])
                bottom_z = 0.0 if conn_side == "bottom" else z_ref
                cx = max(0.0, min(max(0.0, local_w - 0.2), cx))
                cw = max(0.2, min(cw, max(0.2, local_w - cx)))
                prev = None
                best_score = 0
                for cand in stale_projected:
                    if str(cand.get("id")) in used_ids:
                        continue
                    score = _link_score(cand, c)
                    if score > best_score:
                        best_score, prev = score, cand
                if prev is not None:
                    fid = str(prev.get("id") or "")
                    n = int(prev.get("n") or 0) or (int(fid[1:]) if fid.startswith("F") and fid[1:].isdigit() else 0)
                    confirmed = bool(prev.get("confirmed", False))
                else:
                    n = self._next_feature_num()
                    fid = f"F{n}"
                    confirmed = False
                if not n:
                    n = self._next_feature_num()
                    fid = f"F{n}"
                used_ids.add(fid)
                projected.append(
                    {
                        "id": fid,
                        "n": n,
                        "kind": "connector",
                        "label": f"{c.get('label', 'Connector')} cutout",
                        "x_mm": round(cx, 3),
                        "y_mm": round(cy, 3),
                        "w_mm": round(cw, 3),
                        "h_mm": round(ch, 3),
                        "height_mm": round(ch, 3),
                        "z_mm": round(bottom_z, 3),
                        "confidence": float(c.get("confidence", 0.5)),
                        "source": "projected",
                        "confirmed": confirmed,
                        "color": str(c.get("color") or KIND_COLORS.get("connector", "#f97316")),
                        "projected_from": c.get("id"),
                        "source_part_keys": [str(k) for k in (c.get("member_keys") or [])],
                        "wall": role,
                        "side": conn_side,
                        "wall_map_sig": wall_sig,
                    }
                )
            new_features = kept + projected
            if new_features != old_features:
                v["features"] = new_features
                changed_any = True
        return changed_any

    def rebuild_geometry(
        self,
        *,
        width_mm: float | None = None,
        depth_mm: float | None = None,
        height_mm: float | None = None,
        board_top_z_mm: float | None = None,
        board_thickness_mm: float | None = None,
    ) -> None:
        old_w, old_d = self.width_mm, self.depth_mm
        manual_plan: tuple[dict[str, Any], list[list[float]], str, bool] | None = None
        manual_views = [
            v for v in self.plan_views()
            if str(v.get("outline_source")) == "manual_edit"
            and len(v.get("outline_mm") or []) >= 3
            and v.get("plane_image") and Path(v["plane_image"]).is_file()
        ]
        if manual_views:
            chosen = next((v for v in manual_views if v.get("role") == "top"), manual_views[0])
            mode = self.plan_alignment()
            top_exists = bool([x for x in self.views_for_role("top") if x.get("plane_image") and Path(x["plane_image"]).is_file()])
            poly = [[float(p[0]), float(p[1])] for p in chosen["outline_mm"]]
            canonical = transform_plan_points(poly, mode, old_w, old_d) if (chosen.get("role") == "bottom" and top_exists) else poly
            manual_plan = (chosen, canonical, mode, top_exists)
        if width_mm is not None:
            self.width_mm = float(width_mm)
        if depth_mm is not None:
            self.depth_mm = float(depth_mm)
        if height_mm is not None:
            self.height_mm = float(height_mm)
        if board_top_z_mm is not None:
            self.board_top_z_mm = max(0.0, float(board_top_z_mm))
        if board_thickness_mm is not None:
            self.board_thickness_mm = max(0.2, float(board_thickness_mm))
        # Reprocess all views from source with new dimensions (plan first so
        # side roles/heights can be matched against the processed connectors).
        self.process_all(force=True)
        if manual_plan is not None:
            chosen, canonical, _mode, _top_exists = manual_plan
            # Board width/depth define the final outline extents. Manual points
            # (including earlier margin overhangs) are refit to the requested
            # board frame instead of keeping a proportionally larger span.
            fitted = fit_outline_to_board(canonical, self.width_mm, self.depth_mm)
            mode = self.plan_alignment()
            top_exists = bool([x for x in self.views_for_role("top") if x.get("plane_image") and Path(x["plane_image"]).is_file()])
            res = {
                "concave_count": (chosen.get("metrics") or {}).get("outline_concave"),
                "area_ratio": (chosen.get("metrics") or {}).get("outline_area_ratio"),
                "method": (chosen.get("metrics") or {}).get("outline_method"),
            }
            self._sync_plan_outline_to_all(
                fitted, source="manual_edit", mode=mode, top_exists=top_exists,
                res=res, primary_view_id=chosen.get("id"),
            )
            self._build_llm_inputs()
            self.compute_guidance()
            self.save()

    # -- export --------------------------------------------------------------

    def export_all(self, out_dir: str | Path | None = None) -> dict[str, Any]:
        out = Path(out_dir) if out_dir else self.dir / "export"
        out.mkdir(parents=True, exist_ok=True)
        planes_dir = out / "planes"
        planes_dir.mkdir(parents=True, exist_ok=True)
        self.project_cutouts()
        self.save()
        files: dict[str, Any] = {"project_json": "", "planes": {}, "ports": "", "obj": ""}
        project_path = out / "project.json"
        project_path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        files["project_json"] = str(project_path)
        role_counts: dict[str, int] = {}
        for v in self.views:
            role_counts[v["role"]] = role_counts.get(v["role"], 0) + 1
        for v in self.views:
            role = v["role"]
            stem = f"{role}_{v['id']}"
            view_export = view_export_copy(v, self.width_mm, self.depth_mm, self.height_mm)
            svg = export_plane_svg(view_export, planes_dir / f"{stem}.svg")
            dxf = export_plane_dxf(view_export, planes_dir / f"{stem}.dxf")
            # Preserve the historical role key when there is one photo per plane;
            # with several photos of the same plane use unique role_viewid keys
            # so none overwrite another.
            key = role if role_counts.get(role, 0) == 1 else f"{role}_{v['id']}"
            files["planes"][key] = {
                "role": role, "view_id": v["id"], "svg": str(svg), "dxf": str(dxf),
                "features": len(view_export.get("features") or []), "outline_points": len(v.get("outline_mm") or []),
            }
        ports = build_ports_export(self)
        ports_path = out / "ports.json"
        ports_path.write_text(json.dumps(ports, indent=2) + "\n", encoding="utf-8")
        files["ports"] = str(ports_path)
        obj = export_project_obj(self, out / "enclosure_project.obj")
        files["obj"] = str(obj)
        meshes = build_project_meshes(self)
        files["stl"] = str(export_stl(meshes, out / "enclosure_project.stl"))
        files["threemf"] = str(export_3mf(meshes, out / "enclosure_project.3mf"))
        files["glb"] = str(export_glb(meshes, out / "enclosure_project.glb"))
        (out / "index.json").write_text(json.dumps(files, indent=2) + "\n", encoding="utf-8")
        return files


# ---------------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------------


def _frame_export(report_view: dict[str, Any], W: float, D: float, H: float) -> tuple[float, float]:
    role = report_view.get("role", "top")
    return plane_dims(role, W, D, H)


def export_plane_svg(view: dict[str, Any], path: str | Path) -> Path:
    from xml.sax.saxutils import escape

    if "local_w_mm" not in view or "local_h_mm" not in view:
        raise ValueError("view needs local_w_mm/local_h_mm; use project.export_all()")

    def attr(value: Any) -> str:
        return escape(str(value), {'"': "&quot;", "'": "&apos;"})

    local_w, local_h = float(view["local_w_mm"]), float(view["local_h_mm"])
    outline = view.get("outline_mm") or rectangle_outline(local_w, local_h)
    holes = (view.get("board") or {}).get("holes") or []
    features = [
        f for f in (view.get("features") or [])
        if isinstance(f, dict) and not f.get("disabled") and not f.get("merged_into")
    ]
    # Include overhanging parts/connectors in the SVG sheet bounds so they are
    # not clipped out of the vector export.
    xs = [0.0, local_w] + [float(p[0]) for p in outline]
    ys = [0.0, local_h] + [float(p[1]) for p in outline]
    for f in features:
        try:
            x, y, w, h = float(f["x_mm"]), float(f["y_mm"]), float(f["w_mm"]), float(f["h_mm"])
        except (KeyError, TypeError, ValueError):
            continue
        xs.extend([x, x + w])
        ys.extend([y, y + h])
    for hole in holes:
        try:
            cx, cy, r = float(hole.get("x_mm", 0.0)), float(hole.get("y_mm", 0.0)), float(hole.get("diameter_mm", 0.0)) / 2.0
        except (TypeError, ValueError):
            continue
        xs.extend([cx - r, cx + r])
        ys.extend([cy - r, cy + r])
    min_x, max_x = min(xs) - 1.0, max(xs) + 1.0
    min_y, max_y = min(ys) - 1.0, max(ys) + 1.0
    vw, vh = max(1e-6, max_x - min_x), max(1e-6, max_y - min_y)
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{vw:.3f}mm" height="{vh:.3f}mm" viewBox="{min_x:.3f} {min_y:.3f} {vw:.3f} {vh:.3f}" version="1.1">',
        f"  <title>Plane {escape(str(view.get('role', 'plane')))} ({escape(str(view.get('name', '')))})</title>",
        f'  <g id="OUTLINE" fill="none" stroke="#16a34a" stroke-width="0.2">',
    ]
    pts = " ".join(f"{float(x):.4f},{float(y):.4f}" for x, y in outline)
    lines.append(f'    <polygon id="plane-outline" points="{pts}"/>')
    lines.append("  </g>")
    if holes:
        lines.append('  <g id="HOLES" fill="none" stroke="#dc2626" stroke-width="0.15">')
        for hole in holes:
            hid = attr(hole.get("id", "H"))
            cx, cy = float(hole.get("x_mm", 0.0)), float(hole.get("y_mm", 0.0))
            r = float(hole.get("diameter_mm", 0.0)) / 2.0
            lines.append(f'    <circle id="{hid}" cx="{cx:.4f}" cy="{cy:.4f}" r="{r:.4f}"><title>{hid} D={float(hole.get("diameter_mm", 0.0)):.2f} mm</title></circle>')
        lines.append("  </g>")
    lines.append('  <g id="CONNECTORS" fill="none" stroke-width="0.15">')
    for f in features:
        if str(f.get("kind")) != "connector":
            continue
        fid = attr(f.get("id", "F"))
        color = attr(f.get("color") or "#f97316")
        x, y, w, h = float(f["x_mm"]), float(f["y_mm"]), float(f["w_mm"]), float(f["h_mm"])
        lines.append(
            f'    <rect id="{fid}" x="{x:.4f}" y="{y:.4f}" width="{w:.4f}" height="{h:.4f}" stroke="{color}">'
            f'<title>{escape(str(f.get("label", "")))} ({escape(str(f.get("kind", "")))}) '
            f'{w:.2f} x {h:.2f} mm, H={float(f.get("height_mm", 0.0)):.2f} mm, source={escape(str(f.get("source", "")))}</title></rect>'
        )
        cx, cy = x + w / 2.0, y + h / 2.0
        lines.append(f'    <circle id="{fid}-center" cx="{cx:.4f}" cy="{cy:.4f}" r="0.25" fill="none" stroke="#fde68a" stroke-width="0.08"/>')
    lines.append("  </g>")
    lines.append('  <g id="FEATURES" fill="none" stroke-width="0.15">')
    for f in features:
        if str(f.get("kind")) == "connector":
            continue
        fid = attr(f.get("id", "F"))
        color = attr(f.get("color") or "#a78bfa")
        x, y, w, h = float(f["x_mm"]), float(f["y_mm"]), float(f["w_mm"]), float(f["h_mm"])
        lines.append(
            f'    <rect id="{fid}" x="{x:.4f}" y="{y:.4f}" width="{w:.4f}" height="{h:.4f}" stroke="{color}">'
            f'<title>{escape(str(f.get("label", "")))} ({escape(str(f.get("kind", "")))}) '
            f'{w:.2f} x {h:.2f} mm, H={float(f.get("height_mm", 0.0)):.2f} mm, source={escape(str(f.get("source", "")))}</title></rect>'
        )
        cx, cy = x + w / 2.0, y + h / 2.0
        lines.append(f'    <circle id="{fid}-center" cx="{cx:.4f}" cy="{cy:.4f}" r="0.25" fill="none" stroke="#fde68a" stroke-width="0.08"/>')
    lines.append("  </g>")
    lines.append('  <g id="LABELS" fill="#0f172a" font-family="sans-serif" font-size="0.9">')
    for f in features:
        try:
            x, y = float(f["x_mm"]), float(f["y_mm"])
        except (KeyError, TypeError, ValueError):
            continue
        label = escape((str(f.get("id", "")) + " " + str(f.get("label", ""))).strip()[:28])
        lines.append(f'    <text x="{x + 0.4:.3f}" y="{max(0.8, y - 0.35):.3f}">{label}</text>')
    lines.append("  </g>")
    lines.append("</svg>")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def export_plane_dxf(view: dict[str, Any], path: str | Path) -> Path:
    if "local_w_mm" not in view or "local_h_mm" not in view:
        raise ValueError("view needs local_w_mm/local_h_mm; use project.export_all()")
    import ezdxf

    local_w, local_h = float(view["local_w_mm"]), float(view["local_h_mm"])
    outline = view.get("outline_mm") or rectangle_outline(local_w, local_h)
    doc = ezdxf.new("R2010", setup=True)
    doc.units = ezdxf.units.MM
    doc.header["$INSUNITS"] = 4
    doc.header["$MEASUREMENT"] = 1
    for name, color in (("OUTLINE", 3), ("FEATURES", 30), ("CONNECTORS", 1), ("LABELS", 7), ("HOLES", 1)):
        if name not in doc.layers:
            doc.layers.add(name, color=color)
    msp = doc.modelspace()
    # Plane y-down -> DXF y-up.
    dxf_outline = [(float(x), local_h - float(y)) for x, y in outline]
    msp.add_lwpolyline(dxf_outline, close=True, dxfattribs={"layer": "OUTLINE"})
    for hole in (view.get("board") or {}).get("holes") or []:
        r = float(hole.get("diameter_mm", 0.0)) / 2.0
        if r > 0:
            msp.add_circle(
                (float(hole.get("x_mm", 0.0)), local_h - float(hole.get("y_mm", 0.0))),
                r,
                dxfattribs={"layer": "HOLES"},
            )
    for f in view.get("features") or []:
        if not isinstance(f, dict) or f.get("disabled") or f.get("merged_into"):
            continue
        x, y, w, h = float(f["x_mm"]), float(f["y_mm"]), float(f["w_mm"]), float(f["h_mm"])
        layer = "CONNECTORS" if str(f.get("kind")) == "connector" else "FEATURES"
        pts = [(x, local_h - y), (x + w, local_h - y), (x + w, local_h - (y + h)), (x, local_h - (y + h))]
        msp.add_lwpolyline(pts, close=True, dxfattribs={"layer": layer})
        msp.add_text(
            f"{f.get('id', 'F')} {f.get('label', '')} H{float(f.get('height_mm', 0.0)):.1f}",
            height=max(0.35, min(1.0, h * 0.25)),
            dxfattribs={"layer": "LABELS", "insert": (x, local_h - y + 0.25)},
        )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(out)
    return out


def _wall_for_connector(conn: dict[str, Any], width_mm: float, depth_mm: float) -> str:
    x, y = float(conn["x_mm"]), float(conn["y_mm"])
    w, d = float(conn["w_mm"]), float(conn["h_mm"])
    dists = {
        "front": max(0.0, y),  # top edge in the top view (y=0)
        "back": max(0.0, depth_mm - (y + d)),
        "left": max(0.0, x),
        "right": max(0.0, width_mm - (x + w)),
    }
    # Overhanging connectors can be outside two walls at a corner; clamp the
    # negative gap to zero so the shared edge is resolved by contact length.
    contact = {"front": w, "back": w, "left": d, "right": d}
    raw_gap = {
        "front": y, "back": depth_mm - (y + d),
        "left": x, "right": width_mm - (x + w),
    }
    # Touching/overhanging edges sort first; among several overhanging edges
    # prefer the smaller overhang magnitude, then the larger contact length.
    return min(
        dists.items(),
        key=lambda kv: (
            round(kv[1], 3),
            round(abs(raw_gap[kv[0]]) if raw_gap[kv[0]] < 0 else 0.0, 3),
            -contact[kv[0]],
        ),
    )[0]


def build_ports_export(project: PlaneProject) -> dict[str, Any]:
    """Top-view connector positions + wall cutout rectangles for enclosure holes."""
    ports = []
    for c in project.all_connectors():
        x, y, w, d = float(c["x_mm"]), float(c["y_mm"]), float(c["w_mm"]), float(c["h_mm"])
        height = float(c.get("height_mm", 6.0) or 6.0)
        wall = project._wall_for_part(c)
        side = str(c.get("side", "top"))
        z_min, z_max = project._part_z_range(c)
        port = {
            "id": str(c.get("id", "")),
            "label": str(c.get("label", "Connector")),
            "kind": str(c.get("kind", "connector")),
            "side": side,
            "top_center_mm": [round(x + w / 2.0, 3), round(y + d / 2.0, 3)],
            "top_rect_mm": [round(x, 3), round(y, 3), round(w, 3), round(d, 3)],
            "width_mm": round(w, 3),
            "depth_mm": round(d, 3),
            "height_mm": round(max(0.0, z_max - z_min), 3),
            "z_min_mm": round(z_min, 3),
            "z_max_mm": round(z_max, 3),
            "wall": wall,
            "source": str(c.get("source", "cv")),
            "confirmed": bool(c.get("confirmed", False)),
            "seen_from_both_sides": bool(c.get("seen_from_both_sides", False)),
            "note": (
                "Horizontal position on the wall comes from the calibrated top-plane frame (bottom-view parts are mirrored into it); "
                + ("vertical placement is board_top_z_mm (editable) plus height_mm; z_min_mm/z_max_mm give the full world-Z span and may cross the PCB."
                   if side == "top"
                   else "bottom-mounted connectors are anchored at the wall base; z_min_mm/z_max_mm give the full world-Z span.")
            ),
        }
        # Matching cutouts on every side-plane photo (a part may have placements
        # on more than one wall, e.g. Front and Right).
        wall_rects: list[dict[str, Any]] = []
        member_keys = {str(k) for k in (c.get("member_keys") or [])}
        for v in project.views:
            role_v = str(v.get("role", ""))
            if role_v not in SIDE_ROLES:
                continue
            for f in v.get("features") or []:
                if not isinstance(f, dict) or f.get("disabled") or f.get("merged_into"):
                    continue
                pf = str(f.get("projected_from") or "")
                linked = (
                    (pf and (pf == str(c.get("id") or "") or pf in member_keys))
                    or str(f.get("assigned_from") or "") in member_keys
                    or bool(member_keys & {str(k) for k in (f.get("source_part_keys") or [])})
                )
                if linked:
                    rect = [round(float(f["x_mm"]), 3), round(float(f["y_mm"]), 3), round(float(f["w_mm"]), 3), round(float(f["h_mm"]), 3)]
                    wall_rects.append({
                        "view_id": v["id"], "view_name": v.get("name", ""),
                        "role": role_v, "wall": role_v, "rect_mm": rect,
                        "wall_u_flipped": bool(v.get("wall_u_flipped", False)),
                    })
                    break
        if not wall_rects and wall in SIDE_ROLES:
            # Backward-compatible label fallback for hand-edited features.
            for v in project.views:
                if v["role"] != wall:
                    continue
                for f in v.get("features") or []:
                    if not isinstance(f, dict) or f.get("disabled") or f.get("merged_into"):
                        continue
                    if str(f.get("label", "")).startswith(str(c.get("label", ""))):
                        rect = [round(float(f["x_mm"]), 3), round(float(f["y_mm"]), 3), round(float(f["w_mm"]), 3), round(float(f["h_mm"]), 3)]
                        wall_rects.append({
                            "view_id": v["id"], "view_name": v.get("name", ""),
                            "role": str(v["role"]), "wall": str(v["role"]), "rect_mm": rect,
                            "wall_u_flipped": bool(v.get("wall_u_flipped", False)),
                        })
                        break
        if wall_rects:
            wall_rects.sort(key=lambda item: (0 if item["role"] == wall else 1, str(item["view_id"])))
            if wall not in SIDE_ROLES or not any(item["role"] == wall for item in wall_rects):
                wall = str(wall_rects[0]["role"])
                port["wall"] = wall
            port["walls"] = sorted({str(item["role"]) for item in wall_rects})
            port["wall_rect_mm"] = wall_rects[0]["rect_mm"]
            port["wall_u_flipped"] = bool(wall_rects[0].get("wall_u_flipped", False))
            multiple_role_views = any(
                len([v for v in project.views if v.get("role") == r]) > 1
                for r in {str(item["role"]) for item in wall_rects}
            )
            if len(wall_rects) > 1 or multiple_role_views:
                port["wall_rects_by_view"] = wall_rects
        ports.append(port)
    return {
        "schema": "suwmairka.enclosure_ports.v1",
        "units": "mm",
        "board_mm": {"width": project.width_mm, "depth": project.depth_mm, "height": project.height_mm},
        "board_thickness_mm": project.board_thickness_mm,
        "top_plane": "top-view local x/y (origin top-left, x right along width, y down along depth)",
        "board_top_z_mm": project.board_top_z_mm,
        "ports": ports,
    }


def export_project_obj(project: PlaneProject, path: str | Path) -> Path:
    """Write a 3D reference OBJ: PCB slab, extruded parts, holes and plane sheets.

    Coordinates are millimetres, Z up, physical top-view frame (x right, y down
    from board top-left).  The PCB slab spans ``board_top_z_mm - thickness`` ..
    ``board_top_z_mm``; top parts sit above the top surface, bottom parts below
    the bottom surface, and overhanging connectors keep their full footprint.
    """
    W, D, H = project.width_mm, project.depth_mm, project.height_mm
    top_z = float(project.board_top_z_mm)
    thick = max(0.2, float(project.board_thickness_mm))
    bot_z = top_z - thick
    top_view = project.top_view()
    outline_top = (top_view or {}).get("outline_mm") or rectangle_outline(W, D)
    parts = project.joint_parts()
    lines: list[str] = [
        "# Suwmairka multi-view enclosure assembly (millimetres, Z up)",
        f"# board {W:g} x {D:g} mm; PCB slab thickness {thick:g} mm; top z {top_z:g}; enclosure reference height {H:g}",
        "# groups: PCB_SLAB_TOP/BOTTOM/SIDE, PART_<side>_<id>, HOLE_<id>, PLANE_<role> reference sheets",
        f"# slab z range: {bot_z:g} .. {top_z:g}",
    ]
    verts: list[tuple[float, float, float]] = []

    def add_v(x: float, y: float, z: float) -> int:
        verts.append((float(x), float(y), float(z)))
        lines.append(f"v {float(x):.4f} {float(y):.4f} {float(z):.4f}")
        return len(verts)

    def add_face(*ids: int) -> None:
        lines.append("f " + " ".join(str(i) for i in ids))

    def add_polygon_surface(group: str, pts2: list[list[float]], map_fn) -> None:
        lines.append(f"g {group}")
        idx = []
        for u, v in pts2:
            x, y, z = map_fn(float(u), float(v))
            idx.append(add_v(x, y, z))
        for tri in triangulate_polygon_2d(pts2):
            add_face(idx[tri[0]], idx[tri[1]], idx[tri[2]])

    def add_box(group: str, x: float, y: float, w: float, h: float, z0: float, z1: float, label: str = "") -> None:
        if w <= 0.02 or h <= 0.02:
            return
        lines.append(f"g {group}")
        if label:
            lines.append(f"# {label}")
        if abs(z1 - z0) < 1e-6:
            quad = [(x, y, z0), (x + w, y, z0), (x + w, y + h, z0), (x, y + h, z0)]
            ids = [add_v(*p) for p in quad]
            add_face(*ids)
            return
        b = [add_v(x, y, z0), add_v(x + w, y, z0), add_v(x + w, y + h, z0), add_v(x, y + h, z0)]
        t = [add_v(x, y, z1), add_v(x + w, y, z1), add_v(x + w, y + h, z1), add_v(x, y + h, z1)]
        add_face(*t)
        add_face(*reversed(b))
        for i in range(4):
            j = (i + 1) % 4
            add_face(b[i], b[j], t[j], t[i])

    # 1. PCB slab surfaces (concave outline triangulated) and side walls.
    add_polygon_surface("PCB_SLAB_TOP", outline_top, lambda u, v: (u, v, top_z))
    add_polygon_surface("PCB_SLAB_BOTTOM", outline_top, lambda u, v: (u, v, bot_z))
    lines.append("g PCB_SLAB_SIDE")
    n = len(outline_top)
    for i in range(n):
        j = (i + 1) % n
        a, b = outline_top[i], outline_top[j]
        ids = [
            add_v(float(a[0]), float(a[1]), top_z),
            add_v(float(b[0]), float(b[1]), top_z),
            add_v(float(b[0]), float(b[1]), bot_z),
            add_v(float(a[0]), float(a[1]), bot_z),
        ]
        add_face(*ids)

    # 2. Extruded parts from both sides (physical top frame for both).
    for part in parts:
        try:
            x, y = float(part.get("x_mm", 0.0)), float(part.get("y_mm", 0.0))
            w, h = float(part.get("w_mm", 0.0)), float(part.get("h_mm", 0.0))
            height = max(0.0, float(part.get("height_mm", 0.0) or 0.0))
        except (TypeError, ValueError):
            continue
        side = str(part.get("side", "top"))
        kind = str(part.get("kind", "component"))
        prefix = "CONNECTOR" if kind == "connector" else "PART"
        pid = str(part.get("local_id") or part.get("id") or "P").replace(" ", "_")
        z0, z1 = project._part_z_range(part)
        add_box(
            f"{prefix}_{side}_{pid}", x, y, w, h, z0, z1,
            f"{part.get('label', '')} kind={kind} H={max(0.0, z1 - z0):g} mm side={side}",
        )

    # 3. Mounting holes as reference rings on both slab surfaces.
    for hole in ((top_view or {}).get("board") or {}).get("holes") or []:
        try:
            cx, cy, dia = float(hole["x_mm"]), float(hole["y_mm"]), float(hole["diameter_mm"])
        except (KeyError, TypeError, ValueError):
            continue
        if dia <= 0:
            continue
        hid = str(hole.get("id", "H")).replace(" ", "_")
        for tag, z in (("TOP", top_z), ("BOTTOM", bot_z)):
            lines.append(f"g HOLE_{hid}_{tag}")
            ids = []
            for k in range(24):
                ang = 2.0 * math.pi * k / 24.0
                ids.append(add_v(cx + dia / 2.0 * math.cos(ang), cy + dia / 2.0 * math.sin(ang), z))
            lines.append("l " + " ".join(str(i) for i in ids) + f" {ids[0]}")

    # 4. Reference plane sheets from the orthographic views (cad import aid).
    plan_mode = project.plan_alignment() if project.top_view() is not None else "same"

    def face_map(role: str, flipped: bool = False):
        lw, lh = plane_dims(role, W, D, H)

        def mapping(u: float, v: float) -> tuple[float, float, float]:
            fu, fv = u / max(1e-6, lw), v / max(1e-6, lh)
            if role == "top":
                return fu * W, fv * D, top_z
            if role == "bottom":
                mapped = transform_plan_points([[u, v]], plan_mode, W, D)[0]
                return mapped[0], mapped[1], bot_z
            if role == "front":
                return (fu if flipped else 1.0 - fu) * W, 0.0, H * (1.0 - fv)
            if role == "back":
                return (1.0 - fu if flipped else fu) * W, D, H * (1.0 - fv)
            if role == "left":
                return 0.0, (1.0 - fu if flipped else fu) * D, H * (1.0 - fv)
            return W, (fu if flipped else 1.0 - fu) * D, H * (1.0 - fv)

        return mapping

    for v in project.views:
        role = v["role"]
        if role not in ROLES:
            continue
        outline = v.get("outline_mm") or rectangle_outline(*plane_dims(role, W, D, H))
        role_n = sum(1 for x in project.views if x.get("role") == role)
        group = f"PLANE_{role}" if role_n == 1 else f"PLANE_{role}_{v.get('id', '')}"
        add_polygon_surface(group, outline, face_map(role, bool(v.get("wall_u_flipped", False))))
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def view_export_copy(view: dict[str, Any], W: float, D: float, H: float) -> dict[str, Any]:
    """Attach local plane dimensions expected by SVG/DXF exporters."""
    out = dict(view)
    out["local_w_mm"], out["local_h_mm"] = plane_dims(view.get("role", "top"), W, D, H)
    out["features"] = [
        f for f in (view.get("features") or [])
        if isinstance(f, dict) and not f.get("disabled") and not f.get("merged_into")
    ]
    return out
