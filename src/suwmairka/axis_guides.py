"""Axis guides for scale/offset calibration and view-preview coordinate mapping."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from .geometry import apply_homography, image_to_board_homography

AXIS_COLORS = {"X": "#fb7185", "Y": "#34d399", "Z": "#38bdf8"}
# Global 3D axis -> local plane coordinate index (0 = horizontal, 1 = vertical).
ROLE_LOCAL_AXES: dict[str, dict[str, int]] = {
    "top": {"X": 0, "Y": 1},
    "bottom": {"X": 0, "Y": 1},
    "front": {"X": 0, "Z": 1},
    "back": {"X": 0, "Z": 1},
    "left": {"Y": 0, "Z": 1},
    "right": {"Y": 0, "Z": 1},
}


def identity() -> np.ndarray:
    return np.eye(3, dtype=np.float64)


def is_identity(matrix: np.ndarray, tol: float = 1e-9) -> bool:
    return bool(np.allclose(matrix, np.eye(3), atol=tol))


def _parse_matrix(value: Any) -> np.ndarray:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return identity()
    try:
        m = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return identity()
    if m.shape != (3, 3) or not np.all(np.isfinite(m)):
        return identity()
    return m


def view_guide_matrix(view: Mapping[str, Any]) -> np.ndarray:
    """Return the cumulative local-plane transform (raw mm -> calibrated mm)."""
    return _parse_matrix(view.get("guide_transform"))


def axis_scale_translation(view: Mapping[str, Any]) -> tuple[float, float, float, float]:
    """Return diagonal guide calibration (sx, tx, sy, ty)."""
    m = view_guide_matrix(view)
    sx = float(m[0, 0]) if abs(float(m[0, 0])) > 1e-9 else 1.0
    tx = float(m[0, 2])
    sy = float(m[1, 1]) if abs(float(m[1, 1])) > 1e-9 else 1.0
    ty = float(m[1, 2])
    return sx, tx, sy, ty


def apply_affine(matrix: np.ndarray, points: Sequence[Sequence[float]]) -> list[list[float]]:
    p = np.asarray(points, dtype=np.float64)
    if p.size == 0:
        return []
    p = p.reshape(-1, 2)
    out = (p @ matrix[:2, :2].T) + matrix[:2, 2]
    return [[float(x), float(y)] for x, y in out]


def transform_guides(guides: Mapping[str, Mapping[str, Any]], matrix: np.ndarray) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for axis, g in guides.items():
        p1, p2 = apply_affine(matrix, [g["p1"], g["p2"]])
        out[str(axis)] = {
            "p1": [round(p1[0], 4), round(p1[1], 4)],
            "p2": [round(p2[0], 4), round(p2[1], 4)],
            "length_mm": g.get("length_mm"),
        }
    return out


def validate_guides(raw: Any, role: str) -> dict[str, dict[str, Any]]:
    if role not in ROLE_LOCAL_AXES:
        raise ValueError("Assign a view before placing guides")
    allowed = ROLE_LOCAL_AXES[role]
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError("guides must be a mapping")
    out: dict[str, dict[str, Any]] = {}
    for axis, item in raw.items():
        key = str(axis).upper()
        if key not in allowed or not isinstance(item, Mapping):
            continue
        try:
            p1 = [float(item["p1"][0]), float(item["p1"][1])]
            p2 = [float(item["p2"][0]), float(item["p2"][1])]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ValueError(f"{key} guide endpoints are invalid") from exc
        if not all(math.isfinite(v) for v in p1 + p2):
            raise ValueError(f"{key} guide endpoints must be finite")
        li = allowed[key]
        if abs(p2[li] - p1[li]) < 0.05:
            raise ValueError(f"{key} guide is too short")
        raw_len = item.get("length_mm")
        length: float | None = None
        if raw_len not in (None, ""):
            try:
                length = float(raw_len)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{key} guide length must be a number") from exc
            if not math.isfinite(length) or length <= 0:
                raise ValueError(f"{key} guide length must be positive")
        out[key] = {"p1": p1, "p2": p2, "length_mm": length}
    return out


def reference_length(axis: str, width_mm: float, depth_mm: float, thickness_mm: float) -> float:
    if axis == "X":
        return float(width_mm)
    if axis == "Y":
        return float(depth_mm)
    return float(thickness_mm)


def compute_guide_correction(
    guides: Mapping[str, Mapping[str, Any]],
    role: str,
    *,
    width_mm: float,
    depth_mm: float,
    height_mm: float,
    thickness_mm: float,
    current: np.ndarray | None = None,
) -> np.ndarray:
    """Return an incremental axis scale/translation matrix in local plane mm.

    A guide without a measurement uses the project axis reference: X=width,
    Y=depth, Z=board thickness, aligned to the plane frame edge. A measured
    guide keeps its current midpoint and scales to the entered length. Axes
    with no guide are reset to identity.
    """
    cur = identity() if current is None else current
    if role not in ROLE_LOCAL_AXES:
        raise ValueError("Assign a view before placing guides")
    allowed = ROLE_LOCAL_AXES[role]
    c = identity()
    present: set[int] = set()
    for axis, g in guides.items():
        if axis not in allowed:
            continue
        li = allowed[axis]
        present.add(li)
        p1 = [float(g["p1"][0]), float(g["p1"][1])]
        p2 = [float(g["p2"][0]), float(g["p2"][1])]
        span = abs(p2[li] - p1[li])
        if span < 0.05:
            raise ValueError(f"{axis} guide is too short")
        length = g.get("length_mm")
        if length is not None:
            target = float(length)
            center = (p1[li] + p2[li]) * 0.5
            scale = target / span
            offset = center * (1.0 - scale)
        else:
            if axis == "Z":
                target = max(0.05, min(float(thickness_mm), float(height_mm)))
                scale = target / span
                lo = min(p1[li], p2[li])
                offset = (float(height_mm) - target) - lo * scale
            else:
                target = reference_length(axis, width_mm, depth_mm, thickness_mm)
                scale = target / span
                lo = min(p1[li], p2[li])
                offset = -lo * scale
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"{axis} guide scale is invalid")
        c[li, li] = scale
        c[li, 2] = offset
    for li in (0, 1):
        if li in present:
            continue
        s = float(cur[li, li])
        t = float(cur[li, 2])
        if abs(s) > 1e-12:
            c[li, li] = 1.0 / s
            c[li, 2] = -t / s
    return c


def _oriented_photo_dims(view: Mapping[str, Any]) -> tuple[float, float]:
    size = view.get("image_size_px") or [1, 1]
    w, h = float(size[0] or 1.0), float(size[1] or 1.0)
    if int(view.get("rotation_deg") or 0) % 180 == 90:
        w, h = h, w
    return max(1.0, w), max(1.0, h)


def plane_to_preview_norm(
    view: Mapping[str, Any],
    points_mm: Sequence[Sequence[float]],
    local_w: float,
    local_h: float,
    *,
    use_clean: bool,
) -> list[tuple[float, float]]:
    """Map local plane mm points to normalized [0,1] coordinates of the preview image."""
    pts = [list(p) for p in points_mm]
    if not pts:
        return []
    if use_clean:
        origin = view.get("llm_origin_mm") or [0.0, 0.0]
        size = view.get("llm_size_mm") or [local_w, local_h]
        ox, oy, sw, sh = float(origin[0]), float(origin[1]), float(size[0]), float(size[1])
        return [((x - ox) / max(1e-9, sw), (y - oy) / max(1e-9, sh)) for x, y in pts]
    role = str(view.get("role", ""))
    if role in ("top", "bottom"):
        board = view.get("board") or {}
        corners = board.get("corners_px") or []
        if len(corners) != 4:
            return [(0.0, 0.0)] * len(pts)
        W = float(board.get("width_mm") or local_w)
        D = float(board.get("height_mm") or local_h)
        H = image_to_board_homography(np.asarray(corners, dtype=np.float64), W, D)
        px = apply_homography(np.linalg.inv(H), pts)
        w, h = _oriented_photo_dims(view)
        return [(float(x) / w, float(y) / h) for x, y in px]
    raw = apply_affine(np.linalg.inv(view_guide_matrix(view)), pts)
    img_w, img_h = (float(v) for v in (view.get("image_px") or [1, 1]))
    rect = view.get("plane_content_rect_px") or [0.0, 0.0, img_w, img_h]
    bbox = view.get("source_bbox_px") or [0.0, 0.0, float(_oriented_photo_dims(view)[0]), float(_oriented_photo_dims(view)[1])]
    w, h = _oriented_photo_dims(view)
    ox, oy, ox2, oy2 = (float(v) for v in rect)
    cx0, cy0, cx1, cy1 = (float(v) for v in bbox)
    out: list[tuple[float, float]] = []
    for rx, ry in raw:
        px = rx / max(1e-9, local_w) * img_w
        py = ry / max(1e-9, local_h) * img_h
        sx = cx0 + (px - ox) / max(1e-9, ox2 - ox) * (cx1 - cx0)
        sy = cy0 + (py - oy) / max(1e-9, oy2 - oy) * (cy1 - cy0)
        out.append((sx / w, sy / h))
    return out


def preview_norm_to_plane(
    view: Mapping[str, Any],
    points_norm: Sequence[Sequence[float]],
    local_w: float,
    local_h: float,
    *,
    use_clean: bool,
) -> list[list[float]]:
    """Inverse of :func:`plane_to_preview_norm` for pointer input."""
    norm = [[float(p[0]), float(p[1])] for p in points_norm]
    if not norm:
        return []
    if use_clean:
        origin = view.get("llm_origin_mm") or [0.0, 0.0]
        size = view.get("llm_size_mm") or [local_w, local_h]
        ox, oy, sw, sh = float(origin[0]), float(origin[1]), float(size[0]), float(size[1])
        return [[ox + u * sw, oy + v * sh] for u, v in norm]
    role = str(view.get("role", ""))
    if role in ("top", "bottom"):
        board = view.get("board") or {}
        corners = board.get("corners_px") or []
        if len(corners) != 4:
            return [[0.0, 0.0] for _ in norm]
        W = float(board.get("width_mm") or local_w)
        D = float(board.get("height_mm") or local_h)
        H = image_to_board_homography(np.asarray(corners, dtype=np.float64), W, D)
        w, h = _oriented_photo_dims(view)
        px = [[u * w, v * h] for u, v in norm]
        return [[float(x), float(y)] for x, y in apply_homography(H, px)]
    img_w, img_h = (float(v) for v in (view.get("image_px") or [1, 1]))
    rect = view.get("plane_content_rect_px") or [0.0, 0.0, img_w, img_h]
    bbox = view.get("source_bbox_px") or [0.0, 0.0, float(_oriented_photo_dims(view)[0]), float(_oriented_photo_dims(view)[1])]
    w, h = _oriented_photo_dims(view)
    ox, oy, ox2, oy2 = (float(v) for v in rect)
    cx0, cy0, cx1, cy1 = (float(v) for v in bbox)
    raw: list[list[float]] = []
    for u, v in norm:
        sx, sy = u * w, v * h
        px = ox + (sx - cx0) / max(1e-9, cx1 - cx0) * (ox2 - ox)
        py = oy + (sy - cy0) / max(1e-9, cy1 - cy0) * (oy2 - oy)
        raw.append([px / img_w * local_w, py / img_h * local_h])
    return apply_affine(view_guide_matrix(view), raw)
