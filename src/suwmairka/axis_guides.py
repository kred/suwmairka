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
    board_top_z_mm: float = 0.0,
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
                # Side planes use y=H-z: the board top line is y = H - board_top_z
                # and the PCB slab extends downward from it (outside the wall
                # frame, visible in the padded canvas).
                z_ref = max(0.0, min(float(height_mm), float(board_top_z_mm)))
                board_top_y = float(height_mm) - z_ref
                offset = board_top_y - lo * scale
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


def _plan_point_to_top(point: Sequence[float], role: str, mode: str, width_mm: float, depth_mm: float, top_exists: bool) -> list[float]:
    """Map a plan-view local point to the top physical frame (and back; all modes are involutions)."""
    x, y = float(point[0]), float(point[1])
    if role == "bottom" and top_exists:
        if mode == "flipx":
            x = width_mm - x
        elif mode == "flipy":
            y = depth_mm - y
        elif mode == "rot180":
            x, y = width_mm - x, depth_mm - y
    return [x, y]


def _view_center(view: Mapping[str, Any], role: str, width_mm: float, depth_mm: float, height_mm: float) -> tuple[float, float]:
    if role in ("top", "bottom"):
        w, h = float(width_mm), float(depth_mm)
    elif role in ("front", "back"):
        w, h = float(width_mm), float(height_mm)
    else:
        w, h = float(depth_mm), float(height_mm)
    outline = view.get("outline_mm") or []
    if len(outline) >= 3:
        try:
            pts = np.asarray(outline, dtype=np.float64).reshape(-1, 2)
            return (
                float((pts[:, 0].min() + pts[:, 0].max()) * 0.5),
                float((pts[:, 1].min() + pts[:, 1].max()) * 0.5),
            )
        except (TypeError, ValueError):
            pass
    return w * 0.5, h * 0.5


def _guide_axis_to_global(
    axis: str, role: str, value: float, point: Sequence[float], *,
    width_mm: float, depth_mm: float, plan_mode: str, top_exists: bool,
    wall_u_flipped: bool = False,
) -> float:
    if axis == "X":
        if role == "top":
            return value
        if role == "bottom":
            return _plan_point_to_top(point, role, plan_mode, width_mm, depth_mm, top_exists)[0] if top_exists else value
        if role == "front":
            return value if wall_u_flipped else width_mm - value
        if role == "back":
            return width_mm - value if wall_u_flipped else value
    elif axis == "Y":
        if role == "top":
            return value
        if role == "bottom":
            return _plan_point_to_top(point, role, plan_mode, width_mm, depth_mm, top_exists)[1] if top_exists else value
        if role == "right":
            return value if wall_u_flipped else depth_mm - value
        if role == "left":
            return depth_mm - value if wall_u_flipped else value
    elif axis == "Z":
        return value
    raise ValueError(f"Guide axis {axis} is not visible in role {role}")


def _global_axis_to_guide(
    axis: str, role: str, value: float, *,
    width_mm: float, depth_mm: float, plan_mode: str, top_exists: bool,
    wall_u_flipped: bool = False,
) -> float:
    if axis == "X":
        if role == "top":
            return value
        if role == "bottom":
            return width_mm - value if (top_exists and plan_mode in ("flipx", "rot180")) else value
        if role == "front":
            return value if wall_u_flipped else width_mm - value
        if role == "back":
            return width_mm - value if wall_u_flipped else value
    elif axis == "Y":
        if role == "top":
            return value
        if role == "bottom":
            return depth_mm - value if (top_exists and plan_mode in ("flipy", "rot180")) else value
        if role == "right":
            return value if wall_u_flipped else depth_mm - value
        if role == "left":
            return depth_mm - value if wall_u_flipped else value
    elif axis == "Z":
        return value
    raise ValueError(f"Guide axis {axis} is not visible in role {role}")


def _diag_inverse(matrix: np.ndarray, point: Sequence[float]) -> list[float]:
    sx = float(matrix[0, 0]) if abs(float(matrix[0, 0])) > 1e-9 else 1.0
    sy = float(matrix[1, 1]) if abs(float(matrix[1, 1])) > 1e-9 else 1.0
    return [
        (float(point[0]) - float(matrix[0, 2])) / sx,
        (float(point[1]) - float(matrix[1, 2])) / sy,
    ]


def _diag_forward_axis(matrix: np.ndarray, axis_index: int, value: float) -> float:
    scale = float(matrix[axis_index, axis_index]) if abs(float(matrix[axis_index, axis_index])) > 1e-9 else 1.0
    return scale * float(value) + float(matrix[axis_index, 2])


def project_guide(
    source_view: Mapping[str, Any],
    source_role: str,
    target_view: Mapping[str, Any],
    target_role: str,
    axis: str,
    guide: Mapping[str, Any],
    *,
    width_mm: float,
    depth_mm: float,
    height_mm: float,
    plan_mode: str = "flipx",
    top_exists: bool = True,
) -> dict[str, Any]:
    """Project a guide to another view, seeded from the calculated geometry.

    Guide endpoints are stored in each view's *calibrated* local coordinates.
    Raw rectified plane frames share the nominal physical frame, so projection
    maps calibrated source -> raw source -> physical/raw target -> calibrated
    target.  This preserves the target's existing guide transform and keeps
    shared physical lengths consistent across calibrated top/bottom/side views.
    """
    axis = str(axis).upper()
    if source_role not in ROLE_LOCAL_AXES or target_role not in ROLE_LOCAL_AXES:
        raise ValueError("Assign roles before sharing guides")
    if axis not in ROLE_LOCAL_AXES[source_role] or axis not in ROLE_LOCAL_AXES[target_role]:
        raise ValueError(f"{axis} guide is not available in both views")
    T_src = view_guide_matrix(source_view)
    T_tgt = view_guide_matrix(target_view)
    p1 = [float(guide["p1"][0]), float(guide["p1"][1])]
    p2 = [float(guide["p2"][0]), float(guide["p2"][1])]
    if source_role in ("top", "bottom") and target_role in ("top", "bottom"):
        r1 = _diag_inverse(T_src, p1)
        r2 = _diag_inverse(T_src, p2)
        top1 = _plan_point_to_top(r1, source_role, plan_mode, width_mm, depth_mm, top_exists)
        top2 = _plan_point_to_top(r2, source_role, plan_mode, width_mm, depth_mm, top_exists)
        out1 = _plan_point_to_top(top1, target_role, plan_mode, width_mm, depth_mm, top_exists)
        out2 = _plan_point_to_top(top2, target_role, plan_mode, width_mm, depth_mm, top_exists)
        q1 = [
            _diag_forward_axis(T_tgt, 0, out1[0]),
            _diag_forward_axis(T_tgt, 1, out1[1]),
        ]
        q2 = [
            _diag_forward_axis(T_tgt, 0, out2[0]),
            _diag_forward_axis(T_tgt, 1, out2[1]),
        ]
        return {
            "p1": [round(q1[0], 4), round(q1[1], 4)],
            "p2": [round(q2[0], 4), round(q2[1], 4)],
            "length_mm": guide.get("length_mm"),
        }
    si = ROLE_LOCAL_AXES[source_role][axis]
    ti = ROLE_LOCAL_AXES[target_role][axis]
    r1 = _diag_inverse(T_src, p1)
    r2 = _diag_inverse(T_src, p2)
    src_flipped = bool(source_view.get("wall_u_flipped", False))
    tgt_flipped = bool(target_view.get("wall_u_flipped", False))
    g1 = _guide_axis_to_global(
        axis, source_role, r1[si], r1,
        width_mm=width_mm, depth_mm=depth_mm, plan_mode=plan_mode, top_exists=top_exists,
        wall_u_flipped=src_flipped,
    )
    g2 = _guide_axis_to_global(
        axis, source_role, r2[si], r2,
        width_mm=width_mm, depth_mm=depth_mm, plan_mode=plan_mode, top_exists=top_exists,
        wall_u_flipped=src_flipped,
    )
    cx, cy = _view_center(target_view, target_role, width_mm, depth_mm, height_mm)
    out1 = [cx, cy]
    out2 = [cx, cy]
    out1[ti] = _diag_forward_axis(
        T_tgt, ti,
        _global_axis_to_guide(
            axis, target_role, g1,
            width_mm=width_mm, depth_mm=depth_mm, plan_mode=plan_mode, top_exists=top_exists,
            wall_u_flipped=tgt_flipped,
        ),
    )
    out2[ti] = _diag_forward_axis(
        T_tgt, ti,
        _global_axis_to_guide(
            axis, target_role, g2,
            width_mm=width_mm, depth_mm=depth_mm, plan_mode=plan_mode, top_exists=top_exists,
            wall_u_flipped=tgt_flipped,
        ),
    )
    return {
        "p1": [round(out1[0], 4), round(out1[1], 4)],
        "p2": [round(out2[0], 4), round(out2[1], 4)],
        "length_mm": guide.get("length_mm"),
    }


def side_content_rect(view: Mapping[str, Any]) -> tuple[float, float, float, float]:
    """Pixel rectangle occupied by the side crop inside the plane image."""
    img_w, img_h = (float(v) for v in (view.get("image_px") or [1, 1]))
    raw = view.get("plane_content_rect_px")
    if isinstance(raw, (list, tuple)) and len(raw) == 4:
        try:
            rect = tuple(float(v) for v in raw)
            if rect[2] - rect[0] > 1.0 and rect[3] - rect[1] > 1.0:
                return rect  # type: ignore[return-value]
        except (TypeError, ValueError):
            pass
    bbox = view.get("source_bbox_px") or []
    try:
        cw = float(bbox[2]) - float(bbox[0])
        ch = float(bbox[3]) - float(bbox[1])
        if cw > 1.0 and ch > 1.0 and img_w > 1.0 and img_h > 1.0:
            fit = min(img_w / cw, img_h / ch)
            draw_w = max(1, min(int(img_w), int(round(cw * fit))))
            draw_h = max(1, min(int(img_h), int(round(ch * fit))))
            offset_x = (int(img_w) - draw_w) // 2
            offset_y = int(img_h) - draw_h
            return float(offset_x), float(offset_y), float(offset_x + draw_w), float(offset_y + draw_h)
    except (TypeError, ValueError, IndexError):
        pass
    return 0.0, 0.0, img_w, img_h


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
        origin = view.get("llm_origin_mm") or view.get("padded_origin_mm") or [0.0, 0.0]
        size = view.get("llm_size_mm") or view.get("padded_size_mm") or [local_w, local_h]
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
    rect = side_content_rect(view)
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
        origin = view.get("llm_origin_mm") or view.get("padded_origin_mm") or [0.0, 0.0]
        size = view.get("llm_size_mm") or view.get("padded_size_mm") or [local_w, local_h]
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
    rect = side_content_rect(view)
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
