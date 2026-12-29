"""Export reconstructed geometry as SVG and DXF, and render review overlays."""

from __future__ import annotations

import re

from pathlib import Path
from typing import Any, Mapping
from xml.sax.saxutils import escape

import cv2
import ezdxf
import numpy as np

from .geometry import board_to_image, image_to_board

FMT = "{:.6f}"


def _attr(value: Any) -> str:
    return escape(str(value), {'"': "&quot;", "'": "&apos;"})


def _num(value: float) -> str:
    """Compact fixed-point number (at most 6 decimals, no trailing zeros)."""
    text = FMT.format(float(value)).rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _report_parts(source: Mapping[str, Any] | Any) -> tuple[float, float, list[dict[str, Any]]]:
    if hasattr(source, "to_report"):
        report = source.to_report()
    else:
        report = dict(source)
    board = report["board"]
    holes = list(report.get("holes", []))
    return float(board["width_mm"]), float(board["height_mm"]), holes


def _outline_points(report: Mapping[str, Any], width_mm: float, height_mm: float) -> tuple[list[tuple[float, float]], bool]:
    """Return (board-frame vertices, is_polygon) for the report outline."""
    board = report.get("board", {})
    kind = str(board.get("outline_kind", "rectangle"))
    raw = board.get("outline_mm")
    if kind == "polygon" and isinstance(raw, list) and len(raw) >= 3:
        pts: list[tuple[float, float]] = []
        for item in raw:
            try:
                pts.append((float(item[0]), float(item[1])))
            except (TypeError, ValueError, IndexError):
                return [(0.0, 0.0), (width_mm, 0.0), (width_mm, height_mm), (0.0, height_mm)], False
        if len(pts) >= 3:
            return pts, True
    return [(0.0, 0.0), (width_mm, 0.0), (width_mm, height_mm), (0.0, height_mm)], False


def export_svg(source: Mapping[str, Any] | Any, path: str | Path) -> Path:
    """Write a millimetre-unit SVG with separate BOARD_OUTLINE and HOLES layers.

    SVG coordinates use the board frame directly: origin at top-left, x right,
    y down.  The physical page is exactly W x H millimetres.
    """
    report = source.to_report() if hasattr(source, "to_report") else dict(source)
    W, H, holes = _report_parts(report)
    lines: list[str] = []
    lines.append('<?xml version="1.0" encoding="UTF-8"?>')
    lines.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" '
        f'width="{_num(W)}mm" height="{_num(H)}mm" viewBox="0 0 {_num(W)} {_num(H)}" version="1.1">'
    )
    lines.append("  <title>PCB Rebuild reconstruction</title>")
    lines.append(
        f"  <desc>Board {_num(W)} x {_num(H)} mm. Units: mm. Origin: top-left, x right, y down. "
        "Layers: BOARD_OUTLINE, HOLES. Verify before fabrication.</desc>"
    )
    outline, is_polygon = _outline_points(report, W, H)
    lines.append('  <g id="BOARD_OUTLINE" inkscape:groupmode="layer" inkscape:label="BOARD_OUTLINE" fill="none" stroke="#00a000" stroke-width="0.1">')
    if is_polygon:
        pts = " ".join(f"{_num(x)},{_num(y)}" for x, y in outline)
        lines.append(f'    <polygon id="board-outline" points="{pts}"/>')
    else:
        lines.append(f'    <rect id="board-outline" x="0" y="0" width="{_num(W)}" height="{_num(H)}"/>')
    lines.append("  </g>")
    lines.append('  <g id="HOLES" inkscape:groupmode="layer" inkscape:label="HOLES" fill="none" stroke="#d00000" stroke-width="0.1">')
    for hole in holes:
        hid = _attr(hole.get("id", "H"))
        cx = _num(hole["x_mm"])
        cy = _num(hole["y_mm"])
        r = _num(hole["diameter_mm"] / 2.0)
        lines.append(f'    <circle id="{hid}" cx="{cx}" cy="{cy}" r="{r}"><title>{hid}: D={_num(hole["diameter_mm"])} mm</title></circle>')
    lines.append("  </g>")
    lines.append("</svg>")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def export_dxf(source: Mapping[str, Any] | Any, path: str | Path, include_labels: bool = False) -> Path:
    """Write an R2010 DXF in millimetres.

    DXF uses the conventional CAD y-up frame: x = board x, y = H - board y.
    The board outline is a closed LWPOLYLINE on BOARD_OUTLINE; each hole is a
    CIRCLE on HOLES.  Geometry round-trips exactly to the board frame via
    y_board = H - y_dxf.
    """
    report = source.to_report() if hasattr(source, "to_report") else dict(source)
    W, H, holes = _report_parts(report)
    doc = ezdxf.new("R2010", setup=True)
    doc.units = ezdxf.units.MM
    doc.header["$INSUNITS"] = 4  # millimetres
    doc.header["$MEASUREMENT"] = 1  # metric
    doc.header["$LUNITS"] = 2  # decimal
    if "BOARD_OUTLINE" not in doc.layers:
        doc.layers.add("BOARD_OUTLINE", color=3)
    if "HOLES" not in doc.layers:
        doc.layers.add("HOLES", color=1)
    if include_labels and "HOLE_LABELS" not in doc.layers:
        doc.layers.add("HOLE_LABELS", color=7)

    modelspace = doc.modelspace()
    # Board-frame outline (rectangle or traced polygon) mapped to CAD y-up.
    outline_board, _is_polygon = _outline_points(report, W, H)
    outline = [(x, H - y) for x, y in outline_board]
    modelspace.add_lwpolyline(outline, close=True, dxfattribs={"layer": "BOARD_OUTLINE"})
    for hole in holes:
        x = float(hole["x_mm"])
        y = H - float(hole["y_mm"])
        r = float(hole["diameter_mm"]) / 2.0
        if r <= 0:
            continue
        modelspace.add_circle((x, y), r, dxfattribs={"layer": "HOLES"})
        if include_labels:
            modelspace.add_text(
                f'{hole.get("id", "")} D{hole["diameter_mm"]:.2f}',
                height=max(0.8, min(2.0, r * 0.7)),
                dxfattribs={"layer": "HOLE_LABELS", "insert": (x + r + 0.4, y + 0.2)},
            )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(out)
    return out


def render_rectified_preview(image_rgb: np.ndarray, rect: Any, source: Mapping[str, Any] | Any, path: str | Path) -> Path:
    """Draw hole detections on the rectified image below a clean header banner."""
    report = source.to_report() if hasattr(source, "to_report") else dict(source)
    board = report["board"]
    holes = report.get("holes", [])
    board_vis = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    H, W = board_vis.shape[:2]
    scale = max(1.0, min(W, H) / 750.0)
    thickness = max(1, int(round(2 * scale)))
    bar_h = max(38, int(round(H * 0.062)))
    vis = np.full((H + bar_h, W, 3), (32, 21, 11), dtype=np.uint8)  # dark navy header (#0b1520)
    vis[bar_h:, :, :] = board_vis
    outline_pts, is_polygon = _outline_points(report, float(board["width_mm"]), float(board["height_mm"]))
    if is_polygon:
        poly = np.asarray([[x * rect.scale_x, bar_h + y * rect.scale_y] for x, y in outline_pts], dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [poly], True, (80, 235, 80), max(1, int(round(2 * max(1.0, min(W, H) / 750.0)))), cv2.LINE_AA)
    title = f'Board {board["width_mm"]:.2f} x {board["height_mm"]:.2f} mm  |  holes detected: {len(holes)}'
    subtitle = "rectified + enhanced / mm  -  origin TL, x right, y down"
    base_scale = max(0.55, min(1.05, bar_h / 58.0))
    title_unit_w, _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 1)
    sub_scale_base = base_scale * 0.62
    sub_w_base, _ = cv2.getTextSize(subtitle, cv2.FONT_HERSHEY_SIMPLEX, sub_scale_base, 1)
    side_margin = int(16 * scale) + 12
    font_scale = base_scale
    show_subtitle = title_unit_w[0] * font_scale + sub_w_base[0] + 2 * side_margin + 24 <= W
    if not show_subtitle:
        # Fit the title alone on narrow boards and omit the secondary caption.
        font_scale = min(base_scale, max(0.42, (W - 2 * side_margin) / max(1, title_unit_w[0])))
    cv2.putText(vis, title, (side_margin, int(bar_h * 0.66)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (238, 246, 255), max(1, thickness - 1), cv2.LINE_AA)
    if show_subtitle:
        sub_scale = sub_scale_base
        (tw, _), _ = cv2.getTextSize(subtitle, cv2.FONT_HERSHEY_SIMPLEX, sub_scale, 1)
        cv2.putText(vis, subtitle, (W - tw - side_margin, int(bar_h * 0.64)), cv2.FONT_HERSHEY_SIMPLEX, sub_scale, (150, 170, 195), 1, cv2.LINE_AA)
    for hole in holes:
        cx = hole["x_mm"] * rect.scale_x
        cy = hole["y_mm"] * rect.scale_y + bar_h
        r = (hole["diameter_mm"] / 2.0) * rect.scale_x
        center = (int(round(cx)), int(round(cy)))
        cv2.circle(vis, center, int(round(r)), (0, 0, 255), thickness, cv2.LINE_AA)
        cv2.drawMarker(vis, center, (255, 0, 255), cv2.MARKER_CROSS, int(round(10 * scale)), max(1, thickness - 1), cv2.LINE_AA)
        label = f'{hole.get("id", "H")} D{hole["diameter_mm"]:.2f}'
        tx = int(cx + r + 4 * scale)
        ty = int(cy - r - 3 * scale)
        tx = min(max(4, tx), max(4, W - int(16 * scale * len(label))))
        ty = min(max(bar_h + int(14 * scale), ty), H + bar_h - 6)
        cv2.putText(vis, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48 * scale, (255, 255, 255), thickness + 2, cv2.LINE_AA)
        cv2.putText(vis, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48 * scale, (0, 0, 160), thickness, cv2.LINE_AA)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), vis)
    return out


def render_photo_preview(
    photo_rgb: np.ndarray,
    source: Mapping[str, Any] | Any,
    H_img_to_board: np.ndarray,
    path: str | Path,
) -> Path:
    """Draw the detected board outline, measurements and holes on the source photo."""
    report = source.to_report() if hasattr(source, "to_report") else dict(source)
    board = report["board"]
    H_board_to_img = np.linalg.inv(H_img_to_board)
    vis = cv2.cvtColor(photo_rgb, cv2.COLOR_RGB2BGR)
    H, W = vis.shape[:2]
    scale = max(1.0, min(W, H) / 900.0)
    thickness = max(2, int(round(2.5 * scale)))
    corners = np.asarray(board["corners_px"], dtype=np.float64)
    outline_pts, is_polygon = _outline_points(report, float(board["width_mm"]), float(board["height_mm"]))
    if is_polygon:
        poly_photo = board_to_image(outline_pts, H_img_to_board)
        pts = np.round(poly_photo).astype(np.int32).reshape(-1, 1, 2)
    else:
        pts = np.round(corners).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(vis, [pts], True, (0, 220, 0), thickness, cv2.LINE_AA)
    for i, (x, y) in enumerate(corners):
        cv2.circle(vis, (int(round(x)), int(round(y))), int(round(5 * scale)), (0, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(vis, "TL TR BR BL".split()[i], (int(x + 8 * scale), int(y - 8 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * scale, (0, 255, 255), thickness, cv2.LINE_AA)
    # Measurement endpoints are stored in photo-pixel coordinates by the pipeline.
    for m in report.get("measurements", []):
        try:
            p1 = (int(round(float(m["p1"][0]))), int(round(float(m["p1"][1]))))
            p2 = (int(round(float(m["p2"][0]))), int(round(float(m["p2"][1]))))
        except Exception:
            continue
        cv2.arrowedLine(vis, p1, p2, (255, 80, 0), thickness, cv2.LINE_AA, tipLength=0.025)
        mid = (int((p1[0] + p2[0]) / 2), int((p1[1] + p2[1]) / 2))
        label = f'{m["label"]}: {m["length_mm"]:.2f} mm'
        cv2.putText(vis, label, (mid[0] + int(6 * scale), mid[1] - int(6 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.58 * scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.putText(vis, label, (mid[0] + int(6 * scale), mid[1] - int(6 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.58 * scale, (255, 220, 120), thickness, cv2.LINE_AA)
    for hole in report.get("holes", []):
        p = board_to_image([[hole["x_mm"], hole["y_mm"]]], H_img_to_board)[0]
        cv2.circle(vis, (int(round(p[0])), int(round(p[1]))), int(round(4 * scale)), (0, 0, 255), thickness, cv2.LINE_AA)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), vis)
    return out


def render_proposal_svg(source: Mapping[str, Any] | Any, path: str | Path) -> Path:
    """Render a human-readable SVG preview of the proposed board and holes.

    Unlike ``outline.svg`` (clean CAD layers only), this preview includes a
    dark canvas, filled board, dimension annotations and visible hole labels so
    it is useful inside the review UI and when opened directly in a browser.
    Coordinates use the same top-left board-mm frame as the report/SVG export.
    """
    report = source.to_report() if hasattr(source, "to_report") else dict(source)
    W, H, holes = _report_parts(report)
    mx, top, bottom = max(6.0, W * 0.10), max(7.0, H * 0.14), max(7.0, H * 0.14)
    vb_x, vb_y = -mx, -top
    vb_w, vb_h = W + 2 * mx, H + top + bottom
    font = max(1.8, min(3.0, min(W, H) * 0.055))
    small = max(1.45, font * 0.72)
    line = max(0.12, min(W, H) * 0.0035)
    parts: list[str] = []
    parts.append('<?xml version="1.0" encoding="UTF-8"?>')
    px = 14.0  # intrinsic pixel size so browsers show a large, crisp preview
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{_num(vb_w * px)}" height="{_num(vb_h * px)}" '
        f'viewBox="{_num(vb_x)} {_num(vb_y)} {_num(vb_w)} {_num(vb_h)}" preserveAspectRatio="xMidYMid meet">'
    )
    parts.append("  <title>PCB Rebuild proposal preview</title>")
    parts.append(
        f"  <desc>Proposed board {_num(W)} x {_num(H)} mm with {len(holes)} hole(s). "
        "Human-readable preview; outline.svg is the clean CAD export.</desc>"
    )
    parts.append("  <defs>")
    parts.append('    <pattern id="grid" width="5" height="5" patternUnits="userSpaceOnUse">')
    parts.append(f'      <path d="M 5 0 L 0 0 0 5" fill="none" stroke="#17324a" stroke-width="{_num(line * 0.5)}"/>')
    parts.append("    </pattern>")
    parts.append('    <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">')
    parts.append('      <path d="M 0 0 L 10 5 L 0 10 z" fill="#7dd3fc"/>')
    parts.append("    </marker>")
    parts.append("  </defs>")
    parts.append(f'  <rect x="{_num(vb_x)}" y="{_num(vb_y)}" width="{_num(vb_w)}" height="{_num(vb_h)}" fill="#07101c"/>')
    board_meta = report.get("board", {})
    outline_pts, is_polygon = _outline_points(report, W, H)
    parts.append(f'  <rect x="0" y="0" width="{_num(W)}" height="{_num(H)}" fill="url(#grid)"/>')
    if is_polygon:
        pts = " ".join(f"{_num(x)},{_num(y)}" for x, y in outline_pts)
        parts.append(
            f'  <polygon id="proposed-board" points="{pts}" fill="#0f3b2e" fill-opacity="0.84" '
            f'stroke="#4ade80" stroke-width="{_num(line * 3.2)}" stroke-linejoin="round"/>'
        )
    else:
        parts.append(
            f'  <rect id="proposed-board" x="0" y="0" width="{_num(W)}" height="{_num(H)}" '
            f'fill="#0f3b2e" fill-opacity="0.80" stroke="#4ade80" stroke-width="{_num(line * 3.2)}"/>'
        )
    # Dimension line: width below the board.
    dim_y = H + bottom * 0.42
    x0, x1 = 0.0, W
    parts.append(f'  <g stroke="#7dd3fc" stroke-width="{_num(line * 1.4)}" fill="none">')
    parts.append(f'    <line x1="{_num(x0)}" y1="{_num(H)}" x2="{_num(x0)}" y2="{_num(dim_y + 1.8)}"/>')
    parts.append(f'    <line x1="{_num(x1)}" y1="{_num(H)}" x2="{_num(x1)}" y2="{_num(dim_y + 1.8)}"/>')
    parts.append(
        f'    <line x1="{_num(x0)}" y1="{_num(dim_y)}" x2="{_num(x1)}" y2="{_num(dim_y)}" '
        f'marker-start="url(#arrow)" marker-end="url(#arrow)"/>'
    )
    parts.append("  </g>")
    parts.append(
        f'  <text x="{_num(W / 2)}" y="{_num(dim_y - small * 0.6)}" fill="#bae6fd" font-size="{_num(small)}" '
        f'font-family="system-ui, sans-serif" font-weight="600" text-anchor="middle">width {_num(W)} mm</text>'
    )
    # Dimension line: height left of the board.
    dim_x = -mx * 0.48
    parts.append(f'  <g stroke="#7dd3fc" stroke-width="{_num(line * 1.4)}" fill="none">')
    parts.append(f'    <line x1="0" y1="0" x2="{_num(dim_x - 1.8)}" y2="0"/>')
    parts.append(f'    <line x1="0" y1="{_num(H)}" x2="{_num(dim_x - 1.8)}" y2="{_num(H)}"/>')
    parts.append(
        f'    <line x1="{_num(dim_x)}" y1="0" x2="{_num(dim_x)}" y2="{_num(H)}" '
        f'marker-start="url(#arrow)" marker-end="url(#arrow)"/>'
    )
    parts.append("  </g>")
    parts.append(
        f'  <text x="{_num(dim_x - small * 0.55)}" y="{_num(H / 2)}" fill="#bae6fd" font-size="{_num(small)}" '
        f'font-family="system-ui, sans-serif" font-weight="600" text-anchor="middle" '
        f'transform="rotate(-90 {_num(dim_x - small * 0.55)} {_num(H / 2)})">height {_num(H)} mm</text>'
    )
    # Holes with labels.
    for hole in holes:
        cx, cy = float(hole["x_mm"]), float(hole["y_mm"])
        d = float(hole["diameter_mm"])
        r = d / 2.0
        hid = _attr(hole.get("id", "H"))
        parts.append(f'  <g id="hole-{hid}">')
        parts.append(
            f'    <circle cx="{_num(cx)}" cy="{_num(cy)}" r="{_num(r)}" fill="#07101c" fill-opacity="0.90" '
            f'stroke="#fb7185" stroke-width="{_num(line * 2.6)}"/>'
        )
        parts.append(
            f'    <line x1="{_num(cx - r * 0.45)}" y1="{_num(cy)}" x2="{_num(cx + r * 0.45)}" y2="{_num(cy)}" '
            f'stroke="#fecdd3" stroke-width="{_num(line * 1.2)}"/>'
        )
        parts.append(
            f'    <line x1="{_num(cx)}" y1="{_num(cy - r * 0.45)}" x2="{_num(cx)}" y2="{_num(cy + r * 0.45)}" '
            f'stroke="#fecdd3" stroke-width="{_num(line * 1.2)}"/>'
        )
        label = f"{hid}  Ø{d:.2f}"
        # Offset label to the right unless it would leave the preview margin.
        lx = cx + r + font * 0.45
        anchor = "start"
        if lx + len(label) * small * 0.58 > W + mx * 0.7:
            lx = cx - r - font * 0.45
            anchor = "end"
        ly = max(font, min(H - font * 0.3, cy - r - font * 0.30))
        parts.append(
            f'    <text x="{_num(lx)}" y="{_num(ly)}" fill="#ffe4e6" font-size="{_num(small)}" '
            f'font-family="system-ui, sans-serif" font-weight="700" text-anchor="{anchor}">{escape(label)}</text>'
        )
        parts.append("  </g>")
    # Header / footer text.
    shape_tag = ""
    if is_polygon:
        ratio = float(board_meta.get("outline_area_ratio") or 0.0) * 100.0
        shape_tag = f"traced real shape · {len(outline_pts)} points · {ratio:.1f}% of rectangle"
    else:
        shape_tag = "rectangular envelope"
    title_y = -top * 0.62
    parts.append(
        f'  <text x="0" y="{_num(title_y)}" fill="#e8f0fb" font-size="{_num(font)}" '
        f'font-family="system-ui, sans-serif" font-weight="700">Proposed PCB · {_num(W)} × {_num(H)} mm · {len(holes)} hole(s)</text>'
    )
    parts.append(
        f'  <text x="0" y="{_num(title_y + font * 1.18)}" fill="#8fdfc0" font-size="{_num(small * 0.92)}" '
        f'font-family="system-ui, sans-serif" font-weight="600">{escape(shape_tag)}</text>'
    )
    parts.append(
        f'  <text x="0" y="{_num(vb_y + vb_h - 1.4)}" fill="#7f95b0" font-size="{_num(small * 0.82)}" '
        f'font-family="system-ui, sans-serif">Preview only — verify before fabrication · CAD: outline.svg / board.dxf</text>'
    )
    parts.append("</svg>")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return out


def _triangulate_simple_polygon(points: list[tuple[float, float]]) -> list[tuple[int, int, int]]:
    """Ear-clipping triangulation of a simple 2D polygon (CCW/CW tolerant)."""
    n = len(points)
    if n < 3:
        return []
    pts = list(points)
    area = 0.5 * sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n))
    order = list(range(n))
    if area < 0:
        order.reverse()

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def inside_tri(p, a, b, c):
        d1, d2, d3 = cross(a, b, p), cross(b, c, p), cross(c, a, p)
        return d1 >= -1e-12 and d2 >= -1e-12 and d3 >= -1e-12

    tris: list[tuple[int, int, int]] = []
    guard = 0
    while len(order) > 3 and guard < n * n:
        guard += 1
        clipped = False
        m = len(order)
        for i in range(m):
            ia, ib, ic = order[(i - 1) % m], order[i], order[(i + 1) % m]
            a, b, c = pts[ia], pts[ib], pts[ic]
            if cross(a, b, c) <= 1e-12:
                continue
            if any(inside_tri(pts[j], a, b, c) for j in order if j not in (ia, ib, ic)):
                continue
            tris.append((ia, ib, ic))
            order.pop(i)
            clipped = True
            break
        if not clipped:
            break
    if len(order) == 3:
        tris.append((order[0], order[1], order[2]))
    return tris


def export_obj(source: Mapping[str, Any] | Any, path: str | Path) -> Path:
    """Write a lightweight OBJ enclosure model (PCB slab + holes + part planes).

    Coordinates are millimetres with CAD-style Z up: X = board x, Y = board
    height - board y (so the board top-left is at X=0, Y=H), Z = 0 at the PCB
    top surface.  The PCB is an extruded outline from Z=-thickness to Z=0,
    holes are hollow cylinders for reference, and each detected/edited plane is
    an extruded box from z_mm to z_mm+height_mm.  Units are recorded in the
    header because OBJ has no unit field.
    """
    report = source.to_report() if hasattr(source, "to_report") else dict(source)
    W, H, holes = _report_parts(report)
    thickness = float(report.get("board_thickness_mm", 1.6) or 1.6)
    outline, _is_poly = _outline_points(report, W, H)
    planes = [p for p in (report.get("planes") or []) if isinstance(p, dict)]

    def cad(pt: tuple[float, float], z: float) -> tuple[float, float, float]:
        return (float(pt[0]), H - float(pt[1]), float(z))

    lines: list[str] = []
    lines.append("# PCB Rebuild enclosure model")
    lines.append(f"# units: mm; X right, Y up (CAD), Z up; board {_num(W)} x {_num(H)} mm; PCB thickness {_num(thickness)} mm")
    verts: list[tuple[float, float, float]] = []

    def add_vert(v: tuple[float, float, float]) -> int:
        verts.append(v)
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
        return len(verts)

    # PCB prism: top/bottom faces + side walls.
    top_ids = [add_vert(cad(p, 0.0)) for p in outline]
    bottom_ids = [add_vert(cad(p, -thickness)) for p in outline]
    tris = _triangulate_simple_polygon([(float(x), float(y)) for x, y in outline])
    lines.append("g PCB")
    for ia, ib, ic in tris:
        lines.append(f"f {top_ids[ia]} {top_ids[ib]} {top_ids[ic]}")
        lines.append(f"f {bottom_ids[ia]} {bottom_ids[ic]} {bottom_ids[ib]}")
    n = len(outline)
    for i in range(n):
        j = (i + 1) % n
        lines.append(f"f {top_ids[i]} {bottom_ids[i]} {bottom_ids[j]} {top_ids[j]}")

    # Hollow reference cylinders for holes (do not boolean-cut the board mesh).
    if holes:
        lines.append("g HOLES")
        seg = 20
        for hole in holes:
            cx, cy = float(hole["x_mm"]), float(hole["y_mm"])
            r = float(hole["diameter_mm"]) / 2.0
            if r <= 0:
                continue
            ring_top = [add_vert(cad((cx + r * np.cos(2 * np.pi * k / seg), cy + r * np.sin(2 * np.pi * k / seg)), 0.0)) for k in range(seg)]
            ring_bot = [add_vert(cad((cx + r * np.cos(2 * np.pi * k / seg), cy + r * np.sin(2 * np.pi * k / seg)), -thickness)) for k in range(seg)]
            for k in range(seg):
                j = (k + 1) % seg
                lines.append(f"f {ring_top[k]} {ring_bot[k]} {ring_bot[j]} {ring_top[j]}")

    # Part plane boxes.
    for plane in planes:
        try:
            x, y = float(plane["x_mm"]), float(plane["y_mm"])
            w, h = float(plane["w_mm"]), float(plane["h_mm"])
            z0 = float(plane.get("z_mm", 0.0))
            height = float(plane.get("height_mm", 0.0))
        except (TypeError, ValueError, KeyError):
            continue
        if w <= 0 or h <= 0 or height <= 0:
            continue
        z1 = z0 + height
        corners = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
        pid = str(plane.get("id", "P"))
        label = str(plane.get("label", pid)).replace("\r", " ").replace("\n", " ")[:40]
        safe_pid = re.sub(r"[^A-Za-z0-9_.-]+", "_", pid) or "P"
        lines.append(f"g PART_{safe_pid}")
        lines.append(f"# {label} kind={plane.get('kind', 'component')} z={z0:.2f} height={height:.2f} mm")
        b = [add_vert(cad(p, z0)) for p in corners]
        t = [add_vert(cad(p, z1)) for p in corners]
        lines.append(f"f {t[0]} {t[1]} {t[2]} {t[3]}")
        lines.append(f"f {b[3]} {b[2]} {b[1]} {b[0]}")
        for i in range(4):
            j = (i + 1) % 4
            lines.append(f"f {b[i]} {b[j]} {t[j]} {t[i]}")

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
