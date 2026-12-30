"""Qt QPainter previews for enclosure review.

* ``Plane3DWidget``: 3D assembly preview drawing the PCB slab at its measured
  thickness, component boxes above/below it (including parts whose explicit
  world-Z bounds straddle the PCB), colors, labels, mounting holes and
  connector overhangs.
* ``ValidationView2D``: overlay preview drawing the rectified/cleaned photo
  under the outline polygon, part/connector boxes, labels and holes.
"""

from __future__ import annotations

import math
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from ..mesh3d import part_z_range
from .theme import LINE, MUTED, TEXT


def enclosure_z_bounds(
    parts: list[dict[str, Any]], top_z: float, bot_z: float, height_mm: float,
) -> tuple[float, float]:
    """Vertical enclosure box span: floor shifts down when the PCB slab or
    any part extends below z=0; ceiling stays at the configured height_mm
    (or the highest part Z, whichever is greater)."""
    zs = [float(top_z), float(bot_z)]
    for part in parts or []:
        if isinstance(part, dict):
            z0, z1 = part_z_range(part, float(top_z), float(bot_z))
            zs.extend([z0, z1])
    floor = min(0.0, min(zs))
    ceiling = max(float(height_mm or 0.0), max(zs))
    return floor, max(ceiling, floor + 0.1)


class Plane3DWidget(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.width_mm = 0.0
        self.height_mm = 0.0
        self.thickness_mm = 1.6
        self.project_scene: dict[str, Any] | None = None
        self.yaw_deg = -34.0
        self.elev_deg = 38.0
        self.zoom = 1.0
        self.show_enclosure = False
        self._last_pos: QPointF | None = None
        self.setMinimumHeight(250)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(self.sizePolicy().horizontalPolicy().Expanding, self.sizePolicy().verticalPolicy().Expanding)

    # -- scene input ---------------------------------------------------------
    def set_project_scene(self, data: dict[str, Any] | None) -> None:
        self.project_scene = dict(data) if data else None
        if data:
            self.width_mm = float(data.get("width_mm", 55.0) or 55.0)
            self.height_mm = float(data.get("depth_mm", 18.0) or 18.0)
            self.thickness_mm = max(0.2, float(data.get("board_thickness_mm", 1.6) or 1.6))
        self.update()

    def reset_view(self) -> None:
        self.yaw_deg = -34.0
        self.elev_deg = 38.0
        self.zoom = 1.0
        self.update()

    def set_view_preset(self, name: str) -> None:
        key = str(name).lower()
        if key == "top":
            self.yaw_deg, self.elev_deg = 0.0, 88.0
        elif key == "bottom":
            self.yaw_deg, self.elev_deg = 0.0, -88.0
        elif key == "front":
            self.yaw_deg, self.elev_deg = 0.0, 8.0
        else:
            self.yaw_deg, self.elev_deg = -34.0, 38.0
        self.zoom = 1.0
        self.update()

    # -- projection helpers --------------------------------------------------
    def _project_raw(self, x: float, y: float, z: float, cx: float, cy: float) -> tuple[float, float, float]:
        yaw = math.radians(self.yaw_deg)
        elev = math.radians(self.elev_deg)
        xr = (x - cx) * math.cos(yaw) - (y - cy) * math.sin(yaw)
        yr = (x - cx) * math.sin(yaw) + (y - cy) * math.cos(yaw)
        sx = xr
        sy = yr * math.sin(elev) - z * math.cos(elev)
        depth = yr * math.cos(elev) + z * math.sin(elev)
        return sx, sy, depth

    def _project(self, x: float, y: float, z: float, origin: QPointF, scale: float) -> tuple[QPointF, float]:
        cx, cy = self.width_mm / 2.0, self.height_mm / 2.0
        sx, sy, depth = self._project_raw(x, y, z, cx, cy)
        return QPointF(origin.x() + sx * scale, origin.y() + sy * scale), depth

    def _project_fit(self) -> tuple[float, QPointF]:
        """Fit the full assembly (including connector overhangs) in the viewport."""
        data = self.project_scene or {}
        W = float(data.get("width_mm", self.width_mm) or self.width_mm)
        D = float(data.get("depth_mm", self.height_mm) or self.height_mm)
        top_z = float(data.get("board_top_z_mm", 0.0) or 0.0)
        thick = max(0.2, float(data.get("board_thickness_mm", self.thickness_mm) or self.thickness_mm))
        H_fit = float(data.get("height_mm", 12.0) or 12.0)
        xs = [0.0, W]
        ys = [0.0, D]
        zs = [top_z - thick, top_z]
        if self.show_enclosure:
            ez0, ez1 = enclosure_z_bounds(data.get("parts") or [], top_z, top_z - thick, H_fit)
            zs.extend([ez0, ez1])
        for p in data.get("parts") or []:
            try:
                x, y = float(p.get("x_mm", 0.0)), float(p.get("y_mm", 0.0))
                w, h = float(p.get("w_mm", 0.0)), float(p.get("h_mm", 0.0))
            except (TypeError, ValueError):
                continue
            xs.extend([x, x + w])
            ys.extend([y, y + h])
            z0, z1 = part_z_range(p, top_z, top_z - thick)
            zs.extend([z0, z1])
        cx, cy = W / 2.0, D / 2.0
        pts = []
        for x in (min(xs), max(xs)):
            for y in (min(ys), max(ys)):
                for z in (min(zs), max(zs)):
                    sx, sy, _d = self._project_raw(x, y, z, cx, cy)
                    pts.append((sx, sy))
        min_x = min(p[0] for p in pts)
        max_x = max(p[0] for p in pts)
        min_y = min(p[1] for p in pts)
        max_y = max(p[1] for p in pts)
        span_x = max(1e-3, max_x - min_x)
        span_y = max(1e-3, max_y - min_y)
        avail_w = max(60.0, self.width() - 52.0)
        avail_h = max(60.0, self.height() - 86.0)
        scale = max(0.5, min(avail_w / span_x, avail_h / span_y)) * self.zoom
        # center projected bounds in the canvas below the header / above footer
        area_cx = self.width() / 2.0
        area_cy = 30.0 + (self.height() - 54.0) / 2.0
        origin = QPointF(
            area_cx - (min_x + max_x) / 2.0 * scale,
            area_cy - (min_y + max_y) / 2.0 * scale,
        )
        return scale, origin

    # -- painting ------------------------------------------------------------
    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), QColor("#07101c"))
        if self.width_mm <= 0 or self.height_mm <= 0:
            p.setPen(QColor(MUTED))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Nothing to preview yet")
            p.end()
            return
        if self.project_scene:
            self._paint_project(p)
        else:
            p.setPen(QColor(MUTED))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Nothing to preview yet")
        p.end()

    def _paint_project(self, p: QPainter) -> None:
        data = self.project_scene or {}
        W = float(data.get("width_mm", 55.0) or 55.0)
        D = float(data.get("depth_mm", 18.0) or 18.0)
        H = float(data.get("height_mm", 12.0) or 12.0)
        top_z = float(data.get("board_top_z_mm", 0.0) or 0.0)
        thick = max(0.2, float(data.get("board_thickness_mm", self.thickness_mm) or self.thickness_mm))
        bot_z = top_z - thick
        scale, origin = self._project_fit()
        outline = [[float(pt[0]), float(pt[1])] for pt in (data.get("outline_mm") or []) if len(pt) >= 2]
        if len(outline) < 3:
            outline = [[0.0, 0.0], [W, 0.0], [W, D], [0.0, D]]
        parts = [pt for pt in (data.get("parts") or []) if isinstance(pt, dict)]
        holes = [h for h in (data.get("holes") or []) if isinstance(h, dict)]
        above = math.sin(math.radians(self.elev_deg)) >= 0.0

        def proj(x: float, y: float, z: float) -> QPointF:
            return self._project(x, y, z, origin, scale)[0]

        def proj_depth(x: float, y: float, z: float) -> float:
            return self._project(x, y, z, origin, scale)[1]

        def shade(color: QColor, factor: float) -> QColor:
            return QColor(
                max(0, min(255, int(color.red() * factor))),
                max(0, min(255, int(color.green() * factor))),
                max(0, min(255, int(color.blue() * factor))),
                color.alpha(),
            )

        # 1. Side of the PCB that is behind the slab from the current camera.
        back_side = "bottom" if above else "top"
        front_side = "top" if above else "bottom"
        self._paint_parts_group(p, parts, back_side, prox=proj, top_z=top_z, bot_z=bot_z, depth_fn=proj_depth, shade=shade, labels=False, front_pass=False)

        # 2. PCB slab (bottom face, sorted edge sides, top face) - true thickness.
        bot_poly = QPolygonF([proj(x, y, bot_z) for x, y in outline])
        top_poly = QPolygonF([proj(x, y, top_z) for x, y in outline])
        p.save()
        p.setPen(QPen(QColor("#0f3b2d"), 1.0))
        p.setBrush(QColor("#0b2a20"))
        p.drawPolygon(bot_poly)
        sides = []
        n = len(outline)
        for i in range(n):
            j = (i + 1) % n
            mx = (outline[i][0] + outline[j][0]) / 2.0
            my = (outline[i][1] + outline[j][1]) / 2.0
            sides.append((proj_depth(mx, my, (top_z + bot_z) / 2.0), i, j))
        for _depth, i, j in sorted(sides):
            quad = QPolygonF([
                proj(outline[i][0], outline[i][1], top_z),
                proj(outline[j][0], outline[j][1], top_z),
                proj(outline[j][0], outline[j][1], bot_z),
                proj(outline[i][0], outline[i][1], bot_z),
            ])
            p.setBrush(QColor("#155e43"))
            p.setPen(QPen(QColor("#0c3a2a"), 1.0))
            p.drawPolygon(quad)
        # Active surface (top when viewed from above, bottom when from below)
        p.setBrush(QColor("#1f7a52") if above else QColor("#176347"))
        p.setPen(QPen(QColor("#86efac"), 1.6))
        p.drawPolygon(top_poly if above else bot_poly)
        p.restore()

        # 3. Holes through the active PCB surface.
        surface_z = top_z if above else bot_z
        p.save()
        for hole in holes:
            try:
                cx, cy, dia = float(hole["x_mm"]), float(hole["y_mm"]), float(hole["diameter_mm"])
            except (KeyError, TypeError, ValueError):
                continue
            if dia <= 0:
                continue
            ring = [proj(cx + dia / 2.0 * math.cos(2 * math.pi * k / 28), cy + dia / 2.0 * math.sin(2 * math.pi * k / 28), surface_z) for k in range(28)]
            p.setPen(QPen(QColor("#fca5a5"), 1.5))
            p.setBrush(QColor("#120910"))
            p.drawPolygon(QPolygonF(ring))
            inner = [proj(cx + dia * 0.32 * math.cos(2 * math.pi * k / 20), cy + dia * 0.32 * math.sin(2 * math.pi * k / 20), surface_z) for k in range(20)]
            p.setPen(QPen(QColor("#7f1d1d"), 1.0))
            p.setBrush(QColor("#1b0d12"))
            p.drawPolygon(QPolygonF(inner))
        p.restore()

        # 4. Optional enclosure wireframe for orientation reference.
        if self.show_enclosure:
            p.save()
            pen = QPen(QColor(56, 189, 248, 110), 1.2, Qt.PenStyle.DashLine)
            pen.setDashPattern([5.0, 4.0])
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            zs = enclosure_z_bounds(parts, top_z, bot_z, H)
            for z in zs:
                pts = [proj(0, 0, z), proj(W, 0, z), proj(W, D, z), proj(0, D, z)]
                for i in range(4):
                    p.drawLine(pts[i], pts[(i + 1) % 4])
            for x, y in ((0, 0), (W, 0), (W, D), (0, D)):
                p.drawLine(proj(x, y, zs[0]), proj(x, y, zs[1]))
            p.restore()

        # 5. Active-side parts (all detected top/bottom features, extruded).
        self._paint_parts_group(p, parts, front_side, prox=proj, top_z=top_z, bot_z=bot_z, depth_fn=proj_depth, shade=shade, labels=True, front_pass=True)

        # 6. Axis triad rotates with the camera.
        ox, oy = 30.0, self.height() - 30.0
        p.save()
        labels = (("X", W * 0.14, 0.0, 0.0, "#f87171"), ("Y", 0.0, D * 0.22, 0.0, "#4ade80"), ("Z", 0.0, 0.0, max(3.0, thick * 2.0), "#60a5fa"))
        for name, ax, ay, az, color in labels:
            _sx, _sy, _d = self._project_raw(ax, ay, az, 0.0, 0.0)
            # Normalize direction to a fixed screen length (~22 px).
            length = math.hypot(_sx, _sy) or 1.0
            dx, dy = _sx / length * 22.0, _sy / length * 22.0
            p.setPen(QPen(QColor(color), 1.8))
            p.drawLine(QPointF(ox, oy), QPointF(ox + dx, oy + dy))
            p.drawText(QPointF(ox + dx * 1.22 - 3, oy + dy * 1.22 + 4), name)
        p.restore()

        # 7. Header / footer / legend.
        top_parts = sum(1 for pt in parts if part_z_range(pt, top_z, bot_z)[1] > top_z + 0.02)
        bot_parts = sum(1 for pt in parts if part_z_range(pt, top_z, bot_z)[0] < bot_z - 0.02)
        connectors = sum(1 for pt in parts if str(pt.get("kind", "")) == "connector")
        p.setPen(QColor("#bae6fd"))
        font = QFont(p.font())
        font.setPixelSize(11)
        font.setBold(True)
        p.setFont(font)
        p.drawText(QPointF(12, 18), f"PCB {thick:g} mm · {top_parts} top / {bot_parts} bottom parts · {connectors} connectors · {len(holes)} holes")
        font.setPixelSize(9)
        font.setBold(False)
        p.setFont(font)
        p.setPen(QColor(MUTED))
        p.drawText(QPointF(12, 32), f"Board {W:g} × {D:g} mm · enclosure height {H:g} mm · {'top' if above else 'bottom'} view")
        p.drawText(QRectF(8, self.height() - 18, self.width() - 16, 14),
                   Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                   "Drag to rotate · scroll to zoom · double-click to reset")

    def _paint_parts_group(
        self,
        p: QPainter,
        parts: list[dict[str, Any]],
        side: str,
        *,
        prox,
        top_z: float,
        bot_z: float,
        depth_fn,
        shade,
        labels: bool,
        front_pass: bool = True,
    ) -> None:
        if not parts:
            return
        # Collect faces per part, sort boxes far-to-near then their faces.
        boxes: list[tuple[float, dict[str, Any], list[tuple[float, QPolygonF, QColor, QColor, float, str]]]] = []
        for pt in parts:
            try:
                x, y = float(pt.get("x_mm", 0.0)), float(pt.get("y_mm", 0.0))
                w, h = float(pt.get("w_mm", 0.0)), float(pt.get("h_mm", 0.0))
            except (TypeError, ValueError):
                continue
            if w <= 0.05 or h <= 0.05:
                continue
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(w) and math.isfinite(h)):
                continue
            part_z0, part_z1 = part_z_range(pt, top_z, bot_z)
            straddles_pcb = part_z0 < bot_z - 0.02 and part_z1 > top_z + 0.02
            if straddles_pcb:
                # A component that spans both PCB faces is one physical block:
                # paint it once in the foreground pass as a continuous solid
                # (not clipped into two pieces around the PCB slab).
                if not front_pass:
                    continue
                z0, z1 = part_z0, part_z1
                height = z1 - z0
            elif part_z1 - part_z0 <= 0.02:
                # Flat/keepout feature: draw only on its declared side.
                if str(pt.get("side", "top")) != side:
                    continue
                z0 = z1 = top_z if side == "top" else bot_z
                height = 0.0
            elif side == "top":
                # Portion above the PCB top surface.
                z0, z1 = max(part_z0, top_z), part_z1
                height = z1 - z0
                if height <= 0.02:
                    continue
            else:
                # Portion below the PCB bottom surface.
                z0, z1 = part_z0, min(part_z1, bot_z)
                height = z1 - z0
                if height <= 0.02:
                    continue
            base = QColor(str(pt.get("color") or ("#f97316" if pt.get("kind") == "connector" else "#a78bfa")))
            if not base.isValid():
                base = QColor("#a78bfa")
            corners = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
            if side == "top":
                base_pts = [prox(cx, cy, z0) for cx, cy in corners]
                cap_pts = [prox(cx, cy, z1) for cx, cy in corners]
                cap_z = z1
            else:
                # bottom-side box: the face nearest the board is z1, outer cap is z0
                base_pts = [prox(cx, cy, z1) for cx, cy in corners]
                cap_pts = [prox(cx, cy, z0) for cx, cy in corners]
                cap_z = z0
            faces: list[tuple[float, QPolygonF, QColor, QColor, float, str]] = []
            label = str(pt.get("label", "Part"))[:16]
            pid = str(pt.get("local_id") or pt.get("id") or "")
            if height <= 0.02:
                # Keepout/flat feature: footprint outline only.
                poly = QPolygonF(base_pts)
                d = depth_fn(x + w / 2.0, y + h / 2.0, cap_z)
                fill = QColor(base)
                fill.setAlpha(42)
                faces.append((d, poly, fill, base.lighter(135), 1.4, f"{label} (flat)"))
            else:
                # top (outer cap) face
                cap = QPolygonF(cap_pts)
                d = depth_fn(x + w / 2.0, y + h / 2.0, cap_z)
                cap_fill = QColor(base)
                cap_fill.setAlpha(255 if straddles_pcb else 225)
                faces.append((d + 0.02, cap, cap_fill, base.lighter(140), 1.6, label))
                for i in range(4):
                    j = (i + 1) % 4
                    quad = QPolygonF([base_pts[i], base_pts[j], cap_pts[j], cap_pts[i]])
                    mx = (corners[i][0] + corners[j][0]) / 2.0
                    my = (corners[i][1] + corners[j][1]) / 2.0
                    mz = (z0 + z1) / 2.0
                    d2 = depth_fn(mx, my, mz)
                    side_fill = shade(base, 0.62)
                    side_fill.setAlpha(250 if straddles_pcb else 235)
                    faces.append((d2, quad, side_fill, shade(base, 0.42), 1.1, ""))
                if side == "bottom":
                    # subtle stripe/tint differentiates bottom-side parts
                    faces[-1] = (faces[-1][0], faces[-1][1], shade(base, 0.5), shade(base, 0.35), 1.1, faces[-1][5])
            faces.sort(key=lambda item: item[0])
            boxes.append((depth_fn(x + w / 2.0, y + h / 2.0, cap_z), pt, faces))
        boxes.sort(key=lambda item: item[0])
        drawn_labels: list[QRectF] = []
        for _d, pt, faces in boxes:
            for _fd, poly, fill, edge, width, _lab in faces:
                p.save()
                p.setBrush(fill)
                p.setPen(QPen(edge, width))
                p.drawPolygon(poly)
                p.restore()
            if labels:
                label = next((f[5] for f in faces if f[5]), "")
                if label:
                    # Anchor the label at the projected cap/keepout face center.
                    cap_face = next((f for f in faces if f[5]), faces[0])
                    c = cap_face[1].boundingRect().center()
                    if not (0 <= c.x() <= self.width() and 0 <= c.y() <= self.height()):
                        continue
                    font = QFont(p.font())
                    kind = str(pt.get("kind", "component"))
                    font.setPixelSize(10 if kind == "connector" else 9)
                    font.setBold(kind == "connector")
                    fm = QFontMetricsF(font)
                    text = label
                    if kind == "connector":
                        hval = max(0.0, part_z1 - part_z0)
                        text = f"{label} H{hval:g}"
                    tw = fm.horizontalAdvance(text) + 10.0
                    th = fm.height() + 4.0
                    rect = QRectF(c.x() - tw / 2.0, c.y() - th / 2.0, tw, th)
                    if any(rect.intersects(r) for r in drawn_labels):
                        continue
                    drawn_labels.append(rect)
                    p.save()
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor(7, 13, 24, 210))
                    p.drawRoundedRect(rect, 4.0, 4.0)
                    p.setFont(font)
                    p.setPen(QColor("#fff7ed") if kind == "connector" else QColor("#e2e8f0"))
                    p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
                    p.restore()

    # -- orbit / zoom --------------------------------------------------------
    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._last_pos = QPointF(event.position())
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._last_pos is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            pos = QPointF(event.position())
            delta = pos - self._last_pos
            self._last_pos = pos
            self.yaw_deg = (self.yaw_deg - delta.x() * 0.55) % 360.0
            self.elev_deg = max(-85.0, min(85.0, self.elev_deg + delta.y() * 0.45))
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._last_pos = None
            self.setCursor(Qt.CursorShape.ArrowCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.reset_view()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event) -> None:  # noqa: N802
        steps = event.angleDelta().y() / 120.0
        if steps:
            self.zoom = max(0.35, min(5.0, self.zoom * (1.15 ** steps)))
            self.update()
            event.accept()
            return
        super().wheelEvent(event)


class ValidationView2D(QWidget):
    """2D analysis overlay: rectified photo under outline, parts, labels, holes."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.project_scene: dict[str, Any] | None = None
        self.role = "top"
        self.view_id: str | None = None
        self._image = QImage()
        self._image_path = ""
        self.setMinimumHeight(250)
        self.setSizePolicy(self.sizePolicy().horizontalPolicy().Expanding, self.sizePolicy().verticalPolicy().Expanding)

    def set_project_scene(self, data: dict[str, Any] | None, role: str | None = None, view_id: str | None = None) -> None:
        self.project_scene = dict(data) if data else None
        if view_id:
            self.view_id = str(view_id)
            v = self._find_view(self.view_id)
            if v is not None:
                self.role = str(v.get("role", self.role))
        elif role:
            self.role = str(role)
            self.view_id = None
        self._reload_image()
        self.update()

    def set_role(self, role: str, view_id: str | None = None) -> None:
        self.role = str(role or "top")
        self.view_id = str(view_id) if view_id else None
        if self.view_id:
            v = self._find_view(self.view_id)
            if v is not None:
                self.role = str(v.get("role", self.role))
        self._reload_image()
        self.update()

    def selected_view_id(self) -> str | None:
        v = self._view()
        return str(v.get("id")) if v is not None else self.view_id

    def available_roles(self) -> list[tuple[str, str]]:
        data = self.project_scene or {}
        out: list[tuple[str, str]] = []
        for v in data.get("views") or []:
            role = str(v.get("role", "unknown"))
            if role in ("top", "bottom", "front", "back", "left", "right"):
                out.append((role, str(v.get("name", role))))
        return out

    def _find_view(self, view_id: str) -> dict[str, Any] | None:
        for v in (self.project_scene or {}).get("views") or []:
            if str(v.get("id")) == view_id:
                return v
        return None

    def _view(self) -> dict[str, Any] | None:
        if self.view_id:
            v = self._find_view(self.view_id)
            if v is not None:
                return v
        for v in (self.project_scene or {}).get("views") or []:
            if str(v.get("role")) == self.role:
                return v
        return None

    def _reload_image(self) -> None:
        v = self._view()
        path = ""
        if v is not None:
            keys = ("padded_plane_image", "plane_image", "llm_input", "photo")
            for key in keys:
                p = str(v.get(key) or "")
                if p and QImage(p).isNull() is False:
                    path = p
                    break
                if p:
                    from pathlib import Path

                    if Path(p).is_file():
                        path = p
                        break
        self._image_path = path
        self._image = QImage(path) if path else QImage()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.fillRect(self.rect(), QColor("#07101c"))
        data = self.project_scene
        view = self._view()
        if not data or view is None:
            p.setPen(QColor(MUTED))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Nothing to preview yet")
            p.end()
            return
        from ..plane_project import plane_dims

        W = float(data.get("width_mm", 55.0) or 55.0)
        D = float(data.get("depth_mm", 18.0) or 18.0)
        H = float(data.get("height_mm", 12.0) or 12.0)
        role = str(view.get("role", self.role))
        lw, lh = plane_dims(role, W, D, H)
        outline = [[float(pt[0]), float(pt[1])] for pt in (view.get("outline_mm") or []) if len(pt) >= 2]
        if len(outline) < 3:
            outline = [[0.0, 0.0], [lw, 0.0], [lw, lh], [0.0, lh]]
        features = [f for f in (view.get("features") or []) if isinstance(f, dict) and not f.get("disabled")]
        # Extended mm bounds so parts overhanging the PCB edge remain visible
        # (important for connectors the user is trying to align outside the board).
        xs = [0.0, lw]
        ys = [0.0, lh]
        img_rect_mm: tuple[float, float, float, float] = (0.0, 0.0, lw, lh)
        origin = view.get("padded_origin_mm") or []
        psize = view.get("padded_size_mm") or []
        if (
            view.get("padded_plane_image")
            and len(origin) == 2
            and len(psize) == 2
        ):
            ox, oy = float(origin[0]), float(origin[1])
            sw, sh = float(psize[0]), float(psize[1])
            img_rect_mm = (ox, oy, sw, sh)
            xs.extend([ox, ox + sw])
            ys.extend([oy, oy + sh])
        for f in features:
            try:
                x, y = float(f.get("x_mm", 0.0)), float(f.get("y_mm", 0.0))
                w, h = float(f.get("w_mm", 0.0)), float(f.get("h_mm", 0.0))
            except (TypeError, ValueError):
                continue
            xs.extend([x, x + w])
            ys.extend([y, y + h])
        min_x, max_x = min(xs) - 1.2, max(xs) + 1.2
        min_y, max_y = min(ys) - 1.2, max(ys) + 1.2
        # Keep aspect penalty sane for extreme outliers.
        max_x = min(max_x, lw + 45.0)
        min_x = max(min_x, -45.0)
        max_y = min(max_y, lh + 45.0)
        min_y = max(min_y, -45.0)
        mm_w = max(1e-6, max_x - min_x)
        mm_h = max(1e-6, max_y - min_y)
        header_h, footer_h = 34.0, 28.0
        avail = QRectF(14, header_h, max(20.0, self.width() - 28.0), max(20.0, self.height() - header_h - footer_h))
        scale = min(avail.width() / mm_w, avail.height() / mm_h)
        drw = mm_w * scale
        drh = mm_h * scale
        rect = QRectF(avail.center().x() - drw / 2.0, avail.center().y() - drh / 2.0, drw, drh)

        def to_px(x: float, y: float) -> QPointF:
            return QPointF(rect.left() + (x - min_x) * scale, rect.top() + (y - min_y) * scale)

        # Plane/photo rectangle (padded photo includes overhanging connectors).
        board_rect = QRectF(to_px(0.0, 0.0), to_px(lw, lh)).normalized()
        photo_rect = QRectF(
            to_px(img_rect_mm[0], img_rect_mm[1]),
            to_px(img_rect_mm[0] + img_rect_mm[2], img_rect_mm[1] + img_rect_mm[3]),
        ).normalized()
        p.fillRect(photo_rect, QColor("#0d2f27"))
        if not self._image.isNull():
            p.save()
            p.setOpacity(0.92)
            p.drawImage(photo_rect, self._image)
            p.restore()
        board_clip = QPainterPath()
        board_clip.addPolygon(QPolygonF([to_px(x, y) for x, y in outline]))
        board_clip.closeSubpath()
        p.save()
        p.setClipPath(board_clip)
        p.fillRect(board_rect, QColor(13, 47, 39, 120))
        p.restore()
        p.setPen(QPen(QColor(148, 163, 184, 90), 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(board_rect)

        # Outline polygon overlay.
        poly_pts = [to_px(x, y) for x, y in outline]
        poly = QPolygonF(poly_pts)
        p.save()
        p.setBrush(QColor(34, 197, 94, 28))
        p.setPen(QPen(QColor(34, 197, 94, 90), 5.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawPolygon(poly)
        p.setPen(QPen(QColor("#4ade80"), 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawPolygon(poly)
        p.restore()

        # Holes on plan views.
        if role in ("top", "bottom"):
            for hole in (view.get("board") or {}).get("holes") or []:
                try:
                    cx, cy = float(hole["x_mm"]), float(hole["y_mm"])
                    dia = float(hole["diameter_mm"])
                except (KeyError, TypeError, ValueError):
                    continue
                c = to_px(cx, cy)
                r = max(2.0, dia / 2.0 * scale)
                p.setBrush(QColor(251, 113, 133, 46))
                p.setPen(QPen(QColor("#fb7185"), 1.8))
                p.drawEllipse(c, r, r)
                p.setPen(QPen(QColor("#fecdd3"), 1.0))
                p.drawLine(QPointF(c.x() - r - 3, c.y()), QPointF(c.x() + r + 3, c.y()))
                p.drawLine(QPointF(c.x(), c.y() - r - 3), QPointF(c.x(), c.y() + r + 3))

        # Feature boxes with labels.
        for f in features:
            try:
                x, y = float(f.get("x_mm", 0.0)), float(f.get("y_mm", 0.0))
                w, h = float(f.get("w_mm", 0.0)), float(f.get("h_mm", 0.0))
            except (TypeError, ValueError):
                continue
            if w <= 0 or h <= 0:
                continue
            color = QColor(str(f.get("color") or ("#f97316" if f.get("kind") == "connector" else "#a78bfa")))
            if not color.isValid():
                color = QColor("#a78bfa")
            r = QRectF(to_px(x, y), to_px(x + w, y + h)).normalized()
            fill = QColor(color)
            fill.setAlpha(52)
            p.setBrush(fill)
            p.setPen(QPen(color.lighter(130), 2.0 if f.get("kind") == "connector" else 1.5))
            p.drawRect(r)
            label = f"{f.get('id', 'F')} {f.get('label', 'Part')} · H{float(f.get('height_mm', 0.0) or 0.0):g}"
            font = QFont(p.font())
            font.setPixelSize(10)
            font.setBold(bool(f.get("kind") == "connector"))
            p.setFont(font)
            fm = QFontMetricsF(font)
            tw = fm.horizontalAdvance(label) + 8
            th = fm.height() + 3
            lx = min(max(r.left(), rect.left() + 2), max(rect.left() + 2, rect.right() - tw - 2))
            ly = r.top() - th - 2
            if ly < header_h - 4:
                ly = r.top() + 2
            lrect = QRectF(lx, ly, tw, th)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(7, 13, 24, 220))
            p.drawRoundedRect(lrect, 4.0, 4.0)
            p.setPen(QColor("#fff7ed") if f.get("kind") == "connector" else QColor("#e2e8f0"))
            p.drawText(lrect, Qt.AlignmentFlag.AlignCenter, label)

        # Header / footer.
        p.setPen(QColor("#bae6fd"))
        font = QFont(p.font())
        font.setPixelSize(12)
        font.setBold(True)
        p.setFont(font)
        fusion = (view.get("metrics") or {}).get("outline_fusion") or {}
        fused_txt = ""
        if view.get("shared_outline"):
            fused_txt = " · shared with Bottom" if role == "top" else " · shared with Top"
        holes_n = len((view.get("board") or {}).get("holes") or []) if role in ("top", "bottom") else 0
        p.drawText(QPointF(14, 18), f"{role.capitalize()} overlay · {len(outline)} points{fused_txt}")
        font.setPixelSize(10)
        font.setBold(False)
        p.setFont(font)
        p.setPen(QColor(MUTED))
        p.drawText(QPointF(14, 31), f"{len(features)} parts · {holes_n} holes · {lw:g} × {lh:g} mm")
        p.setPen(QColor(MUTED))
        p.drawText(QRectF(8, self.height() - 22, self.width() - 16, 16),
                   Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
                   "Green = outline · orange = connector · purple = part · pink = hole")
        p.end()
