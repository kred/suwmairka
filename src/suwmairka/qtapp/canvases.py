"""Custom-painted Qt canvas for outline/part/hole editing and 2D validation previews.

Zoom is relative to a centered fit (1.0× = fit), wheel zooms around the pointer,
dragging empty canvas pans, and handles/labels keep a constant on-screen size.
"""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetricsF,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import QWidget

from ..axis_guides import AXIS_COLORS
from ..planes import OVERHANG_LIMIT_MM
from .state import HoleDraft, clamp, dist
from .theme import ACCENT, AMBER, CYAN, DANGER, LINE, MUTED, TEXT

# Small constant-size handles with separate screen-pixel hit targets.
SHAPE_VERTEX_HALF_PX = 4.0
SHAPE_VERTEX_SELECTED_HALF_PX = 5.2
SHAPE_VERTEX_HIT_PX = 11.0
SHAPE_EDGE_HIT_PX = 8.0
SHAPE_INSERT_SNAP_MM = 0.01
ZOOM_MIN = 1.0
ZOOM_MAX = 16.0
BOARD_MARGIN_PX = 16.0



class ViewTransform:
    """Fit-relative zoom and pixel pan shared by both canvases."""

    def __init__(self) -> None:
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0

    def reset(self) -> None:
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0

    @staticmethod
    def fit_scale(view_w: float, view_h: float, content_w: float, content_h: float, margin: float) -> float:
        if content_w <= 0 or content_h <= 0:
            return 1.0
        return max(1e-6, min(max(1.0, view_w - 2 * margin) / content_w, max(1.0, view_h - 2 * margin) / content_h))

    def scale(self, view_w: float, view_h: float, content_w: float, content_h: float, margin: float) -> float:
        return self.fit_scale(view_w, view_h, content_w, content_h, margin) * self.zoom

    def origin(self, view_w: float, view_h: float, content_w: float, content_h: float, scale: float) -> tuple[float, float]:
        return (
            view_w / 2.0 - content_w * scale / 2.0 + self.pan_x,
            view_h / 2.0 - content_h * scale / 2.0 + self.pan_y,
        )


class CanvasBase(QWidget):
    view_changed = Signal(float)
    escape_pressed = Signal()
    delete_pressed = Signal()

    def __init__(self, parent: QWidget | None = None, *, margin: float = 16.0) -> None:
        super().__init__(parent)
        self.view = ViewTransform()
        self.margin = margin
        self.content_w = 0.0
        self.content_h = 0.0
        self._panning = False
        self._pan_last = QPointF()
        self._space_down = False
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(360, 260)
        self.setSizePolicy(self.sizePolicy().horizontalPolicy().Expanding, self.sizePolicy().verticalPolicy().Expanding)

    # -- content / mapping ---------------------------------------------------

    def set_content_size(self, width: float, height: float, *, reset_view: bool = False) -> None:
        self.content_w = max(0.0, float(width))
        self.content_h = max(0.0, float(height))
        if reset_view:
            self.view.reset()
            self._emit_view()
        self._clamp_pan()
        self.update()

    def _effective_size(self) -> tuple[float, float]:
        return max(1.0, float(self.width())), max(1.0, float(self.height()))

    def fit_scale(self) -> float:
        vw, vh = self._effective_size()
        return ViewTransform.fit_scale(vw, vh, self.content_w, self.content_h, self.margin)

    def scale(self) -> float:
        vw, vh = self._effective_size()
        return self.view.scale(vw, vh, self.content_w, self.content_h, self.margin)

    def origin(self) -> tuple[float, float]:
        vw, vh = self._effective_size()
        return self.view.origin(vw, vh, self.content_w, self.content_h, self.scale())

    def to_widget(self, x: float, y: float) -> QPointF:
        ox, oy = self.origin()
        s = self.scale()
        return QPointF(ox + x * s, oy + y * s)

    def to_widget_pt(self, pt: tuple[float, float] | QPointF) -> QPointF:
        if isinstance(pt, QPointF):
            return self.to_widget(pt.x(), pt.y())
        return self.to_widget(float(pt[0]), float(pt[1]))

    def to_content(self, pos: QPointF) -> tuple[float, float]:
        ox, oy = self.origin()
        s = max(1e-9, self.scale())
        return (pos.x() - ox) / s, (pos.y() - oy) / s

    def content_rect_widget(self) -> QRectF:
        a = self.to_widget(0.0, 0.0)
        b = self.to_widget(self.content_w, self.content_h)
        return QRectF(a, b).normalized()

    def _emit_view(self) -> None:
        self.view_changed.emit(float(self.view.zoom))

    def _clamp_pan(self) -> None:
        if self.view.zoom <= 1.0001:
            self.view.pan_x = 0.0
            self.view.pan_y = 0.0
            return
        vw, vh = self._effective_size()
        s = self.scale()
        # At any zoom > 1 keep at least 64 logical px of content on screen per
        # axis.  This still lets cursor-anchored zoom keep the point under the
        # pointer fixed even when the board is narrower than the viewport.
        keep = 64.0
        sw, sh = self.content_w * s, self.content_h * s
        min_x = keep - vw / 2.0 - sw / 2.0
        max_x = vw / 2.0 - keep + sw / 2.0
        min_y = keep - vh / 2.0 - sh / 2.0
        max_y = vh / 2.0 - keep + sh / 2.0
        if min_x > max_x:
            min_x = max_x = 0.0
        if min_y > max_y:
            min_y = max_y = 0.0
        self.view.pan_x = clamp(self.view.pan_x, min_x, max_x)
        self.view.pan_y = clamp(self.view.pan_y, min_y, max_y)

    # -- zoom / pan ----------------------------------------------------------

    def fit_view(self) -> None:
        self.view.reset()
        self._emit_view()
        self.update()

    def zoom_in(self) -> None:
        self.zoom_at(QPointF(self.width() / 2.0, self.height() / 2.0), self.view.zoom * 1.25)

    def zoom_out(self) -> None:
        self.zoom_at(QPointF(self.width() / 2.0, self.height() / 2.0), self.view.zoom / 1.25)

    def zoom_at(self, anchor: QPointF, new_zoom: float) -> None:
        """Set zoom (relative to fit) keeping the content under anchor fixed."""
        if self.content_w <= 0 or self.content_h <= 0:
            return
        old_zoom = self.view.zoom
        new_zoom = clamp(float(new_zoom), ZOOM_MIN, ZOOM_MAX)
        if abs(new_zoom - old_zoom) < 1e-9:
            return
        vw, vh = self._effective_size()
        fit = ViewTransform.fit_scale(vw, vh, self.content_w, self.content_h, self.margin)
        old_s = fit * old_zoom
        new_s = fit * new_zoom
        ox, oy = self.view.origin(vw, vh, self.content_w, self.content_h, old_s)
        cx = (anchor.x() - ox) / max(1e-9, old_s)
        cy = (anchor.y() - oy) / max(1e-9, old_s)
        self.view.zoom = new_zoom
        self.view.pan_x = anchor.x() - (vw / 2.0 + (cx - self.content_w / 2.0) * new_s)
        self.view.pan_y = anchor.y() - (vh / 2.0 + (cy - self.content_h / 2.0) * new_s)
        self._clamp_pan()
        self._emit_view()
        self.update()

    def wheelEvent(self, event) -> None:  # noqa: N802
        delta = event.angleDelta().y()
        if delta == 0:
            delta = event.pixelDelta().y() * 2.0
        if delta == 0 or self.content_w <= 0:
            event.ignore()
            return
        factor = 1.0018 ** max(-480.0, min(480.0, float(delta)))
        self.zoom_at(event.position(), self.view.zoom * factor)
        event.accept()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._clamp_pan()

    # -- pan helpers ---------------------------------------------------------

    def begin_pan(self, pos: QPointF) -> None:
        self._panning = True
        self._pan_last = QPointF(pos)
        self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def update_pan(self, pos: QPointF) -> None:
        if not self._panning:
            return
        dx = pos.x() - self._pan_last.x()
        dy = pos.y() - self._pan_last.y()
        self._pan_last = QPointF(pos)
        if self.view.zoom <= 1.0001:
            return
        self.view.pan_x += dx
        self.view.pan_y += dy
        self._clamp_pan()
        self.update()

    def end_pan(self) -> None:
        if self._panning:
            self._panning = False
            self._restore_cursor()

    def _restore_cursor(self) -> None:
        self.setCursor(Qt.CursorShape.ArrowCursor)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self.escape_pressed.emit()
            event.accept()
            return
        if key == Qt.Key.Key_Delete or key == Qt.Key.Key_Backspace:
            self.delete_pressed.emit()
            event.accept()
            return
        if key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.zoom_in()
            event.accept()
            return
        if key == Qt.Key.Key_Minus:
            self.zoom_out()
            event.accept()
            return
        if key in (Qt.Key.Key_0, Qt.Key.Key_F):
            self.fit_view()
            event.accept()
            return
        if key == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_down = True
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_down = False
            if not self._panning:
                self._restore_cursor()
            event.accept()
            return
        super().keyReleaseEvent(event)

    def focusOutEvent(self, event) -> None:  # noqa: N802
        self._space_down = False
        super().focusOutEvent(event)


def _draw_pill(
    painter: QPainter,
    text: str,
    anchor: QPointF,
    *,
    fg: str | QColor,
    bg: QColor | None = None,
    border: str | QColor | None = None,
    font_px: int = 11,
    bold: bool = True,
    align: str = "center",
    bounds: QRectF | None = None,
    pad_x: float = 6.0,
    pad_y: float = 3.0,
) -> QRectF:
    font = QFont(painter.font())
    font.setPixelSize(font_px)
    font.setBold(bold)
    painter.save()
    painter.setFont(font)
    fm = QFontMetricsF(font)
    tw = fm.horizontalAdvance(text)
    w = tw + pad_x * 2
    h = fm.height() + pad_y * 2 - 1
    if align == "left":
        x = anchor.x()
        y = anchor.y() - h / 2.0
    else:
        x = anchor.x() - w / 2.0
        y = anchor.y() - h / 2.0
    if bounds is not None:
        x = clamp(x, bounds.left() + 3, max(bounds.left() + 3, bounds.right() - w - 3))
        y = clamp(y, bounds.top() + 3, max(bounds.top() + 3, bounds.bottom() - h - 3))
    rect = QRectF(x, y, w, h)
    if border is not None:
        painter.setPen(QPen(QColor(border), 1.0))
    else:
        painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(bg if bg is not None else QColor(7, 13, 24, 226)))
    painter.drawRoundedRect(rect, 4.5, 4.5)
    painter.setPen(QColor(fg))
    painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
    painter.restore()
    return rect


# ---------------------------------------------------------------------------
# Shape / hole editor geometry helpers (pure, pixel-tolerance aware)
# ---------------------------------------------------------------------------


def nearest_edge_mm(
    point_mm: tuple[float, float], poly: list[list[float]]
) -> tuple[int, tuple[float, float], float]:
    """Nearest point on polygon edges in board millimetres."""
    best_index = 0
    best_point = (float(point_mm[0]), float(point_mm[1]))
    best_dist = float("inf")
    n = len(poly)
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        ax, ay = float(a[0]), float(a[1])
        bx, by = float(b[0]), float(b[1])
        abx, aby = bx - ax, by - ay
        den = abx * abx + aby * aby or 1e-12
        t = clamp(((point_mm[0] - ax) * abx + (point_mm[1] - ay) * aby) / den, 0.0, 1.0)
        px, py = ax + t * abx, ay + t * aby
        d = math.hypot(point_mm[0] - px, point_mm[1] - py)
        if d < best_dist:
            best_dist = d
            best_index = i
            best_point = (px, py)
    return best_index, best_point, best_dist


def insert_point_on_edge(
    poly: list[list[float]], edge_index: int, point: tuple[float, float], *, round_mm: float = 0.01
) -> list[list[float]]:
    """Return a new polygon with ``point`` inserted after ``edge_index``."""
    pts = [[float(p[0]), float(p[1])] for p in poly]
    q = [round(float(point[0]) / round_mm) * round_mm, round(float(point[1]) / round_mm) * round_mm]
    q[0] = round(q[0], 4)
    q[1] = round(q[1], 4)
    pts.insert(edge_index + 1, q)
    return pts


class BoardCanvas(CanvasBase):
    """Rectified board editor with holes, detected candidates, shape vertices and 3D part planes."""

    changed = Signal(str)  # "shape" | "hole" | "plane" | "selection"
    edit_started = Signal()
    edit_finished = Signal()
    toast = Signal(str)
    error = Signal(str)
    hole_added = Signal()

    def __init__(self, state: object, parent: QWidget | None = None) -> None:
        super().__init__(parent, margin=BOARD_MARGIN_PX)
        self.state = state
        self.image = QImage()
        self.hover_content: tuple[float, float] | None = None
        self.hover_kind: tuple | None = None  # ("vertex", idx) | ("edge", idx, point_mm, dist_px) | ("hole", id) | ("candidate", id)
        self.drag: dict | None = None
        self._pan_candidate = False
        self._press_pos = QPointF()
        self._pan_moved = False
        self.validation_error: str | None = None
        self.view_pad_mm = 0.0
        self.image_rect_mm: tuple[float, float, float, float] | None = None
        self.show_uncut_reference = False

    def set_view_pad_mm(self, pad_mm: float) -> None:
        """Extra view margin (mm) around the board so overhanging parts stay visible/editable."""
        self.view_pad_mm = max(0.0, float(pad_mm))

    def to_widget(self, x: float, y: float) -> QPointF:
        return super().to_widget(x + self.view_pad_mm, y + self.view_pad_mm)

    def to_content(self, pos: QPointF) -> tuple[float, float]:
        x, y = super().to_content(pos)
        return x - self.view_pad_mm, y - self.view_pad_mm

    def content_rect_widget(self) -> QRectF:
        pad = self.view_pad_mm
        a = super().to_widget(pad, pad)
        b = super().to_widget(pad + self.content_w - 2 * pad, pad + self.content_h - 2 * pad)
        return QRectF(a, b).normalized()

    def set_validation_error(self, message: str | None) -> None:
        if self.validation_error != message:
            self.validation_error = message
            self.update()

    def set_image(self, path: str | None, *, rect_mm: tuple[float, float, float, float] | None = None) -> None:
        if path:
            self.image = QImage(path)
        else:
            self.image = QImage()
        self.image_rect_mm = tuple(float(v) for v in rect_mm) if rect_mm else None
        self.update()

    def refresh_geometry(self, *, reset_view: bool = False) -> None:
        w, h = self.state.board_dims()
        pad = self.view_pad_mm
        self.set_content_size(w + 2.0 * pad, h + 2.0 * pad, reset_view=reset_view)
        self.update()

    # -- screen-space hit tests ---------------------------------------------

    def _poly(self) -> list[list[float]]:
        return self.state.active_outline()

    def _shape_bounds_mm(self) -> tuple[float, float, float, float]:
        fn = getattr(self.state, "outline_edit_bounds", None)
        if callable(fn):
            try:
                x0, y0, x1, y1 = fn()
                if x1 > x0 and y1 > y0:
                    return float(x0), float(y0), float(x1), float(y1)
            except Exception:
                pass
        w, h = self.state.board_dims()
        return 0.0, 0.0, float(w), float(h)

    def find_shape_vertex_at(self, pos: QPointF) -> int | None:
        best = None
        best_d = SHAPE_VERTEX_HIT_PX
        for i, p in enumerate(self._poly()):
            w = self.to_widget(p[0], p[1])
            d = math.hypot(pos.x() - w.x(), pos.y() - w.y())
            if d <= best_d:
                best_d = d
                best = i
        return best

    def find_shape_edge_at(self, pos: QPointF) -> tuple[int, tuple[float, float], float] | None:
        """Return (edge_index, point_mm, screen_distance_px) under the cursor."""
        poly = self._poly()
        if len(poly) < 2:
            return None
        mm = self.to_content(pos)
        best = None
        best_px = SHAPE_EDGE_HIT_PX
        s = max(1e-9, self.scale())
        n = len(poly)
        for i in range(n):
            a = poly[i]
            b = poly[(i + 1) % n]
            ax, ay = float(a[0]), float(a[1])
            bx, by = float(b[0]), float(b[1])
            abx, aby = bx - ax, by - ay
            den = abx * abx + aby * aby or 1e-12
            t = clamp(((mm[0] - ax) * abx + (mm[1] - ay) * aby) / den, 0.0, 1.0)
            px, py = ax + t * abx, ay + t * aby
            px_dist = math.hypot(mm[0] - px, mm[1] - py) * s
            if px_dist <= best_px:
                best_px = px_dist
                best = (i, (px, py), px_dist)
        return best

    def _hole_hit(self, pos: QPointF) -> HoleDraft | None:
        s = max(1e-9, self.scale())
        best = None
        best_score = float("inf")
        for h in reversed(self.state.hole_draft):
            w = self.to_widget(h.x_mm, h.y_mm)
            d = math.hypot(pos.x() - w.x(), pos.y() - w.y())
            hit_r = max(float(h.diameter_mm) / 2.0 * s, 10.0)
            if d <= hit_r and d / hit_r < best_score:
                best_score = d / hit_r
                best = h
        return best

    def _candidate_overlaps_draft(self, c: dict) -> bool:
        """True when a detected candidate is already present as an accepted hole.

        Geometry matching (not ID only) prevents ghost rings after plan-hole
        normalization renames a colliding bottom ID.
        """
        try:
            cx, cy, cd = float(c["x_mm"]), float(c["y_mm"]), float(c["diameter_mm"])
        except (KeyError, TypeError, ValueError):
            return False
        for h in self.state.hole_draft:
            if math.hypot(cx - h.x_mm, cy - h.y_mm) <= 1.6 and (
                abs(cd - float(h.diameter_mm)) <= 1.8 or min(cd, float(h.diameter_mm)) <= 1.2
            ):
                return True
        return False

    def _candidate_hit(self, pos: QPointF) -> dict | None:
        if not self.state.show_all_detected or not self.state.result:
            return None
        s = max(1e-9, self.scale())
        best = None
        best_score = float("inf")
        for c in reversed(self.state.result.get("hole_candidates") or []):
            if self._candidate_overlaps_draft(c):
                continue
            w = self.to_widget(float(c["x_mm"]), float(c["y_mm"]))
            d = math.hypot(pos.x() - w.x(), pos.y() - w.y())
            hit_r = max(float(c["diameter_mm"]) / 2.0 * s, 10.0)
            if d <= hit_r and d / hit_r < best_score:
                best_score = d / hit_r
                best = c
        return best

    # -- plane hit testing / paint ------------------------------------------

    def _plane_rect_widget(self, plane: dict) -> QRectF:
        x, y = float(plane.get("x_mm", 0.0)), float(plane.get("y_mm", 0.0))
        w, h = float(plane.get("w_mm", 0.0)), float(plane.get("h_mm", 0.0))
        return QRectF(self.to_widget(x, y), self.to_widget(x + w, y + h)).normalized()

    def find_plane_corner_at(self, pos: QPointF, plane: dict) -> str | None:
        rect = self._plane_rect_widget(plane)
        handles = {
            "nw": rect.topLeft(), "ne": rect.topRight(),
            "se": rect.bottomRight(), "sw": rect.bottomLeft(),
        }
        best, best_d = None, 11.0
        for name, pt in handles.items():
            d = math.hypot(pos.x() - pt.x(), pos.y() - pt.y())
            if d <= best_d:
                best_d, best = d, name
        return best

    def find_plane_at(self, pos: QPointF) -> dict | None:
        for plane in reversed(self.state.plane_draft):
            if plane.get("disabled") or plane.get("merged_into"):
                continue
            if self._plane_rect_widget(plane).contains(pos):
                return plane
        return None

    def _paint_planes(self, p: QPainter) -> None:
        if not self.state.planes_edit_mode:
            return
        bounds = QRectF(self.rect())
        for plane in self.state.plane_draft:
            if plane.get("disabled") or plane.get("merged_into"):
                continue
            rect = self._plane_rect_widget(plane)
            selected = str(plane.get("id")) == self.state.selected_plane_id
            color = QColor(str(plane.get("color") or "#a78bfa"))
            p.save()
            p.setBrush(QColor(color.red(), color.green(), color.blue(), 54 if selected else 30))
            pen = QPen(QColor(AMBER) if selected else color, 2.6 if selected else 1.8,
                       Qt.PenStyle.SolidLine if selected else Qt.PenStyle.DashLine)
            if not selected:
                pen.setDashPattern([5.0, 3.0])
            p.setPen(pen)
            p.drawRect(rect)
            if selected:
                for pt in (rect.topLeft(), rect.topRight(), rect.bottomRight(), rect.bottomLeft()):
                    p.setPen(QPen(QColor("#04131f"), 1.4))
                    p.setBrush(QColor(AMBER))
                    p.drawRect(QRectF(pt.x() - 4.5, pt.y() - 4.5, 9.0, 9.0))
            p.restore()
            pid = str(plane.get("id", "P"))
            label = str(plane.get("label", "Part"))
            hval = float(plane.get("height_mm", 0.0))
            text = f"{pid} {label} · H {hval:.1f}"
            ly = rect.top() - 10.0
            if ly < 10.0:
                ly = rect.bottom() + 12.0
            _draw_pill(p, text, QPointF(clamp(rect.left() + 2.0, 6.0, max(6.0, self.width() - 120.0)), clamp(ly, 12.0, self.height() - 12.0)),
                       fg="#fde68a" if selected else "#e2e8f0", border=QColor(AMBER) if selected else color,
                       font_px=10, align="left", bounds=bounds, pad_x=5.0, pad_y=2.0)
        # Persistent functional hint (how to add/remove/align); adapters can hide it.
        if not getattr(self.state, "hide_plane_hint", False):
            hint = "+ Add part adds a box; drag to move, corner handles resize; Delete removes selected."
            _draw_pill(p, hint, QPointF(self.width() / 2.0, 16.0), fg="#bae6fd", bg=QColor(7, 13, 24, 225),
                       border=QColor(56, 189, 248, 120), font_px=10, bounds=QRectF(self.rect()))

    # -- shape point insertion ----------------------------------------------

    def insert_shape_point_at(self, pos: QPointF) -> int | None:
        """Insert a vertex where the cursor clicks the outline edge.

        Existing vertices win over edges (so grabbing a vertex never adds a
        point).  The inserted mm position snaps to 0.01 mm and the new vertex
        is selected; the caller may immediately drag it.
        """
        if not self.state.shape_edit_mode or len(self.state.shape_draft) < 3:
            return None
        if self.find_shape_vertex_at(pos) is not None:
            return None
        edge = self.find_shape_edge_at(pos)
        if edge is None:
            return None
        idx, point_mm, _px = edge
        poly = self._poly()
        mx, my = round(point_mm[0] / SHAPE_INSERT_SNAP_MM) * SHAPE_INSERT_SNAP_MM, round(point_mm[1] / SHAPE_INSERT_SNAP_MM) * SHAPE_INSERT_SNAP_MM
        # Do not create a near-zero-length edge by double-inserting at a vertex.
        for endpoint in (poly[idx], poly[(idx + 1) % len(poly)]):
            if dist((mx, my), (float(endpoint[0]), float(endpoint[1]))) < 0.02:
                return None
        self.state.shape_draft = insert_point_on_edge(self.state.shape_draft, idx, (mx, my), round_mm=SHAPE_INSERT_SNAP_MM)
        self.state.selected_shape_vertex = idx + 1
        self.state.shape_add_mode = False
        self.state.shape_dirty = True
        self.changed.emit("shape")
        self.update()
        return idx + 1

    # -- painting ------------------------------------------------------------

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.fillRect(self.rect(), QColor("#070d17"))
        if not self.state.result:
            p.setPen(QColor(MUTED))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Nothing to preview yet")
            p.end()
            return
        self._paint_board(p)
        self._paint_outline(p)
        self._paint_holes(p)
        self._paint_candidates(p)
        if self.state.shape_edit_mode:
            self._paint_shape_edit(p)
        elif self.state.planes_edit_mode:
            self._paint_planes(p)
        elif self.state.hole_add_mode:
            self._paint_add_mode(p)
        if self.hover_content and not self._panning:
            mx, my = self.hover_content
            _draw_pill(
                p,
                f"X {mx:.2f}   Y {my:.2f} mm",
                QPointF(self.width() - 92, self.height() - 18),
                fg="#cfe1f5",
                bg=QColor(7, 13, 24, 220),
                border=QColor(LINE),
                font_px=10,
                bounds=QRectF(self.rect()).adjusted(0, 0, -6, -6),
                pad_x=7.0,
            )
        p.end()

    def _board_path_widget(self, poly: list[list[float]]) -> QPainterPath:
        path = QPainterPath()
        if not poly:
            return path
        first = self.to_widget(poly[0][0], poly[0][1])
        path.moveTo(first)
        for pt in poly[1:]:
            path.lineTo(self.to_widget(pt[0], pt[1]))
        path.closeSubpath()
        return path

    @staticmethod
    def _convex_hull(points: list[list[float]]) -> list[list[float]]:
        pts = sorted({(float(p[0]), float(p[1])) for p in points})
        if len(pts) <= 2:
            return [[x, y] for x, y in pts]

        def cross(o, a, b):
            return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

        lower: list[tuple[float, float]] = []
        for p in pts:
            while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
                lower.pop()
            lower.append(p)
        upper: list[tuple[float, float]] = []
        for p in reversed(pts):
            while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
                upper.pop()
            upper.append(p)
        return [[x, y] for x, y in (lower[:-1] + upper[:-1])]

    def _image_rect_widget(self) -> QRectF:
        if self.image_rect_mm is not None:
            x0, y0, x1, y1 = self.image_rect_mm
            return QRectF(self.to_widget(x0, y0), self.to_widget(x1, y1)).normalized()
        return self.content_rect_widget()

    def _paint_board(self, p: QPainter) -> None:
        poly = self._poly()
        s = self.scale()
        board_rect = self.content_rect_widget()
        path = self._board_path_widget(poly)
        if self.show_uncut_reference and self.state.planes_edit_mode:
            # Parts editing: draw the full padded rectified photo (no cut-out
            # clipping) so connectors/components overhanging or sitting inside
            # cut-outs can be aligned against the real photo, with the actual
            # board outline still drawn on top.
            img_rect = self._image_rect_widget()
            p.save()
            p.fillRect(img_rect, QColor("#0d2f27"))
            if not self.image.isNull():
                p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                p.drawImage(img_rect, self.image)
            # Slight board tint + grid only inside the real board outline.
            p.setClipPath(path)
            p.fillRect(board_rect, QColor(5, 12, 22, 18))
            self._paint_grid(p, path)
            p.restore()
            return
        # When a padded photo is supplied (e.g. Outline tab), show the
        # overhang margin outside the PCB edge too (slightly dimmed) so USB
        # sockets/components protruding beyond the board are not cropped away.
        if self.image_rect_mm is not None and not self.image.isNull():
            p.save()
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            p.drawImage(self._image_rect_widget(), self.image)
            p.fillRect(QRectF(self.rect()), QColor(5, 12, 22, 88))
            p.restore()
        # outside matte + board image clipped to the real outline
        p.save()
        p.setClipPath(path)
        p.fillRect(board_rect, QColor("#0d2f27"))
        if not self.image.isNull():
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            p.drawImage(self._image_rect_widget(), self.image)
            p.fillRect(board_rect, QColor(5, 12, 22, 36))
        self._paint_grid(p, path)
        p.restore()

    def _paint_grid(self, p: QPainter, clip_path: QPainterPath) -> None:
        w, h = self.state.board_dims()
        s = self.scale()
        step = 50
        for cand in (1, 2, 5, 10, 20, 50):
            if cand * s >= 44:
                step = cand
                break
        p.save()
        p.setClipPath(clip_path)
        pen = QPen(QColor(125, 211, 252, 56), 1.0, Qt.PenStyle.DashLine)
        pen.setDashPattern([3.0, 3.0])
        p.setPen(pen)
        font = QFont(p.font())
        font.setPixelSize(9)
        font.setBold(True)
        p.setFont(font)
        x = step
        while x < w - 0.01:
            pt = self.to_widget(x, 0)
            p.setPen(pen)
            p.drawLine(QPointF(pt.x(), 0), QPointF(pt.x(), self.height()))
            if step * s >= 48:
                p.setPen(QColor(186, 230, 253, 170))
                p.drawText(QPointF(pt.x() + 3, 12), f"{x:g}")
            x += step
        y = step
        while y < h - 0.01:
            pt = self.to_widget(0, y)
            p.setPen(pen)
            p.drawLine(QPointF(0, pt.y()), QPointF(self.width(), pt.y()))
            if step * s >= 48:
                p.setPen(QColor(186, 230, 253, 170))
                p.drawText(QPointF(3, pt.y() - 3), f"{y:g}")
            y += step
        p.restore()

    def _paint_outline(self, p: QPainter) -> None:
        poly = self._poly()
        path = self._board_path_widget(poly)
        p.save()
        board = self.state.result.get("board") if self.state.result else {}
        is_poly = self.state.shape_edit_mode or (board or {}).get("outline_kind") == "polygon"
        p.setBrush(QColor(74, 222, 128, 15) if is_poly else Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(4, 9, 17, 200), 5.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawPath(path)
        p.setBrush(Qt.BrushStyle.NoBrush)
        if self.show_uncut_reference and self.state.planes_edit_mode and len(poly) >= 3:
            # Reference outline without cut-outs (convex hull) for aligning parts
            # that sit in cut-outs or overhang the PCB edge.
            hull = self._convex_hull(poly)
            if len(hull) >= 3:
                hpath = QPainterPath()
                hp0 = hull[0]
                hpath.moveTo(self.to_widget(hp0[0], hp0[1]))
                for hp in hull[1:]:
                    hpath.lineTo(self.to_widget(hp[0], hp[1]))
                hpath.closeSubpath()
                pen_u = QPen(QColor(CYAN), 1.6, Qt.PenStyle.DashLine)
                pen_u.setDashPattern([5.0, 4.0])
                p.setPen(pen_u)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPath(hpath)
        invalid = bool(self.state.shape_edit_mode and self.validation_error)
        p.setPen(QPen(QColor(DANGER if invalid else "#4ade80"), 2.3, Qt.PenStyle.SolidLine if not invalid else Qt.PenStyle.DashLine,
                      Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawPath(path)
        p.restore()

    def _paint_holes(self, p: QPainter) -> None:
        s = self.scale()
        w, h = self.state.board_dims()
        bounds = QRectF(self.rect())
        for hole in self.state.hole_draft:
            center = self.to_widget(hole.x_mm, hole.y_mm)
            radius = max(1.5, float(hole.diameter_mm) / 2.0 * s)
            selected = hole.id == self.state.selected_hole_id
            hovered = bool(self.hover_kind and self.hover_kind[0] == "hole" and self.hover_kind[1] == hole.id)
            p.save()
            p.setBrush(QColor(251, 191, 36, 105) if selected else QColor(7, 16, 28, 155))
            p.setPen(QPen(QColor(AMBER) if selected else QColor(DANGER), 2.2 + (0.8 if hovered else 0.0)))
            p.drawEllipse(center, radius, radius)
            if selected:
                pen = QPen(QColor(251, 191, 36, 215), 1.4, Qt.PenStyle.DashLine)
                pen.setDashPattern([4.0, 3.0])
                p.setPen(pen)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(center, radius + 5.0, radius + 5.0)
            arm = max(3.0, radius * 0.55)
            p.setPen(QPen(QColor("#fef3c7") if selected else QColor("#fecdd3"), 1.3))
            p.drawLine(QPointF(center.x() - arm, center.y()), QPointF(center.x() + arm, center.y()))
            p.drawLine(QPointF(center.x(), center.y() - arm), QPointF(center.x(), center.y() + arm))
            p.restore()
            label = f"{hole.id} Ø{float(hole.diameter_mm):.2f}"
            lx = center.x() + radius + 8.0
            tw = QFontMetricsF(p.font()).horizontalAdvance(label)
            align_left = True
            if lx + tw + 16 > self.width() - 2:
                lx = center.x() - radius - 8.0
                align_left = False
            ly = clamp(center.y() - radius - 7.0, 12.0, self.height() - 12.0)
            if align_left:
                _draw_pill(p, label, QPointF(lx, ly), fg="#fde68a" if selected else "#ffe4e6", font_px=11, align="left", bounds=bounds)
            else:
                font = QFont(p.font())
                font.setPixelSize(11)
                font.setBold(True)
                p.save()
                p.setFont(font)
                tw = QFontMetricsF(font).horizontalAdvance(label)
                p.restore()
                _draw_pill(p, label, QPointF(lx - tw - 12, ly), fg="#fde68a" if selected else "#ffe4e6", font_px=11, align="left", bounds=bounds)

    def _paint_candidates(self, p: QPainter) -> None:
        if self.state.shape_edit_mode or not self.state.show_all_detected or not self.state.result:
            return
        s = self.scale()
        bounds = QRectF(self.rect())
        for c in self.state.result.get("hole_candidates") or []:
            cid = str(c.get("id"))
            if self._candidate_overlaps_draft(c):
                continue
            center = self.to_widget(float(c["x_mm"]), float(c["y_mm"]))
            radius = max(3.0, float(c["diameter_mm"]) / 2.0 * s)
            hovered = bool(self.hover_kind and self.hover_kind[0] == "candidate" and self.hover_kind[1] == cid)
            p.save()
            p.setBrush(QColor(251, 191, 36, 35 if hovered else 22))
            pen = QPen(QColor(251, 191, 36, 235 if hovered else 205), 2.0 if hovered else 1.4, Qt.PenStyle.DashLine)
            pen.setDashPattern([3.5, 2.6])
            p.setPen(pen)
            p.drawEllipse(center, radius, radius)
            arm = max(2.5, radius * 0.5)
            p.setPen(QPen(QColor(251, 191, 36, 230), 1.1))
            p.drawLine(QPointF(center.x() - arm, center.y()), QPointF(center.x() + arm, center.y()))
            p.drawLine(QPointF(center.x(), center.y() - arm), QPointF(center.x(), center.y() + arm))
            p.restore()
            _draw_pill(p, cid, QPointF(clamp(center.x(), 18, self.width() - 18), clamp(center.y() + radius + 12, 12, self.height() - 12)),
                       fg="#fde68a", font_px=10, bounds=bounds)

    def _paint_shape_edit(self, p: QPainter) -> None:
        poly = self._poly()
        if len(poly) < 1:
            return
        bounds = QRectF(self.rect())
        pts = [self.to_widget(pt[0], pt[1]) for pt in poly]
        # Highlight hovered edge (the line a click would break).
        if self.hover_kind and self.hover_kind[0] == "edge" and not self.drag and not self._panning:
            edge_idx = self.hover_kind[1]
            a = self.to_widget(*poly[edge_idx])
            b = self.to_widget(*poly[(edge_idx + 1) % len(poly)])
            p.save()
            p.setPen(QPen(QColor(CYAN), 3.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(a, b)
            ghost = self.to_widget(*self.hover_kind[2])
            p.setPen(QPen(QColor(4, 9, 17, 220), 4.5))
            p.setBrush(QColor(CYAN))
            p.drawEllipse(ghost, 4.2, 4.2)
            p.setPen(QPen(QColor("#ecfeff"), 1.8))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawLine(QPointF(ghost.x() - 2.4, ghost.y()), QPointF(ghost.x() + 2.4, ghost.y()))
            p.drawLine(QPointF(ghost.x(), ghost.y() - 2.4), QPointF(ghost.x(), ghost.y() + 2.4))
            p.restore()
        for i, wpt in enumerate(pts):
            selected = i == self.state.selected_shape_vertex
            hovered = bool(self.hover_kind and self.hover_kind[0] == "vertex" and self.hover_kind[1] == i)
            half = SHAPE_VERTEX_SELECTED_HALF_PX if selected else SHAPE_VERTEX_HALF_PX
            if hovered and not selected:
                half += 0.8
            p.save()
            p.translate(wpt)
            p.rotate(45.0)
            if selected:
                halo = QPen(QColor(251, 191, 36, 200), 1.4, Qt.PenStyle.DashLine)
                p.setPen(halo)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRect(QRectF(-half - 3.2, -half - 3.2, (half + 3.2) * 2, (half + 3.2) * 2))
            p.setPen(QPen(QColor("#04131f"), 1.6))
            p.setBrush(QColor(AMBER) if selected else QColor("#22d3ee"))
            p.drawRect(QRectF(-half, -half, half * 2, half * 2))
            p.restore()
            # Only label the selected/hovered point; keep the rest as plain handles.
            if selected or hovered:
                label = f"V{i + 1}"
                lx = wpt.x() + 10.0
                ly = wpt.y() - 12.0
                if lx + 26 > self.width() - 2:
                    lx = wpt.x() - 36.0
                ly = clamp(ly, 10.0, self.height() - 10.0)
                _draw_pill(p, label, QPointF(lx, ly), fg="#fde68a" if selected else "#a5f3fc", font_px=10, align="left", bounds=bounds, pad_x=4.0, pad_y=2.0)
        # Calculated edge lengths in plane mm, offset outward from the centroid.
        s = max(1e-9, self.scale())
        n = len(poly)
        cx = sum(float(pt[0]) for pt in poly) / max(1, n)
        cy = sum(float(pt[1]) for pt in poly) / max(1, n)
        cw = self.to_widget(cx, cy)
        sel_idx = self.state.selected_shape_vertex
        for i in range(n):
            j = (i + 1) % n
            a = poly[i]
            b = poly[j]
            dx, dy = float(b[0]) - float(a[0]), float(b[1]) - float(a[1])
            length = math.hypot(dx, dy)
            adjacent = sel_idx is not None and sel_idx in (i, j)
            if length < 0.05 or (length * s < 46.0 and not adjacent):
                continue
            wa = self.to_widget(a[0], a[1])
            wb = self.to_widget(b[0], b[1])
            mid = QPointF((wa.x() + wb.x()) / 2.0, (wa.y() + wb.y()) / 2.0)
            ox, oy = mid.x() - cw.x(), mid.y() - cw.y()
            norm = math.hypot(ox, oy)
            if norm > 1e-6:
                mid = QPointF(mid.x() + ox / norm * 15.0, mid.y() + oy / norm * 15.0)
            _draw_pill(p, f"{length:.1f} mm", mid,
                       fg="#dbeafe" if not adjacent else "#fde68a",
                       bg=QColor(7, 13, 24, 205), border=QColor(125, 211, 252, 110),
                       font_px=9, align="center", bounds=bounds, pad_x=3.5, pad_y=1.5)
        if self.hover_kind and self.hover_kind[0] == "edge" and not self.drag and not self._panning:
            ghost = self.to_widget(*self.hover_kind[2])
            _draw_pill(p, "Click to add point", QPointF(clamp(ghost.x(), 88, self.width() - 88), clamp(ghost.y() - 26, 14, self.height() - 14)),
                       fg="#bae6fd", bg=QColor(7, 13, 24, 235), border=QColor(56, 189, 248, 150), font_px=10, bounds=bounds)
        if self.state.shape_add_mode:
            _draw_pill(p, "Click an edge to add a point.", QPointF(self.width() / 2.0, 16.0), fg="#fde68a",
                       bg=QColor(7, 13, 24, 225), border=QColor(251, 191, 36, 160),
                       font_px=10, bounds=bounds)

    def _paint_add_mode(self, p: QPainter) -> None:
        if not self.hover_content:
            return
        mx, my = self.hover_content
        inside = self.state.point_in_board(mx, my)
        radius = max(4.0, 1.0 * self.scale())
        center = self.to_widget(mx, my)
        pen = QPen(QColor(CYAN if inside else DANGER), 2.0, Qt.PenStyle.DashLine)
        pen.setDashPattern([4.0, 3.0])
        p.setPen(pen)
        p.setBrush(QColor(56, 189, 248, 24) if inside else QColor(251, 113, 133, 20))
        p.drawEllipse(center, radius, radius)
        _draw_pill(p, "Click to place new hole" if inside else "Outside board shape", QPointF(self.width() / 2.0, 18),
                   fg="#bae6fd" if inside else "#ffc2cb", font_px=11, bounds=QRectF(self.rect()))

    # -- keyboard nudging for precision / accessibility ---------------------

    def keyPressEvent(self, event) -> None:  # noqa: N802
        key = event.key()
        step = 0.1
        mods = event.modifiers()
        if mods & Qt.KeyboardModifier.AltModifier:
            step = 0.01
        elif mods & Qt.KeyboardModifier.ShiftModifier:
            step = 1.0
        arrows = {
            Qt.Key.Key_Left: (-step, 0.0),
            Qt.Key.Key_Right: (step, 0.0),
            Qt.Key.Key_Up: (0.0, -step),
            Qt.Key.Key_Down: (0.0, step),
        }
        if self.state.result and key in arrows:
            dx, dy = arrows[key]
            moved = False
            w, h = self.state.board_dims()
            if self.state.shape_edit_mode and self.state.selected_shape_vertex is not None:
                idx = self.state.selected_shape_vertex
                if 0 <= idx < len(self.state.shape_draft):
                    p = self.state.shape_draft[idx]
                    xmin, ymin, xmax, ymax = self._shape_bounds_mm()
                    nx = round(clamp(float(p[0]) + dx, xmin, xmax), 4)
                    ny = round(clamp(float(p[1]) + dy, ymin, ymax), 4)
                    if nx != p[0] or ny != p[1]:
                        p[0], p[1] = nx, ny
                        self.state.shape_dirty = True
                        moved = True
            elif self.state.planes_edit_mode and self.state.selected_plane_id:
                plane = self.state.selected_plane()
                if plane is not None:
                    lim = OVERHANG_LIMIT_MM
                    nx = round(clamp(float(plane.get("x_mm", 0.0)) + dx, -lim, w + lim - 0.2), 4)
                    ny = round(clamp(float(plane.get("y_mm", 0.0)) + dy, -lim, h + lim - 0.2), 4)
                    if nx != plane.get("x_mm") or ny != plane.get("y_mm"):
                        plane["x_mm"], plane["y_mm"] = nx, ny
                        self.state.plane_dirty = True
                        moved = True
            elif not self.state.shape_edit_mode and self.state.selected_hole_id:
                hole = self.state.selected_hole()
                if hole is not None:
                    hole.x_mm = round(clamp(hole.x_mm + dx, 0.0, w), 4)
                    hole.y_mm = round(clamp(hole.y_mm + dy, 0.0, h), 4)
                    self.state.hole_dirty = True
                    moved = True
            if moved:
                self.edit_started.emit()
                self.changed.emit("shape" if self.state.shape_edit_mode else ("plane" if self.state.planes_edit_mode else "hole"))
                self.edit_finished.emit()
                self.update()
                event.accept()
                return
        if key in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab) and self.state.shape_edit_mode and self.state.shape_draft:
            n = len(self.state.shape_draft)
            cur = self.state.selected_shape_vertex
            if cur is None:
                nxt = 0 if key == Qt.Key.Key_Tab else n - 1
            else:
                delta = 1 if key == Qt.Key.Key_Tab else -1
                nxt = (cur + delta) % n
            self.state.selected_shape_vertex = nxt
            self.changed.emit("selection")
            self.update()
            event.accept()
            return
        super().keyPressEvent(event)

    # -- cursor / hover ------------------------------------------------------

    def _update_hover(self, pos: QPointF) -> tuple | None:
        if self.state.shape_edit_mode:
            idx = self.find_shape_vertex_at(pos)
            if idx is not None:
                return ("vertex", idx)
            edge = self.find_shape_edge_at(pos)
            if edge is not None:
                return ("edge", edge[0], edge[1], edge[2])
            return None
        hole = self._hole_hit(pos)
        if hole is not None:
            return ("hole", hole.id)
        cand = self._candidate_hit(pos)
        if cand is not None:
            return ("candidate", str(cand.get("id")))
        return None

    def _apply_hover_cursor(self) -> None:
        if self._panning:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if self.drag:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if self.state.hole_add_mode and not self.state.shape_edit_mode:
            self.setCursor(Qt.CursorShape.CrossCursor)
            return
        if self.state.shape_edit_mode:
            if self.hover_kind and self.hover_kind[0] == "vertex":
                self.setCursor(Qt.CursorShape.SizeAllCursor)
            elif self.hover_kind and self.hover_kind[0] == "edge":
                self.setCursor(Qt.CursorShape.CrossCursor)
            else:
                self.setCursor(Qt.CursorShape.ArrowCursor)
            return
        if self.hover_kind and self.hover_kind[0] in ("hole", "candidate"):
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def _restore_cursor(self) -> None:
        self._apply_hover_cursor()

    # -- mouse events --------------------------------------------------------

    def mousePressEvent(self, event) -> None:  # noqa: N802
        self.setFocus()
        pos = event.position()
        if event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton) or (
            event.button() == Qt.MouseButton.LeftButton and self._space_down
        ):
            self.begin_pan(pos)
            event.accept()
            return
        if event.button() != Qt.MouseButton.LeftButton or not self.state.result:
            return
        ms = self.to_content(pos)
        self._press_pos = QPointF(pos)
        self._pan_moved = False

        if self.state.shape_edit_mode:
            idx = self.find_shape_vertex_at(pos)
            if idx is not None:
                self.state.selected_shape_vertex = idx
                self.edit_started.emit()
                self.drag = {"kind": "vertex", "index": idx, "origin": [float(p) for p in self._poly()[idx]], "press": QPointF(pos), "moved": False}
                self._apply_hover_cursor()
                self.update()
                self.changed.emit("selection")
                event.accept()
                return
            edge = self.find_shape_edge_at(pos)
            if edge is not None:
                self.edit_started.emit()
                new_idx = self.insert_shape_point_at(pos)
                if new_idx is not None:
                    # A normal click leaves the new point exactly on the edge; moving
                    # more than a few pixels after press starts dragging it.
                    self.drag = {
                        "kind": "vertex",
                        "index": new_idx,
                        "origin": list(self.state.shape_draft[new_idx]),
                        "inserted": True,
                        "press": QPointF(pos),
                        "moved": False,
                    }
                    self._apply_hover_cursor()
                    self.update()
                    event.accept()
                    return
                self.edit_finished.emit()
            self.state.selected_shape_vertex = None
            self.hover_kind = None
            self.changed.emit("selection")
            self._pan_candidate = True
            self.update()
            event.accept()
            return

        if self.state.planes_edit_mode:
            sel = self.state.selected_plane()
            if sel is not None:
                corner = self.find_plane_corner_at(pos, sel)
                if corner is not None:
                    self.edit_started.emit()
                    self.drag = {
                        "kind": "plane_resize", "id": str(sel["id"]), "handle": corner,
                        "origin": [float(sel.get("x_mm", 0.0)), float(sel.get("y_mm", 0.0)),
                                   float(sel.get("w_mm", 0.0)), float(sel.get("h_mm", 0.0))],
                        "press": QPointF(pos), "moved": False,
                    }
                    self._apply_hover_cursor()
                    self.update()
                    event.accept()
                    return
            hit = self.find_plane_at(pos)
            if hit is not None:
                self.state.selected_plane_id = str(hit["id"])
                self.edit_started.emit()
                self.drag = {
                    "kind": "plane_move", "id": str(hit["id"]),
                    "origin": [float(hit.get("x_mm", 0.0)), float(hit.get("y_mm", 0.0))],
                    "press": QPointF(pos), "press_content": (float(ms[0]), float(ms[1])), "moved": False,
                }
                self._apply_hover_cursor()
                self.update()
                self.changed.emit("selection")
                event.accept()
                return
            self.state.selected_plane_id = None
            self.hover_kind = None
            self.changed.emit("selection")
            self._pan_candidate = True
            self.update()
            event.accept()
            return

        if self.state.hole_add_mode:
            w, h = self.state.board_dims()
            if not self.state.point_in_board(ms[0], ms[1]):
                self.error.emit("Place the hole inside the board.")
                return
            hid = self.state.new_manual_hole_id()
            from .state import clamp as _clamp

            dia = max(2.0, float(self._default_hole_dia()))
            hole = HoleDraft(hid, _clamp(ms[0], 0.0, w), _clamp(ms[1], 0.0, h), dia, "manual")
            self.edit_started.emit()
            self.state.hole_draft.append(hole)
            self.state.selected_hole_id = hid
            self.state.hole_add_mode = False
            self.state.hole_dirty = True
            self.hover_kind = None
            self.changed.emit("hole")
            self.hole_added.emit()
            self.update()
            self.edit_finished.emit()
            event.accept()
            return

        hole = self._hole_hit(pos)
        if hole is not None:
            self.state.selected_hole_id = hole.id
            self.edit_started.emit()
            self.drag = {"kind": "hole", "id": hole.id, "press": QPointF(pos), "moved": False}
            self._apply_hover_cursor()
            self.update()
            self.changed.emit("selection")
            event.accept()
            return
        cand = self._candidate_hit(pos)
        if cand is not None:
            hid = str(cand.get("id"))
            self.edit_started.emit()
            self.state.hole_draft.append(
                HoleDraft(hid, float(cand["x_mm"]), float(cand["y_mm"]), float(cand["diameter_mm"]), str(cand.get("source") or "detected"))
            )
            self.state.selected_hole_id = hid
            self.state.hole_dirty = True
            self.drag = {"kind": "hole", "id": hid, "press": QPointF(pos), "moved": False}
            self.hover_kind = None
            self.changed.emit("hole")
            self.toast.emit(f"{hid} added to the draft.")
            self._apply_hover_cursor()
            self.update()
            event.accept()
            return

        self.state.selected_hole_id = None
        self.changed.emit("selection")
        self._pan_candidate = True
        self._apply_hover_cursor()
        self.update()
        event.accept()

    def _default_hole_dia(self) -> float:
        cb = getattr(self, "_min_hole_dia_getter", None)
        if callable(cb):
            try:
                return float(cb())
            except Exception:
                pass
        return 2.5

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        if self._panning:
            self.update_pan(pos)
            event.accept()
            return
        if self._pan_candidate and (pos - self._press_pos).manhattanLength() > 3:
            self.begin_pan(self._press_pos)
            self._pan_candidate = False
            self.update_pan(pos)
            event.accept()
            return
        content = self.to_content(pos)
        w, h = self.state.board_dims()
        self.hover_content = (clamp(content[0], 0.0, w), clamp(content[1], 0.0, h))
        if self.drag:
            kind = self.drag.get("kind")
            press = self.drag.get("press", self._press_pos)
            if not self.drag.get("moved") and (pos - press).manhattanLength() <= 2.0:
                # Tiny hand jitter around a click must not disturb precise placement.
                event.accept()
                return
            if kind in ("plane_move", "plane_resize"):
                self.drag["moved"] = True
                plane = next((p for p in self.state.plane_draft if str(p.get("id")) == self.drag.get("id")), None)
                if plane is not None:
                    lim = OVERHANG_LIMIT_MM
                    if kind == "plane_move":
                        ox, oy = self.drag["origin"]
                        px, py = self.drag.get("press_content", (content[0], content[1]))
                        nw, nh = float(plane.get("w_mm", 0.0)), float(plane.get("h_mm", 0.0))
                        nx = round(clamp(ox + (content[0] - px), -lim, max(-lim, w + lim - nw)) / 0.01) * 0.01
                        ny = round(clamp(oy + (content[1] - py), -lim, max(-lim, h + lim - nh)) / 0.01) * 0.01
                        nx, ny = round(nx, 4), round(ny, 4)
                        if abs(float(plane.get("x_mm", 0.0)) - nx) > 1e-9 or abs(float(plane.get("y_mm", 0.0)) - ny) > 1e-9:
                            plane["x_mm"], plane["y_mm"] = nx, ny
                            self.state.plane_dirty = True
                            self.changed.emit("plane")
                    else:
                        ox, oy, ow, oh = self.drag["origin"]
                        x1, y1 = ox + ow, oy + oh
                        cx = round(clamp(content[0], -lim, w + lim) / 0.01) * 0.01
                        cy = round(clamp(content[1], -lim, h + lim) / 0.01) * 0.01
                        handle = self.drag.get("handle")
                        nx0, ny0, nx1, ny1 = ox, oy, x1, y1
                        if "w" in str(handle):
                            nx0 = min(cx, x1 - 0.2)
                        if "e" in str(handle):
                            nx1 = max(cx, ox + 0.2)
                        if "n" in str(handle):
                            ny0 = min(cy, y1 - 0.2)
                        if "s" in str(handle):
                            ny1 = max(cy, oy + 0.2)
                        nx0 = max(-lim, nx0)
                        ny0 = max(-lim, ny0)
                        nx1 = min(w + lim, nx1)
                        ny1 = min(h + lim, ny1)
                        if nx1 - nx0 < 0.2:
                            nx1 = nx0 + 0.2
                        if ny1 - ny0 < 0.2:
                            ny1 = ny0 + 0.2
                        vals = (round(nx0, 4), round(ny0, 4), round(nx1 - nx0, 4), round(ny1 - ny0, 4))
                        if any(abs(float(plane.get(k, 0.0)) - v) > 1e-9 for k, v in zip(("x_mm", "y_mm", "w_mm", "h_mm"), vals)):
                            plane["x_mm"], plane["y_mm"], plane["w_mm"], plane["h_mm"] = vals
                            self.state.plane_dirty = True
                            self.changed.emit("plane")
                self.update()
                event.accept()
                return
            if kind == "vertex":
                self.drag["moved"] = True
                idx = self.drag["index"]
                poly = self.state.shape_draft
                if 0 <= idx < len(poly):
                    xmin, ymin, xmax, ymax = self._shape_bounds_mm()
                    nx = round(clamp(content[0], xmin, xmax) / 0.01) * 0.01
                    ny = round(clamp(content[1], ymin, ymax) / 0.01) * 0.01
                    nx, ny = round(nx, 4), round(ny, 4)
                    if abs(poly[idx][0] - nx) > 1e-9 or abs(poly[idx][1] - ny) > 1e-9:
                        poly[idx] = [nx, ny]
                        self.state.shape_dirty = True
                        self.changed.emit("shape")
                    self.state.selected_shape_vertex = idx
                self.update()
                event.accept()
                return
            if kind == "hole":
                self.drag["moved"] = True
                hole = next((x for x in self.state.hole_draft if x.id == self.drag["id"]), None)
                if hole is not None:
                    nx = round(clamp(content[0], 0.0, w) / 0.01) * 0.01
                    ny = round(clamp(content[1], 0.0, h) / 0.01) * 0.01
                    nx, ny = round(nx, 4), round(ny, 4)
                    if abs(hole.x_mm - nx) > 1e-9 or abs(hole.y_mm - ny) > 1e-9:
                        hole.x_mm, hole.y_mm = nx, ny
                        self.state.hole_dirty = True
                        self.changed.emit("hole")
                self.update()
                event.accept()
                return
        # hover feedback
        if self.state.planes_edit_mode:
            sel = self.state.selected_plane()
            if sel is not None and self.find_plane_corner_at(pos, sel) is not None:
                self.setCursor(Qt.CursorShape.SizeFDiagCursor if (self.find_plane_corner_at(pos, sel) in ("nw", "se")) else Qt.CursorShape.SizeBDiagCursor)
            elif self.find_plane_at(pos) is not None:
                self.setCursor(Qt.CursorShape.SizeAllCursor)
            else:
                self.setCursor(Qt.CursorShape.ArrowCursor)
            self.update()
            event.accept()
            return
        new_kind = self._update_hover(pos)
        if new_kind != self.hover_kind:
            self.hover_kind = new_kind
            self._apply_hover_cursor()
            self.update()
        elif self.state.shape_edit_mode and new_kind is not None:
            # Ghost point / edge highlight follows the cursor along the edge.
            self.update()
        elif self.state.hole_add_mode:
            self.update()
        event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._panning:
            self.end_pan()
            event.accept()
            return
        self._pan_candidate = False
        if self.drag:
            kind = self.drag.get("kind")
            was_inserted = bool(self.drag.get("inserted"))
            moved = bool(self.drag.get("moved"))
            self.drag = None
            self.hover_kind = self._update_hover(event.position())
            self._apply_hover_cursor()
            self.update()
            if kind == "vertex" and (moved or was_inserted):
                self.changed.emit("shape")
            elif kind == "hole" and moved:
                self.changed.emit("hole")
            self.edit_finished.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        # Double-click empty canvas = fit; never insert two points at once.
        if event.button() == Qt.MouseButton.LeftButton and not self.state.shape_edit_mode and not self._hole_hit(event.position()) and not self._candidate_hit(event.position()):
            self.fit_view()
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self.state.shape_edit_mode:
            # A double-click on an edge should still add exactly one point.
            if self.find_shape_vertex_at(event.position()) is None and self.find_shape_edge_at(event.position()) is not None:
                self.edit_started.emit()
                self.insert_shape_point_at(event.position())
                self.edit_finished.emit()
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self.hover_content = None
        self.hover_kind = None
        if not self._panning and not self.drag:
            self._restore_cursor()
        self.update()
        super().leaveEvent(event)


class PreviewImageWidget(QWidget):
    """Zoomable fit-to-box preview supporting PNG/JPG, SVG, and guide overlays."""

    guide_committed = Signal(str, list, list)
    guide_cancelled = Signal()
    view_changed = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.source_path: str | None = None
        self._image = QImage()
        self._svg = None
        self._image_rect = QRectF()
        self._guides: dict[str, dict] = {}
        self._guide_frame = None
        self._guide_to_norm = None
        self._guide_from_norm = None
        self._guide_enabled = False
        self._pending_axis: str | None = None
        self._pending_p1: list[float] | None = None
        self._cursor_pos: QPointF | None = None
        self._drag_axis: str | None = None
        self._drag_end: int | None = None
        self.view = ViewTransform()
        self._panning = False
        self._pan_candidate = False
        self._pending_click = False
        self._pan_last = QPointF()
        self._press_pos = QPointF()
        self._space_down = False
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumHeight(250)
        self.setSizePolicy(self.sizePolicy().horizontalPolicy().Expanding, self.sizePolicy().verticalPolicy().Expanding)

    # -- content / zoom transform -------------------------------------------

    def _content_size(self) -> tuple[float, float]:
        if self._svg is not None:
            vb = self._svg.viewBoxF()
            if vb.width() <= 0 or vb.height() <= 0:
                vb = QRectF(0, 0, max(1, self._svg.defaultSize().width()), max(1, self._svg.defaultSize().height()))
            return max(1.0, vb.width()), max(1.0, vb.height())
        if not self._image.isNull():
            return float(self._image.width()), float(self._image.height())
        return 0.0, 0.0

    def _fit_scale(self) -> float:
        cw, ch = self._content_size()
        if cw <= 0 or ch <= 0:
            return 1.0
        return ViewTransform.fit_scale(float(self.width()), float(self.height()), cw, ch, 10.0)

    def _scale_origin(self) -> tuple[float, float, float, float, float]:
        cw, ch = self._content_size()
        if cw <= 0 or ch <= 0:
            return 0.0, 0.0, 1.0, 0.0, 0.0
        s = self._fit_scale() * self.view.zoom
        ox, oy = self.view.origin(float(self.width()), float(self.height()), cw, ch, s)
        return cw, ch, s, ox, oy

    def _update_image_rect(self) -> QRectF:
        cw, ch, s, ox, oy = self._scale_origin()
        if cw <= 0 or ch <= 0:
            self._image_rect = QRectF()
        else:
            self._image_rect = QRectF(ox, oy, cw * s, ch * s)
        return self._image_rect

    def _clamp_pan(self) -> None:
        if self.view.zoom <= 1.0001:
            self.view.pan_x = 0.0
            self.view.pan_y = 0.0
            return
        cw, ch = self._content_size()
        if cw <= 0 or ch <= 0:
            return
        s = self._fit_scale() * self.view.zoom
        vw, vh = float(self.width()), float(self.height())
        keep = 64.0
        sw, sh = cw * s, ch * s
        min_x = keep - vw / 2.0 - sw / 2.0
        max_x = vw / 2.0 - keep + sw / 2.0
        min_y = keep - vh / 2.0 - sh / 2.0
        max_y = vh / 2.0 - keep + sh / 2.0
        if min_x > max_x:
            min_x = max_x = 0.0
        if min_y > max_y:
            min_y = max_y = 0.0
        self.view.pan_x = clamp(self.view.pan_x, min_x, max_x)
        self.view.pan_y = clamp(self.view.pan_y, min_y, max_y)

    def _emit_view(self) -> None:
        self.view_changed.emit(float(self.view.zoom))

    def fit_view(self) -> None:
        self.view.reset()
        self._pan_candidate = False
        self._pending_click = False
        self._emit_view()
        self._update_image_rect()
        self.update()

    def zoom_in(self) -> None:
        self.zoom_at(QPointF(self.width() / 2.0, self.height() / 2.0), self.view.zoom * 1.25)

    def zoom_out(self) -> None:
        self.zoom_at(QPointF(self.width() / 2.0, self.height() / 2.0), self.view.zoom / 1.25)

    def zoom_at(self, anchor: QPointF, new_zoom: float) -> None:
        """Set fit-relative zoom keeping the image point under anchor fixed."""
        cw, ch = self._content_size()
        if cw <= 0 or ch <= 0:
            return
        old_zoom = self.view.zoom
        new_zoom = clamp(float(new_zoom), ZOOM_MIN, ZOOM_MAX)
        if abs(new_zoom - old_zoom) < 1e-9:
            return
        vw, vh = float(self.width()), float(self.height())
        fit = self._fit_scale()
        old_s = fit * old_zoom
        new_s = fit * new_zoom
        ox, oy = self.view.origin(vw, vh, cw, ch, old_s)
        cx = (anchor.x() - ox) / max(1e-9, old_s)
        cy = (anchor.y() - oy) / max(1e-9, old_s)
        self.view.zoom = new_zoom
        self.view.pan_x = anchor.x() - (vw / 2.0 + (cx - cw / 2.0) * new_s)
        self.view.pan_y = anchor.y() - (vh / 2.0 + (cy - ch / 2.0) * new_s)
        self._clamp_pan()
        self._emit_view()
        self._update_image_rect()
        self.update()

    def _begin_pan(self, pos: QPointF) -> None:
        self._panning = True
        self._pan_last = QPointF(pos)
        self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def _update_pan(self, pos: QPointF) -> None:
        if not self._panning:
            return
        dx = pos.x() - self._pan_last.x()
        dy = pos.y() - self._pan_last.y()
        self._pan_last = QPointF(pos)
        if self.view.zoom <= 1.0001:
            return
        self.view.pan_x += dx
        self.view.pan_y += dy
        self._clamp_pan()
        self._update_image_rect()
        self.update()

    def _end_pan(self) -> None:
        if self._panning:
            self._panning = False
            self._restore_cursor()

    def wheelEvent(self, event) -> None:  # noqa: N802
        if not self.has_content():
            event.ignore()
            return
        delta = event.angleDelta().y()
        if delta == 0:
            delta = event.pixelDelta().y() * 2.0
        if delta == 0:
            event.ignore()
            return
        factor = 1.0018 ** max(-480.0, min(480.0, float(delta)))
        self.zoom_at(event.position(), self.view.zoom * factor)
        event.accept()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._clamp_pan()
        self._update_image_rect()

    # -- sources / guides ---------------------------------------------------

    def set_source(self, path: str | None) -> None:
        changed = path != self.source_path
        self.source_path = path
        self._image = QImage()
        self._svg = None
        if path:
            if path.lower().endswith(".svg"):
                try:
                    from PySide6.QtSvg import QSvgRenderer

                    renderer = QSvgRenderer(path)
                    if renderer.isValid():
                        self._svg = renderer
                except Exception:
                    self._svg = None
            else:
                self._image = QImage(path)
        if changed:
            self.view.reset()
            self._pan_candidate = False
            self._pending_click = False
            self._emit_view()
        self._clamp_pan()
        self._update_image_rect()
        self.update()

    def set_guides(self, guides: dict[str, dict] | None, *, to_norm=None, from_norm=None, enabled: bool = True) -> None:
        self._guides = {str(k): {"p1": list(v["p1"]), "p2": list(v["p2"]), "length_mm": v.get("length_mm")} for k, v in (guides or {}).items() if isinstance(v, dict)}
        self._guide_to_norm = to_norm
        self._guide_from_norm = from_norm
        self._guide_enabled = bool(enabled and to_norm is not None and from_norm is not None)
        if not self._guide_enabled:
            self._pending_axis = None
            self._pending_p1 = None
            self._drag_axis = None
            self._drag_end = None
            self._pan_candidate = False
            self._pending_click = False
        self._restore_cursor()
        self.update()

    def begin_guide(self, axis: str | None) -> None:
        if not self._guide_enabled:
            return
        axis = str(axis).upper() if axis else None
        self._pending_axis = axis
        self._pending_p1 = None
        self._drag_axis = None
        self._drag_end = None
        self._pan_candidate = False
        self._pending_click = False
        if axis:
            self.setFocus(Qt.FocusReason.OtherFocusReason)
        self._restore_cursor()
        self.update()

    def cancel_guide(self) -> None:
        self._pending_axis = None
        self._pending_p1 = None
        self._drag_axis = None
        self._drag_end = None
        self._pan_candidate = False
        self._pending_click = False
        self._restore_cursor()
        self.update()

    def has_content(self) -> bool:
        return bool(self._svg is not None or not self._image.isNull())

    def _norm_from_pos(self, pos: QPointF) -> tuple[float, float] | None:
        rect = self._update_image_rect()
        if rect.width() <= 1 or rect.height() <= 1:
            return None
        if not rect.contains(pos):
            return None
        return (pos.x() - rect.x()) / rect.width(), (pos.y() - rect.y()) / rect.height()

    def _plane_from_norm(self, norms: list[tuple[float, float]]) -> list[list[float]]:
        if self._guide_from_norm is None:
            return []
        return [list(p) for p in self._guide_from_norm(norms)]

    def _norms_from_plane(self, pts: list[list[float]]) -> list[tuple[float, float]]:
        if self._guide_to_norm is None:
            return []
        return [(float(u), float(v)) for u, v in self._guide_to_norm(pts)]

    def _widget_from_norm(self, norm: tuple[float, float]) -> QPointF | None:
        rect = self._update_image_rect()
        if rect.width() <= 1 or rect.height() <= 1:
            return None
        return QPointF(rect.x() + norm[0] * rect.width(), rect.y() + norm[1] * rect.height())

    def _endpoint_at(self, pos: QPointF) -> tuple[str, int] | None:
        best: tuple[float, str, int] | None = None
        for axis, g in self._guides.items():
            norms = self._norms_from_plane([g["p1"], g["p2"]])
            for end, norm in enumerate(norms):
                wp = self._widget_from_norm(norm)
                if wp is None:
                    continue
                d = math.hypot(wp.x() - pos.x(), wp.y() - pos.y())
                if d <= 12.0 and (best is None or d < best[0]):
                    best = (d, axis, end)
        return None if best is None else (best[1], best[2])

    def _restore_cursor(self) -> None:
        if self._panning or self._drag_axis is not None:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif self._guide_enabled and self._pending_axis:
            self.setCursor(Qt.CursorShape.CrossCursor)
        elif self._guide_enabled and not self._image.isNull() and self._cursor_pos is not None and self._endpoint_at(self._cursor_pos) is not None:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def _place_guide_point(self, norm: tuple[float, float]) -> None:
        mm = self._plane_from_norm([norm])
        if not mm:
            return
        if self._pending_p1 is None:
            self._pending_p1 = mm[0]
            self.update()
            return
        axis = self._pending_axis
        if axis is None:
            return
        p1 = list(self._pending_p1)
        p2 = mm[0]
        self._pending_axis = None
        self._pending_p1 = None
        self._restore_cursor()
        self.update()
        self.guide_committed.emit(axis, p1, p2)

    # -- mouse / keyboard ---------------------------------------------------

    def mousePressEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        self._cursor_pos = pos
        if event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton) or (
            event.button() == Qt.MouseButton.LeftButton and self._space_down
        ):
            if self.has_content():
                self._begin_pan(pos)
                event.accept()
                return
            super().mousePressEvent(event)
            return
        if event.button() != Qt.MouseButton.LeftButton or not self.has_content():
            super().mousePressEvent(event)
            return
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        if self._guide_enabled and not self._image.isNull():
            norm = self._norm_from_pos(pos)
            if norm is not None:
                if self._pending_axis:
                    # Defer placing the point to release so a drag can pan.
                    self._pan_candidate = True
                    self._pending_click = True
                    self._press_pos = QPointF(pos)
                    event.accept()
                    return
                hit = self._endpoint_at(pos)
                if hit is not None:
                    self._drag_axis, self._drag_end = hit
                    self._pan_candidate = False
                    self._pending_click = False
                    self._restore_cursor()
                    self.update()
                    event.accept()
                    return
        self._pan_candidate = True
        self._pending_click = False
        self._press_pos = QPointF(pos)
        event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        self._cursor_pos = pos
        if self._panning:
            self._update_pan(pos)
            event.accept()
            return
        if self._pan_candidate and (pos - self._press_pos).manhattanLength() > 3:
            self._begin_pan(self._press_pos)
            self._pan_candidate = False
            self._pending_click = False
            self._update_pan(pos)
            event.accept()
            return
        if self._drag_axis is not None and self._drag_end is not None:
            norm = self._norm_from_pos(pos)
            if norm is not None:
                mm = self._plane_from_norm([norm])
                if mm:
                    g = self._guides.get(self._drag_axis)
                    if g is not None:
                        g["p1" if self._drag_end == 0 else "p2"] = mm[0]
                        self.update()
            event.accept()
            return
        if self._guide_enabled and self._pending_axis:
            self._restore_cursor()
            self.update()
            event.accept()
            return
        if self._guide_enabled:
            self._restore_cursor()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        if event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            if self._panning:
                self._end_pan()
                event.accept()
                return
            super().mouseReleaseEvent(event)
            return
        if event.button() != Qt.MouseButton.LeftButton:
            super().mouseReleaseEvent(event)
            return
        if self._panning:
            self._update_pan(pos)
            self._end_pan()
            event.accept()
            return
        if self._pan_candidate:
            self._pan_candidate = False
            pending_click = self._pending_click
            self._pending_click = False
            if pending_click and self._guide_enabled and self._pending_axis:
                norm = self._norm_from_pos(pos)
                if norm is not None:
                    self._place_guide_point(norm)
            event.accept()
            return
        if self._drag_axis is not None and self._drag_end is not None:
            axis = self._drag_axis
            self._drag_axis = None
            self._drag_end = None
            self._restore_cursor()
            g = self._guides.get(axis)
            if g is not None:
                self.guide_committed.emit(axis, list(g["p1"]), list(g["p2"]))
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        key = event.key()
        if key == Qt.Key.Key_Escape and (self._pending_axis or self._drag_axis or self._pan_candidate):
            self.cancel_guide()
            self.guide_cancelled.emit()
            event.accept()
            return
        if key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.zoom_in()
            event.accept()
            return
        if key == Qt.Key.Key_Minus:
            self.zoom_out()
            event.accept()
            return
        if key in (Qt.Key.Key_0, Qt.Key.Key_F):
            self.fit_view()
            event.accept()
            return
        if key == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_down = True
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_down = False
            self._pan_candidate = False
            if not self._panning:
                self._restore_cursor()
            event.accept()
            return
        super().keyReleaseEvent(event)

    def focusOutEvent(self, event) -> None:  # noqa: N802
        self._space_down = False
        super().focusOutEvent(event)

    def _paint_guides(self, p: QPainter) -> None:
        if not self._guides and not self._pending_axis:
            return
        image_rect = self._update_image_rect()
        viewport = QRectF(self.rect()).adjusted(2.0, 2.0, -2.0, -2.0)
        label_bounds = image_rect.intersected(viewport)
        if label_bounds.width() < 80.0 or label_bounds.height() < 30.0:
            label_bounds = viewport
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        for axis, g in list(self._guides.items()):
            norms = self._norms_from_plane([g["p1"], g["p2"]])
            if len(norms) != 2:
                continue
            w0, w1 = self._widget_from_norm(norms[0]), self._widget_from_norm(norms[1])
            if w0 is None or w1 is None:
                continue
            color = QColor(AXIS_COLORS.get(axis, "#f8fafc"))
            active = self._drag_axis == axis
            casing = QPen(QColor(7, 16, 28, 190), 5.0 if active else 4.4)
            casing.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(casing)
            p.drawLine(w0, w1)
            line_pen = QPen(color, 2.6 if active else 2.0)
            line_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(line_pen)
            p.drawLine(w0, w1)
            for wp in (w0, w1):
                p.setPen(QPen(QColor("#07101c"), 2.0))
                p.setBrush(color)
                p.drawEllipse(wp, 5.4 if active else 4.6, 5.4 if active else 4.6)
            length = g.get("length_mm")
            label = f"{axis} · {float(length):g} mm" if length not in (None, "") else axis
            font = QFont(self.font())
            font.setPixelSize(9)
            font.setBold(True)
            fm = QFontMetricsF(font)
            pw, ph = fm.horizontalAdvance(label) + 10.0, 15.0
            mid = QPointF((w0.x() + w1.x()) / 2.0, (w0.y() + w1.y()) / 2.0)
            if abs(w1.x() - w0.x()) >= abs(w1.y() - w0.y()):
                px = mid.x() - pw / 2.0
                py = mid.y() - ph - 6.0
                if py < label_bounds.top() + 2.0:
                    py = mid.y() + 6.0
            else:
                px = mid.x() + 8.0
                if px + pw > label_bounds.right() - 2.0:
                    px = mid.x() - pw - 8.0
                py = mid.y() - ph / 2.0
            px = max(label_bounds.left() + 2.0, min(px, label_bounds.right() - pw - 2.0))
            py = max(label_bounds.top() + 2.0, min(py, label_bounds.bottom() - ph - 2.0))
            pill = QRectF(px, py, pw, ph)
            p.setPen(QPen(QColor(color.red(), color.green(), color.blue(), 150), 1.0))
            p.setBrush(QColor(7, 16, 28, 235))
            p.drawRoundedRect(pill, 4.5, 4.5)
            p.setPen(color)
            p.setFont(font)
            p.drawText(pill, Qt.AlignmentFlag.AlignCenter, label)
        if self._pending_axis and self._pending_p1 is not None:
            norms = self._norms_from_plane([self._pending_p1])
            w0 = self._widget_from_norm(norms[0]) if norms else None
            if w0 is not None:
                color = QColor(AXIS_COLORS.get(self._pending_axis, "#f8fafc"))
                if self._cursor_pos is not None:
                    casing = QPen(QColor(7, 16, 28, 180), 4.2, Qt.PenStyle.DashLine)
                    casing.setDashPattern([4.0, 4.0])
                    p.setPen(casing)
                    p.drawLine(w0, self._cursor_pos)
                    pen = QPen(color, 2.0, Qt.PenStyle.DashLine)
                    pen.setDashPattern([4.0, 4.0])
                    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                    p.setPen(pen)
                    p.drawLine(w0, self._cursor_pos)
                p.setPen(QPen(QColor("#07101c"), 2.0))
                p.setBrush(color)
                p.drawEllipse(w0, 5.2, 5.2)
        p.restore()
        if self._pending_axis:
            color = QColor(AXIS_COLORS.get(self._pending_axis, "#f8fafc"))
            phase = "second" if self._pending_p1 is not None else "first"
            text = f"{self._pending_axis} guide · click {phase} point · Esc cancels"
            font = QFont(self.font())
            font.setPixelSize(10)
            font.setBold(True)
            fm = QFontMetricsF(font)
            chip = QRectF(14.0, 14.0, fm.horizontalAdvance(text) + 28.0, 22.0)
            p.save()
            p.setPen(QPen(QColor(color.red(), color.green(), color.blue(), 150), 1.0))
            p.setBrush(QColor(7, 16, 28, 232))
            p.drawRoundedRect(chip, 6.0, 6.0)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(color)
            p.drawEllipse(QPointF(chip.left() + 10.0, chip.center().y()), 3.0, 3.0)
            p.setPen(QColor("#e8f0fb"))
            p.setFont(font)
            p.drawText(chip.adjusted(18.0, 0.0, -6.0, 0.0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)
            p.restore()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.fillRect(self.rect(), QColor("#07101c"))
        if self.width() <= 20 or self.height() <= 20:
            p.end()
            return
        target = self._update_image_rect()
        if self._svg is not None:
            self._svg.render(p, target)
        elif not self._image.isNull():
            p.drawImage(target, self._image)
            self._paint_guides(p)
        else:
            self._image_rect = QRectF()
            p.setPen(QColor(MUTED))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Nothing to preview yet")
        p.end()

    @staticmethod
    def _fit_rect(avail: QRectF, w: float, h: float) -> QRectF:
        scale = min(avail.width() / max(w, 1e-9), avail.height() / max(h, 1e-9))
        tw, th = w * scale, h * scale
        return QRectF(avail.center().x() - tw / 2.0, avail.center().y() - th / 2.0, tw, th)
