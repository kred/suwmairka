"""Widget-level tests for the custom-painted Qt canvases (offscreen)."""

from __future__ import annotations

import math
import uuid
from pathlib import Path

import pytest
from PIL import Image
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt, QUrl
from PySide6.QtGui import QColor, QImage, QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QApplication

from suwmairka.qtapp.canvases import (
    BoardCanvas,
    PreviewImageWidget,
    SHAPE_EDGE_HIT_PX,
    SHAPE_VERTEX_HALF_PX,
    SHAPE_VERTEX_HIT_PX,
    ZOOM_MAX,
    ZOOM_MIN,
    insert_point_on_edge,
    nearest_edge_mm,
)
from suwmairka.plane_project import PlaneProject
from suwmairka.qtapp.state import HoleDraft
from suwmairka.qtapp.view_state import ViewState

ROOT = Path(__file__).resolve().parents[1]


def _send_mouse(widget, etype: QEvent.Type, pos: QPointF, button: Qt.MouseButton, buttons: Qt.MouseButton) -> None:
    glob = QPointF(widget.mapToGlobal(QPoint(int(round(pos.x())), int(round(pos.y())))))
    ev = QMouseEvent(etype, QPointF(pos), glob, button, buttons, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(widget, ev)
    QApplication.processEvents()


def _hover(widget, pos: QPointF) -> None:
    _send_mouse(widget, QEvent.Type.MouseMove, pos, Qt.MouseButton.NoButton, Qt.MouseButton.NoButton)


def _click(widget, pos: QPointF) -> None:
    _send_mouse(widget, QEvent.Type.MouseButtonPress, pos, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton)
    _send_mouse(widget, QEvent.Type.MouseButtonRelease, pos, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton)


def _wheel(widget, pos: QPointF, delta: int) -> None:
    glob = QPointF(widget.mapToGlobal(QPoint(int(round(pos.x())), int(round(pos.y())))))
    ev = QWheelEvent(
        QPointF(pos), glob, QPoint(0, 0), QPoint(0, delta),
        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False,
    )
    QApplication.sendEvent(widget, ev)
    QApplication.processEvents()


def _make_board(qapp) -> tuple[ViewState, BoardCanvas]:
    project = PlaneProject(ROOT / ".tmp" / "test_qt_canvas" / uuid.uuid4().hex, width_mm=100.0, depth_mm=65.0, height_mm=20.0)
    view = {
        "id": "V1",
        "role": "top",
        "outline_mm": [[0.0, 0.0], [100.0, 0.0], [100.0, 65.0], [0.0, 65.0]],
        "board": {
            "outline_kind": "polygon",
            "width_mm": 100.0,
            "height_mm": 65.0,
            "holes": [{"id": "H1", "x_mm": 20.0, "y_mm": 20.0, "diameter_mm": 3.0, "source": "detected"}],
        },
        "features": [],
    }
    state = ViewState(project, view)
    state.result = {
        "board": {
            "width_mm": 100.0,
            "height_mm": 65.0,
            "outline_kind": "polygon",
            "outline_mm": view["outline_mm"],
        },
        "holes": view["board"]["holes"],
        "hole_candidates": [{"id": "H1", "x_mm": 20.0, "y_mm": 20.0, "diameter_mm": 3.0, "accepted": True}],
    }
    state.shape_draft = [[0.0, 0.0], [100.0, 0.0], [100.0, 65.0], [0.0, 65.0]]
    state.shape_edit_mode = True
    canvas = BoardCanvas(state)
    canvas.resize(820, 540)
    canvas.show()
    qapp.processEvents()
    canvas.refresh_geometry(reset_view=True)
    qapp.processEvents()
    return state, canvas


def test_shape_edge_geometry_helpers() -> None:
    poly = [[0.0, 0.0], [100.0, 0.0], [100.0, 65.0], [0.0, 65.0]]
    idx, pt, d = nearest_edge_mm((55.0, -5.0), poly)
    assert idx == 0 and pt[0] == pytest.approx(55.0) and pt[1] == pytest.approx(0.0) and d == pytest.approx(5.0)
    new_poly = insert_point_on_edge(poly, 0, (55.123, -0.004))
    assert len(new_poly) == 5
    assert new_poly[1] == [55.12, 0.0]
    # closing edge (last -> first)
    idx, pt, _ = nearest_edge_mm((-3.0, 30.0), poly)
    assert idx == 3 and pt == (0.0, 30.0)


def test_board_canvas_click_edge_insert_zoom_precision_and_drag(qapp) -> None:
    state, canvas = _make_board(qapp)
    try:
        # Constants: small handles (8 px across) vs separate screen hit radii.
        assert SHAPE_VERTEX_HALF_PX * 2 == 8.0
        assert SHAPE_VERTEX_HIT_PX == 11.0
        assert SHAPE_EDGE_HIT_PX == 8.0

        # Hover the top edge: cyan edge highlight + ghost plus state.
        top_mid = canvas.to_widget(50.0, 0.0)
        _hover(canvas, top_mid)
        assert canvas.hover_kind is not None and canvas.hover_kind[0] == "edge"
        assert canvas.hover_kind[1] == 0
        assert abs(canvas.hover_kind[2][1]) < 1e-6

        # Single click on the line inserts exactly one vertex at the projection.
        _click(canvas, top_mid)
        assert len(state.shape_draft) == 5
        assert state.selected_shape_vertex == 1
        assert state.shape_dirty is True
        p = state.shape_draft[1]
        assert abs(p[1]) <= 0.01
        assert abs(p[0] - 50.0) <= 0.15  # integer widget pixel rounding only
        inserted = list(p)

        # Clicking the next vertex selects it and does not insert another point.
        v2 = canvas.to_widget(100.0, 0.0)
        _click(canvas, v2)
        assert len(state.shape_draft) == 5
        assert state.selected_shape_vertex == 2

        # Zoom is anchored under the pointer (wheel + programmatic) and clamped.
        focus = canvas.to_widget(inserted[0], inserted[1])
        before = canvas.to_content(focus)
        _wheel(canvas, focus, 240)
        assert 1.3 < canvas.view.zoom < 2.0
        after_wheel = canvas.to_content(focus)
        assert math.hypot(after_wheel[0] - before[0], after_wheel[1] - before[1]) < 1e-6
        canvas.zoom_at(focus, 8.0)
        after = canvas.to_content(focus)
        assert canvas.view.zoom == 8.0
        assert math.hypot(after[0] - before[0], after[1] - before[1]) < 1e-6
        canvas.zoom_at(focus, 999.0)
        assert canvas.view.zoom == ZOOM_MAX == 16.0
        canvas.zoom_at(focus, 0.01)
        assert canvas.view.zoom == ZOOM_MIN == 1.0
        assert canvas.view.pan_x == 0.0 and canvas.view.pan_y == 0.0

        # Hit targets are constant screen pixels at high zoom.
        canvas.zoom_at(canvas.to_widget(50.0, 32.5), 8.0)
        v0 = canvas.to_widget(0.0, 0.0)
        assert canvas.find_shape_vertex_at(QPointF(v0.x() + 9.0, v0.y())) == 0
        assert canvas.find_shape_vertex_at(QPointF(v0.x() + 14.0, v0.y())) is None
        edge_mid = canvas.to_widget(25.0, 0.0)
        assert canvas.find_shape_edge_at(QPointF(edge_mid.x(), edge_mid.y() + 6.0)) is not None
        assert canvas.find_shape_edge_at(QPointF(edge_mid.x(), edge_mid.y() + 12.0)) is None

        # Clicking near the zoomed line inserts a precisely projected point.
        near_edge = QPointF(edge_mid.x(), edge_mid.y() + 5.0)
        _hover(canvas, near_edge)
        assert canvas.hover_kind is not None and canvas.hover_kind[0] == "edge"
        _click(canvas, near_edge)
        assert len(state.shape_draft) == 6
        newest_idx = state.selected_shape_vertex
        assert newest_idx is not None
        newest = list(state.shape_draft[newest_idx])
        assert abs(newest[1]) <= 0.01
        assert abs(newest[0] - 25.0) <= 0.2

        # Tiny jitter around a click must not move the point; a real drag does.
        center = canvas.to_widget(newest[0], newest[1])
        _send_mouse(canvas, QEvent.Type.MouseButtonPress, center, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton)
        _send_mouse(canvas, QEvent.Type.MouseMove, QPointF(center.x() + 1.0, center.y() + 1.0), Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton)
        _send_mouse(canvas, QEvent.Type.MouseButtonRelease, QPointF(center.x() + 1.0, center.y() + 1.0), Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton)
        assert state.shape_draft[newest_idx] == newest

        scale = canvas.scale()
        target = QPointF(center.x() + 24.0, center.y() + 16.0)
        _send_mouse(canvas, QEvent.Type.MouseButtonPress, center, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton)
        _send_mouse(canvas, QEvent.Type.MouseMove, target, Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton)
        _send_mouse(canvas, QEvent.Type.MouseButtonRelease, target, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton)
        moved = state.shape_draft[newest_idx]
        assert abs((moved[0] - newest[0]) - 24.0 / scale) < 0.02
        assert abs((moved[1] - newest[1]) - 16.0 / scale) < 0.02

        # Fit restores fit view and clears pan.
        canvas.fit_view()
        assert canvas.view.zoom == 1.0 and canvas.view.pan_x == 0.0 and canvas.view.pan_y == 0.0
    finally:
        canvas.close()


def test_board_canvas_live_invalid_outline_styling_and_arrow_nudge(qapp) -> None:
    state, canvas = _make_board(qapp)
    try:
        state.shape_draft.append([50.0, 30.0])  # interior test vertex V5
        state.selected_shape_vertex = 4
        canvas.set_validation_error("Outline edges cross each other — adjust the points.")
        assert canvas.validation_error is not None
        # Arrow nudge is 0.10 mm; Shift = 1.0 mm; Alt = 0.01 mm (tested through key events).
        from PySide6.QtGui import QKeyEvent

        old = list(state.shape_draft[4])
        QApplication.sendEvent(canvas, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier))
        assert abs(state.shape_draft[4][0] - (old[0] + 0.1)) < 1e-6
        QApplication.sendEvent(canvas, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Down, Qt.KeyboardModifier.ShiftModifier))
        assert abs(state.shape_draft[4][1] - (old[1] + 1.0)) < 1e-6
        QApplication.sendEvent(canvas, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Left, Qt.KeyboardModifier.AltModifier))
        assert abs(state.shape_draft[4][0] - (old[0] + 0.09)) < 1e-6
        # Tab cycles selected vertices.
        QApplication.sendEvent(canvas, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Tab, Qt.KeyboardModifier.NoModifier))
        assert state.selected_shape_vertex == 0
    finally:
        canvas.close()


def test_preview_widget_zoom_pan_and_guide_click_at_zoom(qapp, tmp_path: Path) -> None:
    img = tmp_path / "preview.png"
    Image.new("RGB", (400, 200), (40, 120, 80)).save(img)
    widget = PreviewImageWidget()
    widget.resize(500, 300)
    widget.show()
    qapp.processEvents()
    try:
        widget.set_source(str(img))
        to_norm = lambda pts: [(p[0] / 100.0, p[1] / 50.0) for p in pts]
        from_norm = lambda pts: [[p[0] * 100.0, p[1] * 50.0] for p in pts]
        widget.set_guides({}, to_norm=to_norm, from_norm=from_norm, enabled=True)
        qapp.processEvents()
        assert widget.view.zoom == 1.0

        # Wheel zoom anchors the content point under the pointer; programmatic
        # zoom is clamped to the same limits as the outline editor.
        anchor = QPointF(210.0, 160.0)
        before = widget._norm_from_pos(anchor)
        assert before is not None
        _wheel(widget, anchor, 240)
        assert 1.3 < widget.view.zoom < 2.0
        after = widget._norm_from_pos(anchor)
        assert after is not None
        assert math.hypot(after[0] - before[0], after[1] - before[1]) < 1e-6
        widget.zoom_at(anchor, 999.0)
        assert widget.view.zoom == ZOOM_MAX == 16.0
        widget.zoom_at(anchor, 0.01)
        assert widget.view.zoom == ZOOM_MIN == 1.0

        # Draw a guide by clicking two landmarks while zoomed, and verify the
        # plane coordinates are still recovered precisely.
        widget.zoom_at(QPointF(250.0, 150.0), 1.5)
        got: list[tuple[str, list, list]] = []
        widget.guide_committed.connect(lambda ax, p1, p2: got.append((ax, p1, p2)))
        widget.begin_guide("X")
        w0 = widget._widget_from_norm(to_norm([[20.0, 25.0]])[0])
        w1 = widget._widget_from_norm(to_norm([[80.0, 25.0]])[0])
        assert w0 is not None and w1 is not None
        assert 0 <= w0.x() <= widget.width() and 0 <= w1.x() <= widget.width()
        _click(widget, w0)
        _click(widget, w1)
        qapp.processEvents()
        assert len(got) == 1 and got[0][0] == "X"
        assert got[0][1][0] == pytest.approx(20.0, abs=0.5)
        assert got[0][2][0] == pytest.approx(80.0, abs=0.5)

        # Left-drag on empty canvas pans without committing a guide when zoomed.
        widget.set_guides(
            {"X": {"p1": got[0][1], "p2": got[0][2], "length_mm": None}},
            to_norm=to_norm, from_norm=from_norm, enabled=True,
        )
        pan_before = widget.view.pan_x
        start = QPointF(30.0, 30.0)
        end = QPointF(start.x() + 24.0, start.y() + 12.0)
        _send_mouse(widget, QEvent.Type.MouseButtonPress, start, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton)
        _send_mouse(widget, QEvent.Type.MouseMove, end, Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton)
        _send_mouse(widget, QEvent.Type.MouseButtonRelease, end, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton)
        qapp.processEvents()
        assert widget.view.pan_x != pytest.approx(pan_before)
        assert len(got) == 1

        widget.fit_view()
        assert widget.view.zoom == 1.0 and widget.view.pan_x == 0.0 and widget.view.pan_y == 0.0
    finally:
        widget.close()


def test_plane3d_preview_draws_straddling_part_above_and_below_pcb(qapp) -> None:
    from suwmairka.qtapp.view3d import Plane3DWidget

    base_scene = {
        "width_mm": 55.0, "depth_mm": 18.0, "height_mm": 12.0,
        "board_thickness_mm": 1.6, "board_top_z_mm": 0.0,
        "outline_mm": [[0.0, 0.0], [55.0, 0.0], [55.0, 18.0], [0.0, 18.0]],
        "holes": [],
    }
    part = {
        "x_mm": 10.0, "y_mm": -6.0, "w_mm": 14.0, "h_mm": 6.0, "height_mm": 8.0,
        "kind": "connector", "label": "USB-A", "color": "#f97316", "side": "top",
    }
    widget = Plane3DWidget()
    widget.resize(480, 360)
    widget.yaw_deg, widget.elev_deg = 0.0, 0.0

    def render(scene_part):
        widget.set_project_scene({**base_scene, "parts": [scene_part]})
        img = QImage(480, 360, QImage.Format.Format_RGB32)
        img.fill(QColor("#07101c"))
        widget.render(img)
        return img

    def orange_near(img, point) -> bool:
        px, py = int(round(point.x())), int(round(point.y()))
        for dx in range(-4, 5):
            for dy in range(-4, 5):
                c = img.pixelColor(px + dx, py + dy)
                if c.red() > 70 and c.red() > c.green() + 30 and c.green() > c.blue():
                    return True
        return False

    crossing = {**part, "z_min_mm": -4.0, "z_max_mm": 4.0}
    img_cross = render(crossing)
    scale, origin = widget._project_fit()
    bottom_pt, _ = widget._project(17.0, -6.0, -3.0, origin, scale)
    middle_pt, _ = widget._project(17.0, -6.0, -0.8, origin, scale)
    top_pt, _ = widget._project(17.0, -6.0, 3.0, origin, scale)
    assert orange_near(img_cross, bottom_pt), "crossing part should render below the PCB"
    assert orange_near(img_cross, middle_pt), "straddling part should be one continuous block through PCB level"
    assert orange_near(img_cross, top_pt), "crossing part should render above the PCB"

    top_only = {**part, "side": "top", "height_mm": 4.0}
    img_top = render(top_only)
    scale2, origin2 = widget._project_fit()
    bottom_pt2, _ = widget._project(17.0, -6.0, -3.0, origin2, scale2)
    assert not orange_near(img_top, bottom_pt2)


def test_enclosure_box_z_bounds_use_floor_and_include_underside() -> None:
    from suwmairka.qtapp.view3d import enclosure_z_bounds

    # Board top at +2 mm inside a 12 mm enclosure: box is 0..12, not 2..14.
    assert enclosure_z_bounds([], top_z=2.0, bot_z=0.4, height_mm=12.0) == pytest.approx((0.0, 12.0))
    # With board_top_z=0 the PCB slab hangs below z=0; the floor shifts down
    # while the ceiling stays at the configured 12 mm height.
    assert enclosure_z_bounds([], top_z=0.0, bot_z=-1.6, height_mm=12.0) == pytest.approx((-1.6, 12.0))
    # A connector extending below the PCB pulls the box floor down as well,
    # but does not clip the configured ceiling.
    parts = [{"side": "top", "height_mm": 7.4, "z_min_mm": -3.4, "z_max_mm": 4.0}]
    floor, top = enclosure_z_bounds(parts, top_z=0.0, bot_z=-1.6, height_mm=12.0)
    assert floor == pytest.approx(-3.4)
    assert top == pytest.approx(12.0)
    assert floor < -1.6 and top > 4.0
    # A part taller than the configured enclosure raises the ceiling to enclose it.
    tall = [{"side": "top", "height_mm": 15.0, "z_min_mm": 0.0, "z_max_mm": 15.0}]
    assert enclosure_z_bounds(tall, top_z=0.0, bot_z=-1.6, height_mm=12.0) == pytest.approx((-1.6, 15.0))
