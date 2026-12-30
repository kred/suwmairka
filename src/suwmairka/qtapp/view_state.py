"""Adapter exposing a PlaneProject view to the BoardCanvas editor."""

from __future__ import annotations

from typing import Any

from ..plane_project import OUTLINE_EDIT_MARGIN_MM, PLANE_PAD_MM, PLAN_ROLES, PlaneProject, plane_dims, rectangle_outline
from ..shape import point_in_polygon
from .state import HoleDraft


class ViewState:
    """Adapter for one PlaneProject view (top/bottom/front/back/left/right)."""

    def __init__(self, project: PlaneProject, view: dict[str, Any]) -> None:
        self.project = project
        self.view = view
        self.result: dict[str, Any] = {"board": {"outline_kind": "polygon"}}
        self.hole_draft: list[HoleDraft] = []
        self.selected_hole_id: str | None = None
        self.hole_add_mode = False
        self.hole_dirty = False
        self.hole_saved = True
        self.show_all_detected = False
        self.shape_edit_mode = False
        self.shape_dirty = False
        self.shape_add_mode = False
        self.planes_edit_mode = False
        self.plane_dirty = False
        self.selected_plane_id: str | None = None
        self.selected_shape_vertex: int | None = None
        self.plane_draft: list[dict[str, Any]] = []
        self.shape_draft: list[list[float]] = []
        self.zoom = 1.0
        self.hide_plane_hint = True
        self.load_view(view)

    def load_view(self, view: dict[str, Any]) -> None:
        self.view = view
        local_w, local_h = plane_dims(view.get("role", "top"), self.project.width_mm, self.project.depth_mm, self.project.height_mm)
        outline = view.get("outline_mm") or rectangle_outline(local_w, local_h)
        board = view.get("board") if isinstance(view.get("board"), dict) else {}
        if view.get("role") in PLAN_ROLES:
            holes = board.get("holes") or []
            self.hole_draft = [
                HoleDraft(str(h.get("id", f"H{i+1}")), float(h.get("x_mm", 0.0)), float(h.get("y_mm", 0.0)), float(h.get("diameter_mm", 2.0)), str(h.get("source") or "detected"))
                for i, h in enumerate(holes)
            ]
            self.result = {
                "board": dict(board),
                "hole_candidates": [dict(c) for c in (board.get("hole_candidates") or []) if isinstance(c, dict)],
            }
        else:
            self.hole_draft = []
            self.result = {"board": {"outline_kind": "polygon"}}
        self.selected_hole_id = None
        self.hole_add_mode = False
        self.hole_dirty = False
        self.shape_draft = [[float(p[0]), float(p[1])] for p in outline]
        self.plane_draft = [dict(f) for f in (view.get("features") or [])]
        self.shape_dirty = False
        self.plane_dirty = False
        self.selected_shape_vertex = None
        self.selected_plane_id = None
        self.shape_add_mode = False

    def board_dims(self) -> tuple[float, float]:
        return plane_dims(self.view.get("role", "top"), self.project.width_mm, self.project.depth_mm, self.project.height_mm)

    def outline_edit_bounds(self) -> tuple[float, float, float, float]:
        """Allowed outline vertex bounds (includes the padded photo margin)."""
        w, h = self.board_dims()
        v = self.view
        origin = v.get("padded_origin_mm") or []
        size = v.get("padded_size_mm") or []
        if len(origin) == 2 and len(size) == 2:
            try:
                x0, y0 = float(origin[0]), float(origin[1])
                sw, sh = float(size[0]), float(size[1])
                if sw > 1.0 and sh > 1.0:
                    return x0, y0, x0 + sw, y0 + sh
            except (TypeError, ValueError):
                pass
        m = max(OUTLINE_EDIT_MARGIN_MM, PLANE_PAD_MM)
        return -m, -m, w + m, h + m

    def board_outline(self) -> list[list[float]]:
        w, h = self.board_dims()
        outline = self.view.get("outline_mm") or rectangle_outline(w, h)
        return [[float(p[0]), float(p[1])] for p in outline]

    def active_outline(self) -> list[list[float]]:
        if self.shape_edit_mode and len(self.shape_draft) >= 3:
            return [[float(p[0]), float(p[1])] for p in self.shape_draft]
        return self.board_outline()

    def point_in_board(self, x: float, y: float) -> bool:
        w, h = self.board_dims()
        if 0.0 <= x <= w and 0.0 <= y <= h:
            return True
        return point_in_polygon(x, y, self.active_outline())

    def selected_plane(self) -> dict[str, Any] | None:
        for f in self.plane_draft:
            if str(f.get("id")) == self.selected_plane_id:
                return f
        return None

    def selected_hole(self) -> HoleDraft | None:
        return next((h for h in self.hole_draft if h.id == self.selected_hole_id), None)

    def new_manual_hole_id(self) -> str:
        used = {str(h.id) for h in self.hole_draft}
        n = 1
        while f"M{n}" in used:
            n += 1
        return f"M{n}"
