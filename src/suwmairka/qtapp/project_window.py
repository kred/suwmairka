"""Multi-step Suwmairka project window.

  1 Photos  -> import top/bottom/front/right/left/back photos
  2 Analyze -> cleaned previews, auto/manual plane roles, LLM hints, checklist
  3 Outline -> fused detailed top/bottom outline + editable side silhouettes,
               FR4 thickness/dimensions
  4 Parts & holes -> connector/part boxes, projected wall cutouts, PCB holes
  5 Export  -> 3D/2D preview, summary, folder of CAD and 3D-print files

Uses PlaneProject for processing and BoardCanvas / Plane3DWidget for editing
and previews.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import time

from PySide6.QtCore import QRectF, QSignalBlocker, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QFont, QFontMetrics, QIcon, QImageReader, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QCheckBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from ..axis_guides import (
    AXIS_COLORS,
    ROLE_LOCAL_AXES,
    plane_to_preview_norm,
    preview_norm_to_plane,
    reference_length,
)
from ..plane_project import OUTLINE_EDIT_MARGIN_MM, PLANE_PAD_MM, PLAN_ROLES, ROLES, SIDE_ROLES, PlaneProject, measure_outline_mm, plane_dims
from ..planes import ALLOWED_KINDS, OVERHANG_LIMIT_MM
from .analysis_worker import AnalysisWorker, select_llm_views
from .canvases import BoardCanvas, PreviewImageWidget
from .view_state import ViewState
from .state import HoleDraft
from .theme import ACCENT, CYAN, MUTED, repolish
from .view3d import Plane3DWidget, ValidationView2D
from .widgets import ZoomControls, make_button, make_label, make_separator

STEP_LABELS = ["1 Photos", "2 Analyze", "3 Outline", "4 Parts & holes", "5 Export"]


@dataclass
class _HistoryEntry:
    label: str
    state: str
    files: dict[str, bytes | None] = field(default_factory=dict)
    coalesce_key: str | None = None
    stamp: float = 0.0


_MAX_HISTORY = 20


class _PartRowDelegate(QStyledItemDelegate):
    """Two-line row layout for the physical parts list.

    The item's plain text stays intact (used by tests and copy); this delegate
    renders the label, the views where the part appears, and hidden/current-view
    status with a calm hierarchy.  Internal member IDs live in the tooltip.
    """

    ROW_HEIGHT = 44

    def sizeHint(self, option, index) -> QSize:  # noqa: N802
        return QSize(0, self.ROW_HEIGHT)

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        data = index.data(Qt.ItemDataRole.UserRole) or {}
        disabled = bool(data.get("disabled"))
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        rect = QRectF(option.rect).adjusted(2.0, 2.0, -2.0, -2.0)

        if selected:
            painter.setPen(QPen(QColor("#2b6f99"), 1.0))
            painter.setBrush(QColor("#173a52"))
            painter.drawRoundedRect(rect, 7.0, 7.0)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#64748b" if disabled else CYAN))
            painter.drawRoundedRect(
                QRectF(rect.left() + 3.0, rect.top() + 7.0, 3.0, rect.height() - 14.0),
                1.5, 1.5,
            )
        elif hovered:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#0f1e30"))
            painter.drawRoundedRect(rect, 7.0, 7.0)

        left = rect.left() + (11.0 if selected else 8.0)
        right = rect.right() - 7.0
        base_font = QFont(option.font)

        # Right-side status chip: only disabled parts carry a chip.
        chip_text = "HIDDEN" if disabled else ""
        chip_fg, chip_bg, chip_border = "#94a3b8", "#141f2f", "#334358"
        chip_w = 0.0
        if chip_text:
            chip_font = QFont(base_font)
            chip_font.setPixelSize(9)
            chip_font.setBold(True)
            chip_fm = QFontMetrics(chip_font)
            chip_w = float(chip_fm.horizontalAdvance(chip_text) + 10)
            chip_rect = QRectF(right - chip_w, rect.top() + 5.0, chip_w, 15.0)
            painter.setPen(QPen(QColor(chip_border), 1.0))
            painter.setBrush(QColor(chip_bg))
            painter.drawRoundedRect(chip_rect, 4.0, 4.0)
            painter.setFont(chip_font)
            painter.setPen(QColor(chip_fg))
            painter.drawText(chip_rect, Qt.AlignmentFlag.AlignCenter, chip_text)
            chip_w += 5.0

        label_font = QFont(base_font)
        label_font.setPixelSize(12)
        label_font.setBold(True)
        label_fm = QFontMetrics(label_font)
        label_w = max(20.0, right - chip_w - left)
        label_text = label_fm.elidedText(
            str(data.get("display_label") or data.get("label") or "Part"),
            Qt.TextElideMode.ElideRight, int(label_w),
        )
        painter.setFont(label_font)
        if disabled:
            label_color = "#74869c"
        elif not data.get("in_current_view", True):
            label_color = "#4f6070"
        else:
            label_color = "#eef5ff"
        painter.setPen(QColor(label_color))
        painter.drawText(
            QRectF(left, rect.top() + 4.0, label_w, 18.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, label_text,
        )

        views_font = QFont(base_font)
        views_font.setPixelSize(10)
        views_fm = QFontMetrics(views_font)
        views_text = views_fm.elidedText(
            str(data.get("views_text") or "?"),
            Qt.TextElideMode.ElideRight, int(max(20.0, right - left)),
        )
        painter.setFont(views_font)
        painter.setPen(QColor("#5f7188" if disabled else "#8ea3bd"))
        painter.drawText(
            QRectF(left, rect.top() + 23.0, right - left, 15.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, views_text,
        )
        painter.restore()


class ProjectWindow(QMainWindow):
    """Single integrated project workspace (the main application window)."""

    def __init__(self, work_root: str | Path, *, auto_llm: bool = True, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Suwmairka")
        self.resize(1480, 960)
        self.setMinimumSize(1220, 780)
        self.setAcceptDrops(True)
        self.work_root = Path(work_root)
        self.project = PlaneProject(self.work_root / "project")
        self.auto_llm = bool(auto_llm) and os.environ.get("SUWMAIRKA_DISABLE_AUTO_LLM") != "1"
        self.step = 0
        self._selected_view_id: str | None = None
        self._preview_cleaned = True
        self._edit_scope = "parts"
        self._parts_full_photo = True
        self._edit_view_id: str | None = None
        self._outline_view_id: str | None = None
        self._outline_adapter: ViewState | None = None
        self._edit_adapter: ViewState | None = None
        self._guide_pending_axis: str | None = None
        self._guide_rows: dict[str, dict[str, Any]] = {}
        self._edit_loaded_key: tuple[str, str] | None = None
        self._undo_stack: list[_HistoryEntry] = []
        self._redo_stack: list[_HistoryEntry] = []
        self._undo_pending: dict[str, Any] | None = None
        self._undo_tx_active = False
        self._updating = False
        self.export_result: dict[str, Any] = {}
        self.last_llm_applied: dict[str, Any] | None = None
        self._photo_selected_id: str | None = None
        self._worker: AnalysisWorker | None = None
        self._busy = False
        self._spinner_index = 0
        self._export_preview_mode = "3d"
        self._thumb_cache: dict[tuple[str, int], QIcon] = {}
        self._llm_script = Path()
        self._llm_py = Path()
        self._llm_root = Path.cwd()
        self._llm_skip_note = ""
        self._local_parts_warning = ""
        self._spinner_timer = QTimer(self)
        self._spinner_timer.setInterval(110)
        self._spinner_timer.timeout.connect(self._tick_spinner)
        self._status_is_guidance = False
        self._guidance_text_cache = ""
        self._status_timer = QTimer(self)
        self._status_timer.setSingleShot(True)
        self._status_timer.setInterval(5000)
        self._status_timer.timeout.connect(self._expire_status)
        self._reload_project_from_disk()
        self._build_ui()
        self._connect()
        self._update_history_actions()
        self.go_step(0)
        self._refresh_all()

    # ------------------------------------------------------------------ UI --
    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        rl = QVBoxLayout(root)
        rl.setContentsMargins(16, 10, 16, 10)
        rl.setSpacing(8)

        # Header: 5 step pills + undo/redo
        head = QHBoxLayout()
        head.setSpacing(8)
        self.step_buttons: list[QPushButton] = []
        for i, label in enumerate(STEP_LABELS):
            btn = make_button(label, variant="ghost", size="small")
            btn.setCheckable(True)
            btn.setProperty("role", "scope")
            btn.clicked.connect(lambda _c=False, idx=i: self._on_step_pill(idx))
            head.addWidget(btn)
            self.step_buttons.append(btn)
        head.addStretch(1)
        self._undo_shortcut = QKeySequence(QKeySequence.StandardKey.Undo)
        self._redo_shortcut = QKeySequence("Ctrl+Shift+Z")
        self._undo_hint = self._undo_shortcut.toString(QKeySequence.SequenceFormat.NativeText)
        self._redo_hint = self._redo_shortcut.toString(QKeySequence.SequenceFormat.NativeText)
        self.undo_btn = make_button("Undo", variant="ghost", size="small", tooltip=f"Undo the last edit · {self._undo_hint}")
        self.redo_btn = make_button("Redo", variant="ghost", size="small", tooltip=f"Redo the last undone edit · {self._redo_hint}")
        self.undo_btn.setAccessibleName("Undo")
        self.redo_btn.setAccessibleName("Redo")
        head.addWidget(self.undo_btn)
        head.addWidget(self.redo_btn)
        rl.addLayout(head)
        rl.addWidget(make_separator())

        self.stack = QStackedWidget()
        rl.addWidget(self.stack, 1)
        self.stack.addWidget(self._build_photos_page())
        self.stack.addWidget(self._build_analyze_page())
        self.stack.addWidget(self._build_outline_page())
        self.stack.addWidget(self._build_parts_page())
        self.stack.addWidget(self._build_export_page())

        # Status / guidance bar + nav
        nav = QHBoxLayout()
        nav.setSpacing(8)
        self.back_btn = make_button("← Back", variant="ghost", size="small")
        nav.addWidget(self.back_btn)
        self.status_label = make_label("", role="status", wrap=True)
        self.status_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        nav.addWidget(self.status_label, 1)
        self.next_btn = make_button("Analyze photos →", variant="primary", size="big")
        self.next_btn.setMinimumWidth(190)
        nav.addWidget(self.next_btn)
        rl.addLayout(nav)

    def _build_photos_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 6, 0, 0)
        lay.setSpacing(8)
        drop = QFrame()
        drop.setProperty("box", "hero")
        dl = QHBoxLayout(drop)
        dl.setContentsMargins(18, 12, 18, 12)
        dl.setSpacing(10)
        dl.addWidget(make_label("Drop board photos here", role="sectionTitle"))
        dl.addWidget(make_label("Top, bottom and side photos of the same board.", role="tiny"), 1)
        self.add_photos_btn = make_button("Browse photos…", variant="primary", size="big")
        dl.addWidget(self.add_photos_btn)
        lay.addWidget(drop)
        body = QHBoxLayout()
        body.setSpacing(10)
        left = QFrame()
        left.setProperty("card", True)
        left.setFixedWidth(390)
        ll = QVBoxLayout(left)
        ll.setContentsMargins(10, 10, 10, 10)
        ll.setSpacing(6)
        ll.addWidget(make_label("Imported photos", role="cardTitle"))
        self.photos_summary = make_label("No photos yet.", role="tiny")
        ll.addWidget(self.photos_summary)
        self.photos_list = QListWidget()
        self.photos_list.setIconSize(QSize(76, 56))
        self.photos_list.setSpacing(3)
        ll.addWidget(self.photos_list, 1)
        row = QHBoxLayout()
        self.remove_photo_btn = make_button("Remove", variant="outline", size="small")
        row.addWidget(self.remove_photo_btn)
        row.addStretch(1)
        ll.addLayout(row)
        body.addWidget(left)
        right = QFrame()
        right.setProperty("card", True)
        rl = QVBoxLayout(right)
        rl.setContentsMargins(12, 10, 12, 10)
        rl.setSpacing(6)
        prow = QHBoxLayout()
        self.photos_preview_title = make_label("Photo preview", role="sectionTitle")
        prow.addWidget(self.photos_preview_title, 1)
        prow.addWidget(make_label("View", role="tiny"))
        self.photos_role_combo = QComboBox()
        self.photos_role_combo.setMinimumWidth(128)
        self.photos_role_combo.addItem("Auto", "unknown")
        for r in ("top", "bottom", "front", "back", "left", "right"):
            self.photos_role_combo.addItem(r.capitalize(), r)
        prow.addWidget(self.photos_role_combo)
        rl.addLayout(prow)
        orow = QHBoxLayout()
        orow.addWidget(make_label("Rotate", role="tiny"))
        self.photos_rotate_combo = QComboBox()
        for r in (0, 90, 180, 270):
            self.photos_rotate_combo.addItem(f"{r}°", r)
        orow.addWidget(self.photos_rotate_combo)
        self.photos_flip_check = QCheckBox("Flip H")
        orow.addWidget(self.photos_flip_check)
        orow.addStretch(1)
        rl.addLayout(orow)
        self.photos_preview = PreviewImageWidget()
        self.photos_preview.setMinimumHeight(300)
        rl.addWidget(self.photos_preview, 1)
        self.photos_quality_label = make_label("Select a photo to preview it.", role="tiny", wrap=True)
        self.photos_quality_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        rl.addWidget(self.photos_quality_label)
        body.addWidget(right, 1)
        lay.addLayout(body, 1)
        return page

    def _build_analyze_page(self) -> QWidget:
        page = QWidget()
        lay = QHBoxLayout(page)
        lay.setContentsMargins(0, 6, 0, 0)
        lay.setSpacing(10)
        left = QFrame()
        left.setProperty("card", True)
        left.setFixedWidth(290)
        ll = QVBoxLayout(left)
        ll.setContentsMargins(10, 10, 10, 10)
        ll.addWidget(make_label("Photos", role="cardTitle"))
        self.analyze_list = QListWidget()
        ll.addWidget(self.analyze_list, 1)
        ll.addWidget(make_label("View", role="tiny"))
        self.role_combo = QComboBox()
        for r in ROLES:
            self.role_combo.addItem(r.capitalize(), r)
        ll.addWidget(self.role_combo)
        row = QHBoxLayout()
        self.rotate_combo = QComboBox()
        for r in (0, 90, 180, 270):
            self.rotate_combo.addItem(f"{r}°", r)
        row.addWidget(self.rotate_combo)
        self.flip_check = QCheckBox("Flip H")
        row.addWidget(self.flip_check)
        ll.addLayout(row)
        ll.addWidget(make_separator())
        ll.addWidget(make_label("AI hints (optional)", role="cardTitle"))
        self.run_llm_btn = make_button("Run AI hints", variant="ghost", size="small")
        self.run_llm_btn.setToolTip("Names parts and hides unrelated objects. Geometry is not changed automatically.")
        ll.addWidget(self.run_llm_btn)
        self.import_hints_btn = make_button("Import hints…", variant="ghost", size="small")
        self.import_hints_btn.setToolTip("Load saved AI hints from a JSON file.")
        ll.addWidget(self.import_hints_btn)
        self.llm_include_side_check = QCheckBox("Also analyze side views")
        self.llm_include_side_check.setToolTip("Off by default; side views add time and usually add little.")
        ll.addWidget(self.llm_include_side_check)
        self.llm_parts_check = QCheckBox("Label parts with AI")
        self.llm_parts_check.setChecked(True)
        self.llm_parts_check.setToolTip("Adds local-AI part labels/boxes as unconfirmed hints on top/bottom planes.")
        ll.addWidget(self.llm_parts_check)
        lay.addWidget(left)
        center = QFrame()
        center.setProperty("card", True)
        cl = QVBoxLayout(center)
        cl.setContentsMargins(10, 10, 10, 10)
        cl.setSpacing(6)
        self.analysis_panel = QFrame()
        self.analysis_panel.setProperty("box", "canvasWrap")
        ap = QVBoxLayout(self.analysis_panel)
        ap.setContentsMargins(10, 8, 10, 8)
        ap.setSpacing(4)
        ar = QHBoxLayout()
        self.analysis_spinner = make_label("◐", role="sectionTitle")
        self.analysis_spinner.setFixedWidth(24)
        ar.addWidget(self.analysis_spinner)
        self.analysis_progress_title = make_label("Analyzing…", role="cardTitle")
        ar.addWidget(self.analysis_progress_title, 1)
        self.analysis_cancel_btn = make_button("Cancel", variant="outline", size="small")
        ar.addWidget(self.analysis_cancel_btn)
        ap.addLayout(ar)
        self.analysis_progress_label = make_label("Preparing…", role="tiny", wrap=True)
        ap.addWidget(self.analysis_progress_label)
        self.analysis_bar = QProgressBar()
        self.analysis_bar.setRange(0, 0)
        self.analysis_bar.setTextVisible(False)
        self.analysis_bar.setFixedHeight(6)
        ap.addWidget(self.analysis_bar)
        self.analysis_panel.hide()
        cl.addWidget(self.analysis_panel)
        prow = QHBoxLayout()
        self.analyze_title = make_label("", role="sectionTitle")
        prow.addWidget(self.analyze_title, 1)
        self.show_original_check = QCheckBox("Original photo")
        self.show_original_check.setToolTip("Show the full original photo instead of the rectified preview.")
        prow.addWidget(self.show_original_check)
        self.analyze_zoom = ZoomControls()
        prow.addWidget(self.analyze_zoom)
        cl.addLayout(prow)
        self.analyze_preview = PreviewImageWidget()
        self.analyze_preview.setMinimumHeight(360)
        cl.addWidget(self.analyze_preview, 1)
        lay.addWidget(center, 1)
        right = QFrame()
        right.setProperty("card", True)
        right.setFixedWidth(350)
        rl = QVBoxLayout(right)
        rl.setContentsMargins(12, 12, 12, 12)
        rl.setSpacing(8)
        rl.addWidget(make_label("Analysis checklist", role="cardTitle"))
        self.analyze_checklist = make_label("", role="tiny", wrap=True)
        self.analyze_checklist.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        rl.addWidget(self.analyze_checklist)
        self.analyze_notes = make_label("", role="tiny", wrap=True)
        rl.addWidget(self.analyze_notes)
        self.guide_section = QWidget()
        gsl = QVBoxLayout(self.guide_section)
        gsl.setContentsMargins(0, 0, 0, 0)
        gsl.setSpacing(7)
        gsl.addWidget(make_separator())
        gsl.addWidget(make_label("Alignment guides", role="cardTitle"))
        self.guide_hint = make_label("Click two points on the photo; drag endpoints to adjust.", role="tiny", wrap=True)
        gsl.addWidget(self.guide_hint)
        self.guide_box = QFrame()
        self.guide_box.setProperty("box", "guide")
        gl = QVBoxLayout(self.guide_box)
        gl.setContentsMargins(9, 9, 9, 9)
        gl.setSpacing(6)
        for axis in ("X", "Y", "Z"):
            row_box = QWidget()
            row = QHBoxLayout(row_box)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(7)
            tag = QLabel(axis)
            tag.setAlignment(Qt.AlignmentFlag.AlignCenter)
            tag.setFixedSize(22, 22)
            color = QColor(AXIS_COLORS[axis])
            tag.setStyleSheet(
                f"color: {AXIS_COLORS[axis]};"
                f"background-color: rgba({color.red()}, {color.green()}, {color.blue()}, 38);"
                f"border: 1px solid rgba({color.red()}, {color.green()}, {color.blue()}, 170);"
                "border-radius: 6px; font-weight: 700; font-size: 11px;"
            )
            tag.setToolTip(f"{axis} axis guide")
            row.addWidget(tag)
            btn = make_button("Draw", size="small", checkable=True)
            btn.setProperty("role", "guideAction")
            btn.setFixedWidth(64)
            row.addWidget(btn)
            length_edit = self._edit("")
            length_edit.setAlignment(Qt.AlignmentFlag.AlignRight)
            length_edit.setPlaceholderText("auto")
            row.addWidget(length_edit, 1)
            clear = make_button("×", variant="ghost", size="icon")
            row.addWidget(clear)
            gl.addWidget(row_box)
            self._guide_rows[axis] = {
                "row": row, "box": row_box, "tag": tag, "btn": btn,
                "length": length_edit, "clear": clear,
            }
            btn.clicked.connect(lambda _c=False, ax=axis: self._on_guide_draw(ax))
            length_edit.editingFinished.connect(lambda ax=axis: self._on_guide_length_changed(ax))
            clear.clicked.connect(lambda _c=False, ax=axis: self._on_guide_clear(ax))
        gsl.addWidget(self.guide_box)
        rl.addWidget(self.guide_section)
        rl.addStretch(1)
        lay.addWidget(right)
        return page

    def _build_outline_page(self) -> QWidget:
        page = QWidget()
        lay = QHBoxLayout(page)
        lay.setContentsMargins(0, 6, 0, 0)
        lay.setSpacing(10)
        center = QFrame()
        center.setProperty("card", True)
        cl = QVBoxLayout(center)
        cl.setContentsMargins(10, 10, 10, 10)
        cl.setSpacing(6)
        tabs = QHBoxLayout()
        self.outline_tabs_layout = QHBoxLayout()
        self.outline_tabs_layout.setSpacing(4)
        tabs.addLayout(self.outline_tabs_layout)
        tabs.addStretch(1)
        self.outline_add_btn = make_button("+ Add point", variant="outline", size="small", checkable=True)
        self.outline_delete_btn = make_button("Delete point", variant="ghost", size="small")
        self.outline_zoom = ZoomControls()
        tabs.addWidget(self.outline_add_btn)
        tabs.addWidget(self.outline_delete_btn)
        tabs.addWidget(self.outline_zoom)
        cl.addLayout(tabs)
        self.outline_hint = make_label("", role="tiny")
        cl.addWidget(self.outline_hint)
        wrap = QFrame()
        wrap.setProperty("box", "canvasWrap")
        wl = QVBoxLayout(wrap)
        wl.setContentsMargins(6, 6, 6, 6)
        self.outline_canvas = BoardCanvas(ViewState(self.project, {"role": "top", "outline_mm": [], "features": []}))
        self.outline_canvas.setMinimumHeight(460)
        wl.addWidget(self.outline_canvas)
        cl.addWidget(wrap, 1)
        lay.addWidget(center, 1)
        right = QFrame()
        right.setProperty("card", True)
        right.setFixedWidth(320)
        rl = QVBoxLayout(right)
        rl.setContentsMargins(12, 12, 12, 12)
        rl.setSpacing(7)
        self.outline_title = make_label("Outline", role="cardTitle")
        rl.addWidget(self.outline_title)
        self.outline_info = make_label("", role="tiny", wrap=True)
        rl.addWidget(self.outline_info)
        self.outline_measure_label = make_label("", role="infoText", wrap=True)
        rl.addWidget(self.outline_measure_label)
        self.outline_point_title = make_label("Click a point on the outline.", role="cardTitle")
        rl.addWidget(self.outline_point_title)
        pg = QGridLayout()
        pg.setHorizontalSpacing(6)
        pg.setVerticalSpacing(3)
        self.pt_x = self._edit("0.00")
        self.pt_y = self._edit("0.00")
        pg.addWidget(make_label("X (mm)", role="tiny"), 0, 0)
        pg.addWidget(make_label("Y (mm)", role="tiny"), 0, 1)
        pg.addWidget(self.pt_x, 1, 0)
        pg.addWidget(self.pt_y, 1, 1)
        rl.addLayout(pg)
        self.outline_selected_edges = make_label("", role="tiny", wrap=True)
        rl.addWidget(self.outline_selected_edges)
        rl.addWidget(make_separator())
        rl.addWidget(make_label("Board size", role="cardTitle"))
        dg = QGridLayout()
        dg.setHorizontalSpacing(6)
        dg.setVerticalSpacing(3)
        self.width_edit = self._edit("55")
        self.depth_edit = self._edit("18")
        self.height_edit = self._edit("12")
        self.base_z_edit = self._edit("0")
        self.thickness_edit = self._edit("1.6")
        for i, (lab, ed) in enumerate((("Board width (X)", self.width_edit), ("Board depth (Y)", self.depth_edit))):
            dg.addWidget(make_label(lab + " mm", role="tiny"), (i // 2) * 2, i % 2)
            dg.addWidget(ed, (i // 2) * 2 + 1, i % 2)
        dg.addWidget(make_label("PCB thickness mm", role="tiny"), 2, 0)
        dg.addWidget(self.thickness_edit, 3, 0)
        self.fr4_btn = make_button("1.6 mm", variant="outline", size="small", tooltip="Use standard 1.6 mm FR4 thickness.")
        dg.addWidget(self.fr4_btn, 3, 1)
        rl.addLayout(dg)
        drow = QHBoxLayout()
        self.apply_dims_btn = make_button(
            "Apply board size", variant="outline", size="small",
            tooltip="Set the board outline to these X/Y mm dimensions and re-run analysis.",
        )
        drow.addWidget(self.apply_dims_btn)
        drow.addStretch(1)
        rl.addLayout(drow)
        rl.addWidget(make_separator())
        rl.addWidget(make_label("Enclosure height (optional)", role="cardTitle"))
        eg = QGridLayout()
        eg.setHorizontalSpacing(6)
        eg.setVerticalSpacing(3)
        eg.addWidget(make_label("Height mm", role="tiny"), 0, 0)
        eg.addWidget(make_label("Board top Z mm", role="tiny"), 0, 1)
        eg.addWidget(self.height_edit, 1, 0)
        eg.addWidget(self.base_z_edit, 1, 1)
        rl.addLayout(eg)
        self.top_bottom_note = make_label("", role="tiny", wrap=True)
        rl.addWidget(self.top_bottom_note)
        rl.addStretch(1)
        lay.addWidget(right)
        return page

    def _build_parts_page(self) -> QWidget:
        page = QWidget()
        lay = QHBoxLayout(page)
        lay.setContentsMargins(0, 6, 0, 0)
        lay.setSpacing(10)
        center = QFrame()
        center.setProperty("card", True)
        cl = QVBoxLayout(center)
        cl.setContentsMargins(10, 10, 10, 10)
        cl.setSpacing(6)
        bar = QHBoxLayout()
        self.parts_scope_btn = make_button("Parts", checkable=True)
        self.holes_scope_btn = make_button("Holes", checkable=True)
        for b in (self.parts_scope_btn, self.holes_scope_btn):
            b.setProperty("role", "scope")
            bar.addWidget(b)
        self.edit_view_combo = QComboBox()
        bar.addWidget(self.edit_view_combo)
        self.edit_uncut_check = QCheckBox("Show full photo")
        self.edit_uncut_check.setChecked(True)
        self.edit_uncut_check.setToolTip("Show the whole photo and a dashed outline without cut-outs.")
        bar.addWidget(self.edit_uncut_check)
        bar.addStretch(1)
        self.edit_add_btn = make_button("+ Add part", variant="outline", size="small")
        self.edit_delete_btn = make_button("Delete", variant="ghost", size="small")
        self.edit_zoom = ZoomControls()
        bar.addWidget(self.edit_add_btn)
        bar.addWidget(self.edit_delete_btn)
        bar.addWidget(self.edit_zoom)
        cl.addLayout(bar)
        self.edit_hint = make_label("", role="tiny")
        cl.addWidget(self.edit_hint)
        self.edit_error = make_label("", role="errorText", wrap=True)
        self.edit_error.hide()
        cl.addWidget(self.edit_error)
        wrap = QFrame()
        wrap.setProperty("box", "canvasWrap")
        wl = QVBoxLayout(wrap)
        wl.setContentsMargins(6, 6, 6, 6)
        self.edit_canvas = BoardCanvas(ViewState(self.project, {"role": "top", "outline_mm": [], "features": []}))
        self.edit_canvas.setMinimumHeight(450)
        wl.addWidget(self.edit_canvas)
        cl.addWidget(wrap, 1)
        lay.addWidget(center, 1)
        right = QFrame()
        right.setProperty("card", True)
        right.setFixedWidth(380)
        rl = QVBoxLayout(right)
        rl.setContentsMargins(12, 12, 12, 12)
        rl.setSpacing(6)
        self.edit_title = make_label("Parts", role="cardTitle")
        rl.addWidget(self.edit_title)
        # One row = one physical component.  View chips below add/remove
        # placements instead of exposing copy/wall internals.
        self.parts_list_box = QWidget()
        pl = QVBoxLayout(self.parts_list_box)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(4)
        list_head = QHBoxLayout()
        list_head.setContentsMargins(0, 0, 0, 0)
        list_head.addStretch(1)
        self.parts_list_summary = make_label("", role="tiny")
        list_head.addWidget(self.parts_list_summary)
        pl.addLayout(list_head)
        self.parts_list_hint = make_label(
            "Ctrl/⌘-click to multi-select · Join merges · Split separates.", role="tiny", wrap=True
        )
        pl.addWidget(self.parts_list_hint)
        self.parts_list = QListWidget()
        self.parts_list.setObjectName("PartsList")
        self.parts_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.parts_list.setMouseTracking(True)
        self.parts_list.setUniformItemSizes(True)
        self.parts_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.parts_list.setItemDelegate(_PartRowDelegate(self.parts_list))
        self.parts_list.setMinimumHeight(64)
        self.parts_list.setMaximumHeight(224)
        self.parts_list.setToolTip(
            "Click a row to highlight its box in the current view; double-click to switch to a view containing it.\n"
            "Ctrl/⌘/Shift-click rows to multi-select · Join merges them into one part · Split separates them."
        )
        pl.addWidget(self.parts_list)
        prow = QHBoxLayout()
        prow.setSpacing(4)
        self.parts_join_btn = make_button("Join", variant="outline", size="small", tooltip="Merge selected rows into one physical part.")
        self.parts_split_btn = make_button("Split", variant="outline", size="small", tooltip="Separate this row back into independent boxes/views.")
        self.parts_toggle_btn = make_button("Disable", variant="outline", size="small")
        self.parts_toggle_btn.setToolTip("Hide the selected part from cutouts, 3D and exports without deleting it.")
        self.parts_remove_btn = make_button("Remove", variant="ghost", size="small")
        self.parts_remove_btn.setToolTip("Remove the selected part and all its views · Undo restores.")
        for b in (self.parts_join_btn, self.parts_split_btn, self.parts_toggle_btn, self.parts_remove_btn):
            prow.addWidget(b)
        pl.addLayout(prow)
        self.parts_views_box = QWidget()
        vbox = QVBoxLayout(self.parts_views_box)
        vbox.setContentsMargins(0, 2, 0, 0)
        vbox.setSpacing(3)
        views_head = QHBoxLayout()
        views_head.setContentsMargins(0, 0, 0, 0)
        views_head.addWidget(make_label("Shown on views", role="tiny"))
        views_head.addStretch(1)
        vbox.addLayout(views_head)
        vgrid = QGridLayout()
        vgrid.setContentsMargins(0, 0, 0, 0)
        vgrid.setHorizontalSpacing(4)
        vgrid.setVerticalSpacing(4)
        self.parts_view_btns: dict[str, QPushButton] = {}
        for i, role in enumerate(("top", "bottom", "front", "right", "back", "left")):
            btn = make_button(role.capitalize(), checkable=True, size="small")
            btn.setProperty("role", "modeToggle")
            btn.setToolTip(f"Place the selected part on the {role.capitalize()} view.")
            btn.clicked.connect(lambda checked, r=role: self._on_part_view_toggled(r, checked))
            self.parts_view_btns[role] = btn
            vgrid.addWidget(btn, i // 3, i % 3)
        vbox.addLayout(vgrid)
        self.parts_views_hint = make_label(
            "Check a view to add/remove this part there.", role="tiny", wrap=True
        )
        vbox.addWidget(self.parts_views_hint)
        pl.addWidget(self.parts_views_box)
        rl.addWidget(self.parts_list_box)
        # Holes list: through-board holes are mirrored on Top and Bottom.
        self.holes_list_box = QWidget()
        hl = QVBoxLayout(self.holes_list_box)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(4)
        hole_head = QHBoxLayout()
        hole_head.setContentsMargins(0, 0, 0, 0)
        hole_head.addWidget(make_label("Holes", role="tiny"))
        hole_head.addStretch(1)
        self.holes_list_summary = make_label("", role="tiny")
        hole_head.addWidget(self.holes_list_summary)
        hl.addLayout(hole_head)
        self.holes_list_hint = make_label(
            "Click a dashed ring on the photo to add a hole.", role="tiny", wrap=True
        )
        hl.addWidget(self.holes_list_hint)
        self.holes_list = QListWidget()
        self.holes_list.setObjectName("HolesList")
        self.holes_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.holes_list.setMaximumHeight(210)
        self.holes_list.setToolTip("Select a hole to edit it; click a dashed ring on the photo to add a detected candidate.")
        hl.addWidget(self.holes_list)
        rl.addWidget(self.holes_list_box)
        self.edit_inspector_sep = make_separator()
        rl.addWidget(self.edit_inspector_sep)
        # part fields (or a compact empty-state hint when nothing is selected)
        self.part_box = QWidget()
        part_box_lay = QVBoxLayout(self.part_box)
        part_box_lay.setContentsMargins(0, 0, 0, 0)
        part_box_lay.setSpacing(6)
        self.part_empty_box = QFrame()
        self.part_empty_box.setProperty("box", "inspector")
        empty_lay = QVBoxLayout(self.part_empty_box)
        empty_lay.setContentsMargins(10, 10, 10, 10)
        empty_lay.setSpacing(3)
        self.part_empty_title = make_label("No part selected", role="cardTitle")
        empty_lay.addWidget(self.part_empty_title)
        self.part_empty_hint = make_label(
            "Click a box on the photo or a row in the list. + Add part creates one.", role="tiny", wrap=True
        )
        empty_lay.addWidget(self.part_empty_hint)
        part_box_lay.addWidget(self.part_empty_box)
        self.part_fields = QWidget()
        pb = QGridLayout(self.part_fields)
        pb.setContentsMargins(0, 0, 0, 0)
        pb.setHorizontalSpacing(6)
        pb.setVerticalSpacing(3)
        self.f_label = self._edit("")
        self.f_kind = QComboBox()
        for k in ALLOWED_KINDS:
            self.f_kind.addItem(k, k)
        self.f_x = self._edit("")
        self.f_y = self._edit("")
        self.f_w = self._edit("")
        self.f_h = self._edit("")
        self.f_height = self._edit("")
        pb.addWidget(make_label("Label", role="tiny"), 0, 0)
        pb.addWidget(make_label("Kind", role="tiny"), 0, 1)
        pb.addWidget(self.f_label, 1, 0)
        pb.addWidget(self.f_kind, 1, 1)
        for i, (lab, ed) in enumerate((("X (mm)", self.f_x), ("Y (mm)", self.f_y), ("W (mm)", self.f_w), ("H (mm)", self.f_h), ("Height Z (mm)", self.f_height))):
            pb.addWidget(make_label(lab, role="tiny"), 2 + (i // 2) * 2, i % 2)
            pb.addWidget(ed, 3 + (i // 2) * 2, i % 2)
        self.f_meta = make_label("", role="tiny", wrap=True)
        pb.addWidget(self.f_meta, 8, 0, 1, 2)
        part_box_lay.addWidget(self.part_fields)
        rl.addWidget(self.part_box)
        # hole fields
        self.hole_box = QWidget()
        hb = QGridLayout(self.hole_box)
        hb.setContentsMargins(0, 0, 0, 0)
        hb.setHorizontalSpacing(6)
        hb.setVerticalSpacing(3)
        self.h_x = self._edit("")
        self.h_y = self._edit("")
        self.h_d = self._edit("")
        hb.addWidget(make_label("X (mm)", role="tiny"), 0, 0)
        hb.addWidget(make_label("Y (mm)", role="tiny"), 0, 1)
        hb.addWidget(self.h_x, 1, 0)
        hb.addWidget(self.h_y, 1, 1)
        hb.addWidget(make_label("Hole Ø (mm)", role="tiny"), 2, 0)
        hb.addWidget(self.h_d, 3, 0)
        self.h_meta = make_label("", role="tiny", wrap=True)
        hb.addWidget(self.h_meta, 4, 0, 1, 2)
        rl.addWidget(self.hole_box)
        rl.addStretch(1)
        lay.addWidget(right)
        return page

    def _build_export_page(self) -> QWidget:
        page = QWidget()
        lay = QHBoxLayout(page)
        lay.setContentsMargins(0, 6, 0, 0)
        lay.setSpacing(10)
        center = QFrame()
        center.setProperty("card", True)
        cl = QVBoxLayout(center)
        cl.setContentsMargins(10, 10, 10, 10)
        brow = QHBoxLayout()
        self.preview_3d_btn = make_button("3D", variant="outline", size="small")
        self.preview_2d_btn = make_button("2D overlay", variant="ghost", size="small")
        for b in (self.preview_3d_btn, self.preview_2d_btn):
            b.setCheckable(True)
            b.setProperty("role", "scope")
            brow.addWidget(b)
        self.view_iso_btn = make_button("Iso", variant="ghost", size="small")
        self.view_top_btn = make_button("Top", variant="ghost", size="small")
        self.view_bottom_btn = make_button("Bottom", variant="ghost", size="small")
        for b in (self.view_iso_btn, self.view_top_btn, self.view_bottom_btn):
            brow.addWidget(b)
        self.enclosure_check = QCheckBox("Enclosure box")
        brow.addWidget(self.enclosure_check)
        brow.addSpacing(8)
        self.export_2d_plane_combo = QComboBox()
        self.export_2d_plane_combo.setMinimumWidth(140)
        brow.addWidget(self.export_2d_plane_combo)
        brow.addStretch(1)
        cl.addLayout(brow)
        self.export_stack = QStackedWidget()
        self.export_3d = Plane3DWidget()
        self.export_3d.setMinimumHeight(430)
        self.export_2d = ValidationView2D()
        self.export_2d.setMinimumHeight(430)
        self.export_stack.addWidget(self.export_3d)
        self.export_stack.addWidget(self.export_2d)
        cl.addWidget(self.export_stack, 1)
        lay.addWidget(center, 1)
        right = QFrame()
        right.setProperty("card", True)
        right.setFixedWidth(370)
        rl = QVBoxLayout(right)
        rl.setContentsMargins(12, 12, 12, 12)
        rl.setSpacing(8)
        rl.addWidget(make_label("Export summary", role="cardTitle"))
        self.export_checks = make_label("", role="tiny", wrap=True)
        self.export_checks.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        rl.addWidget(self.export_checks)
        self.export_summary = make_label("", role="tiny", wrap=True)
        rl.addWidget(self.export_summary)
        rl.addWidget(make_separator())
        self.export_primary_btn = make_button(
            "Export CAD files…", variant="primary", size="big",
            tooltip="Exports SVG, DXF, STL, 3MF, GLB, OBJ and JSON (all in mm).",
        )
        rl.addWidget(self.export_primary_btn)
        self.export_status = make_label("", role="tiny", wrap=True)
        self.export_status.hide()
        rl.addWidget(self.export_status)
        self.open_export_btn = make_button("Open export folder", variant="ghost", size="small")
        self.open_export_btn.hide()
        rl.addWidget(self.open_export_btn)
        rl.addStretch(1)
        lay.addWidget(right)
        return page

    def _edit(self, text: str) -> QLineEdit:
        ed = QLineEdit(text)
        ed.setProperty("mono", True)
        return ed

    # ------------------------------------------------------------ wiring --
    def _connect(self) -> None:
        self.add_photos_btn.clicked.connect(self.choose_photos)
        self.back_btn.clicked.connect(self._on_back)
        self.next_btn.clicked.connect(self._on_next)
        self.photos_list.currentRowChanged.connect(self._on_photo_item)
        self.remove_photo_btn.clicked.connect(self.remove_selected_photo)
        self.photos_role_combo.currentIndexChanged.connect(self._on_photo_role_changed)
        self.photos_rotate_combo.currentIndexChanged.connect(self._on_photo_orientation_changed)
        self.photos_flip_check.toggled.connect(self._on_photo_orientation_changed)
        self.analyze_list.currentRowChanged.connect(self._on_analyze_item)
        self.role_combo.currentIndexChanged.connect(lambda _i: self.apply_role_transform())
        self.rotate_combo.currentIndexChanged.connect(lambda _i: self.apply_role_transform())
        self.flip_check.toggled.connect(lambda _c: self.apply_role_transform())
        self.run_llm_btn.clicked.connect(self._on_run_llm_clicked)
        self.import_hints_btn.clicked.connect(self.choose_hints_file)
        self.analysis_cancel_btn.clicked.connect(self.cancel_analysis)
        self.show_original_check.toggled.connect(lambda checked: self.set_preview_mode(cleaned=not checked))
        self.analyze_preview.guide_committed.connect(self._on_guide_committed)
        self.analyze_preview.guide_cancelled.connect(self._on_guide_cancelled)
        self.analyze_preview.view_changed.connect(self.analyze_zoom.set_zoom)
        self.analyze_zoom.zoom_in.connect(self.analyze_preview.zoom_in)
        self.analyze_zoom.zoom_out.connect(self.analyze_preview.zoom_out)
        self.analyze_zoom.fit.connect(self.analyze_preview.fit_view)
        self.outline_add_btn.toggled.connect(self._on_outline_add_toggled)
        self.outline_delete_btn.clicked.connect(self._delete_outline_selection)
        self.outline_canvas.changed.connect(self._on_outline_canvas_changed)
        self.outline_canvas.edit_started.connect(lambda: self._begin_undo_transaction("Edit outline", backup="outline"))
        self.outline_canvas.edit_finished.connect(self._end_undo_transaction)
        self.outline_canvas.delete_pressed.connect(self._delete_outline_selection)
        self.outline_canvas.escape_pressed.connect(self._outline_escape)
        self.outline_canvas.view_changed.connect(self.outline_zoom.set_zoom)
        self.outline_zoom.zoom_in.connect(self.outline_canvas.zoom_in)
        self.outline_zoom.zoom_out.connect(self.outline_canvas.zoom_out)
        self.outline_zoom.fit.connect(self.outline_canvas.fit_view)
        self.pt_x.textEdited.connect(lambda _t: self._on_outline_point_edited())
        self.pt_y.textEdited.connect(lambda _t: self._on_outline_point_edited())
        self.fr4_btn.clicked.connect(lambda: self.thickness_edit.setText("1.6"))
        self.apply_dims_btn.clicked.connect(self.apply_dimensions)
        self.parts_scope_btn.clicked.connect(lambda: self.set_edit_scope("parts"))
        self.holes_scope_btn.clicked.connect(lambda: self.set_edit_scope("holes"))
        self.edit_view_combo.currentIndexChanged.connect(lambda _i: self._on_edit_view_combo())
        self.edit_add_btn.clicked.connect(self.add_edit_item)
        self.edit_delete_btn.clicked.connect(self.delete_edit_selection)
        self.edit_uncut_check.toggled.connect(self._on_uncut_toggled)
        self.edit_canvas.changed.connect(self._on_edit_canvas_changed)
        self.edit_canvas.edit_started.connect(
            lambda: self._begin_undo_transaction("Edit component" if self._edit_scope == "parts" else "Edit hole")
        )
        self.edit_canvas.edit_finished.connect(self._end_undo_transaction)
        self.edit_canvas.delete_pressed.connect(self.delete_edit_selection)
        self.edit_canvas.hole_added.connect(self._on_hole_added)
        self.edit_canvas.error.connect(self._on_edit_error)
        self.edit_canvas.escape_pressed.connect(self._edit_escape)
        self.edit_canvas.view_changed.connect(self.edit_zoom.set_zoom)
        self.edit_zoom.zoom_in.connect(self.edit_canvas.zoom_in)
        self.edit_zoom.zoom_out.connect(self.edit_canvas.zoom_out)
        self.edit_zoom.fit.connect(self.edit_canvas.fit_view)
        self.f_label.textEdited.connect(lambda _t: self._on_part_edited())
        self.f_kind.currentIndexChanged.connect(lambda _i: self._on_part_edited())
        for ed in (self.f_x, self.f_y, self.f_w, self.f_h, self.f_height):
            ed.textEdited.connect(lambda _t: self._on_part_edited())
        for ed in (self.h_x, self.h_y, self.h_d):
            ed.textEdited.connect(lambda _t: self._on_hole_edited())
        self.parts_join_btn.clicked.connect(self.join_selected_parts)
        self.parts_split_btn.clicked.connect(self.split_selected_part)
        self.parts_remove_btn.clicked.connect(self.remove_selected_parts)
        self.parts_toggle_btn.clicked.connect(self.toggle_selected_parts_disabled)
        self.parts_list.itemSelectionChanged.connect(self._on_parts_list_selection)
        self.parts_list.itemDoubleClicked.connect(lambda _it: self._on_parts_list_activated())
        self.holes_list.itemSelectionChanged.connect(self._on_holes_list_selection)
        self.export_primary_btn.clicked.connect(self.choose_export_dir)
        self.open_export_btn.clicked.connect(self._open_export_folder)
        self.preview_3d_btn.clicked.connect(lambda: self.set_export_preview("3d"))
        self.preview_2d_btn.clicked.connect(lambda: self.set_export_preview("2d"))
        self.view_iso_btn.clicked.connect(lambda: self.export_3d.set_view_preset("iso"))
        self.view_top_btn.clicked.connect(lambda: self.export_3d.set_view_preset("top"))
        self.view_bottom_btn.clicked.connect(lambda: self.export_3d.set_view_preset("bottom"))
        self.enclosure_check.toggled.connect(self._on_enclosure_toggled)
        self.export_2d_plane_combo.currentIndexChanged.connect(self._on_export_2d_role)
        self.undo_btn.clicked.connect(self.undo)
        self.redo_btn.clicked.connect(self.redo)
        for seq in ("Ctrl+O", "Ctrl+Shift+O"):
            QShortcut(QKeySequence(seq), self, activated=self.choose_photos)
        undo_sequences = [self._undo_shortcut]
        ctrl_undo = QKeySequence("Ctrl+Z")
        if ctrl_undo != self._undo_shortcut:
            undo_sequences.append(ctrl_undo)
        for seq in undo_sequences:
            QShortcut(seq, self, activated=self.undo)
        redo_sequences = [self._redo_shortcut]
        std_redo = QKeySequence(QKeySequence.StandardKey.Redo)
        if std_redo != self._redo_shortcut:
            redo_sequences.append(std_redo)
        for seq in redo_sequences:
            QShortcut(seq, self, activated=self.redo)
        for widget, handler in ((self.photos_list, self.remove_selected_photo), (self.analyze_list, self.remove_selected_analyze_photo)):
            sc = QShortcut(QKeySequence(Qt.Key.Key_Delete), widget)
            sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            sc.activated.connect(handler)

    # --------------------------------------------------------- drag/drop --
    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # noqa: N802
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if paths:
            self.import_photos(paths)
            event.acceptProposedAction()

    # ------------------------------------------------------------ helpers --
    def _set_status(self, text: str, *, sticky: bool = False) -> None:
        self.status_label.setText(text)
        self._status_is_guidance = False
        if sticky:
            self._status_timer.stop()
        elif text:
            self._status_timer.start()
        else:
            self._status_timer.stop()

    def _expire_status(self) -> None:
        if self._busy:
            return
        if self.step != 4 and self._guidance_text_cache:
            self.status_label.setText(self._guidance_text_cache)
            self._status_is_guidance = True
        else:
            self.status_label.setText("")
            self._status_is_guidance = False

    # ------------------------------------------------------------ history --
    def _capture_state(self) -> str:
        return json.dumps(self.project.to_dict(), sort_keys=True, separators=(",", ":"), default=str)

    def _backup_paths(self, mode: str) -> list[str]:
        if mode == "images":
            keys = ("plane_image", "padded_plane_image", "llm_input", "clean_image")
        elif mode == "outline":
            keys = ("llm_input", "clean_image")
        else:
            return []
        paths: set[str] = set()
        for v in self.project.views:
            for key in keys:
                val = v.get(key)
                if isinstance(val, str) and val:
                    paths.add(str(Path(val).resolve()))
        return sorted(paths)

    @staticmethod
    def _read_file(path: str) -> bytes | None:
        try:
            p = Path(path)
            return p.read_bytes() if p.is_file() else None
        except OSError:
            return None

    def _capture_files(self, paths: list[str]) -> dict[str, bytes | None]:
        return {path: self._read_file(path) for path in paths}

    def _begin_external_edit(self, backup: str = "none") -> dict[str, Any]:
        paths = self._backup_paths(backup)
        return {
            "mode": backup,
            "state": self._capture_state(),
            "paths": paths,
            "files": self._capture_files(paths),
        }

    def _commit_external_edit(self, label: str, ctx: dict[str, Any], *, coalesce_key: str | None = None) -> bool:
        after = self._capture_state()
        if after == ctx["state"]:
            return False
        files: dict[str, bytes | None] = {}
        current_paths = set(ctx.get("paths") or [])
        mode = str(ctx.get("mode") or "none")
        if mode != "none":
            current_paths.update(self._backup_paths(mode))
        for path in sorted(current_paths):
            before = ctx["files"].get(path)
            now = self._read_file(path)
            if now != before:
                files[path] = before
        self._push_history(label, ctx["state"], files, coalesce_key=coalesce_key)
        return True

    def _run_undoable(self, label: str, fn, *, backup: str = "none", coalesce_key: str | None = None):
        ctx = self._begin_external_edit(backup)
        result = fn()
        self._commit_external_edit(label, ctx, coalesce_key=coalesce_key)
        return result

    def _push_history(
        self, label: str, before_state: str, files: dict[str, bytes | None], *,
        coalesce_key: str | None = None,
    ) -> None:
        now = time.monotonic()
        if coalesce_key and self._undo_stack and not self._redo_stack:
            last = self._undo_stack[-1]
            if last.coalesce_key == coalesce_key and now - last.stamp < 1.2:
                for path, content in files.items():
                    last.files.setdefault(path, content)
                last.stamp = now
                return
        self._undo_stack.append(_HistoryEntry(
            label=label, state=before_state, files=files,
            coalesce_key=coalesce_key, stamp=now,
        ))
        if len(self._undo_stack) > _MAX_HISTORY:
            self._undo_stack = self._undo_stack[-_MAX_HISTORY:]
        self._redo_stack.clear()
        self._update_history_actions()

    def _begin_undo_transaction(self, label: str, *, backup: str = "none") -> None:
        if self._undo_tx_active:
            return
        self._undo_tx_active = True
        if self._busy:
            self._undo_pending = None
            return
        self._undo_pending = {"label": label, **self._begin_external_edit(backup)}

    def _commit_undo_transaction(self) -> None:
        pending = self._undo_pending
        if not pending:
            return
        self._undo_pending = None
        self._commit_external_edit(str(pending["label"]), pending)

    def _end_undo_transaction(self) -> None:
        self._undo_pending = None
        self._undo_tx_active = False

    def _restore_history_entry(self, entry: _HistoryEntry) -> None:
        try:
            data = json.loads(entry.state)
            restored = PlaneProject.from_dict(data, self.project.dir)
        except (json.JSONDecodeError, ValueError, TypeError, KeyError):
            return
        for path, content in entry.files.items():
            p = Path(path)
            try:
                if content is None:
                    p.unlink(missing_ok=True)
                else:
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(content)
            except OSError:
                pass
        self.project = restored
        self._undo_pending = None
        self._undo_tx_active = False
        try:
            self.project.ensure_all_padded_views()
        except Exception:  # noqa: BLE001
            pass
        ids = {str(v.get("id")) for v in self.project.views}
        if self._selected_view_id not in ids:
            self._selected_view_id = self.project.views[0]["id"] if self.project.views else None
        if self._outline_view_id not in ids:
            self._outline_view_id = None
        if self._edit_view_id not in ids:
            self._edit_view_id = None
        if self._photo_selected_id not in ids:
            self._photo_selected_id = self.project.views[0]["id"] if self.project.views else None
        self.project.save()
        self._refresh_all()
        self._update_history_actions()

    def _update_history_actions(self) -> None:
        if hasattr(self, "undo_btn"):
            self.undo_btn.setEnabled(bool(self._undo_stack) and not self._busy)
            self.redo_btn.setEnabled(bool(self._redo_stack) and not self._busy)
            undo_label = self._undo_stack[-1].label if self._undo_stack else ""
            redo_label = self._redo_stack[-1].label if self._redo_stack else ""
            self.undo_btn.setToolTip(f"Undo {undo_label} · {self._undo_hint}" if undo_label else f"Undo · {self._undo_hint}")
            self.redo_btn.setToolTip(f"Redo {redo_label} · {self._redo_hint}" if redo_label else f"Redo · {self._redo_hint}")

    def _clear_history(self) -> None:
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._undo_pending = None
        self._undo_tx_active = False
        self._update_history_actions()

    def undo(self) -> None:
        if self._busy:
            return
        if not self._undo_stack:
            self._set_status("Nothing to undo.")
            return
        entry = self._undo_stack.pop()
        current_state = self._capture_state()
        current_files = self._capture_files(list(entry.files.keys())) if entry.files else {}
        self._restore_history_entry(entry)
        self._redo_stack.append(_HistoryEntry(entry.label, current_state, current_files))
        self._update_history_actions()
        self._set_status(f"Undid: {entry.label}.")

    def redo(self) -> None:
        if self._busy:
            return
        if not self._redo_stack:
            self._set_status("Nothing to redo.")
            return
        entry = self._redo_stack.pop()
        current_state = self._capture_state()
        current_files = self._capture_files(list(entry.files.keys())) if entry.files else {}
        self._restore_history_entry(entry)
        self._undo_stack.append(_HistoryEntry(entry.label, current_state, current_files))
        self._update_history_actions()
        self._set_status(f"Redid: {entry.label}.")

    def _current_view(self) -> dict[str, Any] | None:
        if not self.project.views:
            return None
        if self._selected_view_id:
            try:
                return self.project.view(self._selected_view_id)
            except KeyError:
                pass
        self._selected_view_id = self.project.views[0]["id"]
        return self.project.views[0]

    def _role_views(self) -> list[dict[str, Any]]:
        order = {r: i for i, r in enumerate(("top", "bottom", "front", "right", "left", "back"))}
        return sorted([v for v in self.project.views if v.get("role") in ROLES], key=lambda v: order.get(v["role"], 9))

    def _outline_views(self) -> list[tuple[str, dict[str, Any]]]:
        """Every photo/plane shown in Outline tabs; multiple photos per role supported.

        Plan views (top/bottom, possibly several photos of each side) share one
        aligned outline; each plan photo is selectable as a separate tab.  Side
        roles list every photo (e.g. three Front photos become Front 1/2/3).
        """
        out: list[tuple[str, dict[str, Any]]] = []
        for role in ("top", "bottom"):
            views = [v for v in self.project.views if v.get("role") == role]
            if len(views) == 1:
                out.append((role, views[0]))
            else:
                for i, v in enumerate(views, start=1):
                    out.append((f"{role} {i}", v))
        for role in ("front", "right", "back", "left"):
            views = [v for v in self.project.views if v.get("role") == role]
            if len(views) == 1:
                out.append((role, views[0]))
            else:
                for i, v in enumerate(views, start=1):
                    out.append((f"{role} {i}", v))
        return out

    def _refresh_guidance(self) -> None:
        # Guidance and action feedback share one bottom status bar on steps 1-4.
        # On Export (step 5) the panel checklist already includes the guidance.
        notes = self.project.guidance or []
        lines = []
        for g in notes[:3]:
            sev = {"warn": "⚠", "info": "•"}.get(str(g.get("severity")), "•")
            lines.append(f"{sev} {g.get('message', '')}")
        self._guidance_text_cache = "\n".join(lines)
        if self.step == 4 or self._busy:
            return
        if not self.status_label.text() or self._status_is_guidance:
            self.status_label.setText(self._guidance_text_cache)
            self._status_is_guidance = True

    def _refresh_step_header(self) -> None:
        for i, btn in enumerate(self.step_buttons):
            with QSignalBlocker(btn):
                btn.setChecked(i == self.step)
            btn.setText(("✓ " if i < self.step else "") + STEP_LABELS[i])
            repolish(btn)
        self.back_btn.setVisible(self.step > 0)
        labels = {0: "Analyze photos →", 1: "Outline →", 2: "Parts & holes →", 3: "Export →", 4: "Export CAD files…"}
        self.next_btn.setText(labels[self.step])
        self.next_btn.setEnabled(bool(self.project.views) if self.step in (0, 1, 2, 3) else True)
        self.next_btn.setVisible(self.step < 4)

    def _refresh_all(self) -> None:
        self._refresh_step_header()
        self._refresh_guidance()
        self._refresh_photos_page()
        self._refresh_analyze_page()
        self._refresh_outline_page()
        self._refresh_parts_page()
        self._refresh_export_page()

    # ------------------------------------------------------------- steps --
    def go_step(self, step: int) -> None:
        step = max(0, min(4, int(step)))
        if step > 0 and not self.project.views:
            step = 0
        changed = step != self.step
        self.step = step
        self.stack.setCurrentIndex(step)
        if changed:
            self._set_status("")
        self._refresh_step_header()
        self._refresh_guidance()
        if step == 0:
            self._refresh_photos_page()
        elif step == 1:
            self._refresh_analyze_page()
        elif step == 2:
            self._refresh_outline_page()
        elif step == 3:
            self._refresh_parts_page()
        elif step == 4:
            self._refresh_export_page()

    def _on_step_pill(self, idx: int) -> None:
        if self._busy:
            return
        if idx == 1 and self.project.views and not any(v.get("processed") for v in self.project.views):
            self.start_analysis()
            return
        if idx == 0 or self.project.views:
            self.go_step(idx)

    def _on_back(self) -> None:
        if self._busy:
            return
        self.go_step(self.step - 1)

    def closeEvent(self, event) -> None:  # noqa: N802
        worker = self._worker
        if worker is not None and worker.isRunning():
            worker.cancel()
            worker.wait(3000)
        self._spinner_timer.stop()
        super().closeEvent(event)

    def _on_next(self) -> None:
        if self._busy:
            return
        if self.step == 0:
            if self.project.views:
                self.start_analysis()
            else:
                self._set_status("Import photos first.")
        elif self.step < 4:
            self.go_step(self.step + 1)

    # ------------------------------------------------------- step 1 photos --
    def choose_photos(self) -> None:
        if self._busy:
            return
        paths, _ = QFileDialog.getOpenFileNames(self, "Import board photos", str(Path.home()), "Images (*.png *.jpg *.jpeg *.webp *.tif *.tiff *.bmp);;All files (*)")
        if paths:
            self.import_photos(paths)

    def import_photos(self, paths: list[str]) -> None:
        if self._busy:
            self._set_status("Please wait — analysis is running.")
            return
        added = 0
        errors: list[str] = []
        for p in paths:
            try:
                self.project.add_photo(p)
                added += 1
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{Path(p).name}: {exc}")
        if added:
            self.project.save()
            self._clear_history()
            self._edit_loaded_key = None
            self._photo_selected_id = self.project.views[-1]["id"] if self.project.views else None
            self._refresh_photos_page()
            self._refresh_step_header()
        if errors:
            self._set_status("Could not add " + "; ".join(errors[:2]))
        elif added:
            self._set_status(f"Added {added} photo{'s' if added != 1 else ''}.")
        else:
            self._set_status("No photos added.")

    def _quality_lines(self, v: dict[str, Any]) -> list[str]:
        q = v.get("photo_quality") or {}
        lines: list[str] = []
        if q.get("ok", False):
            lines.append(f"Resolution {q.get('width', 0)} × {q.get('height', 0)} px · sharpness {float(q.get('sharpness', 0.0)):.0f}")
            if float(q.get("sharpness", 0.0)) < 40.0:
                lines.append("Soft photo — consider replacing it.")
            if min(int(q.get("width", 0)), int(q.get("height", 0))) < 700:
                lines.append("Low resolution — small details may be unclear.")
        dup = v.get("duplicate_of")
        if dup:
            try:
                other = self.project.view(str(dup))
                other_name = other.get("name", str(dup))
            except KeyError:
                other_name = str(dup)
            lines.append(f"Likely duplicate of {other_name}.")
        if not lines:
            lines.append("No preview information.")
        return lines

    def _thumbnail_icon(self, path: str) -> QIcon | None:
        p = Path(path)
        if not path or not p.is_file():
            return None
        try:
            key = (path, int(p.stat().st_mtime_ns))
        except OSError:
            return None
        if key in self._thumb_cache:
            return self._thumb_cache[key]
        reader = QImageReader(path)
        reader.setAutoTransform(True)
        size = reader.size()
        if size.isValid() and size.width() > 0 and size.height() > 0:
            scale = min(152.0 / size.width(), 112.0 / size.height())
            reader.setScaledSize(QSize(max(1, int(size.width() * scale)), max(1, int(size.height() * scale))))
        img = reader.read()
        if img.isNull():
            pix = QPixmap(path)
            icon = QIcon(pix.scaled(76, 56, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)) if not pix.isNull() else None
        else:
            icon = QIcon(QPixmap.fromImage(img))
        if icon is not None:
            self._thumb_cache[key] = icon
        return icon

    def _refresh_photos_page(self) -> None:
        with QSignalBlocker(self.photos_list):
            self.photos_list.clear()
            selected_row = -1
            for i, v in enumerate(self.project.views):
                q = v.get("photo_quality") or {}
                role = v["role"] if v.get("role") in ROLES else "auto"
                role_txt = role.upper() if role != "auto" else "Auto"
                flags = []
                if v.get("duplicate_of"):
                    flags.append("Duplicate?")
                if q.get("ok", False) and float(q.get("sharpness", 0.0)) < 40.0:
                    flags.append("Soft")
                flag_txt = (" · " + ", ".join(flags)) if flags else ""
                text = f"{v['name']}\n{role_txt} · {q.get('width', '—')}×{q.get('height', '—')}{flag_txt}"
                item = QListWidgetItem(text)
                item.setData(Qt.ItemDataRole.UserRole, v["id"])
                icon = self._thumbnail_icon(str(v.get("photo") or ""))
                if icon is not None:
                    item.setIcon(icon)
                if flags:
                    from PySide6.QtGui import QColor

                    item.setForeground(QColor("#fca5a5"))
                item.setToolTip("\n".join([v["name"], *self._quality_lines(v)]))
                self.photos_list.addItem(item)
                if v["id"] == self._photo_selected_id:
                    selected_row = i
            if self.project.views:
                if selected_row < 0:
                    selected_row = 0
                    self._photo_selected_id = self.project.views[0]["id"]
                self.photos_list.setCurrentRow(selected_row)
            else:
                self._photo_selected_id = None
        n = len(self.project.views)
        dups = sum(1 for v in self.project.views if v.get("duplicate_of"))
        soft = sum(1 for v in self.project.views if float((v.get("photo_quality") or {}).get("sharpness", 99.0)) < 40.0)
        if n:
            extra = []
            if dups:
                extra.append(f"{dups} duplicate{'s' if dups != 1 else ''}?")
            if soft:
                extra.append(f"{soft} soft")
            suffix = (" · " + " · ".join(extra)) if extra else ""
            self.photos_summary.setText(f"{n} photo{'s' if n != 1 else ''}{suffix}.")
        else:
            self.photos_summary.setText("No photos yet.")
        self.remove_photo_btn.setEnabled(bool(n) and not self._busy)
        self._refresh_photo_selection()

    def _on_photo_item(self, row: int) -> None:
        item = self.photos_list.item(row)
        if item is None:
            self._photo_selected_id = None
            self._refresh_photo_selection()
            return
        self._photo_selected_id = str(item.data(Qt.ItemDataRole.UserRole))
        self._refresh_photo_selection()

    def _refresh_photo_selection(self) -> None:
        v = None
        if self._photo_selected_id:
            try:
                v = self.project.view(self._photo_selected_id)
            except KeyError:
                v = None
        if v is None:
            self.photos_preview_title.setText("Photo preview")
            self.photos_preview.set_source(None)
            self.photos_quality_label.setText("Select a photo to preview it.")
            with QSignalBlocker(self.photos_role_combo):
                self.photos_role_combo.setCurrentIndex(0)
            with QSignalBlocker(self.photos_rotate_combo), QSignalBlocker(self.photos_flip_check):
                self.photos_rotate_combo.setCurrentIndex(0)
                self.photos_flip_check.setChecked(False)
            self.photos_role_combo.setEnabled(False)
            self.photos_rotate_combo.setEnabled(False)
            self.photos_flip_check.setEnabled(False)
            return
        self.photos_role_combo.setEnabled(not self._busy)
        self.photos_rotate_combo.setEnabled(not self._busy)
        self.photos_flip_check.setEnabled(not self._busy)
        self.photos_preview_title.setText(
            f"{v['name']} · {v.get('role', 'unknown')} · {int(v.get('rotation_deg', 0) or 0) % 360}°"
            + (" · Flip H" if v.get("flip_h") else "")
        )
        preview_path = v.get("photo")
        try:
            preview_path = self.project.oriented_photo_path(v["id"])
        except Exception:
            preview_path = v.get("photo")
        self.photos_preview.set_source(preview_path)
        self.photos_quality_label.setText("\n".join(self._quality_lines(v)))
        with QSignalBlocker(self.photos_role_combo):
            idx = self.photos_role_combo.findData(v.get("role") if v.get("role") in ROLES else "unknown")
            self.photos_role_combo.setCurrentIndex(max(0, idx))
        with QSignalBlocker(self.photos_rotate_combo), QSignalBlocker(self.photos_flip_check):
            idxr = self.photos_rotate_combo.findData(int(v.get("rotation_deg", 0) or 0) % 360)
            self.photos_rotate_combo.setCurrentIndex(max(0, idxr))
            self.photos_flip_check.setChecked(bool(v.get("flip_h")))

    def _on_photo_role_changed(self, _idx: int) -> None:
        if self._busy or not self._photo_selected_id:
            return
        v = None
        try:
            v = self.project.view(self._photo_selected_id)
        except KeyError:
            return
        role = str(self.photos_role_combo.currentData() or "unknown")
        try:
            self.project.set_photo_role(v["id"], role)
        except (KeyError, ValueError) as exc:
            self._set_status(str(exc))
            return
        self._clear_history()
        self._refresh_photos_page()
        self._refresh_step_header()
        label = "Auto" if role == "unknown" else role.capitalize()
        self._set_status(f"{v['name']}: {label}.")

    def _on_photo_orientation_changed(self, *_args) -> None:
        if self._busy or not self._photo_selected_id:
            return
        try:
            v = self.project.view(self._photo_selected_id)
        except KeyError:
            return
        rot = int(self.photos_rotate_combo.currentData() or 0)
        flip = bool(self.photos_flip_check.isChecked())
        was_processed = bool(v.get("processed"))
        try:
            self.project.set_photo_orientation(v["id"], rotation_deg=rot, flip_h=flip)
        except (KeyError, ValueError) as exc:
            self._set_status(str(exc))
            return
        self._clear_history()
        self._edit_loaded_key = None
        if was_processed:
            self._refresh_all()
        else:
            self._refresh_photos_page()
        self._refresh_step_header()
        orient = f"{rot}°" + (" + flip" if flip else "")
        self._set_status(f"{v['name']}: rotated {orient}." + (" Analysis updated." if was_processed else ""))

    def remove_selected_photo(self) -> None:
        if self._busy:
            return
        vid = self._photo_selected_id
        if vid is None:
            item = self.photos_list.currentItem()
            if item is not None:
                vid = str(item.data(Qt.ItemDataRole.UserRole))
        if vid:
            self._remove_view(vid)

    def remove_selected_analyze_photo(self) -> None:
        if self._busy:
            return
        item = self.analyze_list.currentItem()
        vid = str(item.data(Qt.ItemDataRole.UserRole)) if item is not None else self._selected_view_id
        if vid:
            self._remove_view(vid)

    def _remove_view(self, view_id: str) -> None:
        try:
            v = self.project.view(view_id)
        except KeyError:
            return
        name = v.get("name", view_id)
        self.project.remove_view(view_id)
        for attr in ("_selected_view_id", "_outline_view_id", "_edit_view_id", "_photo_selected_id"):
            if getattr(self, attr, None) == view_id:
                setattr(self, attr, None)
        self.project.save()
        self._clear_history()
        self._edit_loaded_key = None
        self._refresh_all()
        self._set_status(f"Removed {name}. {len(self.project.views)} left.")

    # ------------------------------------------------------ step 2 analyze --
    def analyze_photos(self, *, run_llm: bool | None = None) -> None:
        """Synchronous analysis entry (used by tests/smoke and scripting)."""
        if not self.project.views:
            self._set_status("Import photos first.")
            return
        if self._busy:
            return
        self._set_status("Analyzing photos…")
        QWidget.repaint(self)
        self.project.classify_roles()
        self.project.process_all(force=True)
        do_llm = self.auto_llm if run_llm is None else bool(run_llm)
        if do_llm and self._local_llm_available():
            self._set_status("Running AI hints…")
            QWidget.repaint(self)
            applied = self.run_local_llm(apply=True, refresh=False)
            if isinstance(applied, dict):
                self.last_llm_applied = applied
        self.project.refresh_photo_checks()
        self.project.compute_guidance()
        self.project.save()
        self._clear_history()
        self._edit_loaded_key = None
        self._selected_view_id = self.project.views[0]["id"]
        self.go_step(1)
        self._refresh_all()
        n_conn = len(self.project.top_connectors())
        self._set_status(f"Analysis complete: {len(self.project.views)} photos, {n_conn} connectors.")
        self._update_next_availability()

    def start_analysis(self, *, run_llm: bool | None = None, llm_only: bool = False, include_side: bool | None = None) -> bool:
        """Start non-blocking analysis/hints in a worker thread.

        Immediately switches to the Analyze step and shows a spinner/progress
        panel; the GUI thread stays responsive and Cancel is available.
        Returns True when a worker was started.
        """
        if self._busy:
            return False
        if not self.project.views:
            self._set_status("Import photos first.")
            return False
        avail = self._local_llm_available()
        if llm_only and not avail:
            msg = "AI hints aren't available on this computer. Import hints from a file instead."
            self._set_status(msg)
            return False
        do_llm = True if llm_only else (self.auto_llm if run_llm is None else bool(run_llm))
        include_side = bool(self.llm_include_side_check.isChecked()) if include_side is None else bool(include_side)
        helper_missing = bool(do_llm and not avail)
        if do_llm and not avail:
            do_llm = False
        self._llm_skip_note = " · AI hints unavailable" if helper_missing else ""
        self.project.save()
        self.go_step(1)
        self._selected_view_id = self._selected_view_id or self.project.views[0]["id"]
        self._refresh_analyze_page()
        title = "Running AI hints…" if llm_only else "Analyzing photos…"
        initial = "Running AI hints…" if llm_only else "Starting analysis…"
        llm_env: dict[str, str] = {}
        if avail:
            cache = self._llm_root / ".tmp" / "tools" / "hf-cache"
            if cache.is_dir():
                llm_env["HF_HOME"] = str(cache)
        worker = AnalysisWorker(
            self.project.dir,
            run_llm=do_llm,
            llm_only=llm_only,
            include_side=include_side,
            label_parts=bool(self.llm_parts_check.isChecked()),
            llm_script=str(self._llm_script) if avail else "",
            llm_py=str(self._llm_py) if avail else "",
            llm_root=str(self._llm_root) if avail else "",
            llm_env=llm_env,
            parent=self,
        )
        worker.progress.connect(self._on_worker_progress)
        worker.finished_ok.connect(self._on_worker_finished)
        worker.failed.connect(self._on_worker_failed)
        worker.cancelled.connect(self._on_worker_cancelled)
        self._worker = worker
        self._set_busy(True, title=title, message=initial)
        worker.start()
        return True

    def cancel_analysis(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self.analysis_progress_label.setText("Cancelling — stopping after the current step…")
            self._worker.cancel()

    def _tick_spinner(self) -> None:
        chars = "◐◓◑◒"
        self._spinner_index = (self._spinner_index + 1) % len(chars)
        self.analysis_spinner.setText(chars[self._spinner_index])

    def _set_busy(self, busy: bool, *, title: str = "", message: str = "") -> None:
        self._busy = bool(busy)
        if busy:
            self._undo_pending = None
            self._undo_tx_active = False
            self.analysis_progress_title.setText(title or "Working…")
            self.analysis_progress_label.setText(message or "Working…")
            self.analysis_panel.show()
            self._set_status("")
            self._spinner_timer.start()
            self._tick_spinner()
        else:
            self._spinner_timer.stop()
            self.analysis_panel.hide()
        editable = not busy
        for w in (
            self.add_photos_btn, self.remove_photo_btn, self.photos_role_combo, self.photos_list,
            self.photos_rotate_combo, self.photos_flip_check,
            self.analyze_list, self.role_combo, self.rotate_combo,
            self.flip_check, self.run_llm_btn, self.import_hints_btn,
            self.llm_include_side_check, self.llm_parts_check,
            self.back_btn, self.next_btn,
        ):
            w.setEnabled(editable)
        for b in self.step_buttons:
            b.setEnabled(editable)
        if not busy:
            self._refresh_step_header()
            self.remove_photo_btn.setEnabled(bool(self.project.views))
            self.run_llm_btn.setEnabled(True)
            self.import_hints_btn.setEnabled(True)
            self.role_combo.setEnabled(True)
            self.rotate_combo.setEnabled(True)
            self.flip_check.setEnabled(True)
            self.photos_role_combo.setEnabled(bool(self._photo_selected_id))
            self.photos_rotate_combo.setEnabled(bool(self._photo_selected_id))
            self.photos_flip_check.setEnabled(bool(self._photo_selected_id))
            self.add_photos_btn.setEnabled(True)
        self._update_history_actions()

    def _on_worker_progress(self, message: str) -> None:
        # Single progress location: the Analyze panel (spinner + bar + text).
        self.analysis_progress_label.setText(message)

    def _reload_project_from_disk(self) -> None:
        path = self.project.dir / "project.json"
        if not path.is_file():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            self.project = PlaneProject.from_dict(data, self.project.dir)
        except (OSError, json.JSONDecodeError, ValueError, TypeError, KeyError):
            return
        ids = {v["id"] for v in self.project.views}
        if self._selected_view_id not in ids:
            self._selected_view_id = self.project.views[0]["id"] if self.project.views else None
        if self._outline_view_id not in ids:
            self._outline_view_id = None
        if self._edit_view_id not in ids:
            self._edit_view_id = None
        self._edit_loaded_key = None
        try:
            self.project.migrate_side_geometry()
            self.project.ensure_all_padded_views()
            if self.project.project_cutouts(refresh_only=True):
                self.project.save()
        except Exception:  # noqa: BLE001
            pass
        self._clear_history()

    def _on_worker_finished(self, result: dict[str, Any]) -> None:
        worker = self._worker
        if worker is not None:
            worker.wait(1500)
        self._worker = None
        self._set_busy(False)
        data = result.get("project") or {}
        try:
            self.project = PlaneProject.from_dict(data, self.project.dir)
        except (ValueError, TypeError):
            self._reload_project_from_disk()
        self.last_llm_applied = result.get("llm_applied")
        self.project.refresh_photo_checks()
        self.project.compute_guidance()
        self.project.save()
        self._clear_history()
        self._edit_loaded_key = None
        self._selected_view_id = self.project.views[0]["id"] if self.project.views else None
        self.go_step(1)
        self._refresh_all()
        n_conn = len(self.project.all_connectors())
        suffix = self._llm_skip_note if getattr(self, "_llm_skip_note", "") else ""
        warnings = [str(w).strip() for w in (result.get("llm_warnings") or []) if str(w).strip()]
        warning_note = f" Warning: {warnings[0]}" if warnings else ""
        if isinstance(self.last_llm_applied, dict):
            applied = self.last_llm_applied
            self._set_status(
                f"Analysis complete. AI hints applied: {applied.get('features', 0)} labels, "
                f"{applied.get('ignored', 0)} items hidden. {len(self.project.views)} views, {n_conn} connectors.{warning_note}",
                sticky=bool(warnings),
            )
        else:
            self._set_status(
                f"Analysis complete: {len(self.project.views)} views, {n_conn} connectors{suffix}.{warning_note}",
                sticky=bool(warnings),
            )
        self._update_next_availability()

    def _on_worker_failed(self, message: str) -> None:
        worker = self._worker
        if worker is not None:
            worker.wait(1500)
        self._worker = None
        self._set_busy(False)
        self._reload_project_from_disk()
        self._clear_history()
        self._refresh_all()
        self._set_status(f"Analysis failed: {message}", sticky=True)

    def _on_worker_cancelled(self) -> None:
        worker = self._worker
        if worker is not None:
            worker.wait(1500)
        self._worker = None
        self._set_busy(False)
        self._reload_project_from_disk()
        self._clear_history()
        self._refresh_all()
        self._set_status("Analysis cancelled — previous results kept.", sticky=True)

    def _on_run_llm_clicked(self) -> None:
        if self._busy:
            return
        if not self.project.views:
            self._set_status("Import photos first.")
            return
        avail = self._local_llm_available()
        if not avail:
            msg = "AI hints aren't available on this computer. Import hints from a file instead."
            self._set_status(msg)
            return
        llm_only = all(v.get("processed") for v in self.project.views)
        self.start_analysis(run_llm=True, llm_only=llm_only, include_side=bool(self.llm_include_side_check.isChecked()))

    def _update_next_availability(self) -> None:
        if self.step == 1:
            self.next_btn.setEnabled(bool(self.project.views))

    def _local_llm_available(self) -> bool:
        script = Path.cwd() / "scripts" / "analyze_views_llm.py"
        repo_root = Path.cwd()
        for parent in Path(__file__).resolve().parents:
            if (parent / "scripts" / "analyze_views_llm.py").is_file():
                script = parent / "scripts" / "analyze_views_llm.py"
                repo_root = parent
                break
        py = repo_root / ".tmp" / "tools" / "mlx-vlm-env" / "bin" / "python"
        self._llm_script = script
        self._llm_py = py
        self._llm_root = repo_root
        return script.is_file() and py.is_file()

    def run_local_llm(self, *, apply: bool = True, refresh: bool = True, include_side: bool = False) -> dict[str, Any] | str:
        """Synchronous LLM-hints runner (kept for tests/API callers)."""
        if not self._local_llm_available():
            msg = "AI hints aren't available on this computer. Import hints from a file instead."
            self._set_status(msg, sticky=True)
            return msg
        selected = select_llm_views(self.project, include_side)
        if not selected:
            msg = "No processed top/bottom photos for AI hints."
            self._set_status(msg, sticky=True)
            return msg
        manifest_path = self.project.dir / "llm_manifest.json"
        manifest = {"views": {}}
        for v in selected:
            entry: dict[str, Any] = {"path": v.get("llm_input") or v.get("photo")}
            if v.get("llm_input") and v.get("llm_content_norm"):
                entry["content_norm"] = v["llm_content_norm"]
            origin = v.get("llm_origin_mm") or []
            size = v.get("llm_size_mm") or []
            if len(origin) == 2 and len(size) == 2:
                try:
                    entry["frame_mm"] = [float(origin[0]), float(origin[1]), float(size[0]), float(size[1])]
                except (TypeError, ValueError):
                    pass
            entry["project_role"] = str(v.get("role") or "")
            manifest["views"][v["name"]] = entry
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        out_json = self.project.dir / "llm_view_hints.json"
        env = dict(os.environ)
        cache = self._llm_root / ".tmp" / "tools" / "hf-cache"
        if cache.is_dir():
            env.setdefault("HF_HOME", str(cache))
        try:
            proc = subprocess.run(
                [str(self._llm_py), str(self._llm_script), "--manifest", str(manifest_path), "--out", str(out_json)],
                cwd=str(self._llm_root), env=env, capture_output=True, text=True, timeout=300,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            msg = f"AI hints failed: {exc}"
            self._set_status(msg, sticky=True)
            return msg
        if proc.returncode != 0 or not out_json.is_file():
            msg = f"AI hints failed: {(proc.stderr or proc.stdout)[-240:]}"
            self._set_status(msg, sticky=True)
            return msg
        if apply:
            try:
                data = json.loads(out_json.read_text(encoding="utf-8"))
                applied = self.project.apply_llm_hints(data)
            except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
                msg = f"AI hints could not be applied: {exc}"
                self._set_status(msg, sticky=True)
                return msg
            parts = self._run_local_parts(selected, env)
            if parts:
                applied = dict(applied or {})
                applied["parts"] = int(parts.get("features", 0))
                applied["parts_added"] = int(parts.get("added", 0))
            self.last_llm_applied = applied
            self.project.compute_guidance()
            self.project.save()
            self._clear_history()
            if refresh:
                self._refresh_all()
                warning = self._local_parts_warning
                self._set_status(
                    f"AI hints applied: {applied.get('features', 0)} labels, "
                    f"{applied.get('ignored', 0)} items hidden."
                    + (f" Warning: {warning}" if warning else ""),
                    sticky=bool(warning),
                )
            return applied
        return str(out_json)

    def _run_local_parts(self, selected: list[dict[str, Any]], env: dict[str, str]) -> dict[str, Any] | None:
        self._local_parts_warning = ""
        if not bool(self.llm_parts_check.isChecked()):
            return None
        script = Path(self._llm_script).with_name("detect_planes_llm.py")
        if not script.is_file():
            return None
        plan_views = [
            v for v in selected
            if v.get("role") in ("top", "bottom") and v.get("plane_image") and Path(str(v["plane_image"])).is_file()
        ]
        if not plan_views:
            return None
        manifest: dict[str, Any] = {"views": {}}
        for v in plan_views:
            local_w, local_h = plane_dims(v["role"], self.project.width_mm, self.project.depth_mm, self.project.height_mm)
            manifest["views"][v["name"]] = {
                "path": str(v["plane_image"]),
                "width_mm": float(local_w),
                "height_mm": float(local_h),
            }
        manifest_path = self.project.dir / "llm_parts_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        out_json = self.project.dir / "llm_part_hints.json"
        try:
            proc = subprocess.run(
                [str(self._llm_py), str(script), "--manifest", str(manifest_path), "--out", str(out_json)],
                cwd=str(self._llm_root), env=env, capture_output=True, text=True, timeout=300,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            msg = f"Part labelling skipped: {exc}"
            self._local_parts_warning = msg
            self._set_status(msg, sticky=True)
            return None
        if proc.returncode != 0 or not out_json.is_file():
            tail = ((proc.stderr or "") + (proc.stdout or ""))[-240:].strip()
            msg = f"Part labelling skipped: {tail or f'exit {proc.returncode}'}"
            self._local_parts_warning = msg
            self._set_status(msg, sticky=True)
            return None
        try:
            data = json.loads(out_json.read_text(encoding="utf-8"))
            return self.project.apply_part_hints(data)
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            msg = f"Part labelling skipped: {exc}"
            self._local_parts_warning = msg
            self._set_status(msg, sticky=True)
            return None

    def choose_hints_file(self) -> None:
        if self._busy:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Import AI hints", str(Path.home()), "JSON hints (*.json);;All files (*)")
        if path:
            self.import_hints_file(path)

    def import_hints_file(self, path: str | Path) -> None:
        if self._busy:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            self._set_status(f"Could not read hints: {exc}")
            return
        try:
            applied = self.project.apply_llm_hints(data)
        except (TypeError, ValueError, KeyError) as exc:
            self._set_status(f"Invalid hints file: {exc}")
            return
        self.project.compute_guidance()
        self.project.save()
        self._clear_history()
        self.last_llm_applied = applied
        self._refresh_all()
        self._set_status(f"AI hints applied: {applied.get('features', 0)} labels, {applied.get('ignored', 0)} items hidden.")

    def _refresh_analyze_page(self) -> None:
        avail = self._local_llm_available()
        if avail:
            tip = "Names parts and hides unrelated objects in top/bottom photos. Runs automatically during Analyze."
        else:
            tip = "AI hints aren't available on this computer. Import hints from a file instead."
        self.run_llm_btn.setToolTip(tip)
        with QSignalBlocker(self.analyze_list):
            self.analyze_list.clear()
            cur = self._current_view()
            for v in self.project.views:
                status = "✓" if v.get("processed") else "…"
                warn = "⚠" if v.get("status", "").startswith("review") or v.get("method") in ("rectangle_fallback", "llm_bbox_fallback") else ""
                dup = " · duplicate?" if v.get("duplicate_of") else ""
                item = QListWidgetItem(f"{status} {v['role'].upper()} · {v['name']}{dup} {warn}".strip())
                item.setData(Qt.ItemDataRole.UserRole, v["id"])
                self.analyze_list.addItem(item)
                if cur is not None and v["id"] == cur["id"]:
                    self.analyze_list.setCurrentItem(item)
        self._refresh_analyze_selection()

    def _on_analyze_item(self, row: int) -> None:
        item = self.analyze_list.item(row)
        if item is None:
            return
        self._selected_view_id = str(item.data(Qt.ItemDataRole.UserRole))
        self._guide_pending_axis = None
        self.analyze_preview.cancel_guide()
        self._refresh_analyze_selection()

    def _ensure_view_padded(self, view: dict[str, Any]) -> None:
        """Generate the padded side canvas for older projects when needed."""
        if str(view.get("role", "")) not in SIDE_ROLES or not view.get("processed"):
            return
        padded = view.get("padded_plane_image") or ""
        if padded and Path(padded).is_file():
            return
        try:
            self.project.ensure_padded_view_image(view["id"])
        except Exception:  # noqa: BLE001
            pass

    def _refresh_analyze_selection(self) -> None:
        v = self._current_view()
        if v is None:
            self.analyze_title.setText("No photo selected")
            self.analyze_preview.set_source(None)
            self.analyze_preview.set_guides({}, enabled=False)
            self.analyze_checklist.setText("Import and analyze photos first.")
            self.analyze_notes.setText("")
            self._refresh_guide_rows(None)
            return
        self.analyze_title.setText(f"{v['role'].upper()} · {v['name']}")
        self._ensure_view_padded(v)
        use_clean = self._preview_cleaned
        if use_clean:
            # Show the rectified photo itself rather than the masked LLM input:
            # landmarks that the cleanup hides remain visible for guide work.
            path = (
                v.get("padded_plane_image")
                or v.get("plane_image")
                or v.get("llm_input")
                or v.get("photo")
            )
        else:
            try:
                path = self.project.oriented_photo_path(v["id"])
            except Exception:
                path = v.get("photo")
        preview_path = path if path and Path(path).is_file() else v.get("photo")
        self.analyze_preview.set_source(preview_path)
        with QSignalBlocker(self.show_original_check):
            self.show_original_check.setChecked(not use_clean)
        with QSignalBlocker(self.role_combo), QSignalBlocker(self.rotate_combo), QSignalBlocker(self.flip_check):
            idx = self.role_combo.findData(v.get("role", "top"))
            self.role_combo.setCurrentIndex(max(0, idx))
            idxr = self.rotate_combo.findData(int(v.get("rotation_deg", 0) or 0) % 360)
            self.rotate_combo.setCurrentIndex(max(0, idxr))
            self.flip_check.setChecked(bool(v.get("flip_h")))
        m = v.get("metrics") or {}
        pre = v.get("preprocess") or {}
        nverts = len(v.get("outline_mm") or [])
        concave = m.get("outline_concave")
        fusion = m.get("outline_fusion") or {}
        quality = float(((m.get("view_quality") or {}).get("overall") or 0.0))
        quality_txt = "Good" if quality >= 0.6 else ("OK" if quality >= 0.3 else "Check photo")
        view_line = f"View: {str(v['role']).capitalize()} ({'manual' if v.get('role_source') == 'manual' else 'auto'})"
        if v.get("llm_role") and v.get("llm_role") != v.get("role"):
            view_line += f" · AI suggested {str(v['llm_role']).capitalize()}"
        shape_line = f"Outline: {nverts} points"
        if concave is not None:
            shape_line += f" · {concave} concave"
        if v.get("outline_source") == "fused_top_bottom" or fusion.get("fused"):
            shape_line += " · fused top+bottom"
        if v.get("shared_outline"):
            shape_line += " · shared"
        checklist = [f"Photo quality: {quality_txt}", view_line, shape_line]
        self.analyze_checklist.setText("\n".join(checklist))
        notes = []
        if v.get("duplicate_of"):
            notes.append("Duplicate photo — remove one copy.")
        if str(v.get("status", "")).startswith("review_outline") or v.get("method") in ("rectangle_fallback", "llm_bbox_fallback"):
            notes.append("Low-confidence outline — adjust points in Outline.")
        if v.get("hints") and v["hints"].get("notes"):
            notes.append("AI note: " + str(v["hints"].get("notes"))[:160])
        sa = v.get("side_analysis") if v.get("role") in SIDE_ROLES else None
        if isinstance(sa, dict) and sa.get("status") == "ok":
            segs = sa.get("segments") or []
            seg_txt = ", ".join(f"{s.get('label')} {float(s.get('height_mm', 0.0)):.1f} mm" for s in segs[:4])
            if seg_txt:
                notes.append("Measured heights: " + seg_txt)
        elif isinstance(sa, dict) and sa.get("status") == "no_matching_connectors":
            notes.append("No connectors assigned to this wall yet.")
        self.analyze_notes.setText("\n".join(notes))
        self._refresh_guide_rows(v, preview_path=preview_path, use_clean=use_clean)

    def _refresh_guide_rows(self, v: dict[str, Any] | None, *, preview_path: str | None = None, use_clean: bool | None = None) -> None:
        if v is None or str(v.get("role", "")) not in ROLE_LOCAL_AXES:
            for row in self._guide_rows.values():
                row["box"].setVisible(False)
                for w in (row["tag"], row["btn"], row["length"], row["clear"]):
                    w.setVisible(False)
            self.guide_section.setVisible(False)
            self.guide_box.setVisible(False)
            self.analyze_preview.set_guides({}, enabled=False)
            return
        allowed = ROLE_LOCAL_AXES[str(v["role"])]
        guides = v.get("guides") or {}
        processed = bool(v.get("processed")) and not self._busy
        if preview_path is None:
            preview_path = v.get("photo")
        preview_ok = bool(preview_path and Path(preview_path).is_file())
        can_edit = processed and preview_ok
        local_w, local_h = plane_dims(v["role"], self.project.width_mm, self.project.depth_mm, self.project.height_mm)
        ref_labels = {"X": "board width", "Y": "board depth", "Z": "board thickness"}
        for axis, row in self._guide_rows.items():
            visible = axis in allowed
            row["box"].setVisible(visible)
            for w in (row["tag"], row["btn"], row["length"], row["clear"]):
                w.setVisible(visible)
            if not visible:
                continue
            g = guides.get(axis)
            pending = self._guide_pending_axis == axis and can_edit
            row["btn"].setEnabled(can_edit)
            row["length"].setEnabled(bool(g) and can_edit)
            row["clear"].setEnabled(bool(g) and can_edit)
            row["btn"].setChecked(pending)
            row["btn"].setText("Cancel" if pending else ("Redraw" if g else "Draw"))
            ref = reference_length(axis, self.project.width_mm, self.project.depth_mm, self.project.board_thickness_mm)
            row["length"].setPlaceholderText(f"auto {ref:g}")
            row["length"].setToolTip(
                f"Exact {axis} length in mm. Leave blank to use {ref_labels[axis]} ({ref:g} mm)."
            )
            row["length"].setAccessibleName(f"{axis} guide length in mm")
            row["btn"].setToolTip(
                f"Cancel drawing the {axis} guide (Esc)."
                if pending
                else f"Redraw the {axis} guide from two points on the photo."
                if g
                else f"Draw a {axis} guide: click two points on the photo."
            )
            row["clear"].setToolTip(f"Clear the {axis} guide and reset its calibration.")
            with QSignalBlocker(row["length"]):
                if g and g.get("length_mm") is not None:
                    row["length"].setText(f"{float(g['length_mm']):g}")
                else:
                    row["length"].setText("")
        if not processed:
            self.guide_hint.setText("Available after analysis.")
        elif not preview_ok:
            self.guide_hint.setText("Preview image unavailable for this view.")
        else:
            self.guide_hint.setText("Click two points; drag endpoints to adjust. Guides are shared across matching views.")
        self.guide_section.setVisible(True)
        self.guide_box.setVisible(True)
        use_clean = self._preview_cleaned if use_clean is None else use_clean
        to_norm = lambda pts, view=v, lw=local_w, lh=local_h, clean=use_clean: plane_to_preview_norm(view, pts, lw, lh, use_clean=clean)
        from_norm = lambda pts, view=v, lw=local_w, lh=local_h, clean=use_clean: preview_norm_to_plane(view, pts, lw, lh, use_clean=clean)
        self.analyze_preview.set_guides(guides, to_norm=to_norm, from_norm=from_norm, enabled=can_edit)

    def _on_guide_cancelled(self) -> None:
        if self._guide_pending_axis is None:
            return
        self._guide_pending_axis = None
        self._refresh_guide_rows(self._current_view())

    def _on_guide_draw(self, axis: str) -> None:
        v = self._current_view()
        if v is None or self._busy or str(v.get("role", "")) not in ROLE_LOCAL_AXES:
            return
        if self._guide_pending_axis == axis:
            self._guide_pending_axis = None
            self.analyze_preview.cancel_guide()
        else:
            self._guide_pending_axis = axis
            self.analyze_preview.begin_guide(axis)
        self._refresh_guide_rows(v)

    def _on_guide_committed(self, axis: str, p1: list[float], p2: list[float]) -> None:
        v = self._current_view()
        if v is None or self._busy:
            return
        self._guide_pending_axis = None
        guides = {k: {"p1": list(g["p1"]), "p2": list(g["p2"]), "length_mm": g.get("length_mm")} for k, g in (v.get("guides") or {}).items()}
        old = guides.get(axis) or {}
        guides[axis] = {"p1": [round(float(p1[0]), 4), round(float(p1[1]), 4)], "p2": [round(float(p2[0]), 4), round(float(p2[1]), 4)], "length_mm": old.get("length_mm")}
        try:
            self._run_undoable(
                f"Set {axis} guide",
                lambda: self.project.set_view_guides(v["id"], guides),
                backup="images",
            )
        except ValueError as exc:
            self._set_status(str(exc))
            self.analyze_preview.cancel_guide()
            self._refresh_analyze_selection()
            return
        self._refresh_analyze_page()
        self._refresh_guidance()
        self._set_status(f"{axis} guide applied.")

    def _on_guide_length_changed(self, axis: str) -> None:
        v = self._current_view()
        if v is None or self._busy:
            return
        row = self._guide_rows.get(axis)
        if row is None:
            return
        g = (v.get("guides") or {}).get(axis)
        if not g:
            return
        text = row["length"].text().strip().replace(",", ".")
        length: float | None = None
        if text:
            try:
                length = float(text)
            except ValueError:
                self._set_status("Guide length must be a number.")
                self._refresh_analyze_selection()
                return
            if not math.isfinite(length) or length <= 0:
                self._set_status("Guide length must be positive.")
                self._refresh_analyze_selection()
                return
        guides = {k: {"p1": list(val["p1"]), "p2": list(val["p2"]), "length_mm": val.get("length_mm")} for k, val in (v.get("guides") or {}).items()}
        guides[axis] = {"p1": list(g["p1"]), "p2": list(g["p2"]), "length_mm": length}
        try:
            self._run_undoable(
                f"Change {axis} guide length",
                lambda: self.project.set_view_guides(v["id"], guides),
                backup="images",
            )
        except ValueError as exc:
            self._set_status(str(exc))
            self._refresh_analyze_selection()
            return
        self._refresh_analyze_page()
        self._refresh_guidance()

    def _on_guide_clear(self, axis: str) -> None:
        v = self._current_view()
        if v is None or self._busy:
            return
        guides = {k: {"p1": list(g["p1"]), "p2": list(g["p2"]), "length_mm": g.get("length_mm")} for k, g in (v.get("guides") or {}).items() if k != axis}
        try:
            self._run_undoable(
                f"Clear {axis} guide",
                lambda: self.project.set_view_guides(v["id"], guides),
                backup="images",
            )
        except ValueError as exc:
            self._set_status(str(exc))
            return
        self._guide_pending_axis = None
        self.analyze_preview.cancel_guide()
        self._refresh_analyze_page()
        self._refresh_guidance()

    def set_preview_mode(self, *, cleaned: bool) -> None:
        self._preview_cleaned = bool(cleaned)
        self._guide_pending_axis = None
        self.analyze_preview.cancel_guide()
        self._refresh_analyze_selection()

    def apply_role_transform(self) -> None:
        if self._busy:
            return
        v = self._current_view()
        if v is None:
            return
        role = str(self.role_combo.currentData() or v["role"])
        rot = int(self.rotate_combo.currentData() or 0)
        flip = bool(self.flip_check.isChecked())
        try:
            self.project.apply_view_role_transform(v["id"], role, rot, flip)
        except (KeyError, ValueError) as exc:
            self._set_status(str(exc))
            return
        self._clear_history()
        self._edit_loaded_key = None
        self._refresh_all()
        self._set_status(f"{v['name']}: {str(role).capitalize()}, {rot}°" + (", flipped" if flip else "") + ".")

    # ------------------------------------------------------- step 3 outline --
    def _refresh_outline_page(self) -> None:
        # rebuild tabs
        while self.outline_tabs_layout.count():
            item = self.outline_tabs_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        rows = self._outline_views()
        if not rows:
            self.outline_title.setText("No plan view")
            self.outline_info.setText("Import/assign a top or bottom photo in Analyze.")
            self.outline_canvas.set_image(None)
            return
        current = self._outline_view_id
        if current is None or not any(v["id"] == current for _k, v in rows):
            current = rows[0][1]["id"]
        self._outline_view_id = current
        for key, v in rows:
            label = "Top + Bottom" if key == "top_bottom" else key.capitalize()
            btn = make_button(label, variant="outline", size="small")
            btn.setCheckable(True)
            btn.setProperty("role", "scope")
            btn.setChecked(v["id"] == current)
            btn.clicked.connect(lambda _c=False, vid=v["id"]: self.select_outline_view(vid))
            self.outline_tabs_layout.addWidget(btn)
        self._load_outline_view(current)

    def select_outline_view(self, view_id: str) -> None:
        self._outline_view_id = str(view_id)
        self._refresh_outline_page()

    def _load_outline_view(self, view_id: str) -> None:
        try:
            v = self.project.view(view_id)
        except KeyError:
            return
        self._ensure_view_padded(v)
        adapter = ViewState(self.project, v)
        adapter.shape_edit_mode = True
        adapter.planes_edit_mode = False
        self._outline_adapter = adapter
        self.outline_canvas.state = adapter
        self.outline_canvas.show_uncut_reference = False
        img = v.get("plane_image") or ""
        img_rect: tuple[float, float, float, float] | None = None
        pad = 0.0
        padded = v.get("padded_plane_image") or ""
        origin = v.get("padded_origin_mm") or []
        size = v.get("padded_size_mm") or []
        if (
            padded
            and Path(padded).is_file()
            and len(origin) == 2
            and len(size) == 2
        ):
            img = padded
            x0, y0 = float(origin[0]), float(origin[1])
            img_rect = (x0, y0, x0 + float(size[0]), y0 + float(size[1]))
            lw, lh = adapter.board_dims()
            pad = max(abs(x0), abs(y0), abs((x0 + float(size[0])) - lw), abs((y0 + float(size[1])) - lh), 12.0)
        pad = max(pad, PLANE_PAD_MM)
        self.outline_canvas.set_view_pad_mm(pad)
        self.outline_canvas.set_image(img if img and Path(img).is_file() else None, rect_mm=img_rect)
        self.outline_canvas.refresh_geometry(reset_view=True)
        self.outline_add_btn.setChecked(False)
        role = v["role"]
        m = v.get("metrics") or {}
        nt = len(v.get("outline_mm") or [])
        self.outline_title.setText(f"Board outline · {role.upper()}")
        txt = f"{nt} points"
        if m.get("outline_concave") is not None:
            txt += f" · {m.get('outline_concave')} concave"
        self.outline_info.setText(txt)
        if role in PLAN_ROLES:
            role_views = self.project.views_for_role(role)
            plan_views = [x for x in self.project.views if x.get("role") in PLAN_ROLES]
            other = "BOTTOM" if role == "top" else "TOP"
            other_count = len(self.project.views_for_role("bottom" if role == "top" else "top"))
            suffix = f" · {role_views.index(v) + 1}/{len(role_views)}" if len(role_views) > 1 else ""
            self.outline_title.setText(f"Board outline · {role.upper()}{suffix}")
            if len(plan_views) > 1:
                self.outline_title.setText(f"Board outline · {role.upper()}{suffix} · shared")
                self.top_bottom_note.setText(f"Shared with {other.lower().capitalize()} — edits apply to both sides.")
            elif other_count == 0:
                self.top_bottom_note.setText(f"Only {role.upper()} — add a {other.lower()} photo to share the outline.")
            else:
                self.top_bottom_note.setText("Edits apply to the shared outline.")
        else:
            self.top_bottom_note.setText("Side profile — drag points to match the photo edges.")
        self.outline_hint.setText("Click edge to add point · drag to move · Delete removes")
        with QSignalBlocker(self.width_edit), QSignalBlocker(self.depth_edit), QSignalBlocker(self.height_edit), QSignalBlocker(self.base_z_edit), QSignalBlocker(self.thickness_edit):
            self.width_edit.setText(f"{self.project.width_mm:g}")
            self.depth_edit.setText(f"{self.project.depth_mm:g}")
            self.height_edit.setText(f"{self.project.height_mm:g}")
            self.base_z_edit.setText(f"{self.project.board_top_z_mm:g}")
            self.thickness_edit.setText(f"{self.project.board_thickness_mm:g}")
        self._refresh_outline_point_fields()
        self._refresh_outline_measurements(v)
        self.outline_canvas.update()

    def _refresh_outline_point_fields(self) -> None:
        st = self._outline_adapter
        if st is None:
            return
        idx = st.selected_shape_vertex
        has = idx is not None and 0 <= idx < len(st.shape_draft)
        for ed, val in ((self.pt_x, st.shape_draft[idx][0] if has else None), (self.pt_y, st.shape_draft[idx][1] if has else None)):
            ed.setEnabled(has)
            with QSignalBlocker(ed):
                ed.setText(f"{float(val):.3f}" if val is not None else "")
        self.outline_delete_btn.setEnabled(has and len(st.shape_draft) > 3)
        if not has:
            self.outline_point_title.setText("Click a point on the outline.")
            self.outline_selected_edges.setText("")
            return
        n = len(st.shape_draft)
        i_prev, i_next = (idx - 1) % n, (idx + 1) % n
        self.outline_point_title.setText(f"Point V{idx + 1}")
        curv = st.shape_draft[idx]
        prev = st.shape_draft[i_prev]
        nxt = st.shape_draft[i_next]

        def _edge_text(a: list[float], b: list[float], ai: int, bi: int) -> str:
            dx, dy = float(b[0]) - float(a[0]), float(b[1]) - float(a[1])
            return f"V{ai + 1}→V{bi + 1}  {math.hypot(dx, dy):.2f} mm  (Δ {dx:.2f}, {dy:.2f})"

        if n >= 3:
            self.outline_selected_edges.setText(
                _edge_text(prev, curv, i_prev, idx) + "\n" + _edge_text(curv, nxt, idx, i_next)
            )
        else:
            self.outline_selected_edges.setText("")

    def _refresh_outline_measurements(self, v: dict[str, Any] | None = None, poly: list[list[float]] | None = None) -> None:
        if poly is None:
            st = self._outline_adapter
            if st is not None and v is not None and str(st.view.get("id")) == str(v.get("id")):
                poly = [[float(p[0]), float(p[1])] for p in st.shape_draft]
            elif v is not None:
                poly = [[float(p[0]), float(p[1])] for p in (v.get("outline_mm") or [])]
            else:
                poly = []
        meas = measure_outline_mm(poly or [])
        self.outline_measure_label.setText(
            f"Outline extents: {float(meas['width_mm']):.2f} × {float(meas['height_mm']):.2f} mm · "
            f"perimeter {float(meas['perimeter_mm']):.2f} mm"
        )


    def _on_outline_add_toggled(self, checked: bool) -> None:
        st = self._outline_adapter
        if st is None:
            return
        st.shape_add_mode = bool(checked)
        self.outline_canvas.update()

    def _outline_escape(self) -> None:
        st = self._outline_adapter
        if st is None:
            return
        st.shape_add_mode = False
        with QSignalBlocker(self.outline_add_btn):
            self.outline_add_btn.setChecked(False)
        st.selected_shape_vertex = None
        self._refresh_outline_point_fields()
        self.outline_canvas.update()

    def _on_outline_canvas_changed(self, kind: str) -> None:
        if self._updating or self._outline_adapter is None or self._outline_view_id is None:
            return
        st = self._outline_adapter
        if kind == "selection":
            self._refresh_outline_point_fields()
            return
        if kind == "shape":
            v = self.project.view(self._outline_view_id)
            ctx = None if self._undo_tx_active else self._begin_external_edit("outline")
            try:
                self.project.update_outline(v["id"], st.shape_draft)
            except ValueError as exc:
                self._set_status(str(exc))
                return
            self.project.save()
            if self._undo_tx_active:
                self._commit_undo_transaction()
            elif ctx is not None:
                self._commit_external_edit("Edit outline", ctx)
            self._refresh_outline_point_fields()
            self._refresh_outline_info_light(v)
            self._refresh_outline_measurements(v)
            self.outline_canvas.update()
            self._refresh_guidance()

    def _refresh_outline_info_light(self, v: dict[str, Any]) -> None:
        m = v.get("metrics") or {}
        nt = len(v.get("outline_mm") or [])
        txt = f"{nt} points"
        if m.get("outline_concave") is not None:
            txt += f" · {m.get('outline_concave')} concave"
        self.outline_info.setText(txt)

    def _on_outline_point_edited(self) -> None:
        st = self._outline_adapter
        if st is None or self._outline_view_id is None:
            return
        idx = st.selected_shape_vertex
        if idx is None or idx >= len(st.shape_draft):
            return
        try:
            x, y = float(self.pt_x.text().replace(",", ".")), float(self.pt_y.text().replace(",", "."))
        except ValueError:
            self._set_status("Point coordinates must be numbers.")
            return
        xmin, ymin, xmax, ymax = st.outline_edit_bounds()
        if not (math.isfinite(x) and math.isfinite(y)) or not (xmin - 1e-6 <= x <= xmax + 1e-6 and ymin - 1e-6 <= y <= ymax + 1e-6):
            self._set_status(
                f"Point must stay within X {xmin:.1f}…{xmax:.1f} mm, Y {ymin:.1f}…{ymax:.1f} mm (padded photo margin)."
            )
            return
        st.shape_draft[idx] = [round(x, 4), round(y, 4)]
        try:
            self._run_undoable(
                "Edit outline",
                lambda: (self.project.update_outline(self._outline_view_id, st.shape_draft), self.project.save()),
                backup="outline",
                coalesce_key=f"outline-point:{self._outline_view_id}:{idx}",
            )
        except ValueError as exc:
            self._set_status(str(exc))
            return
        self._refresh_outline_point_fields()
        self._refresh_outline_measurements(self.project.view(self._outline_view_id))
        self.outline_canvas.update()
        self._refresh_guidance()

    def _delete_outline_selection(self) -> None:
        st = self._outline_adapter
        if st is None or self._outline_view_id is None:
            return
        idx = st.selected_shape_vertex
        if idx is None or idx >= len(st.shape_draft) or len(st.shape_draft) <= 3:
            return
        st.shape_draft.pop(idx)
        st.selected_shape_vertex = min(idx, len(st.shape_draft) - 1)
        try:
            self._run_undoable(
                "Delete outline point",
                lambda: (self.project.update_outline(self._outline_view_id, st.shape_draft), self.project.save()),
                backup="outline",
            )
        except ValueError as exc:
            self._set_status(str(exc))
            return
        self._refresh_outline_point_fields()
        self._refresh_outline_info_light(self.project.view(self._outline_view_id))
        self._refresh_outline_measurements(self.project.view(self._outline_view_id))
        self.outline_canvas.update()

    def apply_dimensions(self) -> None:
        def parse(ed: QLineEdit) -> float | None:
            try:
                val = float(ed.text().replace(",", "."))
            except ValueError:
                return None
            return val if math.isfinite(val) else None

        w, d, h, z, th = (parse(x) for x in (self.width_edit, self.depth_edit, self.height_edit, self.base_z_edit, self.thickness_edit))
        if w is None or d is None or h is None or z is None or th is None or min(w, d, h, th) <= 0 or z < 0:
            self._set_status("Board size and thickness must be greater than 0.")
            return
        self.project.rebuild_geometry(width_mm=w, depth_mm=d, height_mm=h, board_top_z_mm=z, board_thickness_mm=th)
        self.project.compute_guidance()
        self.project.save()
        self._clear_history()
        self._edit_loaded_key = None
        self._refresh_all()
        top = self.project.top_view()
        meas = (top or {}).get("outline_measurements") or {}
        if meas:
            self._set_status(
                f"Board size {w:g} × {d:g} mm applied · outline "
                f"{float(meas['width_mm']):.2f} × {float(meas['height_mm']):.2f} mm."
            )
        else:
            self._set_status(f"Board size {w:g} × {d:g} mm applied, height {h:g} mm, PCB {th:g} mm.")

    # -------------------------------------------------- step 4 parts/holes --
    def _refresh_parts_page(self) -> None:
        entries = self._role_views()
        if self._edit_scope == "holes":
            entries = [v for v in entries if v.get("role") in PLAN_ROLES]
        valid_ids = {str(v["id"]) for v in entries}
        if self._edit_scope == "holes":
            if self._edit_view_id not in valid_ids:
                top = self.project.top_view()
                if top is not None and str(top["id"]) in valid_ids:
                    self._edit_view_id = str(top["id"])
                elif entries:
                    self._edit_view_id = str(entries[0]["id"])
                else:
                    self._edit_view_id = None
        else:
            if self._edit_view_id not in valid_ids:
                self._edit_view_id = str(entries[0]["id"]) if entries else (self.project.views[0]["id"] if self.project.views else None)
        with QSignalBlocker(self.edit_view_combo):
            self.edit_view_combo.clear()
            for v in entries:
                label = f"{v['role'].upper()} · {v['name']}"
                self.edit_view_combo.addItem(label, v["id"])
            idx = self.edit_view_combo.findData(self._edit_view_id)
            if idx >= 0:
                self.edit_view_combo.setCurrentIndex(idx)
        self.edit_view_combo.setEnabled(bool(entries))
        with QSignalBlocker(self.parts_scope_btn), QSignalBlocker(self.holes_scope_btn):
            self.parts_scope_btn.setChecked(self._edit_scope == "parts")
            self.holes_scope_btn.setChecked(self._edit_scope == "holes")
        with QSignalBlocker(self.edit_uncut_check):
            if self._edit_scope == "parts":
                self.edit_uncut_check.setEnabled(True)
                self.edit_uncut_check.setChecked(self._parts_full_photo)
            else:
                self.edit_uncut_check.setEnabled(False)
                self.edit_uncut_check.setChecked(True)
        self.edit_uncut_check.setVisible(self._edit_scope == "parts")
        self._load_edit_view()
        if self._edit_scope == "parts":
            self.edit_add_btn.setText("+ Add part")
            self.edit_add_btn.setToolTip("Add a part box at the board center; drag it into place.")
            self.edit_add_btn.setEnabled(self._edit_adapter is not None and self._edit_adapter.planes_edit_mode)
            self.edit_delete_btn.setVisible(False)
            self.edit_uncut_check.setToolTip("Show the whole photo and a dashed outline without cut-outs.")
            self.edit_view_combo.setToolTip("View to edit components in.")
            self.edit_hint.setText(
                "Drag to move · corner handles resize · Delete key removes the whole part · "
                "green = board edge, dashed = full-photo reference."
            )
            self.part_box.show()
            self.parts_list_box.show()
            self.holes_list_box.hide()
            self.edit_inspector_sep.show()
            self.hole_box.hide()
            self.edit_title.setText("Parts")
            self._refresh_parts_list()
        else:
            self.edit_add_btn.setText("+ Add hole")
            self.edit_add_btn.setToolTip("Place a new hole inside the board.")
            role = str(self._edit_adapter.view.get("role", "")) if self._edit_adapter is not None else ""
            self.edit_add_btn.setEnabled(self._edit_adapter is not None and role in PLAN_ROLES)
            self.edit_delete_btn.setVisible(True)
            self.edit_delete_btn.setToolTip("Delete the selected hole.")
            self.edit_uncut_check.setToolTip("Holes are edited on the full photo.")
            self.edit_view_combo.setToolTip("Top or bottom plan view — holes stay mirrored.")
            plan_roles = {str(v.get("role")) for v in entries}
            hint = "Drag holes to move · Delete removes"
            if {"top", "bottom"} <= plan_roles:
                hint += " · Top and Bottom stay mirrored"
            if not entries:
                hint = "Add a Top or Bottom photo first to edit mounting holes."
            self.edit_hint.setText(hint)
            self.part_box.hide()
            self.parts_list_box.hide()
            self.edit_inspector_sep.show()
            self.hole_box.show()
            self.edit_title.setText("Holes")
            self._refresh_holes_list()

    def _load_edit_view(self, *, reset_view: bool | None = None) -> None:
        if self._edit_scope == "holes":
            v = None
            if self._edit_view_id:
                try:
                    cand = self.project.view(self._edit_view_id)
                except KeyError:
                    cand = None
                if cand is not None and cand.get("role") in PLAN_ROLES:
                    v = cand
            if v is None:
                v = self.project.top_view()
            if v is None:
                plan_views = self.project.plan_views()
                v = plan_views[0] if plan_views else None
        else:
            v = None
            if self._edit_view_id:
                try:
                    v = self.project.view(self._edit_view_id)
                except KeyError:
                    v = None
            if v is None:
                v = self._current_view()
        if v is None:
            self._edit_adapter = None
            self._edit_loaded_key = None
            self.edit_canvas.set_image(None)
            self._refresh_edit_inspector()
            return
        self._ensure_view_padded(v)
        self._edit_view_id = v["id"]
        key = (self._edit_scope, str(v["id"]))
        if reset_view is None:
            reset_view = key != self._edit_loaded_key
        self._edit_loaded_key = key
        adapter = ViewState(self.project, v)
        if self._edit_scope == "parts":
            adapter.shape_edit_mode = False
            adapter.planes_edit_mode = True
            adapter.show_all_detected = False
            adapter.plane_draft = [dict(f) for f in (v.get("features") or [])]
        else:
            adapter.shape_edit_mode = False
            adapter.planes_edit_mode = False
            adapter.show_all_detected = True
            adapter.selected_hole_id = None
            adapter.hole_add_mode = False
            adapter.hole_dirty = False
        self._edit_adapter = adapter
        self.edit_canvas.state = adapter
        img = v.get("plane_image") or ""
        img_rect: tuple[float, float, float, float] | None = None
        self.edit_canvas.show_uncut_reference = bool(self.edit_uncut_check.isChecked()) and self._edit_scope == "parts"
        padded = v.get("padded_plane_image") or ""
        origin = v.get("padded_origin_mm") or []
        size = v.get("padded_size_mm") or []
        use_padded = bool(padded) and Path(padded).is_file() and len(origin) == 2 and len(size) == 2
        if use_padded:
            img = padded
            x0, y0 = float(origin[0]), float(origin[1])
            img_rect = (x0, y0, x0 + float(size[0]), y0 + float(size[1]))
            lw, lh = adapter.board_dims()
            pad = max(abs(x0), abs(y0), abs((x0 + float(size[0])) - lw), abs((y0 + float(size[1])) - lh), 12.0)
            self.edit_canvas.set_view_pad_mm(pad)
        else:
            self.edit_canvas.set_view_pad_mm(12.0 if self._edit_scope == "parts" else 0.0)
        self.edit_canvas.set_image(img if img and Path(img).is_file() else None, rect_mm=img_rect)
        self.edit_canvas.refresh_geometry(reset_view=bool(reset_view))
        self._refresh_edit_inspector()
        self._update_parts_list_buttons()

    def _refresh_parts_list(self) -> None:
        if not hasattr(self, "parts_list"):
            return
        selected_keys: set[str] = set()
        for item in self.parts_list.selectedItems():
            data = item.data(Qt.ItemDataRole.UserRole) or {}
            selected_keys.update(str(k) for k in data.get("member_keys") or [])
        parts = self.project.joint_parts(include_disabled=True, include_side_only=True, include_side_members=True)
        role_order = {"top": 0, "bottom": 1, "front": 2, "right": 3, "back": 4, "left": 5}
        role_by_view = {str(v.get("id")): str(v.get("role", "")) for v in self.project.views}
        current_vid = str(self._edit_view_id or (self._edit_adapter.view.get("id") if self._edit_adapter is not None else "") or "")
        with QSignalBlocker(self.parts_list):
            self.parts_list.clear()
            for rep in parts:
                both = bool(rep.get("seen_from_both_sides"))
                disabled = bool(rep.get("disabled"))
                manual_joined = bool(rep.get("manual_joined"))
                keys = [str(k) for k in (rep.get("member_keys") or [])]
                view_ids = rep.get("member_views") or rep.get("seen_in_views") or []
                roles = sorted(
                    {role_by_view.get(str(vid), "") for vid in view_ids if role_by_view.get(str(vid), "")},
                    key=lambda r: role_order.get(r, 9),
                )
                views_text = ", ".join(r.capitalize() for r in roles) or str(rep.get("side", "?")).capitalize()
                if both and "top" in roles and "bottom" in roles:
                    tag = "TOP+BOTTOM" + "".join(f"+{r.upper()}" for r in roles if r not in ("top", "bottom"))
                else:
                    tag = "+".join(r.upper() for r in roles) or str(rep.get("side", "?")).upper()
                local_ids = [k.split(":", 1)[-1] for k in keys if ":" in k]
                ids_text = " · ".join(local_ids[:3]) + (f" +{len(local_ids) - 3}" if len(local_ids) > 3 else "")
                in_view = (not current_vid) or any(k.startswith(current_vid + ":") for k in keys)
                txt = f"{rep.get('label', 'Part')} · {views_text}" + (" · Hidden" if disabled else "")
                item = QListWidgetItem(txt)
                if disabled:
                    item.setForeground(QColor("#64748b"))
                item.setData(Qt.ItemDataRole.UserRole, {
                    "member_keys": keys,
                    "id": rep.get("id"),
                    "label": rep.get("label"),
                    "kind": rep.get("kind"),
                    "side": rep.get("side"),
                    "seen_from_both_sides": both,
                    "disabled": disabled,
                    "assigned_side_views": rep.get("assigned_side_views") or [],
                    "has_plan": bool(rep.get("has_plan", True)),
                    "display_label": str(rep.get("label", "Part")),
                    "roles_tag": tag,
                    "views_text": views_text,
                    "ids_text": ids_text,
                    "manual_joined": manual_joined,
                    "in_current_view": in_view,
                })
                tip_lines = [
                    f"{rep.get('label', '')} ({rep.get('kind', '')})",
                    f"Shown on: {views_text}",
                    f"Boxes: {', '.join(keys)}",
                ]
                if rep.get("member_labels"):
                    tip_lines.append(f"labels: {', '.join(str(x) for x in rep.get('member_labels') or [])}")
                if not rep.get("has_plan", True):
                    tip_lines.append("Side-only part — select it with a plan part and Join, or place it on Top/Bottom.")
                if manual_joined:
                    tip_lines.append("Joined manually — use Split to separate.")
                if not in_view and keys:
                    target_role = role_by_view.get(keys[0].split(":", 1)[0], "")
                    tip_lines.append(
                        f"Not in this view — double-click to switch to {target_role.upper() or 'another'} view."
                    )
                if disabled:
                    tip_lines.append("Hidden: excluded from cutouts/3D/exports. Use Enable to restore.")
                item.setToolTip("\n".join(tip_lines))
                self.parts_list.addItem(item)
                if selected_keys and set(keys) & selected_keys:
                    item.setSelected(True)
        self._on_parts_list_selection()

    def _selected_part_rows(self) -> list[dict[str, Any]]:
        if not hasattr(self, "parts_list"):
            return []
        return [dict(item.data(Qt.ItemDataRole.UserRole) or {}) for item in self.parts_list.selectedItems()]

    def _role_for_view_id(self, view_id: str) -> str:
        try:
            return str(self.project.view(view_id).get("role", ""))
        except KeyError:
            return ""

    def _update_part_view_buttons(self, rows: list[dict[str, Any]]) -> None:
        if not hasattr(self, "parts_view_btns"):
            return
        available_roles = {str(v.get("role")) for v in self._role_views()}
        row = rows[0] if len(rows) == 1 and not rows[0].get("disabled") else None
        selected_roles: set[str] = set()
        if row is not None:
            selected_roles = {
                self._role_for_view_id(k.split(":", 1)[0])
                for k in (row.get("member_keys") or [])
                if ":" in str(k)
            }
        for role, btn in self.parts_view_btns.items():
            if role not in available_roles:
                enabled = False
                checked = False
                tip = f"No {role.capitalize()} photo imported — add one in Step 1."
            elif row is None:
                enabled = False
                checked = False
                tip = "Select one visible part to choose the views where it appears."
            elif role in SIDE_ROLES and not row.get("has_plan", True):
                if role in selected_roles:
                    enabled = True
                    checked = True
                    tip = f"Part appears on {role.capitalize()}. Click to remove it from {role.capitalize()}."
                else:
                    enabled = False
                    checked = False
                    tip = "Place this part on Top or Bottom first, then add side views."
            else:
                enabled = True
                checked = role in selected_roles
                if checked:
                    tip = f"Part appears on {role.capitalize()}. Click to remove it from {role.capitalize()}."
                else:
                    tip = f"Place this part on {role.capitalize()}."
                    if role in SIDE_ROLES:
                        tip += " This adds a matching opening in the enclosure wall."
            with QSignalBlocker(btn):
                btn.setEnabled(enabled)
                btn.setChecked(checked)
                btn.setText(role.capitalize())
            btn.setToolTip(tip)

    def _update_parts_list_buttons(self) -> None:
        if not hasattr(self, "parts_join_btn"):
            return
        rows = self._selected_part_rows()
        all_keys = {str(k) for row in rows for k in (row.get("member_keys") or [])}
        any_multi = any(len(row.get("member_keys") or []) > 1 for row in rows)
        active_rows = [r for r in rows if not r.get("disabled")]
        can_join = len(active_rows) >= 2 and len(all_keys) >= 2
        can_split = len(rows) == 1 and any_multi
        self.parts_join_btn.setEnabled(can_join)
        self.parts_split_btn.setEnabled(can_split)
        total = self.parts_list.count() if hasattr(self, "parts_list") else 0
        if hasattr(self, "parts_list_summary"):
            selected = len(rows)
            noun = f"part{'s' if total != 1 else ''}"
            summary = f"{total} {noun}" + (f" · {selected} selected" if selected else "")
            self.parts_list_summary.setText(summary)
            self.parts_list.setFixedHeight(max(64, min(224, total * _PartRowDelegate.ROW_HEIGHT + 8)))
            tone = "ok" if can_join else "muted"
            if self.parts_list_summary.property("tone") != tone:
                self.parts_list_summary.setProperty("tone", tone)
                repolish(self.parts_list_summary)
        self.parts_join_btn.setText(f"Join ({len(active_rows)})" if len(active_rows) >= 2 else "Join")
        join_variant = "primary" if can_join else "outline"
        if self.parts_join_btn.property("variant") != join_variant:
            self.parts_join_btn.setProperty("variant", join_variant)
            repolish(self.parts_join_btn)
        self.parts_join_btn.setToolTip(
            "Merge selected rows into one physical part."
            if can_join else
            "Hidden rows can't be joined. Enable them first."
            if len(rows) >= 2 and len(active_rows) < 2 else
            "Select 2 or more rows (Ctrl/⌘-click) to join duplicate parts."
        )
        self.parts_split_btn.setToolTip(
            "Separate this row into independent boxes/views."
            if can_split else
            "Select a single merged part to split."
            if len(rows) > 1 else
            "This part has only one box — nothing to split."
            if len(rows) == 1 else
            "Select a merged part to split."
        )
        if hasattr(self, "parts_remove_btn"):
            self.parts_remove_btn.setEnabled(bool(rows))
            self.parts_toggle_btn.setEnabled(bool(rows))
            all_disabled = bool(rows) and all(bool(r.get("disabled")) for r in rows)
            self.parts_toggle_btn.setText("Enable" if all_disabled else "Disable")
            self.parts_toggle_btn.setToolTip(
                "Include the selected part in cutouts, 3D and exports again."
                if all_disabled else
                "Hide the selected part from cutouts, 3D and exports without deleting it."
            )
        self._update_part_view_buttons(rows)

    def _refresh_holes_list(self) -> None:
        if not hasattr(self, "holes_list"):
            return
        st = self._edit_adapter
        holes = list(st.hole_draft) if st is not None and st.view.get("role") in PLAN_ROLES else []
        with QSignalBlocker(self.holes_list):
            self.holes_list.clear()
            for h in holes:
                item = QListWidgetItem(f"{h.id} · Ø {float(h.diameter_mm):.2f} mm")
                item.setData(Qt.ItemDataRole.UserRole, h.id)
                item.setToolTip(f"Hole {h.id}\nDiameter: {float(h.diameter_mm):.2f} mm\nSource: {h.source}")
                self.holes_list.addItem(item)
                if st is not None and st.selected_hole_id == h.id:
                    item.setSelected(True)
        if hasattr(self, "holes_list_summary"):
            self.holes_list_summary.setText(f"{len(holes)} hole{'s' if len(holes) != 1 else ''}")

    def _on_holes_list_selection(self) -> None:
        st = self._edit_adapter
        if st is None or self._edit_scope != "holes":
            return
        items = self.holes_list.selectedItems()
        st.selected_hole_id = str(items[0].data(Qt.ItemDataRole.UserRole)) if items else None
        self._clear_edit_error()
        self._refresh_edit_inspector()
        self.edit_canvas.update()

    def _sync_holes_list_selection_from_canvas(self) -> None:
        if not hasattr(self, "holes_list") or self._edit_adapter is None or self._edit_scope != "holes":
            return
        hid = self._edit_adapter.selected_hole_id
        with QSignalBlocker(self.holes_list):
            self.holes_list.clearSelection()
            for i in range(self.holes_list.count()):
                item = self.holes_list.item(i)
                if str(item.data(Qt.ItemDataRole.UserRole)) == str(hid):
                    item.setSelected(True)
                    self.holes_list.setCurrentItem(item)
                    break

    def _focus_part_in_current_view(self, member_keys: list[str]) -> None:
        if self._edit_adapter is None or self._edit_scope != "parts":
            return
        vid = str(self._edit_view_id or self._edit_adapter.view.get("id") or "")
        local_id = None
        for key in member_keys:
            if key.startswith(vid + ":"):
                local_id = key.split(":", 1)[1]
                break
        if local_id is None:
            # The selected row has no member in this view; avoid a stale highlight.
            self._edit_adapter.selected_plane_id = None
            self._refresh_edit_inspector()
            self.edit_canvas.update()
            return
        for f in self._edit_adapter.plane_draft:
            if str(f.get("id")) == local_id:
                if f.get("disabled") or f.get("merged_into"):
                    self._edit_adapter.selected_plane_id = None
                else:
                    self._edit_adapter.selected_plane_id = local_id
                self._refresh_edit_inspector()
                self.edit_canvas.update()
                return
        self._edit_adapter.selected_plane_id = None
        self._refresh_edit_inspector()
        self.edit_canvas.update()

    def _sync_parts_list_selection_from_canvas(self) -> None:
        if not hasattr(self, "parts_list") or self._edit_adapter is None or self._edit_scope != "parts":
            return
        pid = self._edit_adapter.selected_plane_id
        key = f"{self._edit_adapter.view.get('id')}:{pid}" if pid else ""
        with QSignalBlocker(self.parts_list):
            self.parts_list.clearSelection()
            if key:
                for i in range(self.parts_list.count()):
                    item = self.parts_list.item(i)
                    data = item.data(Qt.ItemDataRole.UserRole) or {}
                    if key in [str(k) for k in (data.get("member_keys") or [])]:
                        item.setSelected(True)
                        self.parts_list.setCurrentItem(item)
                        self.parts_list.scrollToItem(item, QAbstractItemView.ScrollHint.EnsureVisible)
                        break
        self._update_parts_list_buttons()

    def _on_parts_list_selection(self) -> None:
        self._update_parts_list_buttons()
        rows = self._selected_part_rows()
        if len(rows) == 1:
            self._focus_part_in_current_view([str(k) for k in (rows[0].get("member_keys") or [])])
        else:
            if self._edit_adapter is not None:
                self._edit_adapter.selected_plane_id = None
                self._refresh_edit_inspector()
                self.edit_canvas.update()

    def _on_parts_list_activated(self) -> None:
        rows = self._selected_part_rows()
        if not rows:
            return
        keys = [str(k) for k in (rows[0].get("member_keys") or [])]
        if not keys or self._edit_scope != "parts":
            return
        current = str(self._edit_view_id or "")
        in_current = next((k.split(":", 1)[0] for k in keys if k.startswith(current + ":")), None)
        vid = in_current or keys[0].split(":", 1)[0]
        if vid != self._edit_view_id:
            try:
                self.project.view(vid)
            except KeyError:
                return
            self._edit_view_id = vid
            with QSignalBlocker(self.edit_view_combo):
                idx = self.edit_view_combo.findData(vid)
                if idx >= 0:
                    self.edit_view_combo.setCurrentIndex(idx)
            self._refresh_parts_page()
            self._on_parts_list_selection()

    def join_selected_parts(self) -> None:
        rows = self._selected_part_rows()
        keys = [str(k) for row in rows for k in (row.get("member_keys") or [])]
        if len(rows) < 2 or len(keys) < 2:
            self._set_status("Select two or more components to join.")
            return
        def _apply() -> None:
            self.project.join_part_keys(keys)
            self.project.project_cutouts()
            self.project.save()
        self._run_undoable("Join components", _apply)
        self._refresh_parts_page()
        self._refresh_guidance()
        self._set_status(f"Joined {len(rows)} parts.")

    def split_selected_part(self) -> None:
        rows = self._selected_part_rows()
        if len(rows) != 1:
            self._set_status("Select one merged component to split.")
            return
        keys = [str(k) for k in (rows[0].get("member_keys") or [])]
        if len(keys) < 2:
            self._set_status("Selected component has only one part.")
            return
        def _apply() -> None:
            self.project.split_part_keys(keys)
            self.project.project_cutouts()
            self.project.save()
        self._run_undoable("Split component", _apply)
        self.parts_list.clearSelection()
        self._refresh_parts_page()
        self._refresh_guidance()
        self._set_status(f"Split into {len(keys)} parts.")

    def _on_part_view_toggled(self, role: str, checked: bool) -> None:
        """Add/remove the selected physical part's placement on a view role."""
        rows = self._selected_part_rows()
        if len(rows) != 1:
            self._refresh_parts_list()
            return
        row = rows[0]
        keys = [str(k) for k in (row.get("member_keys") or [])]
        if not keys or row.get("disabled"):
            self._refresh_parts_list()
            return
        views = [v for v in self._role_views() if str(v.get("role")) == role]
        if not views:
            self._refresh_parts_list()
            return
        if checked:
            current = next((v for v in views if str(v.get("id")) == str(self._edit_view_id)), views[0])
            targets = [current]
            label = f"Place on {role.capitalize()}"
        else:
            targets = views
            label = f"Remove from {role.capitalize()}"
        last_result: dict[str, Any] | None = None

        def _apply() -> None:
            nonlocal last_result
            for v in targets:
                last_result = self.project.set_part_view_placement(keys, str(v["id"]), checked)
            if checked and last_result is not None and last_result.get("view_id"):
                self._edit_view_id = str(last_result["view_id"])
            elif not checked:
                target_ids = {str(v["id"]) for v in targets}
                if str(self._edit_view_id) in target_ids:
                    remaining = [k.split(":", 1)[0] for k in keys if k.split(":", 1)[0] not in target_ids]
                    if remaining:
                        self._edit_view_id = remaining[0]
            self.project.save()

        try:
            self._run_undoable(label, _apply)
        except ValueError as exc:
            self._set_status(str(exc))
            self._refresh_parts_list()
            return
        self._clear_edit_error()
        self._refresh_parts_page()
        self._refresh_guidance()
        part_label = str(row.get("display_label") or row.get("label") or "Part")
        unchanged = bool(last_result and last_result.get("unchanged"))
        if checked:
            if unchanged:
                msg = f"{part_label} is already on {role.capitalize()}."
            elif role in SIDE_ROLES:
                msg = (
                    f"Placed {part_label} on {role.capitalize()}. "
                    f"Added a matching opening in the {role.capitalize()} enclosure wall — drag the box to align it."
                )
            else:
                msg = f"Placed {part_label} on {role.capitalize()} — drag the box to align it."
            self._set_status(msg)
        else:
            msg = f"Removed {part_label} from {role.capitalize()}."
            if role in SIDE_ROLES:
                msg += " Removed its enclosure wall opening."
            self._set_status(msg)

    def remove_selected_parts(self) -> None:
        rows = self._selected_part_rows()
        keys = [str(k) for row in rows for k in (row.get("member_keys") or [])]
        if not rows or not keys:
            self._set_status("Select a component to remove.")
            return
        labels = ", ".join(str(r.get("label", "component")) for r in rows[:3])
        self._run_undoable("Remove component", lambda: self.project.remove_part_keys(keys))
        self._refresh_parts_page()
        self._refresh_guidance()
        self._set_status(f"Removed {labels}. Undo restores.")

    def toggle_selected_parts_disabled(self) -> None:
        rows = self._selected_part_rows()
        keys = [str(k) for row in rows for k in (row.get("member_keys") or [])]
        if not rows or not keys:
            self._set_status("Select a component to disable or enable.")
            return
        all_disabled = all(bool(r.get("disabled")) for r in rows)
        target_disabled = not all_disabled
        def _apply() -> None:
            self.project.set_parts_disabled(keys, target_disabled, save=False)
            self.project.save()
        self._run_undoable("Disable components" if target_disabled else "Enable components", _apply)
        self._refresh_parts_page()
        self._refresh_guidance()
        self._set_status(
            (f"Disabled {len(rows)} part{'s' if len(rows) != 1 else ''} — hidden from cutouts, 3D and exports."
             if target_disabled
             else f"Enabled {len(rows)} part{'s' if len(rows) != 1 else ''}.")
        )

    def _on_uncut_toggled(self, checked: bool) -> None:
        if self._edit_scope == "parts":
            self._parts_full_photo = bool(checked)
        self.edit_canvas.show_uncut_reference = bool(checked) and self._edit_scope == "parts"
        self.edit_canvas.update()

    def _on_edit_view_combo(self) -> None:
        vid = self.edit_view_combo.currentData()
        if not vid:
            return
        try:
            v = self.project.view(str(vid))
        except KeyError:
            return
        if self._edit_scope == "holes" and v.get("role") not in PLAN_ROLES:
            return
        self._edit_view_id = str(vid)
        self._refresh_parts_page()

    def set_edit_scope(self, scope: str) -> None:
        self._edit_scope = "holes" if scope == "holes" else "parts"
        if self._edit_scope == "holes":
            try:
                ctx = self._begin_external_edit()
                if self.project.normalize_plan_holes():
                    self._commit_external_edit("Align plan holes", ctx)
                    self._refresh_guidance()
            except Exception:  # noqa: BLE001
                pass
        self._refresh_parts_page()

    def add_edit_item(self) -> None:
        st = self._edit_adapter
        if st is None:
            return
        if self._edit_scope == "parts":
            v = self.project.view(self._edit_view_id or st.view["id"])
            local_w, local_h = st.board_dims()
            used = {str(f.get("id")) for f in st.plane_draft}
            n = len(st.plane_draft) + 1
            while f"N{n}" in used:
                n += 1
            w = min(8.0, local_w * 0.8)
            h = min(5.0, local_h * 0.6)
            f = {
                "id": f"N{n}", "kind": "connector", "label": "Connector",
                "x_mm": round((local_w - w) / 2.0, 3), "y_mm": round((local_h - h) / 2.0, 3),
                "w_mm": round(w, 3), "h_mm": round(h, 3), "height_mm": 6.0, "z_mm": 0.0,
                "confidence": 1.0, "source": "manual", "confirmed": True, "color": "#f97316",
            }
            st.plane_draft.append(f)
            st.selected_plane_id = f["id"]
            st.plane_dirty = True
            def _apply() -> None:
                self.project.update_features(v["id"], st.plane_draft)
                self.project.project_cutouts()
                self.project.save()
            self._run_undoable("Add component", _apply)
            self._clear_edit_error()
            self._refresh_parts_list()
            new_key = f"{v['id']}:{f['id']}"
            with QSignalBlocker(self.parts_list):
                self.parts_list.clearSelection()
                for i in range(self.parts_list.count()):
                    item = self.parts_list.item(i)
                    data = item.data(Qt.ItemDataRole.UserRole) or {}
                    if new_key in [str(k) for k in (data.get("member_keys") or [])]:
                        item.setSelected(True)
                        self.parts_list.setCurrentItem(item)
                        self.parts_list.scrollToItem(item, QAbstractItemView.ScrollHint.EnsureVisible)
                        break
            self._on_parts_list_selection()
            self._refresh_edit_inspector()
            self.f_label.setFocus()
            self.f_label.selectAll()
            self.edit_canvas.update()
        else:
            st.hole_add_mode = not st.hole_add_mode
            self.edit_canvas.setFocus()
            self.edit_add_btn.setText("Click inside board…" if st.hole_add_mode else "+ Add hole")
            self.edit_canvas.update()

    def _on_hole_added(self) -> None:
        st = self._edit_adapter
        if st is None:
            return
        self._clear_edit_error()
        self.edit_add_btn.setText("+ Add hole")
        self._sync_holes_from_adapter()
        self._refresh_holes_list()
        self._refresh_edit_inspector()
        self.edit_canvas.update()

    def _edit_escape(self) -> None:
        st = self._edit_adapter
        if st is None:
            return
        st.hole_add_mode = False
        st.selected_hole_id = None
        st.selected_plane_id = None
        if self._edit_scope == "holes":
            self.edit_add_btn.setText("+ Add hole")
            self._sync_holes_list_selection_from_canvas()
        self._refresh_edit_inspector()
        self._sync_parts_list_selection_from_canvas()
        self.edit_canvas.update()

    def _on_edit_error(self, message: str) -> None:
        self.edit_error.setText(message)
        self.edit_error.show()

    def _clear_edit_error(self) -> None:
        self.edit_error.hide()
        self.edit_error.setText("")

    def delete_edit_selection(self) -> None:
        st = self._edit_adapter
        if st is None:
            return
        if self._edit_scope == "parts":
            pid = st.selected_plane_id
            if not pid:
                return
            label = ""
            for f in self.project.joint_parts(include_disabled=True, include_side_only=True, include_side_members=True):
                if f"{st.view.get('id')}:{pid}" in (f.get("member_keys") or []):
                    label = str(f.get("label") or "")
                    break
            v = self.project.view(self._edit_view_id or st.view["id"])
            self._run_undoable("Remove component", lambda: self.project.remove_part_keys([f"{v['id']}:{pid}"]))
            self._refresh_parts_page()
            self._refresh_guidance()
            self._set_status(f"Removed {label or 'part'}. Undo restores it.")
        else:
            hid = st.selected_hole_id
            if not hid:
                return
            st.hole_draft = [h for h in st.hole_draft if h.id != hid]
            st.selected_hole_id = None
            self._run_undoable("Delete hole", self._sync_holes_from_adapter)
            self._refresh_holes_list()
            self._refresh_edit_inspector()
            self.edit_canvas.update()

    def _sync_holes_from_adapter(self) -> None:
        st = self._edit_adapter
        if st is None:
            return
        view_id = str(st.view.get("id") or "")
        if not view_id or st.view.get("role") not in PLAN_ROLES:
            return
        holes = []
        for h in st.hole_draft:
            holes.append({
                "id": h.id, "x_mm": round(float(h.x_mm), 4), "y_mm": round(float(h.y_mm), 4),
                "diameter_mm": round(float(h.diameter_mm), 4), "confidence": 1.0,
                "source": h.source, "kind": "hole",
                "evidence": {"label": "manual" if h.source == "manual" else "edited"},
                "accepted": True,
            })
        self.project.update_plan_holes(holes, from_view_id=view_id)

    def _on_edit_canvas_changed(self, kind: str) -> None:
        if self._updating or self._edit_adapter is None:
            return
        st = self._edit_adapter
        if kind == "selection":
            if self._edit_scope == "holes":
                self._sync_holes_list_selection_from_canvas()
            else:
                self._sync_parts_list_selection_from_canvas()
            self._refresh_edit_inspector()
            self.edit_canvas.update()
            return
        if kind == "plane":
            f = st.selected_plane()
            if f is not None:
                f["confirmed"] = True
                if str(f.get("source", "")) in ("cv", "vlm+cv"):
                    f["source"] = "manual"
            v = self.project.view(self._edit_view_id or st.view["id"])
            ctx = None if self._undo_tx_active else self._begin_external_edit()
            try:
                self.project.update_features(v["id"], st.plane_draft)
            except ValueError as exc:
                self._on_edit_error(str(exc))
                return
            self.project.project_cutouts()
            self.project.save()
            if self._undo_tx_active:
                self._commit_undo_transaction()
            elif ctx is not None:
                self._commit_external_edit("Edit component", ctx)
            self._refresh_edit_inspector()
            self.edit_canvas.update()
            return
        if kind == "hole":
            ctx = None if self._undo_tx_active else self._begin_external_edit()
            self._sync_holes_from_adapter()
            if self._undo_tx_active:
                self._commit_undo_transaction()
            elif ctx is not None:
                self._commit_external_edit("Edit hole", ctx)
            self._refresh_holes_list()
            self._refresh_edit_inspector()
            self.edit_canvas.update()

    def _refresh_edit_inspector(self) -> None:
        st = self._edit_adapter
        if st is None:
            if self._edit_scope == "holes":
                for ed in (self.h_x, self.h_y, self.h_d):
                    ed.setEnabled(False)
                    with QSignalBlocker(ed):
                        ed.setText("")
                self.h_meta.setText("Add a Top or Bottom photo to edit mounting holes.")
                self.edit_delete_btn.setEnabled(False)
            else:
                for ed in (self.f_label, self.f_x, self.f_y, self.f_w, self.f_h, self.f_height):
                    ed.setEnabled(False)
                    with QSignalBlocker(ed):
                        ed.setText("")
                self.f_meta.setText("")
                if hasattr(self, "part_fields"):
                    self.part_fields.setVisible(False)
                    self.part_empty_box.setVisible(True)
                    self.part_empty_title.setText("No part selected")
                    self.part_empty_hint.setText("Import and analyze photos first, then draw or review parts.")
                self.edit_delete_btn.setEnabled(False)
            return
        if self._edit_scope == "parts":
            f = st.selected_plane()
            has = f is not None
            for w in (self.f_label, self.f_kind, self.f_x, self.f_y, self.f_w, self.f_h, self.f_height):
                w.setEnabled(has)
            if hasattr(self, "part_fields"):
                self.part_fields.setVisible(has)
                self.part_empty_box.setVisible(not has)
            if has:
                with QSignalBlocker(self.f_label):
                    self.f_label.setText(str(f.get("label", "")))
                with QSignalBlocker(self.f_kind):
                    idx = self.f_kind.findData(str(f.get("kind", "connector")))
                    self.f_kind.setCurrentIndex(max(0, idx))
                for ed, key in ((self.f_x, "x_mm"), (self.f_y, "y_mm"), (self.f_w, "w_mm"), (self.f_h, "h_mm"), (self.f_height, "height_mm")):
                    with QSignalBlocker(ed):
                        ed.setText(f"{float(f.get(key, 0.0)):.3f}")
                outline = st.board_outline()
                corners = [(float(f.get("x_mm", 0.0)), float(f.get("y_mm", 0.0))),
                           (float(f.get("x_mm", 0.0)) + float(f.get("w_mm", 0.0)), float(f.get("y_mm", 0.0))),
                           (float(f.get("x_mm", 0.0)) + float(f.get("w_mm", 0.0)), float(f.get("y_mm", 0.0)) + float(f.get("h_mm", 0.0))),
                           (float(f.get("x_mm", 0.0)), float(f.get("y_mm", 0.0)) + float(f.get("h_mm", 0.0)))]
                outside = any(not st.point_in_board(x, y) for x, y in corners)
                extra = []
                if f.get("wall") and str(f.get("wall")) in SIDE_ROLES:
                    extra.append(f"Opening on {str(f.get('wall')).capitalize()} enclosure wall")
                if str(f.get("height_source") or "") == "side_view":
                    extra.append("Height measured from side photos")
                elif str(f.get("height_source") or "") == "manual":
                    extra.append("Height set manually")
                if f.get("assigned_from"):
                    extra.append("Linked to another view")
                member_key = f"{st.view.get('id')}:{f.get('id')}"
                group = next((
                    g for g in self.project.joint_parts(include_disabled=True, include_side_only=True, include_side_members=True)
                    if member_key in (g.get("member_keys") or [])
                ), None)
                if group is not None and int(group.get("member_count") or 1) > 1:
                    extra.append(
                        "Seen from top and bottom" if group.get("seen_from_both_sides")
                        else f"Shown on {len(group.get('member_keys') or [])} views"
                    )
                mount_labels = {
                    "edge": "Edge-mounted",
                    "top_smt": "Top-side SMD",
                    "bottom_smt": "Bottom-side SMD",
                    "through_hole": "Through-hole (both sides)",
                    "large_body": "Body + pads on both sides",
                }
                mount_side = str(group.get("mount_side") or "") if group is not None else ""
                if mount_side in mount_labels:
                    extra.append(mount_labels[mount_side])
                meta_lines = (["Overhangs board edge"] if outside else []) + extra
                self.f_meta.setText("\n".join(meta_lines))
            else:
                for ed in (self.f_label, self.f_x, self.f_y, self.f_w, self.f_h, self.f_height):
                    with QSignalBlocker(ed):
                        ed.setText("")
                self.f_meta.setText("")
                self._update_part_empty_state()
            self.edit_delete_btn.setEnabled(has)
        else:
            h = st.selected_hole()
            has = h is not None
            for ed in (self.h_x, self.h_y, self.h_d):
                ed.setEnabled(has)
            if has:
                for ed, val in ((self.h_x, h.x_mm), (self.h_y, h.y_mm), (self.h_d, h.diameter_mm)):
                    with QSignalBlocker(ed):
                        ed.setText(f"{float(val):.3f}")
                plan_roles = {str(v.get("role")) for v in self.project.views if v.get("role") in PLAN_ROLES}
                view_role = str(st.view.get("role", "")).capitalize() or "plan"
                if {"top", "bottom"} <= plan_roles:
                    mirror = f"\nX/Y are in this {view_role} view; changes mirror to the other side."
                else:
                    mirror = f"\nX/Y are in this {view_role} view."
                self.h_meta.setText(f"Hole {h.id} · {h.source}{mirror}")
            else:
                for ed in (self.h_x, self.h_y, self.h_d):
                    with QSignalBlocker(ed):
                        ed.setText("")
                self.h_meta.setText("Select a hole or click + Add hole.")
            self.edit_delete_btn.setEnabled(has)

    def _update_part_empty_state(self) -> None:
        if not hasattr(self, "part_empty_title"):
            return
        rows = self._selected_part_rows()
        st = self._edit_adapter
        cur_vid = str((st.view.get("id") if st is not None else "") or self._edit_view_id or "")
        role_by_view = {str(v.get("id")): str(v.get("role", "")) for v in self.project.views}
        if len(rows) >= 2:
            active = [r for r in rows if not r.get("disabled")]
            self.part_empty_title.setText(f"{len(rows)} parts selected")
            self.part_empty_hint.setText(
                "Click Join to make them one part, or click a box on the photo to edit it."
                if len(active) >= 2 else
                "Enable the hidden row to join them, or click a box on the photo to edit it."
            )
            return
        if len(rows) == 1:
            row = rows[0]
            keys = [str(k) for k in (row.get("member_keys") or [])]
            in_current = (not cur_vid) or any(k.startswith(cur_vid + ":") for k in keys)
            if row.get("disabled"):
                self.part_empty_title.setText("Part disabled")
                self.part_empty_hint.setText("Enable it to edit its box on the photo.")
            elif not in_current and keys:
                role = role_by_view.get(keys[0].split(":", 1)[0], "")
                self.part_empty_title.setText(f"Shown on {role.upper() or 'another'} view")
                self.part_empty_hint.setText("Double-click its row to switch to that view, or check the current view below.")
            else:
                local_disabled = False
                if st is not None and cur_vid:
                    prefix = cur_vid + ":"
                    local_ids = {k.split(":", 1)[1] for k in keys if k.startswith(prefix)}
                    local_disabled = any(
                        str(f.get("id")) in local_ids and f.get("disabled")
                        for f in (st.plane_draft or [])
                    )
                if local_disabled:
                    self.part_empty_title.setText("Part disabled in this view")
                    self.part_empty_hint.setText("Enable it or double-click the row for another view.")
                else:
                    self.part_empty_title.setText("Part not shown")
                    self.part_empty_hint.setText("Double-click its row to switch to a view containing it.")
            return
        self.part_empty_title.setText("No part selected")
        self.part_empty_hint.setText("Click a box on the photo or a row above. + Add part creates a new one.")

    def _on_part_edited(self) -> None:
        st = self._edit_adapter
        f = st.selected_plane() if st is not None else None
        if st is None or f is None or self._edit_scope != "parts":
            return
        lw, lh = st.board_dims()
        try:
            vals = {k: float(ed.text().replace(",", ".")) for k, ed in (("x_mm", self.f_x), ("y_mm", self.f_y), ("w_mm", self.f_w), ("h_mm", self.f_h), ("height_mm", self.f_height))}
        except ValueError:
            self._on_edit_error("Part values must be numbers.")
            return
        lim = OVERHANG_LIMIT_MM
        if (
            any(not math.isfinite(v) for v in vals.values())
            or vals["w_mm"] < 0.2 or vals["h_mm"] < 0.2 or vals["height_mm"] < 0
            or vals["x_mm"] < -lim or vals["y_mm"] < -lim
            or vals["x_mm"] + vals["w_mm"] > lw + lim
            or vals["y_mm"] + vals["h_mm"] > lh + lim
        ):
            self._on_edit_error(
                f"Keep the part within {lim:g} mm of the board edge; width/depth at least 0.2 mm, height ≥ 0. "
                "Connectors may overhang the PCB edge."
            )
            return
        self._clear_edit_error()
        height_changed = abs(float(f.get("height_mm", 0.0)) - float(vals.get("height_mm", 0.0))) > 1e-6
        f.update({k: round(v, 4) for k, v in vals.items()})
        f["label"] = self.f_label.text().strip()[:40] or "Part"
        f["kind"] = str(self.f_kind.currentData() or "connector")
        f["confirmed"] = True
        if height_changed:
            f["height_source"] = "manual"
        if str(f.get("source", "")) in ("cv", "vlm+cv", "projected"):
            f["source"] = "manual"
        v = self.project.view(self._edit_view_id or st.view["id"])
        def _apply() -> None:
            self.project.update_features(v["id"], st.plane_draft)
            self.project.project_cutouts()
            self.project.save()
        try:
            self._run_undoable(
                "Edit component", _apply,
                coalesce_key=f"part:{v['id']}:{f.get('id')}",
            )
        except ValueError as exc:
            self._on_edit_error(str(exc))
            return
        self._refresh_parts_list()
        self._refresh_edit_inspector()
        self.edit_canvas.update()

    def _on_hole_edited(self) -> None:
        st = self._edit_adapter
        h = st.selected_hole() if st is not None else None
        if st is None or h is None or self._edit_scope != "holes":
            return
        lw, lh = st.board_dims()
        try:
            x, y, d = float(self.h_x.text().replace(",", ".")), float(self.h_y.text().replace(",", ".")), float(self.h_d.text().replace(",", "."))
        except ValueError:
            self._on_edit_error("Hole values must be numbers.")
            return
        if not all(math.isfinite(v) for v in (x, y, d)) or d < 0.2 or d > 100 or not (0 <= x <= lw and 0 <= y <= lh) or not st.point_in_board(x, y):
            self._on_edit_error(f"Hole must be inside board; Ø 0.2–100 mm.")
            return
        self._clear_edit_error()
        h.x_mm, h.y_mm, h.diameter_mm = round(x, 4), round(y, 4), round(d, 4)
        self._run_undoable(
            "Edit hole", self._sync_holes_from_adapter,
            coalesce_key=f"hole:{st.view.get('id')}:{h.id}",
        )
        self._refresh_holes_list()
        self._refresh_edit_inspector()
        self.edit_canvas.update()

    # ------------------------------------------------------- step 5 export --
    def _scene_data(self) -> dict[str, Any]:
        top = self.project.top_view()
        top_outline = (top or {}).get("outline_mm") or []
        return {
            "width_mm": self.project.width_mm,
            "depth_mm": self.project.depth_mm,
            "height_mm": self.project.height_mm,
            "board_thickness_mm": self.project.board_thickness_mm,
            "board_top_z_mm": self.project.board_top_z_mm,
            "outline_mm": top_outline,
            "views": self.project.views,
            "parts": self.project.joint_parts(),
            "connectors": self.project.all_connectors(),
            "top_connectors": self.project.top_connectors(),
            "holes": (top.get("board") or {}).get("holes", []) if top else [],
            "side_measurements": self.project.side_measurements,
            "thickness_measured_mm": self.project.thickness_measured_mm,
        }

    def _refresh_export_page(self) -> None:
        top = self.project.top_view()
        top_holes = len((top.get("board") or {}).get("holes") or []) if top else 0
        conns = self.project.all_connectors()
        parts = self.project.joint_parts()
        n_top_parts = sum(1 for f in parts if f.get("side") == "top")
        n_bot_parts = sum(1 for f in parts if f.get("side") == "bottom")
        bottom = next((v for v in self.project.views if v["role"] == "bottom"), None)
        both = top is not None and bottom is not None
        fused = bool(((top or {}).get("metrics") or {}).get("outline_fusion", {}).get("fused"))
        roles_have = {v["role"] for v in self.project.views}
        side_cal = [v for v in self.project.views if v.get("role") in ("front", "back", "left", "right") and (v.get("side_analysis") or {}).get("status") == "ok"]
        n_measured = sum(1 for p in parts if p.get("height_source") == "side_view")
        checks = [
            ("✓" if top is not None else "!") + " Top view outline",
            ("✓" if both and fused else "•") + (" Bottom view: shared outline" if both else " No Bottom photo"),
            ("✓" if self.project.top_connectors() else "!") + f" Connectors: {len(conns)}",
            ("✓" if parts else "!") + f" Parts: {n_top_parts + n_bot_parts} ({n_top_parts} top / {n_bot_parts} bottom)",
            ("✓" if top_holes else "•") + f" Mounting holes: {top_holes}",
            ("✓" if {"front", "right"} <= roles_have else "•") + f" Side views: {', '.join(sorted(roles_have & {'front', 'right', 'left', 'back'})) or 'none'}",
            ("✓" if side_cal else "•") + f" Heights from side views: {n_measured} parts measured",
        ]
        self.export_checks.setText("\n".join(checks))
        self.export_summary.setText(
            f"Board {self.project.width_mm:g} × {self.project.depth_mm:g} mm · PCB {self.project.board_thickness_mm:g} mm\n"
            f"Enclosure height {self.project.height_mm:g} mm"
        )
        self._refresh_3d()
        self._refresh_export_2d()
        self.set_export_preview(self._export_preview_mode)

    def _refresh_3d(self) -> None:
        data = self._scene_data()
        self.export_3d.set_project_scene(data if self.project.views else None)
        self.export_3d.show_enclosure = bool(self.enclosure_check.isChecked())

    def _refresh_export_2d(self) -> None:
        data = self._scene_data()
        labels = {"top": "Top", "bottom": "Bottom", "front": "Front", "back": "Back", "left": "Left", "right": "Right"}
        role_counts: dict[str, int] = {}
        for v in self.project.views:
            role_counts[str(v.get("role", ""))] = role_counts.get(str(v.get("role", "")), 0) + 1
        entries: list[tuple[str, str, str]] = []
        for v in self.project.views:
            role = str(v.get("role", ""))
            if role not in labels:
                continue
            suffix = f" · {v.get('name', '')}" if role_counts.get(role, 0) > 1 else ""
            entries.append((str(v["id"]), role, f"{labels[role]}{suffix}"))
        prev = self.export_2d_plane_combo.currentData()
        with QSignalBlocker(self.export_2d_plane_combo):
            self.export_2d_plane_combo.clear()
            for vid, _role, text in entries:
                self.export_2d_plane_combo.addItem(text, vid)
            ids = [vid for vid, _r, _t in entries]
            prefer = self.export_2d.selected_view_id() or prev
            top_v = self.project.top_view()
            if prev and prev in ids:
                self.export_2d_plane_combo.setCurrentIndex(self.export_2d_plane_combo.findData(prev))
            elif prefer and prefer in ids:
                self.export_2d_plane_combo.setCurrentIndex(self.export_2d_plane_combo.findData(prefer))
            elif top_v is not None and str(top_v["id"]) in ids:
                self.export_2d_plane_combo.setCurrentIndex(self.export_2d_plane_combo.findData(str(top_v["id"])))
            elif entries:
                self.export_2d_plane_combo.setCurrentIndex(0)
        vid = str(self.export_2d_plane_combo.currentData() or self.export_2d.view_id or "")
        self.export_2d.set_project_scene(data if self.project.views else None, view_id=vid or None)

    def _on_export_2d_role(self) -> None:
        vid = str(self.export_2d_plane_combo.currentData() or "")
        if not vid:
            return
        try:
            v = self.project.view(vid)
        except KeyError:
            return
        self.export_2d.set_role(str(v.get("role", "top")), view_id=vid)

    def _on_enclosure_toggled(self, checked: bool) -> None:
        self.export_3d.show_enclosure = bool(checked)
        self.export_3d.update()

    def set_export_preview(self, mode: str) -> None:
        is3d = mode != "2d"
        self._export_preview_mode = "3d" if is3d else "2d"
        with QSignalBlocker(self.preview_3d_btn), QSignalBlocker(self.preview_2d_btn):
            self.preview_3d_btn.setChecked(is3d)
            self.preview_2d_btn.setChecked(not is3d)
        self.export_stack.setCurrentIndex(0 if is3d else 1)
        for w in (self.view_iso_btn, self.view_top_btn, self.view_bottom_btn, self.enclosure_check):
            w.setVisible(is3d)
        self.export_2d_plane_combo.setVisible(not is3d)
        if is3d:
            self.export_3d.update()
        else:
            if self.export_2d_plane_combo.count() == 0:
                self._refresh_export_2d()
            self.export_2d.update()

    def choose_export_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Export CAD files", str(self.project.dir / "export"))
        if path:
            self.export_to(path)

    def export_to(self, out_dir: str | Path) -> dict[str, Any]:
        try:
            files = self.project.export_all(out_dir)
        except Exception as exc:  # noqa: BLE001
            self.export_status.setText(f"Export failed: {exc}")
            self.export_status.show()
            return {}
        self.export_result = files
        self.project.compute_guidance()
        self.project.save()
        planes = files.get("planes") or {}
        folder = Path(out_dir).name or str(out_dir)
        n_views = len(planes)
        self.export_status.setText(
            f"Exported {n_views} view{'s' if n_views != 1 else ''} and 3D models to {folder}."
        )
        self.export_status.setToolTip(str(out_dir))
        self.export_status.show()
        self._set_status("")
        self.open_export_btn.show()
        self._refresh_export_page()
        return files

    def _open_export_folder(self) -> None:
        target = Path(self.export_result.get("project_json", self.project.dir)).parent
        if target.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))
