"""Reusable Qt widgets for the PCB Rebuild desktop UI."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QIcon, QLinearGradient, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QWidget

from .theme import ACCENT, AMBER

def make_label(
    text: str = "",
    *,
    role: str | None = None,
    wrap: bool = False,
    selectable: bool = False,
    object_name: str | None = None,
) -> QLabel:
    label = QLabel(text)
    if role:
        label.setProperty("role", role)
    if object_name:
        label.setObjectName(object_name)
    if wrap:
        label.setWordWrap(True)
    if selectable:
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return label


def make_button(text: str, *, variant: str | None = None, size: str | None = None, tooltip: str | None = None, checkable: bool = False) -> QPushButton:
    button = QPushButton(text)
    if variant:
        button.setProperty("variant", variant)
    if size:
        button.setProperty("size", size)
    if tooltip:
        button.setToolTip(tooltip)
    button.setCheckable(checkable)
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    return button


def make_separator(vertical: bool = False) -> QFrame:
    line = QFrame()
    line.setProperty("sep", True)
    if vertical:
        line.setProperty("vertical", True)
    return line


def make_app_icon(size: int = 256) -> QIcon:
    """Runtime QIcon (same artwork as the bundle icon) for window/dock/taskbar."""
    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    outer = QRectF(size * 0.07, size * 0.06, size * 0.86, size * 0.86)
    grad = QLinearGradient(0, 0, 0, size)
    grad.setColorAt(0.0, QColor("#13243c"))
    grad.setColorAt(1.0, QColor("#081120"))
    p.setBrush(QBrush(grad))
    p.setPen(QPen(QColor("#2c6a58"), size * 0.015))
    p.drawRoundedRect(outer, size * 0.19, size * 0.19)
    k = size / 512.0
    board = QPolygonF([
        QPointF(168 * k, 158 * k), QPointF(344 * k, 158 * k), QPointF(368 * k, 182 * k),
        QPointF(368 * k, 330 * k), QPointF(168 * k, 330 * k), QPointF(168 * k, 182 * k),
    ])
    p.setBrush(QColor(52, 211, 153, 35))
    pen = QPen(QColor(ACCENT), 11 * k)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setPen(pen)
    p.drawPolygon(board)
    for cx, cy in ((212 * k, 220 * k), (324 * k, 274 * k)):
        p.setPen(QPen(QColor(254, 243, 199), 2.5 * k))
        p.setBrush(QColor(AMBER))
        p.drawEllipse(QPointF(cx, cy), 24 * k, 24 * k)
        p.setBrush(QColor("#0b1423"))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(cx, cy), 10 * k, 10 * k)
    pen = QPen(QColor(250, 204, 121, 220), 6 * k)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setPen(pen)
    p.drawLine(QPointF(212 * k, 220 * k), QPointF(260 * k, 220 * k))
    p.drawLine(QPointF(260 * k, 220 * k), QPointF(292 * k, 252 * k))
    p.drawLine(QPointF(292 * k, 252 * k), QPointF(324 * k, 274 * k))
    p.end()
    return QIcon(pix)


class ZoomControls(QWidget):
    zoom_in = Signal()
    zoom_out = Signal()
    fit = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.out_btn = make_button("−", variant="ghost", size="icon", tooltip="Zoom out")
        self.fit_btn = make_button("Fit", variant="ghost", size="small", tooltip="Fit in view")
        self.in_btn = make_button("+", variant="ghost", size="icon", tooltip="Zoom in")
        self.label = QLabel("1.0×")
        self.label.setObjectName("ZoomLabel")
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label.setToolTip("Scroll to zoom. Drag empty canvas or right-drag to pan.")
        self.label.setProperty("role", "mono")
        lay.addWidget(self.out_btn)
        lay.addWidget(self.fit_btn)
        lay.addWidget(self.in_btn)
        lay.addWidget(self.label)
        self.out_btn.clicked.connect(self.zoom_out)
        self.fit_btn.clicked.connect(self.fit)
        self.in_btn.clicked.connect(self.zoom_in)

    def set_zoom(self, zoom: float) -> None:
        at_fit = abs(zoom - 1.0) < 0.01
        self.label.setText("Fit" if at_fit else f"{zoom * 100:.0f}%")
        self.out_btn.setEnabled(not at_fit)
        self.fit_btn.setEnabled(not at_fit)
