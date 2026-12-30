"""Dark visual theme for the native Qt app (portable across macOS/Windows/Linux)."""

from __future__ import annotations

from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication

# Shared palette for the dark application theme.
BG = "#080e18"
BG_SOFT = "#0d1625"
PANEL = "#101b2c"
PANEL_2 = "#142238"
PANEL_3 = "#0b1422"
FIELD = "#0a1422"
LINE = "#223149"
LINE_STRONG = "#354b68"
TEXT = "#e8f0fb"
MUTED = "#91a4bd"
FAINT = "#6c7f99"
ACCENT = "#34d399"
ACCENT_STRONG = "#10b981"
CYAN = "#38bdf8"
AMBER = "#fbbf24"
DANGER = "#fb7185"

# Replaced with QFontDatabase's platform fixed-width family in apply_dark_theme().
MONO_FAMILY = "__SUWMAIRKA_MONO_FAMILY__"
SANS_FAMILY = '__SUWMAIRKA_SANS_FAMILY__'

DARK_QSS = f"""
QWidget {{
    color: {TEXT};
    font-size: 13px;
}}
QMainWindow, QDialog {{
    background-color: {BG};
}}
QToolTip {{
    background-color: #0e1a2c;
    color: {TEXT};
    border: 1px solid {LINE_STRONG};
    padding: 5px 7px;
}}
QFrame#Root {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #0d1b2e, stop:0.42 #09111d, stop:1 {BG});
}}
QFrame#TopBar {{
    background-color: #0a1321;
    border-bottom: 1px solid {LINE};
}}
QLabel#AppTitle {{
    font-size: 17px;
    font-weight: 700;
    color: {TEXT};
}}
/* ---------- Cards and panels ---------- */
QFrame[card="true"] {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #13233a, stop:1 #0d1829);
    border: 1px solid {LINE};
    border-radius: 14px;
}}
QFrame[box="info"] {{
    background-color: #0d2523;
    border: 1px solid #1f5447;
    border-radius: 8px;
}}
QFrame[box="error"] {{
    background-color: #2a1820;
    border: 1px solid #66303d;
    border-radius: 8px;
}}
QFrame[box="warning"] {{
    background-color: #211d14;
    border: 1px solid #4a3c1f;
    border-radius: 8px;
}}
QFrame[box="stale"] {{
    background-color: #211d14;
    border: 1px solid #54431e;
    border-radius: 9px;
}}
QFrame[box="hero"] {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
        stop:0 #10332d, stop:1 #0e2233);
    border: 1px solid #1f5447;
    border-radius: 11px;
}}
QFrame[box="guide"] {{
    background-color: #0d1d2e;
    border: 1px solid #24445f;
    border-radius: 9px;
}}
QFrame[box="chip"] {{
    background-color: #0a1422;
    border: 1px solid {LINE};
    border-radius: 7px;
}}
QFrame[box="tile"] {{
    background-color: #0a1422;
    border: 1px solid {LINE};
    border-radius: 8px;
}}
QFrame[box="inspector"] {{
    background-color: #0b1524;
    border: 1px solid {LINE};
    border-radius: 10px;
}}
QFrame[box="tableWrap"] {{
    background-color: {FIELD};
    border: 1px solid {LINE};
    border-radius: 9px;
}}
QFrame[box="canvasWrap"] {{
    background-color: #070d17;
    border: 1px solid {LINE};
    border-radius: 10px;
}}
QFrame#PreviewCard QFrame[box="previewBody"] {{
    background-color: #070d17;
    border-top: 1px solid {LINE};
    border-bottom: 1px solid {LINE};
}}
QFrame[sep="true"] {{
    background-color: {LINE};
    max-height: 1px;
    min-height: 1px;
}}
QFrame[sep="true"][vertical="true"] {{
    max-width: 1px;
    min-width: 1px;
    max-height: 16777215px;
}}

/* ---------- Text roles ---------- */
QLabel[role="muted"] {{ color: {MUTED}; font-size: 12px; }}
QLabel[role="tiny"] {{ color: {MUTED}; font-size: 11px; }}
QLabel[role="tiny"][tone="ok"] {{ color: #8fdfc0; }}
QLabel[role="faint"] {{ color: {FAINT}; font-size: 11px; }}
QLabel[role="health"] {{ color: #95d9bd; font-size: 11px; }}
QLabel[role="sectionTitle"] {{ font-size: 15px; font-weight: 700; color: {TEXT}; }}
QLabel[role="cardTitle"] {{ font-size: 13px; font-weight: 700; color: {TEXT}; }}
QLabel[role="infoText"] {{ color: #b9e7d4; font-size: 12px; }}
QLabel[role="errorText"] {{ color: #ffc2cb; font-size: 12px; }}
QLabel[role="warningText"] {{ color: #f3dba8; font-size: 11px; }}
QLabel[role="staleText"] {{ color: #f5dca9; font-size: 12px; }}
QLabel[role="guideText"] {{ color: #b8d7ec; font-size: 11px; }}
QLabel[role="guideWarn"] {{ color: #f0d49f; font-size: 11px; }}
QLabel[role="guideMeta"] {{ color: #8eb7d6; font-size: 10px; }}
QLabel[role="howDesc"] {{ color: {MUTED}; font-size: 12px; }}
QLabel[role="success"] {{ color: #8fdfc0; font-size: 11px; }}
QLabel[role="heroDims"] {{
    font-family: {MONO_FAMILY};
    font-size: 18px;
    font-weight: 700;
    color: #f1fff9;
}}
QLabel[role="mono"] {{ font-family: {MONO_FAMILY}; font-size: 12px; }}
QLabel[role="monoSmall"] {{ font-family: {MONO_FAMILY}; font-size: 10px; color: {MUTED}; }}
QLabel[role="status"] {{ font-size: 12px; color: {MUTED}; }}
QLabel[role="status"][tone="ok"] {{ color: #8fdfc0; }}
QLabel[role="status"][tone="warn"] {{ color: #fcd58b; }}
QLabel[role="status"][tone="busy"] {{ color: #bae6fd; }}
QLabel[role="landingTitle"] {{ font-size: 24px; font-weight: 700; color: {TEXT}; }}
QLabel[role="howTitle"] {{ font-size: 14px; font-weight: 700; color: {TEXT}; }}
QLabel[role="chipKey"] {{ color: #a6f4d5; font-size: 10px; font-weight: 700; }}
QLabel[role="chipValue"] {{ font-family: {MONO_FAMILY}; color: {MUTED}; font-size: 11px; }}
QLabel[role="tileKey"] {{ color: {FAINT}; font-size: 10px; font-weight: 700; }}
QLabel[role="tileValue"] {{ font-family: {MONO_FAMILY}; color: #dbe9fa; font-size: 11px; }}
QLabel[role="legend"] {{ color: {MUTED}; font-size: 11px; }}
QLabel[role="badge"] {{
    color: #9ff3d0;
    background-color: #0d2824;
    border: 1px solid #235a49;
    border-radius: 10px;
    padding: 3px 8px;
    font-size: 11px;
    font-weight: 600;
}}
QLabel[role="badge"][warn="true"] {{
    color: #fcd58b;
    background-color: #241e12;
    border: 1px solid #5a4720;
}}

/* ---------- Status tags (pills) ---------- */
QLabel[tag="true"] {{
    color: {MUTED};
    background-color: #0b1524;
    border: 1px solid {LINE};
    border-radius: 10px;
    padding: 2px 8px;
    font-family: {MONO_FAMILY};
    font-size: 10px;
}}
QLabel[tag="true"][tone="ok"] {{ color: #9ff3d0; border-color: #245a49; background-color: #0c2522; }}
QLabel[tag="true"][tone="warn"] {{ color: #fcd58b; border-color: #5a4720; background-color: #241e12; }}
QLabel[tag="true"][tone="muted"] {{ color: {MUTED}; }}
QLabel#StepBadge {{
    color: #9ff3d0;
    background-color: #0f2b27;
    border: 1px solid #23604e;
    border-radius: 6px;
    font-family: {MONO_FAMILY};
    font-size: 11px;
    font-weight: 700;
    padding: 2px 6px;
}}

/* ---------- Buttons ---------- */
QPushButton {{
    color: {TEXT};
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #1a2c45, stop:1 #14233a);
    border: 1px solid {LINE_STRONG};
    border-radius: 9px;
    padding: 8px 13px;
    font-weight: 600;
    font-size: 12px;
}}
QPushButton:hover {{
    border-color: #57708f;
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #223854, stop:1 #192d47);
}}
QPushButton:pressed {{ background-color: #101d30; }}
QPushButton:focus {{ border: 1px solid {CYAN}; }}
QPushButton:disabled {{
    color: #64758c;
    background-color: #101a2a;
    border-color: #1e2c40;
}}
QPushButton[variant="primary"] {{
    color: #042117;
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #3fe3ab, stop:1 #22c58d);
    border: 1px solid #4fe3b4;
    font-weight: 700;
}}
QPushButton[variant="primary"]:hover {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #5aebba, stop:1 #2bd49a);
    border-color: #8af5d1;
}}
QPushButton[variant="primary"]:pressed {{ background-color: #20b57f; }}
QPushButton[variant="primary"]:disabled {{
    color: #6f9a8c;
    background: #19352f;
    border-color: #285044;
}}
QPushButton[variant="outline"] {{
    color: #9ff3d0;
    background-color: #0e2824;
    border: 1px solid #2c6b57;
}}
QPushButton[variant="outline"]:hover {{ background-color: #143a33; border-color: #49b58f; }}
QPushButton[variant="outline"]:disabled {{
    color: #5c6d84;
    background-color: #0b1421;
    border-color: #1e2b3d;
}}
QPushButton[variant="ghost"] {{
    color: #cfe1f5;
    background-color: #0e1a2b;
    border: 1px solid #24354d;
}}
QPushButton[variant="ghost"]:hover {{ background-color: #15253a; border-color: #3a5170; }}
QPushButton[variant="ghost"]:disabled {{
    color: #5c6d84;
    background-color: #0b1421;
    border-color: #1e2b3d;
}}
QPushButton[role="guideAction"] {{
    color: {TEXT};
    background-color: #0e1a2b;
    border: 1px solid #2e4664;
    padding: 5px 8px;
    font-size: 11px;
    border-radius: 7px;
}}
QPushButton[role="guideAction"]:hover {{ background-color: #15253a; border-color: #3f5b7d; }}
QPushButton[role="guideAction"]:checked {{
    color: #fde68a;
    background-color: #31270e;
    border: 1px solid #8a6a22;
}}
QPushButton[role="guideAction"]:checked:hover {{ background-color: #3c3012; border-color: #b08a2f; }}
QPushButton[role="guideAction"]:disabled {{
    color: #5c6d84;
    background-color: #0b1421;
    border-color: #1e2b3d;
}}
QPushButton[variant="link"] {{
    color: #9ff3d0;
    background: transparent;
    border: none;
    padding: 4px 2px;
    font-size: 12px;
}}
QPushButton[variant="link"]:hover {{ color: #d8fff0; }}
QPushButton[variant="link"]:disabled {{ color: #56677d; background: transparent; }}
QPushButton[role="scope"] {{
    color: {MUTED};
    background-color: #0a1422;
    border: 1px solid {LINE};
    border-radius: 7px;
    padding: 5px 12px;
    font-size: 12px;
    font-weight: 600;
}}
QPushButton[role="scope"]:hover {{ color: {TEXT}; background-color: #122035; }}
QPushButton[role="scope"]:checked {{
    color: #b7e8ff;
    background-color: #10324a;
    border: 1px solid #2b6f99;
}}
QPushButton[role="scope"]:disabled {{ color: #56677d; }}
QPushButton[role="modeToggle"] {{
    color: {MUTED};
    background-color: #0a1422;
    border: 1px solid {LINE};
    border-radius: 7px;
    padding: 5px 10px;
    font-size: 11px;
    font-weight: 600;
}}
QPushButton[role="modeToggle"]:hover {{ color: {TEXT}; background-color: #122035; border-color: #3a5170; }}
QPushButton[role="modeToggle"]:checked {{
    color: #b8f7dd;
    background-color: #0e2f29;
    border: 1px solid #3a8b73;
    font-weight: 700;
}}
QPushButton[role="modeToggle"]:checked:hover {{
    color: #d9fff0;
    background-color: #123a32;
    border-color: #4aa98c;
}}
QPushButton[role="modeToggle"]:focus {{ border: 1px solid {CYAN}; }}
QPushButton[role="modeToggle"]:disabled {{
    color: #5c6d84;
    background-color: #0b1421;
    border-color: #1e2b3d;
}}
QPushButton[size="small"] {{ padding: 5px 9px; font-size: 11px; border-radius: 7px; }}
QPushButton[size="big"] {{ padding: 12px 16px; font-size: 14px; border-radius: 10px; }}
QPushButton[size="icon"] {{ padding: 2px; min-width: 28px; max-width: 28px; min-height: 26px; max-height: 28px; font-size: 15px; border-radius: 7px; }}
QPushButton#ZoomLabel {{
    color: {MUTED};
    background-color: #0a1422;
    border: 1px solid {LINE};
    border-radius: 7px;
    padding: 3px 6px;
    font-family: {MONO_FAMILY};
    font-size: 10px;
    min-width: 44px;
    max-width: 52px;
}}

/* ---------- Inputs ---------- */
QLineEdit, QComboBox {{
    color: {TEXT};
    background-color: {FIELD};
    border: 1px solid #31445f;
    border-radius: 7px;
    padding: 6px 8px;
    selection-background-color: #1d4f70;
    min-height: 17px;
}}
QLineEdit:hover, QComboBox:hover {{ border-color: #456082; }}
QLineEdit:focus, QComboBox:focus {{ border: 1px solid {CYAN}; }}
QLineEdit[invalid="true"] {{ border: 1px solid {DANGER}; color: #ffc2cb; }}
QLineEdit:disabled, QComboBox:disabled {{ color: #63748b; background-color: #0b1421; border-color: #1e2b3d; }}
QLineEdit[mono="true"] {{ font-family: {MONO_FAMILY}; }}
QLineEdit[role="rowName"] {{
    background: transparent;
    border: 1px solid transparent;
    padding: 3px 4px;
    font-size: 12px;
    font-weight: 600;
}}
QLineEdit[role="rowName"]:hover {{ border-color: {LINE}; }}
QLineEdit[role="rowName"]:focus {{ border-color: #3d7a9f; background-color: {FIELD}; }}
QLineEdit[role="rowLen"] {{
    background-color: #08111e;
    border: 1px solid {LINE_STRONG};
    padding: 4px 5px;
    text-align: right;
}}
QLineEdit[role="compact"] {{ padding: 3px 6px; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{
    background-color: #0e1a2c;
    color: {TEXT};
    border: 1px solid {LINE_STRONG};
    selection-background-color: #17405c;
    outline: 0;
}}
QCheckBox {{ color: #cfe1f5; spacing: 6px; font-size: 12px; }}
QCheckBox:disabled {{ color: #63748b; }}


/* ---------- Lists ---------- */
QListWidget {{
    background-color: #0a1422;
    border: 1px solid {LINE};
    border-radius: 9px;
    padding: 3px;
    outline: 0;
    font-size: 12px;
}}
QListWidget::item {{
    color: #cfe0f4;
    padding: 5px 6px;
    border-radius: 6px;
}}
QListWidget::item:hover {{ background-color: #101f33; }}
QListWidget::item:selected {{
    background-color: #17405c;
    color: {TEXT};
}}
QListWidget#PartsList {{
    background-color: #08111e;
    padding: 2px;
}}
QListWidget#PartsList::item,
QListWidget#PartsList::item:hover,
QListWidget#PartsList::item:selected {{
    background: transparent;
    border: none;
    padding: 0;
}}

/* ---------- Preview tabs & tables ---------- */
QPushButton[role="previewTab"] {{
    color: {MUTED};
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 5px 9px;
    font-size: 11px;
    font-weight: 600;
}}
QPushButton[role="previewTab"]:hover {{ color: {TEXT}; background-color: #122035; }}
QPushButton[role="previewTab"]:checked {{
    color: #b7e8ff;
    background-color: #10324a;
    border: 1px solid #24587b;
}}
QFrame#PreviewTabs {{
    background-color: #08111e;
    border: 1px solid {LINE};
    border-radius: 9px;
}}
QTableWidget {{
    background-color: {FIELD};
    alternate-background-color: #0c1728;
    color: #cfe0f4;
    border: none;
    gridline-color: #17273a;
    font-family: {MONO_FAMILY};
    font-size: 11px;
    selection-background-color: #17405c;
    selection-color: {TEXT};
    outline: 0;
}}
QHeaderView::section {{
    background-color: #0d1829;
    color: {FAINT};
    border: none;
    border-bottom: 1px solid {LINE};
    padding: 6px 7px;
    font-family: {SANS_FAMILY};
    font-size: 10px;
    font-weight: 600;
}}
QTableWidget::item {{ padding: 4px 6px; border-bottom: 1px solid #132033; }}
QTableWidget::item:selected {{ background-color: #17405c; }}
QTableWidget::indicator {{ width: 14px; height: 14px; }}
QTableCornerButton::section {{ background-color: #0d1829; border: none; }}

/* ---------- Scroll areas / bars ---------- */
QScrollArea {{ border: none; background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 9px; margin: 2px 0; }}
QScrollBar::handle:vertical {{ background-color: #2a3f5a; border-radius: 4px; min-height: 28px; }}
QScrollBar::handle:vertical:hover {{ background-color: #3b5577; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
QScrollBar:horizontal {{ background: transparent; height: 9px; margin: 0 2px; }}
QScrollBar::handle:horizontal {{ background-color: #2a3f5a; border-radius: 4px; min-width: 28px; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}

/* ---------- Status bar / toast ---------- */
QStatusBar {{
    background-color: #0a1321;
    color: #cfe1f5;
    border-top: 1px solid {LINE};
    font-size: 12px;
    padding: 2px 10px;
}}
QStatusBar QLabel {{ color: #cfe1f5; }}
QLabel[role="toast"] {{
    color: #0b1626;
    background-color: #e8f0fb;
    border: 1px solid #ffffff;
    border-radius: 10px;
    padding: 9px 16px;
    font-size: 12px;
    font-weight: 600;
}}

/* ---------- Menus ---------- */
QMenuBar {{ background-color: #0a1321; color: {TEXT}; border-bottom: 1px solid {LINE}; }}
QMenuBar::item {{ padding: 5px 9px; background: transparent; }}
QMenuBar::item:selected {{ background-color: #16283f; border-radius: 5px; }}
QMenu {{ background-color: #0e1a2c; color: {TEXT}; border: 1px solid {LINE_STRONG}; padding: 4px; }}
QMenu::item {{ padding: 5px 24px 5px 12px; border-radius: 5px; }}
QMenu::item:selected {{ background-color: #17405c; }}
QMenu::separator {{ height: 1px; background: {LINE}; margin: 4px 8px; }}
QDialog QLabel#DialogTitle {{ font-size: 15px; font-weight: 700; }}
"""


def apply_dark_theme(app: QApplication) -> None:
    """Apply Fusion style, dark palette and the shared stylesheet."""
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(BG))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.Base, QColor(FIELD))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#0c1728"))
    palette.setColor(QPalette.ColorRole.Text, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.Button, QColor("#16263c"))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.BrightText, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.Highlight, QColor("#1d4f70"))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor("#0e1a2c"))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor(FAINT))
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor("#63748b"))
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor("#63748b"))
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, QColor("#63748b"))
    app.setPalette(palette)
    font = QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont)
    font.setPointSize(13)
    app.setFont(font)
    mono_family = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont).family()
    qss = DARK_QSS.replace(MONO_FAMILY, mono_family).replace(SANS_FAMILY, font.family())
    app.setStyleSheet(qss)


def repolish(widget) -> None:
    """Re-evaluate QSS after changing a dynamic property."""
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()
