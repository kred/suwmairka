"""Application entry point for the native PySide6 desktop app."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtWidgets import QApplication

from .paths import resolve_work_root
from .project_window import ProjectWindow
from .theme import apply_dark_theme
from .widgets import make_app_icon


class DesktopApplication(QApplication):
    """QApplication that forwards macOS Finder "Open With" events to the window."""

    file_open_requested = Signal(str)

    def __init__(self, argv: list[str]) -> None:
        super().__init__(argv)
        self._pending_files: list[str] = []

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.FileOpen:
            url = event.url()
            if url.isLocalFile():
                path = url.toLocalFile()
                self._pending_files.append(path)
                self.file_open_requested.emit(path)
                return True
        return super().event(event)


def _parse_args(args: list[str]) -> tuple[str | None, str | None, str | None]:
    smoke_dir: str | None = None
    open_path: str | None = None
    photo_path: str | None = None
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--smoke" and i + 1 < len(args):
            smoke_dir = args[i + 1]
            i += 2
            continue
        if arg == "--photo" and i + 1 < len(args):
            photo_path = args[i + 1]
            i += 2
            continue
        if not arg.startswith("-"):
            open_path = arg
        i += 1
    return smoke_dir, open_path, photo_path


HELP_TEXT = """usage: pcbrebuild-desktop [PHOTO] [--smoke DIR] [--photo PHOTO]

Native PySide6 desktop app for PCB Rebuild.

positional arguments:
  PHOTO          optional PCB photo to open on startup

options:
  -h, --help     show this help and exit
  --smoke DIR    run automated end-to-end smoke, write smoke.json + screenshots, exit
  --photo PHOTO  photo path used by --smoke (default: real fixture)
"""


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "-h" in args or "--help" in args:
        print(HELP_TEXT)
        return 0
    smoke_dir, open_path, photo_override = _parse_args(args)

    app = DesktopApplication([sys.argv[0]])
    app.setApplicationName("PCB Rebuild")
    app.setApplicationDisplayName("PCB Rebuild")
    app.setOrganizationName("PCB Rebuild")
    app.setWindowIcon(make_app_icon(256))
    apply_dark_theme(app)
    app.setQuitOnLastWindowClosed(True)

    smoke_mode = bool(smoke_dir)
    save_dir = os.environ.get("PCBREBUILD_SMOKE_SAVE_DIR") if smoke_mode else None
    work = (Path(save_dir).resolve() if smoke_mode and save_dir else resolve_work_root().parent) / ("project_smoke" if smoke_mode else "projects")
    window = ProjectWindow(work, auto_llm=False if smoke_mode else True)
    app.file_open_requested.connect(lambda path: QTimer.singleShot(0, lambda p=path: window.import_photos([p])))
    for pending in list(app._pending_files):
        QTimer.singleShot(0, lambda p=pending: window.import_photos([p]))
    if open_path:
        QTimer.singleShot(0, lambda p=open_path: window.import_photos([p]))
    window.show()
    window.raise_()
    window.activateWindow()

    if smoke_dir:
        from .smoke import SmokeRunner

        photo = photo_override or os.environ.get("PCBREBUILD_SMOKE_PHOTO")
        if not photo:
            candidate = Path.cwd() / "fixtures" / "real" / "IMG_20261225_104626330_HDR.jpg"
            photo = str(candidate)
        runner = SmokeRunner(window, Path(smoke_dir), photo, save_dir=save_dir)
        QTimer.singleShot(150, runner.start)
        app._smoke_runner = runner  # type: ignore[attr-defined]

    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
