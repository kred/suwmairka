"""Filesystem locations for the native desktop app."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def resolve_work_root() -> Path:
    """Project-local .tmp for source/checkout runs, Application Support for installed copies."""
    env = os.environ.get("PCBREBUILD_WORK_DIR")
    if env:
        root = Path(env).expanduser()
    else:
        candidates: list[Path] = []
        here = Path(__file__).resolve()
        candidates.extend(here.parents)
        candidates.append(Path.cwd())
        if getattr(sys, "frozen", False):
            candidates.append(Path(sys.executable).resolve().parent)
        project: Path | None = None
        for start in candidates:
            for parent in [start, *start.parents]:
                try:
                    if (parent / "pyproject.toml").is_file() and (parent / "src/pcbrebuild/qtapp/project_window.py").is_file():
                        project = parent
                        break
                except OSError:
                    continue
            if project:
                break
        if project is not None:
            root = project / ".tmp" / "native_sessions"
        else:
            from PySide6.QtCore import QStandardPaths

            base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation)
            root = (Path(base) if base else Path.home() / ".pcbrebuild") / "sessions"
    root.mkdir(parents=True, exist_ok=True)
    return root
