"""PyInstaller entry point for the native PySide6 Suwmairka desktop app."""

from suwmairka.qtapp.app import main

if __name__ == "__main__":
    raise SystemExit(main())
