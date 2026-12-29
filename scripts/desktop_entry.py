"""PyInstaller entry point for the native PySide6 PCB Rebuild desktop app."""

from pcbrebuild.qtapp.app import main

if __name__ == "__main__":
    raise SystemExit(main())
