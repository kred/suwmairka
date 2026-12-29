#!/usr/bin/env python3
"""Build a standalone native desktop bundle for the current OS with PyInstaller.

The app itself is portable Python + PySide6 (Qt widgets). Build each target
natively (PyInstaller does not cross-compile):

  macOS   -> dist/PCB Rebuild.app   (windowed .app, ad-hoc signed)
  Windows -> dist/PCB Rebuild/PCB Rebuild.exe
  Linux   -> dist/PCB Rebuild/PCB Rebuild

All build caches, the freeze environment and intermediates stay under .tmp/.
"""

from __future__ import annotations

import os
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FREEZE_ROOT = ROOT / ".tmp" / "desktop_freeze"
BUILD_ENV = ROOT / ".tmp" / "tools" / "freeze-env"
APP_NAME = "PCB Rebuild"


def _env_python() -> Path:
    if sys.platform.startswith("win"):
        return BUILD_ENV / "Scripts" / "python.exe"
    return BUILD_ENV / "bin" / "python"


def _run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    env = kwargs.pop("env", None) or os.environ.copy()
    env.setdefault("UV_CACHE_DIR", str(ROOT / ".tmp" / "uv-cache"))
    env.setdefault("PYINSTALLER_CONFIG_DIR", str(ROOT / ".tmp" / "pyinstaller_config"))
    return subprocess.run(cmd, cwd=str(ROOT), text=True, env=env, **kwargs)


def ensure_build_env() -> Path:
    py = _env_python()
    if not py.exists():
        uv = shutil.which("uv")
        if not uv:
            raise SystemExit(
                "The build helper environment under .tmp/tools/freeze-env is missing and `uv` was not found.\n"
                "Install uv (or create the env manually with PyInstaller + PySide6-Essentials + this package)."
            )
        _run([uv, "venv", "--python", sys.executable, str(BUILD_ENV)], check=True)
    check = _run(
        [str(py), "-c", "import PyInstaller, PySide6, numpy, cv2, scipy, ezdxf, PIL"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if check.returncode != 0:
        uv = shutil.which("uv")
        if not uv:
            raise SystemExit("uv is required to install PyInstaller, PySide6-Essentials and project deps into the build env.")
        print("[build] installing desktop + PyInstaller dependencies into .tmp/tools/freeze-env")
        _run([uv, "pip", "install", "--python", str(py), "-e", f"{ROOT}[desktop]", "pyinstaller>=6.10,<7"], check=True)
    return py


def make_icons(py: Path) -> tuple[Path | None, Path | None]:
    out = ROOT / ".tmp" / "app_icon"
    out.mkdir(parents=True, exist_ok=True)
    _run([str(py), str(ROOT / "scripts" / "make_app_icon.py"), str(out)], check=True)
    icns = out / "AppIcon.icns"
    ico = out / "AppIcon.ico"
    return (icns if icns.is_file() else None, ico if ico.is_file() else None)


def customize_macos_bundle(app: Path) -> None:
    plist_path = app / "Contents" / "Info.plist"
    data = plistlib.loads(plist_path.read_bytes())
    data.update(
        {
            "CFBundleIdentifier": "dev.pcbrebuild.app",
            "CFBundleDisplayName": APP_NAME,
            "CFBundleName": APP_NAME,
            "CFBundleShortVersionString": "0.1.0",
            "CFBundleVersion": "1",
            "LSMinimumSystemVersion": "13.0",
            "NSHighResolutionCapable": True,
            "LSApplicationCategoryType": "public.app-category.graphics-design",
            "NSHumanReadableCopyright": "PCB Rebuild contributors",
            "CFBundleDocumentTypes": [
                {
                    "CFBundleTypeName": "PCB Photo",
                    "CFBundleTypeRole": "Viewer",
                    "LSHandlerRank": "Alternate",
                    "LSItemContentTypes": ["public.image"],
                }
            ],
        }
    )
    plist_path.write_bytes(plistlib.dumps(data))
    sign = subprocess.run(
        ["codesign", "--force", "--deep", "--sign", os.environ.get("PCBREBUILD_CODESIGN_IDENTITY", "-"), "--timestamp=none", str(app)],
        capture_output=True,
        text=True,
    )
    if sign.returncode != 0:
        raise SystemExit(f"codesign failed: {sign.stderr.strip()}")
    verify = subprocess.run(["codesign", "--verify", "--deep", "--strict", str(app)], capture_output=True, text=True)
    if verify.returncode != 0:
        raise SystemExit(f"codesign verify failed: {verify.stderr.strip()}")


def main() -> int:
    py = ensure_build_env()
    env = os.environ.copy()
    env["PYINSTALLER_CONFIG_DIR"] = str(ROOT / ".tmp" / "pyinstaller_config")
    env["UV_CACHE_DIR"] = env.get("UV_CACHE_DIR", str(ROOT / ".tmp" / "uv-cache"))
    env["PYTHONPATH"] = str(ROOT / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    print("[1/4] icons + clean work directories")
    icns, ico = make_icons(py)
    if FREEZE_ROOT.exists():
        shutil.rmtree(FREEZE_ROOT)
    dist_dir = FREEZE_ROOT / "dist"
    build_dir = FREEZE_ROOT / "build"
    spec_dir = FREEZE_ROOT / "spec"
    for d in (dist_dir, build_dir, spec_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("[2/4] PyInstaller onedir bundle (PySide6-Essentials, QtSvg)")
    cmd = [
        str(py), "-m", "PyInstaller",
        "--name", APP_NAME,
        "--windowed",
        "--onedir",
        "--noconfirm",
        "--clean",
        "--paths", str(ROOT / "src"),
        "--distpath", str(dist_dir),
        "--workpath", str(build_dir),
        "--specpath", str(spec_dir),
        "--hidden-import", "PySide6.QtSvg",
        "--exclude-module", "tkinter",
        "--exclude-module", "PySide6.QtWebEngineCore",
    ]
    if sys.platform == "darwin":
        cmd += ["--osx-bundle-identifier", "dev.pcbrebuild.app"]
        if icns:
            cmd += ["--icon", str(icns)]
    elif sys.platform.startswith("win") and ico:
        cmd += ["--icon", str(ico)]
    cmd.append(str(ROOT / "scripts" / "desktop_entry.py"))
    log_path = FREEZE_ROOT / "build.log"
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-60:])
        raise SystemExit(f"PyInstaller failed (see {log_path}):\n{tail}")

    print("[3/4] copy to dist/")
    out_dist = ROOT / "dist"
    out_dist.mkdir(parents=True, exist_ok=True)
    if sys.platform == "darwin":
        src = dist_dir / f"{APP_NAME}.app"
        target = out_dist / f"{APP_NAME}.app"
        if not src.is_dir():
            raise SystemExit(f"built app missing: {src}")
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(src, target, symlinks=True)
    else:
        src = dist_dir / APP_NAME
        target = out_dist / APP_NAME
        if not src.is_dir():
            raise SystemExit(f"built folder missing: {src}")
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(src, target, symlinks=True)

    print("[4/4] finalize")
    if sys.platform == "darwin":
        customize_macos_bundle(target)
    size = sum(p.stat().st_size for p in target.rglob("*") if p.is_file())
    print(f"Built: {target} ({size / (1024 * 1024):.0f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
